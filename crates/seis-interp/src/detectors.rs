use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};

use rayon::prelude::*;
use seis_core::{SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::fault::{FaultStick, FaultSurface};
use crate::geobody::Geobody3D;
use crate::horizon::Horizon3D;
use crate::hypothesis::EvidenceItem;
use crate::polygon::Polygon3D;
use crate::structure::{
    GeologicalStructure, GeometryRef, StructureRenderMode, StructureStatus,
    default_color_for_structure_kind,
};

/// Parameters for automatic 3D fault surface extraction from a discontinuity or coherence cube.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultExtractParams {
    /// Threshold in attribute units (if `None`, auto-computed from `mean +/- sigma * std`).
    pub threshold: Option<f32>,
    /// True for coherence/similarity cubes (low values = fault), false for variance/edge cubes (high values = fault).
    pub low_is_fault: bool,
    /// Standard-deviation multiplier when `threshold` is `None`.
    pub sigma: f32,
    /// Minimum connected voxels for a candidate fault plane.
    pub min_voxels: usize,
    /// Minimum vertical persistence in Z samples.
    pub min_z_span: usize,
    /// Maximum number of fault surfaces to emit (ranked by area × vertical span).
    pub max_faults: usize,
    pub start_structure_id: usize,
    pub volume_label: String,
}

impl Default for FaultExtractParams {
    fn default() -> Self {
        Self {
            threshold: None,
            low_is_fault: true,
            sigma: 1.35,
            min_voxels: 40,
            min_z_span: 5,
            max_faults: 6,
            start_structure_id: 1,
            volume_label: "Structure Coherence".into(),
        }
    }
}

/// Multi-attribute inputs for oriented, bedding-separated 3D fault extraction.
#[derive(Clone, Copy)]
pub struct OrientedFaultInputs<'a> {
    /// Raw or edge-preserving conditioned seismic amplitude volume (required for cross-fault break verification).
    pub seismic: &'a VolumeBrick,
    /// Optional Hale (2013) FaultLikelihood cube (`0..1`, higher = stronger fault).
    pub fault_likelihood: Option<&'a VolumeBrick>,
    /// Optional Hale FaultStrike cube (degrees `0..180`).
    pub fault_strike_deg: Option<&'a VolumeBrick>,
    /// Optional Hale FaultDip cube (degrees `0..90`).
    pub fault_dip_deg: Option<&'a VolumeBrick>,
    /// Optional Coherence / EigenCoherence C3 cube (`0..1`, lower = discontinuity).
    pub coherence: Option<&'a VolumeBrick>,
    /// Optional GST inline dip (`samples / inline`) for bedding cross-cut verification.
    pub dip_il: Option<&'a VolumeBrick>,
    /// Optional GST crossline dip (`samples / crossline`) for bedding cross-cut verification.
    pub dip_xl: Option<&'a VolumeBrick>,
    /// Minimum apparent fault dip in degrees (default `28.0`; lower for low-angle thrust belts).
    pub min_dip_deg: f32,
    /// Minimum cross-cutting angle against local host bedding in degrees (default `24.0`).
    pub min_bedding_cross_angle_deg: f32,
}

impl<'a> OrientedFaultInputs<'a> {
    pub fn new(seismic: &'a VolumeBrick) -> Self {
        Self {
            seismic,
            fault_likelihood: None,
            fault_strike_deg: None,
            fault_dip_deg: None,
            coherence: None,
            dip_il: None,
            dip_xl: None,
            min_dip_deg: 28.0,
            min_bedding_cross_angle_deg: 24.0,
        }
    }
}

/// Output of [`extract_fault_surfaces_oriented`] including verified faults and rejection audit trail.
#[derive(Debug, Clone, Default)]
pub struct OrientedFaultExtractResult {
    pub accepted: Vec<(FaultSurface, GeologicalStructure, crate::oracles::FaultOracleReport)>,
    pub rejected_diagnostics: Vec<String>,
}

/// Angular difference between two undirected strike azimuths modulo 180°.
#[inline]
fn strike_diff_deg(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(180.0);
    d.min(180.0 - d)
}

/// Oriented, bedding-separated 3D fault extraction powered by `FaultLikelihood` + `FaultStrike`/`Dip`
/// + `Coherence` + `verify_fault_oracle`.
///
/// Key geological safeguards over coherence-only extraction:
/// 1. 3D oriented non-maximum suppression perpendicular to local fault normal (kills flat blobs & beds),
/// 2. Orientation-aware connected components (keeps conjugate/intersecting faults separate),
/// 3. Hard [`verify_fault_oracle`] gate rejecting dipping reflectors, angular unconformities,
///    and volumetric salt/noise blobs that lack bedding cross-cut or reflector break.
pub fn extract_fault_surfaces_oriented(
    inputs: &OrientedFaultInputs<'_>,
    survey: &SurvInfo,
    params: &FaultExtractParams,
) -> OrientedFaultExtractResult {
    let seis = inputs.seismic;
    let (n_il, n_xl, n_z) = (seis.layout.n_il, seis.layout.n_xl, seis.layout.n_z);
    let total = n_il * n_xl * n_z;
    if total == 0 {
        return OrientedFaultExtractResult::default();
    }

    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    // 1. Build composite fault score volume (higher = stronger fault likelihood in [0, 1])
    let mut raw_score = vec![0.0f32; total];
    let has_fl = inputs.fault_likelihood.is_some();
    let has_coh = inputs.coherence.is_some();
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                let s = match (inputs.fault_likelihood, inputs.coherence) {
                    (Some(fl), Some(coh)) => {
                        let fv = fl.get(il, xl, z).clamp(0.0, 1.0);
                        let cv = (1.0 - coh.get(il, xl, z)).clamp(0.0, 1.0);
                        // FaultLikelihood dominates; low coherence reinforces real breaks
                        0.72 * fv + 0.28 * fv.sqrt() * cv
                    }
                    (Some(fl), None) => fl.get(il, xl, z).clamp(0.0, 1.0),
                    (None, Some(coh)) => (1.0 - coh.get(il, xl, z)).clamp(0.0, 1.0),
                    (None, None) => return OrientedFaultExtractResult::default(),
                };
                if s.is_finite() {
                    raw_score[id] = s;
                    sum += s as f64;
                    sq += (s as f64) * (s as f64);
                    cnt += 1;
                }
            }
        }
    }
    if cnt == 0 {
        return OrientedFaultExtractResult::default();
    }
    let mean = (sum / cnt as f64) as f32;
    let std = ((sq / cnt as f64) - (mean as f64).powi(2)).max(1e-12).sqrt() as f32;
    let min_abs_floor = if has_fl { 0.22 } else { 0.30 };
    let thresh = params
        .threshold
        .unwrap_or_else(|| (mean + params.sigma * std).max(min_abs_floor));

    // Skip top/bottom edge padding (2 samples) and mark candidates above threshold
    let mut mask = vec![false; total];
    for il in 1..n_il.saturating_sub(1) {
        for xl in 1..n_xl.saturating_sub(1) {
            for z in 2..n_z.saturating_sub(2) {
                let id = idx3(il, xl, z);
                if raw_score[id] >= thresh {
                    mask[id] = true;
                }
            }
        }
    }

    // 2. True 3D Oriented Non-Maximum Suppression + volumetric-blob rejection
    let has_orient = inputs.fault_strike_deg.is_some() && inputs.fault_dip_deg.is_some();
    let mut thinned = vec![false; total];
    for il in 1..n_il.saturating_sub(1) {
        for xl in 1..n_xl.saturating_sub(1) {
            for z in 2..n_z.saturating_sub(2) {
                let id = idx3(il, xl, z);
                if !mask[id] {
                    continue;
                }
                let sc = raw_score[id];

                // Reject volumetric chaotic blobs (salt interiors, gas chimneys, dead zones) where
                // > 65% of the 3x3x3 neighborhood is uniformly above threshold.
                let mut filled_nb = 0usize;
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        for dz in -1isize..=1 {
                            if di == 0 && dx == 0 && dz == 0 {
                                continue;
                            }
                            if mask[idx3(
                                (il as isize + di) as usize,
                                (xl as isize + dx) as usize,
                                (z as isize + dz) as usize,
                            )] {
                                filled_nb += 1;
                            }
                        }
                    }
                }
                if filled_nb >= 18 {
                    continue;
                }

                let keep = if let (Some(st_b), Some(dp_b)) =
                    (inputs.fault_strike_deg, inputs.fault_dip_deg)
                {
                    let strike_rad = st_b.get(il, xl, z).to_radians();
                    let dip_deg = dp_b.get(il, xl, z);
                    if dip_deg < inputs.min_dip_deg * 0.8 {
                        false
                    } else {
                        // Horizontal normal perpendicular to fault strike
                        let ni = -strike_rad.sin();
                        let nx = strike_rad.cos();
                        let step_i = ni.round() as isize;
                        let step_x = nx.round() as isize;
                        if step_i == 0 && step_x == 0 {
                            false
                        } else {
                            let s_p = raw_score[idx3(
                                (il as isize + step_i).clamp(0, n_il as isize - 1) as usize,
                                (xl as isize + step_x).clamp(0, n_xl as isize - 1) as usize,
                                z,
                            )];
                            let s_m = raw_score[idx3(
                                (il as isize - step_i).clamp(0, n_il as isize - 1) as usize,
                                (xl as isize - step_x).clamp(0, n_xl as isize - 1) as usize,
                                z,
                            )];
                            sc >= s_p && sc > s_m * 0.995
                        }
                    }
                } else {
                    let s_il_m = raw_score[idx3(il - 1, xl, z)];
                    let s_il_p = raw_score[idx3(il + 1, xl, z)];
                    let s_xl_m = raw_score[idx3(il, xl - 1, z)];
                    let s_xl_p = raw_score[idx3(il, xl + 1, z)];
                    let s_z_m = raw_score[idx3(il, xl, z - 1)];
                    let s_z_p = raw_score[idx3(il, xl, z + 1)];
                    // Reject strictly horizontal thin layers (unconformities/beds where score peaks
                    // ONLY vertically while flat horizontally!)
                    let vertical_only_sheet = sc > s_z_m * 1.05
                        && sc > s_z_p * 1.05
                        && (sc - s_il_m).abs() < std * 0.15
                        && (sc - s_il_p).abs() < std * 0.15
                        && (sc - s_xl_m).abs() < std * 0.15
                        && (sc - s_xl_p).abs() < std * 0.15;
                    if vertical_only_sheet {
                        false
                    } else {
                        let ridge_il = sc >= s_il_m && sc > s_il_p * 0.995;
                        let ridge_xl = sc >= s_xl_m && sc > s_xl_p * 0.995;
                        ridge_il || ridge_xl
                    }
                };

                if keep {
                    thinned[id] = true;
                }
            }
        }
    }

    // 3. Orientation-aware 26-connected components (keeps conjugate/intersecting faults separate!)
    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
    struct OrientedCluster {
        voxels: Vec<[usize; 3]>,
        bmin: [usize; 3],
        bmax: [usize; 3],
        mean_score: f32,
    }
    let mut clusters: Vec<OrientedCluster> = Vec::new();
    let min_vox = params.min_voxels.max(10);
    let min_z = params.min_z_span.max(4);

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if !thinned[id] || visited[id] {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));
                let mut voxels = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sc_sum = 0.0f64;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    voxels.push([ci, cx, cz]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sc_sum += raw_score[idx3(ci, cx, cz)] as f64;

                    let cur_st = inputs.fault_strike_deg.map(|b| b.get(ci, cx, cz));
                    let cur_dp = inputs.fault_dip_deg.map(|b| b.get(ci, cx, cz));

                    let i0 = ci.saturating_sub(1);
                    let i1 = (ci + 1).min(n_il - 1);
                    let x0 = cx.saturating_sub(1);
                    let x1 = (cx + 1).min(n_xl - 1);
                    let z0 = cz.saturating_sub(1);
                    let z1 = (cz + 1).min(n_z - 1);
                    for ni in i0..=i1 {
                        for nx in x0..=x1 {
                            for nz in z0..=z1 {
                                let nid = idx3(ni, nx, nz);
                                if !thinned[nid] || visited[nid] {
                                    continue;
                                }
                                if has_orient {
                                    if let (Some(s0), Some(d0)) = (cur_st, cur_dp) {
                                        let s1 = inputs.fault_strike_deg.unwrap().get(ni, nx, nz);
                                        let d1 = inputs.fault_dip_deg.unwrap().get(ni, nx, nz);
                                        if strike_diff_deg(s0, s1) > 25.0 || (d0 - d1).abs() > 20.0
                                        {
                                            continue;
                                        }
                                    }
                                }
                                visited[nid] = true;
                                queue.push_back((ni, nx, nz));
                            }
                        }
                    }
                }

                let z_span = bmax[2].saturating_sub(bmin[2]) + 1;
                let h_span = (bmax[0] - bmin[0] + 1).max(bmax[1] - bmin[1] + 1);
                if voxels.len() >= min_vox && z_span >= min_z && h_span >= 3 {
                    clusters.push(OrientedCluster {
                        mean_score: (sc_sum / voxels.len() as f64) as f32,
                        voxels,
                        bmin,
                        bmax,
                    });
                }
            }
        }
    }

    clusters.sort_by(|a, b| {
        let sa = (a.voxels.len() as f32) * (a.bmax[2] - a.bmin[2] + 1) as f32 * a.mean_score;
        let sb = (b.voxels.len() as f32) * (b.bmax[2] - b.bmin[2] + 1) as f32 * b.mean_score;
        sb.total_cmp(&sa)
    });

    let fault_palette: [[f32; 4]; 6] = [
        [0.96, 0.25, 0.37, 0.90],
        [0.98, 0.45, 0.16, 0.90],
        [0.92, 0.28, 0.60, 0.90],
        [0.95, 0.62, 0.14, 0.90],
        [0.85, 0.27, 0.94, 0.90],
        [0.98, 0.36, 0.36, 0.90],
    ];
    let unit = survey.z_domain.unit_label();
    let max_out = params.max_faults.max(1);
    let mut out = OrientedFaultExtractResult::default();
    let source_label = if has_fl && has_coh {
        "FaultLikelihood + Coherence"
    } else if has_fl {
        "FaultLikelihood"
    } else {
        params.volume_label.as_str()
    };

    for cl in clusters {
        if out.accepted.len() >= max_out {
            break;
        }
        let n_pts = cl.voxels.len() as f64;
        let c_il = cl.voxels.iter().map(|v| v[0] as f64).sum::<f64>() / n_pts;
        let c_xl = cl.voxels.iter().map(|v| v[1] as f64).sum::<f64>() / n_pts;
        let c_z = cl.voxels.iter().map(|v| v[2] as f64).sum::<f64>() / n_pts;

        // Dominant strike axis along horizontal projection (preserves curved/listric sticks per strike bin)
        let mut s_ii = 0.0f64;
        let mut s_xx = 0.0f64;
        let mut s_ix = 0.0f64;
        for v in &cl.voxels {
            let di = v[0] as f64 - c_il;
            let dx = v[1] as f64 - c_xl;
            s_ii += di * di;
            s_xx += dx * dx;
            s_ix += di * dx;
        }
        let theta = 0.5 * (2.0 * s_ix).atan2(s_ii - s_xx);
        let strike_il = theta.cos();
        let strike_xl = theta.sin();

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        for v in &cl.voxels {
            let u = (v[0] as f64 - c_il) * strike_il + (v[1] as f64 - c_xl) * strike_xl;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
        }
        let u_span = (u_max - u_min).max(1.0);
        let n_sticks = ((u_span / 4.0).round() as usize).clamp(3, 10);
        let z_span_f = (cl.bmax[2] - cl.bmin[2]).max(1) as f64;
        let n_z_bins = ((z_span_f / 5.0).round() as usize).clamp(3, 9);

        let mut sticks: Vec<FaultStick> = Vec::new();
        for sk in 0..n_sticks {
            let u0 = u_min + (sk as f64 / n_sticks as f64) * u_span;
            let u1 = u_min + ((sk + 1) as f64 / n_sticks as f64) * u_span;
            let mut bin_sum = vec![[0.0f64; 3]; n_z_bins];
            let mut bin_w = vec![0.0f64; n_z_bins];

            for v in &cl.voxels {
                let u = (v[0] as f64 - c_il) * strike_il + (v[1] as f64 - c_xl) * strike_xl;
                let in_bin = if sk + 1 == n_sticks {
                    u >= u0 - 0.5 && u <= u1 + 0.5
                } else {
                    u >= u0 - 0.25 && u < u1 + 0.25
                };
                if !in_bin {
                    continue;
                }
                let zf = (v[2] as f64 - cl.bmin[2] as f64) / z_span_f;
                let zb = ((zf * n_z_bins as f64).floor() as usize).min(n_z_bins - 1);
                let w = raw_score[idx3(v[0], v[1], v[2])].max(1e-3) as f64;
                bin_sum[zb][0] += v[0] as f64 * w;
                bin_sum[zb][1] += v[1] as f64 * w;
                bin_sum[zb][2] += v[2] as f64 * w;
                bin_w[zb] += w;
            }

            let mut pts = Vec::new();
            for zb in 0..n_z_bins {
                if bin_w[zb] > 0.0 {
                    pts.push([
                        (bin_sum[zb][0] / bin_w[zb]) as f32,
                        (bin_sum[zb][1] / bin_w[zb]) as f32,
                        (bin_sum[zb][2] / bin_w[zb]) as f32,
                    ]);
                }
            }
            if pts.len() >= 2 {
                sticks.push(FaultStick { points: pts });
            }
        }
        if sticks.len() < 2 {
            continue;
        }

        let fi = out.accepted.len();
        let color = fault_palette[fi % fault_palette.len()];
        let name = format!("Fault {}", fi + 1);
        let fault = FaultSurface {
            name: name.clone(),
            color,
            visible: true,
            sticks,
        };

        // Mandatory Fault-vs-Bedding Oracle Gate!
        let oracle = crate::oracles::verify_fault_oracle(
            &fault,
            seis,
            inputs.dip_il,
            inputs.dip_xl,
            survey,
            &[],
            inputs.min_dip_deg,
            inputs.min_bedding_cross_angle_deg,
        );
        if !oracle.passed {
            out.rejected_diagnostics.push(format!(
                "Rejected candidate ({} vox, Z [{}-{}]): {}",
                cl.voxels.len(),
                cl.bmin[2],
                cl.bmax[2],
                oracle.rejection_reasons.join(" | ")
            ));
            continue;
        }

        let z0_phys = survey.z.value_at(cl.bmin[2]);
        let z1_phys = survey.z.value_at(cl.bmax[2]);
        let conf = (0.35 + 0.55 * oracle.quality_score + (cl.mean_score * 0.12)).clamp(0.45, 0.96);

        let st_id = params.start_structure_id + out.accepted.len();
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Fault",
            [c_il.round() as usize, c_xl.round() as usize, c_z.round() as usize],
        );
        st.color = color;
        st.status = StructureStatus::Proposed;
        st.confidence = conf;
        st.roi_min = cl.bmin;
        st.roi_max = cl.bmax;
        st.summary = format!(
            "Verified fault plane ({} sticks, {} ridge voxels) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}], strike ~{:.0}°, dip ~{:.0}°, bedding cross-cut {:.0}°.",
            fault.sticks.len(),
            cl.voxels.len(),
            oracle.fault_strike_deg,
            oracle.fault_dip_deg,
            oracle.bedding_cross_angle_deg
        );
        st.conclusion = format!(
            "Cross-cutting fault sheet (planarity {:.2}, est throw ~{:.1} samples, cross-fault r={:.2} vs along-block r={:.2}); evaluate horizon cutoffs for exact throw kinematics.",
            oracle.thickness_to_width_ratio,
            oracle.estimated_throw_samples,
            oracle.across_fault_corr,
            oracle.along_block_corr
        );
        st.members = vec![
            GeometryRef::Fault(name),
            GeometryRef::RoiBox {
                min: cl.bmin,
                max: cl.bmax,
            },
        ];
        st.evidence = vec![
            EvidenceItem::oracle(
                "Fault Oracle",
                format!(
                    "Passed bedding-separation gate: cross-cut {:.0}° (min side {:.0}°), planarity {:.2}",
                    oracle.bedding_cross_angle_deg,
                    oracle.min_side_bedding_angle_deg,
                    oracle.thickness_to_width_ratio
                ),
                Some(oracle.quality_score),
                oracle.passed,
            ),
            EvidenceItem::oracle(
                "Reflector Break",
                format!(
                    "Dip-compensated across-fault r={:.2} vs along-block r={:.2} (est throw {:.1} samp)",
                    oracle.across_fault_corr, oracle.along_block_corr, oracle.estimated_throw_samples
                ),
                Some(oracle.estimated_throw_samples),
                oracle.passed,
            ),
        ];
        st.provenance = format!("extract_fault_surfaces_oriented({source_label})");
        out.accepted.push((fault, st, oracle));
    }

    out
}

/// Automatically extract smooth, editable 3D [`FaultSurface`] meshes and linked [`GeologicalStructure`]s
/// from a 3D discontinuity / coherence volume via horizontal ridge thinning, connected-component
/// separation, 2D strike PCA, and ordered vertical stick fitting.
pub fn extract_fault_surfaces(
    brick: &VolumeBrick,
    survey: &SurvInfo,
    params: &FaultExtractParams,
) -> Vec<(FaultSurface, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
    let total = n_il * n_xl * n_z;
    if total == 0 {
        return Vec::new();
    }

    // 1. Compute background stats for adaptive thresholding
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    for &v in &brick.data {
        if v.is_finite() {
            sum += v as f64;
            sq += (v as f64) * (v as f64);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return Vec::new();
    }
    let mean = (sum / cnt as f64) as f32;
    let std = ((sq / cnt as f64) - (mean as f64).powi(2)).max(1e-12).sqrt() as f32;
    let thresh = params.threshold.unwrap_or_else(|| {
        if params.low_is_fault {
            mean - params.sigma * std
        } else {
            mean + params.sigma * std
        }
    });

    // 2. Score every voxel (higher = stronger fault likelihood) & mark raw candidates
    let mut score = vec![0.0f32; total];
    let mut mask = vec![false; total];
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                let v = brick.data[id];
                if !v.is_finite() {
                    continue;
                }
                let hit = if params.low_is_fault { v <= thresh } else { v >= thresh };
                if hit {
                    mask[id] = true;
                    score[id] = if params.low_is_fault {
                        (thresh - v).max(0.0) + 1e-4
                    } else {
                        (v - thresh).max(0.0) + 1e-4
                    };
                }
            }
        }
    }

    // 3. Horizontal ridge thinning (non-maximum suppression perpendicular to local fault orientation)
    let mut thinned = vec![false; total];
    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if !mask[id] {
                    continue;
                }
                let sc = score[id];
                let s_il_m = if il > 0 { score[idx3(il - 1, xl, z)] } else { 0.0 };
                let s_il_p = if il + 1 < n_il { score[idx3(il + 1, xl, z)] } else { 0.0 };
                let s_xl_m = if xl > 0 { score[idx3(il, xl - 1, z)] } else { 0.0 };
                let s_xl_p = if xl + 1 < n_xl { score[idx3(il, xl + 1, z)] } else { 0.0 };

                // Reject volumetric flat blobs (salt interiors/noisy blocks) where >65% of 26 neighbors are filled
                if il > 0 && il + 1 < n_il && xl > 0 && xl + 1 < n_xl && z > 0 && z + 1 < n_z {
                    let mut filled_nb = 0usize;
                    for di in -1isize..=1 {
                        for dx in -1isize..=1 {
                            for dz in -1isize..=1 {
                                if di == 0 && dx == 0 && dz == 0 {
                                    continue;
                                }
                                if mask[idx3(
                                    (il as isize + di) as usize,
                                    (xl as isize + dx) as usize,
                                    (z as isize + dz) as usize,
                                )] {
                                    filled_nb += 1;
                                }
                            }
                        }
                    }
                    if filled_nb >= 18 {
                        continue;
                    }
                }

                // Keep if it's a strict local maximum along either IL or XL cross-section (1-2 voxel wide ridge)
                let ridge_il = sc >= s_il_m && sc > s_il_p * 0.995;
                let ridge_xl = sc >= s_xl_m && sc > s_xl_p * 0.995;
                if ridge_il || ridge_xl {
                    thinned[id] = true;
                }
            }
        }
    }

    // 4. 26-connected component extraction
    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
    struct FaultCluster {
        voxels: Vec<[usize; 3]>,
        bmin: [usize; 3],
        bmax: [usize; 3],
        mean_score: f32,
    }
    let mut clusters: Vec<FaultCluster> = Vec::new();
    let min_vox = params.min_voxels.max(8);
    let min_z = params.min_z_span.max(3);

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if !thinned[id] || visited[id] {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));
                let mut voxels = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sc_sum = 0.0f64;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    voxels.push([ci, cx, cz]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sc_sum += score[idx3(ci, cx, cz)] as f64;

                    let i0 = ci.saturating_sub(1);
                    let i1 = (ci + 1).min(n_il - 1);
                    let x0 = cx.saturating_sub(1);
                    let x1 = (cx + 1).min(n_xl - 1);
                    let z0 = cz.saturating_sub(1);
                    let z1 = (cz + 1).min(n_z - 1);
                    for ni in i0..=i1 {
                        for nx in x0..=x1 {
                            for nz in z0..=z1 {
                                let nid = idx3(ni, nx, nz);
                                if thinned[nid] && !visited[nid] {
                                    visited[nid] = true;
                                    queue.push_back((ni, nx, nz));
                                }
                            }
                        }
                    }
                }

                let z_span = bmax[2].saturating_sub(bmin[2]) + 1;
                let h_span = (bmax[0] - bmin[0] + 1).max(bmax[1] - bmin[1] + 1);
                if voxels.len() >= min_vox && z_span >= min_z && h_span >= 3 {
                    clusters.push(FaultCluster {
                        mean_score: (sc_sum / voxels.len() as f64) as f32,
                        voxels,
                        bmin,
                        bmax,
                    });
                }
            }
        }
    }

    // Rank by planar persistence (voxels × vertical span)
    clusters.sort_by(|a, b| {
        let sa = a.voxels.len() * (a.bmax[2] - a.bmin[2] + 1);
        let sb = b.voxels.len() * (b.bmax[2] - b.bmin[2] + 1);
        sb.cmp(&sa)
    });
    clusters.truncate(params.max_faults.max(1));

    let fault_palette: [[f32; 4]; 6] = [
        [0.96, 0.25, 0.37, 0.90],
        [0.98, 0.45, 0.16, 0.90],
        [0.92, 0.28, 0.60, 0.90],
        [0.95, 0.62, 0.14, 0.90],
        [0.85, 0.27, 0.94, 0.90],
        [0.98, 0.36, 0.36, 0.90],
    ];
    let unit = survey.z_domain.unit_label();
    let mut results = Vec::new();

    for (fi, cl) in clusters.into_iter().enumerate() {
        let n_pts = cl.voxels.len() as f64;
        let c_il = cl.voxels.iter().map(|v| v[0] as f64).sum::<f64>() / n_pts;
        let c_xl = cl.voxels.iter().map(|v| v[1] as f64).sum::<f64>() / n_pts;
        let c_z = cl.voxels.iter().map(|v| v[2] as f64).sum::<f64>() / n_pts;

        // 2D PCA in (IL, XL) to find dominant strike axis
        let mut s_ii = 0.0f64;
        let mut s_xx = 0.0f64;
        let mut s_ix = 0.0f64;
        for v in &cl.voxels {
            let di = v[0] as f64 - c_il;
            let dx = v[1] as f64 - c_xl;
            s_ii += di * di;
            s_xx += dx * dx;
            s_ix += di * dx;
        }
        let theta = 0.5 * (2.0 * s_ix).atan2(s_ii - s_xx);
        let strike_il = theta.cos();
        let strike_xl = theta.sin();

        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        for v in &cl.voxels {
            let u = (v[0] as f64 - c_il) * strike_il + (v[1] as f64 - c_xl) * strike_xl;
            u_min = u_min.min(u);
            u_max = u_max.max(u);
        }
        let u_span = (u_max - u_min).max(1.0);
        let n_sticks = ((u_span / 5.0).round() as usize).clamp(3, 8);
        let z_span_f = (cl.bmax[2] - cl.bmin[2]).max(1) as f64;
        let n_z_bins = ((z_span_f / 6.0).round() as usize).clamp(3, 7);

        let mut sticks: Vec<FaultStick> = Vec::new();
        for sk in 0..n_sticks {
            let u0 = u_min + (sk as f64 / n_sticks as f64) * u_span;
            let u1 = u_min + ((sk + 1) as f64 / n_sticks as f64) * u_span;
            let mut bin_sum = vec![[0.0f64; 3]; n_z_bins];
            let mut bin_cnt = vec![0usize; n_z_bins];

            for v in &cl.voxels {
                let u = (v[0] as f64 - c_il) * strike_il + (v[1] as f64 - c_xl) * strike_xl;
                let in_bin = if sk + 1 == n_sticks {
                    u >= u0 - 0.5 && u <= u1 + 0.5
                } else {
                    u >= u0 - 0.25 && u < u1 + 0.25
                };
                if !in_bin {
                    continue;
                }
                let zf = (v[2] as f64 - cl.bmin[2] as f64) / z_span_f;
                let zb = ((zf * n_z_bins as f64).floor() as usize).min(n_z_bins - 1);
                bin_sum[zb][0] += v[0] as f64;
                bin_sum[zb][1] += v[1] as f64;
                bin_sum[zb][2] += v[2] as f64;
                bin_cnt[zb] += 1;
            }

            let mut pts = Vec::new();
            for zb in 0..n_z_bins {
                if bin_cnt[zb] > 0 {
                    let c = bin_cnt[zb] as f64;
                    pts.push([
                        (bin_sum[zb][0] / c) as f32,
                        (bin_sum[zb][1] / c) as f32,
                        (bin_sum[zb][2] / c) as f32,
                    ]);
                }
            }
            if pts.len() >= 2 {
                sticks.push(FaultStick { points: pts });
            }
        }

        if sticks.len() < 2 {
            continue;
        }

        // Estimate apparent fault dip (degrees from horizontal) across extracted sticks
        let mut dip_sum = 0.0f64;
        let mut dip_cnt = 0usize;
        let dz_m = match survey.z_domain {
            ZDomain::DepthMeters => survey.z.step as f64,
            ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
            ZDomain::TimeMs => survey.z.step as f64, // ~2000 m/s nominal
        };
        for st in &sticks {
            let top = st.points.first().unwrap();
            let bot = st.points.last().unwrap();
            let d_il_m = (bot[0] - top[0]) as f64 * survey.inline_bin_size as f64;
            let d_xl_m = (bot[1] - top[1]) as f64 * survey.crossline_bin_size as f64;
            let dh = (d_il_m * d_il_m + d_xl_m * d_xl_m).sqrt();
            let dv = ((bot[2] - top[2]).abs() as f64 * dz_m).max(1.0);
            dip_sum += dv.atan2(dh.max(1e-3)).to_degrees();
            dip_cnt += 1;
        }
        let apparent_dip_deg = if dip_cnt > 0 {
            (dip_sum / dip_cnt as f64) as f32
        } else {
            70.0
        };
        let strike_az_deg = ((theta.to_degrees() + survey.azimuth_deg as f64).rem_euclid(180.0)) as f32;

        let color = fault_palette[fi % fault_palette.len()];
        let name = format!("Auto Fault {}", fi + 1);
        let fault = FaultSurface {
            name: name.clone(),
            color,
            visible: true,
            sticks,
        };

        let z0_phys = survey.z.value_at(cl.bmin[2]);
        let z1_phys = survey.z.value_at(cl.bmax[2]);
        let conf = (0.50 + (cl.voxels.len() as f32 / 400.0).min(0.28) + (cl.mean_score / (std.max(1e-4) * 3.0)).min(0.18))
            .clamp(0.45, 0.94);

        let st_id = params.start_structure_id + results.len();
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Fault",
            [c_il.round() as usize, c_xl.round() as usize, c_z.round() as usize],
        );
        st.color = color;
        st.status = StructureStatus::Proposed;
        st.confidence = conf;
        st.roi_min = cl.bmin;
        st.roi_max = cl.bmax;
        st.summary = format!(
            "Extracted fault plane ({} sticks, {} ridge voxels) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}], strike ~{strike_az_deg:.0}°, apparent dip ~{apparent_dip_deg:.0}°.",
            fault.sticks.len(),
            cl.voxels.len()
        );
        st.conclusion = if apparent_dip_deg >= 55.0 {
            format!("Steep normal/extensional fault (dip ~{apparent_dip_deg:.0}°, strike {strike_az_deg:.0}°) capable of offsetting reservoirs and forming fault-bounded traps.")
        } else {
            format!("Low-angle listric/thrust fault (dip ~{apparent_dip_deg:.0}°, strike {strike_az_deg:.0}°); inspect footwall/hangingwall reflector offsets.")
        };
        st.members = vec![
            GeometryRef::Fault(name),
            GeometryRef::RoiBox {
                min: cl.bmin,
                max: cl.bmax,
            },
        ];
        st.evidence = vec![
            EvidenceItem::detector(
                "Discontinuity Ridge",
                format!("{} thinned voxels on '{}'", cl.voxels.len(), params.volume_label),
                Some(cl.voxels.len() as f32),
            ),
            EvidenceItem::detector(
                "Fault Geometry",
                format!("Strike {strike_az_deg:.0}° · Apparent dip {apparent_dip_deg:.0}°"),
                Some(apparent_dip_deg),
            ),
        ];
        st.provenance = format!("extract_fault_surfaces({})", params.volume_label);
        results.push((fault, st));
    }

    results
}

/// Priority-queue node ordered by smallest Z (shallowest structural elevation first).
#[derive(Clone, Copy)]
struct FloodCell {
    z: f32,
    il: usize,
    xl: usize,
}

impl PartialEq for FloodCell {
    fn eq(&self, other: &Self) -> bool {
        self.z.to_bits() == other.z.to_bits() && self.il == other.il && self.xl == other.xl
    }
}
impl Eq for FloodCell {}
impl PartialOrd for FloodCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FloodCell {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for Min-Heap (smallest Z popped first)
        other.z.total_cmp(&self.z)
    }
}

/// Detect 4-way and fault-bounded structural closures + exact spill points on an interpreted [`Horizon3D`].
/// Returns `(Polygon3D closure outline, GeologicalStructure)` pairs ranked by trap GRV.
pub fn detect_horizon_closures(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    min_relief_samples: f32,
    min_cells: usize,
    max_closures: usize,
    start_structure_id: usize,
) -> Vec<(Polygon3D, GeologicalStructure)> {
    detect_horizon_closures_with_faults(
        horizon,
        &[],
        survey,
        min_relief_samples,
        min_cells,
        max_closures,
        start_structure_id,
    )
}

/// Fault-aware structural closure detector: consults actual 3D [`FaultSurface`] meshes and
/// classified [`TerminationKind::FaultCutoff`] edges (instead of mislabeling random `NaN`
/// tracking dropouts as faults) and traces non-self-intersecting concave boundary polygons.
pub fn detect_horizon_closures_with_faults(
    horizon: &Horizon3D,
    faults: &[FaultSurface],
    survey: &SurvInfo,
    min_relief_samples: f32,
    min_cells: usize,
    max_closures: usize,
    start_structure_id: usize,
) -> Vec<(Polygon3D, GeologicalStructure)> {
    let (n_il, n_xl) = (horizon.n_il, horizon.n_xl);
    if n_il < 5 || n_xl < 5 {
        return Vec::new();
    }

    let dyn_faults = crate::fault::DynamicFaultBarrier3D::from_faults(n_il, n_xl, faults);
    let has_term_grid = horizon.termination_grid.len() == n_il * n_xl;

    // Gentle 1-pass fault-preserving smooth so 1-sample seismic noise doesn't create micro-peaks
    let mut z_smooth = horizon.z_grid.clone();
    for il in 1..(n_il - 1) {
        for xl in 1..(n_xl - 1) {
            let zc = horizon.z_grid[il * n_xl + xl];
            if !zc.is_finite() {
                continue;
            }
            let mut sum = zc * 4.0;
            let mut w = 4.0f32;
            for (di, dx, wt) in [(-1isize, 0isize, 2.0), (1, 0, 2.0), (0, -1, 2.0), (0, 1, 2.0)] {
                let ni = (il as isize + di) as usize;
                let nx = (xl as isize + dx) as usize;
                let zn = horizon.z_grid[ni * n_xl + nx];
                if zn.is_finite()
                    && (zn - zc).abs() <= 4.0
                    && dyn_faults
                        .segment_crosses_fault_3d(
                            [il as f32, xl as f32, zc],
                            [ni as f32, nx as f32, zn],
                        )
                        .is_none()
                {
                    sum += zn * wt;
                    w += wt;
                }
            }
            z_smooth[il * n_xl + xl] = sum / w;
        }
    }

    // 1. Find local structural highs (strict minima in Z within 5x5 neighborhood)
    let mut peaks: Vec<(f32, usize, usize)> = Vec::new();
    for il in 2..(n_il - 2) {
        for xl in 2..(n_xl - 2) {
            let zc = z_smooth[il * n_xl + xl];
            if !zc.is_finite() {
                continue;
            }
            let mut is_min = true;
            let mut valid_nbs = 0usize;
            for di in -2isize..=2 {
                for dx in -2isize..=2 {
                    if di == 0 && dx == 0 {
                        continue;
                    }
                    let zn = z_smooth[((il as isize + di) as usize) * n_xl + (xl as isize + dx) as usize];
                    if !zn.is_finite() {
                        continue;
                    }
                    valid_nbs += 1;
                    if zn < zc - 1e-4 || (zn == zc && (di < 0 || (di == 0 && dx < 0))) {
                        is_min = false;
                        break;
                    }
                }
                if !is_min {
                    break;
                }
            }
            if is_min && valid_nbs >= 12 {
                peaks.push((zc, il, xl));
            }
        }
    }

    // Process shallowest crests first
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut owner = vec![u32::MAX; n_il * n_xl];
    struct ClosureCandidate {
        crest: [usize; 3],
        crest_z: f32,
        spill_z: f32,
        spill_grid: [usize; 3],
        cells: Vec<(usize, usize)>,
        fault_bounded: bool,
        bounding_faults: Vec<String>,
        touches_unclassified_gap: bool,
        grv_m3: f64,
        time_vol_ms_km2: f64,
        area_km2: f64,
    }
    let mut candidates: Vec<ClosureCandidate> = Vec::new();
    let cell_area_m2 = (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64);
    let is_time = survey.z_domain == ZDomain::TimeMs;
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64, // nominal 2000 m/s
    };

    for (pid, &(crest_z, cil, cxl)) in peaks.iter().enumerate() {
        if owner[cil * n_xl + cxl] != u32::MAX {
            continue;
        }
        let mut heap = BinaryHeap::new();
        let mut local_vis = HashSet::new();
        heap.push(FloodCell {
            z: crest_z,
            il: cil,
            xl: cxl,
        });
        local_vis.insert(cil * n_xl + cxl);

        let mut enclosed: Vec<(usize, usize)> = Vec::new();
        let mut spill_z = crest_z;
        let mut spill_grid = [cil, cxl, crest_z.round() as usize];
        let mut fault_bounded = false;
        let mut bounding_faults: Vec<String> = Vec::new();
        let mut touches_unclassified_gap = false;
        let mut spilled = false;

        let mut record_fault = |fname: &str| {
            fault_bounded = true;
            if !bounding_faults.iter().any(|s| s == fname) {
                bounding_faults.push(fname.to_string());
            }
        };

        while let Some(cur) = heap.pop() {
            // Check boundary / spill condition BEFORE admitting `cur` as enclosed!
            if cur.il == 0 || cur.il + 1 == n_il || cur.xl == 0 || cur.xl + 1 == n_xl {
                spill_z = cur.z;
                spill_grid = [cur.il, cur.xl, cur.z.round() as usize];
                spilled = true;
                break;
            }
            if owner[cur.il * n_xl + cur.xl] != u32::MAX {
                spill_z = cur.z;
                spill_grid = [cur.il, cur.xl, cur.z.round() as usize];
                spilled = true;
                break;
            }

            // Check if any neighbor drops off into a shallower basin (saddle spill!)
            let mut touches_shallower_outside = false;
            for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ni = (cur.il as isize + di) as usize;
                let nx = (cur.xl as isize + dx) as usize;
                let nidx = ni * n_xl + nx;
                let zn = z_smooth[nidx];

                // Explicit 3D fault crossing check between cur and neighbor
                if let Some(fi) = dyn_faults.segment_crosses_fault_3d(
                    [cur.il as f32, cur.xl as f32, cur.z],
                    [ni as f32, nx as f32, if zn.is_finite() { zn } else { cur.z }],
                ) {
                    record_fault(dyn_faults.fault_name(fi));
                    continue;
                }

                if !zn.is_finite() {
                    // Distinguish genuine FaultCutoff from non-fault gaps (dropouts/pinchouts/unconformities)!
                    if let Some((fi, _)) =
                        dyn_faults.nearest_fault_at(ni as f32, nx as f32, cur.z, 1.8)
                    {
                        record_fault(dyn_faults.fault_name(fi));
                    } else if has_term_grid
                        && horizon.termination_grid[nidx]
                            == crate::horizon::TerminationKind::FaultCutoff
                    {
                        let rid = horizon.termination_ref_ids.get(nidx).copied().unwrap_or(0);
                        let label = if rid > 0 {
                            horizon
                                .termination_labels
                                .get((rid - 1) as usize)
                                .map(String::as_str)
                                .unwrap_or("Mapped Fault")
                        } else {
                            "Mapped Fault"
                        };
                        record_fault(label);
                    } else {
                        // Unclassified or non-fault gap (dropout / truncation / salt cutout):
                        // do NOT mislabel as fault-bounded!
                        touches_unclassified_gap = true;
                    }
                    continue;
                }

                // Sharp structural throw scarp > 5.0 samples only counts as fault if faults list
                // is empty (implicit scarp) or a nearby fault exists.
                if (zn - cur.z).abs() > 5.0 {
                    if let Some((fi, _)) =
                        dyn_faults.nearest_fault_at(ni as f32, nx as f32, cur.z, 2.2)
                    {
                        record_fault(dyn_faults.fault_name(fi));
                    } else if faults.is_empty() {
                        record_fault("Unmapped Throw Scarp");
                    }
                    continue;
                }

                if !local_vis.contains(&nidx) {
                    if zn < cur.z - 0.05 {
                        // Water pouring over `cur` flows downhill into a distinct shallower basin!
                        touches_shallower_outside = true;
                        break;
                    }
                    local_vis.insert(nidx);
                    heap.push(FloodCell {
                        z: zn,
                        il: ni,
                        xl: nx,
                    });
                }
            }
            if touches_shallower_outside {
                spill_z = cur.z;
                spill_grid = [cur.il, cur.xl, cur.z.round() as usize];
                spilled = true;
                break;
            }

            enclosed.push((cur.il, cur.xl));
            if enclosed.len() >= (n_il * n_xl * 3) / 4 {
                spill_z = cur.z;
                spill_grid = [cur.il, cur.xl, cur.z.round() as usize];
                spilled = true;
                break;
            }
        }

        if !spilled {
            continue;
        }
        let relief = spill_z - crest_z;
        if relief < min_relief_samples.max(0.4) || enclosed.len() < min_cells.max(6) {
            continue;
        }

        let mut grv_m3 = 0.0f64;
        let mut time_vol_ms_km2 = 0.0f64;
        for &(il, xl) in &enclosed {
            owner[il * n_xl + xl] = pid as u32;
            let col_samp = (spill_z - z_smooth[il * n_xl + xl]).max(0.0) as f64;
            grv_m3 += col_samp * dz_m * cell_area_m2;
            time_vol_ms_km2 += (col_samp * survey.z.step as f64) * (cell_area_m2 / 1e6);
        }
        let area_km2 = (enclosed.len() as f64 * cell_area_m2) / 1e6;
        candidates.push(ClosureCandidate {
            crest: [cil, cxl, crest_z.round() as usize],
            crest_z,
            spill_z,
            spill_grid,
            cells: enclosed,
            fault_bounded,
            bounding_faults,
            touches_unclassified_gap,
            grv_m3,
            time_vol_ms_km2,
            area_km2,
        });
    }

    candidates.sort_by(|a, b| b.grv_m3.total_cmp(&a.grv_m3));
    candidates.truncate(max_closures.max(1));

    let unit = survey.z_domain.unit_label();
    let closure_col = default_color_for_structure_kind("Closure");
    let mut results = Vec::new();

    for (ci, cand) in candidates.into_iter().enumerate() {
        let boundary = trace_cell_region_outline(&cand.cells, n_il, n_xl);
        if boundary.len() < 3 {
            continue;
        }
        let poly_name = format!("{} Closure {}", horizon.name, ci + 1);
        let mut poly = Polygon3D::new(poly_name.clone(), "Closure", closure_col);
        poly.closed = true;
        poly.filled = true;
        let mut bmin = [usize::MAX, usize::MAX, usize::MAX];
        let mut bmax = [0usize, 0, 0];
        for (il, xl) in boundary {
            let z_v = z_smooth[il * n_xl + xl].min(cand.spill_z);
            poly.add_vertex(il as f32, xl as f32, z_v);
            bmin[0] = bmin[0].min(il);
            bmin[1] = bmin[1].min(xl);
            bmin[2] = bmin[2].min(cand.crest[2]);
            bmax[0] = bmax[0].max(il);
            bmax[1] = bmax[1].max(xl);
            bmax[2] = bmax[2].max(cand.spill_grid[2]);
        }

        let relief_phys = (cand.spill_z - cand.crest_z) * survey.z.step;
        let crest_phys = survey.z.start + cand.crest_z * survey.z.step;
        let spill_phys = survey.z.start + cand.spill_z * survey.z.step;
        let trap_type = if cand.fault_bounded {
            "Fault-Bounded Closure"
        } else if cand.touches_unclassified_gap {
            "Gap-Adjacent Structural High (Verify Seal)"
        } else {
            "4-Way Dip Closure"
        };
        let conf = (0.55
            + ((cand.spill_z - cand.crest_z) / 8.0).min(0.25)
            + (cand.area_km2 as f32 / 4.0).min(0.12)
            - if cand.touches_unclassified_gap && !cand.fault_bounded {
                0.15
            } else {
                0.0
            })
        .clamp(0.40, 0.95);

        let vol_str = if is_time {
            format!(
                "{:.2} ms·km² (~{:.2}M m³ @ nominal 2000 m/s TWT)",
                cand.time_vol_ms_km2,
                cand.grv_m3 / 1e6
            )
        } else {
            format!("GRV {:.2}M m³", cand.grv_m3 / 1e6)
        };
        let fault_note = if cand.bounding_faults.is_empty() {
            String::new()
        } else {
            format!(" bounded by [{}]", cand.bounding_faults.join(", "))
        };

        let st_id = start_structure_id + results.len();
        let mut st = GeologicalStructure::new(st_id, poly_name.clone(), "Closure", cand.crest);
        st.color = closure_col;
        st.status = StructureStatus::Proposed;
        st.confidence = conf;
        st.roi_min = bmin;
        st.roi_max = bmax;
        st.summary = format!(
            "{trap_type}{fault_note} on '{}': crest {crest_phys:.0} {unit} -> spill {spill_phys:.0} {unit} (relief {relief_phys:.1} {unit}), area {:.2} km², {vol_str}.",
            horizon.name, cand.area_km2
        );
        st.conclusion = if cand.fault_bounded {
            format!(
                "3-way / fault-bounded trap{fault_note} with {relief_phys:.1} {unit} relief; check cross-fault juxtaposition & fault seal before confirming."
            )
        } else if cand.touches_unclassified_gap {
            format!(
                "Structural high abutting an unpicked non-fault horizon gap ({relief_phys:.1} {unit} relief); verify whether gap is stratigraphic pinchout, truncation, or dropout."
            )
        } else {
            format!(
                "Independent 4-way dip closure with {relief_phys:.1} {unit} vertical relief; inspect amplitude/DHI conformance to the {spill_phys:.0} {unit} spill contour."
            )
        };
        let mut members = vec![
            GeometryRef::Polygon(poly_name),
            GeometryRef::Horizon(horizon.name.clone()),
            GeometryRef::RoiBox {
                min: bmin,
                max: bmax,
            },
        ];
        for fnm in &cand.bounding_faults {
            if faults.iter().any(|f| &f.name == fnm) {
                members.push(GeometryRef::Fault(fnm.clone()));
            }
        }
        st.members = members;
        st.related_structures = cand.bounding_faults;
        st.evidence = vec![
            EvidenceItem::detector(
                "Vertical Relief",
                format!("{relief_phys:.1} {unit} ({crest_phys:.0} -> {spill_phys:.0} {unit})"),
                Some(relief_phys),
            ),
            EvidenceItem::detector(
                "Trap Area & Volume",
                format!("{:.2} km² · {vol_str}", cand.area_km2),
                Some(cand.area_km2 as f32),
            ),
        ];
        st.provenance = format!("detect_horizon_closures_with_faults({})", horizon.name);
        results.push((poly, st));
    }

    results
}

/// Trace the exact non-self-intersecting outer boundary loop of a 2D cell region (including
/// concave, crescent, and L-shaped fault-bounded traps) via directed grid-edge walking +
/// collinear simplification.
fn trace_cell_region_outline(cells: &[(usize, usize)], n_il: usize, n_xl: usize) -> Vec<(usize, usize)> {
    let set: HashSet<(usize, usize)> = cells.iter().copied().collect();
    if set.is_empty() {
        return Vec::new();
    }
    // Build directed half-edges around the outer perimeter of unit squares [i, i+1] x [x, x+1]
    // keeping cell interior on the LEFT (CCW orientation).
    let mut adj: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for &(i, x) in &set {
        // Bottom edge (i, x) -> (i+1, x) if (i, x-1) is outside
        if x == 0 || !set.contains(&(i, x - 1)) {
            adj.entry((i, x)).or_default().push((i + 1, x));
        }
        // Right edge (i+1, x) -> (i+1, x+1) if (i+1, x) is outside
        if i + 1 >= n_il || !set.contains(&(i + 1, x)) {
            adj.entry((i + 1, x)).or_default().push((i + 1, x + 1));
        }
        // Top edge (i+1, x+1) -> (i, x+1) if (i, x+1) is outside
        if x + 1 >= n_xl || !set.contains(&(i, x + 1)) {
            adj.entry((i + 1, x + 1)).or_default().push((i, x + 1));
        }
        // Left edge (i, x+1) -> (i, x) if (i-1, x) is outside
        if i == 0 || !set.contains(&(i - 1, x)) {
            adj.entry((i, x + 1)).or_default().push((i, x));
        }
    }

    // Walk all closed boundary loops and pick the longest (outer perimeter, skipping interior holes)
    let mut best_loop: Vec<(usize, usize)> = Vec::new();
    let mut used: HashSet<((usize, usize), (usize, usize))> = HashSet::new();
    let starts: Vec<(usize, usize)> = adj.keys().copied().collect();
    for s in starts {
        let nexts = adj.get(&s).cloned().unwrap_or_default();
        for first_next in nexts {
            if used.contains(&(s, first_next)) {
                continue;
            }
            let mut cur_loop = vec![s];
            let mut prev = s;
            let mut cur = first_next;
            used.insert((prev, cur));
            let mut guard = 0usize;
            while cur != s && guard < set.len() * 4 + 8 {
                guard += 1;
                cur_loop.push(cur);
                let Some(cands) = adj.get(&cur) else {
                    break;
                };
                // Right-most turn preference at pinch vertices avoids figure-8 crossings
                let d_in = (cur.0 as isize - prev.0 as isize, cur.1 as isize - prev.1 as isize);
                let mut chosen: Option<(usize, usize)> = None;
                let mut best_turn = i32::MIN;
                for &nxt in cands {
                    if used.contains(&(cur, nxt)) {
                        continue;
                    }
                    let d_out = (nxt.0 as isize - cur.0 as isize, nxt.1 as isize - cur.1 as isize);
                    let cross = d_in.0 * d_out.1 - d_in.1 * d_out.0;
                    let dot = d_in.0 * d_out.0 + d_in.1 * d_out.1;
                    // Prefer turning right (cross < 0) > straight (dot > 0) > left (cross > 0)
                    let rank = if cross < 0 {
                        3
                    } else if dot > 0 {
                        2
                    } else {
                        1
                    };
                    if rank > best_turn {
                        best_turn = rank;
                        chosen = Some(nxt);
                    }
                }
                let Some(nxt) = chosen else {
                    break;
                };
                used.insert((cur, nxt));
                prev = cur;
                cur = nxt;
            }
            if cur == s && cur_loop.len() > best_loop.len() {
                best_loop = cur_loop;
            }
        }
    }

    if best_loop.len() < 3 {
        return Vec::new();
    }

    // Remove redundant collinear grid vertices & clamp to valid cell indices
    let m = best_loop.len();
    let mut corners = Vec::with_capacity(m);
    for k in 0..m {
        let p0 = best_loop[(k + m - 1) % m];
        let p1 = best_loop[k];
        let p2 = best_loop[(k + 1) % m];
        let d1 = (p1.0 as isize - p0.0 as isize, p1.1 as isize - p0.1 as isize);
        let d2 = (p2.0 as isize - p1.0 as isize, p2.1 as isize - p1.1 as isize);
        if d1 != d2 {
            corners.push((p1.0.min(n_il - 1), p1.1.min(n_xl - 1)));
        }
    }
    if corners.len() > 36 {
        let stride = (corners.len() as f64 / 32.0).max(1.0);
        let mut simplified = Vec::with_capacity(36);
        let mut pos = 0.0;
        while (pos as usize) < corners.len() {
            simplified.push(corners[pos as usize]);
            pos += stride;
        }
        corners = simplified;
    }
    corners
}

/// Multi-attribute seismic-only **Salt Diapir** detector combining:
/// 1. Low internal coherence / chaotic reflection disorder,
/// 2. Low internal reflectivity (seismic transparency),
/// 3. Vertical columnar persistence, and
/// 4. Flanking dip pull-up verification in the exterior halo.
#[allow(clippy::too_many_arguments)]
pub fn detect_salt_diapirs(
    raw_seismic: &VolumeBrick,
    coherence: Option<&VolumeBrick>,
    dip_mag: Option<&VolumeBrick>,
    survey: &SurvInfo,
    min_voxels: usize,
    max_bodies: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    if total == 0 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    // Global live RMS amplitude of raw seismic (excludes dead-zero water column & top/bottom mutes!)
    let mut ss = 0.0f64;
    let mut live_cnt = 0usize;
    for &v in &raw_seismic.data {
        if v.is_finite() && v.abs() > 1e-6 {
            ss += (v as f64) * (v as f64);
            live_cnt += 1;
        }
    }
    if live_cnt == 0 {
        return Vec::new();
    }
    let rms = (ss / live_cnt as f64).sqrt().max(1e-5) as f32;

    // Local vertical RMS envelope (±2 samples) & mute detection in parallel per inline slab
    let stride_il = n_xl * n_z;
    let mut local_env = vec![0.0f32; total];
    let mut raw_mute = vec![false; total];
    let mute_floor = 0.03 * rms;
    local_env
        .par_chunks_mut(stride_il)
        .zip(raw_mute.par_chunks_mut(stride_il))
        .enumerate()
        .for_each(|(il, (env_slab, mute_slab))| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw_seismic.data[il_off + tr_off..il_off + tr_off + n_z];
                for z in 0..n_z {
                    let z0 = z.saturating_sub(2);
                    let z1 = (z + 2).min(n_z - 1);
                    let mut sq = 0.0f32;
                    let mut c = 0.0f32;
                    for &v in &tr[z0..=z1] {
                        sq += v * v;
                        c += 1.0;
                    }
                    let env = (sq / c.max(1.0)).sqrt();
                    let loc = tr_off + z;
                    env_slab[loc] = env;
                    if env < mute_floor {
                        mute_slab[loc] = true;
                    }
                }
            }
        });
    // Vertically dilate dead/mute mask (±4 samples) in parallel per trace
    let mut near_mute = raw_mute.clone();
    near_mute
        .par_chunks_mut(n_z)
        .zip(raw_mute.par_chunks(n_z))
        .for_each(|(dst_tr, src_tr)| {
            for z in 0..n_z {
                if src_tr[z] {
                    let z0 = z.saturating_sub(4);
                    let z1 = (z + 4).min(n_z - 1);
                    dst_tr[z0..=z1].fill(true);
                }
            }
        });

    // Build salt likelihood score in [0, 1] (zeroed on dead/mute zones) in parallel per inline slab
    let mut score = vec![0.0f32; total];
    let has_coh = coherence.is_some_and(|c| c.data.len() == total);
    let coh_opt = coherence.filter(|_| has_coh);
    score
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, sc_slab)| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                for z in 0..n_z {
                    let loc = tr_off + z;
                    let id = il_off + loc;
                    if near_mute[id] {
                        continue;
                    }
                    let amp_norm = (local_env[id] / (rms * 1.15)).clamp(0.0, 1.5);
                    let transp = (1.0 - amp_norm).clamp(0.0, 1.0);
                    let disorder = if let Some(coh) = coh_opt {
                        (1.0 - coh.data[id].clamp(0.0, 1.0)).clamp(0.0, 1.0)
                    } else {
                        let c_val = raw_seismic.data[id];
                        let mut diff = 0.0f32;
                        let mut nb = 0.0f32;
                        for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let ni = il as isize + di;
                            let nx = xl as isize + dx;
                            if ni >= 0 && ni < n_il as isize && nx >= 0 && nx < n_xl as isize {
                                diff +=
                                    (c_val - raw_seismic.data[idx3(ni as usize, nx as usize, z)])
                                        .abs();
                                nb += 1.0;
                            }
                        }
                        if nb > 0.0 {
                            (diff / (nb * rms * 1.4)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    };
                    sc_slab[loc] = 0.62 * disorder + 0.38 * transp;
                }
            }
        });

    // True 3D smoothing (±2 vertical, ±1 lateral) in parallel per trace / inline slab
    let mut vert_sm = vec![0.0f32; total];
    vert_sm
        .par_chunks_mut(n_z)
        .zip(score.par_chunks(n_z))
        .for_each(|(dst_tr, src_tr)| {
            for z in 0..n_z {
                let z0 = z.saturating_sub(2);
                let z1 = (z + 2).min(n_z - 1);
                let mut s = 0.0f32;
                let mut c = 0.0f32;
                for &v in &src_tr[z0..=z1] {
                    s += v;
                    c += 1.0;
                }
                dst_tr[z] = s / c;
            }
        });
    let mut smooth = vec![0.0f32; total];
    smooth
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, sm_slab)| {
            let i0 = il.saturating_sub(1);
            let i1 = (il + 1).min(n_il - 1);
            for xl in 0..n_xl {
                let x0 = xl.saturating_sub(1);
                let x1 = (xl + 1).min(n_xl - 1);
                let tr_off = xl * n_z;
                let dst_tr = &mut sm_slab[tr_off..tr_off + n_z];
                let cnt = ((i1 - i0 + 1) * (x1 - x0 + 1)) as f32;
                let inv = 1.0 / cnt;
                for qi in i0..=i1 {
                    for qx in x0..=x1 {
                        let s_tr = &vert_sm[idx3(qi, qx, 0)..idx3(qi, qx, 0) + n_z];
                        for z in 0..n_z {
                            dst_tr[z] += s_tr[z];
                        }
                    }
                }
                for v in dst_tr.iter_mut() {
                    *v *= inv;
                }
            }
        });

    let mut live_sum = 0.0f64;
    let mut live_n = 0usize;
    for i in 0..total {
        if !near_mute[i] {
            live_sum += smooth[i] as f64;
            live_n += 1;
        }
    }
    if live_n == 0 {
        return Vec::new();
    }
    let mean = (live_sum / live_n as f64) as f32;
    let mut live_var = 0.0f64;
    for i in 0..total {
        if !near_mute[i] {
            live_var += ((smooth[i] - mean) as f64).powi(2);
        }
    }
    let std = (live_var / live_n as f64).max(1e-10).sqrt() as f32;
    // Absolute geophysical floor (>= 0.66) prevents fabricating salt in salt-free clastic basins!
    let thresh = (mean + 1.45 * std).clamp(0.66, 0.90);

    // Background dip magnitude over live voxels for flanking pull-up comparison
    let has_dip = dip_mag.is_some_and(|d| d.data.len() == total);
    let bg_dip = if let Some(dm) = dip_mag
        && has_dip
    {
        let mut ds = 0.0f64;
        for i in 0..total {
            if !near_mute[i] {
                ds += dm.data[i].abs() as f64;
            }
        }
        (ds / live_n as f64).max(1e-4) as f32
    } else {
        1.0
    };

    // Connected components (6-connected)
    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 = (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;
    let mut raw_bodies: Vec<(Geobody3D, f32, f32, f32)> = Vec::new(); // (body, flank_ratio, mean_coh, rms_ratio)
    let min_vox = min_voxels.max(25);
    let min_z_span = if n_z <= 32 { 6 } else { 10 };
    let salt_col = default_color_for_structure_kind("Salt Diapir");

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if visited[id] || near_mute[id] || smooth[id] < thresh {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));
                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sum_i = 0.0f64;
                let mut sum_x = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_sc = 0.0f64;
                let mut sum_coh = 0.0f64;
                let mut sum_env = 0.0f64;
                let mut peak = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let v = smooth[cid];
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sum_i += ci as f64;
                    sum_x += cx as f64;
                    sum_z += cz as f64;
                    sum_sc += v as f64;
                    if let Some(coh) = coherence
                        && has_coh
                    {
                        sum_coh += coh.data[cid].clamp(0.0, 1.0) as f64;
                    }
                    sum_env += local_env[cid] as f64;
                    peak = peak.max(v);

                    for (di, dx, dz) in [
                        (-1isize, 0isize, 0isize),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let ni = ci as isize + di;
                        let nx = cx as isize + dx;
                        let nz = cz as isize + dz;
                        if ni >= 0
                            && ni < n_il as isize
                            && nx >= 0
                            && nx < n_xl as isize
                            && nz >= 0
                            && nz < n_z as isize
                        {
                            let nid = idx3(ni as usize, nx as usize, nz as usize);
                            if !visited[nid] && !near_mute[nid] && smooth[nid] >= thresh {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                let z_span = bmax[2] - bmin[2] + 1;
                let h_span = (bmax[0] - bmin[0] + 1).max(bmax[1] - bmin[1] + 1);
                if voxels.len() < min_vox || z_span < min_z_span {
                    continue;
                }
                // Reject ultra-thin tabular sheets (e.g. a single noisy layer or unconformity) as salt diapirs
                if (z_span as f32) < (h_span as f32) * 0.25 && z_span < 12 {
                    continue;
                }

                let cnt = voxels.len() as f64;
                let mean_coh = if has_coh {
                    (sum_coh / cnt) as f32
                } else {
                    1.0 - (sum_sc / cnt) as f32
                };
                let rms_ratio = ((sum_env / cnt) as f32) / rms.max(1e-5);

                // Hard physical transparency & chaotic-core gate:
                // Reject dead-zero mute fringes (`rms_ratio < 0.045`), ordinary coherent reflectors,
                // or high-amplitude noisy zones!
                if has_coh && mean_coh > 0.42 {
                    continue;
                }
                if rms_ratio < 0.045 || rms_ratio > 0.62 {
                    continue;
                }

                // Measure flanking dip pull-up ratio AND host-rock coherence in exterior shell halo
                // (1-2 cells outside body). Real salt diapirs intrude structured, coherent host strata;
                // deep chaotic basement / noisy mute fringes sit inside low-coherence noise!
                let mut halo_dip = 0.0f64;
                let mut halo_dip_cnt = 0usize;
                let mut halo_coh = 0.0f64;
                let mut halo_coh_cnt = 0usize;
                let mut mute_touch = 0usize;
                let mut halo_total = 0usize;
                let mut footprint_cols = HashSet::<(usize, usize)>::new();
                let body_set: HashSet<(usize, usize, usize)> = voxels
                    .iter()
                    .map(|v| {
                        footprint_cols.insert((v[0] as usize, v[1] as usize));
                        (v[0] as usize, v[1] as usize, v[2] as usize)
                    })
                    .collect();
                let lateral_frac = footprint_cols.len() as f32 / (n_il * n_xl).max(1) as f32;
                // Reject huge horizontal boundary slabs (water column / top-mute / deep basement layers)
                if lateral_frac > 0.40 && (bmin[2] <= 2 || bmax[2] + 3 >= n_z) {
                    continue;
                }
                for &(vi, vx, vz) in &body_set {
                    for &(di, dx) in &[
                        (-2isize, 0isize),
                        (2, 0),
                        (0, -2),
                        (0, 2),
                        (-1, 0),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                    ] {
                        let hi = vi as isize + di;
                        let hx = vx as isize + dx;
                        if hi < 0 || hx < 0 || hi >= n_il as isize || hx >= n_xl as isize {
                            continue;
                        }
                        let (hiu, hxu) = (hi as usize, hx as usize);
                        if !body_set.contains(&(hiu, hxu, vz)) {
                            let hid = idx3(hiu, hxu, vz);
                            halo_total += 1;
                            if raw_mute[hid] {
                                mute_touch += 1;
                                continue;
                            }
                            if let Some(dm) = dip_mag
                                && has_dip
                            {
                                halo_dip += dm.data[hid].abs() as f64;
                                halo_dip_cnt += 1;
                            }
                            if let Some(coh) = coherence
                                && has_coh
                            {
                                halo_coh += coh.data[hid].clamp(0.0, 1.0) as f64;
                                halo_coh_cnt += 1;
                            }
                        }
                    }
                }
                // Reject mute-adjacent fringes (> 15% of halo touches dead zero mute)
                if halo_total > 0 && (mute_touch as f32 / halo_total as f32) > 0.15 {
                    continue;
                }
                // Reject chaotic blobs embedded in incoherent deep noise (host strata must be structured!)
                if has_coh && halo_coh_cnt > 0 && (halo_coh / halo_coh_cnt as f64) < 0.42 {
                    continue;
                }
                let flank_ratio = if halo_dip_cnt > 0 {
                    ((halo_dip / halo_dip_cnt as f64) as f32) / bg_dip
                } else {
                    1.0
                };

                // Mandatory structural confirmation when dip is available: require upturned flanks
                // (`flank_ratio >= 1.18`) UNLESS core is an unmistakable chaotic transparent column
                // (`mean_coh < 0.24 && rms_ratio < 0.32`) with coherent host strata (`halo_coh >= 0.45`).
                let extreme_transparent_core = mean_coh < 0.24 && rms_ratio < 0.32 && rms_ratio >= 0.05;
                if has_dip && flank_ratio < 1.18 && !extreme_transparent_core {
                    continue;
                }
                // Even without dip_mag, reject weak non-transparent blobs
                if !has_dip && !extreme_transparent_core && (mean_coh > 0.30 || rms_ratio > 0.45) {
                    continue;
                }

                let body = Geobody3D {
                    id: 0,
                    name: String::new(),
                    color: salt_col,
                    visible: true,
                    gross_rock_volume_m3: cnt * voxel_vol_m3,
                    centroid_grid: [(sum_i / cnt) as f32, (sum_x / cnt) as f32, (sum_z / cnt) as f32],
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_value: peak,
                    mean_value: (sum_sc / cnt) as f32,
                    snr: ((sum_sc / cnt) as f32 - mean) / std.max(1e-4),
                    voxels: voxels.into(),
                    provenance: "detect_salt_diapirs".into(),
                };
                raw_bodies.push((body, flank_ratio, mean_coh, rms_ratio));
            }
        }
    }

    raw_bodies.sort_by(|a, b| b.0.voxels.len().cmp(&a.0.voxels.len()));
    raw_bodies.truncate(max_bodies.max(1));

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::new();
    for (idx, (mut body, flank_ratio, mean_coh, rms_ratio)) in raw_bodies.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("Salt Diapir {}", idx + 1);
        body.id = gb_id;
        body.name = format!("{name} Body");

        let z0_phys = survey.z.value_at(body.bbox_min[2]);
        let z1_phys = survey.z.value_at(body.bbox_max[2]);
        let conf = (0.48
            + (body.mean_value - 0.55).clamp(0.0, 0.35) * 0.75
            + ((flank_ratio - 1.0).clamp(0.0, 1.0) * 0.20)
            + ((0.35 - rms_ratio).clamp(0.0, 0.35) * 0.35))
            .clamp(0.45, 0.94);

        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Salt Diapir",
            [
                body.centroid_grid[0].round() as usize,
                body.centroid_grid[1].round() as usize,
                body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = salt_col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Solid;
        st.confidence = conf;
        st.roi_min = body.bbox_min;
        st.roi_max = body.bbox_max;
        st.summary = format!(
            "Chaotic/transparent diapiric core ({} voxels) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: internal coherence {:.2}, amplitude {:.0}% RMS, flanking dip ratio {:.2}x.",
            body.voxels.len(),
            mean_coh,
            rms_ratio * 100.0,
            flank_ratio
        );
        st.conclusion = if flank_ratio >= 1.20 {
            format!("Diapiric salt/mobile-core candidate with {:.2}x upturned flanking dips & transparent chaotic interior — evaluate flank truncations and crestal traps.", flank_ratio)
        } else {
            "Strongly transparent, chaotic columnar core consistent with salt diapir or mobile shale — verify top-salt reflection & flanking truncation in 2D sections.".into()
        };
        st.members = vec![
            GeometryRef::Geobody(body.name.clone()),
            GeometryRef::RoiBox {
                min: body.bbox_min,
                max: body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem::detector(
                "Chaotic Transparent Core",
                format!(
                    "Coherence {:.2} · RMS ratio {:.2}x · Score {:.2} ({} voxels)",
                    mean_coh,
                    rms_ratio,
                    body.mean_value,
                    body.voxels.len()
                ),
                Some(body.mean_value),
            ),
            EvidenceItem::detector(
                "Flanking Dip Pull-Up",
                format!("3D shell halo dip ratio {:.2}x background", flank_ratio),
                Some(flank_ratio),
            ),
        ];
        st.provenance = "detect_salt_diapirs".into();
        results.push((body, st));
    }
    results
}

/// Optional structural context for falsification-gated DHI detection (checks flat-spot
/// cross-cutting against host bedding dip and conformance to interpreted closures).
#[derive(Clone, Copy, Default)]
pub struct DhiDetectContext<'a> {
    pub dip_il: Option<&'a VolumeBrick>,
    pub dip_xl: Option<&'a VolumeBrick>,
    pub closures: &'a [Polygon3D],
    /// When `true`, emit hard positive-polarity localized anomalies honestly tagged as
    /// `"Lithologic Amplitude Anomaly"` instead of discarding them.
    pub include_hard_lithology: bool,
}

/// Multi-DHI seismic-only **Gas Show / Bright Spot** detector combining:
/// 1. Localized high amplitude / envelope SNR (rejecting survey-wide stratigraphic markers & shallow mutes),
/// 2. Soft-kick / negative polarity reversal gate (rejecting hard coal/carbonate/seafloor peaks),
/// 3. Low-frequency shadow beneath the anomaly, and
/// 4. True cross-cutting basal flat-spot test (horizontal base vs dipping host strata).
#[allow(clippy::too_many_arguments)]
pub fn detect_gas_dhi_anomalies(
    raw_seismic: &VolumeBrick,
    envelope: Option<&VolumeBrick>,
    inst_freq: Option<&VolumeBrick>,
    survey: &SurvInfo,
    sigma_threshold: f32,
    min_voxels: usize,
    max_bodies: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    detect_gas_dhi_anomalies_gated(
        raw_seismic,
        envelope,
        inst_freq,
        &DhiDetectContext::default(),
        survey,
        sigma_threshold,
        min_voxels,
        max_bodies,
        start_geobody_id,
        start_structure_id,
    )
}

/// Falsification-gated DHI detector that checks polarity, lateral localization (rejecting
/// survey-wide coals/carbonates/seafloor), cross-cutting flat-spot geometry against local host
/// bedding dip, and structural closure conformance.
#[allow(clippy::too_many_arguments)]
pub fn detect_gas_dhi_anomalies_gated(
    raw_seismic: &VolumeBrick,
    envelope: Option<&VolumeBrick>,
    inst_freq: Option<&VolumeBrick>,
    ctx: &DhiDetectContext<'_>,
    survey: &SurvInfo,
    sigma_threshold: f32,
    min_voxels: usize,
    max_bodies: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    if total == 0 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    let has_env = envelope.is_some_and(|e| e.data.len() == total);
    let has_freq = inst_freq.is_some_and(|f| f.data.len() == total);

    // Build magnitude field (envelope if supplied, else |raw_seismic|) in parallel
    let mag: Vec<f32> = if let Some(env) = envelope
        && has_env
    {
        env.data.clone()
    } else {
        raw_seismic.data.par_iter().map(|v| v.abs()).collect()
    };

    // Parallel per-Z statistics over live non-mute samples
    let stride_il = n_xl * n_z;
    let z_pairs: Vec<(f64, usize)> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut s = 0.0f64;
            let mut c = 0usize;
            for il in 0..n_il {
                let il_off = il * stride_il;
                for xl in 0..n_xl {
                    let v = mag[il_off + xl * n_z + z];
                    if v.is_finite() && v > 1e-6 {
                        s += v as f64;
                        c += 1;
                    }
                }
            }
            (s, c)
        })
        .collect();
    let z_sum: Vec<f64> = z_pairs.iter().map(|p| p.0).collect();
    let z_cnt: Vec<usize> = z_pairs.iter().map(|p| p.1).collect();
    let sum_m: f64 = z_sum.iter().sum();
    let live_cnt: usize = z_cnt.iter().sum();
    if live_cnt == 0 {
        return Vec::new();
    }
    let mean = (sum_m / live_cnt as f64) as f32;
    let var_s: f64 = mag
        .par_iter()
        .filter(|&&v| v.is_finite() && v > 1e-6)
        .map(|&v| ((v - mean) as f64).powi(2))
        .sum();
    let std = (var_s / live_cnt as f64).max(1e-10).sqrt() as f32;
    let thresh = mean + sigma_threshold.max(1.8) * std;

    // Smoothed per-Z-level background magnitude so non-AGC depth gain doesn't flag normal deep beds!
    let mut z_bg = vec![mean; n_z];
    for z in 0..n_z {
        let z0 = z.saturating_sub(3);
        let z1 = (z + 3).min(n_z - 1);
        let mut s = 0.0f64;
        let mut c = 0usize;
        for kz in z0..=z1 {
            s += z_sum[kz];
            c += z_cnt[kz];
        }
        if c > 0 {
            z_bg[z] = (s / c as f64).max(mean as f64 * 0.35) as f32;
        }
    }

    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 = (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;
    let gas_col = default_color_for_structure_kind("Gas Show");
    let lith_col = [0.78, 0.72, 0.42, 0.85];
    let min_vox = min_voxels.max(10);
    let min_z_guard = if n_z > 24 { 3 } else { 1 };

    struct GasCandidate {
        body: Geobody3D,
        is_hard_lithology: bool,
        neg_frac: f32,
        freq_drop_ratio: f32,
        flatness: f32,
        host_dip_samples: f32,
        cross_cutting_flat_spot: bool,
        closure_overlap_frac: f32,
        dhi_score: f32,
    }
    let mut cands: Vec<GasCandidate> = Vec::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in min_z_guard..n_z.saturating_sub(1) {
                let id = idx3(il, xl, z);
                if visited[id] || mag[id] < thresh {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));
                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sum_i = 0.0f64;
                let mut sum_x = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_m = 0.0f64;
                let mut peak = 0.0f32;
                let mut neg_cnt = 0usize;
                let mut pos_cnt = 0usize;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let m = mag[cid];
                    let rv = raw_seismic.data[cid];
                    if rv < -thresh * 0.45 {
                        neg_cnt += 1;
                    } else if rv > thresh * 0.45 {
                        pos_cnt += 1;
                    }
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sum_i += ci as f64;
                    sum_x += cx as f64;
                    sum_z += cz as f64;
                    sum_m += m as f64;
                    peak = peak.max(m);

                    for (di, dx, dz) in [
                        (-1isize, 0isize, 0isize),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let ni = ci as isize + di;
                        let nx = cx as isize + dx;
                        let nz = cz as isize + dz;
                        if ni >= 0
                            && ni < n_il as isize
                            && nx >= 0
                            && nx < n_xl as isize
                            && nz >= min_z_guard as isize
                            && nz < n_z as isize
                        {
                            let nid = idx3(ni as usize, nx as usize, nz as usize);
                            if !visited[nid] && mag[nid] >= thresh {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                if voxels.len() < min_vox {
                    continue;
                }

                // Compute lateral footprint coverage: reject survey-wide continuous stratigraphic
                // reflectors (seafloor, chalk, regional coal seam) covering > 55% of survey!
                let mut col_max_z = std::collections::HashMap::<(u32, u32), u32>::new();
                for &[vi, vx, vz] in &voxels {
                    col_max_z
                        .entry((vi, vx))
                        .and_modify(|cur| *cur = (*cur).max(vz))
                        .or_insert(vz);
                }
                let footprint_frac = col_max_z.len() as f32 / (n_il * n_xl).max(1) as f32;
                if footprint_frac > 0.55 {
                    continue;
                }

                let cnt = voxels.len() as f64;
                let signed_tot = (neg_cnt + pos_cnt).max(1) as f32;
                let neg_frac = neg_cnt as f32 / signed_tot;

                // Soft-kick polarity dominance gate: hard positive or balanced mixed-polarity reflections
                // (coal/carbonate/basalt/normal stratigraphic tuning) MUST NOT be labeled as Gas DHI!
                let is_hard_lithology = neg_frac < 0.55;
                if is_hard_lithology && !ctx.include_hard_lithology {
                    continue;
                }

                // Evaluate low-frequency shadow below vs above body footprint
                let mut f_above = 0.0f64;
                let mut c_above = 0usize;
                let mut f_below = 0.0f64;
                let mut c_below = 0usize;
                let z_above0 = bmin[2].saturating_sub(8);
                let z_above1 = bmin[2].saturating_sub(1);
                let z_below0 = (bmax[2] + 1).min(n_z - 1);
                let z_below1 = (bmax[2] + 8).min(n_z - 1);

                for &(ti_u, tx_u) in col_max_z.keys() {
                    let (ti, tx) = (ti_u as usize, tx_u as usize);
                    if let Some(ifr) = inst_freq
                        && has_freq
                    {
                        for tz in z_above0..=z_above1 {
                            f_above += ifr.data[idx3(ti, tx, tz)].abs() as f64;
                            c_above += 1;
                        }
                        for tz in z_below0..=z_below1 {
                            f_below += ifr.data[idx3(ti, tx, tz)].abs() as f64;
                            c_below += 1;
                        }
                    } else {
                        let mut zc_a = 0usize;
                        for tz in z_above0..z_above1 {
                            if raw_seismic.data[idx3(ti, tx, tz)] * raw_seismic.data[idx3(ti, tx, tz + 1)] < 0.0 {
                                zc_a += 1;
                            }
                        }
                        if z_above1 > z_above0 {
                            f_above += zc_a as f64 / (z_above1 - z_above0) as f64;
                            c_above += 1;
                        }
                        let mut zc_b = 0usize;
                        for tz in z_below0..z_below1 {
                            if raw_seismic.data[idx3(ti, tx, tz)] * raw_seismic.data[idx3(ti, tx, tz + 1)] < 0.0 {
                                zc_b += 1;
                            }
                        }
                        if z_below1 > z_below0 {
                            f_below += zc_b as f64 / (z_below1 - z_below0) as f64;
                            c_below += 1;
                        }
                    }
                }
                let mean_fa = if c_above > 0 { f_above / c_above as f64 } else { 1.0 }.max(1e-4);
                let mean_fb = if c_below > 0 { f_below / c_below as f64 } else { mean_fa };
                let freq_drop_ratio = (1.0 - (mean_fb / mean_fa)).clamp(-0.5, 1.0) as f32;

                // Evaluate basal flat-spot horizontality AND compare against host bedding dip!
                // A flat bed inside flat strata is NOT a flat-spot GWC; a true flat spot MUST
                // cross-cut dipping host strata!
                let base_zs: Vec<f32> = col_max_z.values().map(|&bz| bz as f32).collect();
                let b_mean = base_zs.iter().sum::<f32>() / base_zs.len().max(1) as f32;
                let b_std = (base_zs.iter().map(|z| (z - b_mean).powi(2)).sum::<f32>()
                    / base_zs.len().max(1) as f32)
                    .sqrt();
                let flatness = (1.0 / (1.0 + b_std * 0.85)).clamp(0.0, 1.0);

                let host_dip_samples = if let (Some(dil), Some(dxl)) = (ctx.dip_il, ctx.dip_xl) {
                    let mut d_sum = 0.0f64;
                    let mut d_cnt = 0usize;
                    let hi0 = bmin[0].saturating_sub(3);
                    let hi1 = (bmax[0] + 3).min(n_il - 1);
                    let hx0 = bmin[1].saturating_sub(3);
                    let hx1 = (bmax[1] + 3).min(n_xl - 1);
                    let zc_i = ((bmin[2] + bmax[2]) / 2).min(n_z - 1);
                    for hi in hi0..=hi1 {
                        for hx in hx0..=hx1 {
                            if col_max_z.contains_key(&(hi as u32, hx as u32)) {
                                continue;
                            }
                            let pi = dil.get(hi, hx, zc_i);
                            let px = dxl.get(hi, hx, zc_i);
                            if pi.is_finite() && px.is_finite() {
                                d_sum += pi.hypot(px) as f64;
                                d_cnt += 1;
                            }
                        }
                    }
                    if d_cnt > 0 { (d_sum / d_cnt as f64) as f32 } else { 0.0 }
                } else {
                    0.0
                };
                let cross_cutting_flat_spot = flatness >= 0.72 && host_dip_samples >= 0.18;

                // Structural closure conformance check
                let closure_overlap_frac = if !ctx.closures.is_empty() && !col_max_z.is_empty() {
                    let inside = col_max_z
                        .keys()
                        .filter(|&&(ci, cx)| {
                            ctx.closures
                                .iter()
                                .any(|p| p.contains_il_xl(ci as f32, cx as f32))
                        })
                        .count();
                    inside as f32 / col_max_z.len() as f32
                } else {
                    0.0
                };

                let body_mean = sum_m as f32 / cnt as f32;
                let snr = body_mean / mean.max(1e-5);
                // Compare against its own depth-level lateral background (eliminates non-AGC depth gain!)
                let mut z_bg_sum = 0.0f64;
                for &[_, _, vz] in &voxels {
                    z_bg_sum += z_bg[(vz as usize).min(n_z - 1)] as f64;
                }
                let local_z_bg = (z_bg_sum / cnt).max(1e-5) as f32;
                let z_local_snr = body_mean / local_z_bg;
                if snr < 2.2 || z_local_snr < 2.15 {
                    continue;
                }
                let dhi_score = (0.35 * ((snr - 1.8) / 4.0).clamp(0.0, 1.0)
                    + 0.25 * neg_frac.clamp(0.0, 1.0)
                    + 0.15 * freq_drop_ratio.max(0.0)
                    + 0.15 * if cross_cutting_flat_spot { 1.0 } else { 0.0 }
                    + 0.10 * closure_overlap_frac)
                    .clamp(0.32, 0.95);

                let body = Geobody3D {
                    id: 0,
                    name: String::new(),
                    color: if is_hard_lithology { lith_col } else { gas_col },
                    visible: true,
                    gross_rock_volume_m3: cnt * voxel_vol_m3,
                    centroid_grid: [(sum_i / cnt) as f32, (sum_x / cnt) as f32, (sum_z / cnt) as f32],
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_value: peak,
                    mean_value: (sum_m / cnt) as f32,
                    snr,
                    voxels: voxels.into(),
                    provenance: "detect_gas_dhi_anomalies_gated".into(),
                };
                cands.push(GasCandidate {
                    body,
                    is_hard_lithology,
                    neg_frac,
                    freq_drop_ratio,
                    flatness,
                    host_dip_samples,
                    cross_cutting_flat_spot,
                    closure_overlap_frac,
                    dhi_score,
                });
            }
        }
    }

    cands.sort_by(|a, b| {
        let sa = a.dhi_score * (a.body.voxels.len() as f32).sqrt() * if a.is_hard_lithology { 0.4 } else { 1.0 };
        let sb = b.dhi_score * (b.body.voxels.len() as f32).sqrt() * if b.is_hard_lithology { 0.4 } else { 1.0 };
        sb.total_cmp(&sa)
    });
    cands.truncate(max_bodies.max(1));

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::new();
    for (idx, mut c) in cands.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let (name, kind, col) = if c.is_hard_lithology {
            (
                format!("Hard Amplitude Anomaly {}", idx + 1),
                "Amplitude Anomaly",
                lith_col,
            )
        } else {
            (format!("Gas DHI {}", idx + 1), "Gas Show", gas_col)
        };
        c.body.id = gb_id;
        c.body.name = format!("{name} Body");

        let z0_phys = survey.z.value_at(c.body.bbox_min[2]);
        let z1_phys = survey.z.value_at(c.body.bbox_max[2]);
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            kind,
            [
                c.body.centroid_grid[0].round() as usize,
                c.body.centroid_grid[1].round() as usize,
                c.body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = col;
        st.status = StructureStatus::Proposed;
        st.confidence = c.dhi_score;
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "{} (SNR {:.1}x, {} voxels) at Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: soft-kick {:.0}%, freq-shadow {:+.0}%, cross-cutting flat spot: {}, closure overlap {:.0}%.",
            if c.is_hard_lithology {
                "Localized hard-polarity amplitude anomaly (non-DHI)"
            } else {
                "Localized soft-kick amplitude anomaly"
            },
            c.body.snr,
            c.body.voxels.len(),
            c.neg_frac * 100.0,
            c.freq_drop_ratio * 100.0,
            if c.cross_cutting_flat_spot { "YES" } else { "no" },
            c.closure_overlap_frac * 100.0
        );
        st.conclusion = if c.is_hard_lithology {
            "Hard positive-polarity amplitude anomaly — consistent with lithologic contrast (carbonate, coal, cemented sand, or igneous sill) rather than soft gas sand.".into()
        } else if c.cross_cutting_flat_spot {
            "Soft-kick bright spot with horizontal base cross-cutting dipping host strata — high-priority candidate hydrocarbon/water contact; verify AVO and closure fit.".into()
        } else if c.neg_frac >= 0.35 && c.freq_drop_ratio > 0.08 && c.closure_overlap_frac >= 0.40 {
            "Multi-indicator gas DHI candidate (soft polarity + low-frequency shadow + structural closure conformance); verify against coal/tuning alternatives.".into()
        } else {
            format!(
                "Localized soft-kick bright spot (basal flatness {:.0}%, host dip {:.2} samp/trc — NOT confirmed cross-cutting flat spot); distinguish gas charge from low-impedance shale/coal tuning.",
                c.flatness * 100.0,
                c.host_dip_samples
            )
        };
        st.members = vec![
            GeometryRef::Geobody(c.body.name.clone()),
            GeometryRef::RoiBox {
                min: c.body.bbox_min,
                max: c.body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem::detector(
                "Bright Spot SNR",
                format!("{:.2}x background ({} voxels)", c.body.snr, c.body.voxels.len()),
                Some(c.body.snr),
            ),
            EvidenceItem::detector(
                "DHI Falsification Gate",
                format!(
                    "Soft-kick {:.0}% · Low-freq shadow {:+.0}% · Cross-cutting flat spot: {} · Closure conformance {:.0}%",
                    c.neg_frac * 100.0,
                    c.freq_drop_ratio * 100.0,
                    if c.cross_cutting_flat_spot { "yes" } else { "no" },
                    c.closure_overlap_frac * 100.0
                ),
                Some(c.dhi_score),
            ),
        ];
        st.provenance = "detect_gas_dhi_anomalies_gated".into();
        results.push((c.body, st));
    }

    results
}

/// Configuration for falsification-gated 3D seismic Channel & Incised-Valley detection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelDetectParams {
    /// Lateral per-Z-slice z-score threshold on the composite Sweetness / Curvature channel score.
    pub sigma_threshold: f32,
    /// Minimum 6-connected 3D voxel count for a candidate channel geobody.
    pub min_voxels: usize,
    /// Maximum number of ranked channel systems to emit.
    pub max_channels: usize,
    /// Minimum 2D planform PCA major/minor axis ratio (rejects equant blobs / bright spots).
    pub min_aspect_ratio: f32,
    /// Maximum planform survey area fraction (rejects regional stratigraphic sheet reflectors).
    pub max_area_fraction: f32,
    /// Maximum vertical span fraction of the survey (rejects steep vertical faults/chimneys).
    pub max_z_fraction: f32,
    /// Minimum ratio of horizontal length (bins) to vertical thickness (samples).
    pub min_lateral_to_z_ratio: f32,
    pub start_geobody_id: usize,
    pub start_structure_id: usize,
}

impl Default for ChannelDetectParams {
    fn default() -> Self {
        Self {
            sigma_threshold: 1.65,
            min_voxels: 24,
            max_channels: 4,
            min_aspect_ratio: 1.8,
            max_area_fraction: 0.35,
            max_z_fraction: 0.32,
            min_lateral_to_z_ratio: 1.5,
            start_geobody_id: 0,
            start_structure_id: 1,
        }
    }
}

/// Multi-attribute inputs for 3D fluvial / submarine channel & incised-valley detection.
#[derive(Clone, Copy)]
pub struct ChannelDetectInputs<'a> {
    /// Raw or conditioned 3D seismic amplitude volume (required for mute gating & fallback envelope).
    pub seismic: &'a VolumeBrick,
    /// Optional Sweetness cube (`Envelope / sqrt(|InstFreq|)`; Hart 2008 classic channel attribute).
    pub sweetness: Option<&'a VolumeBrick>,
    /// Optional Structure-Tensor Coherence cube (`0..1`, enhances channel-margin contrast).
    pub coherence: Option<&'a VolumeBrick>,
    /// Optional Most-Negative 3D Principal Curvature (`k_neg`, negative in concave channel thalwegs).
    pub curvature_neg: Option<&'a VolumeBrick>,
    /// Existing 3D geobodies (e.g. Salt Diapirs) to exclude from channel extraction.
    pub exclude_geobodies: &'a [Geobody3D],
}

impl<'a> ChannelDetectInputs<'a> {
    pub fn new(seismic: &'a VolumeBrick) -> Self {
        Self {
            seismic,
            sweetness: None,
            coherence: None,
            curvature_neg: None,
            exclude_geobodies: &[],
        }
    }
}

/// Falsification-gated 3D **Channel & Incised-Valley** detector combining:
/// 1. Per-Z-level laterally normalized Sweetness (or local RMS envelope) to highlight sand-filled
///    channels while rejecting regional flat sheet reflectors and vertical attenuation bias,
/// 2. Optional Most-Negative 3D Curvature (`k_neg < 0`) to reinforce concave channel thalwegs,
/// 3. Optional Coherence margin contrast along channel banks, and
/// 4. Strict morphometric falsification gates (thin stratigraphic Z profile, elongated 2D PCA
///    planform, localized survey footprint) plus ordered 3D thalweg centerline & sinuosity extraction.
///
/// Returns `(Geobody3D, centerline Polygon3D, GeologicalStructure)` per verified channel system.
pub fn detect_channels(
    inputs: &ChannelDetectInputs<'_>,
    survey: &SurvInfo,
    params: &ChannelDetectParams,
) -> Vec<(Geobody3D, Polygon3D, GeologicalStructure)> {
    let raw = inputs.seismic;
    let (n_il, n_xl, n_z) = (raw.layout.n_il, raw.layout.n_xl, raw.layout.n_z);
    let total = n_il * n_xl * n_z;
    if total == 0 || params.max_channels == 0 || n_il < 4 || n_xl < 4 || n_z < 4 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    // 1. Live RMS & dead/mute guard (prevents water-column / bottom-mute edges masquerading as channels)
    let mut ss = 0.0f64;
    let mut live_cnt = 0usize;
    for &v in &raw.data {
        if v.is_finite() && v.abs() > 1e-6 {
            ss += (v as f64) * (v as f64);
            live_cnt += 1;
        }
    }
    if live_cnt == 0 {
        return Vec::new();
    }
    let rms = (ss / live_cnt as f64).sqrt().max(1e-5) as f32;
    let mute_floor = 0.03 * rms;

    let has_sweet = inputs
        .sweetness
        .is_some_and(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);
    let has_coh = inputs
        .coherence
        .is_some_and(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);
    let has_kneg = inputs
        .curvature_neg
        .is_some_and(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);

    let stride_il = n_xl * n_z;
    let mut energy = vec![0.0f32; total];
    let mut raw_mute = vec![false; total];
    let sweet_opt = inputs.sweetness.filter(|_| has_sweet);
    energy
        .par_chunks_mut(stride_il)
        .zip(raw_mute.par_chunks_mut(stride_il))
        .enumerate()
        .for_each(|(il, (e_slab, m_slab))| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw.data[il_off + tr_off..il_off + tr_off + n_z];
                for z in 0..n_z {
                    let z0 = z.saturating_sub(2);
                    let z1 = (z + 2).min(n_z - 1);
                    let mut sq = 0.0f32;
                    let mut c = 0.0f32;
                    for &v in &tr[z0..=z1] {
                        if v.is_finite() {
                            sq += v * v;
                            c += 1.0;
                        }
                    }
                    let loc_env = (sq / c.max(1.0)).sqrt();
                    let loc_idx = tr_off + z;
                    if loc_env < mute_floor {
                        m_slab[loc_idx] = true;
                    }
                    e_slab[loc_idx] = if let Some(sw) = sweet_opt {
                        let sv = sw.data[il_off + loc_idx];
                        if sv.is_finite() { sv.max(0.0) } else { 0.0 }
                    } else {
                        loc_env
                    };
                }
            }
        });

    // Dilate mute mask vertically (±3) in parallel per trace and mask out excluded geobodies
    let mut masked = raw_mute.clone();
    masked
        .par_chunks_mut(n_z)
        .zip(raw_mute.par_chunks(n_z))
        .for_each(|(dst_tr, src_tr)| {
            for z in 0..n_z {
                if src_tr[z] {
                    let z0 = z.saturating_sub(3);
                    let z1 = (z + 3).min(n_z - 1);
                    dst_tr[z0..=z1].fill(true);
                }
            }
        });
    for gb in inputs.exclude_geobodies {
        for &[gi, gx, gz] in &gb.voxels {
            let (gi, gx, gz) = (gi as usize, gx as usize, gz as usize);
            if gi < n_il && gx < n_xl && gz < n_z {
                masked[idx3(gi, gx, gz)] = true;
            }
        }
    }

    // 2. Per-Z-level lateral z-score normalization (eliminates depth gain & flat regional sheets!)
    let kneg_opt = inputs.curvature_neg.filter(|_| has_kneg);
    let coh_opt = inputs.coherence.filter(|_| has_coh);

    // Parallel per-Z statistics pass: returns (mean_e, std_e, valid_e, mean_k, std_k, valid_k)
    let z_stats: Vec<(f32, f32, bool, f32, f32, bool)> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut s_e = 0.0f64;
            let mut s_k = 0.0f64;
            let mut cnt = 0usize;
            for il in 0..n_il {
                let il_off = il * stride_il;
                for xl in 0..n_xl {
                    let id = il_off + xl * n_z + z;
                    if masked[id] {
                        continue;
                    }
                    s_e += energy[id] as f64;
                    if let Some(kn) = kneg_opt {
                        let kv = kn.data[id];
                        if kv.is_finite() {
                            s_k += (-kv).max(0.0) as f64;
                        }
                    }
                    cnt += 1;
                }
            }
            if cnt < 16 {
                return (0.0, 1.0, false, 0.0, 1.0, false);
            }
            let mean_e = (s_e / cnt as f64) as f32;
            let mean_k = (s_k / cnt as f64) as f32;
            let mut var_e = 0.0f64;
            let mut var_k = 0.0f64;
            for il in 0..n_il {
                let il_off = il * stride_il;
                for xl in 0..n_xl {
                    let id = il_off + xl * n_z + z;
                    if masked[id] {
                        continue;
                    }
                    let de = energy[id] - mean_e;
                    var_e += (de as f64) * (de as f64);
                    if let Some(kn) = kneg_opt {
                        let kv = kn.data[id];
                        if kv.is_finite() {
                            let dk = (-kv).max(0.0) - mean_k;
                            var_k += (dk as f64) * (dk as f64);
                        }
                    }
                }
            }
            let std_e = (var_e / cnt as f64).sqrt() as f32;
            let std_k = (var_k / cnt as f64).sqrt() as f32;
            let min_meaningful_std = (mean_e * 0.08).max(1e-4);
            let valid_e = std_e >= min_meaningful_std;
            let valid_k = has_kneg && std_k >= 1e-4;
            (mean_e, std_e.max(1e-5), valid_e, mean_k, std_k.max(1e-5), valid_k)
        })
        .collect();

    let slice_bg_mean: Vec<f32> = z_stats.iter().map(|s| s.0).collect();

    // Cache-friendly parallel [il][xl][z] score evaluation pass
    let mut score = vec![0.0f32; total];
    score
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, sc_slab)| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                for z in 0..n_z {
                    let (mean_e, std_e, valid_e, mean_k, std_k, valid_k) = z_stats[z];
                    if !valid_e && !valid_k {
                        continue;
                    }
                    let loc_idx = tr_off + z;
                    let id = il_off + loc_idx;
                    if masked[id] {
                        continue;
                    }
                    let ze = if valid_e {
                        ((energy[id] - mean_e) / std_e).max(0.0)
                    } else {
                        0.0
                    };
                    let zk = if valid_k
                        && let Some(kn) = kneg_opt
                    {
                        let kv = kn.data[id];
                        if kv.is_finite() {
                            (((-kv).max(0.0) - mean_k) / std_k).max(0.0)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let coh_edge = if let Some(coh) = coh_opt {
                        let c_here = coh.data[id].clamp(0.0, 1.0);
                        let mut min_nb = c_here;
                        for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let ni = il as isize + di;
                            let nx = xl as isize + dx;
                            if ni >= 0 && ni < n_il as isize && nx >= 0 && nx < n_xl as isize {
                                min_nb = min_nb.min(
                                    coh.data[idx3(ni as usize, nx as usize, z)].clamp(0.0, 1.0),
                                );
                            }
                        }
                        ((1.0 - min_nb) * 0.35).clamp(0.0, 0.35)
                    } else {
                        0.0
                    };
                    let base = if valid_e && valid_k {
                        (0.72 * ze + 0.28 * zk).max(0.88 * ze)
                    } else if valid_e {
                        ze
                    } else {
                        zk * 0.85
                    };
                    sc_slab[loc_idx] = if base > 0.5 { base + coh_edge } else { base };
                }
            }
        });

    // 3. Extract 6-connected 3D components above sigma_threshold and apply channel morphometric oracles
    let thr = params.sigma_threshold.max(1.1);
    let min_vox = params.min_voxels.max(12);
    let min_z_guard = if n_z > 20 { 2 } else { 1 };
    let area_total = (n_il * n_xl) as f32;
    let bin_il = survey.inline_bin_size.max(1.0);
    let bin_xl = survey.crossline_bin_size.max(1.0);
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => (survey.z.step as f64) * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 = (bin_il as f64) * (bin_xl as f64) * dz_m;

    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();

    struct ChannelCandidate {
        voxels: Vec<[u32; 3]>,
        bbox_min: [usize; 3],
        bbox_max: [usize; 3],
        centroid: [f32; 3],
        peak_score: f32,
        mean_score: f32,
        snr: f32,
        grv_m3: f64,
        centerline: Vec<[f32; 3]>,
        aspect_ratio: f32,
        sinuosity: f32,
        length_m: f32,
        width_m: f32,
        thickness_phys: f32,
        azimuth_deg: f32,
        rank_score: f32,
    }
    let mut candidates: Vec<ChannelCandidate> = Vec::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in min_z_guard..n_z.saturating_sub(min_z_guard) {
                let sid = idx3(il, xl, z);
                if visited[sid] || masked[sid] || score[sid] < thr {
                    continue;
                }
                visited[sid] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sum_i = 0.0f64;
                let mut sum_x = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_sc = 0.0f64;
                let mut sum_snr = 0.0f64;
                let mut peak_sc = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let sc = score[cid];
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sum_i += ci as f64;
                    sum_x += cx as f64;
                    sum_z += cz as f64;
                    sum_sc += sc as f64;
                    let bg = slice_bg_mean[cz].max(1e-5);
                    sum_snr += (energy[cid] / bg) as f64;
                    if sc > peak_sc {
                        peak_sc = sc;
                    }

                    for (di, dx, dz) in [
                        (-1isize, 0isize, 0isize),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let ni = ci as isize + di;
                        let nx = cx as isize + dx;
                        let nz = cz as isize + dz;
                        if ni >= 0
                            && ni < n_il as isize
                            && nx >= 0
                            && nx < n_xl as isize
                            && nz >= min_z_guard as isize
                            && nz < (n_z.saturating_sub(min_z_guard)) as isize
                        {
                            let nid = idx3(ni as usize, nx as usize, nz as usize);
                            if !visited[nid] && !masked[nid] && score[nid] >= thr {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                if voxels.len() < min_vox {
                    continue;
                }

                // Gate A: Vertical thickness (reject deep vertical chimneys, diapirs, or fault planes)
                let z_span = bmax[2] - bmin[2] + 1;
                let max_z_allowed = ((n_z as f32) * params.max_z_fraction).max(8.0);
                if (z_span as f32) > max_z_allowed {
                    continue;
                }

                // Aggregate 2D planform footprint cells `(il, xl)` with score-weighted mean Z
                let mut cell_map: std::collections::HashMap<(usize, usize), (f64, f64)> =
                    std::collections::HashMap::new();
                for &[vi, vx, vz] in &voxels {
                    let w = score[idx3(vi as usize, vx as usize, vz as usize)].max(0.1) as f64;
                    let entry = cell_map.entry((vi as usize, vx as usize)).or_insert((0.0, 0.0));
                    entry.0 += (vz as f64) * w;
                    entry.1 += w;
                }
                let footprint_cnt = cell_map.len();
                if footprint_cnt < 10 {
                    continue;
                }

                // Gate B: Localized footprint (reject survey-wide sheet beds!)
                let area_frac = footprint_cnt as f32 / area_total.max(1.0);
                if area_frac > params.max_area_fraction {
                    continue;
                }

                // Gate C: 2D PCA elongation on physical planform `(x_m, y_m)`
                let mut mx = 0.0f64;
                let mut my = 0.0f64;
                for &(ci, cx) in cell_map.keys() {
                    mx += (ci as f64) * (bin_il as f64);
                    my += (cx as f64) * (bin_xl as f64);
                }
                mx /= footprint_cnt as f64;
                my /= footprint_cnt as f64;

                let mut cxx = 0.0f64;
                let mut cxy = 0.0f64;
                let mut cyy = 0.0f64;
                for &(ci, cx) in cell_map.keys() {
                    let dx = (ci as f64) * (bin_il as f64) - mx;
                    let dy = (cx as f64) * (bin_xl as f64) - my;
                    cxx += dx * dx;
                    cxy += dx * dy;
                    cyy += dy * dy;
                }
                cxx /= footprint_cnt as f64;
                cxy /= footprint_cnt as f64;
                cyy /= footprint_cnt as f64;

                let trace = cxx + cyy;
                let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
                let lam1 = (0.5 * (trace + disc)).max(1e-4);
                let lam2 = (0.5 * (trace - disc)).max(1e-4);
                let aspect_ratio = (lam1 / lam2).sqrt() as f32;
                if aspect_ratio < params.min_aspect_ratio {
                    continue;
                }

                // Principal axis unit vector `(vx, vy)` in physical meters
                let (ev_x, ev_y) = if cxy.abs() > 1e-8 {
                    let vx = lam1 - cyy;
                    let vy = cxy;
                    let norm = (vx * vx + vy * vy).sqrt().max(1e-8);
                    (vx / norm, vy / norm)
                } else if cxx >= cyy {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                };

                // Project footprint onto principal axis `u` to measure span & trace meandering centerline
                let mut u_min = f64::INFINITY;
                let mut u_max = f64::NEG_INFINITY;
                let mut projected: Vec<(f64, usize, usize, f32, f64)> =
                    Vec::with_capacity(footprint_cnt);
                for (&(ci, cx), &(z_sum_w, w_sum)) in &cell_map {
                    let px_m = (ci as f64) * (bin_il as f64) - mx;
                    let py_m = (cx as f64) * (bin_xl as f64) - my;
                    let u = px_m * ev_x + py_m * ev_y;
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    let z_mean = (z_sum_w / w_sum.max(1e-6)) as f32;
                    projected.push((u, ci, cx, z_mean, w_sum));
                }
                let major_span_m = (u_max - u_min) as f32;
                let avg_bin_m = 0.5 * (bin_il + bin_xl);
                let major_span_bins = major_span_m / avg_bin_m.max(1.0);
                // Gate D: Thin stratigraphic ribbon vs vertical thickness
                if major_span_bins / (z_span as f32) < params.min_lateral_to_z_ratio {
                    continue;
                }

                // Trace ordered 3D thalweg centerline by binning along `u`
                let n_bins = ((major_span_bins / 1.5).round() as usize).clamp(5, 36);
                let bin_w = ((u_max - u_min) / (n_bins as f64)).max(1e-5);
                let mut bins: Vec<(f64, f64, f64, f64)> = vec![(0.0, 0.0, 0.0, 0.0); n_bins];
                for &(u, ci, cx, zm, w) in &projected {
                    let b = (((u - u_min) / bin_w).floor() as usize).min(n_bins - 1);
                    bins[b].0 += (ci as f64) * w;
                    bins[b].1 += (cx as f64) * w;
                    bins[b].2 += (zm as f64) * w;
                    bins[b].3 += w;
                }
                let centerline: Vec<[f32; 3]> = bins
                    .into_iter()
                    .filter(|b| b.3 > 0.0)
                    .map(|(si, sx, sz, sw)| [(si / sw) as f32, (sx / sw) as f32, (sz / sw) as f32])
                    .collect();
                if centerline.len() < 3 {
                    continue;
                }

                let mut path_len_m = 0.0f32;
                for w in centerline.windows(2) {
                    let di = (w[1][0] - w[0][0]) * bin_il;
                    let dx = (w[1][1] - w[0][1]) * bin_xl;
                    path_len_m += (di * di + dx * dx).sqrt();
                }
                let p_first = centerline[0];
                let p_last = *centerline.last().unwrap();
                let straight_len_m = (((p_last[0] - p_first[0]) * bin_il).powi(2)
                    + ((p_last[1] - p_first[1]) * bin_xl).powi(2))
                .sqrt()
                .max(avg_bin_m);
                let sinuosity = (path_len_m / straight_len_m).clamp(1.0, 4.0);
                let area_m2 = (footprint_cnt as f32) * bin_il * bin_xl;
                let width_m = (area_m2 / path_len_m.max(avg_bin_m)).max(avg_bin_m);
                let thickness_phys = (z_span as f32) * survey.z.step;
                let mut azimuth_deg = (ev_y.atan2(ev_x).to_degrees() as f32).rem_euclid(180.0);
                if !azimuth_deg.is_finite() {
                    azimuth_deg = 0.0;
                }

                let cnt_f = voxels.len() as f64;
                let mean_sc = (sum_sc / cnt_f) as f32;
                let mean_snr = (sum_snr / cnt_f) as f32;
                let rank_score = (aspect_ratio.min(8.0) * 0.35
                    + mean_sc.min(6.0) * 0.40
                    + (sinuosity - 1.0).min(1.5) * 0.25)
                    * (voxels.len() as f32).ln().max(1.0);

                candidates.push(ChannelCandidate {
                    grv_m3: cnt_f * voxel_vol_m3,
                    centroid: [
                        (sum_i / cnt_f) as f32,
                        (sum_x / cnt_f) as f32,
                        (sum_z / cnt_f) as f32,
                    ],
                    voxels,
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_score: peak_sc,
                    mean_score: mean_sc,
                    snr: mean_snr,
                    centerline,
                    aspect_ratio,
                    sinuosity,
                    length_m: path_len_m.max(straight_len_m),
                    width_m,
                    thickness_phys,
                    azimuth_deg,
                    rank_score,
                });
            }
        }
    }

    candidates.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
    candidates.truncate(params.max_channels);

    let chan_palette: [[f32; 4]; 4] = [
        [0.04, 0.78, 0.88, 0.90], // bright cyan
        [0.16, 0.86, 0.68, 0.90], // teal emerald
        [0.24, 0.64, 0.98, 0.90], // sky azure
        [0.45, 0.88, 0.42, 0.90], // channel green
    ];
    let z_unit = survey.z_domain.unit_label();
    let basis_lbl = match (has_sweet, has_kneg) {
        (true, true) => "Sweetness + Most-Neg Curvature",
        (true, false) => "Sweetness",
        (false, true) => "RMS Envelope + Most-Neg Curvature",
        (false, false) => "RMS Envelope",
    };

    let mut out = Vec::with_capacity(candidates.len());
    for (ci, c) in candidates.into_iter().enumerate() {
        let col = chan_palette[ci % chan_palette.len()];
        let gb_id = params.start_geobody_id + ci;
        let st_id = params.start_structure_id + ci;
        let ch_name = format!("Channel-{}", ci + 1);
        let gb_name = format!("{ch_name} Body");
        let poly_name = format!("{ch_name} Thalweg");

        let gb = Geobody3D {
            id: gb_id,
            name: gb_name.clone(),
            color: col,
            visible: true,
            voxels: c.voxels.into(),
            bbox_min: c.bbox_min,
            bbox_max: c.bbox_max,
            centroid_grid: c.centroid,
            peak_value: c.peak_score,
            mean_value: c.mean_score,
            snr: c.snr,
            gross_rock_volume_m3: c.grv_m3,
            provenance: "detect_channels".into(),
        };

        let mut poly = Polygon3D::new(poly_name.clone(), "Channel", col);
        poly.closed = false;
        poly.filled = false;
        poly.vertices = c.centerline;

        let focus = [
            c.centroid[0].round().max(0.0) as usize,
            c.centroid[1].round().max(0.0) as usize,
            c.centroid[2].round().max(0.0) as usize,
        ];
        let z_phys = survey.z.start + c.centroid[2] * survey.z.step;
        let geom_class = if c.sinuosity >= 1.25 {
            "Meandering fluvial/turbidite channel"
        } else if c.aspect_ratio >= 3.2 {
            "Elongated straight-to-low-sinuosity channel / incised valley"
        } else {
            "Channelized depositional belt"
        };

        let mut st = GeologicalStructure::new(st_id, ch_name, "Channel", focus);
        st.color = col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Solid;
        st.confidence = (0.50
            + (c.aspect_ratio - 1.5).clamp(0.0, 3.0) * 0.08
            + (c.mean_score - 1.5).clamp(0.0, 3.0) * 0.06
            + (c.sinuosity - 1.0).clamp(0.0, 0.8) * 0.08)
            .clamp(0.45, 0.92);
        st.summary = format!(
            "{geom_class} at Z≈{z_phys:.0} {z_unit}: length {:.0} m, width {:.0} m, thickness {:.1} {z_unit}, sinuosity {:.2}, PCA aspect {:.1}:1, trend {:.0}°, GRV {:.2}M m³ ({basis_lbl}).",
            c.length_m,
            c.width_m,
            c.thickness_phys,
            c.sinuosity,
            c.aspect_ratio,
            c.azimuth_deg,
            c.grv_m3 / 1e6
        );
        st.conclusion = format!(
            "Localized thin elongated anomaly passing channel morphometry oracle (aspect {:.1}:1, sinuosity {:.2}, peak {:.1}σ); verify on stratal/horizon slices and spectral RGB blend.",
            c.aspect_ratio, c.sinuosity, c.peak_score
        );
        st.members = vec![
            GeometryRef::Geobody(gb_name),
            GeometryRef::Polygon(poly_name),
            GeometryRef::RoiBox {
                min: c.bbox_min,
                max: c.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem::oracle(
                "Channel Morphometry Oracle",
                format!(
                    "Length {:.0} m · Width {:.0} m · Sinuosity {:.2} · Aspect {:.1}:1 · Z-thickness {:.1} {z_unit}",
                    c.length_m, c.width_m, c.sinuosity, c.aspect_ratio, c.thickness_phys
                ),
                Some(c.aspect_ratio),
                true,
            ),
            EvidenceItem::detector(
                basis_lbl,
                format!(
                    "Mean lateral z-score {:.2}σ (peak {:.2}σ), contrast {:.2}x slice background, {} voxels",
                    c.mean_score,
                    c.peak_score,
                    c.snr,
                    gb.voxels.len()
                ),
                Some(c.mean_score),
            ),
        ];
        st.provenance = "detect_channels".into();
        out.push((gb, poly, st));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZRange};

    fn test_survey(n_il: usize, n_xl: usize, n_z: usize) -> SurvInfo {
        SurvInfo {
            name: "DetectorTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(400.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    #[test]
    fn extract_fault_surfaces_recovers_dipping_coherence_plane_as_editable_sticks() {
        let survey = test_survey(24, 24, 24);
        let mut coh = VolumeBrick::zeros(24, 24, 24);
        coh.data.fill(0.92);
        // Carve a dipping planar low-coherence fault zone across IL 3..21, dipping in XL with Z
        for il in 3..21 {
            for z in 3..21 {
                let xl_center = (8.0 + (z as f32 - 3.0) * 0.45).round() as usize;
                for dx in 0..=1 {
                    let xl = (xl_center + dx).min(23);
                    coh.set(il, xl, z, if dx == 0 { 0.12 } else { 0.25 });
                }
            }
        }
        let res = extract_fault_surfaces(
            &coh,
            &survey,
            &FaultExtractParams {
                threshold: Some(0.45),
                low_is_fault: true,
                min_voxels: 30,
                min_z_span: 5,
                max_faults: 4,
                ..Default::default()
            },
        );
        assert_eq!(res.len(), 1);
        let (fault, st) = &res[0];
        assert!(fault.sticks.len() >= 3);
        assert_eq!(st.kind, "Fault");
        assert!(st.members.iter().any(|m| matches!(m, GeometryRef::Fault(_))));
    }

    #[test]
    fn detect_horizon_closures_finds_anticline_dome_and_spill_point() {
        let survey = test_survey(28, 28, 32);
        let mut h = Horizon3D::new("Top Reservoir", 28, 28, [0.2, 0.9, 0.4, 1.0]);
        for il in 0..28 {
            for xl in 0..28 {
                let di = il as f32 - 14.0;
                let dx = xl as f32 - 14.0;
                let r2 = di * di + dx * dx;
                // Clean 4-way anticline cresting at Z=10 and dipping down to Z=20
                let z = 20.0 - 10.0 * (-r2 / 36.0).exp();
                h.z_grid[il * 28 + xl] = z;
            }
        }
        let res = detect_horizon_closures(&h, &survey, 1.5, 10, 4, 10);
        assert_eq!(res.len(), 1);
        let (poly, st) = &res[0];
        assert!(poly.closed && poly.filled && poly.vertices.len() >= 6);
        assert_eq!(st.kind, "Closure");
        assert!((st.focus_grid[0] as isize - 14).abs() <= 1);
        assert!((st.focus_grid[1] as isize - 14).abs() <= 1);
    }

    #[test]
    fn detect_salt_and_gas_dhi_extract_distinct_structures_with_evidence() {
        let survey = test_survey(24, 24, 28);
        let mut raw = VolumeBrick::zeros(24, 24, 28);
        let mut coh = VolumeBrick::zeros(24, 24, 28);
        coh.data.fill(0.90);
        // Regular background layered reflections
        for il in 0..24 {
            for xl in 0..24 {
                for z in 0..28 {
                    raw.set(il, xl, z, (z as f32 * 0.9).sin() * 0.45);
                }
            }
        }
        // Inject chaotic low-coherence salt diapir column at IL 4..10, XL 4..10, Z 10..24
        for il in 4..10 {
            for xl in 4..10 {
                for z in 10..24 {
                    coh.set(il, xl, z, 0.08);
                    raw.set(il, xl, z, 0.04);
                }
            }
        }
        // Inject bright negative-polarity gas pocket at IL 15..20, XL 15..20, Z 7..10
        for il in 15..20 {
            for xl in 15..20 {
                for z in 7..10 {
                    raw.set(il, xl, z, -4.2);
                }
            }
        }

        let salts = detect_salt_diapirs(&raw, Some(&coh), None, &survey, 25, 3, 1, 1);
        assert!(!salts.is_empty(), "expected salt diapir detection");
        assert_eq!(salts[0].1.kind, "Salt Diapir");

        let gas = detect_gas_dhi_anomalies(&raw, None, None, &survey, 2.0, 12, 3, 10, 10);
        assert!(!gas.is_empty(), "expected gas DHI bright spot detection");
        assert_eq!(gas[0].1.kind, "Gas Show");
    }

    #[test]
    fn falsification_gates_reject_salt_free_clastics_and_flat_hard_coal_bed() {
        let survey = test_survey(28, 28, 48);
        let mut raw = VolumeBrick::zeros(28, 28, 48);
        let mut coh = VolumeBrick::zeros(28, 28, 48);
        let mut dip_mag = VolumeBrick::zeros(28, 28, 48);
        coh.data.fill(0.86);
        dip_mag.data.fill(0.05);

        // Salt-free layered clastic volume + strong positive hard flat coal/carbonate bed at z = 22
        // spanning the whole survey, plus a localized hard positive lens at IL 10..15, XL 10..15, Z 32..34.
        for il in 0..28 {
            for xl in 0..28 {
                for z in 0..48 {
                    let mut v = (z as f32 * 0.7).sin() * 0.45;
                    if z == 22 || z == 23 {
                        v += 3.8; // strong hard positive regional coal/carbonate marker!
                    }
                    if (10..=15).contains(&il) && (10..=15).contains(&xl) && (32..=34).contains(&z) {
                        v += 3.6; // localized hard positive carbonate/igneous lens (NOT soft gas!)
                    }
                    raw.set(il, xl, z, v);
                    // Mild realistic coherence variation (still salt-free!)
                    coh.set(il, xl, z, 0.72 + 0.18 * ((il * 7 + xl * 5 + z * 3) % 10) as f32 / 10.0);
                }
            }
        }

        let salts = detect_salt_diapirs(&raw, Some(&coh), Some(&dip_mag), &survey, 25, 3, 1, 1);
        assert_eq!(
            salts.len(),
            0,
            "salt-free clastic volume MUST NOT emit fabricated salt diapirs: {:?}",
            salts.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );

        let gas = detect_gas_dhi_anomalies(&raw, None, None, &survey, 2.0, 12, 4, 10, 10);
        assert_eq!(
            gas.len(),
            0,
            "regional flat hard coal bed & localized hard positive lens MUST NOT be mislabeled as Gas DHI: {:?}",
            gas.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );

        // When `include_hard_lithology = true`, localized hard anomaly is honestly tagged as Amplitude Anomaly, NOT Gas Show
        let mut ctx = DhiDetectContext::default();
        ctx.include_hard_lithology = true;
        let lith = detect_gas_dhi_anomalies_gated(&raw, None, None, &ctx, &survey, 2.0, 12, 4, 10, 10);
        assert!(
            lith.iter().all(|(_, s)| s.kind != "Gas Show"),
            "hard positive lithology must never be typed as Gas Show"
        );
    }

    #[test]
    fn closure_detector_separates_nan_dropout_from_real_fault_and_traces_concave_outline() {
        let survey = test_survey(28, 28, 40);
        let mut h = Horizon3D::new("TopSand", 28, 28, [0.2, 0.9, 0.5, 1.0]);
        for il in 0..28 {
            for xl in 0..28 {
                let di = il as f32 - 14.0;
                let dx = xl as f32 - 14.0;
                let r2 = di * di + dx * dx;
                h.set(il, xl, 22.0 - 9.0 * (-r2 / 42.0).exp());
            }
        }
        // Punch a non-fault NaN dropout right next to the crest (NO faults supplied!)
        h.set(14, 17, f32::NAN);
        h.set(15, 17, f32::NAN);
        let res = detect_horizon_closures_with_faults(&h, &[], &survey, 1.5, 10, 2, 1);
        assert_eq!(res.len(), 1);
        assert!(
            !res[0].1.summary.contains("Fault-Bounded"),
            "random non-fault NaN dropout must NOT be mislabeled as Fault-Bounded Closure: {}",
            res[0].1.summary
        );
        assert!(
            res[0].1.summary.contains("ms·km²"),
            "TimeMs closure must report honest time-volume units: {}",
            res[0].1.summary
        );
    }

    #[test]
    fn detect_channels_recovers_meandering_sand_channel_and_rejects_flat_sheet_bed() {
        let survey = test_survey(36, 36, 36);
        let mut raw = VolumeBrick::zeros(36, 36, 36);
        let mut sweet = VolumeBrick::zeros(36, 36, 36);
        // Layered background + strong survey-wide flat sheet at z = 8..9 (MUST be rejected!)
        for il in 0..36 {
            for xl in 0..36 {
                for z in 0..36 {
                    let mut v = (z as f32 * 0.65).sin() * 0.4;
                    let mut sw = 0.35 + 0.05 * ((il + xl) % 3) as f32;
                    if z == 8 || z == 9 {
                        v += 2.8;
                        sw = 3.2; // uniform sheet across whole survey!
                    }
                    raw.set(il, xl, z, v);
                    sweet.set(il, xl, z, sw);
                }
            }
        }
        // Carve a meandering sand channel across IL 3..33 at Z = 20..22
        for il in 3..33 {
            let xl_center = 18.0 + 5.0 * ((il as f32 - 3.0) * 0.22).sin();
            for xl in 0..36 {
                if (xl as f32 - xl_center).abs() <= 1.6 {
                    for z in 20..=22 {
                        raw.set(il, xl, z, -2.5);
                        sweet.set(il, xl, z, 4.5);
                    }
                }
            }
        }
        // Also inject a tiny equant circular blob at IL 6..9, XL 6..9, Z 14..15 (aspect ~1.0, rejected!)
        for il in 6..=9 {
            for xl in 6..=9 {
                for z in 14..=15 {
                    sweet.set(il, xl, z, 4.2);
                }
            }
        }

        let mut inputs = ChannelDetectInputs::new(&raw);
        inputs.sweetness = Some(&sweet);
        let found = detect_channels(&inputs, &survey, &ChannelDetectParams::default());
        assert_eq!(
            found.len(),
            1,
            "expected exactly 1 meandering channel (sheet bed & equant blob rejected), got {:?}",
            found.iter().map(|(_, _, s)| &s.summary).collect::<Vec<_>>()
        );
        let (gb, poly, st) = &found[0];
        assert_eq!(st.kind, "Channel");
        assert!(gb.voxels.len() >= 40);
        assert!(poly.vertices.len() >= 6 && !poly.closed);
        assert!(
            st.focus_grid[2] >= 19 && st.focus_grid[2] <= 23,
            "channel centroid should be at Z~21, got {:?}",
            st.focus_grid
        );
    }
}
