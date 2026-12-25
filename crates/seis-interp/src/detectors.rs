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

/// Right-hand-rule `360°` strike difference in `[0, 180]`.
/// Keeps opposite-dipping conjugate faults (`90°` vs `270°`) separated by `180°`!
#[inline]
fn strike_diff_deg(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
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

/// Hale (2013) **Fault Skinning** on oriented `OSV` / `FaultLikelihood` volumes:
/// 1. Extracts sub-sample parabolic ridge `FaultCell`s with right-hand-rule 360° strike & dip,
/// 2. Links strictly co-planar, orientation-compatible in-plane neighbors (keeping intersecting
///    conjugate X-faults 100% separate without merging!),
/// 3. Grows smooth curved/listric `FaultSkin`s via BFS and converts each skin into ordered
///    curved `FaultStick`s (preserving real fault curvature rather than rigid PCA planes),
/// 4. Gates every skin through [`crate::oracles::verify_fault_oracle`].
pub fn extract_fault_skins(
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
    let (Some(fl), Some(st_vol), Some(dp_vol)) = (
        inputs.fault_likelihood,
        inputs.fault_strike_deg,
        inputs.fault_dip_deg,
    ) else {
        return extract_fault_surfaces_oriented(inputs, survey, params);
    };

    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    // Determine adaptive ridge threshold from positive likelihood distribution
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let mut max_fl = 0.0f32;
    for &v in &fl.data {
        if v.is_finite() && v > 1e-4 {
            let vc = v.clamp(0.0, 1.0);
            sum += vc as f64;
            sq += (vc as f64) * (vc as f64);
            cnt += 1;
            if vc > max_fl {
                max_fl = vc;
            }
        }
    }
    if cnt == 0 || max_fl < 0.08 {
        return OrientedFaultExtractResult::default();
    }
    let mean_pos = (sum / cnt as f64) as f32;
    let std_pos = ((sq / cnt as f64) - (mean_pos as f64).powi(2)).max(1e-12).sqrt() as f32;
    let thresh = params
        .threshold
        .unwrap_or_else(|| (mean_pos + 0.35 * std_pos).clamp(0.18, (max_fl * 0.65).max(0.18)));

    #[derive(Clone, Copy)]
    struct FaultCell {
        il_i: usize,
        xl_i: usize,
        z_i: usize,
        pos: [f32; 3],
        fl: f32,
        strike_deg: f32,
        dip_deg: f32,
        un: [f32; 3],
    }

    let sample_fl = |fi: f32, fx: f32, fz: f32| -> f32 {
        if fi < 0.0
            || fx < 0.0
            || fz < 0.0
            || fi > (n_il - 1) as f32
            || fx > (n_xl - 1) as f32
            || fz > (n_z - 1) as f32
        {
            return 0.0;
        }
        let i0 = fi.floor() as usize;
        let x0 = fx.floor() as usize;
        let z0 = fz.floor() as usize;
        let i1 = (i0 + 1).min(n_il - 1);
        let x1 = (x0 + 1).min(n_xl - 1);
        let z1 = (z0 + 1).min(n_z - 1);
        let di = fi - i0 as f32;
        let dx = fx - x0 as f32;
        let dz = fz - z0 as f32;
        let c00 = fl.get(i0, x0, z0) * (1.0 - dz) + fl.get(i0, x0, z1) * dz;
        let c01 = fl.get(i0, x1, z0) * (1.0 - dz) + fl.get(i0, x1, z1) * dz;
        let c10 = fl.get(i1, x0, z0) * (1.0 - dz) + fl.get(i1, x0, z1) * dz;
        let c11 = fl.get(i1, x1, z0) * (1.0 - dz) + fl.get(i1, x1, z1) * dz;
        let c0 = c00 * (1.0 - dx) + c01 * dx;
        let c1 = c10 * (1.0 - dx) + c11 * dx;
        c0 * (1.0 - di) + c1 * di
    };

    // 1. Collect thinned, sub-sample-refined FaultCells
    let mut cells: Vec<FaultCell> = Vec::new();
    let mut cell_grid = vec![u32::MAX; total];
    for il in 1..n_il.saturating_sub(1) {
        for xl in 1..n_xl.saturating_sub(1) {
            for z in 2..n_z.saturating_sub(2) {
                let v = fl.get(il, xl, z);
                if !v.is_finite() || v < thresh {
                    continue;
                }
                let dp = dp_vol.get(il, xl, z);
                if !dp.is_finite() || dp < inputs.min_dip_deg * 0.75 {
                    continue;
                }
                let st = st_vol.get(il, xl, z).rem_euclid(360.0);
                let phi = st.to_radians();
                let theta = dp.to_radians();
                let un = [-phi.sin() * theta.sin(), phi.cos() * theta.sin(), -theta.cos()];
                let vp = sample_fl(il as f32 + un[0], xl as f32 + un[1], z as f32 + un[2]);
                let vm = sample_fl(il as f32 - un[0], xl as f32 - un[1], z as f32 - un[2]);
                if v < vp || v < vm {
                    continue;
                }
                // Sub-sample parabolic shift along normal `un`
                let denom = vm - 2.0 * v + vp;
                let delta = if denom.abs() > 1e-6 {
                    (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let pos = [
                    (il as f32 + delta * un[0]).clamp(0.0, (n_il - 1) as f32),
                    (xl as f32 + delta * un[1]).clamp(0.0, (n_xl - 1) as f32),
                    (z as f32 + delta * un[2]).clamp(0.0, (n_z - 1) as f32),
                ];
                let cid = cells.len() as u32;
                cell_grid[idx3(il, xl, z)] = cid;
                cells.push(FaultCell {
                    il_i: il,
                    xl_i: xl,
                    z_i: z,
                    pos,
                    fl: v,
                    strike_deg: st,
                    dip_deg: dp,
                    un,
                });
            }
        }
    }

    if cells.is_empty() {
        return OrientedFaultExtractResult::default();
    }

    // Order seed growth from highest likelihood down
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by(|&a, &b| cells[b].fl.total_cmp(&cells[a].fl));

    let min_vox = params.min_voxels.max(12);
    let min_z = params.min_z_span.max(4);
    let mut visited = vec![false; cells.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();

    struct SkinCluster {
        cell_ids: Vec<usize>,
        bmin: [usize; 3],
        bmax: [usize; 3],
        mean_fl: f32,
        mean_strike_deg: f32,
        mean_dip_deg: f32,
    }
    let mut skins: Vec<SkinCluster> = Vec::new();

    // 2. Co-planar, orientation-compatible BFS skin growing (allows 1-cell gap bridging via ±2 search!)
    for seed_id in order {
        if visited[seed_id] {
            continue;
        }
        visited[seed_id] = true;
        queue.clear();
        queue.push_back(seed_id);

        let mut members = Vec::new();
        let sc0 = cells[seed_id];
        let mut bmin = [sc0.il_i, sc0.xl_i, sc0.z_i];
        let mut bmax = [sc0.il_i, sc0.xl_i, sc0.z_i];
        let mut fl_sum = 0.0f64;
        let mut cphi_sum = 0.0f64;
        let mut sphi_sum = 0.0f64;
        let mut dip_sum = 0.0f64;

        while let Some(cid) = queue.pop_front() {
            let c = cells[cid];
            members.push(cid);
            bmin[0] = bmin[0].min(c.il_i);
            bmin[1] = bmin[1].min(c.xl_i);
            bmin[2] = bmin[2].min(c.z_i);
            bmax[0] = bmax[0].max(c.il_i);
            bmax[1] = bmax[1].max(c.xl_i);
            bmax[2] = bmax[2].max(c.z_i);
            fl_sum += c.fl as f64;
            let rad = (c.strike_deg as f64).to_radians();
            cphi_sum += rad.cos() * c.fl as f64;
            sphi_sum += rad.sin() * c.fl as f64;
            dip_sum += (c.dip_deg as f64) * c.fl as f64;

            let i0 = c.il_i.saturating_sub(2);
            let i1 = (c.il_i + 2).min(n_il - 1);
            let x0 = c.xl_i.saturating_sub(2);
            let x1 = (c.xl_i + 2).min(n_xl - 1);
            let z0 = c.z_i.saturating_sub(2);
            let z1 = (c.z_i + 2).min(n_z - 1);

            for ni in i0..=i1 {
                for nx in x0..=x1 {
                    for nz in z0..=z1 {
                        let ncid_u32 = cell_grid[idx3(ni, nx, nz)];
                        if ncid_u32 == u32::MAX {
                            continue;
                        }
                        let ncid = ncid_u32 as usize;
                        if visited[ncid] {
                            continue;
                        }
                        let nb = cells[ncid];
                        // Strict 360° right-hand-rule strike + dip gate keeps conjugate X-faults separate!
                        if strike_diff_deg(c.strike_deg, nb.strike_deg) > 26.0
                            || (c.dip_deg - nb.dip_deg).abs() > 20.0
                        {
                            continue;
                        }
                        // Co-planarity gate: displacement must lie tightly in the fault plane!
                        let dp_vec = [
                            nb.pos[0] - c.pos[0],
                            nb.pos[1] - c.pos[1],
                            nb.pos[2] - c.pos[2],
                        ];
                        let n_off_a = (dp_vec[0] * c.un[0]
                            + dp_vec[1] * c.un[1]
                            + dp_vec[2] * c.un[2])
                            .abs();
                        let n_off_b = (dp_vec[0] * nb.un[0]
                            + dp_vec[1] * nb.un[1]
                            + dp_vec[2] * nb.un[2])
                            .abs();
                        if n_off_a > 1.35 || n_off_b > 1.35 {
                            continue;
                        }
                        visited[ncid] = true;
                        queue.push_back(ncid);
                    }
                }
            }
        }

        let z_span = bmax[2].saturating_sub(bmin[2]) + 1;
        let h_span = (bmax[0] - bmin[0] + 1).max(bmax[1] - bmin[1] + 1);
        if members.len() >= min_vox && z_span >= min_z && h_span >= 3 {
            let mean_fl = (fl_sum / members.len() as f64) as f32;
            let mean_strike_deg = (sphi_sum.atan2(cphi_sum).to_degrees() as f32).rem_euclid(360.0);
            let mean_dip_deg = (dip_sum / fl_sum.max(1e-9)) as f32;
            skins.push(SkinCluster {
                cell_ids: members,
                bmin,
                bmax,
                mean_fl,
                mean_strike_deg,
                mean_dip_deg,
            });
        }
    }

    // Rank skins by area × vertical span × likelihood
    skins.sort_by(|a, b| {
        let sa = (a.cell_ids.len() as f32)
            * ((a.bmax[2] - a.bmin[2] + 1) as f32).sqrt()
            * a.mean_fl;
        let sb = (b.cell_ids.len() as f32)
            * ((b.bmax[2] - b.bmin[2] + 1) as f32).sqrt()
            * b.mean_fl;
        sb.total_cmp(&sa)
    });

    let palette: [[f32; 4]; 6] = [
        [0.95, 0.30, 0.28, 1.0],
        [0.98, 0.56, 0.16, 1.0],
        [0.92, 0.26, 0.64, 1.0],
        [0.98, 0.78, 0.18, 1.0],
        [0.72, 0.36, 0.96, 1.0],
        [0.24, 0.84, 0.76, 1.0],
    ];
    let unit = survey.z_domain.unit_label();
    let mut out = OrientedFaultExtractResult::default();

    // 3. Convert each FaultSkin into smooth curved/listric FaultSticks + Fault Oracle gate
    for skin in skins {
        if out.accepted.len() >= params.max_faults {
            break;
        }
        let n_c = skin.cell_ids.len() as f32;
        let mut c_il = 0.0f32;
        let mut c_xl = 0.0f32;
        let mut c_z = 0.0f32;
        for &cid in &skin.cell_ids {
            c_il += cells[cid].pos[0];
            c_xl += cells[cid].pos[1];
            c_z += cells[cid].pos[2];
        }
        c_il /= n_c;
        c_xl /= n_c;
        c_z /= n_c;

        // Strike axis from circular-mean right-hand-rule strike & orthogonal horizontal axis
        let phi = skin.mean_strike_deg.to_radians();
        let us = [phi.cos(), phi.sin()];
        let un_h = [-phi.sin(), phi.cos()];
        let mut s_min = f32::INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        for &cid in &skin.cell_ids {
            let s = (cells[cid].pos[0] - c_il) * us[0] + (cells[cid].pos[1] - c_xl) * us[1];
            s_min = s_min.min(s);
            s_max = s_max.max(s);
        }
        let s_span = (s_max - s_min).max(1.0);
        let n_sticks = if s_span < 3.0 {
            2
        } else {
            ((s_span / 3.0).round() as usize).clamp(3, 14)
        };
        let z_span_f = (skin.bmax[2] - skin.bmin[2]) as f32;
        let n_z_bins = ((z_span_f / 4.0).round() as usize).clamp(3, 12);
        let max_il_f = (n_il - 1) as f32;
        let max_xl_f = (n_xl - 1) as f32;

        let mut sticks = Vec::new();
        for sb in 0..n_sticks {
            let s0 = s_min + (sb as f32 / n_sticks as f32) * s_span;
            let s1 = s_min + ((sb + 1) as f32 / n_sticks as f32) * s_span;
            let mut band: Vec<([f32; 3], f32, f32)> = skin
                .cell_ids
                .iter()
                .filter_map(|&cid| {
                    let p = cells[cid].pos;
                    let di = p[0] - c_il;
                    let dx = p[1] - c_xl;
                    let s = di * us[0] + dx * us[1];
                    if s >= s0 - 0.5 && s <= s1 + 0.5 {
                        let d = di * un_h[0] + dx * un_h[1];
                        Some((p, s, d))
                    } else {
                        None
                    }
                })
                .collect();
            if band.len() < 3 {
                continue;
            }
            band.sort_by(|a, b| a.0[2].total_cmp(&b.0[2]));
            let bz0 = band[0].0[2];
            let bz1 = band[band.len() - 1].0[2];
            if bz1 - bz0 < 2.0 {
                continue;
            }

            // Anchor the stick cleanly at this band's median strike position `s_band` so coarse
            // anisotropic grids never zig-zag along strike while preserving full listric dip curvature!
            let mut band_s: Vec<f32> = band.iter().map(|b| b.1).collect();
            band_s.sort_by(|a, b| a.total_cmp(b));
            let s_band = band_s[band_s.len() / 2];

            // Build curved/listric stick points by median across-strike offset & Z per Z sub-bin
            let mut pts: Vec<[f32; 3]> = Vec::new();
            for zb in 0..n_z_bins {
                let za = bz0 + (zb as f32 / n_z_bins as f32) * (bz1 - bz0);
                let zc = bz0 + ((zb + 1) as f32 / n_z_bins as f32) * (bz1 - bz0);
                let mut ds = Vec::new();
                let mut zs = Vec::new();
                for &(p, _, d) in &band {
                    if p[2] >= za - 0.25 && p[2] <= zc + 0.25 {
                        ds.push(d);
                        zs.push(p[2]);
                    }
                }
                if !zs.is_empty() {
                    ds.sort_by(|a, b| a.total_cmp(b));
                    zs.sort_by(|a, b| a.total_cmp(b));
                    let m = zs.len() / 2;
                    let z_med = zs[m];
                    if pts.last().is_some_and(|prev| z_med <= prev[2] + 0.25) {
                        continue;
                    }
                    let d_med = ds[m];
                    let il_p = (c_il + s_band * us[0] + d_med * un_h[0]).clamp(0.0, max_il_f);
                    let xl_p = (c_xl + s_band * us[1] + d_med * un_h[1]).clamp(0.0, max_xl_f);
                    pts.push([il_p, xl_p, z_med]);
                }
            }
            if pts.len() >= 2 {
                sticks.push(FaultStick { points: pts });
            }
        }
        if sticks.len() < 2 {
            continue;
        }

        let idx_f = out.accepted.len();
        let name = format!("Fault {}", idx_f + 1);
        let color = palette[idx_f % palette.len()];
        let mut fault = FaultSurface::new(&name, color);
        fault.sticks = sticks;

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
                "Rejected fault skin ({} cells, strike {:.0}°, dip {:.0}°, Z [{}-{}]): {}",
                skin.cell_ids.len(),
                skin.mean_strike_deg,
                skin.mean_dip_deg,
                skin.bmin[2],
                skin.bmax[2],
                oracle.rejection_reasons.join(" | ")
            ));
            continue;
        }

        let z0_phys = survey.z.value_at(skin.bmin[2]);
        let z1_phys = survey.z.value_at(skin.bmax[2]);
        let conf = (0.40 + 0.50 * oracle.quality_score + skin.mean_fl * 0.12).clamp(0.45, 0.98);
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
        st.roi_min = skin.bmin;
        st.roi_max = skin.bmax;
        st.summary = format!(
            "Verified 3D fault skin ({} curved sticks, {} ridge cells) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}], strike ~{:.0}°, dip ~{:.0}°, bedding cross-cut {:.0}°.",
            fault.sticks.len(),
            skin.cell_ids.len(),
            oracle.fault_strike_deg,
            oracle.fault_dip_deg,
            oracle.bedding_cross_angle_deg
        );
        st.conclusion = format!(
            "OSV/Fault-Skin sheet (planarity {:.2}, est throw ~{:.1} samples, cross-fault r={:.2} vs along-block r={:.2}).",
            oracle.thickness_to_width_ratio,
            oracle.estimated_throw_samples,
            oracle.across_fault_corr,
            oracle.along_block_corr
        );
        st.members = vec![
            GeometryRef::Fault(name),
            GeometryRef::RoiBox {
                min: skin.bmin,
                max: skin.bmax,
            },
        ];
        st.evidence = vec![
            EvidenceItem::oracle(
                "Fault Skinning + Oracle",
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
        st.provenance = format!("extract_fault_skins({})", params.volume_label);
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
        let d_il_m = survey.il_step_meters();
        let d_xl_m = survey.xl_step_meters();
        let dz_m = survey.z_step_meters_nominal();
        for st in &sticks {
            let top = st.points.first().unwrap();
            let bot = st.points.last().unwrap();
            let d_il_seg = (bot[0] - top[0]) as f64 * d_il_m;
            let d_xl_seg = (bot[1] - top[1]) as f64 * d_xl_m;
            let dh = (d_il_seg * d_il_seg + d_xl_seg * d_xl_seg).sqrt();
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

    // 2-pass fault-preserving separable Gaussian filter scaled to grid size so micro-dimples
    // inside deep structural synclines never falsely trigger as structural highs, while sharp
    // fault scarps & explicit 3D fault barriers stay crisp.
    let smooth_radius: usize = if n_il.min(n_xl) >= 256 { 4 } else { 1 };
    let sigma = (smooth_radius as f32 * 0.55).max(0.75);
    let mut weights = vec![0.0f32; smooth_radius + 1];
    for (d, w) in weights.iter_mut().enumerate() {
        let df = d as f32 / sigma;
        *w = (-0.5 * df * df).exp();
    }
    let mut z_smooth = horizon.z_grid.clone();
    let mut z_tmp = vec![f32::NAN; n_il * n_xl];
    for _pass in 0..2 {
        // 1D pass along Inline axis
        for il in 0..n_il {
            for xl in 0..n_xl {
                let zc = z_smooth[il * n_xl + xl];
                if !zc.is_finite() {
                    z_tmp[il * n_xl + xl] = f32::NAN;
                    continue;
                }
                let mut sum = zc * weights[0];
                let mut wsum = weights[0];
                for &dir in &[-1isize, 1isize] {
                    let mut prev_i = il;
                    let mut prev_z = zc;
                    for step in 1..=smooth_radius {
                        let ni_s = il as isize + dir * step as isize;
                        if ni_s < 0 || (ni_s as usize) >= n_il {
                            break;
                        }
                        let ni = ni_s as usize;
                        let zn = z_smooth[ni * n_xl + xl];
                        if !zn.is_finite()
                            || (zn - prev_z).abs() > 4.0
                            || dyn_faults
                                .segment_crosses_fault_3d(
                                    [prev_i as f32, xl as f32, prev_z],
                                    [ni as f32, xl as f32, zn],
                                )
                                .is_some()
                        {
                            break;
                        }
                        let w = weights[step];
                        sum += zn * w;
                        wsum += w;
                        prev_i = ni;
                        prev_z = zn;
                    }
                }
                z_tmp[il * n_xl + xl] = sum / wsum;
            }
        }
        // 1D pass along Crossline axis
        for il in 0..n_il {
            for xl in 0..n_xl {
                let zc = z_tmp[il * n_xl + xl];
                if !zc.is_finite() {
                    z_smooth[il * n_xl + xl] = f32::NAN;
                    continue;
                }
                let mut sum = zc * weights[0];
                let mut wsum = weights[0];
                for &dir in &[-1isize, 1isize] {
                    let mut prev_x = xl;
                    let mut prev_z = zc;
                    for step in 1..=smooth_radius {
                        let nx_s = xl as isize + dir * step as isize;
                        if nx_s < 0 || (nx_s as usize) >= n_xl {
                            break;
                        }
                        let nx = nx_s as usize;
                        let zn = z_tmp[il * n_xl + nx];
                        if !zn.is_finite()
                            || (zn - prev_z).abs() > 4.0
                            || dyn_faults
                                .segment_crosses_fault_3d(
                                    [il as f32, prev_x as f32, prev_z],
                                    [il as f32, nx as f32, zn],
                                )
                                .is_some()
                        {
                            break;
                        }
                        let w = weights[step];
                        sum += zn * w;
                        wsum += w;
                        prev_x = nx;
                        prev_z = zn;
                    }
                }
                z_smooth[il * n_xl + xl] = sum / wsum;
            }
        }
    }

    // 1. Find interior local structural highs (reject boundary-artifact crests within border_margin)
    let border_margin = (n_il.min(n_xl) / 40).clamp(2, 16);
    let peak_r: isize = if n_il.min(n_xl) >= 256 { 3 } else { 2 };
    let min_valid_nbs = (((2 * peak_r + 1) * (2 * peak_r + 1)) as usize) / 2;
    let eff_min_cells = if n_il * n_xl >= 65_536 {
        min_cells.max((n_il * n_xl) / 2500)
    } else {
        min_cells
    };
    let mut peaks: Vec<(f32, usize, usize)> = Vec::new();
    for il in border_margin..(n_il.saturating_sub(border_margin)) {
        for xl in border_margin..(n_xl.saturating_sub(border_margin)) {
            let zc = z_smooth[il * n_xl + xl];
            if !zc.is_finite() {
                continue;
            }
            let mut is_min = true;
            let mut valid_nbs = 0usize;
            for di in -peak_r..=peak_r {
                for dx in -peak_r..=peak_r {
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
            if is_min && valid_nbs >= min_valid_nbs {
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
    let cell_area_m2 = survey.cell_area_m2();
    let is_time = survey.z_domain == ZDomain::TimeMs;
    let dz_m = survey.z_step_meters_nominal();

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
            // Bound localized trap closure area cleanly (<= 10% on large real surveys,
            // <= 45% on small synthetic domes) so broad regional monocline slopes never
            // inflate into giant basin-spanning pancake polygons!
            let total_cells = n_il * n_xl;
            let max_trap_cells = if total_cells >= 2500 {
                (total_cells / 10).max(24)
            } else {
                (total_cells * 9) / 20
            };
            if enclosed.len() >= max_trap_cells {
                // Cap closure footprint at the crestal dome contour rather than flooding across
                // a flat basin apron or regional monocline (<= 10% on large real surveys).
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
        if relief < min_relief_samples.max(0.4) || enclosed.len() < eff_min_cells.max(6) {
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
                "{:.2} ms·km² (~{:.2}M m³ @ nominal 3000 m/s TWT)",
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

/// Parameters controlling 3D Narrow-Band Core-to-Envelope Active-Contour Geobody Refinement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveContourParams {
    /// Maximum narrow-band outward evolution iterations (default `10`).
    pub max_iters: usize,
    /// Hard safety multiplier capping expanded volume relative to initial core (default `3.2`).
    pub max_expansion_ratio: f32,
    /// Lock the upper ceiling at the core's `bbox_min[2]` (prevents salt flanks from re-entering
    /// a severed crestal gas chimney above an hourglass pinch-off).
    pub respect_ceiling: bool,
    /// Prevent unbracketed lateral expansion flush into survey boundaries.
    pub avoid_lateral_edges: bool,
    /// Minimum lateral border margin in cells when `avoid_lateral_edges == true`.
    pub border_margin: usize,
    /// Minimum 6-connected interior neighbor support for curvature-regularized expansion (`2`).
    pub min_neighbor_support: u8,
    /// Maximum coherence allowed inside an expanded low-coherence flank (`0.42`).
    pub max_flank_coherence: f32,
}

impl Default for ActiveContourParams {
    fn default() -> Self {
        Self {
            max_iters: 10,
            max_expansion_ratio: 3.2,
            respect_ceiling: true,
            avoid_lateral_edges: true,
            border_margin: 1,
            min_neighbor_support: 2,
            max_flank_coherence: 0.42,
        }
    }
}

/// Quantitative summary emitted by [`refine_geobody_active_contour`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveContourReport {
    pub initial_voxels: usize,
    pub final_voxels: usize,
    pub added_voxels: usize,
    pub iterations_run: usize,
    pub core_mean_coherence: f32,
    pub expansion_ratio: f32,
}

/// General, volume-agnostic **3D Narrow-Band Core-to-Envelope Active-Contour Geobody Refinement**:
/// evolves a verified inner geobody core (such as an hourglass-pinched salt diapir core or chaotic
/// mound) outward toward the bright coherent boundary reflector envelope (e.g., Top-Salt / Chalk cap)
/// using Chan-Vese acoustic affinity + bright-reflector Dirichlet stopping + 3D mean-curvature
/// regularization (`nb_inside >= min_neighbor_support`), while respecting upper ceiling locks and
/// lateral survey/mute illumination boundaries.
pub fn refine_geobody_active_contour(
    body: &mut Geobody3D,
    raw_seismic: &VolumeBrick,
    coherence: Option<&VolumeBrick>,
    survey: &SurvInfo,
    params: &ActiveContourParams,
) -> ActiveContourReport {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let init_vox = body.voxels.len();
    if init_vox == 0 || n_il < 3 || n_xl < 3 || n_z < 3 || params.max_iters == 0 {
        return ActiveContourReport {
            initial_voxels: init_vox,
            final_voxels: init_vox,
            added_voxels: 0,
            iterations_run: 0,
            core_mean_coherence: 0.0,
            expansion_ratio: 1.0,
        };
    }

    let coh_opt = coherence.filter(|c| {
        c.layout.n_il == n_il && c.layout.n_xl == n_xl && c.layout.n_z == n_z
    });
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    // Estimate global live RMS amplitude & background coherence from strided samples (O(1) fast).
    let step_i = (n_il / 24).max(1);
    let step_x = (n_xl / 24).max(1);
    let step_z = (n_z / 32).max(1);
    let mut ss = 0.0f64;
    let mut live_n = 0usize;
    let mut bg_coh_sum = 0.0f64;
    let mut bg_coh_n = 0usize;
    for i in (0..n_il).step_by(step_i) {
        for x in (0..n_xl).step_by(step_x) {
            for z in (0..n_z).step_by(step_z) {
                let id = idx3(i, x, z);
                let v = raw_seismic.data[id];
                if v.is_finite() && v.abs() > 1e-6 {
                    ss += (v as f64) * (v as f64);
                    live_n += 1;
                    if let Some(c) = coh_opt {
                        let cv = c.data[id];
                        if cv.is_finite() {
                            bg_coh_sum += cv.clamp(0.0, 1.0) as f64;
                            bg_coh_n += 1;
                        }
                    }
                }
            }
        }
    }
    let survey_rms = if live_n > 0 {
        (ss / live_n as f64).sqrt().max(1e-5) as f32
    } else {
        1.0
    };
    let coh_bg = if bg_coh_n > 0 {
        (bg_coh_sum / bg_coh_n as f64) as f32
    } else {
        0.60
    };

    // Helper: local vertical 5-sample RMS envelope around (i, x, z).
    let local_env = |i: usize, x: usize, z: usize| -> f32 {
        let z0 = z.saturating_sub(2);
        let z1 = (z + 2).min(n_z - 1);
        let base = (i * n_xl + x) * n_z;
        let mut s2 = 0.0f32;
        let mut c = 0usize;
        for zz in z0..=z1 {
            let v = raw_seismic.data[base + zz];
            if v.is_finite() {
                s2 += v * v;
                c += 1;
            }
        }
        if c > 0 { (s2 / c as f32).sqrt() } else { 0.0 }
    };

    // Measure core acoustic statistics (core coherence & core envelope).
    let mut core_coh_sum = 0.0f64;
    let mut core_env_sum = 0.0f64;
    let mut vox_vec: Vec<[u32; 3]> = Vec::with_capacity((init_vox as f32 * 1.8) as usize);
    let mut body_set: HashSet<(usize, usize, usize)> = HashSet::with_capacity(init_vox * 2);
    for [vi, vx, vz] in &body.voxels {
        let (i, x, z) = (vi as usize, vx as usize, vz as usize);
        if i < n_il && x < n_xl && z < n_z {
            body_set.insert((i, x, z));
            vox_vec.push([vi, vx, vz]);
            if let Some(c) = coh_opt {
                core_coh_sum += c.data[idx3(i, x, z)].clamp(0.0, 1.0) as f64;
            }
            core_env_sum += local_env(i, x, z) as f64;
        }
    }
    let core_n = vox_vec.len().max(1);
    let coh_core = if coh_opt.is_some() {
        (core_coh_sum / core_n as f64) as f32
    } else {
        0.25
    };
    let env_core = (core_env_sum / core_n as f64) as f32;

    let z_ceil = if params.respect_ceiling {
        body.bbox_min[2]
    } else {
        0
    };
    let z_mid = (body.bbox_min[2] + body.bbox_max[2]) / 2;
    let bmargin = if params.avoid_lateral_edges {
        params.border_margin.max(1)
    } else {
        0
    };
    let max_total_vox = ((core_n as f32) * params.max_expansion_ratio.max(1.0)).ceil() as usize;
    let coh_accept_max = (coh_core + 0.16)
        .min(params.max_flank_coherence)
        .min(coh_bg * 0.84);
    let coh_wall = (coh_bg * 0.78).max(0.42);
    let env_wall = (env_core * 1.45).max(0.58 * survey_rms);
    let env_accept_max = (env_core * 1.65).max(0.68 * survey_rms);
    let env_mute_floor = 0.045 * survey_rms;

    let nbs6: [(isize, isize, isize); 6] = [
        (-1, 0, 0),
        (1, 0, 0),
        (0, -1, 0),
        (0, 1, 0),
        (0, 0, -1),
        (0, 0, 1),
    ];
    let mut frontier: Vec<(usize, usize, usize)> = Vec::new();
    for &(i, x, z) in &body_set {
        let on_boundary = nbs6.iter().any(|&(di, dx, dz)| {
            let ni = i as isize + di;
            let nx = x as isize + dx;
            let nz = z as isize + dz;
            ni >= 0
                && nx >= 0
                && nz >= 0
                && (ni as usize) < n_il
                && (nx as usize) < n_xl
                && (nz as usize) < n_z
                && !body_set.contains(&(ni as usize, nx as usize, nz as usize))
        });
        if on_boundary {
            frontier.push((i, x, z));
        }
    }

    let mut iters_run = 0usize;
    for _iter in 0..params.max_iters {
        if vox_vec.len() >= max_total_vox || frontier.is_empty() {
            break;
        }
        iters_run += 1;
        let mut candidates: HashSet<(usize, usize, usize)> = HashSet::new();
        for &(ci, cx, cz) in &frontier {
            for &(di, dx, dz) in &nbs6 {
                let ni_s = ci as isize + di;
                let nx_s = cx as isize + dx;
                let nz_s = cz as isize + dz;
                if ni_s < bmargin as isize
                    || ni_s + bmargin as isize >= n_il as isize
                    || nx_s < bmargin as isize
                    || nx_s + bmargin as isize >= n_xl as isize
                    || nz_s < z_ceil as isize
                    || nz_s >= n_z as isize
                {
                    continue;
                }
                let key = (ni_s as usize, nx_s as usize, nz_s as usize);
                if !body_set.contains(&key) {
                    candidates.insert(key);
                }
            }
        }

        let mut accepted_this_iter: Vec<(usize, usize, usize)> = Vec::new();
        for &(i, x, z) in &candidates {
            let env = local_env(i, x, z);
            if env < env_mute_floor {
                continue;
            }
            let mut nb_in = 0u8;
            for &(di, dx, dz) in &nbs6 {
                let ni = i as isize + di;
                let nx = x as isize + dx;
                let nz = z as isize + dz;
                if ni >= 0
                    && nx >= 0
                    && nz >= 0
                    && (ni as usize) < n_il
                    && (nx as usize) < n_xl
                    && (nz as usize) < n_z
                    && body_set.contains(&(ni as usize, nx as usize, nz as usize))
                {
                    nb_in += 1;
                }
            }

            if let Some(c) = coh_opt {
                let cv = c.data[idx3(i, x, z)].clamp(0.0, 1.0);
                // Bright coherent Top-Salt / Chalk reflector envelope = hard Dirichlet boundary stop!
                if cv >= coh_wall && env >= env_wall {
                    continue;
                }
                if cv > coh_accept_max || env > env_accept_max {
                    continue;
                }
                let req_nb = if z >= z_mid && cv <= (coh_core + 0.05).min(0.28) {
                    1
                } else {
                    params.min_neighbor_support.max(1)
                };
                if nb_in < req_nb {
                    continue;
                }
            } else if env > env_core * 1.30 || nb_in < params.min_neighbor_support.max(2) {
                continue;
            }
            accepted_this_iter.push((i, x, z));
        }

        if accepted_this_iter.is_empty() {
            break;
        }
        accepted_this_iter.sort_unstable();
        let remaining = max_total_vox.saturating_sub(vox_vec.len());
        if accepted_this_iter.len() > remaining {
            accepted_this_iter.truncate(remaining);
        }
        for &(i, x, z) in &accepted_this_iter {
            body_set.insert((i, x, z));
            vox_vec.push([i as u32, x as u32, z as u32]);
        }
        frontier = accepted_this_iter;
    }

    // Final 1-voxel interior cavity closing (surrounded on >= 5 of 6 faces)
    let mut bmin = [usize::MAX; 3];
    let mut bmax = [0usize; 3];
    for &[vi, vx, vz] in &vox_vec {
        let (i, x, z) = (vi as usize, vx as usize, vz as usize);
        bmin[0] = bmin[0].min(i);
        bmin[1] = bmin[1].min(x);
        bmin[2] = bmin[2].min(z);
        bmax[0] = bmax[0].max(i);
        bmax[1] = bmax[1].max(x);
        bmax[2] = bmax[2].max(z);
    }
    let (si, sx, sz) = (
        bmax[0] - bmin[0] + 1,
        bmax[1] - bmin[1] + 1,
        bmax[2] - bmin[2] + 1,
    );
    let mut closed_extra = Vec::new();
    if si >= 3 && sx >= 3 && sz >= 3 && si * sx * sz <= 4_000_000 {
        let lidx = |li: usize, lx: usize, lz: usize| -> usize { (li * sx + lx) * sz + lz };
        let mut occ = vec![false; si * sx * sz];
        for &[vi, vx, vz] in &vox_vec {
            occ[lidx(
                vi as usize - bmin[0],
                vx as usize - bmin[1],
                vz as usize - bmin[2],
            )] = true;
        }
        for li in 1..si - 1 {
            for lx in 1..sx - 1 {
                for lz in 1..sz - 1 {
                    if occ[lidx(li, lx, lz)] {
                        continue;
                    }
                    let mut nb = 0u8;
                    if occ[lidx(li - 1, lx, lz)] { nb += 1; }
                    if occ[lidx(li + 1, lx, lz)] { nb += 1; }
                    if occ[lidx(li, lx - 1, lz)] { nb += 1; }
                    if occ[lidx(li, lx + 1, lz)] { nb += 1; }
                    if occ[lidx(li, lx, lz - 1)] { nb += 1; }
                    if occ[lidx(li, lx, lz + 1)] { nb += 1; }
                    if nb >= 5 {
                        closed_extra.push([
                            (bmin[0] + li) as u32,
                            (bmin[1] + lx) as u32,
                            (bmin[2] + lz) as u32,
                        ]);
                    }
                }
            }
        }
    }
    vox_vec.extend_from_slice(&closed_extra);

    let final_vox = vox_vec.len();
    if final_vox > init_vox {
        let n = final_vox as f64;
        let (mut ci, mut cx, mut cz) = (0.0f64, 0.0f64, 0.0f64);
        for &[vi, vx, vz] in &vox_vec {
            ci += vi as f64;
            cx += vx as f64;
            cz += vz as f64;
        }
        let voxel_vol_m3 = survey.voxel_volume_m3();
        body.bbox_min = bmin;
        body.bbox_max = bmax;
        body.centroid_grid = [(ci / n) as f32, (cx / n) as f32, (cz / n) as f32];
        body.gross_rock_volume_m3 = n * voxel_vol_m3;
        body.voxels = vox_vec.into();
    }

    ActiveContourReport {
        initial_voxels: init_vox,
        final_voxels: final_vox,
        added_voxels: final_vox.saturating_sub(init_vox),
        iterations_run: iters_run,
        core_mean_coherence: coh_core,
        expansion_ratio: final_vox as f32 / init_vox.max(1) as f32,
    }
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

    // Local vertical RMS envelope (±2 samples) & per-trace top/bottom mute detection in parallel
    let stride_il = n_xl * n_z;
    let mut local_env = vec![0.0f32; total];
    let mut raw_mute = vec![false; total];
    let mut trace_live_bounds = vec![(n_z, 0usize); n_il * n_xl];
    let mute_floor = 0.03 * rms;
    let bot_mute_guard_sz = (n_z / 25).clamp(4, 14);
    let top_mute_guard_sz = (n_z / 30).clamp(3, 8);
    local_env
        .par_chunks_mut(stride_il)
        .zip(raw_mute.par_chunks_mut(stride_il))
        .zip(trace_live_bounds.par_chunks_mut(n_xl))
        .enumerate()
        .for_each(|(il, ((env_slab, mute_slab), bounds_row))| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw_seismic.data[il_off + tr_off..il_off + tr_off + n_z];
                let mut first_live = n_z;
                let mut last_live = 0usize;
                for z in 0..n_z {
                    let v = tr[z];
                    if v.is_finite() && v.abs() >= mute_floor {
                        if first_live == n_z {
                            first_live = z;
                        }
                        last_live = z;
                    }
                }
                bounds_row[xl] = (first_live, last_live);
                let trace_dead = first_live >= n_z;
                let bot_guard = if !trace_dead && last_live + 3 < n_z {
                    bot_mute_guard_sz
                } else {
                    0
                };
                let top_guard = if !trace_dead && first_live > 3 {
                    top_mute_guard_sz
                } else {
                    0
                };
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
                    if trace_dead
                        || env < mute_floor
                        || (top_guard > 0 && z < first_live.saturating_add(top_guard))
                        || (bot_guard > 0 && z > last_live.saturating_sub(bot_guard))
                    {
                        mute_slab[loc] = true;
                    }
                }
            }
        });
    // Live section vertical bounds (median first_live & last_live across live traces) for salt-rooting test
    let mut live_firsts: Vec<usize> = trace_live_bounds
        .iter()
        .filter(|&&(fl, _)| fl < n_z)
        .map(|&(fl, _)| fl)
        .collect();
    let mut live_lasts: Vec<usize> = trace_live_bounds
        .iter()
        .filter(|&&(fl, _)| fl < n_z)
        .map(|&(_, ll)| ll)
        .collect();
    let (live_z_lo, live_z_hi) = if !live_firsts.is_empty() {
        live_firsts.sort_unstable();
        live_lasts.sort_unstable();
        (
            live_firsts[live_firsts.len() / 2],
            live_lasts[live_lasts.len() / 2],
        )
    } else {
        (0, n_z.saturating_sub(1))
    };
    let lower_35_z =
        live_z_lo as f32 + 0.65 * (live_z_hi.saturating_sub(live_z_lo)) as f32;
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
    let d_il_m = survey.il_step_meters();
    let d_xl_m = survey.xl_step_meters();
    let dz_m = survey.z_step_meters_nominal();
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();
    let mut raw_bodies: Vec<(Geobody3D, f32, f32, f32)> = Vec::new(); // (body, flank_ratio, mean_coh, rms_ratio)
    let min_vox = min_voxels.max(25);
    let min_z_span = if n_z >= 80 {
        12
    } else if n_z <= 32 {
        6
    } else {
        10
    };
    let border_margin = if n_il.min(n_xl) >= 16 { 2usize } else { 1usize };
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

                // Morphological vertical necking / pinch-off split:
                // cleanly sever narrow vertical crestal fluid-escape chimneys seamlessly connected
                // to the apex of a broader deep-rooted salt diapir bulb.
                let init_z_span = bmax[2] - bmin[2] + 1;
                if init_z_span >= 16 && voxels.len() >= min_vox {
                    let z0_orig = bmin[2];
                    let mut area_z = vec![0usize; init_z_span];
                    for &[_, _, vz] in &voxels {
                        area_z[vz as usize - z0_orig] += 1;
                    }
                    let mut sm_area = vec![0.0f64; init_z_span];
                    for k in 0..init_z_span {
                        let k0 = k.saturating_sub(1);
                        let k1 = (k + 1).min(init_z_span - 1);
                        let sum_w: usize = area_z[k0..=k1].iter().sum();
                        sm_area[k] = sum_w as f64 / (k1 - k0 + 1) as f64;
                    }
                    let base_start_rel = init_z_span / 2;
                    let mut base_areas: Vec<f64> = area_z[base_start_rel..init_z_span]
                        .iter()
                        .map(|&a| a as f64)
                        .collect();
                    base_areas.sort_by(|a, b| a.total_cmp(b));
                    let p85_idx = (((base_areas.len().saturating_sub(1)) as f64) * 0.85).round()
                        as usize;
                    let a_base_peak = base_areas
                        .get(p85_idx)
                        .copied()
                        .unwrap_or(0.0)
                        .max(1.0);
                    let mut z_base_peak_rel = base_start_rel;
                    let mut best_base_sm = -1.0f64;
                    for (off, &sa) in sm_area[base_start_rel..init_z_span].iter().enumerate() {
                        if sa > best_base_sm {
                            best_base_sm = sa;
                            z_base_peak_rel = base_start_rel + off;
                        }
                    }
                    let d_base_m =
                        2.0 * (a_base_peak * cell_area_m2 / std::f64::consts::PI).sqrt();
                    let neck_area_thresh = 0.32 * a_base_peak;
                    let neck_diam_thresh = 0.56 * d_base_m;

                    let mut consec = 0usize;
                    let mut k_entry = 0usize;
                    let mut neck_found = false;
                    for k in (0..z_base_peak_rel).rev() {
                        let diam_m =
                            2.0 * (sm_area[k] * cell_area_m2 / std::f64::consts::PI).sqrt();
                        if sm_area[k] < neck_area_thresh || diam_m < neck_diam_thresh {
                            if consec == 0 {
                                k_entry = k;
                            }
                            consec += 1;
                            if consec >= 3 {
                                neck_found = true;
                                break;
                            }
                        } else {
                            consec = 0;
                        }
                    }

                    if neck_found {
                        // Refine cut downward across any smoothing transition so no narrow chimney
                        // stub remains atop the diapir, AND check for bimodal hourglass waists
                        // (detached overlying chaotic dome/gas cloud bridged via a narrow interior valley).
                        let mut k_cut = k_entry;
                        while k_cut + 1 < z_base_peak_rel
                            && (area_z[k_cut + 1] as f64) < neck_area_thresh
                        {
                            k_cut += 1;
                        }
                        let z_neck = (z0_orig + k_cut + 1).min(bmax[2]);
                        let upper_z_span_vox = z_neck.saturating_sub(z0_orig);
                        if upper_z_span_vox >= 4
                            && (upper_z_span_vox as f64) >= 0.10 * (init_z_span as f64)
                        {
                            let mut upper_areas: Vec<f64> = area_z[0..upper_z_span_vox]
                                .iter()
                                .copied()
                                .filter(|&a| a > 0)
                                .map(|a| a as f64)
                                .collect();
                            if !upper_areas.is_empty() {
                                upper_areas.sort_by(|a, b| a.total_cmp(b));
                                let med_upper_area = upper_areas[upper_areas.len() / 2];
                                let upper_median_diam_m = (2.0
                                    * (med_upper_area * cell_area_m2 / std::f64::consts::PI)
                                        .sqrt())
                                .max(1.0);
                                let upper_z_span_m = (upper_z_span_vox as f64) * dz_m;
                                let is_skinny_chimney =
                                    upper_z_span_m / upper_median_diam_m >= 0.65;

                                // Bimodal hourglass check: find upper peak in `[0..k_cut]` and
                                // exact interior minimum valley strictly between `k_upper_peak`
                                // and `z_base_peak_rel`!
                                let mut k_upper_peak = 0usize;
                                let mut a_upper_peak = 0.0f64;
                                for (k, &sa) in sm_area[0..k_cut].iter().enumerate() {
                                    if sa > a_upper_peak {
                                        a_upper_peak = sa;
                                        k_upper_peak = k;
                                    }
                                }
                                let mut k_valley = k_cut;
                                let mut a_valley = sm_area[k_cut];
                                if k_upper_peak + 1 < z_base_peak_rel {
                                    a_valley = f64::INFINITY;
                                    for k in (k_upper_peak + 1)..z_base_peak_rel {
                                        if area_z[k] > 0 && sm_area[k] < a_valley {
                                            a_valley = sm_area[k];
                                            k_valley = k;
                                        }
                                    }
                                }
                                let a_valley_safe = a_valley.max(1.0);
                                let is_bimodal_hourglass = k_upper_peak + 3 <= k_valley
                                    && a_upper_peak >= 1.55 * a_valley_safe
                                    && a_base_peak >= 2.5 * a_valley_safe
                                    && a_valley_safe <= 0.35 * a_base_peak;
                                let z_cut_final = if is_bimodal_hourglass && !is_skinny_chimney {
                                    (z0_orig + k_valley + 1).max(z0_orig + 4).min(bmax[2])
                                } else {
                                    z_neck
                                };
                                let lower_voxels = voxels
                                    .iter()
                                    .filter(|v| (v[2] as usize) >= z_cut_final)
                                    .count();
                                if (is_skinny_chimney || is_bimodal_hourglass)
                                    && lower_voxels >= min_vox
                                    && bmax[2].saturating_sub(z_cut_final) + 1 >= min_z_span
                                {
                                    voxels.retain(|v| (v[2] as usize) >= z_cut_final);
                                    bmin = [usize::MAX, usize::MAX, usize::MAX];
                                    bmax = [0, 0, 0];
                                    sum_i = 0.0;
                                    sum_x = 0.0;
                                    sum_z = 0.0;
                                    sum_sc = 0.0;
                                    sum_coh = 0.0;
                                    sum_env = 0.0;
                                    peak = 0.0;
                                    for &[vi, vx, vz] in &voxels {
                                        let (ci, cx, cz) =
                                            (vi as usize, vx as usize, vz as usize);
                                        let cid = idx3(ci, cx, cz);
                                        bmin[0] = bmin[0].min(ci);
                                        bmin[1] = bmin[1].min(cx);
                                        bmin[2] = bmin[2].min(cz);
                                        bmax[0] = bmax[0].max(ci);
                                        bmax[1] = bmax[1].max(cx);
                                        bmax[2] = bmax[2].max(cz);
                                        sum_i += ci as f64;
                                        sum_x += cx as f64;
                                        sum_z += cz as f64;
                                        let sc_v = smooth[cid];
                                        sum_sc += sc_v as f64;
                                        if let Some(coh) = coh_opt {
                                            sum_coh += coh.data[cid].clamp(0.0, 1.0) as f64;
                                        }
                                        sum_env += local_env[cid] as f64;
                                        peak = peak.max(sc_v);
                                    }
                                }
                            }
                        }
                    }
                }

                // Reject survey-boundary artifacts (migration-taper / edge-flush noise blobs).
                // Note: touching the bottom face `z == n_z - 1` is GOOD (diapirs root at depth!);
                // only outer LATERAL walls (`il == 0`, `il == n_il - 1`, `xl == 0`, `xl == n_xl - 1`) are penalized.
                let border_voxels = voxels
                    .iter()
                    .filter(|&&[vi, vx, _]| {
                        let (i, x) = (vi as usize, vx as usize);
                        i < border_margin
                            || i + border_margin >= n_il
                            || x < border_margin
                            || x + border_margin >= n_xl
                    })
                    .count();
                let border_touch_frac = border_voxels as f32 / voxels.len().max(1) as f32;
                let touches_lateral_edge =
                    bmin[0] == 0 || bmax[0] + 1 >= n_il || bmin[1] == 0 || bmax[1] + 1 >= n_xl;
                if border_touch_frac > 0.12 {
                    continue;
                }

                let z_span = bmax[2] - bmin[2] + 1;
                let il_span = bmax[0] - bmin[0] + 1;
                let xl_span = bmax[1] - bmin[1] + 1;
                let h_span = il_span.max(xl_span);
                let z_span_m = (z_span as f64) * dz_m;
                let h_span_m = ((il_span as f64) * d_il_m).max((xl_span as f64) * d_xl_m);
                if voxels.len() < min_vox || z_span < min_z_span {
                    continue;
                }
                // Distinguish Salt Diapirs from narrow vertical crestal Gas Chimneys:
                // reject thin pencil-like vertical pipes that do NOT root into the lower 35% of the live section!
                let roots_deep = (bmax[2] as f32) >= lower_35_z;
                if !roots_deep && h_span < 8 && (z_span as f32 / (h_span.max(1) as f32)) > 2.2 {
                    continue;
                }
                // Large surveys require genuine vertical diapiric relief (>= 180 m) and reject
                // thin pancake / tabular edge sheets
                if n_z >= 80 && z_span_m < 180.0 {
                    continue;
                }
                if (z_span as f32) < (h_span as f32) * 0.25 && z_span < 12 {
                    continue;
                }
                if n_z >= 80 && h_span_m > 1e-3 && (z_span_m / h_span_m) < 0.12 && z_span_m < 320.0
                {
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
                // Reject edge-flush noise blobs touching any single outer lateral survey wall
                // along > 30% of the body's lateral footprint perimeter!
                if touches_lateral_edge {
                    let mut perim_cells = 0usize;
                    let mut wall_il0 = 0usize;
                    let mut wall_il_max = 0usize;
                    let mut wall_xl0 = 0usize;
                    let mut wall_xl_max = 0usize;
                    for &(fi, fx) in &footprint_cols {
                        let is_perim = fi == 0
                            || fi + 1 == n_il
                            || fx == 0
                            || fx + 1 == n_xl
                            || !footprint_cols.contains(&(fi - 1, fx))
                            || !footprint_cols.contains(&(fi + 1, fx))
                            || !footprint_cols.contains(&(fi, fx - 1))
                            || !footprint_cols.contains(&(fi, fx + 1));
                        if is_perim {
                            perim_cells += 1;
                        }
                        if fi == 0 {
                            wall_il0 += 1;
                        }
                        if fi + 1 == n_il {
                            wall_il_max += 1;
                        }
                        if fx == 0 {
                            wall_xl0 += 1;
                        }
                        if fx + 1 == n_xl {
                            wall_xl_max += 1;
                        }
                    }
                    let max_wall = wall_il0.max(wall_il_max).max(wall_xl0).max(wall_xl_max);
                    if (max_wall as f32 / perim_cells.max(1) as f32) > 0.30 {
                        continue;
                    }
                }
                let lateral_frac = footprint_cols.len() as f32 / (n_il * n_xl).max(1) as f32;
                // Require genuine columnar coherence (reject thin tilted sheets / pancake blobs)
                let mean_col_z = voxels.len() as f32 / footprint_cols.len().max(1) as f32;
                let min_mean_col_z = if n_z >= 80 { 5.0 } else { 2.5 };
                if mean_col_z < min_mean_col_z {
                    continue;
                }
                // Reject huge horizontal boundary slabs (water column / top-mute / deep basement layers)
                if lateral_frac > 0.40 && (bmin[2] <= 2 || bmax[2] + 3 >= n_z) {
                    continue;
                }
                let mut halo_seen = HashSet::<(usize, usize, usize)>::new();
                for &(vi, vx, vz) in &body_set {
                    for &(di, dx) in &[
                        (-1isize, 0isize),
                        (1, 0),
                        (0, -1),
                        (0, 1),
                        (-2, 0),
                        (2, 0),
                        (0, -2),
                        (0, 2),
                        (-3, 0),
                        (3, 0),
                        (0, -3),
                        (0, 3),
                    ] {
                        let hi = vi as isize + di;
                        let hx = vx as isize + dx;
                        if hi < 0 || hx < 0 || hi >= n_il as isize || hx >= n_xl as isize {
                            continue;
                        }
                        let (hiu, hxu) = (hi as usize, hx as usize);
                        if !body_set.contains(&(hiu, hxu, vz)) && halo_seen.insert((hiu, hxu, vz)) {
                            let hid = idx3(hiu, hxu, vz);
                            let touches_body_rim = (hiu > 0 && body_set.contains(&(hiu - 1, hxu, vz)))
                                || (hiu + 1 < n_il && body_set.contains(&(hiu + 1, hxu, vz)))
                                || (hxu > 0 && body_set.contains(&(hiu, hxu - 1, vz)))
                                || (hxu + 1 < n_xl && body_set.contains(&(hiu, hxu + 1, vz)));
                            let dist_step = di.abs().max(dx.abs());
                            if dist_step <= 2 || touches_body_rim {
                                halo_total += 1;
                                if raw_mute[hid] {
                                    mute_touch += 1;
                                    continue;
                                }
                            } else if raw_mute[hid] {
                                continue;
                            }
                            if let Some(dm) = dip_mag
                                && has_dip
                            {
                                halo_dip += dm.data[hid].abs() as f64;
                                halo_dip_cnt += 1;
                            }
                            // Measure host-rock coherence strictly outside the 1-cell boxcar smooth rim
                            // (or at distance 1 if the survey is tiny) so sharp salt walls don't
                            // bias host-rock coherence downward.
                            if let Some(coh) = coherence
                                && has_coh
                                && (!touches_body_rim || n_il.min(n_xl) < 12)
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
                // Non-rooted (floating) mid-section bodies on full-depth surveys (`n_z >= 80`)
                // require true detached allochthonous salt canopy scale (>= 500 m, >= 12% of live
                // section height, V/H >= 0.30, and strong flank dip pull-up >= 1.75x); thin floating
                // dim/chaotic stratigraphic shale/marl lenses or MTCs are rejected.
                if n_z >= 80 && !roots_deep {
                    let live_z_span = live_z_hi.saturating_sub(live_z_lo).max(1) as f64;
                    let z_rel_frac = (z_span as f64) / live_z_span;
                    let equiv_diam_m = (2.0
                        * ((footprint_cols.len() as f64) * cell_area_m2 / std::f64::consts::PI)
                            .sqrt())
                    .max(1.0);
                    let floating_allochthonous_ok = z_span_m >= 500.0
                        && z_rel_frac >= 0.12
                        && (z_span_m / equiv_diam_m) >= 0.30
                        && (!has_dip || flank_ratio >= 1.75);
                    if !floating_allochthonous_ok {
                        continue;
                    }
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

    // 3D 1-voxel morphological hole-closing pass on accepted salt bodies:
    // fill enclosed interior cavities surrounded on >= 5 of 6 faces by salt so cores stay cohesive.
    for (body, _, _, _) in &mut raw_bodies {
        let [i0, x0, z0] = body.bbox_min;
        let [i1, x1, z1] = body.bbox_max;
        let si = i1 - i0 + 1;
        let sx = x1 - x0 + 1;
        let sz = z1 - z0 + 1;
        if si >= 3 && sx >= 3 && sz >= 3 && si * sx * sz <= 4_000_000 {
            let lidx = |li: usize, lx: usize, lz: usize| -> usize { (li * sx + lx) * sz + lz };
            let mut occ = vec![false; si * sx * sz];
            let mut vox_vec: Vec<[u32; 3]> = Vec::with_capacity(body.voxels.len());
            for [vi, vx, vz] in &body.voxels {
                occ[lidx(vi as usize - i0, vx as usize - x0, vz as usize - z0)] = true;
                vox_vec.push([vi, vx, vz]);
            }
            let mut added = Vec::new();
            for li in 1..si - 1 {
                for lx in 1..sx - 1 {
                    for lz in 1..sz - 1 {
                        if occ[lidx(li, lx, lz)] {
                            continue;
                        }
                        let gi = i0 + li;
                        let gx = x0 + lx;
                        let gz = z0 + lz;
                        if near_mute[idx3(gi, gx, gz)] {
                            continue;
                        }
                        let mut nb_salt = 0u8;
                        if occ[lidx(li - 1, lx, lz)] { nb_salt += 1; }
                        if occ[lidx(li + 1, lx, lz)] { nb_salt += 1; }
                        if occ[lidx(li, lx - 1, lz)] { nb_salt += 1; }
                        if occ[lidx(li, lx + 1, lz)] { nb_salt += 1; }
                        if occ[lidx(li, lx, lz - 1)] { nb_salt += 1; }
                        if occ[lidx(li, lx, lz + 1)] { nb_salt += 1; }
                        if nb_salt >= 5 {
                            added.push([gi as u32, gx as u32, gz as u32]);
                        }
                    }
                }
            }
            if !added.is_empty() {
                vox_vec.extend_from_slice(&added);
                let n = vox_vec.len() as f64;
                let (mut ci, mut cx, mut cz) = (0.0f64, 0.0f64, 0.0f64);
                for &[vi, vx, vz] in &vox_vec {
                    ci += vi as f64;
                    cx += vx as f64;
                    cz += vz as f64;
                }
                body.centroid_grid = [(ci / n) as f32, (cx / n) as f32, (cz / n) as f32];
                body.gross_rock_volume_m3 = n * voxel_vol_m3;
                body.voxels = vox_vec.into();
            }
        }

        // 3D Narrow-Band Core-to-Envelope Active-Contour Flank Refinement:
        // evolves verified hourglass-pinched salt cores outward toward the bright Top-Salt
        // reflector envelope with 3D curvature regularization (`nb >= 2`), ceiling lock
        // (`z >= orig_z_min`), and lateral illumination guards.
        let ac_params = ActiveContourParams {
            max_iters: 10,
            max_expansion_ratio: 3.2,
            respect_ceiling: true,
            avoid_lateral_edges: true,
            border_margin,
            min_neighbor_support: 2,
            ..ActiveContourParams::default()
        };
        let _ = refine_geobody_active_contour(
            body,
            raw_seismic,
            coh_opt,
            survey,
            &ac_params,
        );
    }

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

    // Parallel per-Z statistics over live non-mute samples (also tracks per-Z live RMS for AGC guard)
    let stride_il = n_xl * n_z;
    let z_triples: Vec<(f64, f64, usize)> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut s = 0.0f64;
            let mut sq = 0.0f64;
            let mut c = 0usize;
            for il in 0..n_il {
                let il_off = il * stride_il;
                for xl in 0..n_xl {
                    let id = il_off + xl * n_z + z;
                    let v = mag[id];
                    if v.is_finite() && v > 1e-6 {
                        s += v as f64;
                        let rv = raw_seismic.data[id];
                        let r = if rv.is_finite() { rv as f64 } else { v as f64 };
                        sq += r * r;
                        c += 1;
                    }
                }
            }
            (s, sq, c)
        })
        .collect();
    let z_sum: Vec<f64> = z_triples.iter().map(|p| p.0).collect();
    let z_sq: Vec<f64> = z_triples.iter().map(|p| p.1).collect();
    let z_cnt: Vec<usize> = z_triples.iter().map(|p| p.2).collect();
    let sum_m: f64 = z_sum.iter().sum();
    let live_cnt: usize = z_cnt.iter().sum();
    if live_cnt == 0 {
        return Vec::new();
    }

    // AGC-volume guard: detect AGC-balanced volumes by survey name or flat interior depth-RMS CV < 0.10.
    // On AGC volumes, true-amplitude bright spots cannot be trusted without structural/flat-spot corroboration.
    let mut is_agc_volume = survey.name.to_ascii_lowercase().contains("agc");
    if !is_agc_volume && n_z >= 100 {
        let z_lo = n_z / 5;
        let z_hi = (n_z * 4) / 5;
        let mut z_rms_vals = Vec::with_capacity(z_hi.saturating_sub(z_lo));
        for z in z_lo..z_hi {
            if z_cnt[z] >= 16 {
                let z_rms = (z_sq[z] / z_cnt[z] as f64).sqrt();
                if z_rms.is_finite() && z_rms > 1e-9 {
                    z_rms_vals.push(z_rms);
                }
            }
        }
        if z_rms_vals.len() >= 20 {
            let m = z_rms_vals.iter().sum::<f64>() / z_rms_vals.len() as f64;
            let var = z_rms_vals
                .iter()
                .map(|&v| (v - m) * (v - m))
                .sum::<f64>()
                / z_rms_vals.len() as f64;
            let cv = var.sqrt() / m.max(1e-12);
            if cv < 0.10 {
                is_agc_volume = true;
            }
        }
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
    let voxel_vol_m3 = survey.voxel_volume_m3();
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

                // Strict lateral footprint localization: reject regional stratigraphic sheets
                // (seafloor, chalk, carbonate, regional coal seams > 6% on normal/large surveys!)
                let mut col_max_z = std::collections::HashMap::<(u32, u32), u32>::new();
                for &[vi, vx, vz] in &voxels {
                    col_max_z
                        .entry((vi, vx))
                        .and_modify(|cur| *cur = (*cur).max(vz))
                        .or_insert(vz);
                }
                let footprint_frac = col_max_z.len() as f32 / (n_il * n_xl).max(1) as f32;
                let max_area_frac = if n_il * n_xl >= 400 { 0.06 } else { 0.25 };
                if footprint_frac > max_area_frac {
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

                // AGC-volume falsification bar: without true-amplitude calibration, require
                // tight localization (< 3%), strong soft-kick polarity (>= 70%), AND either
                // structural closure conformance (> 25%) or a cross-cutting flat spot!
                if is_agc_volume && !is_hard_lithology {
                    let agc_confirmed = footprint_frac < 0.03
                        && neg_frac >= 0.70
                        && (closure_overlap_frac > 0.25 || cross_cutting_flat_spot);
                    if !agc_confirmed {
                        continue;
                    }
                }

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
    let agc_col = [0.88, 0.72, 0.36, 0.85];
    let mut results = Vec::new();
    for (idx, mut c) in cands.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let is_unverified_agc =
            is_agc_volume && !c.is_hard_lithology && !c.cross_cutting_flat_spot;
        let (name, kind, col) = if c.is_hard_lithology {
            (
                format!("Hard Amplitude Anomaly {}", idx + 1),
                "Amplitude Anomaly",
                lith_col,
            )
        } else if is_unverified_agc {
            (
                format!("AGC Amplitude Anomaly {}", idx + 1),
                "AGC Amplitude Anomaly (Unverified)",
                agc_col,
            )
        } else {
            (format!("Gas DHI {}", idx + 1), "Gas Show", gas_col)
        };
        c.body.id = gb_id;
        c.body.name = format!("{name} Body");
        c.body.color = col;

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
        st.render_mode = StructureRenderMode::Glass;
        st.opacity = 0.68;
        st.confidence = if is_unverified_agc {
            c.dhi_score.min(0.58)
        } else {
            c.dhi_score
        };
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "{} (SNR {:.1}x, {} voxels) at Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: soft-kick {:.0}%, freq-shadow {:+.0}%, cross-cutting flat spot: {}, closure overlap {:.0}%.",
            if c.is_hard_lithology {
                "Localized hard-polarity amplitude anomaly (non-DHI)"
            } else if is_unverified_agc {
                "AGC-equalized localized soft-kick amplitude anomaly (unverified bright spot; AGC equalization prevents true-amplitude verification without near/far stacks)"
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
        } else if is_unverified_agc {
            "AGC equalization normalizes trace amplitudes and prevents true-amplitude bright-spot verification without near/far stacks or a structural-cutting flat spot — downgraded from Gas Show to unverified AGC amplitude anomaly.".into()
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
                // Identify true dead trace / top-mute prefix / bottom-mute suffix ONLY
                // (never mask acoustically transparent marine shale intervals between live reflectors!)
                let mut first_live = n_z;
                let mut last_live = 0usize;
                for z in 0..n_z {
                    let v = tr[z];
                    if v.is_finite() && v.abs() >= mute_floor {
                        if first_live == n_z {
                            first_live = z;
                        }
                        last_live = z;
                    }
                }
                let trace_dead = first_live >= n_z;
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
                    if trace_dead || z < first_live.saturating_sub(1) || z > last_live + 1 {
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
        for [gi, gx, gz] in &gb.voxels {
            let (gi, gx, gz) = (gi as usize, gx as usize, gz as usize);
            if gi < n_il && gx < n_xl && gz < n_z {
                masked[idx3(gi, gx, gz)] = true;
            }
        }
    }

    // 2. Per-Z-level lateral z-score normalization (eliminates depth gain & flat regional sheets!)
    let kneg_opt = inputs.curvature_neg.filter(|_| has_kneg);
    let coh_opt = inputs.coherence.filter(|_| has_coh);

    let (mut e_sq, mut e_cnt) = (0.0f64, 0usize);
    for i in 0..total {
        if !masked[i] && energy[i] > 0.0 {
            let v = energy[i] as f64;
            e_sq += v * v;
            e_cnt += 1;
        }
    }
    let global_e_rms = if e_cnt > 0 {
        (e_sq / e_cnt as f64).sqrt() as f32
    } else {
        0.0
    };
    let global_std_floor = (0.08 * global_e_rms).max(1e-4);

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
            let min_meaningful_std = (mean_e * 0.08).max(global_std_floor);
            let valid_e = std_e >= min_meaningful_std;
            let valid_k = has_kneg && std_k >= 1e-4;
            (mean_e, std_e.max(global_std_floor), valid_e, mean_k, std_k.max(1e-5), valid_k)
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
    let bin_il = survey.il_step_meters() as f32;
    let bin_xl = survey.xl_step_meters() as f32;
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();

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
                let area_m2 = (footprint_cnt as f64 * cell_area_m2) as f32;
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

/// Trace a smooth, closed bank-to-bank outer-perimeter [`Polygon3D`] around a 2D channel
/// planform footprint `(il, xl) -> (weighted_z_sum, weight_sum)` using directed boundary
/// half-edge chaining, largest outer-loop selection, and 2-pass closed Chaikin smoothing.
pub fn trace_closed_mask_outer_polygon(
    name: impl Into<String>,
    category: impl Into<String>,
    color: [f32; 4],
    cell_map: &std::collections::HashMap<(usize, usize), (f64, f64)>,
    n_il: usize,
    n_xl: usize,
) -> Polygon3D {
    let mut poly = Polygon3D::new(name, category, color);
    poly.closed = true;
    poly.filled = true;
    if cell_map.is_empty() {
        return poly;
    }

    let mut il_min = usize::MAX;
    let mut il_max = 0usize;
    let mut xl_min = usize::MAX;
    let mut xl_max = 0usize;
    let mut z_sum_all = 0.0f64;
    let mut w_sum_all = 0.0f64;
    for (&(i, x), &(zs, ws)) in cell_map {
        il_min = il_min.min(i);
        il_max = il_max.max(i);
        xl_min = xl_min.min(x);
        xl_max = xl_max.max(x);
        z_sum_all += zs;
        w_sum_all += ws;
    }
    let fallback_z = (z_sum_all / w_sum_all.max(1e-6)) as f32;

    let h = il_max - il_min + 1;
    let w = xl_max - xl_min + 1;
    let ph = h + 2;
    let pw = w + 2;
    let mut occ = vec![false; ph * pw];
    let mut z_grid = vec![fallback_z; ph * pw];
    for (&(i, x), &(zs, ws)) in cell_map {
        let r = i - il_min + 1;
        let c = x - xl_min + 1;
        occ[r * pw + c] = true;
        z_grid[r * pw + c] = (zs / ws.max(1e-6)) as f32;
    }

    // Flood-fill the exterior starting from padded corner (0, 0) so EVERY interior hole of any
    // size is closed prior to contour extraction — guarantees strictly a single simple outer bank
    // contour without doubled inner loops!
    let mut exterior = vec![false; ph * pw];
    let mut ext_q = VecDeque::new();
    exterior[0] = true;
    ext_q.push_back((0usize, 0usize));
    while let Some((r, c)) = ext_q.pop_front() {
        for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nc >= 0 && (nr as usize) < ph && (nc as usize) < pw {
                let (nr, nc) = (nr as usize, nc as usize);
                let id = nr * pw + nc;
                if !exterior[id] && !occ[id] {
                    exterior[id] = true;
                    ext_q.push_back((nr, nc));
                }
            }
        }
    }
    for r in 1..=h {
        for c in 1..=w {
            let id = r * pw + c;
            if !occ[id] && !exterior[id] {
                occ[id] = true;
            }
        }
    }

    // Emit directed CCW boundary half-edges on dual vertices `(vr, vc)` in `[0..=h+1, 0..=w+1]`
    let mut adj: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    let mut add_edge = |a: (usize, usize), b: (usize, usize)| {
        adj.entry(a).or_default().push(b);
    };
    for r in 1..=h {
        for c in 1..=w {
            if !occ[r * pw + c] {
                continue;
            }
            if !occ[(r - 1) * pw + c] {
                add_edge((r, c + 1), (r, c));
            }
            if !occ[(r + 1) * pw + c] {
                add_edge((r + 1, c), (r + 1, c + 1));
            }
            if !occ[r * pw + c - 1] {
                add_edge((r, c), (r + 1, c));
            }
            if !occ[r * pw + c + 1] {
                add_edge((r + 1, c + 1), (r, c + 1));
            }
        }
    }

    // Chain directed loops; at diagonal saddle vertices, choose `cross > 0` (turns around the
    // occupied interior) so checkerboard corners split into strictly simple non-crossing loops!
    let mut best_loop: Vec<(usize, usize)> = Vec::new();
    let mut best_area = 0.0f64;

    loop {
        let start = adj
            .iter()
            .find_map(|(&k, v)| (!v.is_empty()).then_some(k));
        let Some(s_vert) = start else {
            break;
        };
        let next0 = adj.get_mut(&s_vert).unwrap().pop().unwrap();
        let mut ring = vec![s_vert, next0];
        let mut prev = s_vert;
        let mut cur = next0;
        let max_steps = (h + w + 4) * 16;
        for _ in 0..max_steps {
            if cur == s_vert {
                ring.pop(); // closed!
                break;
            }
            let Some(outs) = adj.get_mut(&cur) else {
                break;
            };
            if outs.is_empty() {
                break;
            }
            let pick_idx = if outs.len() == 1 {
                0
            } else {
                // Keep occupied interior strictly on the left (`cross > 0`) to prevent figure-8 crossings
                let dir_in = (cur.0 as isize - prev.0 as isize, cur.1 as isize - prev.1 as isize);
                let mut best_i = 0usize;
                let mut best_rank = i32::MIN;
                for (oi, &cand) in outs.iter().enumerate() {
                    let dir_out = (
                        cand.0 as isize - cur.0 as isize,
                        cand.1 as isize - cur.1 as isize,
                    );
                    let cross = dir_in.0 * dir_out.1 - dir_in.1 * dir_out.0;
                    let dot = dir_in.0 * dir_out.0 + dir_in.1 * dir_out.1;
                    let rank = if cross > 0 {
                        3
                    } else if cross == 0 && dot > 0 {
                        2
                    } else {
                        1
                    };
                    if rank > best_rank {
                        best_rank = rank;
                        best_i = oi;
                    }
                }
                best_i
            };
            let nxt = outs.swap_remove(pick_idx);
            prev = cur;
            cur = nxt;
            ring.push(cur);
        }

        if ring.len() >= 4 {
            let mut area2 = 0.0f64;
            for k in 0..ring.len() {
                let a = ring[k];
                let b = ring[(k + 1) % ring.len()];
                area2 += (a.0 as f64) * (b.1 as f64) - (b.0 as f64) * (a.1 as f64);
            }
            // Only accept positively oriented outer boundary loops (never inner holes)
            if area2 > 0.0 {
                let area = 0.5 * area2;
                if area > best_area {
                    best_area = area;
                    best_loop = ring;
                }
            }
        }
    }

    if best_loop.len() < 3 {
        return poly;
    }

    // Convert dual-grid vertices `(vr, vc)` -> continuous `(il, xl, z)` wrapped tightly around banks
    let max_il = n_il.saturating_sub(1) as f32;
    let max_xl = n_xl.saturating_sub(1) as f32;
    let mut verts: Vec<[f32; 3]> = best_loop
        .into_iter()
        .map(|(vr, vc)| {
            let mut zs = 0.0f32;
            let mut zc = 0.0f32;
            for dr in [0isize, -1] {
                for dc in [0isize, -1] {
                    let rr = vr as isize + dr;
                    let cc = vc as isize + dc;
                    if rr >= 0 && cc >= 0 && (rr as usize) < ph && (cc as usize) < pw {
                        let idx = (rr as usize) * pw + (cc as usize);
                        if occ[idx] {
                            zs += z_grid[idx];
                            zc += 1.0;
                        }
                    }
                }
            }
            let z_val = if zc > 0.0 { zs / zc } else { fallback_z };
            let il_f = (il_min as f32 + vr as f32 - 1.5).clamp(0.0, max_il);
            let xl_f = (xl_min as f32 + vc as f32 - 1.5).clamp(0.0, max_xl);
            [il_f, xl_f, z_val]
        })
        .collect();

    // 1 light closed Laplacian pass removes 2:1 / 3:1 recon staircase treads before corner-cutting
    if verts.len() >= 4 {
        let n = verts.len();
        let mut smoothed = Vec::with_capacity(n);
        for k in 0..n {
            let pm = verts[(k + n - 1) % n];
            let p0 = verts[k];
            let pp = verts[(k + 1) % n];
            smoothed.push([
                (0.25 * pm[0] + 0.50 * p0[0] + 0.25 * pp[0]).clamp(0.0, max_il),
                (0.25 * pm[1] + 0.50 * p0[1] + 0.25 * pp[1]).clamp(0.0, max_xl),
                0.25 * pm[2] + 0.50 * p0[2] + 0.25 * pp[2],
            ]);
        }
        verts = smoothed;
    }

    // 2 passes of closed-loop Chaikin corner-cutting for smooth geological channel banks
    for _ in 0..2 {
        let n = verts.len();
        if n < 3 || n > 4096 {
            break;
        }
        let mut next = Vec::with_capacity(n * 2);
        for k in 0..n {
            let a = verts[k];
            let b = verts[(k + 1) % n];
            next.push([
                0.75 * a[0] + 0.25 * b[0],
                0.75 * a[1] + 0.25 * b[1],
                0.75 * a[2] + 0.25 * b[2],
            ]);
            next.push([
                0.25 * a[0] + 0.75 * b[0],
                0.25 * a[1] + 0.75 * b[1],
                0.25 * a[2] + 0.75 * b[2],
            ]);
        }
        verts = next;
    }

    // Mild vertex thinning (keep spacing >= 0.35 bins so smooth Chaikin banks stay crisp & lightweight)
    let mut thinned: Vec<[f32; 3]> = Vec::with_capacity(verts.len());
    for p in verts {
        if let Some(&last) = thinned.last() {
            let d = (p[0] - last[0]).hypot(p[1] - last[1]);
            if d < 0.35 {
                continue;
            }
        }
        thinned.push(p);
    }
    while thinned.len() > 4 {
        let first = thinned[0];
        let last = *thinned.last().unwrap();
        if (last[0] - first[0]).hypot(last[1] - first[1]) < 0.35 {
            thinned.pop();
        } else {
            break;
        }
    }
    if thinned.len() >= 4 {
        poly.vertices = thinned;
    }
    poly
}

/// Multi-attribute inputs for **Flattened-Domain Frangi Channel & Closed Margin Polygon Extraction**.
#[derive(Clone, Copy)]
pub struct FlattenedChannelInputs<'a> {
    /// Flattened (Wheeler / stratal) seismic amplitude cube.
    pub flattened_seismic: &'a VolumeBrick,
    /// Optional flattened Sweetness cube (strongly recommended for sand-filled channels).
    pub flattened_sweetness: Option<&'a VolumeBrick>,
    /// Optional flattened 2D Multi-Scale Frangi Vesselness cube `[0, 1]` (suppresses flat sheets & blobs!).
    pub flattened_vesselness: Option<&'a VolumeBrick>,
    /// Optional flattened Coherence cube `[0, 1]` for bank-edge contrast.
    pub flattened_coherence: Option<&'a VolumeBrick>,
    /// Optional flattened Most-Negative Curvature cube for concave channel incisions.
    pub flattened_kneg: Option<&'a VolumeBrick>,
    /// Optional RGT mapping volume (`Flattened -> Original`) for automatic inverse coordinate warp.
    pub rgt_map: Option<&'a VolumeBrick>,
    /// Units mode for `rgt_map` (e.g. `RgtUnitsMode::Auto` or `SampleIndex`).
    pub rgt_units: crate::rgt_transform::RgtUnitsMode,
    /// Optional Unfaulting map (`Unfaulted -> Original`) applied AFTER `RGT⁻¹` when flattened in unfaulted space!
    pub unfault_map: Option<&'a VolumeBrick>,
    /// Optional excluded salt/chimney geobodies (already in flattened coordinates).
    pub exclude_geobodies: &'a [Geobody3D],
}

/// Rich output per detected flattened-domain channel, optionally restored to Original structural space.
#[derive(Debug, Clone)]
pub struct FlattenedChannelDetection {
    pub geobody: Geobody3D,
    /// Closed bank-to-bank outer channel margin polygon (`closed == true, filled == true`).
    pub margin_polygon: Polygon3D,
    /// Ordered 3D meandering thalweg centerline (`closed == false`).
    pub thalweg_polyline: Polygon3D,
    pub structure: GeologicalStructure,
    pub oracle: crate::oracles::ChannelOracleReport,
}

/// Estimate local reflector structural slope (samples/trace) inside `flattened_seismic` around
/// a candidate channel footprint using both Hann-tapered gradient-ratio structure-tensor slope
/// (`|g_xy|/|g_z|`, immune to lateral amplitude jumps at flat channel banks) and alias-free
/// neighbor-trace cross-correlation lag (catches steep dipping anticlinal subcrops on coarse
/// strided volumes). Returns median slope in samples/trace across sampled candidate columns.
fn estimate_flattened_reflector_slope(
    raw: &VolumeBrick,
    cell_map: &std::collections::HashMap<(usize, usize), (f64, f64)>,
    rms: f32,
) -> Option<f32> {
    let (n_il, n_xl, n_z) = (raw.layout.n_il, raw.layout.n_xl, raw.layout.n_z);
    if n_il < 4 || n_xl < 4 || n_z < 6 || cell_map.is_empty() {
        return None;
    }
    let mut cells: Vec<(usize, usize, f32)> = cell_map
        .iter()
        .map(|(&(ci, cx), &(zs, ws))| (ci, cx, (zs / ws.max(1e-6)) as f32))
        .collect();
    cells.sort_unstable_by_key(|&(ci, cx, _)| (ci, cx));
    let stride = (cells.len() / 48).max(1);
    let hw = (n_z / 4).clamp(2, 6);
    let energy_floor = (rms as f64) * (rms as f64) * 1e-4;

    let corr_lag = |t0: &[f32], t1: &[f32], zc: usize| -> f32 {
        let w_hw = hw.min(5);
        if zc < w_hw + 1 || zc + w_hw + 1 >= n_z {
            return 0.0;
        }
        let max_lag = 4isize.min((zc - w_hw) as isize).min((n_z - 1 - zc - w_hw) as isize);
        if max_lag < 1 {
            return 0.0;
        }
        let eval_r = |lag: isize| -> f32 {
            let len = 2 * w_hw + 1;
            let mut ma = 0.0f64;
            let mut mb = 0.0f64;
            for k in 0..len {
                let za = zc + k - w_hw;
                let zb = (za as isize + lag) as usize;
                ma += t0[za] as f64;
                mb += t1[zb] as f64;
            }
            ma /= len as f64;
            mb /= len as f64;
            let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
            for k in 0..len {
                let za = zc + k - w_hw;
                let zb = (za as isize + lag) as usize;
                let xa = t0[za] as f64 - ma;
                let xb = t1[zb] as f64 - mb;
                num += xa * xb;
                da += xa * xa;
                db += xb * xb;
            }
            let den = (da * db).sqrt();
            if den <= 1e-9 {
                0.0
            } else {
                (num / den).clamp(-1.0, 1.0) as f32
            }
        };
        let r0 = eval_r(0);
        let mut best_r = r0;
        let mut best_lag = 0isize;
        for lag in -max_lag..=max_lag {
            if lag == 0 {
                continue;
            }
            let r = eval_r(lag);
            if r > best_r {
                best_r = r;
                best_lag = lag;
            }
        }
        if best_lag == 0 || best_r < 0.65 || best_r <= r0 + 0.08 {
            return 0.0;
        }
        if best_lag.abs() < max_lag {
            let rm = eval_r(best_lag - 1);
            let rp = eval_r(best_lag + 1);
            let denom = rm - 2.0 * best_r + rp;
            if denom.abs() > 1e-6 {
                let frac = (0.5 * (rm - rp) / denom).clamp(-0.5, 0.5);
                return (best_lag as f32 + frac).abs();
            }
        }
        best_lag.abs() as f32
    };

    let mut slopes: Vec<f32> = Vec::new();
    for &(ci, cx, zm) in cells.iter().step_by(stride) {
        if ci < 1 || ci + 1 >= n_il || cx < 1 || cx + 1 >= n_xl {
            continue;
        }
        let zc = (zm.round() as usize).clamp(1, n_z - 2);
        let z0 = zc.saturating_sub(hw).max(1);
        let z1 = (zc + hw).min(n_z - 2);
        if z1 <= z0 + 1 {
            continue;
        }
        let z_len = (z1 - z0 + 1) as f64;
        let (mut j_iz, mut j_xz, mut j_zz) = (0.0f64, 0.0f64, 0.0f64);
        for qi in (ci - 1)..=(ci + 1) {
            if qi == 0 || qi + 1 >= n_il {
                continue;
            }
            for qx in (cx - 1)..=(cx + 1) {
                if qx == 0 || qx + 1 >= n_xl {
                    continue;
                }
                for qz in z0..=z1 {
                    let k = (qz - z0) as f64;
                    let w_z = 0.5
                        * (1.0 - (2.0 * std::f64::consts::PI * (k + 1.0) / (z_len + 1.0)).cos());
                    let gi = 0.5 * (raw.get(qi + 1, qx, qz) - raw.get(qi - 1, qx, qz)) as f64;
                    let gx = 0.5 * (raw.get(qi, qx + 1, qz) - raw.get(qi, qx - 1, qz)) as f64;
                    let gz = 0.5 * (raw.get(qi, qx, qz + 1) - raw.get(qi, qx, qz - 1)) as f64;
                    j_iz += w_z * gi * gz;
                    j_xz += w_z * gx * gz;
                    j_zz += w_z * gz * gz;
                }
            }
        }
        if j_zz <= energy_floor {
            continue;
        }
        let st_slope = ((-j_iz / j_zz).hypot(-j_xz / j_zz)) as f32;
        let t0 = raw.trace(ci, cx);
        let lag_il = corr_lag(t0, raw.trace(ci + 1, cx), zc);
        let lag_xl = corr_lag(t0, raw.trace(ci, cx + 1), zc);
        let xcorr_slope = lag_il.hypot(lag_xl);
        slopes.push(st_slope.max(xcorr_slope));
    }

    if slopes.len() < 4 {
        return None;
    }
    slopes.sort_by(|a, b| a.total_cmp(b));
    Some(slopes[slopes.len() / 2])
}

/// Extract meandering channels, **closed bank-to-bank channel margin polygons**, and thalweg
/// centerlines on **Flattened (Stratal)** slices using Frangi Vesselness + Sweetness + Curvature,
/// gate every detection with [`crate::oracles::verify_channel_oracle`], and optionally warp every
/// geometry cleanly back into **Original structural space** via `RGT⁻¹` (and `U_fault⁻¹`).
pub fn detect_channels_flattened(
    inputs: &FlattenedChannelInputs<'_>,
    survey: &SurvInfo,
    params: &ChannelDetectParams,
) -> Vec<FlattenedChannelDetection> {
    let raw = inputs.flattened_seismic;
    let (n_il, n_xl, n_z) = (raw.layout.n_il, raw.layout.n_xl, raw.layout.n_z);
    let total = n_il * n_xl * n_z;
    if total == 0 || params.max_channels == 0 || n_il < 6 || n_xl < 6 || n_z < 3 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };
    let stride_il = n_xl * n_z;

    // 1. Live energy volume (Sweetness if supplied, else local RMS envelope) + mute guard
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

    let sweet_opt = inputs
        .flattened_sweetness
        .filter(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);
    let vess_opt = inputs
        .flattened_vesselness
        .filter(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);
    let coh_opt = inputs
        .flattened_coherence
        .filter(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);
    let kneg_opt = inputs
        .flattened_kneg
        .filter(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z);

    let mut energy = vec![0.0f32; total];
    let mut masked = vec![false; total];
    let mute_guard = (n_z / 25).clamp(4, 14);
    energy
        .par_chunks_mut(stride_il)
        .zip(masked.par_chunks_mut(stride_il))
        .enumerate()
        .for_each(|(il, (e_slab, m_slab))| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw.data[il_off + tr_off..il_off + tr_off + n_z];
                // Identify true dead trace / top-mute prefix / bottom-mute suffix ONLY
                // (never mask acoustically transparent marine shale intervals between live reflectors!)
                let mut first_live = n_z;
                let mut last_live = 0usize;
                for z in 0..n_z {
                    let v = tr[z];
                    if v.is_finite() && v.abs() >= mute_floor {
                        if first_live == n_z {
                            first_live = z;
                        }
                        last_live = z;
                    }
                }
                let trace_dead = first_live >= n_z;
                let top_guard = if first_live > 2 { mute_guard } else { 1 };
                let bot_guard = if last_live + 3 < n_z { mute_guard } else { 1 };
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
                    if trace_dead
                        || z < first_live.saturating_add(top_guard)
                        || z > last_live.saturating_sub(bot_guard)
                    {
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
    for gb in inputs.exclude_geobodies {
        for [gi, gx, gz] in &gb.voxels {
            let (gi, gx, gz) = (gi as usize, gx as usize, gz as usize);
            if gi < n_il && gx < n_xl && gz < n_z {
                masked[idx3(gi, gx, gz)] = true;
            }
        }
    }

    // 2. Per-stratal-slice lateral z-score fused with Multi-Scale Frangi Vesselness!
    // In flattened space, every constant-Z slice IS a true paleodepositional surface!
    let (mut e_sq, mut e_cnt) = (0.0f64, 0usize);
    for i in 0..total {
        if !masked[i] && energy[i] > 0.0 {
            let v = energy[i] as f64;
            e_sq += v * v;
            e_cnt += 1;
        }
    }
    let global_e_rms = if e_cnt > 0 {
        (e_sq / e_cnt as f64).sqrt() as f32
    } else {
        0.0
    };
    let global_std_floor = (0.08 * global_e_rms).max(1e-4);

    let z_stats: Vec<(f32, f32, bool)> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut s = 0.0f64;
            let mut cnt = 0usize;
            for il in 0..n_il {
                let ioff = il * stride_il;
                for xl in 0..n_xl {
                    let id = ioff + xl * n_z + z;
                    if !masked[id] {
                        s += energy[id] as f64;
                        cnt += 1;
                    }
                }
            }
            if cnt < 16 {
                return (0.0, 1.0, false);
            }
            let mean = (s / cnt as f64) as f32;
            let mut var = 0.0f64;
            for il in 0..n_il {
                let ioff = il * stride_il;
                for xl in 0..n_xl {
                    let id = ioff + xl * n_z + z;
                    if !masked[id] {
                        let d = energy[id] - mean;
                        var += (d as f64) * (d as f64);
                    }
                }
            }
            let std = (var / cnt as f64).sqrt() as f32;
            let valid = std >= (mean * 0.06).max(global_std_floor);
            (mean, std.max(global_std_floor), valid)
        })
        .collect();

    let mut score = vec![0.0f32; total];
    score
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, sc_slab)| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                for z in 0..n_z {
                    let (mean_e, std_e, valid_e) = z_stats[z];
                    if !valid_e {
                        continue;
                    }
                    let loc = tr_off + z;
                    let id = il_off + loc;
                    if masked[id] {
                        continue;
                    }
                    let ze = ((energy[id] - mean_e) / std_e).max(0.0);
                    let fv = vess_opt
                        .map(|vb| {
                            let v = vb.data[id];
                            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
                        })
                        .unwrap_or(0.0);
                    let zk = kneg_opt
                        .map(|kb| {
                            let v = kb.data[id];
                            if v.is_finite() { (-v).max(0.0).min(3.0) } else { 0.0 }
                        })
                        .unwrap_or(0.0);
                    let coh_edge = if let Some(coh) = coh_opt {
                        let c0 = coh.data[id].clamp(0.0, 1.0);
                        let mut min_nb = c0;
                        for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let ni = il as isize + di;
                            let nx = xl as isize + dx;
                            if ni >= 0 && nx >= 0 && (ni as usize) < n_il && (nx as usize) < n_xl {
                                let cn = coh.data[idx3(ni as usize, nx as usize, z)].clamp(0.0, 1.0);
                                if cn < min_nb {
                                    min_nb = cn;
                                }
                            }
                        }
                        (c0 - min_nb).max(0.0)
                    } else {
                        0.0
                    };
                    // When Frangi vesselness is present, gate energy score strongly by ribbon geometry
                    // so circular domes/blobs (low vesselness) are suppressed cleanly!
                    let combined = if vess_opt.is_some() {
                        (0.45 * ze + 0.15 * zk) * (0.25 + 1.35 * fv) + 1.40 * fv + 0.35 * coh_edge
                    } else {
                        ze + 0.35 * zk + 0.35 * coh_edge
                    };
                    sc_slab[loc] = combined;
                }
            }
        });

    // 3. Connected-component extraction + morphometric gates + closed outer-bank polygon tracing
    let thresh = params.sigma_threshold.clamp(0.9, 4.5);
    let min_vox = params.min_voxels.max(16);
    let bin_il = survey.il_step_meters() as f32;
    let bin_xl = survey.xl_step_meters() as f32;
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();
    let energy_brick = VolumeBrick::from_vec(n_il, n_xl, n_z, energy);

    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
    let max_area_cells =
        ((n_il * n_xl) as f32 * params.max_area_fraction.clamp(0.05, 0.50)) as usize;
    let max_z_span = ((n_z as f32) * params.max_z_fraction.clamp(0.08, 0.60)).round() as usize;

    struct FlatChanCand {
        voxels: Vec<[u32; 3]>,
        cell_map: std::collections::HashMap<(usize, usize), (f64, f64)>,
        bmin: [usize; 3],
        bmax: [usize; 3],
        centroid: [f32; 3],
        peak_score: f32,
        mean_score: f32,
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
    let mut cands: Vec<FlatChanCand> = Vec::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 1..n_z.saturating_sub(1) {
                let id = idx3(il, xl, z);
                if visited[id] || score[id] < thresh {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels = Vec::new();
                let mut cell_map: std::collections::HashMap<(usize, usize), (f64, f64)> =
                    std::collections::HashMap::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let (mut sum_i, mut sum_x, mut sum_z) = (0.0f64, 0.0f64, 0.0f64);
                let mut sum_sc = 0.0f64;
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
                    peak_sc = peak_sc.max(sc);
                    let e = cell_map.entry((ci, cx)).or_insert((0.0, 0.0));
                    e.0 += (cz as f64) * (sc as f64);
                    e.1 += sc as f64;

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
                        if ni < 0
                            || nx < 0
                            || nz < 1
                            || (ni as usize) >= n_il
                            || (nx as usize) >= n_xl
                            || (nz as usize) >= n_z - 1
                        {
                            continue;
                        }
                        let (ni, nx, nz) = (ni as usize, nx as usize, nz as usize);
                        let nid = idx3(ni, nx, nz);
                        if !visited[nid] && score[nid] >= thresh * 0.80 {
                            visited[nid] = true;
                            queue.push_back((ni, nx, nz));
                        }
                    }
                }

                let z_span = bmax[2] - bmin[2] + 1;
                let footprint = cell_map.len();
                if voxels.len() < min_vox
                    || footprint < 12
                    || footprint > max_area_cells.max(24)
                    || z_span > max_z_span.max(6)
                {
                    continue;
                }

                // Reject survey-boundary artifacts plastered along lateral survey edges
                let border_margin = if n_il.min(n_xl) >= 10 { 2usize } else { 1usize };
                let border_voxels = voxels
                    .iter()
                    .filter(|&&[vi, vx, _]| {
                        let (i, x) = (vi as usize, vx as usize);
                        i < border_margin
                            || i + border_margin >= n_il
                            || x < border_margin
                            || x + border_margin >= n_xl
                    })
                    .count();
                let border_touch_frac = border_voxels as f32 / voxels.len().max(1) as f32;
                if border_touch_frac > 0.25 {
                    continue;
                }

                // Reject unflattened dipping structural subcrops (e.g. deep bright anticlinal rings
                // intersecting a horizontal slice): true channels in a flattened stratal slice sit
                // inside flat stratigraphy (`median local reflector slope < 0.35` samples/trace).
                if estimate_flattened_reflector_slope(raw, &cell_map, rms)
                    .is_some_and(|med_slope| med_slope >= 0.35)
                {
                    continue;
                }

                // 2D PCA elongation & principal axis in meters
                let (mut mx, mut my) = (0.0f64, 0.0f64);
                for &(ci, cx) in cell_map.keys() {
                    mx += ci as f64 * bin_il as f64;
                    my += cx as f64 * bin_xl as f64;
                }
                mx /= footprint as f64;
                my /= footprint as f64;
                let (mut cxx, mut cxy, mut cyy) = (0.0f64, 0.0f64, 0.0f64);
                for &(ci, cx) in cell_map.keys() {
                    let dx = ci as f64 * bin_il as f64 - mx;
                    let dy = cx as f64 * bin_xl as f64 - my;
                    cxx += dx * dx;
                    cxy += dx * dy;
                    cyy += dy * dy;
                }
                cxx /= footprint as f64;
                cxy /= footprint as f64;
                cyy /= footprint as f64;
                let tr = cxx + cyy;
                let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
                let lam1 = (0.5 * (tr + disc)).max(1e-4);
                let lam2 = (0.5 * (tr - disc)).max(1e-4);
                let aspect_ratio = (lam1 / lam2).sqrt() as f32;
                if aspect_ratio < params.min_aspect_ratio {
                    continue;
                }
                let (ev_x, ev_y) = if cxy.abs() > 1e-8 {
                    let vx = lam1 - cyy;
                    let vy = cxy;
                    let nrm = vx.hypot(vy).max(1e-8);
                    (vx / nrm, vy / nrm)
                } else if cxx >= cyy {
                    (1.0, 0.0)
                } else {
                    (0.0, 1.0)
                };

                // Ordered 3D thalweg centerline along principal axis `u`
                let mut u_min = f64::INFINITY;
                let mut u_max = f64::NEG_INFINITY;
                let mut proj = Vec::with_capacity(footprint);
                for (&(ci, cx), &(zs, ws)) in &cell_map {
                    let u = (ci as f64 * bin_il as f64 - mx) * ev_x
                        + (cx as f64 * bin_xl as f64 - my) * ev_y;
                    u_min = u_min.min(u);
                    u_max = u_max.max(u);
                    proj.push((u, ci, cx, (zs / ws.max(1e-6)) as f32, ws));
                }
                let major_span_m = (u_max - u_min) as f32;
                let avg_bin = 0.5 * (bin_il + bin_xl);
                let major_bins = major_span_m / avg_bin.max(1.0);
                if major_bins / (z_span as f32) < params.min_lateral_to_z_ratio {
                    continue;
                }
                let n_bins = ((major_bins / 1.5).round() as usize).clamp(5, 36);
                let bw = ((u_max - u_min) / n_bins as f64).max(1e-5);
                let mut bins = vec![(0.0f64, 0.0f64, 0.0f64, 0.0f64); n_bins];
                for &(u, ci, cx, zm, w) in &proj {
                    let b = (((u - u_min) / bw).floor() as usize).min(n_bins - 1);
                    bins[b].0 += ci as f64 * w;
                    bins[b].1 += cx as f64 * w;
                    bins[b].2 += zm as f64 * w;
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
                for w2 in centerline.windows(2) {
                    path_len_m +=
                        ((w2[1][0] - w2[0][0]) * bin_il).hypot((w2[1][1] - w2[0][1]) * bin_xl);
                }
                let p0 = centerline[0];
                let p1 = *centerline.last().unwrap();
                let straight_m = ((p1[0] - p0[0]) * bin_il)
                    .hypot((p1[1] - p0[1]) * bin_xl)
                    .max(avg_bin);
                let sinuosity = (path_len_m / straight_m).clamp(1.0, 4.0);
                let area_m2 = (footprint as f64 * cell_area_m2) as f32;
                let width_m = (area_m2 / path_len_m.max(avg_bin)).max(avg_bin);
                let thickness_phys = z_span as f32 * survey.z.step;
                let az = (ev_y.atan2(ev_x).to_degrees() as f32).rem_euclid(180.0);
                let cnt_f = voxels.len() as f64;
                let mean_sc = (sum_sc / cnt_f) as f32;
                let rank_score = (aspect_ratio.min(8.0) * 0.35
                    + mean_sc.min(6.0) * 0.40
                    + (sinuosity - 1.0).min(1.5) * 0.25)
                    * (voxels.len() as f32).ln().max(1.0);

                cands.push(FlatChanCand {
                    voxels,
                    cell_map,
                    bmin,
                    bmax,
                    centroid: [
                        (sum_i / cnt_f) as f32,
                        (sum_x / cnt_f) as f32,
                        (sum_z / cnt_f) as f32,
                    ],
                    peak_score: peak_sc,
                    mean_score: mean_sc,
                    grv_m3: cnt_f * voxel_vol_m3,
                    centerline,
                    aspect_ratio,
                    sinuosity,
                    length_m: path_len_m.max(straight_m),
                    width_m,
                    thickness_phys,
                    azimuth_deg: if az.is_finite() { az } else { 0.0 },
                    rank_score,
                });
            }
        }
    }

    cands.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));

    // Optional RGT⁻¹ & Unfault⁻¹ stores for restoring flattened geometries to Original structural space!
    let rgt_store = inputs
        .rgt_map
        .map(|b| seis_io::InMemoryVolume::new(survey.clone(), b.clone()));
    let unf_store = inputs
        .unfault_map
        .map(|b| seis_io::InMemoryVolume::new(survey.clone(), b.clone()));

    let chan_palette: [[f32; 4]; 4] = [
        [0.04, 0.78, 0.88, 0.90],
        [0.16, 0.86, 0.68, 0.90],
        [0.24, 0.64, 0.98, 0.90],
        [0.45, 0.88, 0.42, 0.90],
    ];
    let z_unit = survey.z_domain.unit_label();
    let mut out = Vec::new();

    for c in cands {
        if out.len() >= params.max_channels {
            break;
        }
        let ci = out.len();
        let col = chan_palette[ci % chan_palette.len()];
        let gb_id = params.start_geobody_id + ci;
        let st_id = params.start_structure_id + ci;
        let ch_name = format!("Channel-{}", ci + 1);
        let gb_name = format!("{ch_name} Body");
        let margin_name = format!("{ch_name} Margin");
        let thalweg_name = format!("{ch_name} Thalweg");

        let mut gb = Geobody3D {
            id: gb_id,
            name: gb_name.clone(),
            color: col,
            visible: true,
            voxels: c.voxels.into(),
            bbox_min: c.bmin,
            bbox_max: c.bmax,
            centroid_grid: c.centroid,
            peak_value: c.peak_score,
            mean_value: c.mean_score,
            snr: c.mean_score,
            gross_rock_volume_m3: c.grv_m3,
            provenance: "detect_channels_flattened".into(),
        };
        let mut margin_poly =
            trace_closed_mask_outer_polygon(&margin_name, "Channel", col, &c.cell_map, n_il, n_xl);
        let mut thalweg_poly = Polygon3D::new(&thalweg_name, "Channel", col);
        thalweg_poly.closed = false;
        thalweg_poly.filled = false;
        thalweg_poly.vertices = c.centerline;

        // Run Channel Bank-Contrast & Planform Oracle in flattened stratal space!
        let oracle = crate::oracles::verify_channel_oracle(
            &ch_name,
            &gb,
            &margin_poly,
            &energy_brick,
            c.aspect_ratio,
            c.sinuosity,
            c.azimuth_deg,
        );
        if !oracle.passed {
            continue;
        }

        let focus = [
            c.centroid[0].round().max(0.0) as usize,
            c.centroid[1].round().max(0.0) as usize,
            c.centroid[2].round().max(0.0) as usize,
        ];
        let mut st = GeologicalStructure::new(st_id, ch_name.clone(), "Channel", focus);
        st.color = col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Solid;
        st.confidence = (0.45 + 0.50 * oracle.quality_score).clamp(0.45, 0.96);
        let domain_note = if rgt_store.is_some() {
            "Frangi Flattened -> Restored Original"
        } else {
            "Frangi Flattened Stratal"
        };
        st.summary = format!(
            "Channel system ({domain_note}): length {:.0} m, width {:.0} m, thickness {:.1} {z_unit}, sinuosity {:.2}, aspect {:.1}:1, bank contrast {:.2}x, closed margin ({} verts), GRV {:.2}M m³.",
            c.length_m,
            c.width_m,
            c.thickness_phys,
            c.sinuosity,
            c.aspect_ratio,
            oracle.bank_contrast_ratio,
            margin_poly.vertices.len(),
            c.grv_m3 / 1e6
        );
        st.conclusion = oracle.diagnostics.join(" ");
        st.members = vec![
            GeometryRef::Geobody(gb_name),
            GeometryRef::Polygon(margin_name),
            GeometryRef::Polygon(thalweg_name),
            GeometryRef::RoiBox {
                min: c.bmin,
                max: c.bmax,
            },
        ];
        st.evidence = vec![EvidenceItem::oracle(
            "Channel Bank-Contrast & Planform Oracle",
            format!(
                "Bank contrast {:.2}x · Sinuosity {:.2} · Aspect {:.1}:1 · {} closed margin verts · footprint_suspect={}",
                oracle.bank_contrast_ratio,
                oracle.sinuosity,
                oracle.aspect_ratio,
                oracle.closed_margin_vertices,
                oracle.footprint_suspect
            ),
            Some(oracle.quality_score),
            oracle.passed,
        )];
        st.provenance = "detect_channels_flattened".into();

        // Exact inverse warp: Flattened -> (Unfaulted via RGT⁻¹) -> (Original via U_fault⁻¹)!
        if let Some(ref rs) = rgt_store {
            let dir = crate::rgt_transform::TransformDirection::FlattenedToOriginal;
            let (gb_w, _) =
                crate::rgt_transform::transform_geobody_rgt(&gb, rs, dir, inputs.rgt_units);
            let mut mapper =
                crate::rgt_transform::RgtTransformMapper::new(rs, None, inputs.rgt_units);
            let (mp_w, _) =
                crate::rgt_transform::transform_polygon_rgt(&margin_poly, &mut mapper, dir);
            let (tp_w, _) =
                crate::rgt_transform::transform_polygon_rgt(&thalweg_poly, &mut mapper, dir);
            let st_w = crate::rgt_transform::transform_structure_rgt(&st, &mut mapper, dir);
            gb = gb_w;
            margin_poly = mp_w;
            thalweg_poly = tp_w;
            st = st_w;
        }
        if let Some(ref us) = unf_store {
            let dir = crate::rgt_transform::TransformDirection::FlattenedToOriginal;
            let mode = crate::rgt_transform::RgtUnitsMode::SampleIndex;
            let (gb_w, _) = crate::rgt_transform::transform_geobody_rgt(&gb, us, dir, mode);
            let mut mapper = crate::rgt_transform::RgtTransformMapper::new(us, None, mode);
            let (mp_w, _) =
                crate::rgt_transform::transform_polygon_rgt(&margin_poly, &mut mapper, dir);
            let (tp_w, _) =
                crate::rgt_transform::transform_polygon_rgt(&thalweg_poly, &mut mapper, dir);
            let st_w = crate::rgt_transform::transform_structure_rgt(&st, &mut mapper, dir);
            gb = gb_w;
            margin_poly = mp_w;
            thalweg_poly = tp_w;
            st = st_w;
        }

        out.push(FlattenedChannelDetection {
            geobody: gb,
            margin_polygon: margin_poly,
            thalweg_polyline: thalweg_poly,
            structure: st,
            oracle,
        });
    }

    out
}

/// Fast parallel 5-trace × 5-sample normalized semblance in `[0, 1]` used when an external
/// coherence cube is not supplied to volumetric facies detectors.
fn estimate_local_semblance(raw_seismic: &VolumeBrick) -> Vec<f32> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    let stride_il = n_xl * n_z;
    let mut semb = vec![0.0f32; total];
    if total == 0 {
        return semb;
    }
    semb.par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, slab)| {
            let mut nbs = [(il, 0usize); 5];
            for xl in 0..n_xl {
                let mut n_cnt = 1usize;
                nbs[0] = (il, xl);
                if il > 0 {
                    nbs[n_cnt] = (il - 1, xl);
                    n_cnt += 1;
                }
                if il + 1 < n_il {
                    nbs[n_cnt] = (il + 1, xl);
                    n_cnt += 1;
                }
                if xl > 0 {
                    nbs[n_cnt] = (il, xl - 1);
                    n_cnt += 1;
                }
                if xl + 1 < n_xl {
                    nbs[n_cnt] = (il, xl + 1);
                    n_cnt += 1;
                }
                let tr_off = xl * n_z;
                for z in 0..n_z {
                    let z0 = z.saturating_sub(2);
                    let z1 = (z + 2).min(n_z - 1);
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    for qz in z0..=z1 {
                        let mut s = 0.0f64;
                        let mut sq = 0.0f64;
                        for &(ni, nx) in &nbs[..n_cnt] {
                            let v = raw_seismic.data[(ni * n_xl + nx) * n_z + qz];
                            if v.is_finite() {
                                let vf = v as f64;
                                s += vf;
                                sq += vf * vf;
                            }
                        }
                        num += s * s;
                        den += (n_cnt as f64) * sq;
                    }
                    slab[tr_off + z] = if den > 1e-12 {
                        (num / den).clamp(0.0, 1.0) as f32
                    } else {
                        0.0
                    };
                }
            }
        });
    semb
}

/// 3D **Gas Chimney / Fluid-Escape Pipe** detector combining vertical continuity, coherence
/// disruption relative to stratified host rock, and lateral amplitude dimming (plus optional
/// precomputed `chimney_likelihood` and instantaneous frequency attenuation).
///
/// Strictly excludes salt diapirs & mute zones and distinguishes vertical gas pipes
/// (`z_span_m / horiz_diam_m >= 0.45`) from tabular horizontal MTC slumps and single-layer tuning.
#[allow(clippy::too_many_arguments)]
pub fn detect_gas_chimneys(
    raw_seismic: &VolumeBrick,
    chimney_likelihood: Option<&VolumeBrick>,
    coherence: Option<&VolumeBrick>,
    inst_freq: Option<&VolumeBrick>,
    exclude_salt: &[Geobody3D],
    survey: &SurvInfo,
    max_chimneys: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    if total == 0 || max_chimneys == 0 || n_il < 6 || n_xl < 6 || n_z < 14 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };
    let stride_il = n_xl * n_z;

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
    let mute_floor = 0.03 * rms;
    let mute_guard = (n_z / 25).clamp(4, 14);

    // Local RMS envelope (±2 samples) & top/bottom mute mask
    let mut local_env = vec![0.0f32; total];
    let mut masked = vec![false; total];
    local_env
        .par_chunks_mut(stride_il)
        .zip(masked.par_chunks_mut(stride_il))
        .enumerate()
        .for_each(|(il, (env_slab, m_slab))| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw_seismic.data[il_off + tr_off..il_off + tr_off + n_z];
                let mut first_live = n_z;
                let mut last_live = 0usize;
                for z in 0..n_z {
                    let v = tr[z];
                    if v.is_finite() && v.abs() >= mute_floor {
                        if first_live == n_z {
                            first_live = z;
                        }
                        last_live = z;
                    }
                }
                let trace_dead = first_live >= n_z;
                let top_guard = if first_live > 2 { mute_guard } else { 1 };
                let bot_guard = if last_live + 3 < n_z { mute_guard } else { 1 };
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
                    let loc = tr_off + z;
                    env_slab[loc] = (sq / c.max(1.0)).sqrt();
                    if trace_dead
                        || z < first_live.saturating_add(top_guard)
                        || z > last_live.saturating_sub(bot_guard)
                    {
                        m_slab[loc] = true;
                    }
                }
            }
        });

    // Mask excluded salt bodies plus their 1-voxel 6-connected contact rind so boxcar-eroded
    // top/flank salt rims cannot fuse with or mask overlying crestal gas chimneys.
    for gb in exclude_salt {
        for [gi, gx, gz] in &gb.voxels {
            let (gi, gx, gz) = (gi as usize, gx as usize, gz as usize);
            if gi < n_il && gx < n_xl && gz < n_z {
                masked[idx3(gi, gx, gz)] = true;
                for (di, dx, dz) in [
                    (-1isize, 0isize, 0isize),
                    (1, 0, 0),
                    (0, -1, 0),
                    (0, 1, 0),
                    (0, 0, -1),
                    (0, 0, 1),
                ] {
                    let ni = gi as isize + di;
                    let nx = gx as isize + dx;
                    let nz = gz as isize + dz;
                    if ni >= 0
                        && ni < n_il as isize
                        && nx >= 0
                        && nx < n_xl as isize
                        && nz >= 0
                        && nz < n_z as isize
                    {
                        masked[idx3(ni as usize, nx as usize, nz as usize)] = true;
                    }
                }
            }
        }
    }

    // Coherence field (supplied or fast internal 5-trace semblance)
    let coh_owned: Option<Vec<f32>> = if coherence.is_some_and(|c| c.data.len() == total) {
        None
    } else {
        Some(estimate_local_semblance(raw_seismic))
    };
    let coh_slice: &[f32] = match (coherence.filter(|c| c.data.len() == total), &coh_owned) {
        (Some(c), _) => &c.data,
        (None, Some(v)) => v.as_slice(),
        _ => unreachable!(),
    };

    // Build chimney score volume `[0, 1]`
    let has_ext_chim = chimney_likelihood.is_some_and(|c| c.data.len() == total);
    let score: Vec<f32> = if let Some(ext) = chimney_likelihood.filter(|_| has_ext_chim) {
        let mut sc = vec![0.0f32; total];
        for i in 0..total {
            if !masked[i] && ext.data[i].is_finite() {
                sc[i] = ext.data[i].clamp(0.0, 1.0);
            }
        }
        sc
    } else {
        let freq_opt = inst_freq.filter(|f| f.data.len() == total);
        // Per-Z lateral mean envelope & frequency for dimming/attenuation contrast
        let z_means: Vec<(f32, f32)> = (0..n_z)
            .into_par_iter()
            .map(|z| {
                let mut e_s = 0.0f64;
                let mut f_s = 0.0f64;
                let mut cnt = 0usize;
                for il in 0..n_il {
                    let ioff = il * stride_il;
                    for xl in 0..n_xl {
                        let id = ioff + xl * n_z + z;
                        if !masked[id] {
                            e_s += local_env[id] as f64;
                            if let Some(fr) = freq_opt {
                                let fv = fr.data[id];
                                if fv.is_finite() {
                                    f_s += fv.abs() as f64;
                                }
                            }
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    (
                        (e_s / cnt as f64).max(1e-5) as f32,
                        (f_s / cnt as f64).max(1e-5) as f32,
                    )
                } else {
                    (rms, 1.0)
                }
            })
            .collect();

        let mut raw_sc = vec![0.0f32; total];
        raw_sc
            .par_chunks_mut(stride_il)
            .enumerate()
            .for_each(|(il, slab)| {
                let il_off = il * stride_il;
                for xl in 0..n_xl {
                    let tr_off = xl * n_z;
                    for z in 0..n_z {
                        let loc = tr_off + z;
                        let id = il_off + loc;
                        if masked[id] {
                            continue;
                        }
                        let coh_v = coh_slice[id].clamp(0.0, 1.0);
                        let disorder = (1.0 - coh_v).clamp(0.0, 1.0);
                        let (z_env, z_freq) = z_means[z];
                        let dimming = (1.0 - (local_env[id] / z_env)).clamp(0.0, 1.0);
                        slab[loc] = if let Some(fr) = freq_opt {
                            let fv = fr.data[id];
                            let atten = if fv.is_finite() {
                                (1.0 - (fv.abs() / z_freq)).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            0.58 * disorder + 0.27 * dimming + 0.15 * atten
                        } else {
                            0.68 * disorder + 0.32 * dimming
                        };
                    }
                }
            });

        // Vertical column continuity enhancement (favors tall fluid-escape pipes over flat slumps!)
        let v_hw = (n_z / 20).clamp(3, 8);
        let mut col_sc = vec![0.0f32; total];
        col_sc
            .par_chunks_mut(n_z)
            .zip(raw_sc.par_chunks(n_z))
            .zip(masked.par_chunks(n_z))
            .for_each(|((dst, src), m_tr)| {
                for z in 0..n_z {
                    if m_tr[z] || src[z] < 0.25 {
                        continue;
                    }
                    let z0 = z.saturating_sub(v_hw);
                    let z1 = (z + v_hw).min(n_z - 1);
                    let mut s = 0.0f32;
                    let mut c = 0.0f32;
                    for qz in z0..=z1 {
                        if !m_tr[qz] {
                            s += src[qz];
                            c += 1.0;
                        }
                    }
                    let v_avg = if c > 0.0 { s / c } else { src[z] };
                    dst[z] = 0.55 * v_avg + 0.45 * src[z];
                }
            });
        col_sc
    };

    // Live statistics & adaptive threshold
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..total {
        if !masked[i] {
            let v = score[i] as f64;
            sum += v;
            sq += v * v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return Vec::new();
    }
    let mean = (sum / cnt as f64) as f32;
    let std = ((sq / cnt as f64) - (mean as f64).powi(2)).max(1e-10).sqrt() as f32;
    let thresh = if has_ext_chim {
        (mean + 1.35 * std).clamp(0.35, 0.80)
    } else {
        (mean + 1.35 * std).clamp(0.42, 0.78)
    };

    let dz_m = survey.z_step_meters_nominal();
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();
    let min_z_cont = 12usize.max(n_z / 12);
    let min_vox = (min_z_cont * 3).max(32);
    let border_margin = if n_il.min(n_xl) >= 16 { 2usize } else { 1usize };
    let chim_col = default_color_for_structure_kind("Gas Chimney");

    struct ChimneyCand {
        body: Geobody3D,
        aspect_v_h: f32,
        mean_coh: f32,
        halo_coh: f32,
        dimming_ratio: f32,
        above_salt_name: Option<String>,
        rank_score: f32,
    }
    let mut cands: Vec<ChimneyCand> = Vec::new();
    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if visited[id] || masked[id] || score[id] < thresh {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let (mut si, mut sx, mut sz) = (0.0f64, 0.0f64, 0.0f64);
                let (mut sc_s, mut coh_s, mut env_s) = (0.0f64, 0.0f64, 0.0f64);
                let mut peak = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let v = score[cid];
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    si += ci as f64;
                    sx += cx as f64;
                    sz += cz as f64;
                    sc_s += v as f64;
                    coh_s += coh_slice[cid].clamp(0.0, 1.0) as f64;
                    env_s += local_env[cid] as f64;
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
                            if !visited[nid] && !masked[nid] && score[nid] >= thresh {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                let z_span_vox = bmax[2] - bmin[2] + 1;
                if voxels.len() < min_vox || z_span_vox < min_z_cont {
                    continue;
                }

                // Reject lateral wall-flush boundary artifacts
                let border_voxels = voxels
                    .iter()
                    .filter(|&&[vi, vx, _]| {
                        let (i, x) = (vi as usize, vx as usize);
                        i < border_margin
                            || i + border_margin >= n_il
                            || x < border_margin
                            || x + border_margin >= n_xl
                    })
                    .count();
                let border_touch_frac = border_voxels as f32 / voxels.len().max(1) as f32;
                let touches_wall = bmin[0] == 0
                    || bmax[0] + 1 >= n_il
                    || bmin[1] == 0
                    || bmax[1] + 1 >= n_xl;
                if border_touch_frac > 0.15 || touches_wall {
                    continue;
                }

                let mut footprint_cols = HashSet::<(usize, usize)>::new();
                let body_set: HashSet<(usize, usize, usize)> = voxels
                    .iter()
                    .map(|v| {
                        footprint_cols.insert((v[0] as usize, v[1] as usize));
                        (v[0] as usize, v[1] as usize, v[2] as usize)
                    })
                    .collect();
                let lateral_cov = footprint_cols.len() as f32 / (n_il * n_xl).max(1) as f32;
                if lateral_cov > 0.20 {
                    continue;
                }

                // Physical vertical-to-horizontal column aspect ratio gate:
                // rejects flat horizontal slumps/MTCs & thin layers across all bin sizes!
                let horiz_diam_m = (2.0
                    * (footprint_cols.len() as f64 * cell_area_m2 / std::f64::consts::PI).sqrt())
                .max(1.0);
                let z_span_m = (z_span_vox as f64) * dz_m;
                let aspect_v_h = (z_span_m / horiz_diam_m) as f32;
                if aspect_v_h < 0.45 {
                    continue;
                }
                let mean_col_z = voxels.len() as f32 / footprint_cols.len().max(1) as f32;
                if mean_col_z < (min_z_cont as f32 * 0.40).max(4.0) {
                    continue;
                }

                let n_f = voxels.len() as f64;
                let mean_coh = (coh_s / n_f) as f32;
                let mean_body_env = (env_s / n_f) as f32;
                if mean_coh >= 0.45 {
                    continue;
                }

                // Lateral host-rock halo coherence & envelope at same Z levels (distance 2..3 outside pipe)
                let mut halo_coh_s = 0.0f64;
                let mut halo_env_s = 0.0f64;
                let mut halo_cnt = 0usize;
                let mut halo_seen = HashSet::<(usize, usize, usize)>::new();
                let r_lo = if n_il.min(n_xl) >= 12 { 2isize } else { 1isize };
                let r_hi = if n_il.min(n_xl) >= 12 { 3isize } else { 2isize };
                for &(vi, vx, vz) in &body_set {
                    for d in r_lo..=r_hi {
                        for &(di, dx) in &[(-d, 0), (d, 0), (0, -d), (0, d)] {
                            let hi = vi as isize + di;
                            let hx = vx as isize + dx;
                            if hi < 0 || hx < 0 || hi >= n_il as isize || hx >= n_xl as isize {
                                continue;
                            }
                            let (hiu, hxu) = (hi as usize, hx as usize);
                            if !body_set.contains(&(hiu, hxu, vz))
                                && halo_seen.insert((hiu, hxu, vz))
                            {
                                let hid = idx3(hiu, hxu, vz);
                                if !masked[hid] {
                                    halo_coh_s += coh_slice[hid].clamp(0.0, 1.0) as f64;
                                    halo_env_s += local_env[hid] as f64;
                                    halo_cnt += 1;
                                }
                            }
                        }
                    }
                }
                if halo_cnt == 0 {
                    continue;
                }
                let halo_coh = (halo_coh_s / halo_cnt as f64) as f32;
                let halo_env = (halo_env_s / halo_cnt as f64).max(1e-5) as f32;
                if halo_coh <= mean_coh + 0.08 {
                    continue;
                }
                let dimming_ratio = (mean_body_env / halo_env).clamp(0.0, 2.0);

                // Check whether this vertical gas pipe sits directly above an excluded salt diapir!
                let above_salt_name = exclude_salt.iter().find_map(|salt| {
                    let il_ov = bmin[0] <= salt.bbox_max[0] + 2
                        && bmax[0] + 2 >= salt.bbox_min[0];
                    let xl_ov = bmin[1] <= salt.bbox_max[1] + 2
                        && bmax[1] + 2 >= salt.bbox_min[1];
                    let above = bmin[2] < salt.bbox_min[2] + 4 && bmax[2] <= salt.bbox_max[2];
                    if il_ov && xl_ov && above {
                        Some(salt.name.clone())
                    } else {
                        None
                    }
                });

                let mean_sc = (sc_s / n_f) as f32;
                let rank_score = (halo_coh - mean_coh)
                    * (z_span_vox as f32)
                    * aspect_v_h.min(4.0)
                    * (1.0 + (1.0 - dimming_ratio).max(0.0));
                let body = Geobody3D {
                    id: 0,
                    name: String::new(),
                    color: chim_col,
                    visible: true,
                    gross_rock_volume_m3: n_f * voxel_vol_m3,
                    centroid_grid: [(si / n_f) as f32, (sx / n_f) as f32, (sz / n_f) as f32],
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_value: peak,
                    mean_value: mean_sc,
                    snr: (mean_sc - mean) / std.max(1e-4),
                    voxels: voxels.into(),
                    provenance: "detect_gas_chimneys".into(),
                };
                cands.push(ChimneyCand {
                    body,
                    aspect_v_h,
                    mean_coh,
                    halo_coh,
                    dimming_ratio,
                    above_salt_name,
                    rank_score,
                });
            }
        }
    }

    cands.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
    cands.truncate(max_chimneys);

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::with_capacity(cands.len());
    for (idx, mut c) in cands.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("Gas Chimney {}", idx + 1);
        c.body.id = gb_id;
        c.body.name = format!("{name} Pipe");

        let z0_phys = survey.z.value_at(c.body.bbox_min[2]);
        let z1_phys = survey.z.value_at(c.body.bbox_max[2]);
        let coh_drop = (c.halo_coh - c.mean_coh).max(0.0);
        let salt_note = match &c.above_salt_name {
            Some(sname) => format!("; rooted crestally above {sname}"),
            None => String::new(),
        };
        let conf = (0.48
            + 0.30 * (coh_drop / 0.55).clamp(0.0, 1.0)
            + 0.12 * ((1.0 - c.dimming_ratio).max(0.0) / 0.70).clamp(0.0, 1.0)
            + 0.10 * ((c.aspect_v_h - 0.45) / 2.0).clamp(0.0, 1.0))
        .clamp(0.45, 0.95);

        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Gas Chimney",
            [
                c.body.centroid_grid[0].round() as usize,
                c.body.centroid_grid[1].round() as usize,
                c.body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = chim_col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Solid;
        st.confidence = conf;
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "Vertical fluid-escape gas chimney ({} voxels) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: V/H aspect {:.2}, internal coh {:.2} vs host {:.2} (drop {:.2}), amplitude ratio {:.2}x{salt_note}.",
            c.body.voxels.len(),
            c.aspect_v_h,
            c.mean_coh,
            c.halo_coh,
            coh_drop,
            c.dimming_ratio
        );
        st.conclusion = if let Some(ref sname) = c.above_salt_name {
            format!(
                "Crestal gas chimney / vertical fluid-escape wipe-out pipe above {sname} — strong indicator of active vertical hydrocarbon migration and top-seal breach; check shallow bright spots and seabed pockmarks."
            )
        } else {
            "Vertical low-coherence acoustic wipe-out column cutting stratified host rock — consistent with vertical gas migration / fluid-escape pipe; verify seal-breach pathway and shallow charge anomalies.".into()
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
                "Vertical Pipe Geometry",
                format!(
                    "Z [{z0_phys:.0}–{z1_phys:.0} {unit}] · V/H aspect {:.2} · {} voxels",
                    c.aspect_v_h,
                    c.body.voxels.len()
                ),
                Some(c.aspect_v_h),
            ),
            EvidenceItem::detector(
                "Host-Rock Coherence Contrast & Dimming",
                format!(
                    "Core coh {:.2} vs host {:.2} (Δ={:.2}) · RMS dimming {:.2}x{salt_note}",
                    c.mean_coh, c.halo_coh, coh_drop, c.dimming_ratio
                ),
                Some(coh_drop),
            ),
        ];
        st.provenance = "detect_gas_chimneys".into();
        results.push((c.body, st));
    }
    results
}

/// 3D **Mass Transport Complex (MTC) / Chaotic Slump Facies** detector (Posamentier & Martinsen 2011).
///
/// Isolates stratigraphically confined, tabular/lobate chaotic slump deposits (`horiz_diam / z_span >= 2.2`,
/// bounded `3 <= z_span <= n_z / 3`) sealed both ABOVE (post-slump marine drape) and BELOW
/// (coherent basal glide substrate) by significantly higher-coherence reflectors, cleanly separating
/// MTCs from vertical gas chimneys, salt diapirs, and narrow sinuous channels.
#[allow(clippy::too_many_arguments)]
pub fn detect_mtc_slumps(
    raw_seismic: &VolumeBrick,
    coherence: Option<&VolumeBrick>,
    chaos_texture: Option<&VolumeBrick>,
    exclude_geobodies: &[Geobody3D],
    survey: &SurvInfo,
    max_mtcs: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    if total == 0 || max_mtcs == 0 || n_il < 6 || n_xl < 6 || n_z < 12 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };
    let stride_il = n_xl * n_z;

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
    let mute_floor = 0.03 * rms;
    let mute_guard = (n_z / 25).clamp(4, 14);

    let mut masked = vec![false; total];
    masked
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, m_slab)| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                let tr = &raw_seismic.data[il_off + tr_off..il_off + tr_off + n_z];
                let mut first_live = n_z;
                let mut last_live = 0usize;
                for z in 0..n_z {
                    let v = tr[z];
                    if v.is_finite() && v.abs() >= mute_floor {
                        if first_live == n_z {
                            first_live = z;
                        }
                        last_live = z;
                    }
                }
                let trace_dead = first_live >= n_z;
                let top_guard = if first_live > 2 { mute_guard } else { 1 };
                let bot_guard = if last_live + 3 < n_z { mute_guard } else { 1 };
                for z in 0..n_z {
                    if trace_dead
                        || z < first_live.saturating_add(top_guard)
                        || z > last_live.saturating_sub(bot_guard)
                    {
                        m_slab[tr_off + z] = true;
                    }
                }
            }
        });

    for gb in exclude_geobodies {
        for [gi, gx, gz] in &gb.voxels {
            let (gi, gx, gz) = (gi as usize, gx as usize, gz as usize);
            if gi < n_il && gx < n_xl && gz < n_z {
                masked[idx3(gi, gx, gz)] = true;
            }
        }
    }

    let coh_owned: Option<Vec<f32>> = if coherence.is_some_and(|c| c.data.len() == total) {
        None
    } else {
        Some(estimate_local_semblance(raw_seismic))
    };
    let coh_slice: &[f32] = match (coherence.filter(|c| c.data.len() == total), &coh_owned) {
        (Some(c), _) => &c.data,
        (None, Some(v)) => v.as_slice(),
        _ => unreachable!(),
    };

    // Optional chaos_texture normalization scale
    let chaos_opt = chaos_texture.filter(|c| c.data.len() == total);
    let chaos_scale = if let Some(ch) = chaos_opt {
        let mut mx = 1.0f32;
        for i in 0..total {
            if !masked[i] && ch.data[i].is_finite() {
                mx = mx.max(ch.data[i]);
            }
        }
        if mx > 1.05 { mx } else { 1.0 }
    } else {
        1.0
    };

    let mut raw_sc = vec![0.0f32; total];
    raw_sc
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, slab)| {
            let il_off = il * stride_il;
            for xl in 0..n_xl {
                let tr_off = xl * n_z;
                for z in 0..n_z {
                    let loc = tr_off + z;
                    let id = il_off + loc;
                    if masked[id] {
                        continue;
                    }
                    let disorder = (1.0 - coh_slice[id].clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    slab[loc] = if let Some(ch) = chaos_opt {
                        let cv = if ch.data[id].is_finite() {
                            (ch.data[id] / chaos_scale).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        0.55 * disorder + 0.45 * cv
                    } else {
                        disorder
                    };
                }
            }
        });

    // Horizontal-only 3×3 smoothing preserves razor-sharp basal glide plane & top marine drape!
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
                for z in 0..n_z {
                    let id = il * stride_il + tr_off + z;
                    if masked[id] {
                        continue;
                    }
                    let mut s = 0.0f32;
                    let mut c = 0.0f32;
                    for qi in i0..=i1 {
                        for qx in x0..=x1 {
                            let nid = idx3(qi, qx, z);
                            if !masked[nid] {
                                s += raw_sc[nid];
                                c += 1.0;
                            }
                        }
                    }
                    sm_slab[tr_off + z] = if c > 0.0 { s / c } else { 0.0 };
                }
            }
        });
    drop(raw_sc);

    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..total {
        if !masked[i] {
            let v = smooth[i] as f64;
            sum += v;
            sq += v * v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return Vec::new();
    }
    let mean = (sum / cnt as f64) as f32;
    let std = ((sq / cnt as f64) - (mean as f64).powi(2)).max(1e-10).sqrt() as f32;
    let thresh = (mean + 1.15 * std).clamp(0.50, 0.78);

    let dz_m = survey.z_step_meters_nominal();
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();
    let min_vox = ((n_il * n_xl) as f64 * 0.0008).clamp(24.0, 120.0) as usize;
    let min_footprint = (min_vox / 3).clamp(8, 32);
    let max_z_span = (n_z / 3).max(3);
    let mtc_col = default_color_for_structure_kind("Mass Transport Complex");

    struct MtcCand {
        body: Geobody3D,
        aspect_h_v: f32,
        area_km2: f32,
        mean_coh: f32,
        above_coh: f32,
        below_coh: f32,
        rank_score: f32,
    }
    let mut cands: Vec<MtcCand> = Vec::new();
    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if visited[id] || masked[id] || smooth[id] < thresh {
                    continue;
                }
                visited[id] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut col_bounds = std::collections::HashMap::<(usize, usize), (usize, usize)>::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let (mut si, mut sx, mut sz) = (0.0f64, 0.0f64, 0.0f64);
                let (mut sc_s, mut coh_s) = (0.0f64, 0.0f64);
                let mut peak = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let v = smooth[cid];
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    col_bounds
                        .entry((ci, cx))
                        .and_modify(|(lo, hi)| {
                            *lo = (*lo).min(cz);
                            *hi = (*hi).max(cz);
                        })
                        .or_insert((cz, cz));
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    si += ci as f64;
                    sx += cx as f64;
                    sz += cz as f64;
                    sc_s += v as f64;
                    coh_s += coh_slice[cid].clamp(0.0, 1.0) as f64;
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
                            if !visited[nid] && !masked[nid] && smooth[nid] >= thresh {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                let z_span_vox = bmax[2] - bmin[2] + 1;
                if voxels.len() < min_vox || z_span_vox < 3 || z_span_vox > max_z_span {
                    continue;
                }
                let footprint = col_bounds.len();
                let lateral_cov = footprint as f32 / (n_il * n_xl).max(1) as f32;
                if footprint < min_footprint || lateral_cov >= 0.45 {
                    continue;
                }

                // Physical tabular / lobate horizontal aspect ratio gate
                // (rejects vertical chimneys & equant blobs identically across all bin geometries!)
                let horiz_diam_m =
                    (2.0 * (footprint as f64 * cell_area_m2 / std::f64::consts::PI).sqrt())
                        .max(1.0);
                let z_span_m = (z_span_vox as f64) * dz_m;
                let aspect_h_v = (horiz_diam_m / z_span_m.max(1e-3)) as f32;
                if aspect_h_v < 2.2 {
                    continue;
                }

                // Reject thin lateral survey-wall edge artifacts
                let wall_cols = col_bounds
                    .keys()
                    .filter(|&&(ci, cx)| ci == 0 || ci + 1 == n_il || cx == 0 || cx + 1 == n_xl)
                    .count();
                if wall_cols as f32 / footprint as f32 > 0.35 {
                    continue;
                }

                let n_f = voxels.len() as f64;
                let mean_coh = (coh_s / n_f) as f32;
                if mean_coh >= 0.48 {
                    continue;
                }

                // Stratigraphically confined chaos test:
                // verify coherent overlying marine drape AND coherent basal glide substrate!
                let mut above_s = 0.0f64;
                let mut above_n = 0usize;
                let mut below_s = 0.0f64;
                let mut below_n = 0usize;
                for (&(ci, cx), &(zlo, zhi)) in &col_bounds {
                    if zlo > 1 {
                        let a0 = zlo.saturating_sub(5);
                        let a1 = zlo - 1;
                        for qz in a0..=a1 {
                            let qid = idx3(ci, cx, qz);
                            if !masked[qid] {
                                above_s += coh_slice[qid].clamp(0.0, 1.0) as f64;
                                above_n += 1;
                            }
                        }
                    }
                    if zhi + 1 < n_z {
                        let b0 = zhi + 1;
                        let b1 = (zhi + 5).min(n_z - 1);
                        for qz in b0..=b1 {
                            let qid = idx3(ci, cx, qz);
                            if !masked[qid] {
                                below_s += coh_slice[qid].clamp(0.0, 1.0) as f64;
                                below_n += 1;
                            }
                        }
                    }
                }
                if above_n < footprint / 2 || below_n < footprint / 2 {
                    continue;
                }
                let above_coh = (above_s / above_n as f64) as f32;
                let below_coh = (below_s / below_n as f64) as f32;
                let mean_bound_coh = 0.5 * (above_coh + below_coh);
                if mean_bound_coh - mean_coh < 0.09
                    || above_coh <= mean_coh + 0.05
                    || below_coh <= mean_coh + 0.05
                {
                    continue;
                }

                let area_km2 = (footprint as f64 * cell_area_m2 / 1e6) as f32;
                let mean_sc = (sc_s / n_f) as f32;
                let rank_score = (mean_bound_coh - mean_coh)
                    * (voxels.len() as f32).sqrt()
                    * aspect_h_v.min(8.0);
                let body = Geobody3D {
                    id: 0,
                    name: String::new(),
                    color: mtc_col,
                    visible: true,
                    gross_rock_volume_m3: n_f * voxel_vol_m3,
                    centroid_grid: [(si / n_f) as f32, (sx / n_f) as f32, (sz / n_f) as f32],
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_value: peak,
                    mean_value: mean_sc,
                    snr: (mean_sc - mean) / std.max(1e-4),
                    voxels: voxels.into(),
                    provenance: "detect_mtc_slumps".into(),
                };
                cands.push(MtcCand {
                    body,
                    aspect_h_v,
                    area_km2,
                    mean_coh,
                    above_coh,
                    below_coh,
                    rank_score,
                });
            }
        }
    }

    cands.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
    cands.truncate(max_mtcs);

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::with_capacity(cands.len());
    for (idx, mut c) in cands.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("MTC Slump {}", idx + 1);
        c.body.id = gb_id;
        c.body.name = format!("{name} Body");

        let z0_phys = survey.z.value_at(c.body.bbox_min[2]);
        let z1_phys = survey.z.value_at(c.body.bbox_max[2]);
        let contrast = 0.5 * (c.above_coh + c.below_coh) - c.mean_coh;
        let conf = (0.48
            + 0.30 * (contrast / 0.45).clamp(0.0, 1.0)
            + 0.12 * ((c.aspect_h_v - 2.2) / 5.0).clamp(0.0, 1.0)
            + 0.10 * ((0.48 - c.mean_coh) / 0.40).clamp(0.0, 1.0))
        .clamp(0.45, 0.95);

        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Mass Transport Complex",
            [
                c.body.centroid_grid[0].round() as usize,
                c.body.centroid_grid[1].round() as usize,
                c.body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = mtc_col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Glass;
        st.opacity = 0.55;
        st.confidence = conf;
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "Stratigraphically confined chaotic MTC / slump lobe ({} voxels, {:.2} km²) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: H/V aspect {:.1}, core coh {:.2} sealed by drape {:.2} above & glide base {:.2} below.",
            c.body.voxels.len(),
            c.area_km2,
            c.aspect_h_v,
            c.mean_coh,
            c.above_coh,
            c.below_coh
        );
        st.conclusion = "Tabular chaotic mass-transport complex bounded by coherent basal glide plane and overlying marine drape — distinguishes slump/debrite seal/geohazard facies from fluvial channels and vertical gas chimneys.".into();
        st.members = vec![
            GeometryRef::Geobody(c.body.name.clone()),
            GeometryRef::RoiBox {
                min: c.body.bbox_min,
                max: c.body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem::detector(
                "Tabular Lobate Geometry",
                format!(
                    "H/V aspect {:.1}:1 · Area {:.2} km² · Z [{z0_phys:.0}–{z1_phys:.0} {unit}]",
                    c.aspect_h_v, c.area_km2
                ),
                Some(c.aspect_h_v),
            ),
            EvidenceItem::detector(
                "Stratigraphic Confinement",
                format!(
                    "Core coh {:.2} vs drape {:.2} above & substrate {:.2} below (Δ={:.2})",
                    c.mean_coh, c.above_coh, c.below_coh, contrast
                ),
                Some(contrast),
            ),
        ];
        st.provenance = "detect_mtc_slumps".into();
        results.push((c.body, st));
    }
    results
}

/// 3D **Carbonate Buildup / Reef Mound** detector scanning conformable horizons and seismic
/// attributes for localized 4-way convex-upward mounds (relief `>= 3` samples, footprint
/// `0.3%..12%` of survey area, non-salt-rooted) verified by internal mounded/chaotic core or
/// elevated top-mound amplitude contrast AND upward-attenuating differential compaction drape.
#[allow(clippy::too_many_arguments)]
pub fn detect_carbonate_mounds(
    raw_seismic: &VolumeBrick,
    horizons: &[Horizon3D],
    coherence: Option<&VolumeBrick>,
    exclude_salt: &[Geobody3D],
    survey: &SurvInfo,
    max_mounds: usize,
    start_geobody_id: usize,
    start_structure_id: usize,
) -> Vec<(Geobody3D, Polygon3D, GeologicalStructure)> {
    let (n_il, n_xl, n_z) = (
        raw_seismic.layout.n_il,
        raw_seismic.layout.n_xl,
        raw_seismic.layout.n_z,
    );
    let total = n_il * n_xl * n_z;
    if total == 0 || max_mounds == 0 || horizons.is_empty() || n_il < 8 || n_xl < 8 || n_z < 12 {
        return Vec::new();
    }
    let idx3 = |i: usize, x: usize, z: usize| -> usize { (i * n_xl + x) * n_z + z };

    let coh_owned: Option<Vec<f32>> = if coherence.is_some_and(|c| c.data.len() == total) {
        None
    } else {
        Some(estimate_local_semblance(raw_seismic))
    };
    let coh_slice: &[f32] = match (coherence.filter(|c| c.data.len() == total), &coh_owned) {
        (Some(c), _) => &c.data,
        (None, Some(v)) => v.as_slice(),
        _ => unreachable!(),
    };

    // Salt exclusion occupancy set + salt crest horizontal centers
    let mut salt_voxels = HashSet::<(usize, usize, usize)>::new();
    let mut salt_crests: Vec<(f32, f32, usize, usize)> = Vec::new(); // (il, xl, z_min, z_max)
    for salt in exclude_salt {
        salt_crests.push((
            salt.centroid_grid[0],
            salt.centroid_grid[1],
            salt.bbox_min[2],
            salt.bbox_max[2],
        ));
        for [gi, gx, gz] in &salt.voxels {
            salt_voxels.insert((gi as usize, gx as usize, gz as usize));
        }
    }
    let d_il_m = survey.il_step_meters() as f32;
    let d_xl_m = survey.xl_step_meters() as f32;
    let cell_area_m2 = survey.cell_area_m2();
    let voxel_vol_m3 = survey.voxel_volume_m3();
    let salt_guard_m = 0.08 * ((n_il as f32 * d_il_m).hypot(n_xl as f32 * d_xl_m));

    // Precompute median Z of every supplied horizon for overlying drape comparisons
    let hor_med_z: Vec<f32> = horizons
        .iter()
        .map(|h| {
            let mut zs: Vec<f32> = h.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
            if zs.is_empty() {
                f32::NAN
            } else {
                zs.sort_by(|a, b| a.total_cmp(b));
                zs[zs.len() / 2]
            }
        })
        .collect();

    let total_cells = (n_il * n_xl).max(1);
    let min_area_cells = ((total_cells as f32 * 0.003).ceil() as usize).max(9);
    let max_area_cells = ((total_cells as f32 * 0.12).floor() as usize).max(min_area_cells + 4);
    let mound_col = default_color_for_structure_kind("Carbonate Mound");

    struct MoundCand {
        body: Geobody3D,
        cell_map: std::collections::HashMap<(usize, usize), (f64, f64)>,
        horizon_name: String,
        relief_samples: f32,
        over_relief_samples: f32,
        area_km2: f32,
        core_coh: f32,
        flank_coh: f32,
        top_amp_ratio: f32,
        rank_score: f32,
    }
    let mut cands: Vec<MoundCand> = Vec::new();

    for (hi_idx, h) in horizons.iter().enumerate() {
        if h.n_il != n_il
            || h.n_xl != n_xl
            || h.pick_count() < min_area_cells * 2
            || matches!(
                h.surface_kind,
                crate::horizon::SurfaceKind::Seafloor | crate::horizon::SurfaceKind::SaltTop
            )
        {
            continue;
        }

        // Light 3×3 finite smoothing to suppress single-cell pick jitter
        let mut z_sm = vec![f32::NAN; n_il * n_xl];
        for il in 0..n_il {
            for xl in 0..n_xl {
                if !h.z_grid[il * n_xl + xl].is_finite() {
                    continue;
                }
                let mut s = 0.0f32;
                let mut w = 0.0f32;
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let qi = il as isize + di;
                        let qx = xl as isize + dx;
                        if qi >= 0 && qx >= 0 && (qi as usize) < n_il && (qx as usize) < n_xl {
                            let zv = h.z_grid[qi as usize * n_xl + qx as usize];
                            if zv.is_finite() {
                                let wt = if di == 0 && dx == 0 { 2.0 } else { 1.0 };
                                s += zv * wt;
                                w += wt;
                            }
                        }
                    }
                }
                if w > 0.0 {
                    z_sm[il * n_xl + xl] = s / w;
                }
            }
        }

        // Identify strictly interior 5×5 local structural highs (minima in Z)
        let mut crests: Vec<(f32, usize, usize)> = Vec::new();
        for il in 2..n_il.saturating_sub(2) {
            for xl in 2..n_xl.saturating_sub(2) {
                let zc = z_sm[il * n_xl + xl];
                if !zc.is_finite() {
                    continue;
                }
                let mut is_min = true;
                'nb: for di in -2isize..=2 {
                    for dx in -2isize..=2 {
                        if di == 0 && dx == 0 {
                            continue;
                        }
                        let nz = z_sm[(il as isize + di) as usize * n_xl + (xl as isize + dx) as usize];
                        if nz.is_finite() && nz < zc - 1e-4 {
                            is_min = false;
                            break 'nb;
                        }
                    }
                }
                if is_min {
                    crests.push((zc, il, xl));
                }
            }
        }
        crests.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut claimed = vec![false; n_il * n_xl];
        for (z_crest, cil, cxl) in crests {
            if claimed[cil * n_xl + cxl] {
                continue;
            }
            // Non-salt-rooted guard: reject mounds directly over an excluded salt diapir crest
            let over_salt = salt_crests.iter().any(|&(sil, sxl, sz_min, sz_max)| {
                let d_h_m = ((cil as f32 - sil) * d_il_m).hypot((cxl as f32 - sxl) * d_xl_m);
                d_h_m <= salt_guard_m
                    && z_crest <= (sz_max as f32 + 4.0)
                    && z_crest <= (sz_min as f32 + 8.0)
            });
            if over_salt {
                continue;
            }

            // Min-heap spill-point flood outward from the crest in increasing Z order
            let mut in_queue = vec![false; n_il * n_xl];
            let mut heap: BinaryHeap<FloodCell> = BinaryHeap::new();
            heap.push(FloodCell {
                z: z_crest,
                il: cil,
                xl: cxl,
            });
            in_queue[cil * n_xl + cxl] = true;

            let mut mound_cells: Vec<(usize, usize)> = Vec::new();
            let mut mound_set = HashSet::<(usize, usize)>::new();
            let mut spill_z = z_crest;
            let mut hit_border = false;

            while let Some(cur) = heap.pop() {
                if cur.il == 0 || cur.il + 1 == n_il || cur.xl == 0 || cur.xl + 1 == n_xl {
                    hit_border = true;
                    break;
                }
                if mound_cells.len() > max_area_cells {
                    break;
                }
                // Check if any unvisited 4-neighbor drops lower than cur.z (saddle / spill point!)
                let mut spilled = false;
                for &(di, dx) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = (cur.il as isize + di) as usize;
                    let nx = (cur.xl as isize + dx) as usize;
                    let nz = z_sm[ni * n_xl + nx];
                    if nz.is_finite() && !mound_set.contains(&(ni, nx)) && nz < cur.z - 0.08 {
                        spilled = true;
                        break;
                    }
                }
                if spilled && mound_cells.len() >= 4 {
                    spill_z = cur.z;
                    break;
                }

                spill_z = spill_z.max(cur.z);
                mound_cells.push((cur.il, cur.xl));
                mound_set.insert((cur.il, cur.xl));

                for &(di, dx) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = (cur.il as isize + di) as usize;
                    let nx = (cur.xl as isize + dx) as usize;
                    let nflat = ni * n_xl + nx;
                    if !in_queue[nflat] && z_sm[nflat].is_finite() {
                        in_queue[nflat] = true;
                        heap.push(FloodCell {
                            z: z_sm[nflat],
                            il: ni,
                            xl: nx,
                        });
                    }
                }
            }

            if hit_border || mound_cells.len() < min_area_cells || mound_cells.len() > max_area_cells
            {
                continue;
            }

            // Gather surrounding flanking ring (Chebyshev distance 2..=4 outside mound_set)
            let mut ring_cells = Vec::new();
            let mut ring_seen = HashSet::<(usize, usize)>::new();
            let mut ring_zs = Vec::new();
            for &(mi, mx) in &mound_cells {
                for di in -4isize..=4 {
                    for dx in -4isize..=4 {
                        let dist = di.abs().max(dx.abs());
                        if dist < 2 {
                            continue;
                        }
                        let ri = mi as isize + di;
                        let rx = mx as isize + dx;
                        if ri < 0 || rx < 0 || ri >= n_il as isize || rx >= n_xl as isize {
                            continue;
                        }
                        let (riu, rxu) = (ri as usize, rx as usize);
                        if !mound_set.contains(&(riu, rxu)) && ring_seen.insert((riu, rxu)) {
                            let rz = z_sm[riu * n_xl + rxu];
                            if rz.is_finite() {
                                ring_cells.push((riu, rxu));
                                ring_zs.push(rz);
                            }
                        }
                    }
                }
            }
            if ring_zs.len() < 8 {
                continue;
            }
            ring_zs.sort_by(|a, b| a.total_cmp(b));
            let ring_datum_z = ring_zs[ring_zs.len() / 2];
            let relief = ring_datum_z - z_crest;
            if relief < 3.0 || (spill_z - z_crest) < 2.2 {
                continue;
            }

            // Build 3D mound buildup voxels from top-mound pick down to basal platform datum
            let z_base_i = (ring_datum_z.round() as usize).clamp(2, n_z.saturating_sub(2));
            let mut voxels: Vec<[u32; 3]> = Vec::new();
            let mut cell_map = std::collections::HashMap::<(usize, usize), (f64, f64)>::new();
            let mut bmin = [n_il - 1, n_xl - 1, n_z - 1];
            let mut bmax = [0usize, 0usize, 0usize];
            let (mut si, mut sx, mut sz) = (0.0f64, 0.0f64, 0.0f64);
            let mut salt_ov = 0usize;
            let mut core_coh_s = 0.0f64;
            let mut top_amp_s = 0.0f64;

            for &(mi, mx) in &mound_cells {
                let z_top_f = h.get(mi, mx).unwrap_or(z_sm[mi * n_xl + mx]);
                let z_top_i = (z_top_f.round() as usize).clamp(1, z_base_i);
                cell_map.insert((mi, mx), (z_top_f as f64, 1.0));
                let mut peak_top = 0.0f32;
                for dz in -1isize..=1 {
                    let qz = (z_top_i as isize + dz).clamp(0, n_z as isize - 1) as usize;
                    peak_top = peak_top.max(raw_seismic.get(mi, mx, qz).abs());
                }
                top_amp_s += peak_top as f64;
                let z_bot = z_base_i.max((z_top_i + 1).min(n_z - 2));
                for qz in z_top_i..=z_bot {
                    if salt_voxels.contains(&(mi, mx, qz)) {
                        salt_ov += 1;
                    }
                    voxels.push([mi as u32, mx as u32, qz as u32]);
                    bmin[0] = bmin[0].min(mi);
                    bmin[1] = bmin[1].min(mx);
                    bmin[2] = bmin[2].min(qz);
                    bmax[0] = bmax[0].max(mi);
                    bmax[1] = bmax[1].max(mx);
                    bmax[2] = bmax[2].max(qz);
                    si += mi as f64;
                    sx += mx as f64;
                    sz += qz as f64;
                    core_coh_s += coh_slice[idx3(mi, mx, qz)].clamp(0.0, 1.0) as f64;
                }
            }
            if voxels.is_empty() || (salt_ov as f32 / voxels.len() as f32) > 0.05 {
                continue;
            }
            let core_coh = (core_coh_s / voxels.len() as f64) as f32;
            let top_amp = (top_amp_s / mound_cells.len() as f64) as f32;

            // Measure flanking coherence & top amplitude at matching depth interval
            let z_mid_top = (z_crest.round() as usize).clamp(1, z_base_i);
            let mut flank_coh_s = 0.0f64;
            let mut flank_coh_n = 0usize;
            let mut flank_amp_s = 0.0f64;
            for &(ri, rx) in &ring_cells {
                let rz = h.get(ri, rx).unwrap_or(z_sm[ri * n_xl + rx]);
                let rz_i = (rz.round() as usize).clamp(1, n_z - 2);
                let mut peak_f = 0.0f32;
                for dz in -1isize..=1 {
                    let qz = (rz_i as isize + dz).clamp(0, n_z as isize - 1) as usize;
                    peak_f = peak_f.max(raw_seismic.get(ri, rx, qz).abs());
                }
                flank_amp_s += peak_f as f64;
                for qz in z_mid_top..=z_base_i {
                    flank_coh_s += coh_slice[idx3(ri, rx, qz)].clamp(0.0, 1.0) as f64;
                    flank_coh_n += 1;
                }
            }
            let flank_coh = if flank_coh_n > 0 {
                (flank_coh_s / flank_coh_n as f64) as f32
            } else {
                0.8
            };
            let flank_amp = (flank_amp_s / ring_cells.len().max(1) as f64).max(1e-5) as f32;
            let top_amp_ratio = top_amp / flank_amp;

            // Acoustic core / top-cap verification
            let chaotic_core = core_coh < flank_coh - 0.05;
            let bright_cap = top_amp_ratio > 1.25;
            if !chaotic_core && !bright_cap {
                continue;
            }

            // Overlying differential compaction drape verification (structural relief decreases upward!)
            let mut over_relief_opt: Option<f32> = None;
            for (oj, oh) in horizons.iter().enumerate() {
                if oj == hi_idx
                    || !hor_med_z[oj].is_finite()
                    || !hor_med_z[hi_idx].is_finite()
                    || hor_med_z[oj] >= hor_med_z[hi_idx] - 3.0
                    || oh.n_il != n_il
                    || oh.n_xl != n_xl
                {
                    continue;
                }
                let mut crest_oz = Vec::new();
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if let Some(v) =
                            oh.get((cil as isize + di) as usize, (cxl as isize + dx) as usize)
                        {
                            crest_oz.push(v);
                        }
                    }
                }
                let mut ring_oz: Vec<f32> = ring_cells
                    .iter()
                    .filter_map(|&(ri, rx)| oh.get(ri, rx))
                    .collect();
                if !crest_oz.is_empty() && ring_oz.len() >= 6 {
                    let c_mean = crest_oz.iter().sum::<f32>() / crest_oz.len() as f32;
                    ring_oz.sort_by(|a, b| a.total_cmp(b));
                    let r_med = ring_oz[ring_oz.len() / 2];
                    let or_val = (r_med - c_mean).max(0.0);
                    over_relief_opt = Some(match over_relief_opt {
                        None => or_val,
                        Some(prev) => prev.min(or_val),
                    });
                }
            }

            // Seismic-only overlying drape fallback when no shallower horizon is supplied
            let over_relief = if let Some(or_v) = over_relief_opt {
                or_v
            } else {
                let z_top_c = z_crest.round() as isize;
                let w_end = (z_top_c - 3).max(2) as usize;
                let w_start = w_end.saturating_sub(10).max(1);
                if w_end > w_start + 3 {
                    let w_len = w_end - w_start + 1;
                    let mut c_tr = vec![0.0f32; w_len];
                    let mut r_tr = vec![0.0f32; w_len];
                    for (k, qz) in (w_start..=w_end).enumerate() {
                        let mut cs = 0.0f32;
                        let mut cn = 0.0f32;
                        for di in -1isize..=1 {
                            for dx in -1isize..=1 {
                                cs += raw_seismic.get(
                                    (cil as isize + di) as usize,
                                    (cxl as isize + dx) as usize,
                                    qz,
                                );
                                cn += 1.0;
                            }
                        }
                        c_tr[k] = cs / cn.max(1.0);
                        let mut rs = 0.0f32;
                        for &(ri, rx) in &ring_cells {
                            rs += raw_seismic.get(ri, rx, qz);
                        }
                        r_tr[k] = rs / ring_cells.len().max(1) as f32;
                    }
                    let max_lag = (relief.round() as isize + 2).min(w_len as isize - 2).max(1);
                    let mut best_corr = -1.0f32;
                    let mut best_upward = 0.0f32;
                    for lag in -max_lag..=2 {
                        let mut num = 0.0f64;
                        let mut da = 0.0f64;
                        let mut db = 0.0f64;
                        for k in 0..w_len {
                            let rk = k as isize - lag;
                            if rk >= 0 && (rk as usize) < w_len {
                                let a = c_tr[k] as f64;
                                let b = r_tr[rk as usize] as f64;
                                num += a * b;
                                da += a * a;
                                db += b * b;
                            }
                        }
                        let den = (da * db).sqrt();
                        let corr = if den > 1e-8 { (num / den) as f32 } else { 0.0 };
                        if corr > best_corr {
                            best_corr = corr;
                            best_upward = (-lag).max(0) as f32;
                        }
                    }
                    if best_corr >= 0.45 { best_upward } else { 0.0 }
                } else {
                    0.0
                }
            };

            if over_relief >= relief * 0.85 {
                continue;
            }

            for &(mi, mx) in &mound_cells {
                claimed[mi * n_xl + mx] = true;
            }
            let n_f = voxels.len() as f64;
            let area_km2 = (mound_cells.len() as f64 * cell_area_m2 / 1e6) as f32;
            let rank_score = relief
                * (1.0
                    + (flank_coh - core_coh).max(0.0) * 2.5
                    + (top_amp_ratio - 1.0).max(0.0))
                * (mound_cells.len() as f32).sqrt();
            let body = Geobody3D {
                id: 0,
                name: String::new(),
                color: mound_col,
                visible: true,
                gross_rock_volume_m3: n_f * voxel_vol_m3,
                centroid_grid: [(si / n_f) as f32, (sx / n_f) as f32, (sz / n_f) as f32],
                bbox_min: bmin,
                bbox_max: bmax,
                peak_value: relief,
                mean_value: 1.0 - core_coh,
                snr: top_amp_ratio,
                voxels: voxels.into(),
                provenance: "detect_carbonate_mounds".into(),
            };
            cands.push(MoundCand {
                body,
                cell_map,
                horizon_name: h.name.clone(),
                relief_samples: relief,
                over_relief_samples: over_relief,
                area_km2,
                core_coh,
                flank_coh,
                top_amp_ratio,
                rank_score,
            });
        }
    }

    cands.sort_by(|a, b| b.rank_score.total_cmp(&a.rank_score));

    // Deduplicate spatially overlapping mound detections across adjacent horizons
    let avg_bin_m = (cell_area_m2.sqrt() as f32).max(1.0);
    let mut kept: Vec<MoundCand> = Vec::new();
    for c in cands {
        if kept.len() >= max_mounds {
            break;
        }
        let dup = kept.iter().any(|k| {
            let d_h_m = ((c.body.centroid_grid[0] - k.body.centroid_grid[0]) * d_il_m)
                .hypot((c.body.centroid_grid[1] - k.body.centroid_grid[1]) * d_xl_m);
            let d_z = (c.body.centroid_grid[2] - k.body.centroid_grid[2]).abs();
            d_h_m < 4.0 * avg_bin_m && d_z < 6.0
        });
        if !dup {
            kept.push(c);
        }
    }

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::with_capacity(kept.len());
    for (idx, mut c) in kept.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("Carbonate Mound {}", idx + 1);
        c.body.id = gb_id;
        c.body.name = format!("{name} Body");
        let poly_name = format!("{name} Outline");
        let poly = trace_closed_mask_outer_polygon(
            &poly_name,
            "Carbonate Mound",
            mound_col,
            &c.cell_map,
            n_il,
            n_xl,
        );

        let relief_phys = c.relief_samples * survey.z.step;
        let over_phys = c.over_relief_samples * survey.z.step;
        let z0_phys = survey.z.value_at(c.body.bbox_min[2]);
        let z1_phys = survey.z.value_at(c.body.bbox_max[2]);
        let coh_drop = (c.flank_coh - c.core_coh).max(0.0);
        let conf = (0.48
            + 0.22 * (c.relief_samples / 10.0).clamp(0.0, 1.0)
            + 0.16 * (coh_drop / 0.35).clamp(0.0, 1.0)
            + 0.14 * ((c.top_amp_ratio - 1.0).max(0.0) / 1.2).clamp(0.0, 1.0))
        .clamp(0.45, 0.95);

        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Carbonate Mound",
            [
                c.body.centroid_grid[0].round() as usize,
                c.body.centroid_grid[1].round() as usize,
                c.body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = mound_col;
        st.status = StructureStatus::Proposed;
        st.render_mode = StructureRenderMode::Solid;
        st.confidence = conf;
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "Non-salt 4-way carbonate buildup/mound on '{}' ({:.2} km², relief {:.1} {unit}, Z [{z0_phys:.0}–{z1_phys:.0} {unit}]): core coh {:.2} vs flank {:.2}, top-cap amp {:.2}x, overlying drape relief {:.1} {unit}.",
            c.horizon_name,
            c.area_km2,
            relief_phys,
            c.core_coh,
            c.flank_coh,
            c.top_amp_ratio,
            over_phys
        );
        st.conclusion = "Isolated convex-upward carbonate reef/buildup with internal mounded/chaotic seismic facies and upward-attenuating differential compaction drape — evaluate velocity pull-up beneath platform base and porosity sweet spots.".into();
        st.members = vec![
            GeometryRef::Geobody(c.body.name.clone()),
            GeometryRef::Polygon(poly.name.clone()),
            GeometryRef::RoiBox {
                min: c.body.bbox_min,
                max: c.body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem::detector(
                "4-Way Mound Relief & Drape",
                format!(
                    "Relief {:.1} {unit} ({:.1} samp) -> overlying drape {:.1} {unit} · Area {:.2} km²",
                    relief_phys, c.relief_samples, over_phys, c.area_km2
                ),
                Some(c.relief_samples),
            ),
            EvidenceItem::detector(
                "Mound Core & Top-Cap Facies",
                format!(
                    "Core coh {:.2} vs flank {:.2} (Δ={:.2}) · Top-cap amplitude {:.2}x flank",
                    c.core_coh, c.flank_coh, coh_drop, c.top_amp_ratio
                ),
                Some(coh_drop.max(c.top_amp_ratio - 1.0)),
            ),
        ];
        st.provenance = "detect_carbonate_mounds".into();
        results.push((c.body, poly, st));
    }
    results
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

    #[test]
    fn salt_detector_rejects_boundary_pancake_and_accepts_tall_interior_diapir() {
        let (n_il, n_xl, n_z) = (32, 32, 96);
        let mut survey = test_survey(n_il, n_xl, n_z);
        survey.z = ZRange::new(0.0, 12.0, n_z); // 12 ms/sample (Poseidon-like recon)
        survey.inline_bin_size = 200.0;
        survey.crossline_bin_size = 175.0;

        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh.data.fill(0.90);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw.set(il, xl, z, (z as f32 * 0.85).sin() * 0.50);
                }
            }
        }
        // 1. Survey-edge thin pancake artifact plastered on IL 0..3, XL 6..26, Z 30..40 (10 samples = 120m!)
        for il in 0..4 {
            for xl in 6..26 {
                for z in 30..40 {
                    coh.set(il, xl, z, 0.05);
                    raw.set(il, xl, z, 0.04);
                }
            }
        }
        let edge_only = detect_salt_diapirs(&raw, Some(&coh), None, &survey, 25, 3, 1, 1);
        assert_eq!(
            edge_only.len(),
            0,
            "survey-edge pancake artifact MUST be rejected: {:?}",
            edge_only.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );

        // 2. Add a genuine tall interior diapir column at IL 12..19, XL 12..19, Z 25..72 (47 samples = 564m)
        for il in 12..19 {
            for xl in 12..19 {
                for z in 25..72 {
                    coh.set(il, xl, z, 0.06);
                    raw.set(il, xl, z, 0.05);
                }
            }
        }
        let salts = detect_salt_diapirs(&raw, Some(&coh), None, &survey, 25, 3, 1, 1);
        assert_eq!(salts.len(), 1, "expected only the tall interior salt diapir");
        assert!(salts[0].1.focus_grid[0] >= 12 && salts[0].1.focus_grid[0] <= 19);
    }

    #[test]
    fn gas_dhi_rejects_large_sheet_and_unconfirmed_agc_bright_spots() {
        let (n_il, n_xl, n_z) = (30, 30, 110);
        let mut agc_survey = test_survey(n_il, n_xl, n_z);
        agc_survey.name = "psdn11_TbsdmF_full_w_AGC_Nov11".into();

        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw.set(il, xl, z, (z as f32 * 0.7).sin() * 0.40);
                }
            }
        }
        // 1. Large 25% area negative sheet (15x15 = 225 / 900 = 25% > 6%) -> MUST be rejected even without AGC!
        for il in 4..19 {
            for xl in 4..19 {
                for z in 35..38 {
                    raw.set(il, xl, z, -3.5);
                }
            }
        }
        // 2. Small localized negative bright spot (4x4 = 16 / 900 = 1.78% < 3%) with NO closure / NO flat-spot
        for il in 22..26 {
            for xl in 22..26 {
                for z in 65..68 {
                    raw.set(il, xl, z, -4.5);
                }
            }
        }

        // Non-AGC check: large 25% sheet rejected, ONLY the 1.78% localized pocket accepted!
        let mut non_agc_survey = test_survey(n_il, n_xl, n_z);
        non_agc_survey.name = "TrueAmpSurvey".into();
        // Add depth attenuation so CV(z_rms) > 0.10 (true amplitude)
        let mut raw_ta = raw.clone();
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let decay = 1.5 - 1.0 * (z as f32 / n_z as f32);
                    raw_ta.set(il, xl, z, raw.get(il, xl, z) * decay);
                }
            }
        }
        let ta_gas = detect_gas_dhi_anomalies(&raw_ta, None, None, &non_agc_survey, 2.0, 12, 4, 1, 1);
        assert_eq!(ta_gas.len(), 1, "expected only the <6% localized pocket on true-amp survey");
        assert!(ta_gas[0].1.focus_grid[0] >= 21);

        // AGC check without closure confirmation: ZERO false Gas DHIs fabricated!
        let agc_unconfirmed = detect_gas_dhi_anomalies(&raw, None, None, &agc_survey, 2.0, 12, 4, 1, 1);
        assert_eq!(
            agc_unconfirmed.len(),
            0,
            "AGC volume without closure/flat-spot confirmation MUST reject bright spots: {:?}",
            agc_unconfirmed.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );

        // AGC check WITH matching closure polygon covering IL 20..28, XL 20..28 -> accepted!
        let mut closure = Polygon3D::new("AnticlineClosure", "Closure", [0.2, 0.9, 0.3, 1.0]);
        closure.closed = true;
        closure.add_vertex(20.0, 20.0, 66.0);
        closure.add_vertex(28.0, 20.0, 66.0);
        closure.add_vertex(28.0, 28.0, 66.0);
        closure.add_vertex(20.0, 28.0, 66.0);
        let ctx = DhiDetectContext {
            closures: &[closure],
            ..Default::default()
        };
        let agc_confirmed = detect_gas_dhi_anomalies_gated(
            &raw,
            None,
            None,
            &ctx,
            &agc_survey,
            2.0,
            12,
            4,
            1,
            1,
        );
        assert_eq!(
            agc_confirmed.len(),
            1,
            "AGC volume with <3% localized soft-kick confirmed inside closure should pass"
        );
    }

    #[test]
    fn flattened_channels_reject_border_artifact_and_dipping_anticline_and_emit_simple_outer_margin() {
        let (n_il, n_xl, n_z) = (40, 40, 48);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut flat_seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut flat_sweet = VolumeBrick::zeros(n_il, n_xl, n_z);

        let ricker = |dz: f32| -> f32 {
            let u = dz / 2.2;
            (1.0 - 2.0 * u * u) * (-(u * u)).exp()
        };

        // 1. Dipping unflattened anticline subcrop at z ~ 24 + edge artifact plastered on xl = 39!
        for il in 0..n_il {
            for xl in 0..n_xl {
                let di = il as f32 - 20.0;
                let dx = xl as f32 - 20.0;
                let r = di.hypot(dx);
                // Steeply dipping anticlinal flank (dz/dr ~ 1.1 samples/trace) intersecting z = 24 around r = 9
                let z_ant = 14.0 + 1.1 * r;
                for z in 0..n_z {
                    let zf = z as f32;
                    let mut amp = 0.25 * ricker(zf - z_ant)
                        + 0.20 * ricker(zf - (z_ant + 10.0))
                        + 0.20 * ricker(zf - (z_ant - 10.0));
                    let mut sw = 0.25;
                    // Bright dipping ring subcrop on slice z=23..25
                    if (r - 9.0).abs() <= 1.8 && (zf - 24.0).abs() <= 1.5 {
                        amp += 2.2 * ricker(zf - z_ant);
                        sw = 3.8;
                    }
                    // Adversarial border strip plastered along xl = 38..39!
                    if xl >= 38 && (6..34).contains(&il) && (12..=14).contains(&z) {
                        amp = -2.4;
                        sw = 4.2;
                    }
                    flat_seis.set(il, xl, z, amp);
                    flat_sweet.set(il, xl, z, sw);
                }
            }
        }
        let f_in = FlattenedChannelInputs {
            flattened_seismic: &flat_seis,
            flattened_sweetness: Some(&flat_sweet),
            flattened_vesselness: None,
            flattened_coherence: None,
            flattened_kneg: None,
            rgt_map: None,
            rgt_units: crate::rgt_transform::RgtUnitsMode::SampleIndex,
            unfault_map: None,
            exclude_geobodies: &[],
        };
        let rejected = detect_channels_flattened(&f_in, &survey, &ChannelDetectParams::default());
        assert_eq!(
            rejected.len(),
            0,
            "border strip & unflattened dipping anticline subcrop MUST be rejected: {:?}",
            rejected.iter().map(|d| &d.structure.summary).collect::<Vec<_>>()
        );

        // 2. Positive control: a real flat meandering channel inside flat stratigraphy MUST pass
        //    both border & local reflector-slope gates and emit a smooth closed outer margin!
        let mut flat_ok_seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut flat_ok_sweet = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            let c_xl = 20.0 + 4.5 * ((il as f32 - 5.0) * 0.22).sin();
            for xl in 0..n_xl {
                let d = (xl as f32 - c_xl).abs();
                let in_ch = (5..35).contains(&il) && d <= 2.2;
                for z in 0..n_z {
                    let zf = z as f32;
                    let mut amp = 0.25 * (zf * 0.7).sin();
                    let mut sw = 0.25;
                    if in_ch {
                        let w = (-(d * d) / 3.0).exp() * (-(zf - 22.0).powi(2) / 2.0).exp();
                        amp += 2.6 * w;
                        sw += 3.5 * w;
                    }
                    flat_ok_seis.set(il, xl, z, amp);
                    flat_ok_sweet.set(il, xl, z, sw);
                }
            }
        }
        let f_ok_in = FlattenedChannelInputs {
            flattened_seismic: &flat_ok_seis,
            flattened_sweetness: Some(&flat_ok_sweet),
            flattened_vesselness: None,
            flattened_coherence: None,
            flattened_kneg: None,
            rgt_map: None,
            rgt_units: crate::rgt_transform::RgtUnitsMode::SampleIndex,
            unfault_map: None,
            exclude_geobodies: &[],
        };
        let accepted = detect_channels_flattened(&f_ok_in, &survey, &ChannelDetectParams::default());
        assert_eq!(
            accepted.len(),
            1,
            "flat meandering channel MUST pass local reflector-slope & border gates"
        );
        assert!(
            accepted[0].margin_polygon.closed
                && accepted[0].margin_polygon.filled
                && accepted[0].margin_polygon.vertices.len() >= 12
        );

        // 3. Verify trace_closed_mask_outer_polygon produces a single simple smooth outer contour
        //    even when the mask contains a multi-cell interior hole & checkerboard diagonal pinch!
        let mut cell_map = std::collections::HashMap::new();
        for il in 10..24 {
            for xl in 10..18 {
                // Carve a 3x3 interior hole (must be closed, NEVER emitted as doubled inner loop!)
                if (15..=17).contains(&il) && (12..=14).contains(&xl) {
                    continue;
                }
                cell_map.insert((il, xl), (20.0, 1.0));
            }
        }
        // Add a diagonal checkerboard corner pixel touching (23, 17)
        cell_map.insert((24, 18), (20.0, 1.0));
        let poly = trace_closed_mask_outer_polygon(
            "CleanMargin",
            "Channel",
            [0.0, 0.8, 0.9, 1.0],
            &cell_map,
            40,
            40,
        );
        assert!(poly.closed && poly.filled && poly.vertices.len() >= 16);
        // No vertex may lie inside the carved 3x3 interior hole (15..17, 12..14)
        for &[vi, vx, _] in &poly.vertices {
            assert!(
                !(vi > 14.5 && vi < 17.5 && vx > 11.5 && vx < 14.5),
                "interior hole leaked into outer margin polygon at ({vi:.2}, {vx:.2})"
            );
        }
    }

    #[test]
    fn closures_reject_boundary_crest_syncline_dimples_and_tiny_noise_on_large_grid() {
        let (n_il, n_xl, n_z) = (256, 256, 64);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut h = Horizon3D::new("LargeHorizon", n_il, n_xl, [0.2, 0.9, 0.4, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let di_main = il as f32 - 128.0;
                let dx_main = xl as f32 - 128.0;
                // Genuine large interior 4-way anticline around (128, 128), radius ~22 cells (> 400 cells!)
                let main_dome = -12.0 * (-(di_main * di_main + dx_main * dx_main) / 480.0).exp();
                // Boundary-edge fake crest right at (4, 128) (within border_margin = 6!)
                let edge_crest =
                    -10.0 * (-((il as f32 - 4.0).powi(2) + (xl as f32 - 128.0).powi(2)) / 200.0).exp();
                // Deep structural syncline around (64, 64) containing a sharp 2-cell micro-dimple noise spike!
                let syncline =
                    8.0 * (-((il as f32 - 64.0).powi(2) + (xl as f32 - 64.0).powi(2)) / 400.0).exp();
                let micro_dimple =
                    -3.5 * (-((il as f32 - 64.0).powi(2) + (xl as f32 - 64.0).powi(2)) / 1.8).exp();
                // Tiny 3x3 localized spike at (190, 190) (far below eff_min_cells = 65536/2500 = 26)
                let tiny_spike =
                    -5.0 * (-((il as f32 - 190.0).powi(2) + (xl as f32 - 190.0).powi(2)) / 3.0).exp();
                h.set(il, xl, 30.0 + main_dome + edge_crest + syncline + micro_dimple + tiny_spike);
            }
        }

        let found = detect_horizon_closures_with_faults(&h, &[], &survey, 1.5, 10, 4, 1);
        assert_eq!(
            found.len(),
            1,
            "expected ONLY the genuine interior anticline (boundary crest, syncline micro-dimple, & tiny spike rejected), got {:?}",
            found.iter().map(|(_, s)| (&s.focus_grid, &s.summary)).collect::<Vec<_>>()
        );
        assert!((found[0].1.focus_grid[0] as isize - 128).abs() <= 2);
        assert!((found[0].1.focus_grid[1] as isize - 128).abs() <= 2);
    }

    #[test]
    fn flattened_channels_mask_sloping_top_mute_ramp_and_keep_interior_channel() {
        let (n_il, n_xl, n_z) = (36, 36, 100);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut flat_seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut flat_sweet = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            let c_xl = 18.0 + 4.0 * ((il as f32 - 5.0) * 0.22).sin();
            for xl in 0..n_xl {
                // Sloping marine seafloor / top-mute edge from z=14 to z=24 across XL!
                let first_live = 14 + (xl / 4);
                let d_ch = (xl as f32 - c_xl).abs();
                let in_ch = (5..31).contains(&il) && d_ch <= 2.2;
                for z in 0..n_z {
                    if z < first_live {
                        flat_seis.set(il, xl, z, 0.0);
                        flat_sweet.set(il, xl, z, 0.0);
                        continue;
                    }
                    let mut amp = 0.25 * (z as f32 * 0.7).sin();
                    let mut sw = 0.25;
                    // Bogus bright stripe right along the sloping top-mute edge (first_live..first_live+3)!
                    if z <= first_live + 2 && (5..31).contains(&il) && (12..24).contains(&xl) {
                        amp += 2.8;
                        sw = 4.6;
                    }
                    // Real interior meandering channel at z = 54..56!
                    if in_ch && (53..=57).contains(&z) {
                        let w = (-(d_ch * d_ch) / 3.0).exp()
                            * (-((z as f32 - 55.0).powi(2)) / 2.0).exp();
                        amp += 2.6 * w;
                        sw += 3.8 * w;
                    }
                    flat_seis.set(il, xl, z, amp);
                    flat_sweet.set(il, xl, z, sw);
                }
            }
        }

        let f_in = FlattenedChannelInputs {
            flattened_seismic: &flat_seis,
            flattened_sweetness: Some(&flat_sweet),
            flattened_vesselness: None,
            flattened_coherence: None,
            flattened_kneg: None,
            rgt_map: None,
            rgt_units: crate::rgt_transform::RgtUnitsMode::SampleIndex,
            unfault_map: None,
            exclude_geobodies: &[],
        };
        let dets = detect_channels_flattened(&f_in, &survey, &ChannelDetectParams::default());
        assert_eq!(
            dets.len(),
            1,
            "sloping top-mute ramp MUST be masked while interior channel is kept; got {:?}",
            dets.iter().map(|d| (d.structure.focus_grid, &d.structure.summary)).collect::<Vec<_>>()
        );
        assert!(
            dets[0].structure.focus_grid[2] >= 50 && dets[0].structure.focus_grid[2] <= 60,
            "detected channel must be the interior channel at z≈55, not top-mute edge: {:?}",
            dets[0].structure.focus_grid
        );
    }

    #[test]
    fn salt_rejects_bottom_mute_edge_wall_and_narrow_chimney_and_closes_holes_and_agc_dhi_downgrades()
    {
        let (n_il, n_xl, n_z) = (32, 32, 100);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh.data.fill(0.90);

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    // Bottom mute dead zeros for z >= 88
                    if z >= 88 {
                        raw.set(il, xl, z, 0.0);
                        coh.set(il, xl, z, 0.10);
                        continue;
                    }
                    raw.set(il, xl, z, (z as f32 * 0.75).sin() * 0.55);
                }
            }
        }
        // 1. Bogus chaotic bottom-mute taper blob right above z=88 (z = 80..87, inside bot_guard!)
        for il in 4..11 {
            for xl in 20..27 {
                for z in 80..88 {
                    raw.set(il, xl, z, 0.05);
                    coh.set(il, xl, z, 0.08);
                }
            }
        }
        // 2. Edge-flush noise blob touching lateral wall `il == 0` along >30% of footprint perimeter
        for il in 0..5 {
            for xl in 14..24 {
                for z in 24..64 {
                    raw.set(il, xl, z, 0.05);
                    coh.set(il, xl, z, 0.06);
                }
            }
        }
        // 3. Narrow shallow crestal gas chimney pipe (width 4 < 8, z = 12..34 -> does NOT root in lower 35%!)
        for il in 20..24 {
            for xl in 5..9 {
                for z in 12..34 {
                    raw.set(il, xl, z, 0.05);
                    coh.set(il, xl, z, 0.07);
                }
            }
        }
        // 4. Genuine deep-rooted interior salt diapir (IL 10..17, XL 10..17, Z 28..76) with 1-voxel interior cavity!
        for il in 10..17 {
            for xl in 10..17 {
                for z in 28..76 {
                    raw.set(il, xl, z, 0.05);
                    coh.set(il, xl, z, 0.06);
                }
            }
        }
        // Carve a high-coherence 1-voxel cavity inside the salt core at (13, 13, 52)
        // (surrounded on all 6 faces by salt -> morphological hole-closing must restore cohesion!)
        raw.set(13, 13, 52, 0.9);
        coh.set(13, 13, 52, 0.95);

        let salts = detect_salt_diapirs(&raw, Some(&coh), None, &survey, 25, 4, 1, 1);
        assert_eq!(
            salts.len(),
            1,
            "expected ONLY the deep-rooted interior salt diapir (bottom-mute & narrow shallow chimney rejected), got {:?}",
            salts.iter().map(|(_, s)| (s.focus_grid, &s.summary)).collect::<Vec<_>>()
        );
        let (salt_gb, _) = &salts[0];
        let has_closed_center = salt_gb
            .voxels
            .iter()
            .any(|v| v == [13, 13, 52]);
        assert!(
            has_closed_center,
            "3D 1-voxel morphological hole-closing must fill enclosed cavity (13, 13, 52)"
        );

        // AGC DHI downgrade vs cross-cutting flat-spot preservation:
        let mut agc_survey = test_survey(30, 30, 110);
        agc_survey.name = "Marine_AGC_Stack".into();
        let mut raw_agc = VolumeBrick::zeros(30, 30, 110);
        let dip_il = VolumeBrick::zeros(30, 30, 110);
        let mut dip_xl = VolumeBrick::zeros(30, 30, 110);
        for il in 0..30 {
            for xl in 0..30 {
                for z in 0..110 {
                    raw_agc.set(il, xl, z, (z as f32 * 0.7).sin() * 0.40);
                }
            }
        }
        // Localized soft-kick anomaly at IL 12..16, XL 12..16, Z 50..53 inside closure
        for il in 12..16 {
            for xl in 12..16 {
                for z in 50..53 {
                    raw_agc.set(il, xl, z, -4.5);
                }
            }
        }
        let mut closure = Polygon3D::new("DomeClosure", "Closure", [0.2, 0.9, 0.3, 1.0]);
        closure.closed = true;
        closure.add_vertex(10.0, 10.0, 51.0);
        closure.add_vertex(18.0, 10.0, 51.0);
        closure.add_vertex(18.0, 18.0, 51.0);
        closure.add_vertex(10.0, 18.0, 51.0);

        // Case A: Closure overlap only (NO dipping host strata -> no cross-cutting flat spot) -> DOWNGRADED!
        let ctx_no_flat = DhiDetectContext {
            closures: &[closure.clone()],
            ..Default::default()
        };
        let agc_downgraded = detect_gas_dhi_anomalies_gated(
            &raw_agc,
            None,
            None,
            &ctx_no_flat,
            &agc_survey,
            2.0,
            12,
            3,
            1,
            1,
        );
        assert_eq!(agc_downgraded.len(), 1);
        assert_eq!(
            agc_downgraded[0].1.kind,
            "AGC Amplitude Anomaly (Unverified)"
        );
        assert!(agc_downgraded[0].1.name.starts_with("AGC Amplitude Anomaly"));
        assert!(agc_downgraded[0].1.conclusion.contains("AGC equalization"));

        // Case B: Horizontal base cross-cutting dipping host strata (dip_xl = 0.45) -> KEPT as Gas Show!
        dip_xl.data.fill(0.45);
        let ctx_flat = DhiDetectContext {
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            closures: &[closure],
            ..Default::default()
        };
        let agc_flat = detect_gas_dhi_anomalies_gated(
            &raw_agc,
            None,
            None,
            &ctx_flat,
            &agc_survey,
            2.0,
            12,
            3,
            1,
            1,
        );
        assert_eq!(agc_flat.len(), 1);
        assert_eq!(agc_flat[0].1.kind, "Gas Show");
    }

    #[test]
    fn gas_chimney_and_mtc_slump_detectors_cleanly_discriminate_vertical_pipe_vs_tabular_slump() {
        let (n_il, n_xl, n_z) = (36, 36, 64);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw.set(il, xl, z, (z as f32 * 0.65).sin() * 0.85);
                    coh.set(il, xl, z, 0.90);
                }
            }
        }

        // 1. Vertical Gas Chimney pipe at IL 7..12, XL 7..12, Z 12..44 (5×5×32 -> V/H aspect ≈ 5.7)
        for il in 7..12 {
            for xl in 7..12 {
                for z in 12..44 {
                    let hash = ((il * 37 + xl * 17 + z * 29) % 19) as f32 / 19.0 - 0.5;
                    raw.set(il, xl, z, hash * 0.28); // dimmed & chaotic
                    coh.set(il, xl, z, 0.16);
                }
            }
        }

        // 2. Horizontal tabular MTC Slump at IL 18..32, XL 18..32, Z 26..31 (14×14×6 -> H/V aspect ≈ 2.63)
        //    sealed by coherent drape above (z < 26) and coherent basal glide substrate below (z > 31)!
        for il in 18..32 {
            for xl in 18..32 {
                for z in 26..=31 {
                    let hash = ((il * 53 + xl * 23 + z * 11) % 23) as f32 / 23.0 - 0.5;
                    raw.set(il, xl, z, hash * 0.70);
                    coh.set(il, xl, z, 0.18);
                }
            }
        }

        // Gas chimney detector must find ONLY the vertical pipe (and reject the horizontal MTC)!
        let chimneys = detect_gas_chimneys(&raw, None, Some(&coh), None, &[], &survey, 4, 1, 1);
        assert_eq!(
            chimneys.len(),
            1,
            "expected ONLY the vertical gas chimney (horizontal MTC rejected), got {:?}",
            chimneys.iter().map(|(_, s)| (s.focus_grid, &s.summary)).collect::<Vec<_>>()
        );
        assert_eq!(chimneys[0].1.kind, "Gas Chimney");
        assert!(chimneys[0].1.focus_grid[0] <= 13 && chimneys[0].1.focus_grid[1] <= 13);

        // Also verify coherence=None internal semblance fallback finds the vertical chimney!
        let chimneys_auto = detect_gas_chimneys(&raw, None, None, None, &[], &survey, 4, 1, 1);
        assert_eq!(
            chimneys_auto.len(),
            1,
            "expected internal semblance fallback to detect vertical gas chimney"
        );

        // MTC slump detector must find ONLY the tabular slump (and reject the vertical chimney even unexcluded)!
        let mtcs = detect_mtc_slumps(&raw, Some(&coh), None, &[], &survey, 4, 20, 20);
        assert_eq!(
            mtcs.len(),
            1,
            "expected ONLY the horizontal MTC slump (vertical chimney rejected), got {:?}",
            mtcs.iter().map(|(_, s)| (s.focus_grid, &s.summary)).collect::<Vec<_>>()
        );
        assert_eq!(mtcs[0].1.kind, "Mass Transport Complex");
        assert!(mtcs[0].1.focus_grid[0] >= 18 && mtcs[0].1.focus_grid[1] >= 18);
    }

    #[test]
    fn carbonate_mound_detector_finds_draped_reef_and_rejects_salt_dome_and_tectonic_fold() {
        let (n_il, n_xl, n_z) = (40, 40, 64);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh.data.fill(0.88);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw.set(il, xl, z, (z as f32 * 0.65).sin() * 0.50);
                }
            }
        }

        let mut h_carb = Horizon3D::new("TopCarbonate", n_il, n_xl, [0.7, 0.5, 1.0, 1.0]);
        let mut h_over = Horizon3D::new("OverlyingDrape", n_il, n_xl, [0.3, 0.8, 0.6, 1.0]);

        for il in 0..n_il {
            for xl in 0..n_xl {
                // 1. True carbonate reef mound centered at (12, 12): relief = 7 samples on TopCarbonate,
                //    attenuating upward to relief = 2 samples on OverlyingDrape (differential compaction drape!)
                let d1 = (il as f32 - 12.0).hypot(xl as f32 - 12.0);
                let mound1 = 7.0 * (-(d1 * d1) / 14.0).exp();
                let drape1 = 2.0 * (-(d1 * d1) / 16.0).exp();

                // 2. Uniform tectonic fold centered at (28, 12): equal relief (7 samples) on BOTH horizons!
                let d2 = (il as f32 - 28.0).hypot(xl as f32 - 12.0);
                let fold2 = 7.0 * (-(d2 * d2) / 14.0).exp();

                // 3. Salt-cored pillow centered at (22, 28): directly above excluded salt diapir!
                let d3 = (il as f32 - 22.0).hypot(xl as f32 - 28.0);
                let salt_dome3 = 7.0 * (-(d3 * d3) / 14.0).exp();
                let salt_drape3 = 2.0 * (-(d3 * d3) / 16.0).exp();

                let z_c = 36.0 - mound1 - fold2 - salt_dome3;
                let z_o = 18.0 - drape1 - fold2 - salt_drape3;
                h_carb.set(il, xl, z_c);
                h_over.set(il, xl, z_o);

                // Give all 3 domes chaotic mounded internal cores & bright top caps so ONLY
                // differential drape + non-salt gating separates the true carbonate mound!
                if d1 <= 4.5 || d2 <= 4.5 || d3 <= 4.5 {
                    let zt = (z_c.round() as usize).clamp(1, 36);
                    raw.set(il, xl, zt, 2.4);
                    for qz in zt..=36 {
                        coh.set(il, xl, qz, 0.28);
                    }
                }
            }
        }

        // Excluded salt diapir rooted beneath dome 3 at (22, 28)
        let mut salt_vox = Vec::new();
        for il in 19..=25 {
            for xl in 25..=31 {
                for z in 34..60 {
                    salt_vox.push([il as u32, xl as u32, z as u32]);
                }
            }
        }
        let salt_body = Geobody3D {
            id: 99,
            name: "Salt Diapir 1 Body".into(),
            color: [0.85, 0.27, 0.94, 0.9],
            visible: true,
            voxels: salt_vox.into(),
            bbox_min: [19, 25, 34],
            bbox_max: [25, 31, 59],
            centroid_grid: [22.0, 28.0, 47.0],
            peak_value: 0.9,
            mean_value: 0.85,
            snr: 4.0,
            gross_rock_volume_m3: 1e7,
            provenance: "test".into(),
        };

        let found = detect_carbonate_mounds(
            &raw,
            &[h_over, h_carb],
            Some(&coh),
            &[salt_body],
            &survey,
            4,
            1,
            1,
        );
        assert_eq!(
            found.len(),
            1,
            "expected ONLY the draped non-salt carbonate mound (tectonic fold & salt dome rejected), got {:?}",
            found.iter().map(|(_, _, s)| (s.focus_grid, &s.summary)).collect::<Vec<_>>()
        );
        let (gb, poly, st) = &found[0];
        assert_eq!(st.kind, "Carbonate Mound");
        assert!(poly.closed && poly.vertices.len() >= 6);
        assert!(!gb.voxels.is_empty());
        assert!(
            (st.focus_grid[0] as isize - 12).abs() <= 2
                && (st.focus_grid[1] as isize - 12).abs() <= 2,
            "mound centroid should be near (12, 12), got {:?}",
            st.focus_grid
        );
    }

    #[test]
    fn salt_pinch_off_severs_contiguous_crestal_chimney_and_mtc_is_bin_aspect_invariant() {
        // Part 1: Broad deep salt dome seamlessly connected to a narrow vertical crestal chimney
        // must be cleanly severed at the morphological neck into 1 deep Salt Diapir + 1 overlying Gas Chimney!
        let (n_il, n_xl, n_z) = (36, 36, 96);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh.data.fill(0.90);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw.set(il, xl, z, (z as f32 * 0.72).sin() * 0.65);
                }
            }
        }
        let cx = 18.0f32;
        let cy = 18.0f32;
        // Deep broad salt diapir bulb: radius = 6.5 cells (area ~132 cells/slice) across z = 48..88
        for il in 0..n_il {
            for xl in 0..n_xl {
                let r = (il as f32 - cx).hypot(xl as f32 - cy);
                if r <= 6.5 {
                    for z in 48..88 {
                        raw.set(il, xl, z, 0.05);
                        coh.set(il, xl, z, 0.06);
                    }
                }
                // Narrow vertical crestal chimney seamlessly touching the diapir apex at z = 48!
                // Radius = 1.6 cells (area ~9 cells/slice, diam ~85 m) across z = 14..48 (34 samples = 204 m)
                if r <= 1.6 {
                    for z in 14..48 {
                        let hash = ((il * 37 + xl * 17 + z * 29) % 19) as f32 / 19.0 - 0.5;
                        raw.set(il, xl, z, 0.05 + hash * 0.04);
                        coh.set(il, xl, z, 0.08);
                    }
                }
            }
        }

        let salts = detect_salt_diapirs(&raw, Some(&coh), None, &survey, 25, 3, 1, 1);
        assert_eq!(
            salts.len(),
            1,
            "expected exactly 1 severed deep salt diapir core, got {:?}",
            salts.iter().map(|(g, s)| (g.bbox_min, g.bbox_max, &s.summary)).collect::<Vec<_>>()
        );
        let salt_gb = &salts[0].0;
        assert!(
            salt_gb.bbox_min[2] >= 44,
            "morphological neck pinch-off must sever crestal chimney (expected salt top z >= 44, got {})",
            salt_gb.bbox_min[2]
        );
        assert!(
            salt_gb.bbox_max[2] >= 82,
            "deep rooted salt core must remain intact (expected salt base z >= 82, got {})",
            salt_gb.bbox_max[2]
        );

        // Immediately run gas chimney detector excluding the severed salt diapir core!
        let chimneys = detect_gas_chimneys(
            &raw,
            None,
            Some(&coh),
            None,
            std::slice::from_ref(salt_gb),
            &survey,
            3,
            10,
            10,
        );
        assert_eq!(
            chimneys.len(),
            1,
            "overlying severed crestal chimney must be captured by detect_gas_chimneys, got {:?}",
            chimneys.iter().map(|(g, s)| (g.bbox_min, g.bbox_max, &s.summary)).collect::<Vec<_>>()
        );
        assert_eq!(chimneys[0].1.kind, "Gas Chimney");
        assert!(
            chimneys[0].0.bbox_min[2] <= 20 && chimneys[0].0.bbox_max[2] <= salt_gb.bbox_min[2] + 2,
            "gas chimney should sit cleanly above the severed diapir core: chim {:?}..{:?}, salt top {}",
            chimneys[0].0.bbox_min,
            chimneys[0].0.bbox_max,
            salt_gb.bbox_min[2]
        );

        // Part 2: Tabular MTC slump detected identically on square 25x25 m and rectangular 150x87.5 m bins!
        let run_mtc_on_bins = |il_step_m: f32, xl_step_m: f32, z_step_ms: f32| {
            let (ni, nx, nz) = (36, 36, 64);
            let s = SurvInfo {
                name: "MtcBinTest".into(),
                inline: RangeStep::new(100, 100 + ni as i32 - 1, 1),
                crossline: RangeStep::new(200, 200 + nx as i32 - 1, 1),
                z: ZRange::new(0.0, z_step_ms, nz),
                z_domain: ZDomain::TimeMs,
                origin_xy: [0.0, 0.0],
                inline_bin_size: xl_step_m,    // xl_step_meters
                crossline_bin_size: il_step_m, // il_step_meters
                azimuth_deg: 0.0,
            };
            let mut r_b = VolumeBrick::zeros(ni, nx, nz);
            let mut c_b = VolumeBrick::zeros(ni, nx, nz);
            for il in 0..ni {
                for xl in 0..nx {
                    for z in 0..nz {
                        r_b.set(il, xl, z, (z as f32 * 0.65).sin() * 0.85);
                        c_b.set(il, xl, z, 0.90);
                    }
                }
            }
            // Same physical-aspect tabular chaotic slump lobe centered at (18, 18), thickness 5 samples
            let half_il_m = 6.0 * (s.il_step_meters() * s.xl_step_meters()).sqrt();
            let half_xl_m = half_il_m;
            let d_il = s.il_step_meters();
            let d_xl = s.xl_step_meters();
            for il in 0..ni {
                for xl in 0..nx {
                    let di_m = (il as f64 - 18.0) * d_il;
                    let dx_m = (xl as f64 - 18.0) * d_xl;
                    if (di_m / half_il_m).hypot(dx_m / half_xl_m) <= 1.0 {
                        for z in 28..=32 {
                            let hash = ((il * 53 + xl * 23 + z * 11) % 23) as f32 / 23.0 - 0.5;
                            r_b.set(il, xl, z, hash * 0.70);
                            c_b.set(il, xl, z, 0.16);
                        }
                    }
                }
            }
            detect_mtc_slumps(&r_b, Some(&c_b), None, &[], &s, 4, 20, 20)
        };

        let mtc_sq = run_mtc_on_bins(25.0, 25.0, 4.0);
        let mtc_rect = run_mtc_on_bins(150.0, 87.5, 12.0);
        assert_eq!(
            mtc_sq.len(),
            1,
            "expected 1 tabular MTC on 25x25m bins, got {:?}",
            mtc_sq.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );
        assert_eq!(
            mtc_rect.len(),
            1,
            "expected 1 tabular MTC on 150x87.5m rectangular bins, got {:?}",
            mtc_rect.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );
        assert_eq!(mtc_sq[0].1.kind, "Mass Transport Complex");
        assert_eq!(mtc_rect[0].1.kind, "Mass Transport Complex");
    }

    #[test]
    fn salt_hourglass_waist_severs_overlying_cloud_and_rejects_floating_midsection_lens() {
        let (n_il, n_xl, n_z) = (40, 40, 120);
        let survey = SurvInfo {
            name: "HourglassAndFloatingLensTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 100.0,
            crossline_bin_size: 100.0,
            azimuth_deg: 0.0,
        };
        let make_host = || {
            let mut raw = VolumeBrick::zeros(n_il, n_xl, n_z);
            let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
            coh.data.fill(0.90);
            for il in 0..n_il {
                for xl in 0..n_xl {
                    for z in 0..n_z {
                        raw.set(il, xl, z, (z as f32 * 0.65).sin() * 0.70);
                    }
                }
            }
            (raw, coh)
        };

        // Case 1: Wide overlying chaotic gas cloud (r=5.0, z=20..48) bridged across a narrow neck
        // (r=2.4, z=48..62) to a massive deep-rooted salt diapir (r=8.0, z=62..118).
        let (mut raw_hg, mut coh_hg) = make_host();
        for il in 0..n_il {
            for xl in 0..n_xl {
                let r = (il as f32 - 20.0).hypot(xl as f32 - 20.0);
                for z in 20..118 {
                    let rad = if z < 48 {
                        5.0
                    } else if z < 62 {
                        2.4
                    } else {
                        8.0
                    };
                    if r <= rad {
                        raw_hg.set(il, xl, z, 0.05);
                        coh_hg.set(il, xl, z, 0.08);
                    }
                }
            }
        }
        let salts_hg = detect_salt_diapirs(&raw_hg, Some(&coh_hg), None, &survey, 25, 3, 1, 1);
        assert_eq!(salts_hg.len(), 1, "expected 1 severed deep salt diapir");
        assert!(
            salts_hg[0].0.bbox_min[2] >= 48 && salts_hg[0].0.bbox_min[2] <= 66,
            "bimodal hourglass cut must sever overlying gas cloud at waist z~55 (got top z={})",
            salts_hg[0].0.bbox_min[2]
        );

        // Case 2: Floating thin mid-section shale/marl lens (z=42..56 = 14 samples out of 120)
        // with coherent horizontal strata underneath — must NOT be misclassified as a salt diapir!
        let (mut raw_fl, mut coh_fl) = make_host();
        for il in 0..n_il {
            for xl in 0..n_xl {
                let r = (il as f32 - 20.0).hypot(xl as f32 - 20.0);
                if r <= 6.0 {
                    for z in 42..56 {
                        raw_fl.set(il, xl, z, 0.06);
                        coh_fl.set(il, xl, z, 0.12);
                    }
                }
            }
        }
        let salts_fl = detect_salt_diapirs(&raw_fl, Some(&coh_fl), None, &survey, 25, 3, 1, 1);
        assert!(
            salts_fl.is_empty(),
            "floating mid-section stratigraphic lens must be rejected as non-salt, got {:?}",
            salts_fl.iter().map(|(_, s)| &s.summary).collect::<Vec<_>>()
        );
    }
}
