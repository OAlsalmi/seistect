use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};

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

                // Keep if it's a local maximum along either IL or XL cross-section (1-2 voxel wide ridge)
                let ridge_il = sc >= s_il_m * 0.96 && sc >= s_il_p * 0.96;
                let ridge_xl = sc >= s_xl_m * 0.96 && sc >= s_xl_p * 0.96;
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
            EvidenceItem {
                kind: "Discontinuity Ridge".into(),
                summary: format!("{} thinned voxels on '{}'", cl.voxels.len(), params.volume_label),
                metric_value: Some(cl.voxels.len() as f32),
                artifact_path: None,
            },
            EvidenceItem {
                kind: "Fault Geometry".into(),
                summary: format!("Strike {strike_az_deg:.0}° · Apparent dip {apparent_dip_deg:.0}°"),
                metric_value: Some(apparent_dip_deg),
                artifact_path: None,
            },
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
    let (n_il, n_xl) = (horizon.n_il, horizon.n_xl);
    if n_il < 5 || n_xl < 5 {
        return Vec::new();
    }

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
                let zn = horizon.z_grid[((il as isize + di) as usize) * n_xl + (xl as isize + dx) as usize];
                if zn.is_finite() && (zn - zc).abs() <= 4.0 {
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
        grv_m3: f64,
        area_km2: f64,
    }
    let mut candidates: Vec<ClosureCandidate> = Vec::new();
    let cell_area_m2 = (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64);
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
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
        let mut spilled = false;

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
                if !zn.is_finite() {
                    fault_bounded = true;
                    continue;
                }
                if (zn - cur.z).abs() > 5.0 {
                    fault_bounded = true;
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
        for &(il, xl) in &enclosed {
            owner[il * n_xl + xl] = pid as u32;
            let col_h = ((spill_z - z_smooth[il * n_xl + xl]).max(0.0) as f64) * dz_m;
            grv_m3 += col_h * cell_area_m2;
        }
        let area_km2 = (enclosed.len() as f64 * cell_area_m2) / 1e6;
        candidates.push(ClosureCandidate {
            crest: [cil, cxl, crest_z.round() as usize],
            crest_z,
            spill_z,
            spill_grid,
            cells: enclosed,
            fault_bounded,
            grv_m3,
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
        } else {
            "4-Way Dip Closure"
        };
        let conf = (0.58 + ((cand.spill_z - cand.crest_z) / 8.0).min(0.25) + (cand.area_km2 as f32 / 4.0).min(0.12))
            .clamp(0.50, 0.95);

        let st_id = start_structure_id + results.len();
        let mut st = GeologicalStructure::new(st_id, poly_name.clone(), "Closure", cand.crest);
        st.color = closure_col;
        st.status = StructureStatus::Proposed;
        st.confidence = conf;
        st.roi_min = bmin;
        st.roi_max = bmax;
        st.summary = format!(
            "{trap_type} on '{}': crest {crest_phys:.0} {unit} -> spill {spill_phys:.0} {unit} (relief {relief_phys:.1} {unit}), area {:.2} km², GRV {:.2}M m³.",
            horizon.name,
            cand.area_km2,
            cand.grv_m3 / 1e6
        );
        st.conclusion = format!(
            "Viable {trap_type} with {relief_phys:.1} {unit} vertical closure relief; inspect amplitude/DHI conformance to the {spill_phys:.0} {unit} spill contour."
        );
        st.members = vec![
            GeometryRef::Polygon(poly_name),
            GeometryRef::Horizon(horizon.name.clone()),
            GeometryRef::RoiBox {
                min: bmin,
                max: bmax,
            },
        ];
        st.evidence = vec![
            EvidenceItem {
                kind: "Vertical Relief".into(),
                summary: format!("{relief_phys:.1} {unit} ({crest_phys:.0} -> {spill_phys:.0} {unit})"),
                metric_value: Some(relief_phys),
                artifact_path: None,
            },
            EvidenceItem {
                kind: "Trap Area & GRV".into(),
                summary: format!("{:.2} km² · {:.2}M m³", cand.area_km2, cand.grv_m3 / 1e6),
                metric_value: Some(cand.area_km2 as f32),
                artifact_path: None,
            },
        ];
        st.provenance = format!("detect_horizon_closures({})", horizon.name);
        results.push((poly, st));
    }

    results
}

/// Trace and simplify the outer boundary of a 2D cell region into an ordered polygon loop.
fn trace_cell_region_outline(cells: &[(usize, usize)], n_il: usize, n_xl: usize) -> Vec<(usize, usize)> {
    let set: HashSet<(usize, usize)> = cells.iter().copied().collect();
    if set.is_empty() {
        return Vec::new();
    }
    // Collect boundary cells (those having at least one 4-neighbor outside `set`)
    let mut boundary: Vec<(usize, usize)> = cells
        .iter()
        .copied()
        .filter(|&(i, x)| {
            i == 0
                || x == 0
                || i + 1 >= n_il
                || x + 1 >= n_xl
                || !set.contains(&(i - 1, x))
                || !set.contains(&(i + 1, x))
                || !set.contains(&(i, x - 1))
                || !set.contains(&(i, x + 1))
        })
        .collect();
    if boundary.len() < 3 {
        return boundary;
    }

    // Order boundary points cleanly by polar angle around centroid & downsample to <= 28 clean vertices
    let ci = boundary.iter().map(|p| p.0 as f64).sum::<f64>() / boundary.len() as f64;
    let cx = boundary.iter().map(|p| p.1 as f64).sum::<f64>() / boundary.len() as f64;
    boundary.sort_by(|a, b| {
        let aa = (a.1 as f64 - cx).atan2(a.0 as f64 - ci);
        let ba = (b.1 as f64 - cx).atan2(b.0 as f64 - ci);
        aa.total_cmp(&ba)
    });
    if boundary.len() > 28 {
        let stride = (boundary.len() as f64 / 24.0).max(1.0);
        let mut simplified = Vec::with_capacity(28);
        let mut pos = 0.0;
        while (pos as usize) < boundary.len() {
            simplified.push(boundary[pos as usize]);
            pos += stride;
        }
        boundary = simplified;
    }
    boundary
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

    // Global RMS amplitude of raw seismic
    let mut ss = 0.0f64;
    for &v in &raw_seismic.data {
        ss += (v as f64) * (v as f64);
    }
    let rms = (ss / total as f64).sqrt().max(1e-5) as f32;

    // Build salt likelihood score in [0, 1]
    let mut score = vec![0.0f32; total];
    let has_coh = coherence.is_some_and(|c| c.data.len() == total);
    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                let amp_norm = (raw_seismic.data[id].abs() / (rms * 1.6)).clamp(0.0, 1.5);
                let transp = (1.0 - amp_norm).clamp(0.0, 1.0);
                let disorder = if let Some(coh) = coherence
                    && has_coh
                {
                    (1.0 - coh.data[id].clamp(0.0, 1.0)).clamp(0.0, 1.0)
                } else {
                    // Estimate local lateral trace dissimilarity directly from raw seismic
                    let c_val = raw_seismic.data[id];
                    let mut diff = 0.0f32;
                    let mut nb = 0.0f32;
                    for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ni = il as isize + di;
                        let nx = xl as isize + dx;
                        if ni >= 0 && ni < n_il as isize && nx >= 0 && nx < n_xl as isize {
                            diff += (c_val - raw_seismic.data[idx3(ni as usize, nx as usize, z)]).abs();
                            nb += 1.0;
                        }
                    }
                    if nb > 0.0 {
                        (diff / (nb * rms * 1.4)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                };
                score[id] = 0.62 * disorder + 0.38 * transp;
            }
        }
    }

    // Smooth vertically (±3 samples) + laterally (±1) so tall chaotic diapir cores stand out cleanly
    let mut smooth = vec![0.0f32; total];
    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let z0 = z.saturating_sub(3);
                let z1 = (z + 3).min(n_z - 1);
                let mut s = 0.0f32;
                let mut c = 0.0f32;
                for nz in z0..=z1 {
                    s += score[idx3(il, xl, nz)];
                    c += 1.0;
                }
                smooth[idx3(il, xl, z)] = s / c;
            }
        }
    }

    let mean = smooth.iter().map(|&v| v as f64).sum::<f64>() as f32 / total as f32;
    let var = smooth
        .iter()
        .map(|&v| ((v - mean) as f64).powi(2))
        .sum::<f64>()
        / total as f64;
    let std = var.max(1e-10).sqrt() as f32;
    let thresh = (mean + 1.15 * std).clamp(0.52, 0.88);

    // Background dip magnitude for flanking pull-up comparison
    let has_dip = dip_mag.is_some_and(|d| d.data.len() == total);
    let bg_dip = if let Some(dm) = dip_mag
        && has_dip
    {
        (dm.data.iter().map(|&v| v.abs() as f64).sum::<f64>() / total as f64).max(1e-4) as f32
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
    let mut raw_bodies: Vec<(Geobody3D, f32)> = Vec::new();
    let min_vox = min_voxels.max(24);
    let salt_col = default_color_for_structure_kind("Salt Diapir");

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let id = idx3(il, xl, z);
                if visited[id] || smooth[id] < thresh {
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
                let mut peak = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let v = smooth[idx3(ci, cx, cz)];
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
                            if !visited[nid] && smooth[nid] >= thresh {
                                visited[nid] = true;
                                queue.push_back((ni as usize, nx as usize, nz as usize));
                            }
                        }
                    }
                }

                let z_span = bmax[2] - bmin[2] + 1;
                if voxels.len() >= min_vox && z_span >= 5 {
                    let cnt = voxels.len() as f64;
                    // Measure flanking dip pull-up ratio in exterior 2-voxel halo
                    let mut halo_dip = 0.0f64;
                    let mut halo_cnt = 0usize;
                    if let Some(dm) = dip_mag
                        && has_dip
                    {
                        let hi0 = bmin[0].saturating_sub(2);
                        let hi1 = (bmax[0] + 2).min(n_il - 1);
                        let hx0 = bmin[1].saturating_sub(2);
                        let hx1 = (bmax[1] + 2).min(n_xl - 1);
                        for hi in hi0..=hi1 {
                            for hx in hx0..=hx1 {
                                if hi >= bmin[0] && hi <= bmax[0] && hx >= bmin[1] && hx <= bmax[1] {
                                    continue;
                                }
                                for hz in bmin[2]..=bmax[2] {
                                    halo_dip += dm.data[idx3(hi, hx, hz)].abs() as f64;
                                    halo_cnt += 1;
                                }
                            }
                        }
                    }
                    let flank_ratio = if halo_cnt > 0 {
                        ((halo_dip / halo_cnt as f64) as f32) / bg_dip
                    } else {
                        1.0
                    };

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
                        voxels,
                        provenance: "detect_salt_diapirs".into(),
                    };
                    raw_bodies.push((body, flank_ratio));
                }
            }
        }
    }

    raw_bodies.sort_by(|a, b| b.0.voxels.len().cmp(&a.0.voxels.len()));
    raw_bodies.truncate(max_bodies.max(1));

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::new();
    for (idx, (mut body, flank_ratio)) in raw_bodies.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("Salt Diapir {}", idx + 1);
        body.id = gb_id;
        body.name = format!("{name} Body");

        let z0_phys = survey.z.value_at(body.bbox_min[2]);
        let z1_phys = survey.z.value_at(body.bbox_max[2]);
        let conf = (0.48 + (body.mean_value - 0.5).clamp(0.0, 0.4) * 0.7 + ((flank_ratio - 1.0).clamp(0.0, 1.0) * 0.18))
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
            "Chaotic/transparent diapiric core ({} voxels, GRV {:.2}M m³) spanning Z [{z0_phys:.0}–{z1_phys:.0} {unit}], salt score {:.2}, flanking dip ratio {:.2}x.",
            body.voxels.len(),
            body.gross_rock_volume_m3 / 1e6,
            body.mean_value,
            flank_ratio
        );
        st.conclusion = if flank_ratio > 1.15 {
            format!("Confirmed-style diapiric salt intrusion with {:.2}x flanking dip pull-up — evaluate flank pinch-outs and crestal gas traps.", flank_ratio)
        } else {
            "Chaotic low-coherence body consistent with diapiric salt or mobile shale; verify flanking reflector truncation in 2D sections.".into()
        };
        st.members = vec![
            GeometryRef::Geobody(body.name.clone()),
            GeometryRef::RoiBox {
                min: body.bbox_min,
                max: body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem {
                kind: "Chaotic Core Score".into(),
                summary: format!("Mean salt likelihood {:.2} ({} voxels)", body.mean_value, body.voxels.len()),
                metric_value: Some(body.mean_value),
                artifact_path: None,
            },
            EvidenceItem {
                kind: "Flanking Dip Pull-Up".into(),
                summary: format!("Exterior halo dip ratio {:.2}x background", flank_ratio),
                metric_value: Some(flank_ratio),
                artifact_path: None,
            },
        ];
        st.provenance = "detect_salt_diapirs".into();
        results.push((body, st));
    }
    results
}

/// Multi-DHI seismic-only **Gas Show / Bright Spot** detector combining:
/// 1. High amplitude / envelope SNR,
/// 2. Soft-kick / negative polarity reversal fraction,
/// 3. Low-frequency shadow beneath the anomaly, and
/// 4. Basal flat-spot horizontality.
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

    // Build magnitude field (envelope if supplied, else |raw_seismic|)
    let mag: Vec<f32> = if let Some(env) = envelope
        && has_env
    {
        env.data.clone()
    } else {
        raw_seismic.data.iter().map(|v| v.abs()).collect()
    };

    let mean = (mag.iter().map(|&v| v as f64).sum::<f64>() / total as f64) as f32;
    let var = mag
        .iter()
        .map(|&v| ((v - mean) as f64).powi(2))
        .sum::<f64>()
        / total as f64;
    let std = var.max(1e-10).sqrt() as f32;
    let thresh = mean + sigma_threshold.max(1.2) * std;

    let mut visited = vec![false; total];
    let mut queue = VecDeque::new();
    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 = (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;
    let gas_col = default_color_for_structure_kind("Gas Show");
    let min_vox = min_voxels.max(10);

    struct GasCandidate {
        body: Geobody3D,
        neg_frac: f32,
        freq_drop_ratio: f32,
        flatness: f32,
        dhi_score: f32,
    }
    let mut cands: Vec<GasCandidate> = Vec::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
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

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let cid = idx3(ci, cx, cz);
                    let m = mag[cid];
                    if raw_seismic.data[cid] < -thresh * 0.5 {
                        neg_cnt += 1;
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
                            && nz >= 0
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
                let cnt = voxels.len() as f64;
                let neg_frac = neg_cnt as f32 / voxels.len() as f32;

                // Evaluate low-frequency shadow below vs above body footprint
                let mut f_above = 0.0f64;
                let mut c_above = 0usize;
                let mut f_below = 0.0f64;
                let mut c_below = 0usize;
                let z_above0 = bmin[2].saturating_sub(8);
                let z_above1 = bmin[2].saturating_sub(1);
                let z_below0 = (bmax[2] + 1).min(n_z - 1);
                let z_below1 = (bmax[2] + 8).min(n_z - 1);

                for ti in bmin[0]..=bmax[0] {
                    for tx in bmin[1]..=bmax[1] {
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
                            // Proxy local dominant frequency via zero-crossing rate along Z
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
                }
                let mean_fa = if c_above > 0 { f_above / c_above as f64 } else { 1.0 }.max(1e-4);
                let mean_fb = if c_below > 0 { f_below / c_below as f64 } else { mean_fa };
                let freq_drop_ratio = (1.0 - (mean_fb / mean_fa)).clamp(-0.5, 1.0) as f32;

                // Evaluate basal flat-spot horizontality (low Z-variance of bottom-most voxels per column)
                let mut base_zs: Vec<f32> = Vec::new();
                let mut col_max_z = std::collections::HashMap::<(u32, u32), u32>::new();
                for &[vi, vx, vz] in &voxels {
                    col_max_z
                        .entry((vi, vx))
                        .and_modify(|cur| *cur = (*cur).max(vz))
                        .or_insert(vz);
                }
                for &bz in col_max_z.values() {
                    base_zs.push(bz as f32);
                }
                let b_mean = base_zs.iter().sum::<f32>() / base_zs.len().max(1) as f32;
                let b_std = (base_zs.iter().map(|z| (z - b_mean).powi(2)).sum::<f32>()
                    / base_zs.len().max(1) as f32)
                    .sqrt();
                let flatness = (1.0 / (1.0 + b_std * 0.85)).clamp(0.0, 1.0);

                let snr = (sum_m as f32 / cnt as f32) / mean.max(1e-5);
                let dhi_score = (0.40 * ((snr - 1.5) / 4.0).clamp(0.0, 1.0)
                    + 0.25 * neg_frac.clamp(0.0, 1.0)
                    + 0.20 * freq_drop_ratio.max(0.0)
                    + 0.15 * flatness)
                    .clamp(0.35, 0.96);

                let body = Geobody3D {
                    id: 0,
                    name: String::new(),
                    color: gas_col,
                    visible: true,
                    gross_rock_volume_m3: cnt * voxel_vol_m3,
                    centroid_grid: [(sum_i / cnt) as f32, (sum_x / cnt) as f32, (sum_z / cnt) as f32],
                    bbox_min: bmin,
                    bbox_max: bmax,
                    peak_value: peak,
                    mean_value: (sum_m / cnt) as f32,
                    snr,
                    voxels,
                    provenance: "detect_gas_dhi_anomalies".into(),
                };
                cands.push(GasCandidate {
                    body,
                    neg_frac,
                    freq_drop_ratio,
                    flatness,
                    dhi_score,
                });
            }
        }
    }

    cands.sort_by(|a, b| {
        let sa = a.dhi_score * (a.body.voxels.len() as f32).sqrt();
        let sb = b.dhi_score * (b.body.voxels.len() as f32).sqrt();
        sb.total_cmp(&sa)
    });
    cands.truncate(max_bodies.max(1));

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::new();
    for (idx, mut c) in cands.into_iter().enumerate() {
        let gb_id = start_geobody_id + idx;
        let st_id = start_structure_id + idx;
        let name = format!("Gas DHI {}", idx + 1);
        c.body.id = gb_id;
        c.body.name = format!("{name} Body");

        let z0_phys = survey.z.value_at(c.body.bbox_min[2]);
        let z1_phys = survey.z.value_at(c.body.bbox_max[2]);
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Gas Show",
            [
                c.body.centroid_grid[0].round() as usize,
                c.body.centroid_grid[1].round() as usize,
                c.body.centroid_grid[2].round() as usize,
            ],
        );
        st.color = gas_col;
        st.status = StructureStatus::Proposed;
        st.confidence = c.dhi_score;
        st.roi_min = c.body.bbox_min;
        st.roi_max = c.body.bbox_max;
        st.summary = format!(
            "High-amplitude DHI bright spot (SNR {:.1}x, {} voxels) at Z [{z0_phys:.0}–{z1_phys:.0} {unit}]: neg-polarity {:.0}%, freq-shadow {:+.0}%, basal flatness {:.0}%.",
            c.body.snr,
            c.body.voxels.len(),
            c.neg_frac * 100.0,
            c.freq_drop_ratio * 100.0,
            c.flatness * 100.0
        );
        st.conclusion = if c.neg_frac >= 0.35 && c.freq_drop_ratio > 0.08 {
            "Strong multi-indicator gas DHI (bright soft-kick + low-frequency attenuation shadow below); check structural closure conformance.".into()
        } else if c.flatness >= 0.65 {
            "Bright horizontal anomaly with flat-spot geometry — strong candidate hydrocarbon/water contact; verify AVO polarity.".into()
        } else {
            "Amplitude bright spot anomaly — distinguish gas charge from coal/carbonate tuning via spectral decomposition.".into()
        };
        st.members = vec![
            GeometryRef::Geobody(c.body.name.clone()),
            GeometryRef::RoiBox {
                min: c.body.bbox_min,
                max: c.body.bbox_max,
            },
        ];
        st.evidence = vec![
            EvidenceItem {
                kind: "Bright Spot SNR".into(),
                summary: format!("{:.2}x background ({} voxels)", c.body.snr, c.body.voxels.len()),
                metric_value: Some(c.body.snr),
                artifact_path: None,
            },
            EvidenceItem {
                kind: "DHI Indicators".into(),
                summary: format!(
                    "Soft-kick {:.0}% · Low-freq shadow {:+.0}% · Flatness {:.0}%",
                    c.neg_frac * 100.0,
                    c.freq_drop_ratio * 100.0,
                    c.flatness * 100.0
                ),
                metric_value: Some(c.dhi_score),
                artifact_path: None,
            },
        ];
        st.provenance = "detect_gas_dhi_anomalies".into();
        results.push((c.body, st));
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
}
