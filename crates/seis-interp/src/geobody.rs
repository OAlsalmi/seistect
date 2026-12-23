use std::collections::VecDeque;

use seis_core::{SliceAxis, SurvInfo, VolumeBrick, VoxelRuns, ZDomain};
use serde::{Deserialize, Serialize};

/// 3D connected-component voxel geobody (channel, bright spot, gas chimney, salt body)
/// with exact bounding box, gross rock volume, and SNR diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Geobody3D {
    pub id: usize,
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    /// RLE-compressed, Copy-on-Write discrete voxel coordinates `[il, xl, z]`.
    pub voxels: VoxelRuns,
    pub bbox_min: [usize; 3],
    pub bbox_max: [usize; 3],
    pub centroid_grid: [f32; 3],
    pub peak_value: f32,
    pub mean_value: f32,
    pub snr: f32,
    pub gross_rock_volume_m3: f64,
    pub provenance: String,
}

impl Geobody3D {
    pub fn voxel_count(&self) -> usize {
        self.voxels.len()
    }

    /// Return `(u, v)` slice-plane cell coordinates where this 3D geobody intersects a 2D slice
    /// (`Inline` -> `(xl, z)`, `Crossline` -> `(il, z)`, `ZSlice` -> `(il, xl)`), within `±half_thickness`.
    ///
    /// Operates directly on RLE vertical runs for O(runs) Z-slice checks and minimal allocations.
    pub fn slice_footprint_cells(
        &self,
        axis: SliceAxis,
        slice_idx: usize,
        half_thickness: usize,
    ) -> Vec<[usize; 2]> {
        let mut cells: Vec<[usize; 2]> = Vec::new();
        for r in self.voxels.runs() {
            match axis {
                SliceAxis::Inline => {
                    if (r.il as usize).abs_diff(slice_idx) <= half_thickness {
                        let u = r.xl as usize;
                        for z in r.z_start..r.z_end() {
                            cells.push([u, z as usize]);
                        }
                    }
                }
                SliceAxis::Crossline => {
                    if (r.xl as usize).abs_diff(slice_idx) <= half_thickness {
                        let u = r.il as usize;
                        for z in r.z_start..r.z_end() {
                            cells.push([u, z as usize]);
                        }
                    }
                }
                SliceAxis::ZSlice => {
                    let z_lo = slice_idx.saturating_sub(half_thickness) as u32;
                    let z_hi = slice_idx.saturating_add(half_thickness) as u32;
                    if r.z_start <= z_hi && r.z_end() > z_lo {
                        cells.push([r.il as usize, r.xl as usize]);
                    }
                }
            }
        }
        cells.sort_unstable();
        cells.dedup();
        cells
    }
}

/// Extract ranked 3D 6-connected voxel geobodies from any 3D seismic/attribute brick.
///
/// - When `use_abs == true`, voxels with `|value| >= threshold` are included (ideal for raw amplitude bright spots).
/// - When `use_abs == false`, voxels with `value >= threshold` are included (ideal for Envelope, Sweetness, or Fault Prob).
pub fn extract_geobodies(
    brick: &VolumeBrick,
    survey: &SurvInfo,
    threshold: f32,
    use_abs: bool,
    min_voxels: usize,
    max_bodies: usize,
    provenance: impl Into<String>,
) -> Vec<Geobody3D> {
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;
    let total = brick.layout.len();
    if total == 0 || max_bodies == 0 {
        return Vec::new();
    }

    // Background RMS for SNR calculation
    let mut bg_ss = 0.0f64;
    let mut bg_cnt = 0usize;
    let stride = (total / 100_000).max(1);
    for i in (0..total).step_by(stride) {
        let v = brick.data[i];
        if v.is_finite() {
            bg_ss += (v as f64) * (v as f64);
            bg_cnt += 1;
        }
    }
    let bg_rms = if bg_cnt > 0 {
        (bg_ss / bg_cnt as f64).sqrt() as f32
    } else {
        1e-5
    }
    .max(1e-5);

    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => (survey.z.step as f64) * 0.3048,
        // Nominal 2000 m/s average velocity -> 1 m per ms of two-way time
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 =
        (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;

    let mut visited = vec![false; total];
    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
    let mut bodies: Vec<Geobody3D> = Vec::new();
    let prov_str = provenance.into();

    let palette: [[f32; 4]; 6] = [
        [1.0, 0.42, 0.20, 0.90],
        [0.18, 0.86, 0.72, 0.90],
        [0.98, 0.78, 0.16, 0.90],
        [0.72, 0.46, 1.0, 0.90],
        [0.96, 0.30, 0.62, 0.90],
        [0.32, 0.78, 1.0, 0.90],
    ];

    let passes = |v: f32| -> bool {
        if !v.is_finite() {
            return false;
        }
        if use_abs {
            v.abs() >= threshold
        } else {
            v >= threshold
        }
    };

    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let idx = brick.layout.offset(il, xl, z);
                if visited[idx] || !passes(brick.data[idx]) {
                    continue;
                }
                visited[idx] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sum_il = 0.0f64;
                let mut sum_xl = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_val = 0.0f64;
                let mut peak = 0.0f32;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let v = brick.get(ci, cx, cz);
                    let score = if use_abs { v.abs() } else { v };
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sum_il += ci as f64;
                    sum_xl += cx as f64;
                    sum_z += cz as f64;
                    sum_val += score as f64;
                    if score > peak {
                        peak = score;
                    }

                    // 6-connected neighbors
                    let neighbors = [
                        (ci.checked_sub(1), Some(cx), Some(cz)),
                        ((ci + 1 < n_il).then_some(ci + 1), Some(cx), Some(cz)),
                        (Some(ci), cx.checked_sub(1), Some(cz)),
                        (Some(ci), (cx + 1 < n_xl).then_some(cx + 1), Some(cz)),
                        (Some(ci), Some(cx), cz.checked_sub(1)),
                        (Some(ci), Some(cx), (cz + 1 < n_z).then_some(cz + 1)),
                    ];
                    for (ni, nx, nz) in neighbors {
                        if let (Some(ni), Some(nx), Some(nz)) = (ni, nx, nz) {
                            let nidx = brick.layout.offset(ni, nx, nz);
                            if !visited[nidx] && passes(brick.data[nidx]) {
                                visited[nidx] = true;
                                queue.push_back((ni, nx, nz));
                            }
                        }
                    }
                }

                if voxels.len() >= min_voxels.max(1) {
                    let cnt = voxels.len() as f64;
                    let mean_val = (sum_val / cnt) as f32;
                    let id = bodies.len();
                    bodies.push(Geobody3D {
                        id,
                        name: format!("Geobody-{}", id + 1),
                        color: palette[id % palette.len()],
                        visible: true,
                        gross_rock_volume_m3: cnt * voxel_vol_m3,
                        centroid_grid: [
                            (sum_il / cnt) as f32,
                            (sum_xl / cnt) as f32,
                            (sum_z / cnt) as f32,
                        ],
                        bbox_min: bmin,
                        bbox_max: bmax,
                        peak_value: peak,
                        mean_value: mean_val,
                        snr: mean_val / bg_rms,
                        voxels: voxels.into(),
                        provenance: prov_str.clone(),
                    });
                }
            }
        }
    }

    // Rank by voxel volume descending, then peak amplitude
    bodies.sort_by(|a, b| {
        b.voxels
            .len()
            .cmp(&a.voxels.len())
            .then_with(|| b.peak_value.total_cmp(&a.peak_value))
    });
    bodies.truncate(max_bodies);
    for (i, b) in bodies.iter_mut().enumerate() {
        b.id = i;
        b.name = format!("Geobody-{} ({} vox)", i + 1, b.voxels.len());
        b.color = palette[i % palette.len()];
    }
    bodies
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZRange};

    #[test]
    fn geobody_extractor_isolates_two_anomalies_and_computes_grv() {
        let survey = SurvInfo {
            name: "Test".into(),
            inline: RangeStep::new(1, 16, 1),
            crossline: RangeStep::new(1, 16, 1),
            z: ZRange::new(1000.0, 4.0, 24),
            z_domain: ZDomain::DepthMeters,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = VolumeBrick::zeros(16, 16, 24);
        // Body A: 3x3x3 = 27 voxels
        for il in 2..5 {
            for xl in 2..5 {
                for z in 4..7 {
                    brick.set(il, xl, z, 5.0);
                }
            }
        }
        // Body B: 2x2x2 = 8 voxels
        for il in 10..12 {
            for xl in 10..12 {
                for z in 14..16 {
                    brick.set(il, xl, z, -4.5);
                }
            }
        }
        let bodies = extract_geobodies(&brick, &survey, 3.0, true, 5, 10, "bright_spot_scan");
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0].voxel_count(), 27);
        assert_eq!(bodies[1].voxel_count(), 8);
        // Each voxel is 25 * 25 * 4 = 2500 m^3 -> 27 * 2500 = 67500 m^3
        assert!((bodies[0].gross_rock_volume_m3 - 67_500.0).abs() < 1e-3);
        assert!(bodies[0].snr > 3.0);
    }
}
