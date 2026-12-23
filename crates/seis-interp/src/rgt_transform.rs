//! Universal **Flattened (Wheeler / RGT) ↔ Original Structural Space** coordinate warp engine.
//!
//! Works seamlessly with all three SeisTect flattening engines:
//! - Single-horizon RGT (`seis.rgt.build_horizon_rgt` — physical Z units),
//! - Multi-horizon global RGT (`seis.rgt.multi_horizon_rgt` — sample-index units `[0..n_z-1]`), and
//! - Hale / Wu (2022) 3D dip-based flattening (`rgt_brick` + optional direct inverse `x1_brick`).
//!
//! Streams out-of-core via [`VolumeStore`] brick columns so warping horizons, faults, geobodies,
//! polygons, point sets, and structures on multi-GB surveys stays fast with bounded memory.

use std::collections::{HashMap, HashSet};

use seis_core::{SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain};
use seis_io::VolumeStore;
use serde::{Deserialize, Serialize};

use crate::fault::FaultSurface;
use crate::geobody::Geobody3D;
use crate::horizon::{Horizon3D, SeedPoint};
use crate::pointset::PointSet3D;
use crate::polygon::Polygon3D;
use crate::structure::{GeologicalStructure, GeometryRef};

/// Direction of vertical RGT domain transformation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransformDirection {
    /// Restore objects interpreted in Flattened (Wheeler/Stratal) space back into Original structural space.
    #[default]
    FlattenedToOriginal,
    /// Warp objects interpreted in Original structural space forward into Flattened (Wheeler/Stratal) space.
    OriginalToFlattened,
}

impl TransformDirection {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FlattenedToOriginal => "flattened_to_original",
            Self::OriginalToFlattened => "original_to_flattened",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FlattenedToOriginal => "Flattened → Original",
            Self::OriginalToFlattened => "Original → Flattened",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "original_to_flattened" | "to_flattened" | "flatten" | "forward" => {
                Self::OriginalToFlattened
            }
            _ => Self::FlattenedToOriginal,
        }
    }
}

/// Interpretation of scalar values stored inside an RGT volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RgtUnitsMode {
    #[default]
    Auto,
    /// Values directly represent flattened sample index `u ∈ [0, n_z - 1]`.
    SampleIndex,
    /// Values represent physical Z (`ms`, `m`, or `ft`): `u = (rgt - z.start) / z.step`.
    PhysicalZ,
}

impl RgtUnitsMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "sample_index" | "samples" | "index" => Self::SampleIndex,
            "physical_z" | "physical" | "ms" | "meters" => Self::PhysicalZ,
            _ => Self::Auto,
        }
    }
}

/// Robustly detect whether an RGT volume stores physical Z coordinates (`ms`/`m`/`ft`)
/// or direct flattened sample indices (`0..n_z-1`).
pub fn detect_rgt_is_physical(
    min_val: f32,
    max_val: f32,
    survey: &SurvInfo,
    mode: RgtUnitsMode,
) -> bool {
    match mode {
        RgtUnitsMode::SampleIndex => false,
        RgtUnitsMode::PhysicalZ => true,
        RgtUnitsMode::Auto => {
            let n_z = survey.n_z().max(2) as f32;
            let span = (max_val - min_val).abs();
            // Case 1: values clearly exceed sample-index range [0..n_z-1]
            if max_val > n_z * 1.15 {
                return true;
            }
            // Case 2: physical span exceeds sample span (e.g. dt = 4 ms)
            if survey.z.step.abs() > 1.25 && span > (n_z - 1.0) * 1.25 {
                return true;
            }
            // Case 3: non-zero survey origin (e.g. z_start = 1000 m, step = 1.0 m)
            if survey.z.start.abs() > 25.0
                && (min_val - survey.z.start).abs() < survey.z.start.abs() * 0.45
            {
                return true;
            }
            false
        }
    }
}

/// Summary metrics for a transformed interpretation object.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObjectTransformStats {
    pub name: String,
    pub kind: String,
    pub points_transformed: usize,
    pub mean_shift_samples: f32,
    pub max_abs_shift_samples: f32,
}

/// Convert a scalar RGT value into flattened sample-index coordinates `u ∈ [0, n_z-1]`.
#[inline]
pub fn rgt_value_to_flat_index(rgt_val: f32, survey: &SurvInfo, rgt_is_physical: bool) -> f32 {
    if rgt_is_physical {
        let step = if survey.z.step.abs() > 1e-9 {
            survey.z.step
        } else {
            1.0
        };
        (rgt_val - survey.z.start) / step
    } else {
        rgt_val
    }
}

/// Map a single vertical sample `z_in` along one monotonic RGT trace (`rgt_trc[z_orig] = tau`).
///
/// - [`TransformDirection::OriginalToFlattened`]: linearly evaluates `u = rgt_to_idx(rgt_trc[z_orig])`.
/// - [`TransformDirection::FlattenedToOriginal`]: solves `rgt_to_idx(rgt_trc[z_orig]) = z_flat`
///   via O(log n_z) binary search + sub-sample linear interpolation.
pub fn map_z_on_rgt_trace(
    rgt_trc: &[f32],
    z_in: f32,
    survey: &SurvInfo,
    rgt_is_physical: bool,
    dir: TransformDirection,
) -> Option<f32> {
    let n_z = rgt_trc.len();
    if n_z < 2 || !z_in.is_finite() {
        return None;
    }
    let max_z = (n_z - 1) as f32;
    match dir {
        TransformDirection::OriginalToFlattened => {
            let zc = z_in.clamp(0.0, max_z);
            let i0 = (zc.floor() as usize).min(n_z - 1);
            let i1 = (i0 + 1).min(n_z - 1);
            let f = (zc - i0 as f32).clamp(0.0, 1.0);
            let r0 = rgt_trc[i0];
            let r1 = rgt_trc[i1];
            if !r0.is_finite() || !r1.is_finite() {
                return None;
            }
            let r = r0 * (1.0 - f) + r1 * f;
            Some(rgt_value_to_flat_index(r, survey, rgt_is_physical).clamp(0.0, max_z))
        }
        TransformDirection::FlattenedToOriginal => {
            let target_rgt = if rgt_is_physical {
                survey.z.start + z_in * survey.z.step
            } else {
                z_in
            };
            // Determine direction (normally monotonically increasing with depth)
            let first = rgt_trc[0];
            let last = rgt_trc[n_z - 1];
            if !first.is_finite() || !last.is_finite() {
                return None;
            }
            let increasing = last >= first;
            if increasing {
                if target_rgt <= first {
                    return Some(0.0);
                }
                if target_rgt >= last {
                    return Some(max_z);
                }
                // Binary search for greatest index `lo` with rgt_trc[lo] <= target_rgt
                let mut lo = 0usize;
                let mut hi = n_z - 1;
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if rgt_trc[mid] <= target_rgt {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let r0 = rgt_trc[lo];
                let r1 = rgt_trc[hi];
                let denom = r1 - r0;
                let f = if denom.abs() > 1e-6 {
                    ((target_rgt - r0) / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                Some((lo as f32 + f).clamp(0.0, max_z))
            } else {
                // Handle decreasing RGT cleanly as well
                if target_rgt >= first {
                    return Some(0.0);
                }
                if target_rgt <= last {
                    return Some(max_z);
                }
                let mut lo = 0usize;
                let mut hi = n_z - 1;
                while lo + 1 < hi {
                    let mid = (lo + hi) / 2;
                    if rgt_trc[mid] >= target_rgt {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let r0 = rgt_trc[lo];
                let r1 = rgt_trc[hi];
                let denom = r1 - r0;
                let f = if denom.abs() > 1e-6 {
                    ((target_rgt - r0) / denom).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                Some((lo as f32 + f).clamp(0.0, max_z))
            }
        }
    }
}

/// Trace-cached coordinate mapper supporting streaming [`VolumeStore`] RGT volumes and optional
/// direct inverse `x1` lookup tables (`z_orig(il, xl, z_flat)` from Hale/Wu 2022).
pub struct RgtTransformMapper<'a> {
    rgt_store: &'a dyn VolumeStore,
    x1_brick: Option<&'a VolumeBrick>,
    survey: SurvInfo,
    rgt_is_physical: bool,
    trace_cache: HashMap<(usize, usize), Vec<f32>>,
}

impl<'a> RgtTransformMapper<'a> {
    pub fn new(
        rgt_store: &'a dyn VolumeStore,
        x1_brick: Option<&'a VolumeBrick>,
        units: RgtUnitsMode,
    ) -> Self {
        let survey = rgt_store.survey().clone();
        let stats = rgt_store.stats();
        let rgt_is_physical = detect_rgt_is_physical(stats.min, stats.max, &survey, units);
        Self {
            rgt_store,
            x1_brick,
            survey,
            rgt_is_physical,
            trace_cache: HashMap::new(),
        }
    }

    pub fn rgt_is_physical(&self) -> bool {
        self.rgt_is_physical
    }

    pub fn survey(&self) -> &SurvInfo {
        &self.survey
    }

    fn get_trace(&mut self, il: usize, xl: usize) -> &[f32] {
        let il = il.min(self.survey.n_il().saturating_sub(1));
        let xl = xl.min(self.survey.n_xl().saturating_sub(1));
        let n_z = self.survey.n_z();
        self.trace_cache.entry((il, xl)).or_insert_with(|| {
            let brick = self.rgt_store.read_brick(TrcKeyZSampling {
                il_start: il,
                il_end: il + 1,
                xl_start: xl,
                xl_end: xl + 1,
                z_start: 0,
                z_end: n_z,
            });
            brick.trace(0, 0).to_vec()
        })
    }

    /// Bilinearly warp a fractional 3D coordinate `(il_f, xl_f, z_in)` between Flattened & Original space.
    pub fn map_z(&mut self, il_f: f32, xl_f: f32, z_in: f32, dir: TransformDirection) -> Option<f32> {
        let n_il = self.survey.n_il();
        let n_xl = self.survey.n_xl();
        let n_z = self.survey.n_z();
        if n_il == 0 || n_xl == 0 || n_z < 2 || !z_in.is_finite() {
            return None;
        }
        let max_z = (n_z - 1) as f32;
        let fi = il_f.clamp(0.0, (n_il - 1) as f32);
        let fx = xl_f.clamp(0.0, (n_xl - 1) as f32);
        let i0 = (fi.floor() as usize).min(n_il - 1);
        let i1 = (i0 + 1).min(n_il - 1);
        let x0 = (fx.floor() as usize).min(n_xl - 1);
        let x1 = (x0 + 1).min(n_xl - 1);
        let wi = (fi - i0 as f32).clamp(0.0, 1.0);
        let wx = (fx - x0 as f32).clamp(0.0, 1.0);

        // Fast direct inverse lookup if Hale/Wu 2022 `x1_brick` is supplied
        if dir == TransformDirection::FlattenedToOriginal
            && let Some(x1b) = self.x1_brick
            && x1b.layout.n_il == n_il
            && x1b.layout.n_xl == n_xl
            && x1b.layout.n_z == n_z
        {
            let sample_x1 = |ii: usize, xx: usize| -> f32 {
                let trc = x1b.trace(ii, xx);
                let zc = z_in.clamp(0.0, max_z);
                let z0 = (zc.floor() as usize).min(n_z - 1);
                let z1 = (z0 + 1).min(n_z - 1);
                let f = (zc - z0 as f32).clamp(0.0, 1.0);
                trc[z0] * (1.0 - f) + trc[z1] * f
            };
            let v00 = sample_x1(i0, x0);
            let v10 = sample_x1(i1, x0);
            let v01 = sample_x1(i0, x1);
            let v11 = sample_x1(i1, x1);
            let out = (1.0 - wi) * (1.0 - wx) * v00
                + wi * (1.0 - wx) * v10
                + (1.0 - wi) * wx * v01
                + wi * wx * v11;
            return out.is_finite().then_some(out.clamp(0.0, max_z));
        }

        let survey = self.survey.clone();
        let is_phys = self.rgt_is_physical;
        let corners = [
            (i0, x0, (1.0 - wi) * (1.0 - wx)),
            (i1, x0, wi * (1.0 - wx)),
            (i0, x1, (1.0 - wi) * wx),
            (i1, x1, wi * wx),
        ];
        let mut sum = 0.0f32;
        let mut wsum = 0.0f32;
        for (ci, cx, w) in corners {
            if w <= 1e-6 {
                continue;
            }
            let trc = self.get_trace(ci, cx);
            if let Some(zv) = map_z_on_rgt_trace(trc, z_in, &survey, is_phys, dir) {
                sum += zv * w;
                wsum += w;
            }
        }
        (wsum > 1e-6).then_some((sum / wsum).clamp(0.0, max_z))
    }
}

/// Transform a [`Horizon3D`] (picks + seeds + draped amplitude) between Flattened & Original space
/// using out-of-core brick-column streaming over `rgt_store`.
pub fn transform_horizon_rgt(
    hor: &Horizon3D,
    rgt_store: &dyn VolumeStore,
    target_seismic: Option<&dyn VolumeStore>,
    dir: TransformDirection,
    units: RgtUnitsMode,
    brick_dim: usize,
) -> (Horizon3D, ObjectTransformStats) {
    let survey = rgt_store.survey().clone();
    let stats = rgt_store.stats();
    let rgt_is_physical = detect_rgt_is_physical(stats.min, stats.max, &survey, units);
    let n_il = hor.n_il.min(survey.n_il());
    let n_xl = hor.n_xl.min(survey.n_xl());
    let n_z = survey.n_z();
    let bdim = brick_dim.clamp(16, 128);

    let mut out = hor.clone();
    let mut sum_shift = 0.0f64;
    let mut max_abs_shift = 0.0f32;
    let mut cnt = 0usize;

    let mut amp_grid = target_seismic.map(|_| vec![f32::NAN; out.n_il * out.n_xl]);

    for il0 in (0..n_il).step_by(bdim) {
        let il1 = (il0 + bdim).min(n_il);
        for xl0 in (0..n_xl).step_by(bdim) {
            let xl1 = (xl0 + bdim).min(n_xl);
            // Skip columns containing zero picks on this horizon
            let mut any_pick = false;
            'scan: for il in il0..il1 {
                for xl in xl0..xl1 {
                    if hor.z_grid[il * hor.n_xl + xl].is_finite() {
                        any_pick = true;
                        break 'scan;
                    }
                }
            }
            if !any_pick {
                continue;
            }
            let col_req = TrcKeyZSampling {
                il_start: il0,
                il_end: il1,
                xl_start: xl0,
                xl_end: xl1,
                z_start: 0,
                z_end: n_z,
            };
            let rgt_col = rgt_store.read_brick(col_req);
            let seis_col = target_seismic.map(|s| s.read_brick(col_req));

            for li in 0..(il1 - il0) {
                let il = il0 + li;
                for lx in 0..(xl1 - xl0) {
                    let xl = xl0 + lx;
                    let idx = il * hor.n_xl + xl;
                    let z_in = hor.z_grid[idx];
                    if !z_in.is_finite() {
                        continue;
                    }
                    let trc = rgt_col.trace(li, lx);
                    if let Some(z_out) =
                        map_z_on_rgt_trace(trc, z_in, &survey, rgt_is_physical, dir)
                    {
                        out.z_grid[idx] = z_out;
                        let sh = z_out - z_in;
                        sum_shift += sh as f64;
                        max_abs_shift = max_abs_shift.max(sh.abs());
                        cnt += 1;
                        if let (Some(sc), Some(ag)) = (seis_col.as_ref(), amp_grid.as_mut()) {
                            let s_trc = sc.trace(li, lx);
                            let z0 = (z_out.floor() as usize).min(n_z.saturating_sub(1));
                            let z1 = (z0 + 1).min(n_z.saturating_sub(1));
                            let f = (z_out - z0 as f32).clamp(0.0, 1.0);
                            let a = s_trc[z0] * (1.0 - f) + s_trc[z1] * f;
                            ag[idx] = a;
                        }
                    }
                }
            }
        }
    }

    // Transform seeds using single-trace RGT lookup
    let mut mapper = RgtTransformMapper::new(rgt_store, None, units);
    let mut new_seeds = Vec::with_capacity(hor.seeds.len());
    for s in &hor.seeds {
        let z_new = mapper
            .map_z(s.il_idx as f32, s.xl_idx as f32, s.z_idx, dir)
            .unwrap_or(s.z_idx);
        new_seeds.push(SeedPoint {
            il_idx: s.il_idx,
            xl_idx: s.xl_idx,
            z_idx: z_new,
        });
    }
    out.seeds = new_seeds;
    if let Some(ag) = amp_grid {
        out.draped_attr = ag.into();
    }

    let mean_shift = if cnt > 0 {
        (sum_shift / cnt as f64) as f32
    } else {
        0.0
    };
    (
        out,
        ObjectTransformStats {
            name: hor.name.clone(),
            kind: "Horizon".into(),
            points_transformed: cnt,
            mean_shift_samples: mean_shift,
            max_abs_shift_samples: max_abs_shift,
        },
    )
}

/// Transform a [`FaultSurface`] (every stick point) between Flattened & Original space.
pub fn transform_fault_rgt(
    fault: &FaultSurface,
    mapper: &mut RgtTransformMapper<'_>,
    dir: TransformDirection,
) -> (FaultSurface, ObjectTransformStats) {
    let mut out = fault.clone();
    let mut sum_shift = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut cnt = 0usize;
    for st in &mut out.sticks {
        for p in &mut st.points {
            if let Some(z_new) = mapper.map_z(p[0], p[1], p[2], dir) {
                let sh = z_new - p[2];
                sum_shift += sh as f64;
                max_abs = max_abs.max(sh.abs());
                p[2] = z_new;
                cnt += 1;
            }
        }
    }
    (
        out,
        ObjectTransformStats {
            name: fault.name.clone(),
            kind: "Fault".into(),
            points_transformed: cnt,
            mean_shift_samples: if cnt > 0 { (sum_shift / cnt as f64) as f32 } else { 0.0 },
            max_abs_shift_samples: max_abs,
        },
    )
}

/// Transform a [`Geobody3D`] cleanly between Flattened & Original space WITHOUT vertical stretching gaps!
///
/// Uses pull-mask vertical mapping (`Flattened → Original`) and continuous interval mapping
/// (`Original → Flattened`) per `(il, xl)` column, then recomputes bounding box, centroid, and GRV.
pub fn transform_geobody_rgt(
    gb: &Geobody3D,
    rgt_store: &dyn VolumeStore,
    dir: TransformDirection,
    units: RgtUnitsMode,
) -> (Geobody3D, ObjectTransformStats) {
    let survey = rgt_store.survey().clone();
    let stats = rgt_store.stats();
    let rgt_is_physical = detect_rgt_is_physical(stats.min, stats.max, &survey, units);
    let n_il = survey.n_il();
    let n_xl = survey.n_xl();
    let n_z = survey.n_z();
    if gb.voxels.is_empty() || n_il == 0 || n_xl == 0 || n_z < 2 {
        return (
            gb.clone(),
            ObjectTransformStats {
                name: gb.name.clone(),
                kind: "Geobody".into(),
                ..Default::default()
            },
        );
    }

    // Group voxels by (il, xl) trace column
    let mut cols: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for [vi, vx, vz] in &gb.voxels {
        let il = (vi as usize).min(n_il - 1);
        let xl = (vx as usize).min(n_xl - 1);
        let z = (vz as usize).min(n_z - 1);
        cols.entry((il, xl)).or_default().push(z);
    }

    let mut mapper = RgtTransformMapper::new(rgt_store, None, units);
    let mut new_voxels: Vec<[u32; 3]> = Vec::with_capacity(gb.voxels.len());
    let mut sum_shift = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut shift_cnt = 0usize;

    for ((il, xl), mut zs) in cols {
        zs.sort_unstable();
        zs.dedup();
        let rgt_trc = mapper.get_trace(il, xl).to_vec();

        match dir {
            TransformDirection::FlattenedToOriginal => {
                // Pull-mask evaluation: guarantees zero vertical gaps even when ∂z_orig/∂τ > 1!
                let mut occ = vec![false; n_z];
                let mut z_flat_min = n_z;
                let mut z_flat_max = 0usize;
                for &zf in &zs {
                    occ[zf] = true;
                    z_flat_min = z_flat_min.min(zf);
                    z_flat_max = z_flat_max.max(zf);
                }
                let orig_lo = map_z_on_rgt_trace(
                    &rgt_trc,
                    z_flat_min.saturating_sub(1) as f32,
                    &survey,
                    rgt_is_physical,
                    TransformDirection::FlattenedToOriginal,
                )
                .map(|v| v.floor().max(0.0) as usize)
                .unwrap_or(0);
                let orig_hi = map_z_on_rgt_trace(
                    &rgt_trc,
                    (z_flat_max + 1).min(n_z - 1) as f32,
                    &survey,
                    rgt_is_physical,
                    TransformDirection::FlattenedToOriginal,
                )
                .map(|v| (v.ceil() as usize).min(n_z - 1))
                .unwrap_or(n_z - 1);

                let (lo, hi) = if orig_lo <= orig_hi {
                    (orig_lo, orig_hi)
                } else {
                    (orig_hi, orig_lo)
                };
                for z_orig in lo..=hi {
                    let u = rgt_value_to_flat_index(rgt_trc[z_orig], &survey, rgt_is_physical);
                    let ui = (u.round() as isize).clamp(0, (n_z - 1) as isize) as usize;
                    if occ[ui] {
                        new_voxels.push([il as u32, xl as u32, z_orig as u32]);
                        let sh = z_orig as f32 - u;
                        sum_shift += sh as f64;
                        max_abs = max_abs.max(sh.abs());
                        shift_cnt += 1;
                    }
                }
            }
            TransformDirection::OriginalToFlattened => {
                // Map contiguous original Z runs [a..=b] -> continuous flattened runs [ua..=ub]
                let mut emitted = HashSet::<usize>::new();
                let mut i = 0usize;
                while i < zs.len() {
                    let a = zs[i];
                    let mut b = a;
                    while i + 1 < zs.len() && zs[i + 1] == b + 1 {
                        i += 1;
                        b = zs[i];
                    }
                    let ua = rgt_value_to_flat_index(rgt_trc[a], &survey, rgt_is_physical)
                        .clamp(0.0, (n_z - 1) as f32);
                    let ub = rgt_value_to_flat_index(rgt_trc[b], &survey, rgt_is_physical)
                        .clamp(0.0, (n_z - 1) as f32);
                    let (lo, hi) = if ua <= ub {
                        (ua.round() as usize, ub.round() as usize)
                    } else {
                        (ub.round() as usize, ua.round() as usize)
                    };
                    for zf in lo..=hi.min(n_z - 1) {
                        if emitted.insert(zf) {
                            new_voxels.push([il as u32, xl as u32, zf as u32]);
                        }
                    }
                    let sh = 0.5 * ((ua - a as f32) + (ub - b as f32));
                    sum_shift += sh as f64;
                    max_abs = max_abs.max(sh.abs());
                    shift_cnt += 1;
                    i += 1;
                }
            }
        }
    }

    let mut out = gb.clone();
    if !new_voxels.is_empty() {
        let mut bmin = [usize::MAX; 3];
        let mut bmax = [0usize; 3];
        let mut ci = 0.0f64;
        let mut cx = 0.0f64;
        let mut cz = 0.0f64;
        for &[vi, vx, vz] in &new_voxels {
            let p = [vi as usize, vx as usize, vz as usize];
            for k in 0..3 {
                bmin[k] = bmin[k].min(p[k]);
                bmax[k] = bmax[k].max(p[k]);
            }
            ci += p[0] as f64;
            cx += p[1] as f64;
            cz += p[2] as f64;
        }
        let n = new_voxels.len() as f64;
        let dz_m = match survey.z_domain {
            ZDomain::DepthMeters => survey.z.step as f64,
            ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
            ZDomain::TimeMs => survey.z.step as f64,
        };
        out.gross_rock_volume_m3 =
            n * (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;
        out.centroid_grid = [(ci / n) as f32, (cx / n) as f32, (cz / n) as f32];
        out.bbox_min = bmin;
        out.bbox_max = bmax;
        out.voxels = new_voxels.into();
    }

    (
        out,
        ObjectTransformStats {
            name: gb.name.clone(),
            kind: "Geobody".into(),
            points_transformed: shift_cnt,
            mean_shift_samples: if shift_cnt > 0 {
                (sum_shift / shift_cnt as f64) as f32
            } else {
                0.0
            },
            max_abs_shift_samples: max_abs,
        },
    )
}

/// Transform a [`Polygon3D`] between Flattened & Original space.
pub fn transform_polygon_rgt(
    poly: &Polygon3D,
    mapper: &mut RgtTransformMapper<'_>,
    dir: TransformDirection,
) -> (Polygon3D, ObjectTransformStats) {
    let mut out = poly.clone();
    let mut sum_shift = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut cnt = 0usize;
    for v in &mut out.vertices {
        if let Some(z_new) = mapper.map_z(v[0], v[1], v[2], dir) {
            let sh = z_new - v[2];
            sum_shift += sh as f64;
            max_abs = max_abs.max(sh.abs());
            v[2] = z_new;
            cnt += 1;
        }
    }
    (
        out,
        ObjectTransformStats {
            name: poly.name.clone(),
            kind: "Polygon".into(),
            points_transformed: cnt,
            mean_shift_samples: if cnt > 0 { (sum_shift / cnt as f64) as f32 } else { 0.0 },
            max_abs_shift_samples: max_abs,
        },
    )
}

/// Transform a [`PointSet3D`] between Flattened & Original space.
pub fn transform_pointset_rgt(
    ps: &PointSet3D,
    mapper: &mut RgtTransformMapper<'_>,
    dir: TransformDirection,
) -> (PointSet3D, ObjectTransformStats) {
    let mut out = ps.clone();
    let mut sum_shift = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut cnt = 0usize;
    for p in &mut out.points {
        if let Some(z_new) = mapper.map_z(p.il_f, p.xl_f, p.z_f, dir) {
            let sh = z_new - p.z_f;
            sum_shift += sh as f64;
            max_abs = max_abs.max(sh.abs());
            p.z_f = z_new;
            cnt += 1;
        }
    }
    (
        out,
        ObjectTransformStats {
            name: ps.name.clone(),
            kind: "PointSet".into(),
            points_transformed: cnt,
            mean_shift_samples: if cnt > 0 { (sum_shift / cnt as f64) as f32 } else { 0.0 },
            max_abs_shift_samples: max_abs,
        },
    )
}

/// Transform a [`GeologicalStructure`]'s 3D focus point and ROI bounding box between spaces.
pub fn transform_structure_rgt(
    st: &GeologicalStructure,
    mapper: &mut RgtTransformMapper<'_>,
    dir: TransformDirection,
) -> GeologicalStructure {
    let max_z = mapper.survey().n_z().saturating_sub(1);
    let mut out = st.clone();
    if let Some(z_new) = mapper.map_z(
        st.focus_grid[0] as f32,
        st.focus_grid[1] as f32,
        st.focus_grid[2] as f32,
        dir,
    ) {
        out.focus_grid[2] = (z_new.round() as usize).min(max_z);
    }
    // Transform ROI Z extents across the 4 corners of the ROI box
    let mut z_lo = max_z;
    let mut z_hi = 0usize;
    let mut any = false;
    for &ci in &[st.roi_min[0], st.roi_max[0]] {
        for &cx in &[st.roi_min[1], st.roi_max[1]] {
            for &cz in &[st.roi_min[2], st.roi_max[2]] {
                if let Some(zm) = mapper.map_z(ci as f32, cx as f32, cz as f32, dir) {
                    let zi = (zm.round() as usize).min(max_z);
                    z_lo = z_lo.min(zi);
                    z_hi = z_hi.max(zi);
                    any = true;
                }
            }
        }
    }
    if any {
        out.roi_min[2] = z_lo;
        out.roi_max[2] = z_hi;
        for m in &mut out.members {
            if let GeometryRef::RoiBox { min, max } = m {
                min[2] = z_lo;
                max[2] = z_hi;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZRange};
    use seis_io::InMemoryVolume;

    fn make_folded_rgt(physical_units: bool) -> (SurvInfo, InMemoryVolume, impl Fn(f32, f32) -> f32) {
        let (n_il, n_xl, n_z) = (20, 20, 64);
        let survey = SurvInfo {
            name: "FoldedRgtTest".into(),
            inline: RangeStep::new(100, 119, 1),
            crossline: RangeStep::new(200, 219, 1),
            z: ZRange::new(1000.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        // Non-uniform anticline shift + vertical thickness stretch (1.25x on flanks!)
        let shift_fn = |il: f32, xl: f32| -> f32 {
            let di = il - 10.0;
            let dx = xl - 10.0;
            6.0 * (-(di * di + dx * dx) / 36.0).exp() - 2.0
        };
        let mut rgt = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let sh = shift_fn(il as f32, xl as f32);
                // Stretch factor varies laterally (0.85..1.25) to test non-rigid RGT inversion!
                let stretch = 0.90 + 0.30 * (il as f32 / 19.0);
                let z_ref = 30.0 + sh;
                for z in 0..n_z {
                    let tau_idx = 30.0 + (z as f32 - z_ref) / stretch;
                    let val = if physical_units {
                        survey.z.start + tau_idx * survey.z.step
                    } else {
                        tau_idx
                    };
                    rgt.set(il, xl, z, val);
                }
            }
        }
        (survey.clone(), InMemoryVolume::new(survey, rgt), shift_fn)
    }

    #[test]
    fn roundtrip_horizon_fault_geobody_polygon_pointset_between_flattened_and_original() {
        for &phys in &[false, true] {
            let (_survey, rgt_vol, shift_fn) = make_folded_rgt(phys);
            let mut mapper = RgtTransformMapper::new(&rgt_vol, None, RgtUnitsMode::Auto);
            assert_eq!(mapper.rgt_is_physical(), phys);

            // 1. Flat constant-tau horizon picked in Flattened space (tau = 30.0) -> unflatten!
            let mut h_flat = Horizon3D::new("FlatMarker", 20, 20, [0.2, 0.9, 0.5, 1.0]);
            for il in 0..20 {
                for xl in 0..20 {
                    h_flat.set(il, xl, 30.0);
                }
            }
            h_flat.seeds.push(SeedPoint {
                il_idx: 10,
                xl_idx: 10,
                z_idx: 30.0,
            });
            let (h_orig, h_stats) = transform_horizon_rgt(
                &h_flat,
                &rgt_vol,
                None,
                TransformDirection::FlattenedToOriginal,
                RgtUnitsMode::Auto,
                16,
            );
            assert_eq!(h_stats.points_transformed, 400);
            // At every (il, xl), tau=30 maps back to exact z_orig = 30 + shift(il, xl)!
            for il in 0..20 {
                for xl in 0..20 {
                    let got = h_orig.get(il, xl).expect("unflattened pick");
                    let exp = 30.0 + shift_fn(il as f32, xl as f32);
                    assert!(
                        (got - exp).abs() < 0.05,
                        "phys={phys} ({il},{xl}): expected {exp:.3}, got {got:.3}"
                    );
                }
            }
            // Round-trip back to Flattened space must recover tau = 30.0 everywhere!
            let (h_back, _) = transform_horizon_rgt(
                &h_orig,
                &rgt_vol,
                None,
                TransformDirection::OriginalToFlattened,
                RgtUnitsMode::Auto,
                16,
            );
            for il in 0..20 {
                for xl in 0..20 {
                    let got = h_back.get(il, xl).unwrap();
                    assert!((got - 30.0).abs() < 0.05, "roundtrip horizon drift: {got}");
                }
            }

            // 2. FaultSurface roundtrip
            let mut flt_flat = FaultSurface::new("F1", [1.0, 0.2, 0.3, 1.0]);
            flt_flat.start_new_stick();
            flt_flat.add_pick(6.5, 10.2, 22.0);
            flt_flat.add_pick(6.5, 10.2, 38.0);
            let (flt_orig, _) =
                transform_fault_rgt(&flt_flat, &mut mapper, TransformDirection::FlattenedToOriginal);
            let (flt_back, _) =
                transform_fault_rgt(&flt_orig, &mut mapper, TransformDirection::OriginalToFlattened);
            assert!((flt_back.sticks[0].points[0][2] - 22.0).abs() < 0.1);
            assert!((flt_back.sticks[0].points[1][2] - 38.0).abs() < 0.1);

            // 3. Geobody3D pull-mask warp stays watertight (no vertical stretch holes!)
            let mut gb_flat = Geobody3D {
                id: 1,
                name: "ChannelBody".into(),
                color: [0.9, 0.6, 0.1, 0.9],
                visible: true,
                gross_rock_volume_m3: 0.0,
                centroid_grid: [10.0, 10.0, 30.0],
                bbox_min: [8, 8, 28],
                bbox_max: [12, 12, 32],
                peak_value: 1.0,
                mean_value: 1.0,
                snr: 4.0,
                voxels: seis_core::VoxelRuns::new(),
                provenance: "test".into(),
            };
            for il in 8..=12 {
                for xl in 8..=12 {
                    for z in 28..=32 {
                        gb_flat.voxels.push([il, xl, z]);
                    }
                }
            }
            let (gb_orig, _) = transform_geobody_rgt(
                &gb_flat,
                &rgt_vol,
                TransformDirection::FlattenedToOriginal,
                RgtUnitsMode::Auto,
            );
            assert!(!gb_orig.voxels.is_empty());
            // Check every column in gb_orig is vertically contiguous (zero interior holes!)
            let mut by_col: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            for [vi, vx, vz] in &gb_orig.voxels {
                by_col.entry((vi, vx)).or_default().push(vz);
            }
            for ((il, xl), mut zs) in by_col {
                zs.sort_unstable();
                for w in zs.windows(2) {
                    assert_eq!(
                        w[1] - w[0],
                        1,
                        "unflattened geobody must have zero vertical gaps at ({il},{xl}): {zs:?}"
                    );
                }
            }

            // 4. Polygon3D & PointSet3D roundtrip
            let mut poly = Polygon3D::new("ChannelOutline", "Channel", [0.2, 0.8, 1.0, 1.0]);
            poly.add_vertex(5.0, 5.0, 30.0);
            poly.add_vertex(15.0, 15.0, 30.0);
            let (poly_o, _) =
                transform_polygon_rgt(&poly, &mut mapper, TransformDirection::FlattenedToOriginal);
            let (poly_b, _) =
                transform_polygon_rgt(&poly_o, &mut mapper, TransformDirection::OriginalToFlattened);
            assert!((poly_b.vertices[0][2] - 30.0).abs() < 0.08);
            assert!((poly_b.vertices[1][2] - 30.0).abs() < 0.08);

            let mut ps = PointSet3D::new("Targets", [1.0, 1.0, 0.2, 1.0]);
            ps.add_point(10.0, 10.0, 30.0, "T1".into(), 1.0);
            let (ps_o, _) =
                transform_pointset_rgt(&ps, &mut mapper, TransformDirection::FlattenedToOriginal);
            assert!((ps_o.points[0].z_f - (30.0 + shift_fn(10.0, 10.0))).abs() < 0.08);
        }
    }
}
