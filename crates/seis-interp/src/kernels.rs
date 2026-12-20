use std::sync::Arc;

use seis_core::{ColormapPreset, FaultMask2DView, Grid2DView, Grid2DViewMut, SurvInfo};
use seis_io::VolumeRole;
use seis_ops::{
    DisplayHints, EnumChoice, ExecutionHint, GridKernel2D, JobClass, KernelCtx, KernelMeta,
    OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry, ParamMap,
    ParamSpec, PortKind, PortSpec, SafetyTier,
};

use crate::horizon::{InterpGridRegion, despike_horizon_grid};

/// 2D Horizon Despike [`GridKernel2D`]: removes cycle-skip outliers exceeding `max_jump` samples.
pub struct HorizonDespikeKernel {
    descriptor: OperatorDescriptor,
}

impl HorizonDespikeKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.surface.despike"),
                version: 1,
                name: "Horizon Despike (Cycle-Skip Filter)".into(),
                category: OperatorCategory::Surface,
                description: "Removes isolated cycle-skip spike picks deviating from their local median neighborhood.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon Grid".into(),
                    kind: PortKind::Grid2D,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "despiked".into(),
                    label: "Despiked Horizon".into(),
                    kind: PortKind::Grid2D,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::float("max_jump", "Max Local Jump", 2.5, 0.5, 20.0)
                        .with_unit("samples"),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0x34d399),
                },
                aliases: vec!["despike_horizon".into()],
                doc: None,
            },
        }
    }
}

impl Default for HorizonDespikeKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for HorizonDespikeKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl GridKernel2D for HorizonDespikeKernel {
    type Prepared = (f32, InterpGridRegion);

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        Ok((r.get_f32("max_jump", 2.5), InterpGridRegion::full_survey(survey)))
    }

    fn eval_grid(
        &self,
        prepared: &Self::Prepared,
        inputs: &[Grid2DView<'_>],
        _fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let inp = inputs[0];
        let mut buf = inp.data.to_vec();
        let is_seed = vec![false; buf.len()];
        let _ = despike_horizon_grid(
            &mut buf,
            &is_seed,
            inp.n_il,
            inp.n_xl,
            &prepared.1,
            None,
            prepared.0,
        );
        outputs[0].data.copy_from_slice(&buf);
        Ok(())
    }
}

/// Fault-Barrier-Aware 2D Horizon Smoothing [`GridKernel2D`]: smooths horizon jitter while
/// strictly respecting continuous fault barrier walls so footwall & hanging-wall never bleed.
pub struct FaultAwareSurfaceSmoothKernel {
    descriptor: OperatorDescriptor,
}

impl FaultAwareSurfaceSmoothKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.surface.fault_smooth"),
                version: 1,
                name: "Fault-Aware Surface Smooth".into(),
                category: OperatorCategory::Surface,
                description: "Iterative Laplacian smoothing on a 2D horizon surface that blocks averaging across continuous fault planes.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon Grid".into(),
                    kind: PortKind::Grid2D,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "smoothed".into(),
                    label: "Smoothed Horizon".into(),
                    kind: PortKind::Grid2D,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::int("passes", "Smooth Passes", 2, 1, 20),
                    ParamSpec::float("strength", "Blend Strength", 0.5, 0.05, 1.0),
                    ParamSpec::bool("respect_faults", "Respect Fault Barriers", true),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0x38bdf8),
                },
                aliases: vec!["smooth_horizon".into(), "fault_smooth".into()],
                doc: None,
            },
        }
    }
}

impl Default for FaultAwareSurfaceSmoothKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FaultAwareSurfaceSmoothKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl GridKernel2D for FaultAwareSurfaceSmoothKernel {
    type Prepared = (usize, f32);

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        Ok((
            r.get_usize("passes", 2).clamp(1, 20),
            r.get_f32("strength", 0.5).clamp(0.05, 1.0),
        ))
    }

    fn eval_grid(
        &self,
        prepared: &Self::Prepared,
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let (passes, strength) = *prepared;
        let inp = inputs[0];
        let (n_il, n_xl) = (inp.n_il, inp.n_xl);
        let mut cur = inp.data.to_vec();
        let mut next = cur.clone();

        for pass in 0..passes {
            ctx.check_cancelled()?;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    let c = cur[idx];
                    if !c.is_finite() {
                        next[idx] = f32::NAN;
                        continue;
                    }
                    if fault_mask.is_some_and(|m| m.is_blocked(il, xl)) {
                        next[idx] = c;
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut cnt = 0usize;
                    for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ni = il as isize + di;
                        let nx = xl as isize + dx;
                        if ni < 0 || ni >= n_il as isize || nx < 0 || nx >= n_xl as isize {
                            continue;
                        }
                        let (ni, nx) = (ni as usize, nx as usize);
                        if fault_mask.is_some_and(|m| m.is_blocked(ni, nx)) {
                            continue;
                        }
                        let nv = cur[ni * n_xl + nx];
                        if nv.is_finite() {
                            sum += nv;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let avg = sum / cnt as f32;
                        next[idx] = c * (1.0 - strength) + avg * strength;
                    } else {
                        next[idx] = c;
                    }
                }
            }
            std::mem::swap(&mut cur, &mut next);
            ctx.progress.set_units((pass + 1) as u64, passes as u64);
        }
        outputs[0].data.copy_from_slice(&cur);
        Ok(())
    }
}

/// Roberts (2001) 2D fault-masked Horizon Curvature & Morphometrics [`GridKernel2D`]
/// (`seis.surface.horizon_curvature`) computing Dip, Azimuth, `k_pos`, `k_neg`, Curvedness,
/// or Koenderink Shape Index directly on an interpreted 2D horizon surface.
pub struct HorizonCurvature2DKernel {
    descriptor: OperatorDescriptor,
}

impl HorizonCurvature2DKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.surface.horizon_curvature"),
                version: 1,
                name: "2D Horizon Curvature & Morphometrics".into(),
                category: OperatorCategory::Surface,
                description: "Roberts (2001) fault-masked 2D horizon curvature computing Dip, Azimuth, k_pos, k_neg, Curvedness, or Shape Index on an interpreted Horizon3D.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon Grid".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "grid".into(),
                    label: "Curvature Grid".into(),
                    kind: PortKind::Grid2D,
                    optional: false,
                    default_role: None,
                    default_colormap: Some(ColormapPreset::Turbo),
                    symmetric: Some(false),
                }],
                params: vec![
                    ParamSpec::enumeration(
                        "metric",
                        "Morphometric",
                        "curvedness",
                        vec![
                            EnumChoice::new("curvedness", "Curvedness"),
                            EnumChoice::new("shape_index", "Shape Index [-1, 1]"),
                            EnumChoice::new("k_pos", "Most-Positive Curvature"),
                            EnumChoice::new("k_neg", "Most-Negative Curvature"),
                            EnumChoice::new("dip_mag", "Dip Magnitude"),
                            EnumChoice::new("dip_azimuth", "Dip Azimuth (deg)"),
                        ],
                    ),
                    ParamSpec::int("aperture", "Aperture Radius", 2, 1, 8).with_unit("traces"),
                    ParamSpec::bool("respect_faults", "Respect Fault Barriers", true),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Custom,
                    accent_hex: Some(0xa78bfa),
                },
                aliases: vec!["horizon_curvature".into(), "surface_curvature".into()],
                doc: None,
            },
        }
    }
}

impl Default for HorizonCurvature2DKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for HorizonCurvature2DKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

#[derive(Clone, Copy)]
pub enum SurfaceCurvMetric {
    Curvedness,
    ShapeIndex,
    KPos,
    KNeg,
    DipMag,
    DipAzimuth,
}

impl GridKernel2D for HorizonCurvature2DKernel {
    type Prepared = (SurfaceCurvMetric, usize);

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let metric = match p.get_str("metric", "curvedness") {
            "shape_index" => SurfaceCurvMetric::ShapeIndex,
            "k_pos" => SurfaceCurvMetric::KPos,
            "k_neg" => SurfaceCurvMetric::KNeg,
            "dip_mag" => SurfaceCurvMetric::DipMag,
            "dip_azimuth" => SurfaceCurvMetric::DipAzimuth,
            _ => SurfaceCurvMetric::Curvedness,
        };
        let aperture = p.get_usize("aperture", 2).clamp(1, 8);
        Ok((metric, aperture))
    }

    fn eval_grid(
        &self,
        &(metric, ap): &Self::Prepared,
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let out = &mut outputs[0];
        let (n_il, n_xl) = (inp.n_il, inp.n_xl);
        let r = ap as isize;
        let dx_step = (ap as f32) * ctx.spacing[1].max(1.0);
        let dy_step = (ap as f32) * ctx.spacing[0].max(1.0);
        let dz_scale = ctx.spacing[2].max(1.0);

        let same_side = |il0: usize, xl0: usize, il1: usize, xl1: usize| -> bool {
            let Some(fm) = fault_mask else {
                return true;
            };
            let steps = il0.abs_diff(il1).max(xl0.abs_diff(xl1)).max(1);
            for s in 1..=steps {
                let t = (s as f32) / (steps as f32);
                let ci = (il0 as f32 + t * (il1 as f32 - il0 as f32)).round() as usize;
                let cx = (xl0 as f32 + t * (xl1 as f32 - xl0 as f32)).round() as usize;
                if fm.is_blocked(ci, cx) {
                    return false;
                }
            }
            true
        };

        for il in 0..n_il {
            ctx.check_cancelled()?;
            for xl in 0..n_xl {
                let zc = inp.get(il, xl);
                if !zc.is_finite() {
                    out.set(il, xl, f32::NAN);
                    continue;
                }
                let sample = |di: isize, dx: isize| -> Option<f32> {
                    let ni = il as isize + di;
                    let nx = xl as isize + dx;
                    if ni < 0 || nx < 0 || (ni as usize) >= n_il || (nx as usize) >= n_xl {
                        return None;
                    }
                    let (ui, ux) = (ni as usize, nx as usize);
                    if !same_side(il, xl, ui, ux) {
                        return None;
                    }
                    let v = inp.get(ui, ux);
                    v.is_finite().then_some(v)
                };

                let zp_i = sample(r, 0).unwrap_or(zc);
                let zm_i = sample(-r, 0).unwrap_or(zc);
                let zp_x = sample(0, r).unwrap_or(zc);
                let zm_x = sample(0, -r).unwrap_or(zc);
                let zpp = sample(r, r).unwrap_or(zc);
                let zpm = sample(r, -r).unwrap_or(zc);
                let zmp = sample(-r, r).unwrap_or(zc);
                let zmm = sample(-r, -r).unwrap_or(zc);

                let p = ((zp_i - zm_i) * dz_scale) / (2.0 * dx_step);
                let q = ((zp_x - zm_x) * dz_scale) / (2.0 * dy_step);
                let a = 0.5 * ((zp_i - 2.0 * zc + zm_i) * dz_scale) / (dx_step * dx_step);
                let b = 0.5 * ((zp_x - 2.0 * zc + zm_x) * dz_scale) / (dy_step * dy_step);
                let c = ((zpp - zpm - zmp + zmm) * dz_scale) / (4.0 * dx_step * dy_step);
                let disc = ((a - b) * (a - b) + c * c).sqrt();
                let k_pos = (a + b) + disc;
                let k_neg = (a + b) - disc;

                let val = match metric {
                    SurfaceCurvMetric::KPos => k_pos,
                    SurfaceCurvMetric::KNeg => k_neg,
                    SurfaceCurvMetric::Curvedness => (0.5 * (k_pos * k_pos + k_neg * k_neg)).sqrt(),
                    SurfaceCurvMetric::ShapeIndex => {
                        let diff = k_pos - k_neg;
                        if diff.abs() < 1e-10 && (k_pos + k_neg).abs() < 1e-10 {
                            0.0
                        } else {
                            (2.0 / std::f32::consts::PI)
                                * (k_pos + k_neg).atan2(diff.abs().max(1e-10))
                        }
                    }
                    SurfaceCurvMetric::DipMag => p.hypot(q),
                    SurfaceCurvMetric::DipAzimuth => q.atan2(p).to_degrees(),
                };
                out.set(il, xl, if val.is_finite() { val } else { 0.0 });
            }
            ctx.progress.set_units((il + 1) as u64, n_il as u64);
        }
        Ok(())
    }
}

/// Register all built-in 2D horizon / surface [`GridKernel2D`] operators into `registry`.
pub fn register_builtin_surface_kernels(registry: &OperatorRegistry) {
    registry.register_grid_kernel(Arc::new(HorizonDespikeKernel::new()));
    registry.register_grid_kernel(Arc::new(FaultAwareSurfaceSmoothKernel::new()));
    registry.register_grid_kernel(Arc::new(HorizonCurvature2DKernel::new()));
}
