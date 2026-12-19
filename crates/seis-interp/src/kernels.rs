use std::sync::Arc;

use seis_core::{ColormapPreset, FaultMask2DView, Grid2DView, Grid2DViewMut, SurvInfo};
use seis_io::VolumeRole;
use seis_ops::{
    DisplayHints, ExecutionHint, GridKernel2D, JobClass, KernelCtx, KernelMeta, OpError,
    OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry, ParamMap, ParamSpec,
    PortKind, PortSpec, SafetyTier,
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

/// Register all built-in 2D horizon / surface [`GridKernel2D`] operators into `registry`.
pub fn register_builtin_surface_kernels(registry: &OperatorRegistry) {
    registry.register_grid_kernel(Arc::new(HorizonDespikeKernel::new()));
    registry.register_grid_kernel(Arc::new(FaultAwareSurfaceSmoothKernel::new()));
}
