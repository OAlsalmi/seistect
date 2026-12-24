use std::sync::Arc;
use std::time::Instant;

use seis_attrib::{
    AttributeKind, ComputeBackend, DipConfig, FaultLikelihoodKernel, RustCpuBackend,
    compute_amplitude_spectrum, compute_curvature_3d, compute_structure_tensor_dip,
};
use seis_core::{
    ColormapPreset, RangeStep, SliceAxis, SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain, ZRange,
};
use seis_interp::{
    AutoStratigraphyConfig, ChannelDetectInputs, ChannelDetectParams, DhiDetectContext,
    FaultExtractParams, FaultSurface, Geobody3D, GeologicalStructure, GeologicalSynthesis,
    GeometryRef, Horizon3D, HorizonAttrMode, HorizonAttributeMap, HorizonTracker,
    OrientedFaultInputs, PickProvenance, Polygon3D, SeedPoint, StratigraphyInputs,
    StructureScanMode, StructureScanParams, TrackerConfig, WellBore, auto_interpret_stratigraphy,
    compute_isopach, compute_well_tie_oracle, detect_channels, detect_gas_dhi_anomalies_gated,
    detect_horizon_closures_with_faults, detect_salt_diapirs, extract_fault_surfaces_oriented,
    extract_geobodies, intersect_fault_with_horizon, run_frequency_sweep_forward_model,
    seismic_structure_scan, verify_horizon_oracle, verify_rgt_oracle_store,
    verify_stratigraphic_framework_oracle,
};
use seis_io::{DEFAULT_BRICK_DIM, InMemoryVolume, VolumeId, VolumeRole, VolumeStore};
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, EnumChoice, ExecContext, ExecutionHint,
    JobClass, KernelCtx, OpError, OperatorCategory, OperatorDescriptor, OperatorId, ParamMap,
    ParamSpec, PortKind, PortSpec, SafetyTier,
};
use serde_json::json;

use crate::builtin_ops::{find_horizon_in_req, run_with_atomic_bridge};
use crate::operator::{InputBinding, Operator, OperatorRequest, RuntimeCatalog};
use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

/// Helper: evaluate a Tier-1 `BrickKernel` directly over in-memory brick(s) with cooperative cancellation.
/// Compute vertical reflector-convergence magnitude directly from precomputed GST dip volumes
/// (`|∂n_bed/∂z|`) without recomputing GST dip redundantly.
fn compute_reflector_convergence_from_dip(
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (dip_il.layout.n_il, dip_il.layout.n_xl, dip_il.layout.n_z);
    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    if n_z < 3 {
        return out;
    }
    let unit_n = |il: usize, xl: usize, z: usize| -> [f32; 3] {
        let p = dip_il.get(il, xl, z);
        let q = dip_xl.get(il, xl, z);
        let inv = (p * p + q * q + 1.0).sqrt().max(1e-6).recip();
        [p * inv, q * inv, -inv]
    };
    for il in 0..n_il {
        for xl in 0..n_xl {
            for z in 0..n_z {
                let zm = z.saturating_sub(2);
                let zp = (z + 2).min(n_z - 1);
                let dz = (zp - zm).max(1) as f32;
                let nm = unit_n(il, xl, zm);
                let np = unit_n(il, xl, zp);
                let d0 = (np[0] - nm[0]) / dz;
                let d1 = (np[1] - nm[1]) / dz;
                let d2 = (np[2] - nm[2]) / dz;
                out.set(il, xl, z, (d0 * d0 + d1 * d1 + d2 * d2).sqrt());
            }
        }
    }
    out
}

fn eval_brick_kernel_in_mem<K: BrickKernel>(
    kernel: &K,
    inputs: &[&VolumeBrick],
    params: &ParamMap,
    survey: &SurvInfo,
    ctx: &ExecContext,
) -> Result<Vec<VolumeBrick>, OpError> {
    let prepared = kernel.prepare(params, survey)?;
    let n_out = kernel.descriptor().outputs.len().max(1);
    let layout = inputs[0].layout;
    let mut out_bricks: Vec<VolumeBrick> = (0..n_out)
        .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
        .collect();
    let in_views: Vec<BrickView<'_>> = inputs.iter().map(|b| BrickView::from_brick(b)).collect();
    let mut out_views: Vec<BrickViewMut<'_>> = out_bricks
        .iter_mut()
        .map(BrickViewMut::from_brick)
        .collect();
    let sub_scope = ctx.scope(0.0, 1.0, kernel.descriptor().name.as_str());
    let kctx = KernelCtx {
        cancel: &ctx.cancel,
        progress: &sub_scope,
        spacing: [
            survey.inline_bin_size,
            survey.crossline_bin_size,
            survey.z.step,
        ],
    };
    kernel.eval_tile(&prepared, &in_views, &mut out_views, &kctx)?;
    Ok(out_bricks)
}

/// Adaptive out-of-core reconnaissance volume reader: reads at 1:1 resolution for normal surveys
/// (`<= max_voxels`), or reads tiled strided subsamples on multi-GB surveys (e.g. 6.5 GB Poseidon)
/// while scaling bin sizes & Z step so all physical dip angles, Hz, and lengths remain exact!
pub struct ReconVolume {
    pub brick: VolumeBrick,
    pub survey: SurvInfo,
    pub strides: [usize; 3],
}

pub fn read_recon_volume(
    store: &dyn VolumeStore,
    full_survey: &SurvInfo,
    max_voxels: usize,
    ctx: &ExecContext,
) -> Result<ReconVolume, OpError> {
    read_recon_volume_inner(store, full_survey, max_voxels, false, ctx)
}

/// Same low-RAM single-inline streaming reconnaissance reader as [`read_recon_volume`],
/// but preserves **100% native vertical Z sampling (`s_z = 1`)** so spectral FFTs, GSD tuning,
/// and wavelet frequency measurements stay exact on multi-GB cubes.
pub fn read_recon_volume_full_z(
    store: &dyn VolumeStore,
    full_survey: &SurvInfo,
    max_voxels: usize,
    ctx: &ExecContext,
) -> Result<ReconVolume, OpError> {
    read_recon_volume_inner(store, full_survey, max_voxels, true, ctx)
}

fn read_recon_volume_inner(
    store: &dyn VolumeStore,
    full_survey: &SurvInfo,
    max_voxels: usize,
    preserve_z: bool,
    ctx: &ExecContext,
) -> Result<ReconVolume, OpError> {
    let n_il = full_survey.n_il();
    let n_xl = full_survey.n_xl();
    let n_z = full_survey.n_z();
    let total = n_il.saturating_mul(n_xl).saturating_mul(n_z);
    if total <= max_voxels || n_il < 8 || n_xl < 8 || n_z < 16 {
        let brick = store.read_brick(TrcKeyZSampling::full(full_survey));
        return Ok(ReconVolume {
            brick,
            survey: full_survey.clone(),
            strides: [1, 1, 1],
        });
    }

    // Choose balanced, Nyquist-safe spatial & vertical strides so `r_il * r_xl * r_z <= max_voxels`.
    let max_s_z = if preserve_z {
        1
    } else {
        match full_survey.z_domain {
            ZDomain::TimeMs => (12.0 / full_survey.z.step.max(0.5)).floor().clamp(1.0, 3.0) as usize,
            ZDomain::DepthMeters => {
                (12.0 / full_survey.z.step.max(0.5)).floor().clamp(1.0, 3.0) as usize
            }
            ZDomain::DepthFeet => {
                (36.0 / full_survey.z.step.max(1.0)).floor().clamp(1.0, 3.0) as usize
            }
        }
    };
    let mut s_il = 1usize;
    let mut s_xl = 1usize;
    let mut s_z = 1usize;
    while (n_il.div_ceil(s_il))
        .saturating_mul(n_xl.div_ceil(s_xl))
        .saturating_mul(n_z.div_ceil(s_z))
        > max_voxels
    {
        let r_il = n_il.div_ceil(s_il);
        let r_xl = n_xl.div_ceil(s_xl);
        let r_z = n_z.div_ceil(s_z);
        if s_z < max_s_z && r_z > 320 && r_z > r_il.max(r_xl) * 2 {
            s_z += 1;
        } else if r_il >= r_xl && r_il > 64 {
            s_il += 1;
        } else if r_xl > 64 {
            s_xl += 1;
        } else if s_z < max_s_z && r_z > 96 {
            s_z += 1;
        } else if r_il >= r_xl && r_il > 16 {
            s_il += 1;
        } else if r_xl > 16 {
            s_xl += 1;
        } else if !preserve_z {
            s_z += 1;
        } else if r_il >= r_xl && r_il > 4 {
            s_il += 1;
        } else if r_xl > 4 {
            s_xl += 1;
        } else {
            break;
        }
    }

    let r_il = n_il.div_ceil(s_il);
    let r_xl = n_xl.div_ceil(s_xl);
    let r_z = n_z.div_ceil(s_z);
    let mut out = VolumeBrick::zeros(r_il, r_xl, r_z);

    // Stream strictly 1 strided inline slice at a time via `read_slice(Inline, src_il)`:
    // avoids decoding skipped inlines AND keeps peak scratch RAM ~19 MB even on a 6+ GB cube
    // (120× lower peak RAM than loading 16*s_il contiguous inlines at once!).
    for ri in 0..r_il {
        ctx.check_cancelled()?;
        let src_il = (ri * s_il).min(n_il - 1);
        let slice = store.read_slice(SliceAxis::Inline, src_il);
        let sw = slice.width.max(1);
        let sh = slice.height.max(1);
        for rx in 0..r_xl {
            let src_xl = (rx * s_xl).min(sw - 1);
            let dst = out.trace_mut(ri, rx);
            if s_z >= 2 {
                // 3-tap binomial anti-aliasing filter before vertical decimation
                for rz in 0..r_z {
                    let sz = (rz * s_z).min(sh - 1);
                    let zm = sz.saturating_sub(1);
                    let zp = (sz + 1).min(sh - 1);
                    dst[rz] = 0.25 * slice.values[zm * sw + src_xl]
                        + 0.50 * slice.values[sz * sw + src_xl]
                        + 0.25 * slice.values[zp * sw + src_xl];
                }
            } else {
                for rz in 0..r_z {
                    let sz = (rz * s_z).min(sh - 1);
                    dst[rz] = slice.values[sz * sw + src_xl];
                }
            }
        }
    }

    let recon_survey = SurvInfo {
        name: full_survey.name.clone(),
        inline: RangeStep::new(
            full_survey.inline.start,
            full_survey.inline.start
                + ((r_il.saturating_sub(1)) as i32) * full_survey.inline.step * s_il as i32,
            full_survey.inline.step * s_il as i32,
        ),
        crossline: RangeStep::new(
            full_survey.crossline.start,
            full_survey.crossline.start
                + ((r_xl.saturating_sub(1)) as i32) * full_survey.crossline.step * s_xl as i32,
            full_survey.crossline.step * s_xl as i32,
        ),
        z: ZRange::new(full_survey.z.start, full_survey.z.step * s_z as f32, r_z),
        z_domain: full_survey.z_domain,
        origin_xy: full_survey.origin_xy,
        inline_bin_size: full_survey.inline_bin_size * s_il as f32,
        crossline_bin_size: full_survey.crossline_bin_size * s_xl as f32,
        azimuth_deg: full_survey.azimuth_deg,
    };
    Ok(ReconVolume {
        brick: out,
        survey: recon_survey,
        strides: [s_il, s_xl, s_z],
    })
}

/// Read ONLY the tiny local bounding sub-brick around a wellbore trajectory (typically < 1 MB
/// instead of a 6+ GB full cube), returning `(local_brick, local_survey, shifted_well)` for
/// 100% bit-exact Well-Tie and Frequency-Sweep forward modeling with zero OOM risk.
pub fn read_well_local_brick(
    store: &dyn VolumeStore,
    full_survey: &SurvInfo,
    well: &WellBore,
) -> (VolumeBrick, SurvInfo, WellBore) {
    let n_il = full_survey.n_il().max(1);
    let n_xl = full_survey.n_xl().max(1);
    let n_z = full_survey.n_z().max(1);
    if full_survey.total_samples() <= 8_000_000 || well.trajectory.is_empty() {
        return (
            store.read_brick(TrcKeyZSampling::full(full_survey)),
            full_survey.clone(),
            well.clone(),
        );
    }
    let mut il_min = n_il - 1;
    let mut il_max = 0usize;
    let mut xl_min = n_xl - 1;
    let mut xl_max = 0usize;
    for &[fi, fx, _] in &well.trajectory {
        let i = (fi.round().max(0.0) as usize).min(n_il - 1);
        let x = (fx.round().max(0.0) as usize).min(n_xl - 1);
        il_min = il_min.min(i);
        il_max = il_max.max(i);
        xl_min = xl_min.min(x);
        xl_max = xl_max.max(x);
    }
    let pad = 2usize;
    let il0 = il_min.saturating_sub(pad);
    let il1 = (il_max + pad).min(n_il - 1);
    let xl0 = xl_min.saturating_sub(pad);
    let xl1 = (xl_max + pad).min(n_xl - 1);
    let brick = store.read_brick(TrcKeyZSampling {
        il_start: il0,
        il_end: il1 + 1,
        xl_start: xl0,
        xl_end: xl1 + 1,
        z_start: 0,
        z_end: n_z,
    });
    let local_survey = SurvInfo {
        name: full_survey.name.clone(),
        inline: RangeStep::new(
            full_survey.inline.start + il0 as i32 * full_survey.inline.step,
            full_survey.inline.start + il1 as i32 * full_survey.inline.step,
            full_survey.inline.step,
        ),
        crossline: RangeStep::new(
            full_survey.crossline.start + xl0 as i32 * full_survey.crossline.step,
            full_survey.crossline.start + xl1 as i32 * full_survey.crossline.step,
            full_survey.crossline.step,
        ),
        z: full_survey.z,
        z_domain: full_survey.z_domain,
        origin_xy: full_survey.origin_xy,
        inline_bin_size: full_survey.inline_bin_size,
        crossline_bin_size: full_survey.crossline_bin_size,
        azimuth_deg: full_survey.azimuth_deg,
    };
    let mut shifted_well = well.clone();
    for pt in &mut shifted_well.trajectory {
        pt[0] = (pt[0] - il0 as f32).clamp(0.0, (il1 - il0) as f32);
        pt[1] = (pt[1] - xl0 as f32).clamp(0.0, (xl1 - xl0) as f32);
    }
    (brick, local_survey, shifted_well)
}

/// Out-of-core brick-column horizon attribute extraction (100% exact at full native resolution
/// with < 16 MB peak RAM even on multi-GB `.sbrk` volumes).
pub fn extract_horizon_attribute_streaming_store(
    store: &dyn VolumeStore,
    survey: &SurvInfo,
    horizon: &Horizon3D,
    mode: HorizonAttrMode,
    ctx: &ExecContext,
) -> Result<HorizonAttributeMap, OpError> {
    let n_il = horizon.n_il.min(survey.n_il());
    let n_xl = horizon.n_xl.min(survey.n_xl());
    let n_z = survey.n_z();
    let mut vals = vec![f32::NAN; n_il * n_xl];
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return Ok(HorizonAttributeMap::from_grid(
            format!("{} · {}", horizon.name, mode.label()),
            "amp",
            n_il,
            n_xl,
            vals,
            matches!(mode, HorizonAttrMode::Amplitude),
        ));
    }
    let tile = DEFAULT_BRICK_DIM;
    for il0 in (0..n_il).step_by(tile) {
        let il1 = (il0 + tile).min(n_il);
        for xl0 in (0..n_xl).step_by(tile) {
            ctx.check_cancelled()?;
            let xl1 = (xl0 + tile).min(n_xl);
            let mut z_min = usize::MAX;
            let mut z_max = 0usize;
            for il in il0..il1 {
                for xl in xl0..xl1 {
                    if let Some(zf) = horizon.get(il, xl) {
                        let zi = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                        z_min = z_min.min(zi);
                        z_max = z_max.max(zi);
                    }
                }
            }
            if z_min == usize::MAX {
                continue;
            }
            let hw = match mode {
                HorizonAttrMode::Amplitude => 2,
                HorizonAttrMode::RmsWindow { half_window }
                | HorizonAttrMode::MaxAbsWindow { half_window }
                | HorizonAttrMode::MeanPositive { half_window }
                | HorizonAttrMode::MaxPositive { half_window }
                | HorizonAttrMode::MinNegative { half_window }
                | HorizonAttrMode::ReflectionIntensity { half_window, .. } => half_window + 2,
            };
            let z0 = z_min.saturating_sub(hw);
            let z1 = (z_max + hw + 1).min(n_z);
            let col_brick = store.read_brick(TrcKeyZSampling {
                il_start: il0,
                il_end: il1,
                xl_start: xl0,
                xl_end: xl1,
                z_start: z0,
                z_end: z1,
            });
            for il in il0..il1 {
                for xl in xl0..xl1 {
                    let Some(zf) = horizon.get(il, xl) else {
                        continue;
                    };
                    let trc = col_brick.trace(il - il0, xl - xl0);
                    let z_rel = (zf - z0 as f32).clamp(0.0, (trc.len().saturating_sub(1)) as f32);
                    let v = match mode {
                        HorizonAttrMode::Amplitude => {
                            let i0 = (z_rel.floor() as usize).min(trc.len() - 1);
                            let i1 = (i0 + 1).min(trc.len() - 1);
                            let t = z_rel - i0 as f32;
                            trc[i0] * (1.0 - t) + trc[i1] * t
                        }
                        HorizonAttrMode::RmsWindow { half_window } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            let mut ss = 0.0f64;
                            for &s in &trc[a..=b] {
                                ss += (s as f64) * (s as f64);
                            }
                            (ss / (b - a + 1) as f64).sqrt() as f32
                        }
                        HorizonAttrMode::MaxAbsWindow { half_window } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            trc[a..=b].iter().fold(0.0f32, |m, &s| m.max(s.abs()))
                        }
                        HorizonAttrMode::MeanPositive { half_window } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            let mut sum = 0.0f32;
                            let cnt = (b - a + 1).max(1) as f32;
                            for &s in &trc[a..=b] {
                                if s > 0.0 {
                                    sum += s;
                                }
                            }
                            sum / cnt
                        }
                        HorizonAttrMode::MaxPositive { half_window } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            trc[a..=b].iter().copied().fold(f32::NEG_INFINITY, f32::max)
                        }
                        HorizonAttrMode::MinNegative { half_window } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            trc[a..=b].iter().copied().fold(f32::INFINITY, f32::min)
                        }
                        HorizonAttrMode::ReflectionIntensity {
                            half_window,
                            dt_ms_x10,
                        } => {
                            let c = z_rel.round() as usize;
                            let a = c.saturating_sub(half_window);
                            let b = (c + half_window).min(trc.len() - 1);
                            let sum: f32 = trc[a..=b].iter().sum();
                            let cnt = (b - a + 1).max(1) as f32;
                            let dt = (dt_ms_x10 as f32 * 0.1).max(0.1);
                            (sum / cnt) * dt
                        }
                    };
                    vals[il * n_xl + xl] = v;
                }
            }
        }
    }
    Ok(HorizonAttributeMap::from_grid(
        format!("{} · {}", horizon.name, mode.label()),
        "amp",
        n_il,
        n_xl,
        vals,
        matches!(
            mode,
            HorizonAttrMode::Amplitude
                | HorizonAttrMode::MaxPositive { .. }
                | HorizonAttrMode::MinNegative { .. }
                | HorizonAttrMode::ReflectionIntensity { .. }
        ),
    ))
}

pub(crate) fn downsample_horizon_to_recon(
    h: &Horizon3D,
    strides: [usize; 3],
    recon_survey: &SurvInfo,
) -> Horizon3D {
    if strides == [1, 1, 1] {
        return h.clone();
    }
    let r_il = recon_survey.n_il();
    let r_xl = recon_survey.n_xl();
    let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
    dh.visible = h.visible;
    dh.surface_kind = h.surface_kind;
    dh.age_rank = h.age_rank;
    for ri in 0..r_il {
        let si = (ri * strides[0]).min(h.n_il.saturating_sub(1));
        for rx in 0..r_xl {
            let sx = (rx * strides[1]).min(h.n_xl.saturating_sub(1));
            if let Some(z) = h.get(si, sx) {
                dh.set(ri, rx, z / strides[2] as f32);
            }
        }
    }
    dh
}

pub(crate) fn lift_fault_to_full(flt: &mut FaultSurface, strides: [usize; 3], full: &SurvInfo) {
    if strides == [1, 1, 1] {
        return;
    }
    let max_i = (full.n_il().saturating_sub(1)) as f32;
    let max_x = (full.n_xl().saturating_sub(1)) as f32;
    let max_z = (full.n_z().saturating_sub(1)) as f32;
    for st in &mut flt.sticks {
        for p in &mut st.points {
            p[0] = (p[0] * strides[0] as f32).clamp(0.0, max_i);
            p[1] = (p[1] * strides[1] as f32).clamp(0.0, max_x);
            p[2] = (p[2] * strides[2] as f32).clamp(0.0, max_z);
        }
    }
}

pub(crate) fn lift_structure_to_full(st: &mut GeologicalStructure, strides: [usize; 3], full: &SurvInfo) {
    if strides == [1, 1, 1] {
        return;
    }
    let lim = [
        full.n_il().saturating_sub(1),
        full.n_xl().saturating_sub(1),
        full.n_z().saturating_sub(1),
    ];
    for k in 0..3 {
        st.roi_min[k] = (st.roi_min[k] * strides[k]).min(lim[k]);
        st.roi_max[k] = (st.roi_max[k] * strides[k] + strides[k].saturating_sub(1)).min(lim[k]);
        st.focus_grid[k] = (st.focus_grid[k] * strides[k]).min(lim[k]);
    }
    for m in &mut st.members {
        if let GeometryRef::RoiBox { min, max } = m {
            *min = st.roi_min;
            *max = st.roi_max;
        }
    }
}

pub(crate) fn lift_geobody_to_full(gb: &mut Geobody3D, strides: [usize; 3], full: &SurvInfo) {
    if strides == [1, 1, 1] {
        return;
    }
    let lim = [
        full.n_il().saturating_sub(1),
        full.n_xl().saturating_sub(1),
        full.n_z().saturating_sub(1),
    ];
    for k in 0..3 {
        gb.bbox_min[k] = (gb.bbox_min[k] * strides[k]).min(lim[k]);
        gb.bbox_max[k] = (gb.bbox_max[k] * strides[k] + strides[k].saturating_sub(1)).min(lim[k]);
        gb.centroid_grid[k] = (gb.centroid_grid[k] * strides[k] as f32).min(lim[k] as f32);
    }
    gb.voxels
        .lift_strided(strides, [lim[0] as u32, lim[1] as u32, lim[2] as u32]);
}

fn lift_polygon_to_full(poly: &mut Polygon3D, strides: [usize; 3], full: &SurvInfo) {
    if strides == [1, 1, 1] {
        return;
    }
    let max_i = (full.n_il().saturating_sub(1)) as f32;
    let max_x = (full.n_xl().saturating_sub(1)) as f32;
    let max_z = (full.n_z().saturating_sub(1)) as f32;
    for v in &mut poly.vertices {
        v[0] = (v[0] * strides[0] as f32).clamp(0.0, max_i);
        v[1] = (v[1] * strides[1] as f32).clamp(0.0, max_x);
        v[2] = (v[2] * strides[2] as f32).clamp(0.0, max_z);
    }
}

/// Bilinearly upsample a reconnaissance `Horizon3D` back to full survey dimensions while
/// strictly respecting unpicked/termination boundaries (never interpolates across NaN gaps!).
pub(crate) fn lift_horizon_to_full(src: Horizon3D, strides: [usize; 3], full: &SurvInfo) -> Horizon3D {
    if strides == [1, 1, 1] {
        return src;
    }
    let f_il = full.n_il();
    let f_xl = full.n_xl();
    let max_z = (full.n_z().saturating_sub(1)) as f32;
    let mut dst = Horizon3D::new(src.name.clone(), f_il, f_xl, src.color);
    dst.visible = src.visible;
    dst.color_by_depth = src.color_by_depth;
    dst.color_mode = src.color_mode;
    dst.surface_kind = src.surface_kind;
    dst.age_rank = src.age_rank;
    dst.termination_labels = src.termination_labels.clone();
    dst.ensure_metadata_grids();

    for s in &src.seeds {
        dst.seeds.push(SeedPoint {
            il_idx: (s.il_idx * strides[0]).min(f_il.saturating_sub(1)),
            xl_idx: (s.xl_idx * strides[1]).min(f_xl.saturating_sub(1)),
            z_idx: (s.z_idx * strides[2] as f32).clamp(0.0, max_z),
        });
    }

    let r_il = src.n_il;
    let r_xl = src.n_xl;
    let has_term = src.termination_grid.len() == r_il * r_xl;
    let has_conf = src.confidence_grid.len() == r_il * r_xl;
    let cr_weights = |t: f32| -> [f32; 4] {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            -0.5 * t + t2 - 0.5 * t3,
            1.0 - 2.5 * t2 + 1.5 * t3,
            0.5 * t + 2.0 * t2 - 1.5 * t3,
            -0.5 * t2 + 0.5 * t3,
        ]
    };

    for il in 0..f_il {
        let fi = il as f32 / strides[0] as f32;
        let i0 = (fi.floor() as usize).min(r_il.saturating_sub(1));
        let i1 = (i0 + 1).min(r_il.saturating_sub(1));
        let wi = (fi - i0 as f32).clamp(0.0, 1.0);
        for xl in 0..f_xl {
            let fx = xl as f32 / strides[1] as f32;
            let x0 = (fx.floor() as usize).min(r_xl.saturating_sub(1));
            let x1 = (x0 + 1).min(r_xl.saturating_sub(1));
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);

            let didx = il * f_xl + xl;
            let z00 = src.z_grid[i0 * r_xl + x0];
            let z10 = src.z_grid[i1 * r_xl + x0];
            let z01 = src.z_grid[i0 * r_xl + x1];
            let z11 = src.z_grid[i1 * r_xl + x1];

            if z00.is_finite() && z10.is_finite() && z01.is_finite() && z11.is_finite() {
                // Only interpolate smooth quads (never bridge across a sharp fault throw!)
                let z_min = z00.min(z10).min(z01).min(z11);
                let z_max = z00.max(z10).max(z01).max(z11);
                if z_max - z_min <= 4.5 {
                    // C1-smooth Catmull-Rom bicubic interpolation eliminates stride×stride slope seams!
                    let mut z_interp = (1.0 - wi) * (1.0 - wx) * z00
                        + wi * (1.0 - wx) * z10
                        + (1.0 - wi) * wx * z01
                        + wi * wx * z11;
                    if r_il >= 4 && r_xl >= 4 {
                        let ri = [
                            i0.saturating_sub(1),
                            i0,
                            i1,
                            (i0 + 2).min(r_il - 1),
                        ];
                        let cx = [
                            x0.saturating_sub(1),
                            x0,
                            x1,
                            (x0 + 2).min(r_xl - 1),
                        ];
                        let mut ok16 = true;
                        let mut lo16 = f32::INFINITY;
                        let mut hi16 = f32::NEG_INFINITY;
                        let mut patch = [[0.0f32; 4]; 4];
                        for r in 0..4 {
                            let roff = ri[r] * r_xl;
                            for c in 0..4 {
                                let v = src.z_grid[roff + cx[c]];
                                if !v.is_finite() {
                                    ok16 = false;
                                    break;
                                }
                                lo16 = lo16.min(v);
                                hi16 = hi16.max(v);
                                patch[r][c] = v;
                            }
                            if !ok16 {
                                break;
                            }
                        }
                        if ok16 && (hi16 - lo16) <= 6.5 {
                            let w_x = cr_weights(wx);
                            let w_i = cr_weights(wi);
                            let mut sum = 0.0f32;
                            for r in 0..4 {
                                let row_v = patch[r][0] * w_x[0]
                                    + patch[r][1] * w_x[1]
                                    + patch[r][2] * w_x[2]
                                    + patch[r][3] * w_x[3];
                                sum += row_v * w_i[r];
                            }
                            let pad = (z_max - z_min) * 0.14;
                            z_interp = sum.clamp(z_min - pad, z_max + pad);
                        }
                    }
                    dst.z_grid[didx] = (z_interp * strides[2] as f32).clamp(0.0, max_z);
                    dst.provenance_grid[didx] = PickProvenance::Tracked;
                    if has_conf {
                        dst.confidence_grid[didx] = src.confidence_grid[i0 * r_xl + x0];
                    }
                    continue;
                }
            }
            // Nearest-cell fallback for picked boundary or termination classification
            let ni = if wi < 0.5 { i0 } else { i1 };
            let nx = if wx < 0.5 { x0 } else { x1 };
            let sidx = ni * r_xl + nx;
            if src.z_grid[sidx].is_finite() {
                dst.z_grid[didx] = (src.z_grid[sidx] * strides[2] as f32).clamp(0.0, max_z);
                dst.provenance_grid[didx] = PickProvenance::Tracked;
                if has_conf {
                    dst.confidence_grid[didx] = src.confidence_grid[sidx];
                }
            } else if has_term {
                dst.termination_grid[didx] = src.termination_grid[sidx];
                dst.termination_ref_ids[didx] = src.termination_ref_ids[sidx];
            }
        }
    }
    // Keep termination labels strictly on the 1-cell-wide boundary immediately adjacent to picked
    // cells (prevents stride^2 inflation of termination counts when lifting recon grids!)
    if has_term {
        let mut thin_term = vec![seis_interp::TerminationKind::None; f_il * f_xl];
        let mut thin_ref = vec![0u16; f_il * f_xl];
        for il in 0..f_il {
            for xl in 0..f_xl {
                let didx = il * f_xl + xl;
                if dst.z_grid[didx].is_finite() || dst.termination_grid[didx] == seis_interp::TerminationKind::None {
                    continue;
                }
                let mut adj_picked = false;
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if di == 0 && dx == 0 {
                            continue;
                        }
                        let qi = il as isize + di;
                        let qx = xl as isize + dx;
                        if qi >= 0
                            && qx >= 0
                            && (qi as usize) < f_il
                            && (qx as usize) < f_xl
                            && dst.z_grid[qi as usize * f_xl + qx as usize].is_finite()
                        {
                            adj_picked = true;
                            break;
                        }
                    }
                    if adj_picked {
                        break;
                    }
                }
                if adj_picked {
                    thin_term[didx] = dst.termination_grid[didx];
                    thin_ref[didx] = dst.termination_ref_ids[didx];
                }
            }
        }
        dst.termination_grid = thin_term.into();
        dst.termination_ref_ids = thin_ref.into();
    }
    dst
}

fn resolve_input_volume<'a>(
    req: &OperatorRequest,
    ws: &'a WorkspaceReadView,
    port_key: &str,
    default_role: Option<VolumeRole>,
) -> Result<&'a seis_io::VolumeEntry, OpError> {
    if let Some(b) = req.inputs.get(port_key) {
        match b {
            InputBinding::Volume { id } => {
                return ws
                    .volume_by_id(VolumeId(*id))
                    .ok_or_else(|| OpError::MissingInput(format!("{port_key} (id={id})")));
            }
            InputBinding::VolumeName { name } => {
                return ws
                    .volume_by_name(name)
                    .ok_or_else(|| OpError::MissingInput(format!("{port_key} ('{name}')")));
            }
            _ => {}
        }
    }
    if let Some(role) = default_role
        && let Some(e) = ws.volume_by_role(role)
    {
        return Ok(e);
    }
    ws.active_volume()
        .or_else(|| ws.primary_raw_volume())
        .ok_or_else(|| OpError::MissingInput(port_key.into()))
}

// =================================================================================================
// 1. Amplitude Spectrum QC (`seis.qc.spectrum`)
// =================================================================================================

pub struct SpectrumQcOperator {
    descriptor: OperatorDescriptor,
}

impl SpectrumQcOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.spectrum"),
                version: 1,
                name: "Amplitude Spectrum QC".into(),
                category: OperatorCategory::QualityControl,
                description: "Measures dominant frequency, usable -15 dB bandwidth, octave span, DC leakage, and optimal non-harmonic RGB frequencies.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Spectrum Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["spectrum_qc".into(), "run_spectrum_qc".into()],
                doc: None,
            },
        }
    }
}

impl Default for SpectrumQcOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for SpectrumQcOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let entry = resolve_input_volume(req, ws, "seismic", None)?;
        let load_scope = ctx.scope(0.0, 0.5, format!("Reading {} for Spectrum QC", entry.meta.name));
        let recon = read_recon_volume_full_z(entry.store.as_ref(), &ws.survey, 2_500_000, ctx)?;
        ctx.check_cancelled()?;
        load_scope.finish();

        let fft_scope = ctx.scope(0.5, 1.0, "Computing Amplitude Spectrum FFT");
        let spec = compute_amplitude_spectrum(&recon.brick, recon.survey.z.step.max(1.0));
        ctx.check_cancelled()?;
        fft_scope.finish();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Dom {:.1} Hz, BW {:.1}-{:.1} Hz ({:.2} oct), DC {:.1}%",
            spec.dominant_freq_hz,
            spec.bandwidth_low_hz,
            spec.bandwidth_high_hz,
            spec.octave_bandwidth,
            spec.dc_ratio * 100.0
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(format!("Spectrum QC: {}", delta.provenance_summary)),
            canvas_summary: Some(format!(
                "Spectrum QC dom {:.1} Hz ({ms:.0} ms)",
                spec.dominant_freq_hz
            )),
            ..Default::default()
        };
        delta.report_json = json!({
            "volume": entry.meta.name,
            "dominant_freq_hz": spec.dominant_freq_hz,
            "bandwidth_low_hz": spec.bandwidth_low_hz,
            "bandwidth_high_hz": spec.bandwidth_high_hz,
            "octave_bandwidth": spec.octave_bandwidth,
            "dc_ratio": spec.dc_ratio,
            "dc_leakage_warning": spec.dc_ratio > 0.15,
            "suggested_rgb_spread_hz": spec.suggested_rgb_spread_hz,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 2. Horizon Integrity Oracle (`seis.qc.verify_horizon`)
// =================================================================================================

pub struct VerifyHorizonOracleOperator {
    descriptor: OperatorDescriptor,
}

impl VerifyHorizonOracleOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.verify_horizon"),
                version: 1,
                name: "Horizon Integrity Oracle QC".into(),
                category: OperatorCategory::QualityControl,
                description: "Quantifies horizon spatial coverage, neighbor waveform correlation (cycle-skips), stratigraphic crossings, and well-marker misties.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Oracle Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![ParamSpec::string("horizon_name", "Horizon Name", "", true)],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["verify_horizon".into(), "verify_horizon_oracle".into()],
                doc: None,
            },
        }
    }
}

impl Default for VerifyHorizonOracleOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for VerifyHorizonOracleOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let hor = find_horizon_in_req(req, ws)?;
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let recon = read_recon_volume(raw.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;
        let eval_hor = downsample_horizon_to_recon(hor, recon.strides, &recon.survey);
        let others: Vec<Horizon3D> = ws
            .horizons
            .iter()
            .filter(|h| !h.name.eq_ignore_ascii_case(&hor.name))
            .map(|h| downsample_horizon_to_recon(h, recon.strides, &recon.survey))
            .collect();
        let rep = verify_horizon_oracle(&eval_hor, &recon.brick, &recon.survey, &ws.wells, &others);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Horizon QC '{}': score {:.2}, cov {:.1}%, r={:.2} ({})",
            rep.horizon_name,
            rep.quality_score,
            rep.coverage_pct,
            rep.mean_neighbor_corr,
            if rep.passed { "PASS" } else { "WARN" }
        );
        delta.report_json = serde_json::to_value(&rep).unwrap_or_else(|_| json!({ "ok": true }));
        delta.horizon_oracle = Some(rep);
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        Ok(delta)
    }
}

// =================================================================================================
// 3. Well-to-Seismic Tie Oracle (`seis.qc.verify_well_tie`)
// =================================================================================================

pub struct VerifyWellTieOracleOperator {
    descriptor: OperatorDescriptor,
}

impl VerifyWellTieOracleOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.verify_well_tie"),
                version: 1,
                name: "Well-to-Seismic Tie Oracle QC".into(),
                category: OperatorCategory::QualityControl,
                description: "Computes AI/reflectivity synthetic seismogram along a wellbore and measures optimal lag and tie correlation against 3D seismic.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "well".into(),
                    label: "Well".into(),
                    kind: PortKind::Well,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Well Tie Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("well_name", "Well Name", "", true),
                    ParamSpec::float("wavelet_hz", "Ricker Wavelet", 28.0, 8.0, 80.0).with_unit("Hz"),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["verify_well_tie".into(), "well_tie_oracle".into()],
                doc: None,
            },
        }
    }
}

impl Default for VerifyWellTieOracleOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for VerifyWellTieOracleOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let found = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        };
        if found.is_none() {
            return Err(OpError::MissingInput("well".into()));
        }
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let well = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        }
        .ok_or_else(|| OpError::MissingInput("well".into()))?;
        let wavelet_hz = p.get_f32("wavelet_hz", 28.0).clamp(8.0, 80.0);
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let (brick, local_survey, local_well) =
            read_well_local_brick(raw.store.as_ref(), &ws.survey, well);
        ctx.check_cancelled()?;
        let rep = compute_well_tie_oracle(&local_well, &brick, &local_survey, wavelet_hz);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Well-Tie '{}': |r|={:.2}, lag {:+} samp ({})",
            rep.well_name,
            rep.best_corr,
            rep.best_lag_samples,
            if rep.passed { "PASS" } else { "WARN" }
        );
        delta.report_json = serde_json::to_value(&rep).unwrap_or_else(|_| json!({ "ok": true }));
        delta.well_tie_oracle = Some(rep);
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        Ok(delta)
    }
}

// =================================================================================================
// 4. RGT Monotonicity & Flatness Oracle (`seis.qc.verify_rgt`)
// =================================================================================================

pub struct VerifyRgtOracleOperator {
    descriptor: OperatorDescriptor,
}

impl VerifyRgtOracleOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.verify_rgt"),
                version: 1,
                name: "RGT Monotonicity & Flatness Oracle".into(),
                category: OperatorCategory::QualityControl,
                description: "Streams through an RGT volume out-of-core to verify vertical monotonicity and horizon flatness.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec::volume("rgt", "RGT Volume").optional_port()],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "RGT Oracle Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["verify_rgt".into(), "verify_rgt_oracle".into()],
                doc: None,
            },
        }
    }
}

impl Default for VerifyRgtOracleOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for VerifyRgtOracleOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        if !req.inputs.contains_key("rgt") && ws.paired_rgt_for(ws.active_volume_id).is_none() {
            return Err(OpError::MissingInput("No RGT volume registered".into()));
        }
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let entry = if req.inputs.contains_key("rgt") {
            resolve_input_volume(req, ws, "rgt", Some(VolumeRole::RelativeGeologicTime))?
        } else {
            ws.paired_rgt_for(ws.active_volume_id)
                .ok_or_else(|| OpError::MissingInput("No RGT volume registered".into()))?
        };
        let rep = run_with_atomic_bridge(ctx, "Verifying RGT Oracle", |cb, pu| {
            verify_rgt_oracle_store(entry.store.as_ref(), &ws.horizons, Some(cb), Some(pu))
        })?;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "RGT Oracle: score {:.2}, violations {:.2}% ({})",
            rep.quality_score,
            rep.monotonicity_violation_pct,
            if rep.passed { "PASS" } else { "WARN" }
        );
        delta.report_json = serde_json::to_value(&rep).unwrap_or_else(|_| json!({ "ok": true }));
        delta.rgt_oracle = Some(rep);
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        delta.ui_hints.canvas_summary = Some(format!("RGT Oracle ({ms:.0} ms)"));
        Ok(delta)
    }
}

// =================================================================================================
// 5. 1D Frequency-Sweep Forward Model (`seis.qc.frequency_sweep`)
// =================================================================================================

pub struct FrequencyForwardModelOperator {
    descriptor: OperatorDescriptor,
}

impl FrequencyForwardModelOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.frequency_sweep"),
                version: 1,
                name: "Frequency-Sweep Forward Model".into(),
                category: OperatorCategory::QualityControl,
                description: "Sweeps Ricker wavelet frequencies at a wellbore to quantify thin-bed tuning and Type A/B/C resolvability limits.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "well".into(),
                    label: "Well".into(),
                    kind: PortKind::Well,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Sweep Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("well_name", "Well Name", "", true),
                    ParamSpec::float("freq_min_hz", "Min Freq", 10.0, 5.0, 90.0).with_unit("Hz"),
                    ParamSpec::float("freq_max_hz", "Max Freq", 60.0, 15.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("step_hz", "Freq Step", 5.0, 1.0, 20.0).with_unit("Hz"),
                    ParamSpec::int("window_half_samples", "Window Half", 16, 4, 128),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["frequency_sweep".into(), "frequency_forward_model".into()],
                doc: None,
            },
        }
    }
}

impl Default for FrequencyForwardModelOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for FrequencyForwardModelOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let found = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        };
        if found.is_none() {
            return Err(OpError::MissingInput("well".into()));
        }
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let wname = p.get_str("well_name", "");
        let well = if !wname.trim().is_empty() {
            ws.well_by_name(wname)
        } else {
            ws.wells.first()
        }
        .ok_or_else(|| OpError::MissingInput("well".into()))?;
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let (brick, local_survey, local_well) =
            read_well_local_brick(raw.store.as_ref(), &ws.survey, well);
        ctx.check_cancelled()?;
        let rep = run_frequency_sweep_forward_model(
            &local_well,
            &brick,
            &local_survey,
            p.get_f32("freq_min_hz", 10.0),
            p.get_f32("freq_max_hz", 60.0),
            p.get_f32("step_hz", 5.0),
            None,
            p.get_usize("window_half_samples", 16),
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Frequency Sweep '{}': optimal tie {:.1} Hz, tuning peak {:.1} Hz",
            rep.well_name, rep.optimal_tie_freq_hz, rep.tuning_peak_freq_hz
        );
        delta.report_json = serde_json::to_value(&rep).unwrap_or_else(|_| json!({ "ok": true }));
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        Ok(delta)
    }
}

// =================================================================================================
// 6. Make Horizon Surface (Biharmonic Hole Seal) (`seis.interp.make_surface`)
// =================================================================================================

pub struct MakeHorizonSurfaceOperator {
    descriptor: OperatorDescriptor,
}

impl MakeHorizonSurfaceOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.make_surface"),
                version: 1,
                name: "Make Surface (Biharmonic Seal)".into(),
                category: OperatorCategory::Surface,
                description: "Despikes cycle-skips and seals horizon tracking holes via fault-aware Tensioned Biharmonic Minimum Curvature (∇⁴z = 0).".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Sealed Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name", "", true),
                    ParamSpec::int("max_radius", "Max Fill Radius (0=auto)", 0, 0, 128),
                    ParamSpec::bool("snap_to_seismic", "Snap Filled Cells", false),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["make_surface".into(), "make_horizon_surface".into()],
                doc: None,
            },
        }
    }
}

impl Default for MakeHorizonSurfaceOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for MakeHorizonSurfaceOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let mut hor = find_horizon_in_req(req, ws)?.clone();
        let h_name = hor.name.clone();
        let before = hor.pick_count();
        let raw = ws
            .primary_raw_volume()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let snap = p.get_bool("snap_to_seismic", false);
        let full_ok = ws.survey.total_samples() <= 16_000_000;
        let brick = if snap && full_ok {
            raw.store.read_brick(TrcKeyZSampling::full(&ws.survey))
        } else {
            VolumeBrick::zeros(1, 1, 1)
        };
        ctx.check_cancelled()?;

        let r_param = p.get_usize("max_radius", 0);
        let max_radius = if r_param > 0 {
            r_param
        } else {
            (ws.survey.n_il().max(ws.survey.n_xl()) / 3).clamp(16, 48)
        };
        let scope = ctx.scope(0.2, 1.0, format!("Make Surface '{h_name}'"));
        let after = HorizonTracker::make_surface(
            &brick,
            &mut hor,
            &ws.faults,
            &TrackerConfig::default(),
            max_radius,
            snap && full_ok,
        );
        ctx.check_cancelled()?;
        scope.finish();

        let filled = after.saturating_sub(before);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.elapsed_ms = ms;
        delta.provenance_summary =
            format!("Make Surface '{h_name}': sealed {filled} holes -> {after} traces ({ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            select_horizon_name: Some(h_name.clone()),
            toast_message: Some(delta.provenance_summary.clone()),
            ..Default::default()
        };
        delta.report_json = json!({
            "horizon": h_name,
            "picks_before": before,
            "picks_after": after,
            "holes_sealed": filled,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 7. Horizon Attribute Map Extraction (`seis.surface.horizon_attribute`)
// =================================================================================================

pub struct HorizonAttributeMapOperator {
    descriptor: OperatorDescriptor,
}

impl HorizonAttributeMapOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.surface.horizon_attribute"),
                version: 1,
                name: "Extract Horizon Attribute Map".into(),
                category: OperatorCategory::Surface,
                description: "Samples amplitude, RMS window, max-abs, polarity peaks/troughs, or reflection intensity along an interpreted horizon.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![
                    PortSpec::volume("seismic", "Volume").optional_port(),
                    PortSpec {
                        key: "horizon".into(),
                        label: "Horizon".into(),
                        kind: PortKind::Horizon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Attribute Map Stats".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name", "", true),
                    ParamSpec::enumeration(
                        "mode",
                        "Extraction Mode",
                        "rms_window",
                        vec![
                            EnumChoice::new("amplitude", "Instantaneous Amplitude"),
                            EnumChoice::new("rms_window", "RMS Window"),
                            EnumChoice::new("max_abs_window", "Max |Amplitude|"),
                            EnumChoice::new("mean_positive", "Mean Positive"),
                            EnumChoice::new("max_positive", "Max Positive"),
                            EnumChoice::new("min_negative", "Min Negative"),
                            EnumChoice::new("reflection_intensity", "Reflection Intensity"),
                        ],
                    ),
                    ParamSpec::int("half_window", "Half Window", 4, 1, 32).with_unit("samples"),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["horizon_attribute".into(), "extract_horizon_attribute".into()],
                doc: None,
            },
        }
    }
}

impl Default for HorizonAttributeMapOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for HorizonAttributeMapOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        let _ = find_horizon_in_req(req, ws)?;
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let hor = find_horizon_in_req(req, ws)?;
        let vol = resolve_input_volume(req, ws, "seismic", None)?;
        let hw = p.get_usize("half_window", 4).clamp(1, 32);
        let dt_x10 = (ws.survey.z.step * 10.0).round().clamp(1.0, 500.0) as u16;
        let mode = match p.get_str("mode", "rms_window") {
            "amplitude" => HorizonAttrMode::Amplitude,
            "max_abs_window" => HorizonAttrMode::MaxAbsWindow { half_window: hw },
            "mean_positive" => HorizonAttrMode::MeanPositive { half_window: hw },
            "max_positive" => HorizonAttrMode::MaxPositive { half_window: hw },
            "min_negative" => HorizonAttrMode::MinNegative { half_window: hw },
            "reflection_intensity" => HorizonAttrMode::ReflectionIntensity {
                half_window: hw,
                dt_ms_x10: dt_x10,
            },
            _ => HorizonAttrMode::RmsWindow { half_window: hw },
        };
        let map = extract_horizon_attribute_streaming_store(
            vol.store.as_ref(),
            &ws.survey,
            hor,
            mode,
            ctx,
        )?;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Extracted {} on '{}' ({} cells, min={:.3}, max={:.3}, mean={:.3})",
            mode.label(),
            hor.name,
            map.valid_count,
            map.min,
            map.max,
            map.mean
        );
        delta.report_json = json!({
            "name": map.name,
            "horizon": hor.name,
            "mode": mode.label(),
            "valid_count": map.valid_count,
            "min": map.min,
            "max": map.max,
            "mean": map.mean,
            "elapsed_ms": ms,
        });
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        Ok(delta)
    }
}

// =================================================================================================
// 8. Horizon Isopach / Isochore Thickness Map (`seis.surface.isopach`)
// =================================================================================================

pub struct HorizonIsopachOperator {
    descriptor: OperatorDescriptor,
}

impl HorizonIsopachOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.surface.isopach"),
                version: 1,
                name: "Compute Horizon Isopach / Isochore".into(),
                category: OperatorCategory::Surface,
                description: "Computes vertical thickness (lower - upper) in physical survey units and counts stratigraphic crossings.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Isopach Stats".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("upper_horizon", "Upper Horizon", "", true),
                    ParamSpec::string("lower_horizon", "Lower Horizon", "", true),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["isopach".into(), "compute_isopach".into()],
                doc: None,
            },
        }
    }
}

impl Default for HorizonIsopachOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for HorizonIsopachOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &OperatorRequest, ws: &WorkspaceReadView) -> Result<(), OpError> {
        let _ = req.params.resolve_against(&self.descriptor.params)?;
        if ws.horizons.len() < 2 {
            return Err(OpError::MissingInput(
                "At least 2 horizons are required to compute an isopach".into(),
            ));
        }
        Ok(())
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        _ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let u_name = p.get_str("upper_horizon", "");
        let l_name = p.get_str("lower_horizon", "");
        let upper = if !u_name.trim().is_empty() {
            ws.horizon_by_name(u_name)
                .ok_or_else(|| OpError::MissingInput(format!("upper horizon '{u_name}'")))?
        } else {
            ws.horizons
                .first()
                .ok_or_else(|| OpError::MissingInput("upper horizon".into()))?
        };
        let lower = if !l_name.trim().is_empty() {
            ws.horizon_by_name(l_name)
                .ok_or_else(|| OpError::MissingInput(format!("lower horizon '{l_name}'")))?
        } else {
            ws.horizons
                .get(1)
                .ok_or_else(|| OpError::MissingInput("lower horizon".into()))?
        };
        let (map, crossings) = compute_isopach(upper, lower, &ws.survey);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Isopach ({} - {}): mean {:.1} {}, range [{:.1}, {:.1}], {} crossing(s)",
            lower.name, upper.name, map.mean, map.unit, map.min, map.max, crossings
        );
        delta.report_json = json!({
            "upper": upper.name,
            "lower": lower.name,
            "unit": map.unit,
            "valid_count": map.valid_count,
            "min": map.min,
            "max": map.max,
            "mean": map.mean,
            "crossings": crossings,
            "elapsed_ms": ms,
        });
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        Ok(delta)
    }
}

// =================================================================================================
// 9. Automatic 3D Fault Surface Extraction (`seis.detect.extract_faults`)
// =================================================================================================

pub struct ExtractFaultSurfacesOperator {
    descriptor: OperatorDescriptor,
}

impl ExtractFaultSurfacesOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.extract_faults"),
                version: 1,
                name: "Auto-Extract 3D Fault Surfaces".into(),
                category: OperatorCategory::Detection,
                description: "Extracts editable 3D fault stick surfaces and linked GeologicalStructures via ridge thinning, connected components, and strike PCA.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("coherence", "Coherence / Discontinuity").optional_port()],
                outputs: vec![PortSpec {
                    key: "faults".into(),
                    label: "Fault Surfaces".into(),
                    kind: PortKind::FaultSet,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::bool("low_is_fault", "Low Values = Fault (Coherence)", true),
                    ParamSpec::float("sigma", "Threshold Sigma", 1.35, 0.5, 4.0),
                    ParamSpec::int("min_voxels", "Min Voxels", 40, 8, 5000),
                    ParamSpec::int("min_z_span", "Min Z Span", 5, 3, 200),
                    ParamSpec::int("max_faults", "Max Faults", 6, 1, 24),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["extract_faults".into(), "extract_fault_surfaces".into()],
                doc: None,
            },
        }
    }
}

impl Default for ExtractFaultSurfacesOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for ExtractFaultSurfacesOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let load_scope = ctx.scope(0.0, 0.45, "Computing multi-attribute fault likelihood & dip");
        let raw_entry = ws
            .volume_by_role(VolumeRole::SeismicRaw)
            .or_else(|| resolve_input_volume(req, ws, "coherence", None).ok());
        let Some(raw_entry) = raw_entry else {
            return Err(OpError::MissingInput("No seismic or coherence volume found".into()));
        };
        let recon = read_recon_volume(raw_entry.store.as_ref(), &ws.survey, 2_500_000, ctx)?;
        ctx.check_cancelled()?;
        let dip = compute_structure_tensor_dip(&recon.brick, &DipConfig::default());
        ctx.check_cancelled()?;

        // Try Hale (2013) oriented FaultLikelihood with fast 8x3 recon orientation grid
        let fl_params = ParamMap::new()
            .with("strike_steps", seis_ops::ParamValue::Int(8))
            .with("dip_steps", seis_ops::ParamValue::Int(3));
        let fl_outs = eval_brick_kernel_in_mem(
            &FaultLikelihoodKernel::new(),
            &[&recon.brick],
            &fl_params,
            &recon.survey,
            ctx,
        )
        .ok();
        load_scope.finish();

        let ext_scope = ctx.scope(0.45, 1.0, "Extracting & verifying bedding-separated 3D faults");
        let mut f_in = OrientedFaultInputs::new(&recon.brick);
        f_in.coherence = Some(&dip.coherence);
        f_in.dip_il = Some(&dip.dip_il);
        f_in.dip_xl = Some(&dip.dip_xl);
        if let Some(ref flv) = fl_outs
            && flv.len() >= 3
        {
            f_in.fault_likelihood = Some(&flv[0]);
            f_in.fault_strike_deg = Some(&flv[1]);
            f_in.fault_dip_deg = Some(&flv[2]);
        }

        let oriented = extract_fault_surfaces_oriented(
            &f_in,
            &recon.survey,
            &FaultExtractParams {
                threshold: None,
                low_is_fault: p.get_bool("low_is_fault", true),
                sigma: p.get_f32("sigma", 1.35),
                min_voxels: p.get_usize("min_voxels", 40),
                min_z_span: p.get_usize("min_z_span", 5),
                max_faults: p.get_usize("max_faults", 6),
                start_structure_id: ws.next_structure_id(),
                volume_label: raw_entry.meta.name.clone(),
            },
        );
        ctx.check_cancelled()?;
        ext_scope.finish();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let n = oriented.accepted.len();
        let rejected_cnt = oriented.rejected_diagnostics.len();
        let mut names = Vec::with_capacity(n);
        for (mut flt, mut st, _) in oriented.accepted {
            lift_fault_to_full(&mut flt, recon.strides, &ws.survey);
            lift_structure_to_full(&mut st, recon.strides, &ws.survey);
            names.push(flt.name.clone());
            delta.upsert_faults.push(flt);
            delta.upsert_structures.push(st);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Extracted {n} verified fault surface(s) ({rejected_cnt} non-fault candidate(s) rejected, {ms:.0} ms)"
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("Verified {n} faults ({rejected_cnt} rejected, {ms:.0} ms)")),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({
            "fault_count": n,
            "rejected_candidates": rejected_cnt,
            "rejected_diagnostics": oriented.rejected_diagnostics,
            "fault_names": names,
            "recon_strides": recon.strides,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 10. Multi-Attribute Salt Diapir Detector (`seis.detect.salt_diapirs`)
// =================================================================================================

pub struct DetectSaltDiapirsOperator {
    descriptor: OperatorDescriptor,
}

impl DetectSaltDiapirsOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.salt_diapirs"),
                version: 1,
                name: "Detect Salt Diapirs (3D)".into(),
                category: OperatorCategory::Detection,
                description: "Detects chaotic, low-reflectivity columnar salt diapirs with flanking dip pull-up verification.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("seismic", "Seismic").optional_port(),
                    PortSpec::volume("coherence", "Coherence").optional_port(),
                    PortSpec::volume("dip_mag", "Dip Magnitude").optional_port(),
                ],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Salt Bodies".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::int("min_voxels", "Min Voxels", 36, 12, 10000),
                    ParamSpec::int("max_bodies", "Max Diapirs", 3, 1, 16),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["detect_salt".into(), "detect_salt_diapirs".into()],
                doc: None,
            },
        }
    }
}

impl Default for DetectSaltDiapirsOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for DetectSaltDiapirsOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let recon = read_recon_volume(raw.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;
        let coh_b = ws
            .volume_by_role(VolumeRole::StructureCoherence)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));
        let dip_b = ws
            .volume_by_role(VolumeRole::DipMagnitude)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));
        ctx.check_cancelled()?;

        let found = detect_salt_diapirs(
            &recon.brick,
            coh_b.as_ref(),
            dip_b.as_ref(),
            &recon.survey,
            p.get_usize("min_voxels", 36),
            p.get_usize("max_bodies", 3),
            ws.next_geobody_id(),
            ws.next_structure_id(),
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n = found.len();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        for (mut gb, mut st) in found {
            lift_geobody_to_full(&mut gb, recon.strides, &ws.survey);
            lift_structure_to_full(&mut st, recon.strides, &ws.survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!("Detected {n} salt diapir candidate(s) ({ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({ "salt_count": n, "elapsed_ms": ms });
        Ok(delta)
    }
}

// =================================================================================================
// 11. Gas / Bright-Spot DHI Detector (`seis.detect.gas_dhi`)
// =================================================================================================

pub struct DetectGasDhiOperator {
    descriptor: OperatorDescriptor,
}

impl DetectGasDhiOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.gas_dhi"),
                version: 1,
                name: "Detect Gas / Bright-Spot DHIs".into(),
                category: OperatorCategory::Detection,
                description: "Detects high-amplitude bright spots with soft-kick polarity reversal, low-frequency shadow, and basal flat-spot QC.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Gas DHI Bodies".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::float("sigma_threshold", "Amplitude Sigma", 2.2, 1.2, 6.0),
                    ParamSpec::int("min_voxels", "Min Voxels", 18, 6, 5000),
                    ParamSpec::int("max_bodies", "Max Anomalies", 4, 1, 24),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["detect_gas_dhi".into(), "detect_gas".into()],
                doc: None,
            },
        }
    }
}

impl Default for DetectGasDhiOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for DetectGasDhiOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let recon = read_recon_volume(raw.store.as_ref(), &ws.survey, 12_000_000, ctx)?;
        ctx.check_cancelled()?;
        let dip_il = ws
            .volume_by_role(VolumeRole::DipInline)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));
        let dip_xl = ws
            .volume_by_role(VolumeRole::DipCrossline)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));
        let closures: Vec<Polygon3D> = ws
            .polygons
            .iter()
            .filter(|p| p.category.eq_ignore_ascii_case("Closure"))
            .cloned()
            .collect();
        let dhi_ctx = DhiDetectContext {
            dip_il: dip_il.as_ref(),
            dip_xl: dip_xl.as_ref(),
            closures: if recon.strides == [1, 1, 1] {
                &closures
            } else {
                &[]
            },
            include_hard_lithology: false,
        };

        let found = detect_gas_dhi_anomalies_gated(
            &recon.brick,
            None,
            None,
            &dhi_ctx,
            &recon.survey,
            p.get_f32("sigma_threshold", 2.2),
            p.get_usize("min_voxels", 18),
            p.get_usize("max_bodies", 4),
            ws.next_geobody_id(),
            ws.next_structure_id(),
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n = found.len();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        for (mut gb, mut st) in found {
            lift_geobody_to_full(&mut gb, recon.strides, &ws.survey);
            lift_structure_to_full(&mut st, recon.strides, &ws.survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!("Detected {n} gas DHI anomaly(ies) ({ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({ "gas_dhi_count": n, "elapsed_ms": ms });
        Ok(delta)
    }
}

// =================================================================================================
// 12. Structural Horizon Closures & Spill Points (`seis.detect.horizon_closures`)
// =================================================================================================

pub struct DetectHorizonClosuresOperator {
    descriptor: OperatorDescriptor,
}

impl DetectHorizonClosuresOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.horizon_closures"),
                version: 1,
                name: "Detect Structural Closures & Spill Points".into(),
                category: OperatorCategory::Detection,
                description: "Flood-fills structural highs on visible horizons to delineate closed 4-way/fault-bounded trap polygons, spill contours, and GRV.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: true,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                outputs: vec![PortSpec {
                    key: "closures".into(),
                    label: "Closure Polygons".into(),
                    kind: PortKind::Polygon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name (blank=all visible)", "", true),
                    ParamSpec::float("min_relief_samples", "Min Relief", 1.2, 0.4, 30.0).with_unit("samples"),
                    ParamSpec::int("min_cells", "Min Cells", 10, 6, 5000),
                    ParamSpec::int("max_closures", "Max Closures / Horizon", 4, 1, 20),
                ],
                execution: ExecutionHint::Surface2D,
                display: DisplayHints::default(),
                aliases: vec!["detect_closures".into(), "detect_horizon_closures".into()],
                doc: None,
            },
        }
    }
}

impl Default for DetectHorizonClosuresOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for DetectHorizonClosuresOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let hname = p.get_str("horizon_name", "");
        let targets: Vec<&Horizon3D> = if !hname.trim().is_empty() {
            vec![
                ws.horizon_by_name(hname)
                    .ok_or_else(|| OpError::MissingInput(format!("horizon '{hname}'")))?,
            ]
        } else {
            ws.horizons
                .iter()
                .filter(|h| h.visible && h.pick_count() >= 25)
                .collect()
        };
        if targets.is_empty() {
            return Err(OpError::MissingInput(
                "No visible interpreted horizon available for closure detection".into(),
            ));
        }

        let min_relief = p.get_f32("min_relief_samples", 1.2);
        let min_cells = p.get_usize("min_cells", 10);
        let max_closures = p.get_usize("max_closures", 4);
        let mut next_st = ws.next_structure_id();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        for hor in targets {
            ctx.check_cancelled()?;
            let found = detect_horizon_closures_with_faults(
                hor,
                &ws.faults,
                &ws.survey,
                min_relief,
                min_cells,
                max_closures,
                next_st,
            );
            next_st += found.len();
            for (poly, st) in found {
                delta.upsert_polygons.push(poly);
                delta.upsert_structures.push(st);
            }
        }
        let n = delta.upsert_polygons.len();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = ms;
        delta.provenance_summary = if n > 0 {
            format!("Detected {n} structural closure(s) with spill contours ({ms:.0} ms)")
        } else {
            "No closures exceeding relief threshold found".into()
        };
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: n > 0,
            ..Default::default()
        };
        delta.report_json = json!({ "closure_count": n, "elapsed_ms": ms });
        Ok(delta)
    }
}

// =================================================================================================
// 13. Connected-Component 3D Geobody Extraction (`seis.detect.extract_geobodies`)
// =================================================================================================

pub struct ExtractGeobodiesOperator {
    descriptor: OperatorDescriptor,
}

impl ExtractGeobodiesOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.extract_geobodies"),
                version: 1,
                name: "Extract 3D Connected Geobodies".into(),
                category: OperatorCategory::Detection,
                description: "Extracts ranked 6-connected 3D voxel geobodies above a threshold with GRV and SNR diagnostics.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Volume").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Geobodies".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::float("threshold", "Amplitude Threshold", 0.5, -1e6, 1e6),
                    ParamSpec::bool("use_abs", "Use |Value|", true),
                    ParamSpec::int("min_voxels", "Min Voxels", 20, 4, 100_000),
                    ParamSpec::int("max_bodies", "Max Bodies", 8, 1, 64),
                    ParamSpec::bool("replace_existing", "Replace Existing Geobodies", false)
                        .advanced(),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["extract_geobodies".into()],
                doc: None,
            },
        }
    }
}

impl Default for ExtractGeobodiesOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for ExtractGeobodiesOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let vol = resolve_input_volume(req, ws, "seismic", None)?;
        let recon = read_recon_volume(vol.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;
        let thr = p.get_f32("threshold", 0.5);
        let mut bodies = extract_geobodies(
            &recon.brick,
            &recon.survey,
            thr,
            p.get_bool("use_abs", true),
            p.get_usize("min_voxels", 20),
            p.get_usize("max_bodies", 8),
            format!("{} threshold={thr:.2}", vol.meta.name),
        );
        for gb in &mut bodies {
            lift_geobody_to_full(gb, recon.strides, &ws.survey);
        }
        let n = bodies.len();
        let top_grv = bodies
            .first()
            .map(|b| b.gross_rock_volume_m3)
            .unwrap_or(0.0);
        let replace_existing = p.get_bool("replace_existing", false);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        if replace_existing {
            delta.replace_geobodies = Some(bodies);
        } else {
            delta.upsert_geobodies = bodies;
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Extracted {n} 3D geobody(ies) (largest {:.2}M m³) from {} ({ms:.0} ms)",
            top_grv / 1e6,
            vol.meta.name
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: n > 0,
            ..Default::default()
        };
        delta.report_json = json!({
            "geobody_count": n,
            "top_grv_m3": top_grv,
            "volume": vol.meta.name,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 14. Multi-Attribute Seismic Structure Scan (`seis.detect.structure_scan`)
// =================================================================================================

pub struct StructureScanOperator {
    descriptor: OperatorDescriptor,
}

impl StructureScanOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.structure_scan"),
                version: 1,
                name: "Seismic Structure Scan (3D)".into(),
                category: OperatorCategory::Detection,
                description: "Scans any seismic or attribute volume (with optional polygon mask) to extract ranked 3D bodies and GeologicalStructures.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("seismic", "Volume").optional_port(),
                    PortSpec {
                        key: "polygon".into(),
                        label: "Mask Polygon".into(),
                        kind: PortKind::Polygon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Structures & Geobodies".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("structure_kind", "Structure Kind", "Gas Show", false),
                    ParamSpec::enumeration(
                        "mode",
                        "Scan Mode",
                        "bright_spot",
                        vec![
                            EnumChoice::new("bright_spot", "Bright Spot (|amp| >= σ)"),
                            EnumChoice::new("negative_bright_spot", "Negative Soft Kick"),
                            EnumChoice::new("positive_bright_spot", "Positive Hard Peak"),
                            EnumChoice::new("high_value", "High Attribute Value"),
                            EnumChoice::new("low_value", "Low Attribute Value (Coherence)"),
                        ],
                    ),
                    ParamSpec::float("sigma", "Threshold Sigma", 2.5, 0.5, 6.0),
                    ParamSpec::int("min_voxels", "Min Voxels", 15, 4, 10_000),
                    ParamSpec::int("max_bodies", "Max Bodies", 6, 1, 24),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["structure_scan".into(), "seismic_structure_scan".into()],
                doc: None,
            },
        }
    }
}

impl Default for StructureScanOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for StructureScanOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let vol = resolve_input_volume(req, ws, "seismic", None)?;
        let recon = read_recon_volume(vol.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;
        let sigma = p.get_f32("sigma", 2.5);
        let mode = match p.get_str("mode", "bright_spot") {
            "negative_bright_spot" => StructureScanMode::NegativeBrightSpot { sigma },
            "positive_bright_spot" => StructureScanMode::PositiveBrightSpot { sigma },
            "high_value" => StructureScanMode::HighValue { sigma },
            "low_value" => StructureScanMode::LowValue { sigma },
            _ => StructureScanMode::BrightSpot { sigma },
        };
        let poly = req.inputs.get("polygon").and_then(|b| match b {
            InputBinding::Polygon { name } => ws.polygon_by_name(name),
            _ => None,
        });
        let poly_eval = poly.map(|p_orig| {
            let mut pc = p_orig.clone();
            if recon.strides != [1, 1, 1] {
                for v in &mut pc.vertices {
                    v[0] /= recon.strides[0] as f32;
                    v[1] /= recon.strides[1] as f32;
                    v[2] /= recon.strides[2] as f32;
                }
            }
            pc
        });
        let found = seismic_structure_scan(
            &recon.brick,
            &recon.survey,
            &StructureScanParams {
                structure_kind: p.get_str("structure_kind", "Gas Show").to_string(),
                name_prefix: None,
                mode,
                min_voxels: p.get_usize("min_voxels", 15),
                max_bodies: p.get_usize("max_bodies", 6),
                roi_min: None,
                roi_max: None,
                start_structure_id: ws.next_structure_id(),
                start_geobody_id: ws.next_geobody_id(),
                volume_label: vol.meta.name.clone(),
            },
            poly_eval.as_ref(),
        );
        let n = found.len();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        for (mut gb, mut st) in found {
            lift_geobody_to_full(&mut gb, recon.strides, &ws.survey);
            lift_structure_to_full(&mut st, recon.strides, &ws.survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!("Structure Scan mapped {n} structure(s) ({ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: n > 0,
            ..Default::default()
        };
        delta.report_json = json!({ "structure_count": n, "elapsed_ms": ms });
        Ok(delta)
    }
}

// =================================================================================================
// 14B. 3D Channel & Incised-Valley Detector (`seis.detect.extract_channels`)
// =================================================================================================

fn compute_sweetness_brick(brick: &VolumeBrick, dt_ms: f32) -> VolumeBrick {
    RustCpuBackend.compute_brick(brick, &AttributeKind::Sweetness, dt_ms)
}

fn find_volume_by_name_contains<'a>(
    ws: &'a WorkspaceReadView,
    needle: &str,
) -> Option<&'a seis_io::VolumeEntry> {
    let n = needle.to_ascii_lowercase();
    ws.volumes
        .iter()
        .rev()
        .find(|e| e.meta.name.to_ascii_lowercase().contains(&n))
}

pub struct ExtractChannelsOperator {
    descriptor: OperatorDescriptor,
}

impl ExtractChannelsOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.extract_channels"),
                version: 1,
                name: "Extract 3D Channels & Incised Valleys".into(),
                category: OperatorCategory::Detection,
                description: "Detects thin, elongated fluvial/submarine channels from Sweetness, Most-Negative Curvature & Coherence, emitting 3D geobodies, thalweg centerlines, sinuosity & GRV.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "3D Channels".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::float("sigma_threshold", "Channel Z-Score", 1.65, 1.1, 4.5),
                    ParamSpec::int("min_voxels", "Min Voxels", 24, 12, 5000),
                    ParamSpec::int("max_channels", "Max Channels", 4, 1, 16),
                    ParamSpec::float("min_aspect_ratio", "Min Elongation Ratio", 1.8, 1.2, 6.0),
                    ParamSpec::bool("persist_attributes", "Save Sweetness Volume", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["extract_channels".into(), "detect_channels".into()],
                doc: None,
            },
        }
    }
}

impl Default for ExtractChannelsOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for ExtractChannelsOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let full_survey = ws.survey.clone();

        let s0 = ctx.scope(0.0, 0.25, "Reading volume & resolving channel attributes");
        let recon = read_recon_volume(raw.store.as_ref(), &full_survey, 4_200_000, ctx)?;
        let reuse_full = recon.strides == [1, 1, 1];
        ctx.check_cancelled()?;
        s0.finish();

        let s1 = ctx.scope(0.25, 0.65, "Computing Sweetness & curvature channel attributes");
        let existing_sweet = if reuse_full {
            find_volume_by_name_contains(ws, "sweetness")
        } else {
            None
        };
        let (sweet_brick, created_sweet) = if let Some(sv) = existing_sweet {
            (sv.store.read_brick(TrcKeyZSampling::full(&full_survey)), false)
        } else {
            (
                compute_sweetness_brick(&recon.brick, recon.survey.z.step.max(1.0)),
                true,
            )
        };
        ctx.check_cancelled()?;

        let coh_brick = if reuse_full {
            ws.volume_by_role(VolumeRole::StructureCoherence)
                .map(|e| e.store.read_brick(TrcKeyZSampling::full(&full_survey)))
        } else {
            None
        };
        let kneg_brick = if reuse_full {
            if let Some(kv) = find_volume_by_name_contains(ws, "most neg") {
                Some(kv.store.read_brick(TrcKeyZSampling::full(&full_survey)))
            } else if let (Some(di), Some(dx)) = (
                ws.volume_by_role(VolumeRole::DipInline),
                ws.volume_by_role(VolumeRole::DipCrossline),
            ) {
                let samp = TrcKeyZSampling::full(&full_survey);
                let di_b = di.store.read_brick(samp);
                let dx_b = dx.store.read_brick(samp);
                Some(compute_curvature_3d(&di_b, &dx_b, 1, 1).most_negative)
            } else {
                None
            }
        } else {
            None
        };
        ctx.check_cancelled()?;
        s1.finish();

        let s2 = ctx.scope(0.65, 1.0, "Extracting 3D channels & thalweg centerlines");
        let params = ChannelDetectParams {
            sigma_threshold: p.get_f32("sigma_threshold", 1.65),
            min_voxels: p.get_usize("min_voxels", 24),
            max_channels: p.get_usize("max_channels", 4),
            min_aspect_ratio: p.get_f32("min_aspect_ratio", 1.8),
            start_geobody_id: ws.next_geobody_id(),
            start_structure_id: ws.next_structure_id(),
            ..Default::default()
        };
        let inputs = ChannelDetectInputs {
            seismic: &recon.brick,
            sweetness: Some(&sweet_brick),
            coherence: coh_brick.as_ref(),
            curvature_neg: kneg_brick.as_ref(),
            exclude_geobodies: &[],
        };
        let found = detect_channels(&inputs, &recon.survey, &params);
        ctx.check_cancelled()?;
        s2.finish();

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n = found.len();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        if p.get_bool("persist_attributes", true) && reuse_full && created_sweet {
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "sweetness".into(),
                name: "Sweetness".into(),
                role: VolumeRole::Attribute,
                storage_label: "RAM Attr".into(),
                provenance: "Channel Extraction".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), sweet_brick)),
                sbrk_path: None,
                default_colormap: ColormapPreset::Turbo,
                symmetric: false,
            });
        }
        let mut channel_names = Vec::with_capacity(n);
        let mut first_focus = None;
        for (mut gb, mut poly, mut st) in found {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            if first_focus.is_none() {
                first_focus = Some(st.focus_grid);
            }
            channel_names.push(st.name.clone());
            delta.upsert_geobodies.push(gb);
            delta.upsert_polygons.push(poly);
            delta.upsert_structures.push(st);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!("Extracted {n} 3D channel system(s) ({ms:.0} ms)");
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("{n} 3D channel(s) extracted")),
            focus_grid: first_focus,
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({
            "channel_count": n,
            "channel_names": channel_names,
            "recon_strides": recon.strides,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 15. Full-Survey Autonomous Interpretation Pipeline (`seis.detect.full_survey_pipeline`)
// =================================================================================================

pub struct FullSurveyAutoPipelineOperator {
    descriptor: OperatorDescriptor,
}

impl FullSurveyAutoPipelineOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.full_survey_pipeline"),
                version: 2,
                name: "Interpret Full Survey (Auto Pipeline)".into(),
                category: OperatorCategory::Detection,
                description: "End-to-end whole-volume pipeline: Spectrum QC -> Attributes (GST Dip/Coherence, Sweetness, Curvature, Fault Likelihood) -> 3D Faults -> Stratigraphic Surfaces -> 3D Channels -> Salt/Gas DHIs -> Closures -> Well Ties -> Basin Synthesis & Story.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Full Survey Structures".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::bool("include_attributes", "Compute & Save Attributes", true),
                    ParamSpec::bool("include_surfaces", "Interpret Surfaces & Horizons", true),
                    ParamSpec::bool("include_faults", "Extract 3D Faults", true),
                    ParamSpec::bool("include_channels", "Extract 3D Channels", true),
                    ParamSpec::bool("include_salt_dhi", "Check Salt & Gas DHIs", true),
                    ParamSpec::bool("include_closures", "Map Structural Closures", true),
                    ParamSpec::int("max_faults", "Max Faults", 6, 0, 20),
                    ParamSpec::int("max_horizons", "Max Stratigraphic Horizons", 5, 0, 16),
                    ParamSpec::int("max_channels", "Max 3D Channels", 4, 0, 12),
                    ParamSpec::int("max_salts", "Max Salt Diapirs", 3, 0, 10),
                    ParamSpec::int("max_gas", "Max Gas DHIs", 4, 0, 16),
                    ParamSpec::int("max_closures", "Max Closures / Horizon", 3, 0, 10),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["full_survey_pipeline".into(), "interpret_full_survey".into()],
                doc: None,
            },
        }
    }
}

impl Default for FullSurveyAutoPipelineOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for FullSurveyAutoPipelineOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let full_survey = ws.survey.clone();

        let inc_attrs = p.get_bool("include_attributes", true);
        let inc_surfaces = p.get_bool("include_surfaces", true);
        let inc_faults = p.get_bool("include_faults", true);
        let inc_channels = p.get_bool("include_channels", true);
        let inc_salt_dhi = p.get_bool("include_salt_dhi", true);
        let inc_closures = p.get_bool("include_closures", true);

        let max_faults = if inc_faults { p.get_usize("max_faults", 6) } else { 0 };
        let max_horizons = if inc_surfaces { p.get_usize("max_horizons", 5) } else { 0 };
        let max_channels = if inc_channels { p.get_usize("max_channels", 4) } else { 0 };
        let max_salts = if inc_salt_dhi { p.get_usize("max_salts", 3) } else { 0 };
        let max_gas = if inc_salt_dhi { p.get_usize("max_gas", 4) } else { 0 };
        let max_closures = if inc_closures { p.get_usize("max_closures", 3) } else { 0 };

        // Stage 0: Adaptive Out-of-Core Reconnaissance + Signal & Data Inventory Audit
        let s0 = ctx.scope(0.0, 0.10, "Stage 0: Signal & Workspace Data Audit");
        let recon = read_recon_volume(raw.store.as_ref(), &full_survey, 4_200_000, ctx)?;
        let spec = compute_amplitude_spectrum(&recon.brick, recon.survey.z.step.max(1.0));
        ctx.check_cancelled()?;
        s0.finish();

        let reuse_full = recon.strides == [1, 1, 1];
        let mut reused_attrs: Vec<String> = Vec::new();
        let mut computed_attrs: Vec<String> = Vec::new();

        // Stage 1: Multi-Attribute Structural, Stratigraphic & Channel Foundation (Smart Workspace Reuse!)
        let s1 = ctx.scope(
            0.10,
            0.34,
            "Stage 1: Attributes (GST Dip/Coherence, Sweetness, Curvature & Fault Likelihood)",
        );
        let need_chan_attrs = inc_attrs || max_channels > 0;
        let need_fl = inc_attrs || max_faults > 0 || max_horizons > 0;

        // Stage 1A: Compute/load GST Dip & Coherence concurrently with Sweetness (independent inputs).
        let (
            (dip_il, dip_xl, dip_mag, coh_brick, new_dip, dip_reused),
            (sweet_brick, new_sweet_brick, sweet_reused),
        ) = rayon::join(
            || {
                if reuse_full
                    && let (Some(di), Some(dx), Some(dm), Some(cs)) = (
                        ws.volume_by_role(VolumeRole::DipInline),
                        ws.volume_by_role(VolumeRole::DipCrossline),
                        ws.volume_by_role(VolumeRole::DipMagnitude),
                        ws.volume_by_role(VolumeRole::StructureCoherence),
                    )
                {
                    let samp = TrcKeyZSampling::full(&full_survey);
                    (
                        di.store.read_brick(samp),
                        dx.store.read_brick(samp),
                        dm.store.read_brick(samp),
                        cs.store.read_brick(samp),
                        None,
                        true,
                    )
                } else {
                    let dip = compute_structure_tensor_dip(&recon.brick, &DipConfig::default());
                    if reuse_full {
                        let (di, dx, dm, c) = (
                            dip.dip_il.clone(),
                            dip.dip_xl.clone(),
                            dip.dip_magnitude.clone(),
                            dip.coherence.clone(),
                        );
                        (di, dx, dm, c, Some(dip), false)
                    } else {
                        (dip.dip_il, dip.dip_xl, dip.dip_magnitude, dip.coherence, None, false)
                    }
                }
            },
            || {
                if !need_chan_attrs {
                    return (None, None, None);
                }
                if reuse_full
                    && let Some(sv) = find_volume_by_name_contains(ws, "sweetness")
                {
                    (
                        Some(sv.store.read_brick(TrcKeyZSampling::full(&full_survey))),
                        None,
                        Some(true),
                    )
                } else {
                    let sb = compute_sweetness_brick(&recon.brick, recon.survey.z.step.max(1.0));
                    let persist = if reuse_full { Some(sb.clone()) } else { None };
                    (Some(sb), persist, Some(false))
                }
            },
        );
        if dip_reused {
            reused_attrs.push("GST Dip & Coherence".into());
        } else {
            computed_attrs.push("GST Dip & Coherence".into());
        }
        match sweet_reused {
            Some(true) => reused_attrs.push("Sweetness".into()),
            Some(false) => computed_attrs.push("Sweetness".into()),
            None => {}
        }
        ctx.check_cancelled()?;

        // Stage 1B: Compute/load Fault Likelihood, Most-Negative Curvature & Reflector Convergence concurrently!
        let existing_fl = if reuse_full {
            ws.volume_by_role(VolumeRole::FaultProbability)
        } else {
            None
        };
        let ((fl_outs, new_fl_brick, fl_status), ((kneg_brick, new_kneg_brick, kneg_reused), rc_brick)) =
            rayon::join(
                || {
                    if !need_fl {
                        return (None, None, None);
                    }
                    if let Some(fl_vol) = existing_fl
                        && max_faults == 0
                    {
                        let fl_b = fl_vol.store.read_brick(TrcKeyZSampling::full(&full_survey));
                        (Some(vec![fl_b]), None, Some(true))
                    } else {
                        let fl_params = ParamMap::new()
                            .with("strike_steps", seis_ops::ParamValue::Int(8))
                            .with("dip_steps", seis_ops::ParamValue::Int(3));
                        let outs = eval_brick_kernel_in_mem(
                            &FaultLikelihoodKernel::new(),
                            &[&recon.brick],
                            &fl_params,
                            &recon.survey,
                            ctx,
                        )
                        .ok();
                        let persist_fl = if reuse_full && existing_fl.is_none() {
                            outs.as_ref().and_then(|v| v.first()).cloned()
                        } else {
                            None
                        };
                        let status = if persist_fl.is_some() {
                            Some(false)
                        } else if existing_fl.is_some() {
                            Some(true)
                        } else {
                            None
                        };
                        (outs, persist_fl, status)
                    }
                },
                || {
                    rayon::join(
                        || {
                            if !need_chan_attrs {
                                return (None, None, None);
                            }
                            if reuse_full
                                && let Some(kv) = find_volume_by_name_contains(ws, "most neg")
                            {
                                (
                                    Some(kv.store.read_brick(TrcKeyZSampling::full(&full_survey))),
                                    None,
                                    Some(true),
                                )
                            } else {
                                let curv = compute_curvature_3d(&dip_il, &dip_xl, 1, 1);
                                let persist = if reuse_full {
                                    Some(curv.most_negative.clone())
                                } else {
                                    None
                                };
                                (Some(curv.most_negative), persist, Some(false))
                            }
                        },
                        || {
                            if max_horizons > 0 {
                                Some(compute_reflector_convergence_from_dip(&dip_il, &dip_xl))
                            } else {
                                None
                            }
                        },
                    )
                },
            );
        match fl_status {
            Some(true) => reused_attrs.push("Fault Likelihood".into()),
            Some(false) => computed_attrs.push("Fault Likelihood".into()),
            None => {}
        }
        match kneg_reused {
            Some(true) => reused_attrs.push("Curvature (Most Neg)".into()),
            Some(false) => computed_attrs.push("Curvature (Most Neg)".into()),
            None => {}
        }
        ctx.check_cancelled()?;
        s1.finish();

        let mut next_st = ws.next_structure_id();
        let mut next_gb = ws.next_geobody_id();

        // Stage 2: Bedding-Separated 3D Fault Extraction (or reuse existing workspace faults!)
        let s2 = ctx.scope(
            0.34,
            0.48,
            "Stage 2: Bedding-Separated 3D Fault Extraction",
        );
        let mut accepted_faults = Vec::new();
        let mut nf_rejected = 0usize;
        let mut rejected_fault_diagnostics = Vec::new();
        let recon_faults: Vec<FaultSurface> = if max_faults > 0 {
            let mut f_in = OrientedFaultInputs::new(&recon.brick);
            f_in.coherence = Some(&coh_brick);
            f_in.dip_il = Some(&dip_il);
            f_in.dip_xl = Some(&dip_xl);
            if let Some(ref flv) = fl_outs
                && flv.len() >= 3
            {
                f_in.fault_likelihood = Some(&flv[0]);
                f_in.fault_strike_deg = Some(&flv[1]);
                f_in.fault_dip_deg = Some(&flv[2]);
            }
            let fault_res = extract_fault_surfaces_oriented(
                &f_in,
                &recon.survey,
                &FaultExtractParams {
                    max_faults,
                    start_structure_id: next_st,
                    ..Default::default()
                },
            );
            nf_rejected = fault_res.rejected_diagnostics.len();
            rejected_fault_diagnostics = fault_res.rejected_diagnostics;
            let rf: Vec<FaultSurface> = fault_res
                .accepted
                .iter()
                .map(|(f, _, _)| f.clone())
                .collect();
            next_st += fault_res.accepted.len();
            accepted_faults = fault_res.accepted;
            rf
        } else {
            // Reuse existing visible workspace faults scaled into recon coordinates
            ws.faults
                .iter()
                .filter(|f| f.visible)
                .map(|f| {
                    let mut fc = f.clone();
                    if recon.strides != [1, 1, 1] {
                        for st in &mut fc.sticks {
                            for pt in &mut st.points {
                                pt[0] /= recon.strides[0] as f32;
                                pt[1] /= recon.strides[1] as f32;
                                pt[2] /= recon.strides[2] as f32;
                            }
                        }
                    }
                    fc
                })
                .collect()
        };
        ctx.check_cancelled()?;
        s2.finish();

        // Stage 3: Falsification-Gated Salt Diapir Check
        let s3 = ctx.scope(0.48, 0.56, "Stage 3: Falsification-Gated Salt Diapir Check");
        let salts = if max_salts > 0 {
            detect_salt_diapirs(
                &recon.brick,
                Some(&coh_brick),
                Some(&dip_mag),
                &recon.survey,
                36,
                max_salts,
                next_gb,
                next_st,
            )
        } else {
            Vec::new()
        };
        let recon_salt_bodies: Vec<Geobody3D> = salts.iter().map(|(gb, _)| gb.clone()).collect();
        next_gb += salts.len();
        next_st += salts.len();
        ctx.check_cancelled()?;
        s3.finish();

        // Stage 4: Unconformity-First Stratigraphic Horizon Auto-Interpretation + Terminations
        let s4 = ctx.scope(
            0.56,
            0.70,
            "Stage 4: Unconformities, Continuous Horizons & Terminations",
        );
        let strat_res_opt = if max_horizons > 0 {
            let mut strat_cfg = AutoStratigraphyConfig::default();
            strat_cfg.max_horizons = max_horizons;
            strat_cfg.dominant_freq_hz =
                (spec.dominant_freq_hz > 2.0).then_some(spec.dominant_freq_hz);
            let strat_in = StratigraphyInputs {
                seismic: &recon.brick,
                dip_il: Some(&dip_il),
                dip_xl: Some(&dip_xl),
                coherence: Some(&coh_brick),
                fault_likelihood: fl_outs.as_ref().and_then(|v| v.first()),
                reflector_convergence: rc_brick.as_ref(),
                faults: &recon_faults,
                exclude_geobodies: &recon_salt_bodies,
            };
            Some(auto_interpret_stratigraphy(&strat_in, &recon.survey, &strat_cfg))
        } else {
            None
        };
        ctx.check_cancelled()?;
        s4.finish();

        // Stage 4B: 3D Fluvial / Submarine Channel & Incised-Valley Geomorphology Extraction
        let s4b = ctx.scope(
            0.70,
            0.82,
            "Stage 4B: 3D Channel & Incised-Valley Extraction (Sweetness + Curvature)",
        );
        let channels = if max_channels > 0 {
            let ch_inputs = ChannelDetectInputs {
                seismic: &recon.brick,
                sweetness: sweet_brick.as_ref(),
                coherence: Some(&coh_brick),
                curvature_neg: kneg_brick.as_ref(),
                exclude_geobodies: &recon_salt_bodies,
            };
            let ch_params = ChannelDetectParams {
                max_channels,
                start_geobody_id: next_gb,
                start_structure_id: next_st,
                ..Default::default()
            };
            detect_channels(&ch_inputs, &recon.survey, &ch_params)
        } else {
            Vec::new()
        };
        next_gb += channels.len();
        next_st += channels.len();
        ctx.check_cancelled()?;
        s4b.finish();

        // Gather horizons for closures & framework oracle (newly tracked OR existing workspace horizons)
        let recon_horizons_for_analysis: Vec<Horizon3D> = if let Some(ref sr) = strat_res_opt {
            sr.horizons.clone()
        } else if reuse_full {
            ws.horizons.iter().filter(|h| h.visible).cloned().collect()
        } else {
            Vec::new()
        };

        // Stage 5: Fault-Aware Structural Closures & Falsification-Gated Gas DHIs
        let s5 = ctx.scope(0.82, 0.92, "Stage 5: Fault-Aware Closures & Gated DHI Check");
        let mut closures = Vec::new();
        if max_closures > 0 {
            for hor in &recon_horizons_for_analysis {
                if hor.pick_count() >= 25 {
                    let found = detect_horizon_closures_with_faults(
                        hor,
                        &recon_faults,
                        &recon.survey,
                        1.2,
                        10,
                        max_closures,
                        next_st,
                    );
                    next_st += found.len();
                    closures.extend(found);
                }
            }
        }
        let closure_polys: Vec<Polygon3D> = closures.iter().map(|(p, _)| p.clone()).collect();
        let dhi_ctx = DhiDetectContext {
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            closures: &closure_polys,
            include_hard_lithology: false,
        };
        let gas = if max_gas > 0 {
            detect_gas_dhi_anomalies_gated(
                &recon.brick,
                None,
                None,
                &dhi_ctx,
                &recon.survey,
                2.2,
                18,
                max_gas,
                next_gb,
                next_st,
            )
        } else {
            Vec::new()
        };
        next_st += gas.len();
        ctx.check_cancelled()?;
        s5.finish();

        // Stage 6: Global Structural & Stratigraphic Framework Oracle, Well-Top Auto-Tie & Synthesis
        let s6 = ctx.scope(
            0.92,
            1.0,
            "Stage 6: Framework Oracle, Well-Top Auto-Tie & Basin Synthesis",
        );
        let framework = verify_stratigraphic_framework_oracle(
            &recon_faults,
            &recon_horizons_for_analysis,
            &recon.brick,
            Some(&dip_il),
            Some(&dip_xl),
            &recon.survey,
            &[],
        );

        // Extract fault-horizon heave polygons for every verified cutoff
        let mut heave_polys = Vec::new();
        if max_faults > 0 || max_horizons > 0 {
            for flt in &recon_faults {
                for hor in &recon_horizons_for_analysis {
                    if let Some(cut) = intersect_fault_with_horizon(flt, hor, &recon.survey)
                        && let Some(mut poly) = cut.to_polygon_3d(flt.color)
                    {
                        lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
                        heave_polys.push(poly);
                    }
                }
            }
        }
        s6.finish();

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let nf = accepted_faults.len();
        let nh = strat_res_opt.as_ref().map_or(0, |sr| sr.horizons.len());
        let nu = strat_res_opt.as_ref().map_or(0, |sr| sr.unconformity_count);
        let healed_dropouts = strat_res_opt
            .as_ref()
            .map_or(0, |sr| sr.healed_dropout_cells_total);
        let n_chan = channels.len();
        let ns = salts.len();
        let ng = gas.len();
        let nc = closures.len();
        let n_cutoffs = framework.cross_fault_correlations.len();

        let mut tot_fault_cutoffs = 0usize;
        let mut tot_unconf_trunc = 0usize;
        let mut tot_pinchouts = 0usize;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        if inc_attrs {
            if let Some(dip) = new_dip {
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "dip_il".into(),
                    name: "Dip Inline (GST)".into(),
                    role: VolumeRole::DipInline,
                    storage_label: "RAM GST".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), dip.dip_il)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                });
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "dip_xl".into(),
                    name: "Dip Crossline (GST)".into(),
                    role: VolumeRole::DipCrossline,
                    storage_label: "RAM GST".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), dip.dip_xl)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                });
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "dip_mag".into(),
                    name: "Dip Magnitude (GST)".into(),
                    role: VolumeRole::DipMagnitude,
                    storage_label: "RAM GST".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), dip.dip_magnitude)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "coherence".into(),
                    name: "Structure Coherence (GST)".into(),
                    role: VolumeRole::StructureCoherence,
                    storage_label: "RAM GST".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), dip.coherence)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Coherence,
                    symmetric: false,
                });
            }
            if let Some(fl_b) = new_fl_brick {
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "fault_likelihood".into(),
                    name: "Fault Likelihood".into(),
                    role: VolumeRole::FaultProbability,
                    storage_label: "RAM Attr".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), fl_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(sb) = new_sweet_brick {
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "sweetness".into(),
                    name: "Sweetness".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Attr".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), sb)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(kb) = new_kneg_brick {
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "curvature_neg".into(),
                    name: "Curvature (Most Neg)".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Attr".into(),
                    provenance: "Auto Pipeline".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), kb)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                });
            }
        }
        for (mut f, mut st, _) in accepted_faults {
            lift_fault_to_full(&mut f, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_faults.push(f);
            delta.upsert_structures.push(st);
        }
        if let Some(strat_res) = strat_res_opt {
            for (hi, h_recon) in strat_res.horizons.into_iter().enumerate() {
                let mut h_full = lift_horizon_to_full(h_recon, recon.strides, &full_survey);
                if recon.strides == [1, 1, 1] {
                    h_full.refresh_draped_amplitude(&recon.brick);
                }
                let rep = &strat_res.oracle_reports[hi];
                let ts = h_full.termination_summary();
                tot_fault_cutoffs += ts.fault_cutoff_cells;
                tot_unconf_trunc += ts.unconformity_truncation_cells + ts.onlap_downlap_cells;
                tot_pinchouts += ts.stratigraphic_pinchout_cells;
                let focus = h_full
                    .seeds
                    .first()
                    .map(|s| [s.il_idx, s.xl_idx, s.z_idx.round() as usize])
                    .unwrap_or([
                        full_survey.n_il() / 2,
                        full_survey.n_xl() / 2,
                        full_survey.n_z() / 2,
                    ]);
                let kind = if h_full.surface_kind.is_unconformity() {
                    "Unconformity"
                } else {
                    "Horizon"
                };
                let mut st = GeologicalStructure::new(next_st, h_full.name.clone(), kind, focus);
                next_st += 1;
                st.color = h_full.color;
                st.status = seis_interp::StructureStatus::Proposed;
                st.confidence = rep.quality_score.clamp(0.35, 0.96);
                st.summary = format!(
                    "{} surface ({:.1}% coverage, mean neighbor r={:.2}, {} crossing(s); terminations: {} fault-cutoff, {} truncation/onlap, {} pinchout).",
                    h_full.surface_kind.label(),
                    rep.coverage_pct,
                    rep.mean_neighbor_corr,
                    rep.stratigraphic_crossings.len(),
                    ts.fault_cutoff_cells,
                    ts.unconformity_truncation_cells + ts.onlap_downlap_cells,
                    ts.stratigraphic_pinchout_cells
                );
                st.conclusion = rep.diagnostics.join(" ");
                st.members = vec![GeometryRef::Horizon(h_full.name.clone())];
                st.evidence = vec![seis_interp::EvidenceItem::oracle(
                    "Horizon Oracle",
                    format!(
                        "r={:.2}, cov={:.1}%, p95 |dz|={:.1} samp, passed={}",
                        rep.mean_neighbor_corr,
                        rep.coverage_pct,
                        rep.p95_step_dz_samples,
                        rep.passed
                    ),
                    Some(rep.quality_score),
                    rep.passed,
                )];
                st.provenance = "auto_interpret_stratigraphy".into();
                delta.upsert_horizons.push(h_full);
                delta.upsert_structures.push(st);
            }
        }
        for (mut gb, mut poly, mut st) in channels {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_polygons.push(poly);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in salts {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in gas {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut poly, mut st) in closures {
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_polygons.push(poly);
            delta.upsert_structures.push(st);
        }
        delta.upsert_polygons.extend(heave_polys);

        // Automatic Well-Top Tie Audit against all loaded wells (ties new + existing horizons!)
        let mut well_tie_matches: Vec<serde_json::Value> = Vec::new();
        let all_full_horizons: Vec<&Horizon3D> = if !delta.upsert_horizons.is_empty() {
            delta.upsert_horizons.iter().collect()
        } else {
            ws.horizons.iter().filter(|h| h.visible).collect()
        };
        let z_unit = full_survey.z_domain.unit_label();
        let z_step = full_survey.z.step.max(1e-5);
        for well in &ws.wells {
            if well.trajectory.is_empty() {
                continue;
            }
            for marker in &well.markers {
                let target_z_idx = (marker.z_value - full_survey.z.start) / z_step;
                let closest = well
                    .trajectory
                    .iter()
                    .min_by(|a, b| {
                        (a[2] - target_z_idx)
                            .abs()
                            .total_cmp(&(b[2] - target_z_idx).abs())
                    })
                    .copied()
                    .unwrap_or(well.trajectory[0]);
                let w_il = (closest[0].round().max(0.0) as usize)
                    .min(full_survey.n_il().saturating_sub(1));
                let w_xl = (closest[1].round().max(0.0) as usize)
                    .min(full_survey.n_xl().saturating_sub(1));
                let mut best: Option<(&Horizon3D, f32)> = None;
                for hor in &all_full_horizons {
                    if let Some(hz) = hor.get(w_il, w_xl)
                        && hz.is_finite()
                    {
                        let dz = hz - target_z_idx;
                        if dz.abs() <= 8.0
                            && best.is_none_or(|(_, b_dz)| dz.abs() < b_dz.abs())
                        {
                            best = Some((*hor, dz));
                        }
                    }
                }
                if let Some((hor, dz_samp)) = best {
                    let dz_phys = dz_samp * z_step;
                    let tight = dz_samp.abs() <= 2.5;
                    if let Some(st) = delta
                        .upsert_structures
                        .iter_mut()
                        .find(|s| s.name.eq_ignore_ascii_case(&hor.name))
                    {
                        st.evidence.push(seis_interp::EvidenceItem::oracle(
                            "Well-Top Auto-Tie",
                            format!(
                                "{} '{}' @ {:.1} {z_unit}: mistie {:+.1} {z_unit} ({:+.1} samp)",
                                well.name, marker.name, marker.z_value, dz_phys, dz_samp
                            ),
                            Some(dz_phys.abs()),
                            tight,
                        ));
                    }
                    well_tie_matches.push(json!({
                        "well": well.name,
                        "marker": marker.name,
                        "marker_z": marker.z_value,
                        "horizon": hor.name,
                        "mistie_phys": dz_phys,
                        "mistie_samples": dz_samp,
                        "unit": z_unit,
                        "tight_tie": tight,
                    }));
                }
            }
        }
        let n_well_ties = well_tie_matches.len();

        // Build honest, oracle-grounded GeologicalSynthesis (zero fabricated salt/gas claims!)
        let mut synth = GeologicalSynthesis::default();
        let normal_cuts = framework
            .cross_fault_correlations
            .iter()
            .filter(|c| c.fault_style == "normal")
            .count();
        let reverse_cuts = framework
            .cross_fault_correlations
            .iter()
            .filter(|c| c.fault_style == "reverse")
            .count();
        let stride_note = if recon.strides != [1, 1, 1] {
            format!(" [out-of-core recon stride {:?}]", recon.strides)
        } else {
            String::new()
        };
        let is_depth_domain = matches!(
            full_survey.z_domain,
            ZDomain::DepthMeters | ZDomain::DepthFeet
        );
        let dom_wave_m = if spec.dominant_freq_hz > 0.5 {
            let base = 1000.0 / spec.dominant_freq_hz;
            if full_survey.z_domain == ZDomain::DepthFeet {
                base * 0.3048
            } else {
                base
            }
        } else {
            100.0
        };
        let spec_brief = if is_depth_domain {
            format!(
                "dominant vertical wavelength {:.0} m (λ/4 ≈ {:.0} m, {:.1}–{:.1} cyc/km)",
                dom_wave_m,
                dom_wave_m * 0.25,
                spec.bandwidth_low_hz,
                spec.bandwidth_high_hz
            )
        } else {
            format!(
                "{:.1} Hz dominant, {:.0}–{:.0} Hz bandwidth",
                spec.dominant_freq_hz, spec.bandwidth_low_hz, spec.bandwidth_high_hz
            )
        };
        let well_clause = if n_well_ties > 0 {
            format!(", {n_well_ties} well-marker tie(s)")
        } else {
            String::new()
        };
        synth.summary = format!(
            "Oracle-gated whole-volume interpretation of '{}' ({spec_brief}){stride_note}: {} derived attribute volume(s), {} verified fault(s) ({nf_rejected} rejected), {nh} horizon(s) ({nu} unconformity), {n_chan} 3D channel(s), {n_cutoffs} fault-horizon cutoff(s), {nc} closure(s), {ns} salt candidate(s), {ng} soft-kick DHI candidate(s){well_clause}. Framework Oracle score: {:.0}% ({}).",
            full_survey.name,
            delta.upsert_volumes.len(),
            nf,
            framework.framework_score * 100.0,
            if framework.passed { "PASSED" } else { "NEEDS REVIEW" }
        );
        synth.structural_style = if ns > 0 && nf > 0 {
            format!("Salt-influenced faulted regime ({ns} transparent chaotic diapir candidate(s) + {nf} bedding-cutting fault plane(s); cutoffs: {normal_cuts} normal, {reverse_cuts} reverse).")
        } else if nf > 0 && normal_cuts > reverse_cuts {
            format!("Extensional fault-block regime ({nf} verified fault(s), {normal_cuts} normal horizon cutoff(s), {nc} structural closure(s), {n_chan} channel system(s)).")
        } else if nf > 0 && reverse_cuts > normal_cuts {
            format!("Compressional / inverted faulted regime ({nf} verified fault(s), {reverse_cuts} reverse horizon cutoff(s), {nc} structural closure(s), {n_chan} channel system(s)).")
        } else if nf > 0 {
            format!("Faulted stratigraphic section ({nf} verified bedding-cutting fault(s), {nu} angular unconformity surface(s), {n_chan} channel(s)); visually verify throw kinematics across cutoffs.")
        } else if n_chan > 0 {
            format!("Channelized stratigraphic basin ({n_chan} 3D fluvial/submarine channel system(s), {nh} continuous horizons, {nu} unconformity surface(s)).")
        } else if nu > 0 {
            format!("Unconformity-bounded stratigraphic basin ({nu} angular unconformity surface(s), {nh} continuous horizons, 0 verified faults).")
        } else {
            format!("Conformable / gently deformed layered basin ({nh} continuous horizons, 0 verified faults, 0 salt diapirs).")
        };
        synth.fluid_and_dhi_notes = if ng > 0 {
            format!("{ng} localized soft-kick amplitude anomaly(ies) passed polarity & footprint falsification gates; verify AVO/well calibration before confirming hydrocarbon charge.")
        } else if n_chan > 0 {
            format!("{n_chan} channel sand/incised-valley system(s) mapped from Sweetness & Curvature; no soft-kick flat-spot gas DHIs passed falsification gates — inspect spectral RGB along channel horizons.")
        } else {
            "No localized soft-kick DHI anomalies passed polarity and localization falsification gates (regional/hard lithologic reflectors excluded).".into()
        };
        if full_survey.z_domain == ZDomain::TimeMs {
            synth.uncertainties.push(
                "Volume is in Time (ms TWT) without a depth velocity model — apparent fault dips and volumetric estimates assume nominal 2000 m/s unless calibrated by well ties.".into(),
            );
        }
        if !framework.contradictions.is_empty() {
            synth.uncertainties.extend(framework.contradictions.iter().cloned());
        }
        if !framework.warnings.is_empty() {
            synth.uncertainties.extend(framework.warnings.iter().take(4).cloned());
        }
        if synth.uncertainties.is_empty() && n_well_ties == 0 {
            synth.uncertainties.push(
                "Seismic-only interpretation: lithology, fluid saturation, and exact horizon ages require well calibration.".into(),
            );
        }
        synth.recommended_next_steps = vec![
            "Inspect annotated section probes & 2D Surface Maps across key fault cutoffs, channels, and unconformity truncations before promoting structures to Confirmed.".into(),
            if n_chan > 0 {
                "Open a 2D Surface / Z-Slice Map on the channel interval or run GSD Spectral RGB to resolve point-bar & levee architecture.".into()
            } else if nc > 0 || ng > 0 {
                "Cross-check amplitude/spectral RGB conformance against mapped closure spill contours.".into()
            } else {
                "Run Multi-Horizon RGT & Wheeler flattening to analyze stratigraphic wedges and depositional architecture.".into()
            },
        ];
        synth.updated_by = "SeisTect Oracle-Gated Pipeline".into();

        // Populate structured 5-chapter interactive GeologicalStory with navigable Story Beats!
        let mid_focus = [
            full_survey.n_il() / 2,
            full_survey.n_xl() / 2,
            full_survey.n_z() / 2,
        ];
        let mut story_chapters = Vec::new();
        let tuning_ms = if spec.dominant_freq_hz > 2.0 {
            1000.0 / (4.0 * spec.dominant_freq_hz)
        } else {
            8.0
        };
        let mut caveats = Vec::new();
        if full_survey.z_domain == ZDomain::TimeMs {
            caveats.push(
                "Survey is in Time (ms TWT) without a depth velocity model; apparent fault dips and volumetric estimates assume nominal 2000 m/s unless calibrated by well ties.".into(),
            );
        }
        if recon.strides != [1, 1, 1] {
            caveats.push(format!(
                "Multi-GB reconnaissance executed at stride {:?} (physically scaled bin sizes & Z step) and lifted to full survey coordinates.",
                recon.strides
            ));
        }

        // Chapter 1: Data Quality & Seismic Resolution
        let (ch1_narrative, beat1_title, beat1_claim, beat1_ev) = if is_depth_domain {
            let qw_m = dom_wave_m * 0.25;
            (
                format!(
                    "Depth-domain survey '{}' ({}×{}×{}, domain {}) exhibits a dominant vertical wavelength of {:.0} m (wavenumber band {:.1}–{:.1} cycles/km), giving an approximate quarter-wavelength vertical tuning limit of {:.0} m.",
                    full_survey.name,
                    full_survey.n_il(),
                    full_survey.n_xl(),
                    full_survey.n_z(),
                    full_survey.z_domain.unit_label(),
                    dom_wave_m,
                    spec.bandwidth_low_hz,
                    spec.bandwidth_high_hz,
                    qw_m
                ),
                format!("Vertical Resolution (λ ≈ {:.0} m, λ/4 ≈ {:.0} m)", dom_wave_m, qw_m),
                format!(
                    "Usable vertical wavenumber band spans {:.1}–{:.1} cycles/km; beds thinner than ~{:.0} m fall below quarter-wavelength vertical tuning resolution.",
                    spec.bandwidth_low_hz, spec.bandwidth_high_hz, qw_m
                ),
                format!(
                    "Dominant λ ≈ {:.0} m · Wavenumber {:.1}–{:.1} cyc/km · λ/4 ≈ {:.0} m",
                    dom_wave_m, spec.bandwidth_low_hz, spec.bandwidth_high_hz, qw_m
                ),
            )
        } else {
            (
                format!(
                    "Survey '{}' ({}×{}×{}, domain {}) exhibits a dominant frequency of {:.1} Hz (usable band {:.0}–{:.0} Hz), giving an approximate quarter-wavelength vertical tuning limit of {:.1} ms (~{:.0} m @ 2500 m/s).",
                    full_survey.name,
                    full_survey.n_il(),
                    full_survey.n_xl(),
                    full_survey.n_z(),
                    full_survey.z_domain.unit_label(),
                    spec.dominant_freq_hz,
                    spec.bandwidth_low_hz,
                    spec.bandwidth_high_hz,
                    tuning_ms,
                    tuning_ms * 1.25
                ),
                format!("Signal Bandwidth ({:.1} Hz dominant)", spec.dominant_freq_hz),
                format!(
                    "Usable seismic bandwidth spans {:.0}–{:.0} Hz; beds thinner than ~{:.1} ms fall below Widess tuning resolution.",
                    spec.bandwidth_low_hz, spec.bandwidth_high_hz, tuning_ms
                ),
                format!(
                    "Dominant {:.1} Hz · Band {:.0}–{:.0} Hz · λ/4 ≈ {:.1} ms",
                    spec.dominant_freq_hz, spec.bandwidth_low_hz, spec.bandwidth_high_hz, tuning_ms
                ),
            )
        };
        story_chapters.push(seis_interp::StoryChapter {
            id: "ch_data_audit".into(),
            heading: "1. Data Quality & Seismic Resolution".into(),
            category: "data_audit".into(),
            narrative: ch1_narrative,
            beats: vec![seis_interp::StoryBeat {
                id: "beat_signal_audit".into(),
                title: beat1_title,
                claim: beat1_claim,
                confidence: 0.92,
                oracle_verified: true,
                focus_grid: mid_focus,
                slice_axis: Some("inline".into()),
                linked_structure_names: Vec::new(),
                evidence: vec![seis_interp::EvidenceItem::oracle(
                    "Spectrum QC",
                    beat1_ev,
                    Some(if is_depth_domain { dom_wave_m } else { spec.dominant_freq_hz }),
                    spec.dominant_freq_hz > 2.0,
                )],
                probe_image_path: None,
                alternative_hypotheses: vec![
                    "Bandwidth varies vertically with attenuation; check target-window spectra before thin-bed spectral decomposition.".into(),
                ],
            }],
        });

        // Chapter 2: Structural Framework & Fault Kinematics
        let mut struct_beats = Vec::new();
        for st in delta.upsert_structures.iter().filter(|s| s.kind == "Fault") {
            struct_beats.push(seis_interp::StoryBeat {
                id: format!("beat_fault_{}", st.id),
                title: st.name.clone(),
                claim: st.summary.clone(),
                confidence: st.confidence,
                oracle_verified: true,
                focus_grid: st.focus_grid,
                slice_axis: Some("inline".into()),
                linked_structure_names: vec![st.name.clone()],
                evidence: st.evidence.clone(),
                probe_image_path: None,
                alternative_hypotheses: vec![
                    "Verify fault tip termination and hanging-wall/footwall correlation on perpendicular crossline & Z-slice probes.".into(),
                ],
            });
        }
        story_chapters.push(seis_interp::StoryChapter {
            id: "ch_structure".into(),
            heading: "2. Structural Framework & Fault Kinematics".into(),
            category: "structure".into(),
            narrative: format!(
                "{} Bedding-separation oracle verified {nf} cross-cutting fault plane(s) and rejected {nf_rejected} non-fault discontinuity candidate(s) (dipping reflectors, unconformities, or chaotic blobs). Mapped {n_cutoffs} fault-horizon cutoff(s) ({normal_cuts} normal, {reverse_cuts} reverse).",
                synth.structural_style
            ),
            beats: struct_beats,
        });

        // Chapter 3: Chronostratigraphy, Unconformities, Terminations & Well Ties
        let mut strat_beats = Vec::new();
        for st in delta
            .upsert_structures
            .iter()
            .filter(|s| s.kind == "Unconformity" || s.kind == "Horizon")
        {
            let passed = st.evidence.iter().any(|e| e.passed == Some(true));
            strat_beats.push(seis_interp::StoryBeat {
                id: format!("beat_hor_{}", st.id),
                title: format!("{} [{}]", st.name, st.kind),
                claim: st.summary.clone(),
                confidence: st.confidence,
                oracle_verified: passed,
                focus_grid: st.focus_grid,
                slice_axis: Some("crossline".into()),
                linked_structure_names: vec![st.name.clone()],
                evidence: st.evidence.clone(),
                probe_image_path: None,
                alternative_hypotheses: vec![
                    "Cycle-skip risk increases across low-SNR zones or steep flanks; verify horizon picks visually on inline & crossline intersections.".into(),
                ],
            });
        }
        let well_tie_narrative = if n_well_ties > 0 {
            format!(" Auto-tied {n_well_ties} well formation marker(s) across {} loaded well(s).", ws.wells.len())
        } else {
            String::new()
        };
        story_chapters.push(seis_interp::StoryChapter {
            id: "ch_stratigraphy".into(),
            heading: "3. Chronostratigraphy, Unconformities & Terminations".into(),
            category: "stratigraphy".into(),
            narrative: format!(
                "Interpreted {nh} stratigraphically ordered surface(s) ({nu} angular unconformity/onlap surface(s) + {} conformable marker(s)). Boundary termination audit classified {tot_fault_cutoffs} fault-cutoff cell(s), {tot_unconf_trunc} unconformity-truncation/onlap cell(s), and {tot_pinchouts} stratigraphic-pinchout cell(s); healed {healed_dropouts} enclosed conformable low-SNR dropout cell(s) without bridging geologic breaks.{well_tie_narrative}",
                nh.saturating_sub(nu)
            ),
            beats: strat_beats,
        });

        // Chapter 4: Channels, Traps, Salt & Fluid / Lithology Assessment
        let mut play_beats = Vec::new();
        for st in delta.upsert_structures.iter().filter(|s| {
            matches!(
                s.kind.as_str(),
                "Channel" | "Closure" | "Salt Diapir" | "Gas Show" | "Amplitude Anomaly"
            )
        }) {
            play_beats.push(seis_interp::StoryBeat {
                id: format!("beat_play_{}", st.id),
                title: format!("{} ({})", st.name, st.kind),
                claim: format!("{} {}", st.summary, st.conclusion),
                confidence: st.confidence,
                oracle_verified: st.kind == "Channel",
                focus_grid: st.focus_grid,
                slice_axis: Some("zslice".into()),
                linked_structure_names: vec![st.name.clone()],
                evidence: st.evidence.clone(),
                probe_image_path: None,
                alternative_hypotheses: if st.kind == "Channel" {
                    vec!["Elongated sweetness anomalies can also represent carbonate shoals, incised shale fills, or acquisition footprint; verify sinuosity on stratal slices & spectral RGB.".into()]
                } else if st.kind == "Gas Show" {
                    vec!["Low-impedance coal, brine-wet porous sand, or thin-bed tuning can mimic soft-kick bright spots without gas charge.".into()]
                } else if st.kind == "Salt Diapir" {
                    vec!["Mobile overpressured shale diapir or intensely faulted gas chimney can mimic low-coherence transparent salt cores.".into()]
                } else {
                    vec!["Depth conversion velocity gradients can shift or open time-domain closures.".into()]
                },
            });
        }
        story_chapters.push(seis_interp::StoryChapter {
            id: "ch_traps_fluids".into(),
            heading: "4. Channels, Traps, Closures & Fluid / Lithology Assessment".into(),
            category: "traps_fluids".into(),
            narrative: format!(
                "Mapped {n_chan} 3D channel system(s), {nc} structural closure(s), {ns} salt diapir candidate(s), and {ng} localized soft-kick DHI candidate(s). {}",
                synth.fluid_and_dhi_notes
            ),
            beats: play_beats,
        });

        // Chapter 5: Uncertainties, Oracle Audit & Next Steps
        story_chapters.push(seis_interp::StoryChapter {
            id: "ch_uncertainties".into(),
            heading: "5. Verification Audit, Uncertainties & Next Steps".into(),
            category: "uncertainties".into(),
            narrative: format!(
                "Framework Oracle overall score: {:.0}% ({}; {}/{} faults passed, {}/{} horizons passed, {} contradiction(s), {} warning(s)).",
                framework.framework_score * 100.0,
                if framework.passed { "PASSED" } else { "NEEDS REVIEW" },
                framework.faults_passed,
                framework.faults_total,
                framework.horizons_passed,
                framework.horizons_total,
                framework.contradictions.len(),
                framework.warnings.len()
            ),
            beats: Vec::new(),
        });

        synth.story = Some(seis_interp::GeologicalStory {
            title: format!("Geological Interpretation Story — {}", full_survey.name),
            executive_summary: synth.summary.clone(),
            data_quality_caveats: caveats,
            chapters: story_chapters,
            framework_oracle_score: Some(framework.framework_score),
            framework_oracle_passed: Some(framework.passed),
            updated_by: synth.updated_by.clone(),
        });
        delta.update_synthesis = Some(synth);
        delta.elapsed_ms = elapsed_ms;
        let n_attrs_saved = delta.upsert_volumes.len();
        delta.provenance_summary = format!(
            "Whole-volume interpretation ({:.1}s): {n_attrs_saved} attr(s), {nf} faults ({nf_rejected} rejected), {nh} horizons ({nu} unconf), {n_chan} channels, {nc} closures, {ns} salt, {ng} DHI · Oracle {:.0}%",
            elapsed_ms / 1000.0,
            framework.framework_score * 100.0
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!(
                "{n_attrs_saved} attrs · {nf} faults · {nh} horizons · {n_chan} channels · Oracle {:.0}%",
                framework.framework_score * 100.0
            )),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({
            "scope": {
                "attributes": inc_attrs,
                "surfaces": inc_surfaces,
                "faults": inc_faults,
                "channels": inc_channels,
                "salt_dhi": inc_salt_dhi,
                "closures": inc_closures,
            },
            "attributes_computed": computed_attrs,
            "attributes_reused": reused_attrs,
            "attributes_saved_count": n_attrs_saved,
            "fault_count": nf,
            "rejected_fault_candidates": nf_rejected,
            "rejected_fault_diagnostics": rejected_fault_diagnostics,
            "horizon_count": nh,
            "unconformity_count": nu,
            "channel_count": n_chan,
            "cutoff_count": n_cutoffs,
            "salt_count": ns,
            "gas_dhi_count": ng,
            "closure_count": nc,
            "well_ties": well_tie_matches,
            "well_tie_count": n_well_ties,
            "healed_dropout_cells": healed_dropouts,
            "terminations": {
                "fault_cutoff_cells": tot_fault_cutoffs,
                "unconformity_or_onlap_cells": tot_unconf_trunc,
                "pinchout_cells": tot_pinchouts,
            },
            "framework_oracle": {
                "passed": framework.passed,
                "score": framework.framework_score,
                "contradictions": framework.contradictions,
                "warnings": framework.warnings,
            },
            "dominant_hz": spec.dominant_freq_hz,
            "bandwidth_hz": [spec.bandwidth_low_hz, spec.bandwidth_high_hz],
            "recon_strides": recon.strides,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 16. Unconformity-First Auto Stratigraphy (`seis.interp.auto_stratigraphy`)
// =================================================================================================

pub struct AutoStratigraphyOperator {
    descriptor: OperatorDescriptor,
}

impl AutoStratigraphyOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.auto_stratigraphy"),
                version: 1,
                name: "Auto-Interpret Stratigraphic Horizons".into(),
                category: OperatorCategory::Surface,
                description: "Detects angular unconformities first, tracks continuous fault- and unconformity-bounded horizons, classifies terminations, and heals conformable low-SNR dropouts.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "horizons".into(),
                    label: "Stratigraphic Horizons".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::int("max_horizons", "Max Horizons", 6, 1, 16),
                    ParamSpec::int("max_unconformities", "Max Unconformities", 2, 0, 6),
                    ParamSpec::float("min_discordance_deg", "Min Unconformity Discordance", 5.0, 3.0, 30.0)
                        .with_unit("deg"),
                    ParamSpec::float("min_coverage_pct", "Min Coverage", 12.0, 5.0, 80.0).with_unit("%"),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["auto_stratigraphy".into(), "auto_horizons".into()],
                doc: None,
            },
        }
    }
}

impl Default for AutoStratigraphyOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for AutoStratigraphyOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let full_survey = ws.survey.clone();

        let s1 = ctx.scope(0.0, 0.40, "Computing dip, coherence & spectrum");
        let recon = read_recon_volume(raw.store.as_ref(), &full_survey, 2_500_000, ctx)?;
        let (spec, dip) = rayon::join(
            || compute_amplitude_spectrum(&recon.brick, recon.survey.z.step.max(1.0)),
            || compute_structure_tensor_dip(&recon.brick, &DipConfig::default()),
        );
        let rc_brick = compute_reflector_convergence_from_dip(&dip.dip_il, &dip.dip_xl);
        s1.finish();

        // Scale active workspace faults into recon coordinates so tracking respects them
        let recon_faults: Vec<FaultSurface> = ws
            .faults
            .iter()
            .filter(|f| f.visible)
            .map(|f| {
                let mut fc = f.clone();
                if recon.strides != [1, 1, 1] {
                    for st in &mut fc.sticks {
                        for pt in &mut st.points {
                            pt[0] /= recon.strides[0] as f32;
                            pt[1] /= recon.strides[1] as f32;
                            pt[2] /= recon.strides[2] as f32;
                        }
                    }
                }
                fc
            })
            .collect();

        let s2 = ctx.scope(0.40, 1.0, "Tracking unconformities & continuous horizons");
        let mut cfg = AutoStratigraphyConfig::default();
        cfg.max_horizons = p.get_usize("max_horizons", 6);
        cfg.max_unconformities = p.get_usize("max_unconformities", 2);
        cfg.min_unconformity_discordance_deg = p.get_f32("min_discordance_deg", 5.0);
        cfg.min_coverage_pct = p.get_f32("min_coverage_pct", 12.0);
        cfg.dominant_freq_hz = (spec.dominant_freq_hz > 2.0).then_some(spec.dominant_freq_hz);

        let inputs = StratigraphyInputs {
            seismic: &recon.brick,
            dip_il: Some(&dip.dip_il),
            dip_xl: Some(&dip.dip_xl),
            coherence: Some(&dip.coherence),
            fault_likelihood: None,
            reflector_convergence: Some(&rc_brick),
            faults: &recon_faults,
            exclude_geobodies: &[],
        };
        let res = auto_interpret_stratigraphy(&inputs, &recon.survey, &cfg);
        s2.finish();

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let nh = res.horizons.len();
        let nu = res.unconformity_count;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        let mut names = Vec::with_capacity(nh);
        for h_recon in res.horizons {
            let mut h_full = lift_horizon_to_full(h_recon, recon.strides, &full_survey);
            if recon.strides == [1, 1, 1] {
                h_full.refresh_draped_amplitude(&recon.brick);
            }
            names.push(h_full.name.clone());
            delta.upsert_horizons.push(h_full);
        }
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Auto-interpreted {nh} horizon(s) ({nu} unconformity, {} healed dropout cells, {ms:.0} ms)",
            res.healed_dropout_cells_total
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        delta.report_json = json!({
            "horizon_count": nh,
            "unconformity_count": nu,
            "horizon_names": names,
            "healed_dropout_cells": res.healed_dropout_cells_total,
            "oracle_reports": res.oracle_reports,
            "diagnostics": res.diagnostics,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 17. Global Structural & Stratigraphic Framework Oracle (`seis.qc.framework_oracle`)
// =================================================================================================

pub struct StratigraphicFrameworkOracleOperator {
    descriptor: OperatorDescriptor,
}

impl StratigraphicFrameworkOracleOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.framework_oracle"),
                version: 1,
                name: "Verify Structural & Stratigraphic Framework".into(),
                category: OperatorCategory::QualityControl,
                description: "Cross-validates all faults (bedding cross-cut, planarity, throw break), horizons (waveform, crossings, terminations), and cross-fault block correlations.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic").optional_port()],
                outputs: vec![PortSpec {
                    key: "report".into(),
                    label: "Framework Oracle Report".into(),
                    kind: PortKind::ReportJson,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["verify_framework".into(), "framework_oracle".into()],
                doc: None,
            },
        }
    }
}

impl Default for StratigraphicFrameworkOracleOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for StratigraphicFrameworkOracleOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let recon = read_recon_volume(raw.store.as_ref(), &ws.survey, 12_000_000, ctx)?;
        let dip_il = ws
            .volume_by_role(VolumeRole::DipInline)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));
        let dip_xl = ws
            .volume_by_role(VolumeRole::DipCrossline)
            .filter(|_| recon.strides == [1, 1, 1])
            .map(|e| e.store.read_brick(TrcKeyZSampling::full(&ws.survey)));

        let faults_eval: Vec<FaultSurface> = ws
            .faults
            .iter()
            .filter(|f| f.visible)
            .map(|f| {
                let mut fc = f.clone();
                if recon.strides != [1, 1, 1] {
                    for st in &mut fc.sticks {
                        for pt in &mut st.points {
                            pt[0] /= recon.strides[0] as f32;
                            pt[1] /= recon.strides[1] as f32;
                            pt[2] /= recon.strides[2] as f32;
                        }
                    }
                }
                fc
            })
            .collect();

        // Downsample horizons to recon grid when operating on multi-GB recon stride
        let active_full_horizons: Vec<&Horizon3D> = ws
            .horizons
            .iter()
            .filter(|h| h.visible && h.pick_count() > 0)
            .collect();
        let horizons_eval: Vec<Horizon3D> = active_full_horizons
            .iter()
            .map(|h| {
                if recon.strides == [1, 1, 1] {
                    (*h).clone()
                } else {
                    let r_il = recon.survey.n_il();
                    let r_xl = recon.survey.n_xl();
                    let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                    dh.surface_kind = h.surface_kind;
                    dh.age_rank = h.age_rank;
                    for ri in 0..r_il {
                        let si = (ri * recon.strides[0]).min(h.n_il.saturating_sub(1));
                        for rx in 0..r_xl {
                            let sx = (rx * recon.strides[1]).min(h.n_xl.saturating_sub(1));
                            if let Some(z) = h.get(si, sx) {
                                dh.set(ri, rx, z / recon.strides[2] as f32);
                            }
                        }
                    }
                    dh
                }
            })
            .collect();

        let mut report = verify_stratigraphic_framework_oracle(
            &faults_eval,
            &horizons_eval,
            &recon.brick,
            dip_il.as_ref(),
            dip_xl.as_ref(),
            &recon.survey,
            &ws.wells,
        );
        if recon.strides != [1, 1, 1] {
            for (hr, full_h) in report
                .horizon_reports
                .iter_mut()
                .zip(active_full_horizons.iter())
            {
                hr.termination_summary = full_h.termination_summary();
            }
        }
        let ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Framework Oracle {}: {}/{} faults, {}/{} horizons, score {:.0}% ({} contradiction(s))",
            if report.passed { "PASSED" } else { "FLAGGED" },
            report.faults_passed,
            report.faults_total,
            report.horizons_passed,
            report.horizons_total,
            report.framework_score * 100.0,
            report.contradictions.len()
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            ..Default::default()
        };
        delta.report_json = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
        Ok(delta)
    }
}

/// Register all 18 additional QC, Surface, Detection, Channel, Stratigraphy, and Full-Survey Tier-2 [`Operator`]s.
pub fn register_extra_operators(catalog: &RuntimeCatalog) {
    catalog.register_operator(Arc::new(SpectrumQcOperator::new()));
    catalog.register_operator(Arc::new(VerifyHorizonOracleOperator::new()));
    catalog.register_operator(Arc::new(VerifyWellTieOracleOperator::new()));
    catalog.register_operator(Arc::new(VerifyRgtOracleOperator::new()));
    catalog.register_operator(Arc::new(FrequencyForwardModelOperator::new()));
    catalog.register_operator(Arc::new(MakeHorizonSurfaceOperator::new()));
    catalog.register_operator(Arc::new(HorizonAttributeMapOperator::new()));
    catalog.register_operator(Arc::new(HorizonIsopachOperator::new()));
    catalog.register_operator(Arc::new(ExtractFaultSurfacesOperator::new()));
    catalog.register_operator(Arc::new(DetectSaltDiapirsOperator::new()));
    catalog.register_operator(Arc::new(DetectGasDhiOperator::new()));
    catalog.register_operator(Arc::new(DetectHorizonClosuresOperator::new()));
    catalog.register_operator(Arc::new(ExtractGeobodiesOperator::new()));
    catalog.register_operator(Arc::new(StructureScanOperator::new()));
    catalog.register_operator(Arc::new(ExtractChannelsOperator::new()));
    catalog.register_operator(Arc::new(FullSurveyAutoPipelineOperator::new()));
    catalog.register_operator(Arc::new(AutoStratigraphyOperator::new()));
    catalog.register_operator(Arc::new(StratigraphicFrameworkOracleOperator::new()));
}
