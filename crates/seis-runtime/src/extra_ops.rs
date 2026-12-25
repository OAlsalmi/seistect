use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;

use seis_attrib::{
    AttributeKind, ComputeBackend, DipConfig, FaultLikelihoodKernel, RustCpuBackend,
    compute_amplitude_spectrum, compute_curvature_3d, compute_structure_tensor_dip,
};
use seis_core::{
    ColormapPreset, RangeStep, SliceAxis, SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain,
};
use seis_interp::{
    ActiveContourParams, AutoStratigraphyConfig, ChannelDetectInputs,
    ChannelDetectParams, DhiDetectContext, EvidenceItem, FaultExtractParams, FaultSurface,
    FindingStatus, Geobody3D, GeologicalHypothesis, GeologicalStructure, GeologicalSynthesis,
    GeometryRef, Horizon3D, HorizonAttrMode, HorizonAttributeMap, HorizonTracker,
    OrientedFaultInputs, PickProvenance, Polygon3D, SeedPoint, StratigraphyInputs,
    StructureRenderMode, StructureScanMode, StructureScanParams, StructureStatus,
    SurgicalRetrackParams, TrackEvent, TrackerConfig, WaveletExtractionMode, WellBore,
    WellTieStudioParams, apply_well_tie_calibration, auto_interpret_stratigraphy,
    classify_stratal_terminations_and_paraconformities, compute_isopach, compute_well_tie_oracle,
    default_color_for_structure_kind, detect_channels, detect_gas_dhi_anomalies_gated,
    detect_horizon_closures_with_faults, detect_salt_diapirs, extract_fault_surfaces_oriented,
    extract_geobodies, refine_geobody_active_contour, retrack_horizon_roi,
    run_frequency_sweep_forward_model, run_visual_critique_audit, run_well_tie_studio,
    seismic_structure_scan, tie_horizons_to_wells, verify_horizon_oracle, verify_rgt_oracle_store,
    verify_stratigraphic_framework_oracle,
};
use seis_io::{DEFAULT_BRICK_DIM, InMemoryVolume, VolumeId, VolumeRole, VolumeStore};
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, EnumChoice, ExecContext, ExecutionHint,
    JobClass, KernelCtx, OpError, OperatorCategory, OperatorDag, OperatorDagNode,
    OperatorDescriptor, OperatorId, OperatorRegistry, OutputStorage, ParamMap, ParamSpec,
    PortKind, PortSpec, SafetyTier, SbrkOutputGuard,
};
use serde_json::json;

use crate::builtin_ops::{find_horizon_in_req, run_with_atomic_bridge};
use crate::operator::{InputBinding, Operator, OperatorRequest, RuntimeCatalog};
use crate::workspace::{DeltaVolumeOutput, UiCommitHints, WorkspaceDelta, WorkspaceReadView};

/// Helper: evaluate a Tier-1 `BrickKernel` directly over in-memory brick(s) with cooperative cancellation.
/// Compute vertical reflector-convergence magnitude directly from precomputed GST dip volumes
/// (`|∂n_bed/∂z|`) without recomputing GST dip redundantly.
pub(crate) fn compute_reflector_convergence_from_dip(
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

pub(crate) fn eval_brick_kernel_in_mem<K: BrickKernel>(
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
        spacing: survey.kernel_spacing(),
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

    let recon_survey = full_survey.strided([s_il, s_xl, s_z]);
    Ok(ReconVolume {
        brick: out,
        survey: recon_survey,
        strides: [s_il, s_xl, s_z],
    })
}

/// Bounded-memory out-of-core trilinear upsampler streaming a coarse `recon` brick into a
/// full-resolution disk-backed `.sbrk` bricked volume via RAII [`SbrkOutputGuard`] (peak RAM < 16 MB).
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_recon_brick_to_sbrk(
    recon: &VolumeBrick,
    strides: [usize; 3],
    value_scale: f32,
    full_survey: &SurvInfo,
    dir: &std::path::Path,
    brick_dim: usize,
    stem: &str,
    ctx: &ExecContext,
) -> Result<(Arc<dyn VolumeStore>, std::path::PathBuf, String), OpError> {
    std::fs::create_dir_all(dir)?;
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe}.sbrk"));
    let mut guard = SbrkOutputGuard::create(&path, full_survey.clone(), brick_dim)?;
    let (r_il, r_xl, r_z) = (recon.layout.n_il, recon.layout.n_xl, recon.layout.n_z);
    let max_ri = (r_il.saturating_sub(1)) as f32;
    let max_rx = (r_xl.saturating_sub(1)) as f32;
    let max_rz = (r_z.saturating_sub(1)) as f32;
    let s_il = strides[0].max(1) as f32;
    let s_xl = strides[1].max(1) as f32;
    let s_z = strides[2].max(1) as f32;
    let (nbi, nbx, nbz) = guard.brick_counts();

    for bi in 0..nbi {
        for bx in 0..nbx {
            for bz in 0..nbz {
                ctx.check_cancelled()?;
                let samp = guard.brick_sampling(bi, bx, bz);
                let l_il = samp.il_end - samp.il_start;
                let l_xl = samp.xl_end - samp.xl_start;
                let l_z = samp.z_end - samp.z_start;
                let mut sub = VolumeBrick::zeros(l_il, l_xl, l_z);
                for li in 0..l_il {
                    let fi = ((samp.il_start + li) as f32 / s_il).clamp(0.0, max_ri);
                    let i0 = fi.floor() as usize;
                    let i1 = (i0 + 1).min(r_il.saturating_sub(1));
                    let wi = fi - i0 as f32;
                    for lx in 0..l_xl {
                        let fx = ((samp.xl_start + lx) as f32 / s_xl).clamp(0.0, max_rx);
                        let x0 = fx.floor() as usize;
                        let x1 = (x0 + 1).min(r_xl.saturating_sub(1));
                        let wx = fx - x0 as f32;
                        let t00 = recon.trace(i0, x0);
                        let t01 = recon.trace(i0, x1);
                        let t10 = recon.trace(i1, x0);
                        let t11 = recon.trace(i1, x1);
                        for lz in 0..l_z {
                            let fz = ((samp.z_start + lz) as f32 / s_z).clamp(0.0, max_rz);
                            let z0 = fz.floor() as usize;
                            let z1 = (z0 + 1).min(r_z.saturating_sub(1));
                            let wz = fz - z0 as f32;
                            let c00 = t00[z0] * (1.0 - wz) + t00[z1] * wz;
                            let c01 = t01[z0] * (1.0 - wz) + t01[z1] * wz;
                            let c10 = t10[z0] * (1.0 - wz) + t10[z1] * wz;
                            let c11 = t11[z0] * (1.0 - wz) + t11[z1] * wz;
                            let c0 = c00 * (1.0 - wx) + c01 * wx;
                            let c1 = c10 * (1.0 - wx) + c11 * wx;
                            let v = (c0 * (1.0 - wi) + c1 * wi) * value_scale;
                            sub.set(li, lx, lz, if v.is_finite() { v } else { 0.0 });
                        }
                    }
                }
                guard.write_brick(bi, bx, bz, &sub)?;
            }
        }
    }
    let fin_scope = ctx.scope(0.96, 1.0, format!("Finalizing {stem} LOD pyramid"));
    let vol = guard.finish(&ctx.cancel, &fin_scope)?;
    Ok((Arc::new(vol), path, format!("MMAP {brick_dim}³ SBRK")))
}

/// Bounded-memory out-of-core nearest-neighbor upsampler streaming a discrete integer-label
/// `recon` brick (e.g., 3D Seismic Facies classes `-1, 0..k-1`) into a full-resolution
/// disk-backed `.sbrk` bricked volume via RAII [`SbrkOutputGuard`] (peak RAM < 16 MB) without
/// introducing fractional blur across class boundaries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upsample_recon_labels_to_sbrk(
    recon: &VolumeBrick,
    strides: [usize; 3],
    full_survey: &SurvInfo,
    dir: &std::path::Path,
    brick_dim: usize,
    stem: &str,
    ctx: &ExecContext,
) -> Result<(Arc<dyn VolumeStore>, std::path::PathBuf, String), OpError> {
    std::fs::create_dir_all(dir)?;
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe}.sbrk"));
    let mut guard = SbrkOutputGuard::create(&path, full_survey.clone(), brick_dim)?;
    let (r_il, r_xl, r_z) = (recon.layout.n_il, recon.layout.n_xl, recon.layout.n_z);
    let max_ri = r_il.saturating_sub(1);
    let max_rx = r_xl.saturating_sub(1);
    let max_rz = r_z.saturating_sub(1);
    let s_il = strides[0].max(1) as f32;
    let s_xl = strides[1].max(1) as f32;
    let s_z = strides[2].max(1) as f32;
    let (nbi, nbx, nbz) = guard.brick_counts();

    for bi in 0..nbi {
        for bx in 0..nbx {
            for bz in 0..nbz {
                ctx.check_cancelled()?;
                let samp = guard.brick_sampling(bi, bx, bz);
                let l_il = samp.il_end - samp.il_start;
                let l_xl = samp.xl_end - samp.xl_start;
                let l_z = samp.z_end - samp.z_start;
                let mut sub = VolumeBrick::zeros(l_il, l_xl, l_z);
                for li in 0..l_il {
                    let ri = (((samp.il_start + li) as f32 / s_il).round().max(0.0) as usize)
                        .min(max_ri);
                    for lx in 0..l_xl {
                        let rx = (((samp.xl_start + lx) as f32 / s_xl).round().max(0.0) as usize)
                            .min(max_rx);
                        let trc = recon.trace(ri, rx);
                        for lz in 0..l_z {
                            let rz = (((samp.z_start + lz) as f32 / s_z).round().max(0.0) as usize)
                                .min(max_rz);
                            let v = trc[rz];
                            sub.set(li, lx, lz, if v.is_finite() { v } else { -1.0 });
                        }
                    }
                }
                guard.write_brick(bi, bx, bz, &sub)?;
            }
        }
    }
    let fin_scope = ctx.scope(0.96, 1.0, format!("Finalizing {stem} LOD pyramid"));
    let vol = guard.finish(&ctx.cancel, &fin_scope)?;
    Ok((Arc::new(vol), path, format!("MMAP {brick_dim}³ SBRK")))
}

#[inline]
fn sample_trace_catmull_rom(trc: &[f32], z: f32) -> f32 {
    let n = trc.len();
    if n == 0 || !z.is_finite() {
        return 0.0;
    }
    let zc = z.clamp(0.0, (n - 1) as f32);
    let i1 = (zc.floor() as usize).min(n - 1);
    let t = zc - i1 as f32;
    if t <= 1e-6 {
        let v = trc[i1];
        return if v.is_finite() { v } else { 0.0 };
    }
    let i0 = i1.saturating_sub(1);
    let i2 = (i1 + 1).min(n - 1);
    let i3 = (i1 + 2).min(n - 1);
    let p0 = trc[i0];
    let p1 = trc[i1];
    let p2 = trc[i2];
    let p3 = trc[i3];
    if !(p0.is_finite() && p1.is_finite() && p2.is_finite() && p3.is_finite()) {
        let v = p1 * (1.0 - t) + p2 * t;
        return if v.is_finite() { v } else { 0.0 };
    }
    let t2 = t * t;
    let t3 = t2 * t;
    let v = 0.5
        * ((2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
    if v.is_finite() { v } else { 0.0 }
}

/// Bounded-memory native-bandwidth full-resolution seismic resampler using a smooth monotonic
/// coarse recon forward map `M(il, xl, z_orig) -> z_target` (in recon sample-index units).
///
/// Streams one `brick_dim × brick_dim × n_z` brick column at a time (`<= 24 MB` RAM on 1501-sample
/// traces), trilinearly interpolates `M` scaled by `strides[2]`, monotonically inverts `M` along
/// each trace in `O(n_z)` via a two-pointer scan, and Catmull-Rom samples the **full-resolution
/// raw seismic trace** directly into an RAII [`SbrkOutputGuard`] `.sbrk` volume.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resample_full_res_seismic_by_recon_map_to_sbrk(
    raw_store: &dyn VolumeStore,
    recon_fwd_map: &VolumeBrick,
    strides: [usize; 3],
    full_survey: &SurvInfo,
    dir: &std::path::Path,
    brick_dim: usize,
    stem: &str,
    ctx: &ExecContext,
) -> Result<(Arc<dyn VolumeStore>, std::path::PathBuf, String), OpError> {
    std::fs::create_dir_all(dir)?;
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe}.sbrk"));
    let mut guard = SbrkOutputGuard::create(&path, full_survey.clone(), brick_dim)?;
    let (r_il, r_xl, r_z) = (
        recon_fwd_map.layout.n_il,
        recon_fwd_map.layout.n_xl,
        recon_fwd_map.layout.n_z,
    );
    let n_z = full_survey.n_z();
    if r_il == 0 || r_xl == 0 || r_z == 0 || n_z == 0 {
        let fin_scope = ctx.scope(0.96, 1.0, format!("Finalizing {stem} LOD pyramid"));
        let vol = guard.finish(&ctx.cancel, &fin_scope)?;
        return Ok((Arc::new(vol), path, format!("MMAP {brick_dim}³ SBRK")));
    }
    let max_ri = (r_il.saturating_sub(1)) as f32;
    let max_rx = (r_xl.saturating_sub(1)) as f32;
    let max_rz = (r_z.saturating_sub(1)) as f32;
    let s_il = strides[0].max(1) as f32;
    let s_xl = strides[1].max(1) as f32;
    let s_z = strides[2].max(1) as f32;
    let (nbi, nbx, nbz) = guard.brick_counts();

    for bi in 0..nbi {
        for bx in 0..nbx {
            ctx.check_cancelled()?;
            let col_samp = guard.brick_sampling(bi, bx, 0);
            let il_start = col_samp.il_start;
            let il_end = col_samp.il_end;
            let xl_start = col_samp.xl_start;
            let xl_end = col_samp.xl_end;
            let l_il = il_end - il_start;
            let l_xl = xl_end - xl_start;

            let raw_col = raw_store.read_brick(TrcKeyZSampling {
                il_start,
                il_end,
                xl_start,
                xl_end,
                z_start: 0,
                z_end: n_z,
            });

            let mut out_col = vec![0.0f32; l_il * l_xl * n_z];
            out_col
                .par_chunks_mut(n_z)
                .enumerate()
                .for_each(|(t_idx, dst_trc)| {
                    let li = t_idx / l_xl;
                    let lx = t_idx % l_xl;
                    let il = il_start + li;
                    let xl = xl_start + lx;

                    let fi = (il as f32 / s_il).clamp(0.0, max_ri);
                    let i0 = fi.floor() as usize;
                    let i1 = (i0 + 1).min(r_il.saturating_sub(1));
                    let wi = fi - i0 as f32;

                    let fx = (xl as f32 / s_xl).clamp(0.0, max_rx);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(r_xl.saturating_sub(1));
                    let wx = fx - x0 as f32;

                    let t00 = recon_fwd_map.trace(i0, x0);
                    let t01 = recon_fwd_map.trace(i0, x1);
                    let t10 = recon_fwd_map.trace(i1, x0);
                    let t11 = recon_fwd_map.trace(i1, x1);

                    // Bilinear horizontal interpolation of recon forward map scaled to full-res Z
                    let mut m_recon = vec![0.0f32; r_z];
                    for rz in 0..r_z {
                        let c0 = t00[rz] * (1.0 - wx) + t01[rz] * wx;
                        let c1 = t10[rz] * (1.0 - wx) + t11[rz] * wx;
                        let mv = (c0 * (1.0 - wi) + c1 * wi) * s_z;
                        m_recon[rz] = if mv.is_finite() { mv } else { rz as f32 * s_z };
                    }

                    // Linear vertical interpolation onto full-res Z with strict monotonicity
                    let mut m_full = vec![0.0f32; n_z];
                    for z_orig in 0..n_z {
                        let fz_raw = z_orig as f32 / s_z;
                        let mut mv = if fz_raw <= max_rz {
                            let z0 = fz_raw.floor() as usize;
                            let z1 = (z0 + 1).min(r_z.saturating_sub(1));
                            let wz = fz_raw - z0 as f32;
                            m_recon[z0] * (1.0 - wz) + m_recon[z1] * wz
                        } else {
                            m_recon[r_z - 1] + (fz_raw - max_rz) * s_z
                        };
                        if !mv.is_finite() {
                            mv = z_orig as f32;
                        }
                        if z_orig > 0 && mv < m_full[z_orig - 1] + 1e-4 {
                            mv = m_full[z_orig - 1] + 1e-4;
                        }
                        m_full[z_orig] = mv;
                    }

                    // O(n_z) monotonic two-pointer inversion + Catmull-Rom raw seismic sampling
                    let src_trc = raw_col.trace(li, lx);
                    let u_min = m_full[0];
                    let u_max = m_full[n_z - 1];
                    let mut k = 0usize;
                    for (z_tgt, out_v) in dst_trc.iter_mut().enumerate() {
                        let t = z_tgt as f32;
                        if t < u_min || t > u_max {
                            *out_v = 0.0;
                            continue;
                        }
                        while k + 1 < n_z - 1 && m_full[k + 1] < t {
                            k += 1;
                        }
                        let denom = (m_full[k + 1] - m_full[k]).max(1e-6);
                        let frac = ((t - m_full[k]) / denom).clamp(0.0, 1.0);
                        let z_orig = k as f32 + frac;
                        *out_v = sample_trace_catmull_rom(src_trc, z_orig);
                    }
                });

            drop(raw_col);

            // Slice the resampled brick column into brick_dim³ bricks for SbrkOutputGuard
            for bz in 0..nbz {
                ctx.check_cancelled()?;
                let samp = guard.brick_sampling(bi, bx, bz);
                let l_z = samp.z_end - samp.z_start;
                let mut sub = VolumeBrick::zeros(l_il, l_xl, l_z);
                for li in 0..l_il {
                    for lx in 0..l_xl {
                        let src_off = (li * l_xl + lx) * n_z + samp.z_start;
                        let dst_trc = sub.trace_mut(li, lx);
                        dst_trc.copy_from_slice(&out_col[src_off..(src_off + l_z)]);
                    }
                }
                guard.write_brick(bi, bx, bz, &sub)?;
            }
        }
    }

    let fin_scope = ctx.scope(0.96, 1.0, format!("Finalizing {stem} LOD pyramid"));
    let vol = guard.finish(&ctx.cancel, &fin_scope)?;
    Ok((
        Arc::new(vol),
        path,
        format!("MMAP {brick_dim}³ Full-Res SBRK"),
    ))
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

pub(crate) fn lift_polygon_to_full(poly: &mut Polygon3D, strides: [usize; 3], full: &SurvInfo) {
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

/// Bounded-memory full-resolution waveform snap & light fault-preserving refinement for a lifted
/// recon horizon (`strides != [1, 1, 1]`). Streams `64×64` brick columns (`DEFAULT_BRICK_DIM`,
/// peak RAM `< 16 MB`) from `store` so horizons lock dead-on to native full-res reflectors
/// without `strides[2]` recon terraces or `strides[0]×strides[1]` step blocks.
pub(crate) fn refine_lifted_horizon_on_store(
    store: &dyn VolumeStore,
    full_survey: &SurvInfo,
    hor: &mut Horizon3D,
    strides: [usize; 3],
    upper_z: Option<&[f32]>,
    lower_z: Option<&[f32]>,
    ctx: &ExecContext,
) -> Result<(), OpError> {
    if strides == [1, 1, 1] {
        return Ok(());
    }
    let n_il = hor.n_il.min(full_survey.n_il());
    let n_xl = hor.n_xl.min(full_survey.n_xl());
    let n_z = full_survey.n_z();
    if n_il == 0 || n_xl == 0 || n_z < 6 {
        return Ok(());
    }
    let max_z_f = (n_z - 1) as f32;
    let max_snap = (strides[2] as f32 * 0.90).clamp(1.5, 4.0);

    // 1. Conformable horizons: snap to nearest full-res local extremum matching dominant polarity.
    //    (Unconformities are polarity-independent truncation envelopes -> skip single-polarity snap.)
    if !hor.surface_kind.is_unconformity() {
        // Sparse sample along the lifted surface (<= 64 single-trace windows) to find dominant polarity
        let step_il = (n_il / 8).max(1);
        let step_xl = (n_xl / 8).max(1);
        let mut pos_score = 0.0f64;
        let mut neg_score = 0.0f64;
        let sparse_hw = (max_snap.ceil() as usize).max(2);
        for il in (0..n_il).step_by(step_il) {
            for xl in (0..n_xl).step_by(step_xl) {
                let Some(z0) = hor.get(il, xl) else {
                    continue;
                };
                if !z0.is_finite() {
                    continue;
                }
                let zc_i = z0.round().clamp(0.0, max_z_f) as usize;
                let zs = zc_i.saturating_sub(sparse_hw);
                let ze = (zc_i + sparse_hw + 1).min(n_z);
                let b = store.read_brick(TrcKeyZSampling {
                    il_start: il,
                    il_end: il + 1,
                    xl_start: xl,
                    xl_end: xl + 1,
                    z_start: zs,
                    z_end: ze,
                });
                let trc = b.trace(0, 0);
                let zr = (z0 - zs as f32).clamp(0.0, (trc.len().saturating_sub(1)) as f32);
                let i0 = (zr.floor() as usize).min(trc.len().saturating_sub(1));
                let i1 = (i0 + 1).min(trc.len().saturating_sub(1));
                let frac = zr - i0 as f32;
                let amp = trc[i0] * (1.0 - frac) + trc[i1] * frac;
                if amp.is_finite() {
                    if amp >= 0.0 {
                        pos_score += amp as f64;
                    } else {
                        neg_score += (-amp) as f64;
                    }
                }
            }
        }
        let want_peak = pos_score >= neg_score;

        let tile = DEFAULT_BRICK_DIM;
        let rms_hw = 16usize;
        let pad_z = (max_snap.ceil() as usize + 2).max(rms_hw);
        let mut snapped = hor.z_grid.as_slice().to_vec();

        for il0 in (0..n_il).step_by(tile) {
            let il1 = (il0 + tile).min(n_il);
            for xl0 in (0..n_xl).step_by(tile) {
                ctx.check_cancelled()?;
                let xl1 = (xl0 + tile).min(n_xl);
                let mut z_min = usize::MAX;
                let mut z_max = 0usize;
                for il in il0..il1 {
                    for xl in xl0..xl1 {
                        let zv = hor.z_grid[il * hor.n_xl + xl];
                        if zv.is_finite() {
                            let zi = zv.round().clamp(0.0, max_z_f) as usize;
                            z_min = z_min.min(zi);
                            z_max = z_max.max(zi);
                        }
                    }
                }
                if z_min == usize::MAX {
                    continue;
                }
                let z_start = z_min.saturating_sub(pad_z);
                let z_end = (z_max + pad_z + 1).min(n_z);
                let col_brick = store.read_brick(TrcKeyZSampling {
                    il_start: il0,
                    il_end: il1,
                    xl_start: xl0,
                    xl_end: xl1,
                    z_start,
                    z_end,
                });
                let trc_len = z_end - z_start;
                if trc_len < 3 {
                    continue;
                }
                for il in il0..il1 {
                    for xl in xl0..xl1 {
                        let idx = il * hor.n_xl + xl;
                        let z0 = hor.z_grid[idx];
                        if !z0.is_finite() {
                            continue;
                        }
                        let trc = col_brick.trace(il - il0, xl - xl0);
                        let zc = z0 - z_start as f32;
                        let c_i = zc.round().clamp(0.0, (trc_len - 1) as f32) as usize;
                        let r_lo = c_i.saturating_sub(rms_hw);
                        let r_hi = (c_i + rms_hw).min(trc_len - 1);
                        let mut ss = 0.0f64;
                        let mut r_cnt = 0usize;
                        for &v in &trc[r_lo..=r_hi] {
                            if v.is_finite() {
                                ss += (v as f64) * (v as f64);
                                r_cnt += 1;
                            }
                        }
                        let local_rms = (ss / r_cnt.max(1) as f64).sqrt() as f32;
                        if local_rms <= 1e-6 {
                            continue;
                        }
                        let min_amp = 0.15 * local_rms;
                        let s_lo = ((zc - max_snap).floor().max(1.0) as usize).min(trc_len - 2);
                        let s_hi = ((zc + max_snap).ceil().max(1.0) as usize).min(trc_len - 2);
                        if s_lo > s_hi {
                            continue;
                        }
                        let uz = upper_z
                            .and_then(|u| u.get(idx).copied())
                            .filter(|v| v.is_finite());
                        let lz = lower_z
                            .and_then(|l| l.get(idx).copied())
                            .filter(|v| v.is_finite());

                        let mut best_z: Option<f32> = None;
                        let mut best_dist = f32::INFINITY;
                        let mut best_amp = 0.0f32;
                        for zi in s_lo..=s_hi {
                            let (v0, v1, v2) = (trc[zi - 1], trc[zi], trc[zi + 1]);
                            if !(v0.is_finite() && v1.is_finite() && v2.is_finite()) {
                                continue;
                            }
                            let is_match = if want_peak {
                                v1 >= v0 && v1 >= v2 && v1 > min_amp
                            } else {
                                v1 <= v0 && v1 <= v2 && (-v1) > min_amp
                            };
                            if !is_match {
                                continue;
                            }
                            let denom = v0 - 2.0 * v1 + v2;
                            let sub = if denom.abs() > 1e-6 {
                                (0.5 * (v0 - v2) / denom).clamp(-0.5, 0.5)
                            } else {
                                0.0
                            };
                            let cand_z = (z_start as f32 + zi as f32 + sub).clamp(0.0, max_z_f);
                            let dist = (cand_z - z0).abs();
                            if dist > max_snap {
                                continue;
                            }
                            if uz.is_some_and(|u| cand_z <= u + 1.0)
                                || lz.is_some_and(|l| cand_z >= l - 1.0)
                            {
                                continue;
                            }
                            let mag = v1.abs();
                            if dist + 1e-4 < best_dist
                                || ((dist - best_dist).abs() <= 1e-4 && mag > best_amp)
                            {
                                best_dist = dist;
                                best_amp = mag;
                                best_z = Some(cand_z);
                            }
                        }
                        if let Some(cz) = best_z {
                            snapped[idx] = cz;
                        }
                    }
                }
            }
        }
        hor.z_grid = snapped.into();
    }

    // 2. Two passes of light fault-preserving 3×3 smoothing (only neighbors with `|dz| <= 3.0`)
    for _pass in 0..2 {
        ctx.check_cancelled()?;
        let prev = hor.z_grid.as_slice().to_vec();
        let dst = hor.z_grid.as_mut_slice();
        for il in 0..n_il {
            for xl in 0..n_xl {
                let idx = il * hor.n_xl + xl;
                let zc = prev[idx];
                if !zc.is_finite() {
                    continue;
                }
                let mut sum = zc * 4.0;
                let mut wsum = 4.0f32;
                for di in -1isize..=1 {
                    let ni = il as isize + di;
                    if ni < 0 || ni >= n_il as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if di == 0 && dx == 0 {
                            continue;
                        }
                        let nx = xl as isize + dx;
                        if nx < 0 || nx >= n_xl as isize {
                            continue;
                        }
                        let zn = prev[ni as usize * hor.n_xl + nx as usize];
                        if zn.is_finite() && (zn - zc).abs() <= 3.0 {
                            let w = if di == 0 || dx == 0 { 2.0 } else { 1.0 };
                            sum += zn * w;
                            wsum += w;
                        }
                    }
                }
                dst[idx] = (sum / wsum).clamp(0.0, max_z_f);
            }
        }
    }
    Ok(())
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

pub(crate) fn compute_sweetness_brick(brick: &VolumeBrick, dt_ms: f32) -> VolumeBrick {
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
    ops: Option<Arc<seis_ops::OperatorRegistry>>,
}

impl FullSurveyAutoPipelineOperator {
    pub fn new() -> Self {
        Self::build(None)
    }

    pub fn with_registry(ops: Arc<seis_ops::OperatorRegistry>) -> Self {
        Self::build(Some(ops))
    }

    fn build(ops: Option<Arc<seis_ops::OperatorRegistry>>) -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.detect.full_survey_pipeline"),
                version: 3,
                name: "Interpret Full Survey (Self-Improving 8-Stage Recipe)".into(),
                category: OperatorCategory::Detection,
                description: "Stage-cached 8-stage 3-domain self-improving pipeline: Adaptive Conditioning (Footprint Notch + Hale SOF Diffusion) -> 360° FaultLikelihood + Wu & Fomel OSV + Wu & Hale Unconformity Likelihood -> Hale Fault Skinning + 3D Unfaulting -> Polarity-Independent Unconformities -> Multi-Horizon MHE Stack -> Constrained RGT Flattening -> Flattened Frangi Vesselness + Closed Bank-to-Bank Channel Polygons -> Exact RGT⁻¹ Unwarp -> Closures, DHIs, Well Ties & Iterative Oracle Auto-Tuning with Rollback.".into(),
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
                    ParamSpec::bool("include_channels", "Extract 3D Channels & Polygons", true),
                    ParamSpec::bool("include_salt_dhi", "Check Salt & Gas DHIs", true),
                    ParamSpec::bool("include_closures", "Map Structural Closures", true),
                    ParamSpec::int("max_faults", "Max Faults", 12, 0, 24),
                    ParamSpec::int("max_horizons", "Max Stratigraphic Horizons", 7, 0, 16),
                    ParamSpec::int("max_channels", "Max 3D Channels", 4, 0, 12),
                    ParamSpec::int("max_salts", "Max Salt Diapirs", 3, 0, 10),
                    ParamSpec::int("max_gas", "Max Gas DHIs", 4, 0, 16),
                    ParamSpec::int("max_closures", "Max Closures / Horizon", 3, 0, 10),
                    ParamSpec::bool("enable_conditioning", "Condition Seismic (SOF + Footprint)", true),
                    ParamSpec::bool("enable_unfaulting", "3D Unfaulting & Throw Check", true),
                    ParamSpec::bool("enable_rgt_flatten", "Constrained RGT Flattening", true),
                    ParamSpec::bool("use_mhe_stack", "Multi-Horizon MHE Stack", true),
                    ParamSpec::int("self_improve_passes", "Self-Improvement Passes", 2, 0, 4),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec![
                    "full_survey_pipeline".into(),
                    "interpret_full_survey".into(),
                    "one_click_interpret".into(),
                ],
                doc: None,
            },
            ops,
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

        let max_faults = if inc_faults { p.get_usize("max_faults", 12) } else { 0 };
        let max_horizons = if inc_surfaces { p.get_usize("max_horizons", 7) } else { 0 };
        let max_channels = if inc_channels { p.get_usize("max_channels", 4) } else { 0 };
        let max_salts = if inc_salt_dhi { p.get_usize("max_salts", 3) } else { 0 };
        let max_gas = if inc_salt_dhi { p.get_usize("max_gas", 4) } else { 0 };
        let max_closures = if inc_closures { p.get_usize("max_closures", 3) } else { 0 };

        // Bounded-memory out-of-core reconnaissance read (respects seistect-streaming-memory <= 16M cap;
        // 10M budget keeps medium real surveys like F3 8.7M at full native [1,1,1] resolution!)
        let s_load = ctx.scope(0.0, 0.08, "Loading bounded seismic volume");
        let recon = read_recon_volume(raw.store.as_ref(), &full_survey, 10_000_000, ctx)?;
        let reuse_full = recon.strides == [1, 1, 1];
        let existing_faults: Vec<FaultSurface> = ws
            .faults
            .iter()
            .filter(|f| f.visible && f.sticks.len() >= 2)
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
        let recon_wells: Vec<WellBore> = ws
            .wells
            .iter()
            .filter(|w| !w.trajectory.is_empty())
            .map(|w| {
                let mut wc = w.clone();
                if recon.strides != [1, 1, 1] {
                    for pt in &mut wc.trajectory {
                        pt[0] /= recon.strides[0] as f32;
                        pt[1] /= recon.strides[1] as f32;
                        pt[2] /= recon.strides[2] as f32;
                    }
                }
                wc
            })
            .collect();
        s_load.finish();

        let recipe_params = crate::auto_recipe::RecipeParams {
            include_surfaces: inc_surfaces && max_horizons > 0,
            include_faults: inc_faults && max_faults > 0,
            include_channels: inc_channels && max_channels > 0,
            include_salt_dhi: inc_salt_dhi && (max_salts > 0 || max_gas > 0),
            include_closures: inc_closures && max_closures > 0,
            enable_conditioning: p.get_bool("enable_conditioning", true),
            enable_unfaulting: p.get_bool("enable_unfaulting", true),
            enable_rgt_flatten: p.get_bool("enable_rgt_flatten", true),
            use_mhe_stack: p.get_bool("use_mhe_stack", true),
            max_faults,
            max_horizons,
            max_channels,
            max_salts,
            max_gas,
            max_closures,
            self_improve_passes: p.get_usize("self_improve_passes", 2).min(4),
            ..Default::default()
        };

        let out = crate::auto_recipe::run_self_improving_recipe_with_wells(
            &recon.brick,
            &recon.survey,
            &existing_faults,
            &recon_wells,
            recipe_params,
            self.ops.as_deref(),
            req.backend_policy,
            ws.next_structure_id(),
            ws.next_geobody_id(),
            ctx,
        )?;

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let spec = out.spec;
        let framework = out.framework;
        let nf = out.accepted_faults.len();
        let nf_rejected = out.rejected_fault_diagnostics.len();
        let rejected_fault_diagnostics = out.rejected_fault_diagnostics;
        let nh = out.horizons.len();
        let nu = out.unconformity_count;
        let healed_dropouts = out.healed_dropouts;
        let n_chan = out.flattened_channels.len();
        let ns = out.salts.len();
        let n_chim = out.gas_chimneys.len();
        let n_mtc = out.mtc_slumps.len();
        let n_mound = out.carbonate_mounds.len();
        let n_poly_tiers = out.polygonal_tiers.len();
        let n_clino = out
            .sequence_stratigraphy
            .as_ref()
            .map_or(0, |s| s.clinoforms.len());
        let ng = out.gas.len();
        let nc = out.closures.len();
        let n_cutoffs = framework.cross_fault_correlations.len();
        let mut tot_fault_cutoffs = 0usize;
        let mut tot_unconf_trunc = 0usize;
        let mut tot_pinchouts = 0usize;
        let mut computed_attrs: Vec<String> = Vec::new();
        let reused_attrs: Vec<String> = Vec::new();

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            self.descriptor.safety_tier,
        );

        if inc_attrs && reuse_full {
            computed_attrs.push("SOF Diffused Seismic".into());
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "sof_conditioned".into(),
                name: "Seismic (SOF Diffused)".into(),
                role: VolumeRole::Attribute,
                storage_label: "RAM SOF".into(),
                provenance: "Auto Recipe Stage 0".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), out.conditioned_seismic)),
                sbrk_path: None,
                default_colormap: VolumeRole::SeismicRaw.default_colormap(),
                symmetric: true,
            });
            computed_attrs.push("GST Dip & Coherence".into());
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "dip_il".into(),
                name: "Dip Inline (GST)".into(),
                role: VolumeRole::DipInline,
                storage_label: "RAM GST".into(),
                provenance: "Auto Recipe Stage 1".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), out.dip_il)),
                sbrk_path: None,
                default_colormap: ColormapPreset::SeismicRwb,
                symmetric: true,
            });
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "dip_xl".into(),
                name: "Dip Crossline (GST)".into(),
                role: VolumeRole::DipCrossline,
                storage_label: "RAM GST".into(),
                provenance: "Auto Recipe Stage 1".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), out.dip_xl)),
                sbrk_path: None,
                default_colormap: ColormapPreset::SeismicRwb,
                symmetric: true,
            });
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "dip_mag".into(),
                name: "Dip Magnitude (GST)".into(),
                role: VolumeRole::DipMagnitude,
                storage_label: "RAM GST".into(),
                provenance: "Auto Recipe Stage 1".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), out.dip_mag)),
                sbrk_path: None,
                default_colormap: ColormapPreset::Turbo,
                symmetric: false,
            });
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "coherence".into(),
                name: "Structure Coherence (GST)".into(),
                role: VolumeRole::StructureCoherence,
                storage_label: "RAM GST".into(),
                provenance: "Auto Recipe Stage 1".into(),
                store: Arc::new(InMemoryVolume::new(full_survey.clone(), out.coherence)),
                sbrk_path: None,
                default_colormap: ColormapPreset::Coherence,
                symmetric: false,
            });
            if let Some(osv_b) = out.osv_score {
                computed_attrs.push("Fault OSV".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "fault_likelihood".into(),
                    name: "Fault Likelihood (OSV)".into(),
                    role: VolumeRole::FaultProbability,
                    storage_label: "RAM OSV".into(),
                    provenance: "Auto Recipe Stage 1".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), osv_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(ul_b) = out.ul_likelihood {
                computed_attrs.push("Unconformity Likelihood".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "unconformity_likelihood".into(),
                    name: "Unconformity Likelihood".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM UL".into(),
                    provenance: "Auto Recipe Stage 1".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), ul_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(gc_b) = out.chimney_likelihood {
                computed_attrs.push("Gas Chimney Likelihood".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "gas_chimney_likelihood".into(),
                    name: "Gas Chimney Likelihood".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Chimney".into(),
                    provenance: "Auto Recipe Stage 1".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), gc_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(ref fac) = out.facies_result
                && fac.num_classes > 0
            {
                computed_attrs.push("Seismic Facies (3D Cluster)".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "seismic_facies".into(),
                    name: "Seismic Facies (3D Cluster)".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Facies".into(),
                    provenance: "Auto Recipe Stage 7".into(),
                    store: Arc::new(InMemoryVolume::new(
                        full_survey.clone(),
                        fac.facies_volume.clone(),
                    )),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                });
            }
            if let Some(sb) = out.sweetness {
                computed_attrs.push("Sweetness".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "sweetness".into(),
                    name: "Sweetness".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Attr".into(),
                    provenance: "Auto Recipe Stage 6".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), sb)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Turbo,
                    symmetric: false,
                });
            }
            if let Some(kb) = out.kneg {
                computed_attrs.push("Curvature (Most Neg)".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "curvature_neg".into(),
                    name: "Curvature (Most Neg)".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Attr".into(),
                    provenance: "Auto Recipe Stage 6".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), kb)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::SeismicRwb,
                    symmetric: true,
                });
            }
            if let Some(ref ures) = out.unfault_res {
                computed_attrs.push("Unfaulted Seismic".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "unfaulted_seismic".into(),
                    name: "Unfaulted Seismic".into(),
                    role: VolumeRole::Attribute,
                    storage_label: "RAM Unfault".into(),
                    provenance: "Auto Recipe Stage 2".into(),
                    store: Arc::new(InMemoryVolume::new(
                        full_survey.clone(),
                        ures.unfaulted_seismic.clone(),
                    )),
                    sbrk_path: None,
                    default_colormap: VolumeRole::SeismicRaw.default_colormap(),
                    symmetric: true,
                });
            }
            if let (Some(flat_b), Some(rgt_b)) = (out.flattened_seismic, out.rgt_map) {
                computed_attrs.push("Flattened Seismic & RGT".into());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "flattened".into(),
                    name: "Flattened Seismic (RGT)".into(),
                    role: VolumeRole::Flattened,
                    storage_label: "RAM Flat".into(),
                    provenance: "Auto Recipe Stage 5".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), flat_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::PetrelRwb,
                    symmetric: true,
                });
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: "rgt".into(),
                    name: "Relative Geologic Time (RGT)".into(),
                    role: VolumeRole::RelativeGeologicTime,
                    storage_label: "RAM RGT".into(),
                    provenance: "Auto Recipe Stage 5".into(),
                    store: Arc::new(InMemoryVolume::new(full_survey.clone(), rgt_b)),
                    sbrk_path: None,
                    default_colormap: ColormapPreset::Spectrum,
                    symmetric: false,
                });
            }
        } else if inc_attrs
            && let OutputStorage::BrickedDir { dir, brick_dim } = &ctx.storage
        {
            // Bounded-memory out-of-core .sbrk upsampling for multi-GB surveys (`strides != [1,1,1]`)
            // streams 1 brick (64³) at a time (< 16 MB peak RAM!) so all 3 domains stay visible!
            let mut emit_sbrk = |port_key: &str,
                                 name: &str,
                                 stem: &str,
                                 role: VolumeRole,
                                 cmap: ColormapPreset,
                                 symmetric: bool,
                                 src: &VolumeBrick,
                                 z_scale: f32|
             -> Result<(), OpError> {
                let (store, path, lbl) = upsample_recon_brick_to_sbrk(
                    src,
                    recon.strides,
                    z_scale,
                    &full_survey,
                    dir,
                    *brick_dim,
                    stem,
                    ctx,
                )?;
                computed_attrs.push(name.to_string());
                delta.upsert_volumes.push(DeltaVolumeOutput {
                    port_key: port_key.to_string(),
                    name: name.to_string(),
                    role,
                    storage_label: lbl,
                    provenance: "Auto Recipe (.sbrk upsampled)".into(),
                    store,
                    sbrk_path: Some(path),
                    default_colormap: cmap,
                    symmetric,
                });
                Ok(())
            };
            if let Err(OpError::Cancelled) = emit_sbrk(
                "sof_conditioned",
                "Seismic (SOF Diffused)",
                "auto_recipe_sof",
                VolumeRole::Attribute,
                VolumeRole::SeismicRaw.default_colormap(),
                true,
                &out.conditioned_seismic,
                1.0,
            ) {
                return Err(OpError::Cancelled);
            }
            if let Some(ref osv_b) = out.osv_score
                && let Err(OpError::Cancelled) = emit_sbrk(
                    "fault_likelihood",
                    "Fault Likelihood (OSV)",
                    "auto_recipe_fault_osv",
                    VolumeRole::FaultProbability,
                    ColormapPreset::Turbo,
                    false,
                    osv_b,
                    1.0,
                )
            {
                return Err(OpError::Cancelled);
            }
            if let Some(ref ul_b) = out.ul_likelihood
                && let Err(OpError::Cancelled) = emit_sbrk(
                    "unconformity_likelihood",
                    "Unconformity Likelihood",
                    "auto_recipe_unconformity_ul",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                    ul_b,
                    1.0,
                )
            {
                return Err(OpError::Cancelled);
            }
            if let Some(ref gc_b) = out.chimney_likelihood
                && let Err(OpError::Cancelled) = emit_sbrk(
                    "gas_chimney_likelihood",
                    "Gas Chimney Likelihood",
                    "auto_recipe_gas_chimney",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                    gc_b,
                    1.0,
                )
            {
                return Err(OpError::Cancelled);
            }
            if let (Some(_flat_b), Some(rgt_b)) = (&out.flattened_seismic, &out.rgt_map)
                && let Err(OpError::Cancelled) = emit_sbrk(
                    "rgt",
                    "Relative Geologic Time (RGT)",
                    "auto_recipe_rgt",
                    VolumeRole::RelativeGeologicTime,
                    ColormapPreset::Spectrum,
                    false,
                    rgt_b,
                    recon.strides[2] as f32,
                )
            {
                return Err(OpError::Cancelled);
            }
            drop(emit_sbrk);

            if let Some(ref fac) = out.facies_result
                && fac.num_classes > 0
            {
                match upsample_recon_labels_to_sbrk(
                    &fac.facies_volume,
                    recon.strides,
                    &full_survey,
                    dir,
                    *brick_dim,
                    "auto_recipe_seismic_facies",
                    ctx,
                ) {
                    Ok((store, path, lbl)) => {
                        computed_attrs.push("Seismic Facies (3D Cluster)".to_string());
                        delta.upsert_volumes.push(DeltaVolumeOutput {
                            port_key: "seismic_facies".to_string(),
                            name: "Seismic Facies (3D Cluster)".to_string(),
                            role: VolumeRole::Attribute,
                            storage_label: lbl,
                            provenance: "Auto Recipe (nearest-neighbor facies .sbrk)".into(),
                            store,
                            sbrk_path: Some(path),
                            default_colormap: ColormapPreset::Spectrum,
                            symmetric: false,
                        });
                    }
                    Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                    Err(_) => {}
                }
            }

            if let Some(ref ures) = out.unfault_res {
                match resample_full_res_seismic_by_recon_map_to_sbrk(
                    raw.store.as_ref(),
                    &ures.unfault_map,
                    recon.strides,
                    &full_survey,
                    dir,
                    *brick_dim,
                    "auto_recipe_unfaulted",
                    ctx,
                ) {
                    Ok((store, path, lbl)) => {
                        computed_attrs.push("Unfaulted Seismic".to_string());
                        delta.upsert_volumes.push(DeltaVolumeOutput {
                            port_key: "unfaulted_seismic".to_string(),
                            name: "Unfaulted Seismic".to_string(),
                            role: VolumeRole::Attribute,
                            storage_label: lbl,
                            provenance: "Auto Recipe (full-res unfaulted .sbrk)".into(),
                            store,
                            sbrk_path: Some(path),
                            default_colormap: VolumeRole::SeismicRaw.default_colormap(),
                            symmetric: true,
                        });
                    }
                    Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                    Err(_) => {}
                }
            }
            if let (Some(_flat_b), Some(rgt_b)) = (&out.flattened_seismic, &out.rgt_map) {
                match resample_full_res_seismic_by_recon_map_to_sbrk(
                    raw.store.as_ref(),
                    rgt_b,
                    recon.strides,
                    &full_survey,
                    dir,
                    *brick_dim,
                    "auto_recipe_flattened",
                    ctx,
                ) {
                    Ok((store, path, lbl)) => {
                        computed_attrs.push("Flattened Seismic (RGT)".to_string());
                        delta.upsert_volumes.push(DeltaVolumeOutput {
                            port_key: "flattened".to_string(),
                            name: "Flattened Seismic (RGT)".to_string(),
                            role: VolumeRole::Flattened,
                            storage_label: lbl,
                            provenance: "Auto Recipe (full-res flattened .sbrk)".into(),
                            store,
                            sbrk_path: Some(path),
                            default_colormap: VolumeRole::Flattened.default_colormap(),
                            symmetric: true,
                        });
                    }
                    Err(OpError::Cancelled) => return Err(OpError::Cancelled),
                    Err(_) => {}
                }
            }
        }

        let mut next_st = ws.next_structure_id() + nf + ns + n_chim;
        for (mut f, mut st, _) in out.accepted_faults {
            lift_fault_to_full(&mut f, recon.strides, &full_survey);
            if recon.strides != [1, 1, 1]
                && seis_interp::fault_physical_planarity_ratio(&f, &full_survey) > 0.40
            {
                continue;
            }
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_faults.push(f);
            delta.upsert_structures.push(st);
        }
        // Lift all horizons to full resolution, waveform-snap onto full-res reflectors (when strided),
        // and re-enforce strict non-crossing across all pairs!
        let mut lifted_horizons: Vec<Horizon3D> = out
            .horizons
            .into_iter()
            .map(|h_recon| {
                let mut h_full = lift_horizon_to_full(h_recon, recon.strides, &full_survey);
                if recon.strides == [1, 1, 1] {
                    h_full.refresh_draped_amplitude(&recon.brick);
                }
                h_full
            })
            .collect();
        if recon.strides != [1, 1, 1] {
            for hi in 0..lifted_horizons.len() {
                let upper_z = if hi > 0 {
                    Some(lifted_horizons[hi - 1].z_grid.as_slice().to_vec())
                } else {
                    None
                };
                let lower_z = if hi + 1 < lifted_horizons.len() {
                    Some(lifted_horizons[hi + 1].z_grid.as_slice().to_vec())
                } else {
                    None
                };
                refine_lifted_horizon_on_store(
                    raw.store.as_ref(),
                    &full_survey,
                    &mut lifted_horizons[hi],
                    recon.strides,
                    upper_z.as_deref(),
                    lower_z.as_deref(),
                    ctx,
                )?;
            }
        }
        for i in 0..lifted_horizons.len() {
            for j in (i + 1)..lifted_horizons.len() {
                let (left, right) = lifted_horizons.split_at_mut(j);
                let upper = &mut left[i];
                let lower = &mut right[0];
                let n = upper.z_grid.len().min(lower.z_grid.len());
                if lower.surface_kind.is_unconformity() && !upper.surface_kind.is_unconformity() {
                    let uz = upper.z_grid.as_mut_slice();
                    let lz = lower.z_grid.as_slice();
                    for idx in 0..n {
                        if uz[idx].is_finite() && lz[idx].is_finite() && uz[idx] > lz[idx] - 1.0 {
                            uz[idx] = f32::NAN;
                        }
                    }
                } else {
                    let uz = upper.z_grid.as_slice();
                    let lz = lower.z_grid.as_mut_slice();
                    for idx in 0..n {
                        if uz[idx].is_finite() && lz[idx].is_finite() && lz[idx] < uz[idx] + 1.0 {
                            lz[idx] = f32::NAN;
                        }
                    }
                }
            }
        }
        for (hi, h_full) in lifted_horizons.into_iter().enumerate() {
            let rep = out.horizon_oracles.get(hi);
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
            if let Some(r) = rep {
                st.confidence = r.quality_score.clamp(0.35, 0.96);
                st.summary = format!(
                    "{} surface ({:.1}% coverage, mean neighbor r={:.2}, {} crossing(s); terminations: {} fault-cutoff, {} truncation/onlap, {} pinchout).",
                    h_full.surface_kind.label(),
                    r.coverage_pct,
                    r.mean_neighbor_corr,
                    r.stratigraphic_crossings.len(),
                    ts.fault_cutoff_cells,
                    ts.unconformity_truncation_cells + ts.onlap_downlap_cells,
                    ts.stratigraphic_pinchout_cells
                );
                st.conclusion = r.diagnostics.join(" ");
                st.evidence = vec![seis_interp::EvidenceItem::oracle(
                    "Horizon Oracle",
                    format!(
                        "r={:.2}, cov={:.1}%, p95 |dz|={:.1} samp, passed={}",
                        r.mean_neighbor_corr, r.coverage_pct, r.p95_step_dz_samples, r.passed
                    ),
                    Some(r.quality_score),
                    r.passed,
                )];
            } else {
                st.confidence = 0.72;
                st.summary = format!("{} surface ({} picks).", h_full.surface_kind.label(), h_full.pick_count());
            }
            st.members = vec![GeometryRef::Horizon(h_full.name.clone())];
            st.provenance = "auto_recipe_mhe_stratigraphy".into();
            delta.upsert_horizons.push(h_full);
            delta.upsert_structures.push(st);
        }

        // Lift flattened Frangi channels: geobody + CLOSED bank-to-bank margin polygon + thalweg!
        let mut n_margin_polys = 0usize;
        for ch in out.flattened_channels {
            let mut gb = ch.geobody;
            let mut margin_poly = ch.margin_polygon;
            let mut thalweg_poly = ch.thalweg_polyline;
            let mut st = ch.structure;
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_polygon_to_full(&mut margin_poly, recon.strides, &full_survey);
            lift_polygon_to_full(&mut thalweg_poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            if margin_poly.vertices.len() >= 3 {
                delta.upsert_polygons.push(margin_poly);
                n_margin_polys += 1;
            }
            if thalweg_poly.vertices.len() >= 2 {
                delta.upsert_polygons.push(thalweg_poly);
            }
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in out.salts {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in out.gas_chimneys {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in out.mtc_slumps {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut poly, mut st) in out.carbonate_mounds {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            if poly.vertices.len() >= 3 {
                delta.upsert_polygons.push(poly);
            }
            delta.upsert_structures.push(st);
        }
        for mut st in out.polygonal_structures {
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_structures.push(st);
        }
        for mut st in out.clinoform_structures {
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_structures.push(st);
        }
        for (mut gb, mut st) in out.gas {
            lift_geobody_to_full(&mut gb, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_geobodies.push(gb);
            delta.upsert_structures.push(st);
        }
        for (mut poly, mut st) in out.closures {
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            lift_structure_to_full(&mut st, recon.strides, &full_survey);
            delta.upsert_polygons.push(poly);
            delta.upsert_structures.push(st);
        }
        for mut poly in out.heave_polygons {
            lift_polygon_to_full(&mut poly, recon.strides, &full_survey);
            delta.upsert_polygons.push(poly);
        }

        // Automated Well-to-Horizon Tie calibration against all loaded wells (full-res lifted
        // horizons when available, falling back to Stage 4 recon well_ties).
        let z_unit = full_survey.z_domain.unit_label();
        let z_step = full_survey.z.step.max(1e-5);
        let well_ties_report = if !ws.wells.is_empty() {
            if !delta.upsert_horizons.is_empty() {
                Some(tie_horizons_to_wells(
                    &delta.upsert_horizons,
                    &ws.wells,
                    &full_survey,
                    60.0,
                ))
            } else {
                let vis_hors: Vec<Horizon3D> = ws
                    .horizons
                    .iter()
                    .filter(|h| h.visible)
                    .cloned()
                    .collect();
                if !vis_hors.is_empty() {
                    Some(tie_horizons_to_wells(&vis_hors, &ws.wells, &full_survey, 60.0))
                } else {
                    out.well_ties
                }
            }
        } else {
            out.well_ties
        };
        if let Some(ref wt_rep) = well_ties_report {
            for tie in &wt_rep.ties {
                let dz_samp = tie.residual_phys / z_step;
                let tight = dz_samp.abs() <= 2.5;
                if let Some(st) = delta
                    .upsert_structures
                    .iter_mut()
                    .find(|s| s.name.eq_ignore_ascii_case(&tie.horizon_name))
                {
                    st.evidence.push(seis_interp::EvidenceItem::oracle(
                        "Well-Top Auto-Tie",
                        format!(
                            "{} '{}' @ {:.1} {z_unit}: mistie {:+.1} {z_unit} ({:+.1} samp)",
                            tie.well_name, tie.marker_name, tie.marker_z_phys, tie.residual_phys, dz_samp
                        ),
                        Some(tie.residual_phys.abs()),
                        tight,
                    ));
                }
            }
        }
        let n_well_ties = well_ties_report
            .as_ref()
            .map_or(0, |r| r.matched_markers);

        let tune_summary = if out.tune_history.is_empty() {
            format!("1 pass (baseline Q={:.1}/100)", out.composite_score_q)
        } else {
            let acc_n = out.tune_history.iter().filter(|t| t.accepted).count();
            let rb_n = out.tune_history.iter().filter(|t| t.rolled_back).count();
            format!(
                "{} pass(es) ({acc_n} accepted, {rb_n} rolled back; final Q={:.1}/100)",
                out.passes_executed, out.composite_score_q
            )
        };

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
        synth.summary = format!(
            "Self-improving 8-stage interpretation of '{}' ({tune_summary}): {} volume(s), {nf} verified fault skin(s) ({nf_rejected} rejected), {n_poly_tiers} polygonal fault tier(s), {nh} horizon(s) ({nu} unconformity, {n_clino} clinoform package(s)), {n_chan} flattened channel(s) ({n_margin_polys} closed margin polygon(s)), {n_mtc} MTC slump(s), {n_mound} carbonate mound(s), {n_cutoffs} cutoff(s), {nc} closure(s), {ns} salt, {n_chim} gas chimney(s), {ng} DHI, {n_well_ties} well tie(s). Framework Oracle: {:.0}% ({}).",
            full_survey.name,
            delta.upsert_volumes.len(),
            framework.framework_score * 100.0,
            if framework.passed { "PASSED" } else { "NEEDS REVIEW" }
        );
        synth.structural_style = format!(
            "3-domain framework: {nf} fault skin(s) ({normal_cuts} normal / {reverse_cuts} reverse cutoffs), {n_poly_tiers} polygonal fault tier(s), {nu} unconformity surface(s), {nh} total horizon(s), {n_clino} clinoform package(s), {n_chan} channel system(s), {n_mtc} MTC slump(s), {n_mound} carbonate mound(s)."
        );
        synth.fluid_and_dhi_notes = if ng > 0 || n_chim > 0 {
            format!("{ng} DHI/amplitude anomaly(ies) and {n_chim} vertical gas chimney(s) detected.")
        } else {
            "No localized soft-kick gas DHIs or vertical gas chimneys passed falsification gates.".into()
        };
        synth.uncertainties.extend(framework.contradictions.iter().cloned());
        synth.uncertainties.extend(framework.warnings.iter().take(4).cloned());
        synth.recommended_next_steps = vec![
            "Inspect 5-panel visual QC contact sheet (Inline, Crossline, Unfaulted Section, Flattened Stratal Slice + Closed Channel Polygons, Wheeler Section) before confirming structures.".into(),
        ];
        synth.updated_by = "SeisTect Self-Improving 8-Stage Engine".into();

        let mid_focus = [
            full_survey.n_il() / 2,
            full_survey.n_xl() / 2,
            full_survey.n_z() / 2,
        ];
        let story_chapters = vec![
            seis_interp::StoryChapter {
                id: "ch_data_audit".into(),
                heading: "1. Conditioning, Footprint Audit & Resolution".into(),
                category: "data_audit".into(),
                narrative: format!(
                    "Survey '{}' ({}×{}×{}, {:.1} Hz dominant). Footprint audit peak axis ratio {:.1}x (detected={}). SOF diffusion σ={:.1}.",
                    full_survey.name,
                    full_survey.n_il(),
                    full_survey.n_xl(),
                    full_survey.n_z(),
                    spec.dominant_freq_hz,
                    out.footprint_audit.peak_axis_ratio,
                    out.footprint_audit.footprint_detected,
                    out.params.sof_sigma
                ),
                beats: vec![seis_interp::StoryBeat {
                    id: "beat_signal_audit".into(),
                    title: format!("Signal & Conditioning (Q={:.1}/100)", out.composite_score_q),
                    claim: format!(
                        "Dominant {:.1} Hz (band {:.0}–{:.0} Hz); footprint axis ratio {:.1}x; Mojo stages: {:?}.",
                        spec.dominant_freq_hz,
                        spec.bandwidth_low_hz,
                        spec.bandwidth_high_hz,
                        out.footprint_audit.peak_axis_ratio,
                        out.used_mojo_stages
                    ),
                    confidence: 0.92,
                    oracle_verified: true,
                    focus_grid: mid_focus,
                    slice_axis: Some("inline".into()),
                    linked_structure_names: Vec::new(),
                    evidence: Vec::new(),
                    probe_image_path: None,
                    alternative_hypotheses: Vec::new(),
                }],
            },
            seis_interp::StoryChapter {
                id: "ch_structure".into(),
                heading: "2. 3D Fault Skins, OSV & Unfaulting".into(),
                category: "structure".into(),
                narrative: format!(
                    "Extracted {nf} verified 3D fault skin(s) ({nf_rejected} rejected), {n_cutoffs} fault-horizon cutoff(s).{}",
                    out.unfault_res
                        .as_ref()
                        .map(|u| format!(
                            " 3D Unfaulting cross-fault correlation {:.2} -> {:.2} (lag {:.1} samp).",
                            u.oracle.median_corr_before,
                            u.oracle.median_corr_after,
                            u.oracle.residual_lag_samples
                        ))
                        .unwrap_or_default()
                ),
                beats: Vec::new(),
            },
            seis_interp::StoryChapter {
                id: "ch_stratigraphy".into(),
                heading: "3. Polarity-Independent Unconformities, MHE Stack & RGT".into(),
                category: "stratigraphy".into(),
                narrative: format!(
                    "Interpreted {nh} ordered horizon(s) ({nu} angular unconformity surface(s) via Wu & Hale UL + {} conformable MHE horizon(s)), {n_well_ties} well tie(s).{}",
                    nh.saturating_sub(nu),
                    out.rgt_oracle
                        .as_ref()
                        .map(|r| format!(
                            " Constrained RGT quality {:.0}% (monotonicity violations {:.3}%).",
                            r.quality_score * 100.0,
                            r.monotonicity_violation_pct
                        ))
                        .unwrap_or_default()
                ),
                beats: Vec::new(),
            },
            seis_interp::StoryChapter {
                id: "ch_traps_fluids".into(),
                heading: "4. Flattened Frangi Channels, Closed Polygons & Traps".into(),
                category: "traps_fluids".into(),
                narrative: format!(
                    "Mapped {n_chan} channel system(s) with {n_margin_polys} closed bank-to-bank margin polygon(s) restored to original structural space, {nc} closure(s), {ns} salt diapir(s), and {ng} DHI candidate(s)."
                ),
                beats: Vec::new(),
            },
            seis_interp::StoryChapter {
                id: "ch_uncertainties".into(),
                heading: "5. Key Uncertainties, Self-Improvement Audit & Framework Oracle".into(),
                category: "uncertainties".into(),
                narrative: format!(
                    "Self-tuning audit: {tune_summary}. Framework Oracle {:.0}% ({}/{} faults, {}/{} horizons, {} contradiction(s)).",
                    framework.framework_score * 100.0,
                    framework.faults_passed,
                    framework.faults_total,
                    framework.horizons_passed,
                    framework.horizons_total,
                    framework.contradictions.len()
                ),
                beats: Vec::new(),
            },
        ];
        synth.story = Some(seis_interp::GeologicalStory {
            title: format!("Self-Improving Geological Story — {}", full_survey.name),
            executive_summary: synth.summary.clone(),
            data_quality_caveats: Vec::new(),
            chapters: story_chapters,
            framework_oracle_score: Some(framework.framework_score),
            framework_oracle_passed: Some(framework.passed),
            updated_by: synth.updated_by.clone(),
        });
        delta.update_synthesis = Some(synth);
        delta.elapsed_ms = elapsed_ms;
        let n_attrs_saved = delta.upsert_volumes.len();
        delta.provenance_summary = format!(
            "Self-improving 8-stage interp ({:.1}s, Q={:.1}/100, {} pass(es)): {n_attrs_saved} vol(s), {nf} faults, {nh} horizons ({nu} unconf), {n_chan} channels ({n_margin_polys} closed polys) · Oracle {:.0}%",
            elapsed_ms / 1000.0,
            out.composite_score_q,
            out.passes_executed,
            framework.framework_score * 100.0
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!(
                "Q={:.0}/100 · {nf} faults · {nh} hors · {n_chan} chans ({n_margin_polys} polys)",
                out.composite_score_q
            )),
            reveal_new_interp_objects: true,
            ..Default::default()
        };
        let wheeler_summary_json = out
            .sequence_stratigraphy
            .as_ref()
            .and_then(|ss| ss.wheeler_mid_inline.as_ref())
            .map(|w| {
                json!({
                    "inline_idx": (w.inline_idx * recon.strides[0]).min(full_survey.n_il().saturating_sub(1)),
                    "n_xl": w.n_xl,
                    "n_rgt": w.n_rgt,
                    "z_min_phys": w.z_min_phys,
                    "z_max_phys": w.z_max_phys,
                    "hiatus_fraction": w.hiatus_fraction,
                    "depositional_fraction": (1.0 - w.hiatus_fraction).clamp(0.0, 1.0),
                })
            });
        let sequence_stratigraphy_json = out.sequence_stratigraphy.as_ref().map(|ss| {
            json!({
                "clinoforms": ss.clinoforms,
                "total_truncation_cells": ss.total_truncation_cells,
                "total_onlap_cells": ss.total_onlap_cells,
                "total_downlap_cells": ss.total_downlap_cells,
                "total_toplap_cells": ss.total_toplap_cells,
                "hiatus_fraction": ss.wheeler_mid_inline.as_ref().map(|w| w.hiatus_fraction),
                "wheeler_diagram": wheeler_summary_json,
            })
        });
        let facies_summaries_json = out
            .facies_result
            .as_ref()
            .map(|f| f.summaries.as_slice())
            .unwrap_or(&[]);

        delta.report_json = json!({
            "scope": {
                "attributes": inc_attrs,
                "surfaces": inc_surfaces,
                "faults": inc_faults,
                "channels": inc_channels,
                "salt_dhi": inc_salt_dhi,
                "closures": inc_closures,
            },
            "composite_score_q": out.composite_score_q,
            "passes_executed": out.passes_executed,
            "self_tune_history": out.tune_history,
            "used_mojo_stages": out.used_mojo_stages,
            "tuned_params": out.params,
            "footprint_audit": out.footprint_audit,
            "unfaulting_oracle": out.unfault_res.as_ref().map(|u| &u.oracle),
            "unconformity_oracles": out.unconformity_oracles,
            "rgt_oracle": out.rgt_oracle,
            "attributes_computed": computed_attrs,
            "attributes_reused": reused_attrs,
            "attributes_saved_count": n_attrs_saved,
            "fault_count": nf,
            "rejected_fault_candidates": nf_rejected,
            "rejected_fault_diagnostics": rejected_fault_diagnostics,
            "horizon_count": nh,
            "unconformity_count": nu,
            "channel_count": n_chan,
            "channel_margin_polygons": n_margin_polys,
            "cutoff_count": n_cutoffs,
            "salt_count": ns,
            "gas_chimneys_count": n_chim,
            "mtc_slumps_count": n_mtc,
            "carbonate_mounds_count": n_mound,
            "gas_dhi_count": ng,
            "closure_count": nc,
            "polygonal_tiers": out.polygonal_tiers,
            "sequence_stratigraphy": sequence_stratigraphy_json,
            "wheeler_diagram": wheeler_summary_json,
            "facies_summaries": facies_summaries_json,
            "well_ties": well_ties_report,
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
            unconformity_likelihood: None,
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
        let mut lifted_auto: Vec<Horizon3D> = res
            .horizons
            .into_iter()
            .map(|h_recon| {
                let mut h_full = lift_horizon_to_full(h_recon, recon.strides, &full_survey);
                if recon.strides == [1, 1, 1] {
                    h_full.refresh_draped_amplitude(&recon.brick);
                }
                h_full
            })
            .collect();
        if recon.strides != [1, 1, 1] {
            for hi in 0..lifted_auto.len() {
                let upper_z = if hi > 0 {
                    Some(lifted_auto[hi - 1].z_grid.as_slice().to_vec())
                } else {
                    None
                };
                let lower_z = if hi + 1 < lifted_auto.len() {
                    Some(lifted_auto[hi + 1].z_grid.as_slice().to_vec())
                } else {
                    None
                };
                refine_lifted_horizon_on_store(
                    raw.store.as_ref(),
                    &full_survey,
                    &mut lifted_auto[hi],
                    recon.strides,
                    upper_z.as_deref(),
                    lower_z.as_deref(),
                    ctx,
                )?;
            }
        }
        for h_full in lifted_auto {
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
// =================================================================================================
// 20. Tile-Fused Multi-Kernel Operator DAG (`seis.dag.execute`)
// =================================================================================================

pub struct ExecuteDagOperator {
    descriptor: OperatorDescriptor,
    registry: Arc<OperatorRegistry>,
}

impl ExecuteDagOperator {
    pub fn with_registry(registry: Arc<OperatorRegistry>) -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.dag.execute"),
                version: 1,
                name: "Tile-Fused Operator DAG".into(),
                category: OperatorCategory::Custom,
                description: "Executes an arbitrary directed acyclic graph of registered Rust/wgpu/Mojo BrickKernels tile-fused in a single bounded-memory streaming pass (automatic halo summation, zero intermediate full-cube RAM allocations).".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Primary Input Volume").optional_port()],
                outputs: vec![PortSpec::volume("out", "Fused DAG Output Volume")],
                params: vec![
                    ParamSpec::string("dag_spec", "DAG Spec JSON", "{}", false),
                    ParamSpec::string(
                        "volume_bindings",
                        "Input Key -> Volume ID/Name JSON",
                        "{}",
                        true,
                    )
                    .advanced(),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["run_dag".into(), "operator_dag".into(), "fused_dag".into()],
                doc: None,
            },
            registry,
        }
    }
}

impl Operator for ExecuteDagOperator {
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
        ctx.check_cancelled()?;
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let dag_json = p.get_str("dag_spec", "{}");
        let dag: OperatorDag = serde_json::from_str(dag_json)
            .map_err(|e| OpError::Validation(format!("Invalid dag_spec JSON: {e}")))?;
        let bindings_json = p.get_str("volume_bindings", "{}");
        let bindings_map: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(bindings_json).unwrap_or_default();

        let default_vol = resolve_input_volume(req, ws, "seismic", None)?;
        let mut dag_inputs: std::collections::HashMap<String, Arc<dyn VolumeStore>> =
            std::collections::HashMap::new();
        for node in &dag.nodes {
            if let OperatorDagNode::InputVolume { key } = node {
                if dag_inputs.contains_key(key) {
                    continue;
                }
                let resolved_store = if let Some(bval) = bindings_map.get(key) {
                    if let Some(vid) = bval.as_u64() {
                        ws.volume_by_id(VolumeId(vid as usize))
                            .map(|e| Arc::clone(&e.store))
                    } else if let Some(vname) = bval.as_str() {
                        ws.volumes
                            .iter()
                            .find(|e| e.meta.name.eq_ignore_ascii_case(vname))
                            .map(|e| Arc::clone(&e.store))
                    } else {
                        None
                    }
                } else if let Some(InputBinding::Volume { id }) = req.inputs.get(key) {
                    ws.volume_by_id(VolumeId(*id)).map(|e| Arc::clone(&e.store))
                } else {
                    None
                };
                let store = resolved_store.unwrap_or_else(|| Arc::clone(&default_vol.store));
                dag_inputs.insert(key.clone(), store);
            }
        }

        let output_name = req
            .output_name
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if dag.name.trim().is_empty() {
                    "Fused DAG Volume".into()
                } else {
                    dag.name.clone()
                }
            });

        // Bounded-memory invariant: never run OperatorDag InMemory on >16M-voxel cubes.
        let safe_storage = match &ctx.storage {
            OutputStorage::InMemory if ws.survey.total_samples() > 16_000_000 => {
                let dir = std::env::temp_dir().join("seistect_dag_sbrk");
                let _ = std::fs::create_dir_all(&dir);
                OutputStorage::BrickedDir {
                    dir,
                    brick_dim: DEFAULT_BRICK_DIM,
                }
            }
            other => other.clone(),
        };
        let safe_ctx = ExecContext {
            cancel: ctx.cancel.clone(),
            progress: ctx.progress.clone(),
            storage: safe_storage,
        };

        let out = dag.execute_fused(
            &self.registry,
            &dag_inputs,
            &output_name,
            req.backend_policy,
            &safe_ctx,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n_nodes = dag.nodes.len();
        let node_ops: Vec<String> = dag
            .nodes
            .iter()
            .filter_map(|n| match n {
                OperatorDagNode::Invoke { operator_id, .. } => Some(operator_id.0.clone()),
                _ => None,
            })
            .collect();

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            format!("Fused DAG: {output_name}"),
            self.descriptor.safety_tier,
        );
        delta.upsert_volumes.push(DeltaVolumeOutput {
            port_key: out.port_key,
            name: out.name.clone(),
            role: out.role,
            default_colormap: out.colormap,
            symmetric: out.symmetric,
            storage_label: out.storage_label.clone(),
            provenance: out.provenance.clone(),
            store: out.store,
            sbrk_path: out.sbrk_path,
        });
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Executed tile-fused DAG '{}' ({} ops: {}) in {elapsed_ms:.0} ms [{}]",
            output_name,
            node_ops.len(),
            node_ops.join(" -> "),
            out.storage_label
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            canvas_summary: Some(format!("DAG: {output_name} ({} ops)", node_ops.len())),
            ..Default::default()
        };
        delta.report_json = json!({
            "dag_name": dag.name,
            "output_name": output_name,
            "node_count": n_nodes,
            "operators": node_ops,
            "storage": out.storage_label,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 21. Kernel-to-Interpretation Bridge (`seis.interp.extract_from_volume`)
// =================================================================================================

fn convex_hull_2d_pts(mut pts: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts;
    }
    pts.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[1].total_cmp(&b[1]))
    });
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
    if pts.len() <= 3 {
        return pts;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f32; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f32; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

pub struct ExtractFromVolumeOperator {
    descriptor: OperatorDescriptor,
}

impl ExtractFromVolumeOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.extract_from_volume"),
                version: 1,
                name: "Extract Interpretation from Attribute/Mojo Volume".into(),
                category: OperatorCategory::Detection,
                description: "Kernel-to-Interpretation bridge: extracts connected 3D Geobodies, closed horizontal perimeter polygons, GeologicalStructures, and a GeologicalHypothesis from ANY computed attribute, fused DAG, or custom Mojo kernel volume (bounded-memory .sbrk streaming).".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Target Attribute / Mojo Volume").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Extracted Interpretations".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::enumeration(
                        "mode",
                        "Threshold Mode",
                        "high_sigma",
                        vec![
                            EnumChoice::new("high_sigma", "High Anomaly (> mean + k*std)"),
                            EnumChoice::new("low_sigma", "Low Anomaly (< mean - k*std)"),
                            EnumChoice::new("abs_sigma", "Abs Anomaly (|v - mean| > k*std)"),
                            EnumChoice::new("threshold_above", "Absolute Above (> threshold)"),
                            EnumChoice::new("threshold_below", "Absolute Below (< threshold)"),
                        ],
                    ),
                    ParamSpec::float("threshold", "Threshold (Sigma or Raw)", 2.0, -1e6, 1e6),
                    ParamSpec::int("min_voxels", "Min Voxels (full-grid equiv)", 25, 4, 500_000),
                    ParamSpec::int("max_bodies", "Max Bodies", 6, 1, 32),
                    ParamSpec::string(
                        "classification",
                        "Geological Classification",
                        "Custom Anomaly",
                        true,
                    ),
                    ParamSpec::string("name_prefix", "Object Name Prefix", "", true),
                    ParamSpec::bool("create_polygons", "Create Perimeter Polygons", true),
                    ParamSpec::bool("create_hypothesis", "Emit Hypothesis & Structures", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec![
                    "extract_from_volume".into(),
                    "kernel_to_interp".into(),
                    "mojo_to_geobodies".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for ExtractFromVolumeOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for ExtractFromVolumeOperator {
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
        ctx.check_cancelled()?;
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let vol = resolve_input_volume(req, ws, "seismic", None)?;
        let recon = read_recon_volume(vol.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;

        let mode = p.get_str("mode", "high_sigma").to_ascii_lowercase();
        let thr_param = p.get_f32("threshold", 2.0);
        let min_vox_full = p.get_usize("min_voxels", 25).max(4);
        let max_bodies = p.get_usize("max_bodies", 6).clamp(1, 32);
        let classification = p.get_str("classification", "Custom Anomaly").trim().to_string();
        let name_prefix_raw = p.get_str("name_prefix", "").trim().to_string();
        let name_prefix = if name_prefix_raw.is_empty() {
            format!("{} Body", vol.meta.name)
        } else {
            name_prefix_raw
        };
        let create_polygons = p.get_bool("create_polygons", true);
        let create_hypothesis = p.get_bool("create_hypothesis", true);

        let stride_vol = (recon.strides[0] * recon.strides[1] * recon.strides[2]).max(1);
        let min_vox_recon = (min_vox_full / stride_vol).max(4);

        // Compute volume mean and std over finite non-zero samples.
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut cnt = 0usize;
        for &v in &recon.brick.data {
            if v.is_finite() {
                sum += v as f64;
                sum2 += (v as f64) * (v as f64);
                cnt += 1;
            }
        }
        let mean = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
        let std = if cnt > 1 {
            ((sum2 / cnt as f64) - (mean as f64) * (mean as f64))
                .max(0.0)
                .sqrt() as f32
        } else {
            1.0
        };
        let inv_std = std.max(1e-6).recip();

        // Transform brick into a normalized positive-score field for unified extraction.
        let (n_il, n_xl, n_z) = (
            recon.brick.layout.n_il,
            recon.brick.layout.n_xl,
            recon.brick.layout.n_z,
        );
        let mut score_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let effective_thr = match mode.as_str() {
            "high_sigma" => {
                for (dst, &v) in score_brick.data.iter_mut().zip(recon.brick.data.iter()) {
                    *dst = if v.is_finite() { (v - mean) * inv_std } else { 0.0 };
                }
                thr_param
            }
            "low_sigma" => {
                for (dst, &v) in score_brick.data.iter_mut().zip(recon.brick.data.iter()) {
                    *dst = if v.is_finite() { (mean - v) * inv_std } else { 0.0 };
                }
                thr_param
            }
            "abs_sigma" => {
                for (dst, &v) in score_brick.data.iter_mut().zip(recon.brick.data.iter()) {
                    *dst = if v.is_finite() {
                        (v - mean).abs() * inv_std
                    } else {
                        0.0
                    };
                }
                thr_param.abs()
            }
            "threshold_below" => {
                for (dst, &v) in score_brick.data.iter_mut().zip(recon.brick.data.iter()) {
                    *dst = if v.is_finite() { thr_param - v } else { 0.0 };
                }
                1e-6
            }
            _ => {
                // threshold_above
                for (dst, &v) in score_brick.data.iter_mut().zip(recon.brick.data.iter()) {
                    *dst = if v.is_finite() { v - thr_param } else { 0.0 };
                }
                1e-6
            }
        };

        ctx.check_cancelled()?;
        let mut bodies = extract_geobodies(
            &score_brick,
            &recon.survey,
            effective_thr,
            false,
            min_vox_recon,
            max_bodies,
            format!("{} ({mode} thr={thr_param:.2})", vol.meta.name),
        );

        let base_color = default_color_for_structure_kind(&classification);
        let next_struct_id = ws.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        let next_hyp_id = ws.structures.len() + 1;

        let mut polygons_out = Vec::new();
        let mut structures_out = Vec::new();
        let mut hypotheses_out = Vec::new();
        let mut body_summaries = Vec::new();

        for (idx, gb) in bodies.iter_mut().enumerate() {
            lift_geobody_to_full(gb, recon.strides, &ws.survey);
            gb.name = format!("{name_prefix} {}", idx + 1);
            gb.color = base_color;

            let vox_cnt = gb.voxel_count();
            let vol_km3 = gb.gross_rock_volume_m3 / 1e9;
            let z_top = ws.survey.z.value_at(gb.bbox_min[2]);
            let z_bot = ws.survey.z.value_at(gb.bbox_max[2]);
            let z_unit = ws.survey.z_domain.unit_label();
            let focus = [
                (gb.centroid_grid[0].round() as usize).min(ws.survey.n_il().saturating_sub(1)),
                (gb.centroid_grid[1].round() as usize).min(ws.survey.n_xl().saturating_sub(1)),
                (gb.centroid_grid[2].round() as usize).min(ws.survey.n_z().saturating_sub(1)),
            ];

            let mut members = vec![GeometryRef::Geobody(gb.name.clone())];
            let mut poly_area_km2 = 0.0f64;

            if create_polygons {
                // Collect unique (il, xl) footprint points and extract crisp 2D convex hull perimeter.
                let mut seen_xy: std::collections::HashSet<(usize, usize)> =
                    std::collections::HashSet::new();
                let mut pts2d: Vec<[f32; 2]> = Vec::new();
                for [il, xl, _z] in gb.voxels.iter() {
                    if seen_xy.insert((il as usize, xl as usize)) {
                        pts2d.push([il as f32, xl as f32]);
                    }
                }
                let hull = convex_hull_2d_pts(pts2d);
                if hull.len() >= 3 {
                    let poly_name = format!("{} Outline", gb.name);
                    let mut poly = Polygon3D::new(&poly_name, &classification, base_color);
                    poly.closed = true;
                    poly.filled = false;
                    let z_mid = gb.centroid_grid[2];
                    for [il_f, xl_f] in hull {
                        poly.add_vertex(il_f, xl_f, z_mid);
                    }
                    poly_area_km2 = poly.metrics(&ws.survey).area_km2;
                    poly.notes = format!(
                        "Auto-extracted perimeter from {} ({mode} thr={thr_param:.2}), area={poly_area_km2:.2} km²",
                        vol.meta.name
                    );
                    members.push(GeometryRef::Polygon(poly_name));
                    polygons_out.push(poly);
                }
            }

            let summary = format!(
                "{classification} from '{}' ({mode} thr={thr_param:.2}): {vox_cnt} vox, {vol_km3:.4} km³, area {poly_area_km2:.2} km², Z={z_top:.0}-{z_bot:.0} {z_unit}, peak={:.2}",
                vol.meta.name, gb.peak_value
            );

            if create_hypothesis {
                let mut st = GeologicalStructure::new(
                    next_struct_id + idx,
                    gb.name.clone(),
                    classification.clone(),
                    focus,
                );
                st.color = base_color;
                st.status = StructureStatus::Proposed;
                st.render_mode = StructureRenderMode::Glass;
                st.opacity = 0.65;
                st.confidence = (0.55 + (gb.snr.min(6.0) / 15.0)).clamp(0.55, 0.94);
                st.summary = summary.clone();
                st.roi_min = gb.bbox_min;
                st.roi_max = gb.bbox_max;
                st.members = members;
                st.provenance = format!("ExtractFromVolume({})", vol.meta.name);
                st.evidence.push(EvidenceItem::detector(
                    "custom_kernel_extraction",
                    summary.clone(),
                    Some(gb.peak_value),
                ));
                structures_out.push(st);
            }

            body_summaries.push(json!({
                "name": gb.name,
                "voxels": vox_cnt,
                "volume_km3": vol_km3,
                "area_km2": poly_area_km2,
                "z_range": [z_top, z_bot],
                "focus_grid": focus,
                "peak_score": gb.peak_value,
                "snr": gb.snr,
            }));
        }

        if create_hypothesis && !bodies.is_empty() {
            let lead = &bodies[0];
            let focus = [
                (lead.centroid_grid[0].round() as usize).min(ws.survey.n_il().saturating_sub(1)),
                (lead.centroid_grid[1].round() as usize).min(ws.survey.n_xl().saturating_sub(1)),
                (lead.centroid_grid[2].round() as usize).min(ws.survey.n_z().saturating_sub(1)),
            ];
            let linked: Vec<String> = bodies.iter().map(|b| b.name.clone()).collect();
            hypotheses_out.push(GeologicalHypothesis {
                id: next_hyp_id,
                title: format!("{} ({} bodies)", name_prefix, bodies.len()),
                classification: classification.clone(),
                claim: format!(
                    "Extracted {} {} body(ies) from '{}' using {mode} (thr={thr_param:.2}); largest is {:.4} km³ (peak score {:.2}).",
                    bodies.len(),
                    classification,
                    vol.meta.name,
                    lead.gross_rock_volume_m3 / 1e9,
                    lead.peak_value
                ),
                status: FindingStatus::Proposed,
                confidence: (0.60 + (lead.snr.min(5.0) / 14.0)).clamp(0.60, 0.92),
                roi_min: lead.bbox_min,
                roi_max: lead.bbox_max,
                focus_grid: focus,
                linked_objects: linked,
                evidence: vec![EvidenceItem::detector(
                    "kernel_to_interpretation",
                    format!(
                        "Volume '{}' stats: mean={mean:.4}, std={std:.4}, extracted {} connected 3D bodies",
                        vol.meta.name,
                        bodies.len()
                    ),
                    Some(lead.peak_value),
                )],
                provenance: format!("seis.interp.extract_from_volume({})", vol.meta.name),
            });
        }

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let n_b = bodies.len();
        let n_p = polygons_out.len();
        let n_s = structures_out.len();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            format!("Extract {classification} from {}", vol.meta.name),
            self.descriptor.safety_tier,
        );
        delta.upsert_geobodies = bodies;
        delta.upsert_polygons = polygons_out;
        delta.upsert_structures = structures_out;
        delta.upsert_hypotheses = hypotheses_out;
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Extracted {n_b} geobody(ies), {n_p} outline polygon(s), {n_s} structure(s) from '{}' ({ms:.0} ms)",
            vol.meta.name
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            reveal_new_interp_objects: n_b > 0,
            ..Default::default()
        };
        delta.report_json = json!({
            "volume": vol.meta.name,
            "mode": mode,
            "threshold": thr_param,
            "volume_mean": mean,
            "volume_std": std,
            "geobody_count": n_b,
            "polygon_count": n_p,
            "structure_count": n_s,
            "bodies": body_summaries,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 22. Seismic Data Health & Conditioning Pre-Scan (`seis.qc.data_health_scan`)
// =================================================================================================

pub struct DataHealthScanOperator {
    descriptor: OperatorDescriptor,
    registry: Arc<OperatorRegistry>,
}

impl DataHealthScanOperator {
    pub fn with_registry(registry: Arc<OperatorRegistry>) -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.data_health_scan"),
                version: 1,
                name: "Seismic Data Health & Conditioning Scan".into(),
                category: OperatorCategory::QualityControl,
                description: "Bounded-memory pre-interpretation diagnostic auditing spectral bandwidth, AGC vs. true-amplitude gain status, statistical phase rotation (kurtosis maximization), inline/crossline acquisition footprint striping, trace-to-trace SNR, and top/bottom mute envelope — with optional 1-click tile-fused auto-conditioning.".into(),
                safety_tier: SafetyTier::ReadOnly,
                job_class: JobClass::InteractiveFast,
                inputs: vec![PortSpec::volume("seismic", "Seismic Volume").optional_port()],
                outputs: vec![PortSpec::volume("conditioned", "Conditioned Seismic (Optional)").optional_port()],
                params: vec![
                    ParamSpec::bool("auto_condition", "Auto-Run Conditioning DAG if Needed", false),
                    ParamSpec::bool("activate", "Activate Conditioned Volume", false).advanced(),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["data_health_scan".into(), "health_scan".into(), "signal_audit".into()],
                doc: None,
            },
            registry,
        }
    }
}

/// Compact 1D discrete Hilbert-like quadrature FIR (15-tap odd antisymmetric kernel) for fast
/// statistical phase-rotation scanning without external FFT allocation.
fn hilbert_quadrature_1d(trc: &[f32]) -> Vec<f32> {
    let n = trc.len();
    let mut q = vec![0.0f32; n];
    let taps: [(isize, f32); 4] = [
        (1, 2.0 / std::f32::consts::PI),
        (3, 2.0 / (3.0 * std::f32::consts::PI) * 0.85),
        (5, 2.0 / (5.0 * std::f32::consts::PI) * 0.60),
        (7, 2.0 / (7.0 * std::f32::consts::PI) * 0.30),
    ];
    for z in 0..n {
        let mut acc = 0.0f32;
        for &(k, w) in &taps {
            let zm = z as isize - k;
            let zp = z as isize + k;
            let vm = if zm >= 0 { trc[zm as usize] } else { 0.0 };
            let vp = if zp < n as isize { trc[zp as usize] } else { 0.0 };
            acc += w * (vm - vp);
        }
        q[z] = acc;
    }
    q
}

impl Operator for DataHealthScanOperator {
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
        ctx.check_cancelled()?;
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let recon = read_recon_volume_full_z(raw.store.as_ref(), &ws.survey, 2_800_000, ctx)?;
        ctx.check_cancelled()?;

        let (n_il, n_xl, n_z) = (
            recon.brick.layout.n_il,
            recon.brick.layout.n_xl,
            recon.brick.layout.n_z,
        );
        let dt_ms = if ws.survey.z_domain == ZDomain::TimeMs {
            ws.survey.z.step.max(0.25)
        } else {
            // Nominal 2000 m/s conversion for depth-domain spectral reference
            (ws.survey.z.step / 1.0).max(0.5)
        };
        let spec = compute_amplitude_spectrum(&recon.brick, dt_ms);

        // 1. Dead traces, live top/bottom mute bounds, and lateral trace RMS distribution.
        let mut dead_traces = 0usize;
        let total_traces = (n_il * n_xl).max(1);
        let mut trace_rms_vals = Vec::with_capacity(total_traces);
        let mut z_energy = vec![0.0f64; n_z];
        for il in 0..n_il {
            for xl in 0..n_xl {
                let trc = recon.brick.trace(il, xl);
                let mut ss = 0.0f64;
                for (z, &v) in trc.iter().enumerate() {
                    if v.is_finite() {
                        let v2 = (v as f64) * (v as f64);
                        ss += v2;
                        z_energy[z] += v2;
                    }
                }
                let trms = (ss / n_z.max(1) as f64).sqrt() as f32;
                if trms <= 1e-6 {
                    dead_traces += 1;
                } else {
                    trace_rms_vals.push(trms);
                }
            }
        }
        let max_ze = z_energy.iter().copied().fold(0.0f64, f64::max).max(1e-12);
        let live_z_top = z_energy
            .iter()
            .position(|&e| e > max_ze * 0.02)
            .unwrap_or(0);
        let live_z_bot = z_energy
            .iter()
            .rposition(|&e| e > max_ze * 0.02)
            .unwrap_or(n_z.saturating_sub(1));
        let live_z_span = live_z_bot.saturating_sub(live_z_top) + 1;

        // 2. AGC vs. True-Amplitude detection via sliding vertical & lateral RMS CV.
        let rms_cv_xy = if trace_rms_vals.len() >= 8 {
            let mu = trace_rms_vals.iter().map(|&x| x as f64).sum::<f64>()
                / trace_rms_vals.len() as f64;
            let var = trace_rms_vals
                .iter()
                .map(|&x| {
                    let d = x as f64 - mu;
                    d * d
                })
                .sum::<f64>()
                / trace_rms_vals.len() as f64;
            (var.sqrt() / mu.max(1e-9)) as f32
        } else {
            0.5
        };

        let z_trim = (live_z_span / 10).max(2);
        let z_agc_lo = (live_z_top + z_trim).min(live_z_bot);
        let z_agc_hi = live_z_bot.saturating_sub(z_trim).max(z_agc_lo);
        let agc_span = z_agc_hi.saturating_sub(z_agc_lo) + 1;
        let win_z = (agc_span / 6).clamp(6, 48);
        let mut vert_cvs = Vec::new();
        let step_il = (n_il / 12).max(1);
        let step_xl = (n_xl / 12).max(1);
        for il in (n_il / 8..n_il.saturating_sub(n_il / 8).max(1)).step_by(step_il) {
            for xl in (n_xl / 8..n_xl.saturating_sub(n_xl / 8).max(1)).step_by(step_xl) {
                let trc = recon.brick.trace(il, xl);
                let mut w_rms = Vec::new();
                let mut z = z_agc_lo;
                while z + win_z <= z_agc_hi + 1 {
                    let mut s2 = 0.0f64;
                    for &v in &trc[z..z + win_z] {
                        if v.is_finite() {
                            s2 += (v as f64) * (v as f64);
                        }
                    }
                    let r = (s2 / win_z as f64).sqrt();
                    if r > 1e-6 {
                        w_rms.push(r);
                    }
                    z += (win_z / 2).max(1);
                }
                if w_rms.len() >= 4 {
                    let mu = w_rms.iter().sum::<f64>() / w_rms.len() as f64;
                    let var = w_rms
                        .iter()
                        .map(|&r| {
                            let d = r - mu;
                            d * d
                        })
                        .sum::<f64>()
                        / w_rms.len() as f64;
                    vert_cvs.push((var.sqrt() / mu.max(1e-9)) as f32);
                }
            }
        }
        vert_cvs.sort_by(|a, b| a.total_cmp(b));
        let rms_cv_z = if vert_cvs.is_empty() {
            0.5
        } else {
            vert_cvs[vert_cvs.len() / 2]
        };
        // AGC / trace-equalized seismic tightly flattens lateral trace RMS (<8%) and interior
        // vertical sliding-window RMS (unlike true-amplitude seismic with natural lateral geology).
        let is_agc_normalized =
            (rms_cv_z < 0.28 && rms_cv_xy < 0.18) || (rms_cv_xy < 0.08 && rms_cv_z < 0.35);

        // 3. Statistical Phase Rotation Estimate (Kurtosis maximization over -90..+90 deg).
        let mut best_phase_deg = 0.0f32;
        let mut best_kurt = f64::NEG_INFINITY;
        let mut sampled_trcs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for il in (0..n_il).step_by((n_il / 8).max(1)) {
            for xl in (0..n_xl).step_by((n_xl / 8).max(1)) {
                let trc = recon.brick.trace(il, xl);
                if live_z_bot > live_z_top + 8 {
                    let sub = &trc[live_z_top..=live_z_bot];
                    let q = hilbert_quadrature_1d(sub);
                    sampled_trcs.push((sub.to_vec(), q));
                }
            }
        }
        if !sampled_trcs.is_empty() {
            for deg in (-90i32..=90).step_by(15) {
                let rad = (deg as f32).to_radians();
                let (c, s) = (rad.cos(), rad.sin());
                let mut m2 = 0.0f64;
                let mut m4 = 0.0f64;
                let mut cnt = 0usize;
                for (trc, q) in &sampled_trcs {
                    for (&x, &h) in trc.iter().zip(q.iter()) {
                        let y = (x * c + h * s) as f64;
                        let y2 = y * y;
                        m2 += y2;
                        m4 += y2 * y2;
                        cnt += 1;
                    }
                }
                if cnt > 0 && m2 > 1e-12 {
                    let kurt = (m4 / cnt as f64) / ((m2 / cnt as f64).powi(2));
                    if kurt > best_kurt {
                        best_kurt = kurt;
                        best_phase_deg = deg as f32;
                    }
                }
            }
        }
        let is_near_zero_phase = best_phase_deg.abs() <= 20.0;

        // 4. Inline / Crossline Acquisition Footprint Striping Index on 3 interior live Z-slices.
        let z_probes = [
            live_z_top + live_z_span / 4,
            live_z_top + live_z_span / 2,
            live_z_top + (live_z_span * 3) / 4,
        ];
        let mut fp_il_sum = 0.0f64;
        let mut fp_xl_sum = 0.0f64;
        let mut fp_cnt = 0usize;
        for &zp in &z_probes {
            let z = zp.min(n_z.saturating_sub(1));
            let mut mean_all = 0.0f64;
            let mut row_means = vec![0.0f64; n_il];
            let mut col_means = vec![0.0f64; n_xl];
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let v = recon.brick.get(il, xl, z).abs() as f64;
                    mean_all += v;
                    row_means[il] += v;
                    col_means[xl] += v;
                }
            }
            mean_all /= total_traces as f64;
            for r in &mut row_means {
                *r /= n_xl.max(1) as f64;
            }
            for c in &mut col_means {
                *c /= n_il.max(1) as f64;
            }
            let mut total_var = 0.0f64;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let d = recon.brick.get(il, xl, z).abs() as f64 - mean_all;
                    total_var += d * d;
                }
            }
            total_var /= total_traces as f64;
            if total_var > 1e-12 {
                // High-frequency alternating stripe energy (adjacent row/col difference variance)
                let mut il_hf = 0.0f64;
                for w in row_means.windows(2) {
                    let d = w[1] - w[0];
                    il_hf += 0.5 * d * d;
                }
                il_hf /= row_means.len().saturating_sub(1).max(1) as f64;
                let mut xl_hf = 0.0f64;
                for w in col_means.windows(2) {
                    let d = w[1] - w[0];
                    xl_hf += 0.5 * d * d;
                }
                xl_hf /= col_means.len().saturating_sub(1).max(1) as f64;
                fp_il_sum += (il_hf / total_var).sqrt().min(1.0);
                fp_xl_sum += (xl_hf / total_var).sqrt().min(1.0);
                fp_cnt += 1;
            }
        }
        let fp_il = if fp_cnt > 0 { (fp_il_sum / fp_cnt as f64) as f32 } else { 0.0 };
        let fp_xl = if fp_cnt > 0 { (fp_xl_sum / fp_cnt as f64) as f32 } else { 0.0 };
        let footprint_index = fp_il.max(fp_xl);
        let footprint_axis = if footprint_index < 0.14 {
            "none"
        } else if fp_il >= fp_xl {
            "inline"
        } else {
            "crossline"
        };
        let has_acquisition_footprint = footprint_index >= 0.14;

        // 5. Trace-to-trace Coherent SNR Estimate.
        let mut r_sum = 0.0f64;
        let mut r_cnt = 0usize;
        for il in (0..n_il).step_by((n_il / 16).max(1)) {
            for xl in (0..n_xl.saturating_sub(1)).step_by((n_xl / 16).max(1)) {
                let ta = recon.brick.trace(il, xl);
                let tb = recon.brick.trace(il, xl + 1);
                let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
                for z in live_z_top..=live_z_bot {
                    let a = ta[z] as f64;
                    let b = tb[z] as f64;
                    ab += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                let den = (aa * bb).sqrt();
                if den > 1e-9 {
                    r_sum += (ab / den).clamp(0.0, 0.995);
                    r_cnt += 1;
                }
            }
        }
        let mean_adj_r = if r_cnt > 0 {
            (r_sum / r_cnt as f64) as f32
        } else {
            0.5
        };
        let snr_linear = (mean_adj_r / (1.0 - mean_adj_r).max(0.005)).max(0.01);
        let snr_db = 10.0 * snr_linear.log10();
        let dead_trace_pct = 100.0 * (dead_traces as f32 / total_traces as f32);

        // 6. Ranked Conditioning Recommendations.
        let mut recommendations: Vec<String> = Vec::new();
        if is_agc_normalized {
            recommendations.push(format!(
                "Volume appears AGC-normalized (vert RMS CV={rms_cv_z:.2}, lat CV={rms_cv_xy:.2}): treat isolated bright-spot amplitudes cautiously; require cross-cutting flat spots or true-amplitude Near/Far angle stacks for AVO/DHI confirmation."
            ));
        }
        if has_acquisition_footprint {
            recommendations.push(format!(
                "Detected {footprint_axis}-axis acquisition footprint striping (index={footprint_index:.2}): run `seis.attrib.footprint_suppress` before extracting shallow channels or curvature."
            ));
        }
        if snr_db < 4.5 {
            recommendations.push(format!(
                "Low trace-to-trace coherent SNR ({snr_db:.1} dB, adj r={mean_adj_r:.2}): run fault-preserving `seis.attrib.sof_diffusion` before fault extraction and MHE horizon tracking."
            ));
        }
        if !is_near_zero_phase {
            recommendations.push(format!(
                "Statistical kurtosis scan indicates ~{best_phase_deg:+.0}° phase rotation: verify polarity/phase against well-tie synthetic (`seis.qc.verify_well_tie`) before horizon event picking."
            ));
        }
        if recommendations.is_empty() {
            recommendations.push(
                "Signal health looks clean (good SNR, low footprint, near-zero phase); ready for full structural & stratigraphic interpretation.".into(),
            );
        }

        // Optional 1-click tile-fused auto-conditioning DAG!
        let auto_condition = p.get_bool("auto_condition", false);
        let activate = p.get_bool("activate", false);
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            &self.descriptor.name,
            if auto_condition {
                SafetyTier::InterpretationEdit
            } else {
                SafetyTier::ReadOnly
            },
        );
        let mut auto_dag_ops: Vec<String> = Vec::new();
        if auto_condition && (has_acquisition_footprint || snr_db < 6.0) {
            let mut nodes = vec![OperatorDagNode::InputVolume {
                key: "seismic".into(),
            }];
            if has_acquisition_footprint {
                nodes.push(OperatorDagNode::Invoke {
                    operator_id: OperatorId::new("seis.attrib.footprint_suppress"),
                    inputs: vec![nodes.len() - 1],
                    output_port: 0,
                    params: ParamMap::new(),
                });
                auto_dag_ops.push("seis.attrib.footprint_suppress".into());
            }
            if snr_db < 6.0 {
                nodes.push(OperatorDagNode::Invoke {
                    operator_id: OperatorId::new("seis.attrib.sof_diffusion"),
                    inputs: vec![nodes.len() - 1],
                    output_port: 0,
                    params: ParamMap::new(),
                });
                auto_dag_ops.push("seis.attrib.sof_diffusion".into());
            }
            let dag = OperatorDag {
                name: format!("{} (Health-Conditioned)", raw.meta.name),
                output_node: nodes.len() - 1,
                nodes,
            };
            let mut dag_in = std::collections::HashMap::new();
            dag_in.insert("seismic".into(), Arc::clone(&raw.store));
            let safe_storage = match &ctx.storage {
                OutputStorage::InMemory if ws.survey.total_samples() > 16_000_000 => {
                    let dir = std::env::temp_dir().join("seistect_health_sbrk");
                    let _ = std::fs::create_dir_all(&dir);
                    OutputStorage::BrickedDir {
                        dir,
                        brick_dim: DEFAULT_BRICK_DIM,
                    }
                }
                other => other.clone(),
            };
            let safe_ctx = ExecContext {
                cancel: ctx.cancel.clone(),
                progress: ctx.progress.clone(),
                storage: safe_storage,
            };
            let out = dag.execute_fused(
                &self.registry,
                &dag_in,
                &format!("{} (Conditioned)", raw.meta.name),
                req.backend_policy,
                &safe_ctx,
            )?;
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: out.port_key,
                name: out.name,
                role: VolumeRole::SeismicRaw,
                default_colormap: ColormapPreset::ArStandard,
                symmetric: true,
                storage_label: out.storage_label,
                provenance: out.provenance,
                store: out.store,
                sbrk_path: out.sbrk_path,
            });
            let _ = activate;
        }

        let live_z_top_phys = ws.survey.z.value_at(live_z_top);
        let live_z_bot_phys = ws.survey.z.value_at(live_z_bot);
        let z_unit = ws.survey.z_domain.unit_label();
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = ms;
        let nyquist_hz = 500.0 / dt_ms.max(0.25);
        let octaves = if spec.bandwidth_low_hz > 0.5 && spec.bandwidth_high_hz > spec.bandwidth_low_hz {
            (spec.bandwidth_high_hz / spec.bandwidth_low_hz).log2()
        } else {
            0.0
        };
        delta.provenance_summary = format!(
            "Data Health Scan on '{}': f_dom={:.1} Hz, SNR={snr_db:.1} dB, AGC={}, phase~{best_phase_deg:+.0}°, footprint={footprint_index:.2} ({footprint_axis}), live Z={live_z_top_phys:.0}-{live_z_bot_phys:.0} {z_unit} ({ms:.0} ms)",
            raw.meta.name, spec.dominant_freq_hz, is_agc_normalized
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            ..Default::default()
        };
        delta.report_json = json!({
            "volume": raw.meta.name,
            "dominant_hz": spec.dominant_freq_hz,
            "bandwidth_hz": [spec.bandwidth_low_hz, spec.bandwidth_high_hz],
            "octaves": octaves,
            "nyquist_hz": nyquist_hz,
            "is_agc_normalized": is_agc_normalized,
            "rms_cv_vertical": rms_cv_z,
            "rms_cv_lateral": rms_cv_xy,
            "estimated_phase_deg": best_phase_deg,
            "is_near_zero_phase": is_near_zero_phase,
            "footprint_index": footprint_index,
            "footprint_axis": footprint_axis,
            "has_acquisition_footprint": has_acquisition_footprint,
            "snr_db": snr_db,
            "mean_adjacent_trace_corr": mean_adj_r,
            "dead_trace_pct": dead_trace_pct,
            "live_z_samples": [live_z_top, live_z_bot],
            "live_z_phys": [live_z_top_phys, live_z_bot_phys],
            "z_unit": z_unit,
            "recommendations": recommendations,
            "auto_conditioned_ops": auto_dag_ops,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 23. Localized Surgical Horizon Re-Tracking (`seis.interp.retrack_horizon_roi`)
// =================================================================================================

pub struct RetrackHorizonRoiOperator {
    descriptor: OperatorDescriptor,
}

impl RetrackHorizonRoiOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.retrack_horizon_roi"),
                version: 1,
                name: "Surgical ROI Horizon Re-Tracking".into(),
                category: OperatorCategory::Surface,
                description: "Localized surgical horizon re-tracking strictly inside an ROI box or polygon footprint: streams ONLY the local .sbrk sub-brick (<5 MB RAM), respects 3D fault barriers, feathers open borders, preserves exterior picks bit-for-bit, and automatically snapshots prev_z_grid for instant 2D/3D ΔZ visual diffs.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::InteractiveFast,
                inputs: vec![
                    PortSpec::volume("seismic", "Seismic Volume").optional_port(),
                    PortSpec {
                        key: "horizon".into(),
                        label: "Target Horizon".into(),
                        kind: PortKind::Horizon,
                        optional: true,
                        default_role: None,
                        default_colormap: None,
                        symmetric: None,
                    },
                ],
                outputs: vec![PortSpec {
                    key: "horizon".into(),
                    label: "Updated Horizon".into(),
                    kind: PortKind::Horizon,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("horizon_name", "Horizon Name", "", true),
                    ParamSpec::int("il_min", "IL Min (grid idx)", 0, 0, 100_000),
                    ParamSpec::int("il_max", "IL Max (grid idx)", 32, 0, 100_000),
                    ParamSpec::int("xl_min", "XL Min (grid idx)", 0, 0, 100_000),
                    ParamSpec::int("xl_max", "XL Max (grid idx)", 32, 0, 100_000),
                    ParamSpec::string("polygon_name", "Optional Polygon Footprint Mask", "", true)
                        .advanced(),
                    ParamSpec::float("seed_il", "Optional Seed IL (-1 = auto)", -1.0, -1.0, 100_000.0)
                        .advanced(),
                    ParamSpec::float("seed_xl", "Optional Seed XL (-1 = auto)", -1.0, -1.0, 100_000.0)
                        .advanced(),
                    ParamSpec::float("seed_z", "Optional Seed Z idx (-1 = auto)", -1.0, -1.0, 100_000.0)
                        .advanced(),
                    ParamSpec::enumeration(
                        "event",
                        "Waveform Event",
                        "peak",
                        vec![
                            EnumChoice::new("peak", "Peak (+)"),
                            EnumChoice::new("trough", "Trough (-)"),
                            EnumChoice::new("zero_pos_neg", "Zero Crossing (+ -> -)"),
                            EnumChoice::new("zero_neg_pos", "Zero Crossing (- -> +)"),
                        ],
                    ),
                    ParamSpec::float("min_correlation", "Min Correlation", 0.55, 0.05, 0.99),
                    ParamSpec::int("max_dip_samples", "Max Dip (samples/trace)", 4, 1, 16),
                    ParamSpec::bool("respect_faults", "Stop at 3D Fault Barriers", true),
                    ParamSpec::int("feather_border", "Border Feather Width (cells)", 2, 0, 8)
                        .advanced(),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["retrack_horizon_roi".into(), "surgical_retrack".into()],
                doc: None,
            },
        }
    }
}

impl Default for RetrackHorizonRoiOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for RetrackHorizonRoiOperator {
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
        ctx.check_cancelled()?;
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let mut hor = find_horizon_in_req(req, ws)?.clone();

        let poly_name = p.get_str("polygon_name", "").trim();
        let poly_opt = if !poly_name.is_empty() {
            ws.polygons
                .iter()
                .find(|pl| pl.name.eq_ignore_ascii_case(poly_name))
        } else {
            None
        };

        let n_il = ws.survey.n_il();
        let n_xl = ws.survey.n_xl();
        let n_z = ws.survey.n_z();
        let (mut il_min, mut il_max, mut xl_min, mut xl_max) = (
            p.get_usize("il_min", 0).min(n_il.saturating_sub(1)),
            p.get_usize("il_max", n_il.saturating_sub(1)).min(n_il.saturating_sub(1)),
            p.get_usize("xl_min", 0).min(n_xl.saturating_sub(1)),
            p.get_usize("xl_max", n_xl.saturating_sub(1)).min(n_xl.saturating_sub(1)),
        );
        if let Some(poly) = poly_opt
            && !poly.vertices.is_empty()
        {
            let m = poly.metrics(&ws.survey);
            il_min = (m.il_bounds[0].floor().max(0.0) as usize).min(n_il.saturating_sub(1));
            il_max = (m.il_bounds[1].ceil().max(0.0) as usize).min(n_il.saturating_sub(1));
            xl_min = (m.xl_bounds[0].floor().max(0.0) as usize).min(n_xl.saturating_sub(1));
            xl_max = (m.xl_bounds[1].ceil().max(0.0) as usize).min(n_xl.saturating_sub(1));
        }
        let (il_lo, il_hi) = (il_min.min(il_max), il_min.max(il_max));
        let (xl_lo, xl_hi) = (xl_min.min(xl_max), xl_min.max(xl_max));

        // Bounded-memory streaming read of ONLY the ROI sub-brick (+2 cell halo)!
        let b_il0 = il_lo.saturating_sub(2);
        let b_il1 = (il_hi + 3).min(n_il);
        let b_xl0 = xl_lo.saturating_sub(2);
        let b_xl1 = (xl_hi + 3).min(n_xl);
        let roi_brick = raw.store.read_brick(TrcKeyZSampling {
            il_start: b_il0,
            il_end: b_il1,
            xl_start: b_xl0,
            xl_end: b_xl1,
            z_start: 0,
            z_end: n_z,
        });
        ctx.check_cancelled()?;

        let seed_il = p.get_f32("seed_il", -1.0);
        let seed_xl = p.get_f32("seed_xl", -1.0);
        let seed_z = p.get_f32("seed_z", -1.0);
        let seed = if seed_il >= 0.0 && seed_xl >= 0.0 && seed_z >= 0.0 {
            Some([seed_il, seed_xl, seed_z])
        } else {
            None
        };
        let event = match p.get_str("event", "peak").to_ascii_lowercase().as_str() {
            "trough" => TrackEvent::Trough,
            "zero_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
            "zero_neg_pos" => TrackEvent::ZeroCrossingNegPos,
            _ => TrackEvent::Peak,
        };
        let sparams = SurgicalRetrackParams {
            il_min: il_lo,
            il_max: il_hi,
            xl_min: xl_lo,
            xl_max: xl_hi,
            seed,
            event,
            min_correlation: p.get_f32("min_correlation", 0.55),
            max_dip_samples: p.get_usize("max_dip_samples", 4),
            corr_half_window: 6,
            respect_faults: p.get_bool("respect_faults", true),
            feather_border: p.get_usize("feather_border", 2),
        };
        let report = retrack_horizon_roi(
            &mut hor,
            &roi_brick,
            b_il0,
            b_xl0,
            &ws.faults,
            poly_opt,
            &ws.survey,
            &sparams,
        )
        .map_err(OpError::Validation)?;

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let h_name = hor.name.clone();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            format!("Surgical Retrack: {h_name}"),
            self.descriptor.safety_tier,
        );
        delta.upsert_horizons.push(hor);
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Surgically re-tracked '{}' inside IL {il_lo}..{il_hi}, XL {xl_lo}..{xl_hi} ({} cells, corr {:.2}->{:.2}, {ms:.0} ms)",
            h_name, report.tracked_cells, report.before_mean_corr, report.after_mean_corr
        );
        delta.ui_hints = UiCommitHints {
            select_horizon_name: Some(h_name),
            toast_message: Some(delta.provenance_summary.clone()),
            ..Default::default()
        };
        delta.report_json = serde_json::to_value(&report).unwrap_or_else(|_| json!({ "ok": true }));
        if let Some(obj) = delta.report_json.as_object_mut() {
            obj.insert("elapsed_ms".into(), json!(ms));
        }
        Ok(delta)
    }
}

// =================================================================================================
// 24. Active-Contour Geobody Flank Refinement (`seis.interp.refine_geobody_active_contour`)
// =================================================================================================

pub struct RefineGeobodyActiveContourOperator {
    descriptor: OperatorDescriptor,
}

impl RefineGeobodyActiveContourOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.interp.refine_geobody_active_contour"),
                version: 1,
                name: "Active-Contour Geobody Flank Refinement".into(),
                category: OperatorCategory::Detection,
                description: "3D Narrow-Band Core-to-Envelope Active Contour evolving a verified salt diapir or chaotic geobody core outward to its bright coherent reflector envelope with 3D curvature regularization, ceiling locks, and lateral illumination guards.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic Volume").optional_port()],
                outputs: vec![PortSpec {
                    key: "geobodies".into(),
                    label: "Refined Geobody".into(),
                    kind: PortKind::Geobodies,
                    optional: false,
                    default_role: None,
                    default_colormap: None,
                    symmetric: None,
                }],
                params: vec![
                    ParamSpec::string("geobody_name", "Target Geobody Name (blank = largest)", "", true),
                    ParamSpec::int("max_iters", "Max Active-Contour Iterations", 10, 1, 24),
                    ParamSpec::float("max_expansion_ratio", "Max Volume Expansion Ratio", 3.2, 1.0, 8.0),
                    ParamSpec::bool("respect_ceiling", "Lock Upper Ceiling (Prevent Chimney Bleed)", true),
                    ParamSpec::float("max_flank_coherence", "Max Flank Coherence", 0.42, 0.15, 0.70),
                ],
                execution: ExecutionHint::GlobalVolume,
                display: DisplayHints::default(),
                aliases: vec!["refine_geobody".into(), "active_contour_geobody".into()],
                doc: None,
            },
        }
    }
}

impl Default for RefineGeobodyActiveContourOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl Operator for RefineGeobodyActiveContourOperator {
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
        ctx.check_cancelled()?;
        let p = req.params.resolve_against(&self.descriptor.params)?;
        let gname = p.get_str("geobody_name", "").trim();
        let target_gb = if !gname.is_empty() {
            ws.geobodies
                .iter()
                .find(|g| g.name.eq_ignore_ascii_case(gname))
                .ok_or_else(|| OpError::MissingInput(format!("Geobody '{gname}' not found")))?
        } else {
            ws.geobodies
                .iter()
                .max_by_key(|g| g.voxel_count())
                .ok_or_else(|| OpError::MissingInput("No geobody in workspace".into()))?
        };
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let recon = read_recon_volume(raw.store.as_ref(), &ws.survey, 4_200_000, ctx)?;
        let coh_brick = ws
            .volumes
            .iter()
            .find(|e| e.meta.name.to_ascii_lowercase().contains("coherence"))
            .map(|e| {
                if recon.strides == [1, 1, 1] {
                    e.store.read_brick(TrcKeyZSampling::full(&ws.survey))
                } else {
                    read_recon_volume(e.store.as_ref(), &ws.survey, 4_200_000, ctx)
                        .map(|r| r.brick)
                        .unwrap_or_else(|_| VolumeBrick::zeros(1, 1, 1))
                }
            });
        let coh_ref = coh_brick.as_ref().filter(|c| {
            c.layout.n_il == recon.brick.layout.n_il
                && c.layout.n_xl == recon.brick.layout.n_xl
                && c.layout.n_z == recon.brick.layout.n_z
        });

        let mut work_gb = target_gb.clone();
        if recon.strides != [1, 1, 1] {
            let [si, sx, sz] = recon.strides;
            let ds_vox: Vec<[u32; 3]> = work_gb
                .voxels
                .iter()
                .map(|[i, x, z]| {
                    [
                        ((i as usize / si).min(recon.survey.n_il() - 1)) as u32,
                        ((x as usize / sx).min(recon.survey.n_xl() - 1)) as u32,
                        ((z as usize / sz).min(recon.survey.n_z() - 1)) as u32,
                    ]
                })
                .collect();
            let mut bmin = [usize::MAX; 3];
            let mut bmax = [0usize; 3];
            for &[vi, vx, vz] in &ds_vox {
                bmin[0] = bmin[0].min(vi as usize);
                bmin[1] = bmin[1].min(vx as usize);
                bmin[2] = bmin[2].min(vz as usize);
                bmax[0] = bmax[0].max(vi as usize);
                bmax[1] = bmax[1].max(vx as usize);
                bmax[2] = bmax[2].max(vz as usize);
            }
            work_gb.voxels = ds_vox.into();
            work_gb.bbox_min = bmin;
            work_gb.bbox_max = bmax;
        }

        let ac_params = ActiveContourParams {
            max_iters: p.get_usize("max_iters", 10),
            max_expansion_ratio: p.get_f32("max_expansion_ratio", 3.2),
            respect_ceiling: p.get_bool("respect_ceiling", true),
            avoid_lateral_edges: true,
            border_margin: 1,
            min_neighbor_support: 2,
            max_flank_coherence: p.get_f32("max_flank_coherence", 0.42),
        };
        let report = refine_geobody_active_contour(
            &mut work_gb,
            &recon.brick,
            coh_ref,
            &recon.survey,
            &ac_params,
        );
        lift_geobody_to_full(&mut work_gb, recon.strides, &ws.survey);

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let name = work_gb.name.clone();
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            format!("Active-Contour Refine: {name}"),
            self.descriptor.safety_tier,
        );
        // Update linked structure ROI if present
        if let Some(mut st) = ws
            .structures
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(&name))
            .cloned()
        {
            st.roi_min = work_gb.bbox_min;
            st.roi_max = work_gb.bbox_max;
            st.evidence.push(EvidenceItem::detector(
                "active_contour_refinement",
                format!(
                    "Active-contour flank expansion: {} -> {} vox ({:.2}x, {} iters)",
                    report.initial_voxels,
                    report.final_voxels,
                    report.expansion_ratio,
                    report.iterations_run
                ),
                Some(report.expansion_ratio),
            ));
            delta.upsert_structures.push(st);
        }
        delta.upsert_geobodies.push(work_gb);
        delta.elapsed_ms = ms;
        delta.provenance_summary = format!(
            "Active-contour refined '{}' ({} -> {} vox, {:.2}x in {} iters, {ms:.0} ms)",
            name, report.initial_voxels, report.final_voxels, report.expansion_ratio, report.iterations_run
        );
        delta.ui_hints = UiCommitHints {
            toast_message: Some(delta.provenance_summary.clone()),
            ..Default::default()
        };
        delta.report_json = json!({
            "geobody_name": name,
            "report": report,
            "elapsed_ms": ms,
        });
        Ok(delta)
    }
}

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
    catalog.register_operator(Arc::new(FullSurveyAutoPipelineOperator::with_registry(
        Arc::clone(&catalog.ops),
    )));
    catalog.register_operator(Arc::new(AutoStratigraphyOperator::new()));
    catalog.register_operator(Arc::new(StratigraphicFrameworkOracleOperator::new()));
    catalog.register_operator(Arc::new(ExecuteDagOperator::with_registry(Arc::clone(
        &catalog.ops,
    ))));
    catalog.register_operator(Arc::new(ExtractFromVolumeOperator::new()));
    catalog.register_operator(Arc::new(DataHealthScanOperator::with_registry(Arc::clone(
        &catalog.ops,
    ))));
    catalog.register_operator(Arc::new(RetrackHorizonRoiOperator::new()));
    catalog.register_operator(Arc::new(RefineGeobodyActiveContourOperator::new()));
    catalog.register_operator(Arc::new(WellTieStudioOperator::new()));
    catalog.register_operator(Arc::new(ShueyAvoOperator::new()));
    catalog.register_operator(Arc::new(SynthesizeAvoStacksOperator::new()));
    catalog.register_operator(Arc::new(ClassifyTerminationsOperator::new()));
    catalog.register_operator(Arc::new(VisualCritiqueOperator::new()));
}

// =================================================================================================
// 24. Interactive Well-Tie & Synthetic Seismogram Studio (`seis.well.synthetic_tie`)
// =================================================================================================

pub struct WellTieStudioOperator {
    descriptor: OperatorDescriptor,
}

impl Default for WellTieStudioOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl WellTieStudioOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.well.synthetic_tie"),
                version: 1,
                name: "Well-Tie & Synthetic Seismogram Studio".into(),
                description: "Extract statistical/deterministic/Ricker wavelet, synthesize acoustic-impedance seismogram, jointly optimize bulk shift & phase rotation, and apply strain-bounded stretch/squeeze T-D calibration.".into(),
                category: OperatorCategory::WellLogs,
                inputs: vec![PortSpec::volume("seismic", "Seismic Volume").optional_port()],
                outputs: vec![],
                params: vec![
                    ParamSpec::string("well_name", "Well Name", "", true),
                    ParamSpec::enumeration(
                        "wavelet_mode",
                        "Wavelet Mode",
                        "statistical",
                        vec![
                            EnumChoice::new("statistical", "Statistical (Local Spectrum)"),
                            EnumChoice::new("deterministic", "Deterministic (Wiener)"),
                            EnumChoice::new("ricker", "Analytic Ricker"),
                        ],
                    ),
                    ParamSpec::float("wavelet_hz", "Ricker Frequency (Hz)", 28.0, 6.0, 90.0),
                    ParamSpec::int("max_bulk_shift_samples", "Max Bulk Shift (samples)", 16, 0, 64),
                    ParamSpec::bool("optimize_phase", "Optimize Constant Phase Rotation", true),
                    ParamSpec::bool("enable_stretch_squeeze", "Enable Smooth Stretch/Squeeze", true),
                    ParamSpec::float("max_stretch_pct", "Max Velocity Strain (%)", 12.0, 1.0, 35.0),
                    ParamSpec::bool("apply_calibration", "Apply T-D Shift to Well", false),
                ],
                execution: ExecutionHint::GlobalVolume,
                job_class: JobClass::InteractiveFast,
                safety_tier: SafetyTier::InterpretationEdit,
                display: DisplayHints::default(),
                aliases: vec!["well_tie_studio".into(), "synthetic_seismogram".into()],
                doc: None,
            },
        }
    }
}

impl Operator for WellTieStudioOperator {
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
        ctx.check_cancelled()?;
        let vol = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let full_survey = vol.store.survey();

        let well_name_req = req.params.get_str("well_name", "");
        let well = if !well_name_req.trim().is_empty() {
            let q = well_name_req.trim().to_ascii_lowercase();
            ws.wells
                .iter()
                .find(|w| w.name.eq_ignore_ascii_case(well_name_req.trim()))
                .or_else(|| {
                    ws.wells
                        .iter()
                        .find(|w| w.name.to_ascii_lowercase().contains(&q))
                })
                .ok_or_else(|| {
                    OpError::MissingInput(format!("Well '{}' not found in workspace", well_name_req))
                })?
        } else {
            ws.wells
                .first()
                .ok_or_else(|| OpError::MissingInput("No wells loaded in workspace".into()))?
        };

        // Read strictly bounded ±4 trace local sub-brick around wellbore (< 200 KB RAM even on 6 GB cubes!)
        let n_il = full_survey.n_il().max(1);
        let n_xl = full_survey.n_xl().max(1);
        let n_z = full_survey.n_z().max(1);
        let (mut il_min, mut il_max) = (n_il - 1, 0usize);
        let (mut xl_min, mut xl_max) = (n_xl - 1, 0usize);
        for &[fi, fx, _] in &well.trajectory {
            let i = (fi.round().max(0.0) as usize).min(n_il - 1);
            let x = (fx.round().max(0.0) as usize).min(n_xl - 1);
            il_min = il_min.min(i);
            il_max = il_max.max(i);
            xl_min = xl_min.min(x);
            xl_max = xl_max.max(x);
        }
        let pad = 4usize;
        let il0 = il_min.saturating_sub(pad);
        let il1 = (il_max + pad).min(n_il - 1);
        let xl0 = xl_min.saturating_sub(pad);
        let xl1 = (xl_max + pad).min(n_xl - 1);
        let local_brick = vol.store.read_brick(TrcKeyZSampling {
            il_start: il0,
            il_end: il1 + 1,
            xl_start: xl0,
            xl_end: xl1 + 1,
            z_start: 0,
            z_end: n_z,
        });
        ctx.check_cancelled()?;

        let params = WellTieStudioParams {
            wavelet_mode: WaveletExtractionMode::parse(req.params.get_str("wavelet_mode", "statistical")),
            wavelet_hz: req.params.get_f32("wavelet_hz", 28.0),
            wavelet_half_samples: 24,
            max_bulk_shift_samples: req.params.get_i64("max_bulk_shift_samples", 16) as isize,
            optimize_phase: req.params.get_bool("optimize_phase", true),
            enable_stretch_squeeze: req.params.get_bool("enable_stretch_squeeze", true),
            max_stretch_pct: req.params.get_f32("max_stretch_pct", 12.0),
            max_local_shift_samples: 6,
            apply_calibration: req.params.get_bool("apply_calibration", false),
        };

        let report = run_well_tie_studio(well, &local_brick, il0, xl0, full_survey, &params);
        let tier = if params.apply_calibration {
            SafetyTier::InterpretationEdit
        } else {
            SafetyTier::ReadOnly
        };
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            format!("Well-Tie Studio: {}", well.name),
            tier,
        );
        if params.apply_calibration && !report.total_shift_z.is_empty() {
            let cal_well = apply_well_tie_calibration(well, &report, full_survey);
            delta.upsert_wells.push(cal_well);
        }
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Well-Tie '{}' ({}, {:.1} Hz): r {:.3} -> {:.3} (bulk {:+.1} {}, phase {:+.0}°){}",
            well.name,
            report.wavelet_mode,
            report.wavelet_peak_hz,
            report.initial_corr,
            report.tied_corr,
            report.optimal_bulk_shift_z,
            report.z_unit,
            report.optimal_phase_deg,
            if params.apply_calibration { " [calibrated]" } else { "" }
        );
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        delta.report_json = json!({
            "ok": true,
            "well_name": report.well_name,
            "wavelet_mode": report.wavelet_mode,
            "wavelet_peak_hz": report.wavelet_peak_hz,
            "initial_corr": report.initial_corr,
            "bulk_phase_corr": report.bulk_phase_corr,
            "tied_corr": report.tied_corr,
            "optimal_bulk_shift_samples": report.optimal_bulk_shift_samples,
            "optimal_bulk_shift_z": report.optimal_bulk_shift_z,
            "z_unit": report.z_unit,
            "optimal_phase_deg": report.optimal_phase_deg,
            "max_local_stretch_pct": report.max_local_stretch_pct,
            "applied_calibration": report.applied_calibration,
            "passed": report.passed,
            "calibrated_markers": report.calibrated_markers,
            "diagnostics": report.diagnostics,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 25. Multi-Angle Stack Shuey 2-Term AVO Inversion (`seis.avo.shuey_attributes`)
// =================================================================================================

pub struct ShueyAvoOperator {
    descriptor: OperatorDescriptor,
}

impl Default for ShueyAvoOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl ShueyAvoOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.avo.shuey_attributes"),
                version: 1,
                name: "Shuey 2-Term Multi-Angle AVO".into(),
                description: "Compute Intercept (I), Gradient (G), auto-calibrated Fluid Factor (FF), Scaled Poisson (I+G), and AVO Class I-IV volumes from Near/(Mid)/Far angle stacks in bounded memory.".into(),
                category: OperatorCategory::WellLogs,
                inputs: vec![
                    PortSpec::volume("near", "Near Angle Stack").optional_port(),
                    PortSpec::volume("mid", "Mid Angle Stack").optional_port(),
                    PortSpec::volume("far", "Far Angle Stack").optional_port(),
                ],
                outputs: vec![
                    PortSpec::volume_styled("intercept", "AVO Intercept (I)", VolumeRole::Attribute, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("gradient", "AVO Gradient (G)", VolumeRole::Attribute, ColormapPreset::SeismicBwr, true),
                    PortSpec::volume_styled("fluid_factor", "AVO Fluid Factor (FF)", VolumeRole::Attribute, ColormapPreset::SeismicBwr, true),
                    PortSpec::volume_styled("scaled_poisson", "AVO Scaled Poisson (I+G)", VolumeRole::Attribute, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("avo_class", "AVO Class (I-IV)", VolumeRole::Attribute, ColormapPreset::Turbo, false),
                ],
                params: vec![
                    ParamSpec::float("theta_near_deg", "Near Angle (deg)", 10.0, 0.0, 30.0),
                    ParamSpec::float("theta_mid_deg", "Mid Angle (deg)", 22.0, 5.0, 45.0),
                    ParamSpec::float("theta_far_deg", "Far Angle (deg)", 35.0, 15.0, 60.0),
                    ParamSpec::float("fluid_factor_sigma", "Fluid Factor Threshold (σ)", 2.0, 0.5, 6.0),
                    ParamSpec::string("name_prefix", "Output Name Prefix", "", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                job_class: JobClass::ComputeHeavy,
                safety_tier: SafetyTier::InterpretationEdit,
                display: DisplayHints::default(),
                aliases: vec!["shuey_avo".into(), "avo_attributes".into()],
                doc: None,
            },
        }
    }
}

impl Operator for ShueyAvoOperator {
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
        ctx.check_cancelled()?;

        let find_by_hint = |port: &str, keyword: &str| -> Option<&seis_io::VolumeEntry> {
            if req.inputs.contains_key(port)
                && let Ok(v) = resolve_input_volume(req, ws, port, None)
            {
                return Some(v);
            }
            ws.volumes
                .iter()
                .rev()
                .find(|e| e.meta.name.to_ascii_lowercase().contains(keyword))
        };

        let near = find_by_hint("near", "near").ok_or_else(|| {
            OpError::MissingInput(
                "Near angle stack not found (bind `near` volume or run `seis.avo.synthesize_angle_stacks` first)".into(),
            )
        })?;
        let far = find_by_hint("far", "far").ok_or_else(|| {
            OpError::MissingInput(
                "Far angle stack not found (bind `far` volume or run `seis.avo.synthesize_angle_stacks` first)".into(),
            )
        })?;
        let mid = find_by_hint("mid", "mid").filter(|m| m.meta.id != near.meta.id && m.meta.id != far.meta.id);

        let params = seis_attrib::AvoShueyParams {
            theta_near_deg: req.params.get_f32("theta_near_deg", 10.0),
            theta_mid_deg: mid.map(|_| req.params.get_f32("theta_mid_deg", 22.0)),
            theta_far_deg: req.params.get_f32("theta_far_deg", 35.0),
            fluid_factor_sigma: req.params.get_f32("fluid_factor_sigma", 2.0),
            background_slope_override: None,
        };
        let prefix = req.params.get_str("name_prefix", "");

        let avo = seis_attrib::compute_avo_shuey_streaming(
            near.store.as_ref(),
            mid.map(|m| m.store.as_ref()),
            far.store.as_ref(),
            &params,
            prefix,
            &ctx.storage,
            ctx,
        )?;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            "Shuey 2-Term Multi-Angle AVO",
            SafetyTier::InterpretationEdit,
        );
        let prov = format!(
            "Shuey AVO ({:?} deg, k_bg={:.2}, FF_thr={:.1}σ)",
            avo.summary.angles_deg, avo.summary.background_trend_slope, avo.summary.fluid_factor_sigma
        );
        for v in avo.volumes {
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: v.port_key,
                name: v.name,
                role: v.role,
                storage_label: v.storage_label,
                provenance: prov.clone(),
                store: v.store,
                sbrk_path: v.sbrk_path,
                default_colormap: v.colormap,
                symmetric: v.symmetric,
            });
        }
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = elapsed_ms;
        if req.activate_output {
            // Activate Fluid Factor (index 2) by default when activating AVO output
            delta.ui_hints.activate_volume_index = Some(2);
        }
        if let Some(foc) = avo.summary.top_class3_focus {
            delta.ui_hints.focus_grid = Some(foc);
        }
        delta.provenance_summary = format!(
            "Shuey AVO ({:?}°): wet slope k_bg={:.2} | Class III={} vox ({:.2}%), Class I={} vox ({:.2}%), Class II={} vox ({:.2}%) in {:.0} ms",
            avo.summary.angles_deg,
            avo.summary.background_trend_slope,
            avo.summary.class_counts[3],
            avo.summary.class_pct[3],
            avo.summary.class_counts[1],
            avo.summary.class_pct[1],
            avo.summary.class_counts[2],
            avo.summary.class_pct[2],
            elapsed_ms
        );
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        delta.report_json = json!({
            "ok": true,
            "near_volume": near.meta.name,
            "mid_volume": mid.map(|m| m.meta.name.clone()),
            "far_volume": far.meta.name,
            "summary": avo.summary,
            "output_names": delta.upsert_volumes.iter().map(|v| v.name.clone()).collect::<Vec<_>>(),
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 26. Synthetic Multi-Angle Stack Generator (`seis.avo.synthesize_angle_stacks`)
// =================================================================================================

pub struct SynthesizeAvoStacksOperator {
    descriptor: OperatorDescriptor,
}

impl Default for SynthesizeAvoStacksOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl SynthesizeAvoStacksOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.avo.synthesize_angle_stacks"),
                version: 1,
                name: "Synthesize Multi-Angle AVO Stacks".into(),
                description: "Generate co-registered Near (10°), Mid (22°), and Far (35°) synthetic Shuey AVO stacks with Class III gas sand, Class I carbonate, and Class II phase-reversal anomalies.".into(),
                category: OperatorCategory::WellLogs,
                inputs: vec![],
                outputs: vec![
                    PortSpec::volume_styled("near", "Near Angle Stack (10°)", VolumeRole::SeismicRaw, ColormapPreset::ArStandard, true),
                    PortSpec::volume_styled("mid", "Mid Angle Stack (22°)", VolumeRole::SeismicRaw, ColormapPreset::ArStandard, true),
                    PortSpec::volume_styled("far", "Far Angle Stack (35°)", VolumeRole::SeismicRaw, ColormapPreset::ArStandard, true),
                ],
                params: vec![
                    ParamSpec::bool("match_active_survey", "Match Active Survey Grid", true),
                ],
                execution: ExecutionHint::GlobalVolume,
                job_class: JobClass::InteractiveFast,
                safety_tier: SafetyTier::InterpretationEdit,
                display: DisplayHints::default(),
                aliases: vec!["synthesize_avo_stacks".into()],
                doc: None,
            },
        }
    }
}

impl Operator for SynthesizeAvoStacksOperator {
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
        ctx.check_cancelled()?;
        let match_active = req.params.get_bool("match_active_survey", true);
        let active_survey = ws.active_volume().map(|v| v.store.survey());
        let use_survey = if match_active
            && let Some(s) = active_survey
            && s.total_samples() <= 12_000_000
        {
            Some(s)
        } else {
            None
        };
        let (survey, near_b, mid_b, far_b) =
            seis_attrib::generate_synthetic_avo_stacks(use_survey, 64, 64, 128);
        ctx.check_cancelled()?;

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            "Synthesize Multi-Angle AVO Stacks",
            SafetyTier::InterpretationEdit,
        );
        for (port, name, brick) in [
            ("near", "Angle Stack Near (10°)", near_b),
            ("mid", "Angle Stack Mid (22°)", mid_b),
            ("far", "Angle Stack Far (35°)", far_b),
        ] {
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: port.to_string(),
                name: name.to_string(),
                role: VolumeRole::SeismicRaw,
                storage_label: "RAM Cube".to_string(),
                provenance: "Shuey 2-Term Synthetic AVO Angle Stack".to_string(),
                store: Arc::new(InMemoryVolume::new(survey.clone(), brick)),
                sbrk_path: None,
                default_colormap: ColormapPreset::ArStandard,
                symmetric: true,
            });
        }
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = elapsed_ms;
        delta.provenance_summary = format!(
            "Synthesized 3 AVO Angle Stacks (Near 10°, Mid 22°, Far 35°; {}x{}x{}) in {:.0} ms",
            survey.n_il(),
            survey.n_xl(),
            survey.n_z(),
            elapsed_ms
        );
        delta.report_json = json!({
            "ok": true,
            "dims": [survey.n_il(), survey.n_xl(), survey.n_z()],
            "stacks": ["Angle Stack Near (10°)", "Angle Stack Mid (22°)", "Angle Stack Far (35°)"],
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 27. 3D Stratal Termination Density & Paraconformity Classifier (`seis.strat.termination_classify`)
// =================================================================================================

pub struct ClassifyTerminationsOperator {
    descriptor: OperatorDescriptor,
}

impl Default for ClassifyTerminationsOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl ClassifyTerminationsOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.strat.termination_classify"),
                version: 1,
                name: "Stratal Termination & Paraconformity Classifier".into(),
                description: "Classify 3D Onlap, Downlap, Truncation, and Toplap terminations across horizons, emit a signed Termination Density volume, and auto-promote low-angle downlap/onlap paraconformities.".into(),
                category: OperatorCategory::Flattening,
                inputs: vec![PortSpec::volume("seismic", "Seismic Volume").optional_port()],
                outputs: vec![PortSpec::volume_styled(
                    "termination_density",
                    "Termination Density (Onlap/Downlap vs Truncation)",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicBwr,
                    true,
                )],
                params: vec![
                    ParamSpec::float("min_downlap_pct", "Min Termination Coverage (%)", 10.0, 2.0, 50.0),
                    ParamSpec::float("min_discordance_deg", "Min Angular Convergence (deg)", 2.2, 1.0, 10.0),
                    ParamSpec::bool("promote_sequence_boundaries", "Auto-Promote Low-Angle Sequence Boundaries", true),
                    ParamSpec::bool("emit_volume", "Emit Termination Density Volume", false),
                ],
                execution: ExecutionHint::GlobalVolume,
                job_class: JobClass::ComputeHeavy,
                safety_tier: SafetyTier::InterpretationEdit,
                display: DisplayHints::default(),
                aliases: vec!["classify_terminations".into(), "paraconformity_classify".into()],
                doc: None,
            },
        }
    }
}

impl Operator for ClassifyTerminationsOperator {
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
        ctx.check_cancelled()?;
        let raw = resolve_input_volume(req, ws, "seismic", Some(VolumeRole::SeismicRaw))?;
        let full_survey = raw.store.survey();

        let recon = read_recon_volume(raw.store.as_ref(), full_survey, 4_200_000, ctx)?;
        ctx.check_cancelled()?;

        // Compute bounded local bedding slopes on recon brick (reusing full Dip cubes only if stride == 1)
        let slopes = seis_attrib::compute_structure_tensor_slopes_brick(
            &recon.brick,
            &DipConfig::default(),
        );
        ctx.check_cancelled()?;

        let (r_il, r_xl, _) = (
            recon.brick.layout.n_il,
            recon.brick.layout.n_xl,
            recon.brick.layout.n_z,
        );
        let [s_il, s_xl, s_z] = recon.strides;
        let mut recon_horizons: Vec<Horizon3D> = if recon.strides == [1, 1, 1] {
            ws.horizons.clone()
        } else {
            ws.horizons
                .iter()
                .map(|h| {
                    let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                    dh.surface_kind = h.surface_kind;
                    dh.age_rank = h.age_rank;
                    for ri in 0..r_il {
                        let si = (ri * s_il).min(h.n_il.saturating_sub(1));
                        for rx in 0..r_xl {
                            let sx = (rx * s_xl).min(h.n_xl.saturating_sub(1));
                            if let Some(z) = h.get(si, sx) {
                                dh.set(ri, rx, z / s_z as f32);
                            }
                        }
                    }
                    dh
                })
                .collect()
        };

        let min_pct = req.params.get_f32("min_downlap_pct", 10.0);
        let min_deg = req.params.get_f32("min_discordance_deg", 2.2);
        let promote = req.params.get_bool("promote_sequence_boundaries", true);
        let emit_vol = req.params.get_bool("emit_volume", false);

        let mut res = classify_stratal_terminations_and_paraconformities(
            &slopes.dip_il,
            &slopes.dip_xl,
            &mut recon_horizons,
            &recon.survey,
            min_pct,
            min_deg,
            promote,
        );

        // Lift focus coordinates back to full survey indices when strided
        if recon.strides != [1, 1, 1] {
            for p in &mut res.profiles {
                if let Some([fi, fx, fz]) = p.focus_grid {
                    p.focus_grid = Some([
                        (fi * s_il).min(full_survey.n_il().saturating_sub(1)),
                        (fx * s_xl).min(full_survey.n_xl().saturating_sub(1)),
                        (fz * s_z).min(full_survey.n_z().saturating_sub(1)),
                    ]);
                }
            }
        }

        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            "Stratal Termination & Paraconformity Classifier",
            if res.upgraded_count > 0 || emit_vol {
                SafetyTier::InterpretationEdit
            } else {
                SafetyTier::ReadOnly
            },
        );
        // Apply upgraded SurfaceKind back onto full-resolution horizons cleanly
        for (full_h, recon_h) in ws.horizons.iter().zip(recon_horizons.iter()) {
            if full_h.surface_kind != recon_h.surface_kind {
                let mut updated = full_h.clone();
                updated.surface_kind = recon_h.surface_kind;
                delta.upsert_horizons.push(updated);
            }
        }
        if emit_vol && recon.strides == [1, 1, 1] {
            delta.upsert_volumes.push(DeltaVolumeOutput {
                port_key: "termination_density".into(),
                name: "Termination Density (Onlap/Downlap vs Trunc)".into(),
                role: VolumeRole::Attribute,
                storage_label: "RAM Cube".into(),
                provenance: "3D Stratal Termination Density".into(),
                store: Arc::new(InMemoryVolume::new(
                    full_survey.clone(),
                    res.termination_volume,
                )),
                sbrk_path: None,
                default_colormap: ColormapPreset::SeismicBwr,
                symmetric: true,
            });
        }

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        delta.elapsed_ms = elapsed_ms;
        delta.ui_hints.focus_grid = res.profiles.iter().find_map(|p| p.focus_grid);
        delta.provenance_summary = format!(
            "Classified terminations across {} horizon(s): {} promoted to sequence boundary in {:.0} ms",
            res.profiles.len(),
            res.upgraded_count,
            elapsed_ms
        );
        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
        delta.report_json = json!({
            "ok": true,
            "horizon_count": res.profiles.len(),
            "upgraded_count": res.upgraded_count,
            "profiles": res.profiles,
            "diagnostics": res.diagnostics,
            "focus_grid": delta.ui_hints.focus_grid,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

// =================================================================================================
// 28. Automated Visual & Geometric Critique Suite (`seis.qc.visual_critique`)
// =================================================================================================

pub struct VisualCritiqueOperator {
    descriptor: OperatorDescriptor,
}

impl Default for VisualCritiqueOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualCritiqueOperator {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.qc.visual_critique"),
                version: 1,
                name: "Visual & Geometric Critique Audit".into(),
                description: "Audit horizons, faults, polygons, and geobodies for staircase roughness, cycle-jump spikes, detached fault fragments, and unclosed polygons, emitting ready-to-run surgical fix proposals.".into(),
                category: OperatorCategory::QualityControl,
                inputs: vec![],
                outputs: vec![],
                params: vec![],
                execution: ExecutionHint::GlobalVolume,
                job_class: JobClass::InteractiveFast,
                safety_tier: SafetyTier::ReadOnly,
                display: DisplayHints::default(),
                aliases: vec!["visual_critique".into(), "critique_interpretation".into()],
                doc: None,
            },
        }
    }
}

impl Operator for VisualCritiqueOperator {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn execute(
        &self,
        _req: &OperatorRequest,
        ws: &WorkspaceReadView,
        ctx: &ExecContext,
    ) -> Result<WorkspaceDelta, OpError> {
        let t0 = Instant::now();
        ctx.check_cancelled()?;
        let rep = run_visual_critique_audit(
            &ws.horizons,
            &ws.faults,
            &ws.polygons,
            &ws.geobodies,
            &ws.survey,
        );
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut delta = WorkspaceDelta::empty(
            self.descriptor.id.clone(),
            "Visual & Geometric Critique Audit",
            SafetyTier::ReadOnly,
        );
        delta.elapsed_ms = elapsed_ms;
        delta.ui_hints.focus_grid = rep.primary_hotspot;
        delta.provenance_summary = format!(
            "Visual Critique: {:.1}/100 ({} flaw(s), {} high-severity) in {:.0} ms",
            rep.visual_quality_score, rep.flaw_count, rep.high_severity_count, elapsed_ms
        );
        delta.report_json = json!({
            "ok": true,
            "critique": rep,
            "focus_grid": delta.ui_hints.focus_grid,
            "elapsed_ms": elapsed_ms,
        });
        Ok(delta)
    }
}

#[cfg(test)]
mod full_res_refinement_tests {
    use super::*;
    use seis_core::ZRange;

    #[test]
    fn refine_lifted_horizon_locks_to_full_res_reflector_and_preserves_fault_step() {
        let (n_il, n_xl, n_z) = (32, 32, 96);
        let survey = SurvInfo {
            name: "FullResRefineTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let ricker = |dt: f32, f: f32| -> f32 {
            let a = std::f32::consts::PI * f * dt;
            let a2 = a * a;
            (1.0 - 2.0 * a2) * (-a2).exp()
        };
        let true_z = |il: usize, xl: usize| -> f32 {
            let throw = if il >= 16 { 6.0 } else { 0.0 };
            32.3 + 0.15 * il as f32 + 0.10 * xl as f32 + throw
        };
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let zt = true_z(il, xl);
                for z in 0..n_z {
                    brick.set(il, xl, z, ricker(z as f32 - zt, 0.16));
                }
            }
        }
        let store = InMemoryVolume::new(survey.clone(), brick);
        let mut hor = Horizon3D::new("LiftedH", n_il, n_xl, [0.2, 0.9, 0.5, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                // Simulate 1.6-sample recon terrace quantization error
                let quant = ((true_z(il, xl) / 3.0).round() * 3.0) + 0.8;
                hor.set(il, xl, quant);
            }
        }
        let ctx = ExecContext::default();
        refine_lifted_horizon_on_store(&store, &survey, &mut hor, [4, 4, 3], None, None, &ctx)
            .expect("refine succeeds");

        let mut errs: Vec<f32> = Vec::new();
        for il in 2..(n_il - 2) {
            if il == 15 || il == 16 {
                continue;
            }
            for xl in 2..(n_xl - 2) {
                let z = hor.get(il, xl).unwrap();
                errs.push((z - true_z(il, xl)).abs());
            }
        }
        errs.sort_by(|a, b| a.total_cmp(b));
        let med_err = errs[errs.len() / 2];
        assert!(
            med_err < 0.25,
            "Refined horizon median error must be < 0.25 samples (got {med_err:.3})"
        );
        // Fault throw step across il=15 -> il=16 must remain sharp (>= 4.5 samples!)
        let step = hor.get(16, 16).unwrap() - hor.get(15, 16).unwrap();
        assert!(
            step >= 4.5,
            "Fault-preserving smoothing must not blur 6-sample fault step (got {step:.2})"
        );
    }

    #[test]
    fn resample_full_res_seismic_by_recon_map_preserves_native_bandwidth_and_flattens() {
        let (n_il, n_xl, n_z) = (24, 24, 72);
        let strides = [4usize, 4, 3];
        let (r_il, r_xl, r_z) = (6, 6, 24);
        let survey = SurvInfo {
            name: "FullResResampleTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let ricker = |dt: f32, f: f32| -> f32 {
            let a = std::f32::consts::PI * f * dt;
            let a2 = a * a;
            (1.0 - 2.0 * a2) * (-a2).exp()
        };
        let mut raw_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            let z_bed = 30.0 + 0.4 * il as f32;
            for xl in 0..n_xl {
                for z in 0..n_z {
                    raw_brick.set(il, xl, z, ricker(z as f32 - z_bed, 0.20));
                }
            }
        }
        let raw_store = InMemoryVolume::new(survey.clone(), raw_brick);

        // Coarse recon forward map `M(ri, rx, rz) = rz - (0.4 * ri * 4) / 3` flattens dipping bed to z=30
        let mut recon_map = VolumeBrick::zeros(r_il, r_xl, r_z);
        for ri in 0..r_il {
            let shift_recon = (0.4 * (ri * strides[0]) as f32) / strides[2] as f32;
            for rx in 0..r_xl {
                for rz in 0..r_z {
                    recon_map.set(ri, rx, rz, rz as f32 - shift_recon);
                }
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "seistect_fullres_resample_test_{}",
            std::process::id()
        ));
        let ctx = ExecContext::default();
        let (out_store, path, _) = resample_full_res_seismic_by_recon_map_to_sbrk(
            &raw_store,
            &recon_map,
            strides,
            &survey,
            &dir,
            16,
            "test_flat_fullres",
            &ctx,
        )
        .expect("full-res resample to sbrk succeeds");

        for il in 0..=20 {
            let trc_b = out_store.read_brick(TrcKeyZSampling {
                il_start: il,
                il_end: il + 1,
                xl_start: 10,
                xl_end: 11,
                z_start: 0,
                z_end: n_z,
            });
            let trc = trc_b.trace(0, 0);
            let (peak_z, peak_val) = trc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(
                peak_z.abs_diff(30) <= 1,
                "Expected flattened peak at z=30 on il={il}, got z={peak_z} (val={peak_val:.3})"
            );
            assert!(
                *peak_val > 0.85,
                "Expected crisp native-bandwidth amplitude > 0.85 on il={il}, got {peak_val:.3}"
            );
        }
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn upsample_recon_labels_to_sbrk_preserves_crisp_integer_facies_ids() {
        let (r_il, r_xl, r_z) = (8, 8, 12);
        let strides = [2usize, 2, 2];
        let (n_il, n_xl, n_z) = (r_il * strides[0], r_xl * strides[1], r_z * strides[2]);
        let survey = SurvInfo {
            name: "FaciesLabelTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut recon = VolumeBrick::zeros(r_il, r_xl, r_z);
        for ri in 0..r_il {
            for rx in 0..r_xl {
                for rz in 0..r_z {
                    let lbl = if rz < 2 { -1.0 } else { ((rz - 2) / 2).min(5) as f32 };
                    recon.set(ri, rx, rz, lbl);
                }
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "seistect_facies_label_sbrk_test_{}",
            std::process::id()
        ));
        let ctx = ExecContext::default();
        let (out_store, path, _) = upsample_recon_labels_to_sbrk(
            &recon,
            strides,
            &survey,
            &dir,
            8,
            "test_facies_labels",
            &ctx,
        )
        .expect("label upsample succeeds");

        let sl = out_store.read_slice(SliceAxis::Inline, n_il / 2);
        for &v in &sl.values {
            assert!(
                (v - v.round()).abs() < 1e-6 && v >= -1.0 && v <= 5.0,
                "Facies label must stay an exact integer in -1..=5, got {v}"
            );
        }
        assert!(sl.values.iter().any(|&v| (v + 1.0).abs() < 1e-6));
        assert!(sl.values.iter().any(|&v| (v - 4.0).abs() < 1e-6));
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn read_recon_volume_preserves_rectangular_utm_metric_steps_across_anisotropic_strides() {
        let (n_il, n_xl, n_z) = (48, 32, 40);
        let survey = SurvInfo {
            name: "RectReconStrided".into(),
            inline: RangeStep::new(1000, 1047, 1),
            crossline: RangeStep::new(2000, 2031, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [410_406.0, 8_480_596.0],
            inline_bin_size: 12.5,
            crossline_bin_size: 18.75,
            azimuth_deg: 140.0,
        };
        let store = InMemoryVolume::new(survey.clone(), VolumeBrick::zeros(n_il, n_xl, n_z));
        let ctx = ExecContext::default();
        // Force anisotropic spatial striding (s_il != s_xl)
        let recon = read_recon_volume(&store, &survey, 8_000, &ctx).expect("recon");
        let [s_il, s_xl, s_z] = recon.strides;
        assert!(s_il > 1 || s_xl > 1, "expected spatial striding, got {:?}", recon.strides);
        assert!(
            (recon.survey.il_step_meters() - 18.75 * s_il as f64).abs() < 1e-3,
            "il_step_meters must scale by s_il={s_il} (got {}, expected {})",
            recon.survey.il_step_meters(),
            18.75 * s_il as f64
        );
        assert!(
            (recon.survey.xl_step_meters() - 12.5 * s_xl as f64).abs() < 1e-3,
            "xl_step_meters must scale by s_xl={s_xl} (got {}, expected {})",
            recon.survey.xl_step_meters(),
            12.5 * s_xl as f64
        );
        assert!(
            (recon.survey.z.step - 4.0 * s_z as f32).abs() < 1e-3,
            "z.step must scale by s_z={s_z}"
        );
    }
}
