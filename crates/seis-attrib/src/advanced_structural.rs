use std::f32::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;
use seis_core::{ColormapPreset, SurvInfo, VolumeBrick};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
    KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    ParamMap, ParamSpec, PortSpec, SafetyTier, TilePattern,
};

use crate::dip::{DipConfig, compute_structure_tensor_slopes_brick};
use crate::geometry::compute_curvature_3d;

#[inline]
fn sample_trilinear_z(brick: &VolumeBrick, il: usize, xl: usize, z_f: f32) -> f32 {
    let n_z = brick.layout.n_z;
    if n_z == 0 {
        return 0.0;
    }
    let zc = z_f.clamp(0.0, (n_z - 1) as f32);
    let z0 = zc.floor() as usize;
    let z1 = (z0 + 1).min(n_z - 1);
    let f = zc - z0 as f32;
    let a = brick.get(il, xl, z0);
    let b = brick.get(il, xl, z1);
    a + (b - a) * f
}

#[inline]
fn sample_trilinear_3d(data: &[f32], n_il: usize, n_xl: usize, n_z: usize, il_f: f32, xl_f: f32, z_f: f32) -> f32 {
    let ilc = il_f.clamp(0.0, (n_il - 1) as f32);
    let xlc = xl_f.clamp(0.0, (n_xl - 1) as f32);
    let zc = z_f.clamp(0.0, (n_z - 1) as f32);
    let i0 = ilc.floor() as usize;
    let i1 = (i0 + 1).min(n_il - 1);
    let x0 = xlc.floor() as usize;
    let x1 = (x0 + 1).min(n_xl - 1);
    let z0 = zc.floor() as usize;
    let z1 = (z0 + 1).min(n_z - 1);
    let fi = ilc - i0 as f32;
    let fx = xlc - x0 as f32;
    let fz = zc - z0 as f32;
    let at = |i: usize, x: usize, z: usize| data[(i * n_xl + x) * n_z + z];
    let c00 = at(i0, x0, z0) * (1.0 - fz) + at(i0, x0, z1) * fz;
    let c01 = at(i0, x1, z0) * (1.0 - fz) + at(i0, x1, z1) * fz;
    let c10 = at(i1, x0, z0) * (1.0 - fz) + at(i1, x0, z1) * fz;
    let c11 = at(i1, x1, z0) * (1.0 - fz) + at(i1, x1, z1) * fz;
    let c0 = c00 * (1.0 - fx) + c01 * fx;
    let c1 = c10 * (1.0 - fx) + c11 * fx;
    c0 * (1.0 - fi) + c1 * fi
}

fn brick_from_view(inp: BrickView<'_>) -> VolumeBrick {
    VolumeBrick::from_vec(
        inp.layout.n_il,
        inp.layout.n_xl,
        inp.layout.n_z,
        inp.data.to_vec(),
    )
}

// =================================================================================================
// 1. Structure-Oriented Kuwahara Filter (Fehmers & Höcker / Luo) (`seis.attrib.sof_kuwahara`)
// =================================================================================================

pub struct SofKuwaharaKernel {
    descriptor: OperatorDescriptor,
}

impl SofKuwaharaKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.sof_kuwahara"),
                version: 1,
                name: "Structure-Oriented Kuwahara Filter (SOF)".into(),
                category: OperatorCategory::Conditioning,
                description: "Fehmers & Höcker / Luo dip-steered edge-preserving Kuwahara filter suppressing random noise along reflectors while sharpening faults.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "sof",
                    "SOF_Kuwahara",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                params: vec![
                    ParamSpec::int("radius_xy", "Sector Radius", 2, 1, 4).with_unit("traces"),
                    ParamSpec::int("z_half_window", "Vertical Half Window", 1, 0, 4).with_unit("samples"),
                    ParamSpec::int("smooth_dip_xy", "Dip Smooth Radius", 2, 1, 6).advanced(),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 7,
                    xl_pad: 7,
                    z_pad: 12,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::PetrelRwb,
                    symmetric: true,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x38bdf8),
                },
                aliases: vec!["sof".into(), "sof_kuwahara".into(), "kuwahara".into()],
                doc: None,
            },
        }
    }
}

impl Default for SofKuwaharaKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for SofKuwaharaKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for SofKuwaharaKernel {
    type Prepared = (usize, usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let r = params.get_usize("radius_xy", 2).clamp(1, 4);
        let zw = params.get_usize("z_half_window", 1).clamp(0, 4);
        let sxy = params.get_usize("smooth_dip_xy", 2).clamp(1, 6);
        TilePattern::Stencil3D {
            il_pad: r + sxy + 3,
            xl_pad: r + sxy + 3,
            z_pad: zw + r * 3 + 6,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("radius_xy", 2).clamp(1, 4),
            p.get_usize("z_half_window", 1).clamp(0, 4),
            p.get_usize("smooth_dip_xy", 2).clamp(1, 6),
        ))
    }

    fn eval_tile(
        &self,
        &(r, zw, sxy): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let dip = compute_structure_tensor_slopes_brick(
            &brick,
            &DipConfig {
                smooth_xy: sxy,
                smooth_z: (sxy * 2).min(12),
                max_dip: 3.0,
            },
        );
        ctx.check_cancelled()?;

        let r_i = r as isize;
        let zw_i = zw as isize;
        // 9 overlapping Kuwahara sectors around (0, 0): 4 corners + 4 cardinal sides + centered.
        let sectors: [(isize, isize, isize, isize); 9] = [
            (-r_i, 0, -r_i, 0),
            (-r_i, 0, 0, r_i),
            (0, r_i, -r_i, 0),
            (0, r_i, 0, r_i),
            (-r_i, 0, -r_i / 2, r_i / 2),
            (0, r_i, -r_i / 2, r_i / 2),
            (-r_i / 2, r_i / 2, -r_i, 0),
            (-r_i / 2, r_i / 2, 0, r_i),
            (-r_i / 2, r_i / 2, -r_i / 2, r_i / 2),
        ];

        let out_slice = &mut outputs[0].data;
        let stride_il = n_xl * n_z;
        let cancel = ctx.cancel;

        out_slice
            .par_chunks_mut(stride_il)
            .enumerate()
            .try_for_each(|(il, il_plane)| -> Result<(), OpError> {
                if cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                for xl in 0..n_xl {
                    let row_off = xl * n_z;
                    for z in 0..n_z {
                        let p = dip.dip_il.get(il, xl, z);
                        let q = dip.dip_xl.get(il, xl, z);
                        let mut best_var = f64::INFINITY;
                        let mut best_mean = brick.get(il, xl, z);

                        for &(i0, i1, x0, x1) in &sectors {
                            let mut sum = 0.0f64;
                            let mut sum2 = 0.0f64;
                            let mut cnt = 0usize;
                            for di in i0..=i1 {
                                let ni = (il as isize + di).clamp(0, n_il as isize - 1) as usize;
                                for dx in x0..=x1 {
                                    let nx = (xl as isize + dx).clamp(0, n_xl as isize - 1) as usize;
                                    let z_base = z as f32 + p * (di as f32) + q * (dx as f32);
                                    for dz in -zw_i..=zw_i {
                                        let v = sample_trilinear_z(&brick, ni, nx, z_base + dz as f32) as f64;
                                        sum += v;
                                        sum2 += v * v;
                                        cnt += 1;
                                    }
                                }
                            }
                            if cnt > 0 {
                                let mean = sum / cnt as f64;
                                let var = (sum2 / cnt as f64 - mean * mean).max(0.0);
                                if var < best_var {
                                    best_var = var;
                                    best_mean = mean as f32;
                                }
                            }
                        }
                        il_plane[row_off + z] = if best_mean.is_finite() {
                            best_mean
                        } else {
                            brick.get(il, xl, z)
                        };
                    }
                }
                Ok(())
            })?;
        Ok(())
    }
}

// =================================================================================================
// 2. Eigenstructure Coherence C3 / Energy Ratio (`seis.attrib.eigen_coherence_c3`)
// =================================================================================================

pub struct EigenCoherenceC3Kernel {
    descriptor: OperatorDescriptor,
}

impl EigenCoherenceC3Kernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.eigen_coherence_c3"),
                version: 1,
                name: "Eigenstructure Coherence (C3)".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "Gersztenkorn & Marfurt (1999) dip-steered trace covariance dominant eigenvalue ratio λ_max / Trace(C) ∈ [0, 1].".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "coherence_c3",
                    "Coherence_C3",
                    VolumeRole::StructureCoherence,
                    ColormapPreset::Coherence,
                    false,
                )],
                params: vec![
                    ParamSpec::int("radius_xy", "Aperture Radius", 1, 1, 2).with_unit("traces"),
                    ParamSpec::int("half_window", "Z Half Window", 4, 1, 16).with_unit("samples"),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 14,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Coherence,
                    symmetric: false,
                    role: VolumeRole::StructureCoherence,
                    accent_hex: Some(0xf43f5e),
                },
                aliases: vec![
                    "eigen_coherence".into(),
                    "eigen_coherence_c3".into(),
                    "c3_coherence".into(),
                    "energy_ratio_similarity".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for EigenCoherenceC3Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for EigenCoherenceC3Kernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for EigenCoherenceC3Kernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let r = params.get_usize("radius_xy", 1).clamp(1, 2);
        let hw = params.get_usize("half_window", 4).clamp(1, 16);
        TilePattern::Stencil3D {
            il_pad: r + 5,
            xl_pad: r + 5,
            z_pad: hw + r * 4 + 7,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("radius_xy", 1).clamp(1, 2),
            p.get_usize("half_window", 4).clamp(1, 16),
        ))
    }

    fn eval_tile(
        &self,
        &(r, hw): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let dip = compute_structure_tensor_slopes_brick(&brick, &DipConfig::default());
        ctx.check_cancelled()?;

        let side = 2 * r + 1;
        let m = side * side; // 9 (r=1) or 25 (r=2)
        let w_len = 2 * hw + 1;
        let r_i = r as isize;
        let hw_i = hw as isize;

        let out_slice = &mut outputs[0].data;
        let stride_il = n_xl * n_z;
        let cancel = ctx.cancel;

        out_slice
            .par_chunks_mut(stride_il)
            .enumerate()
            .try_for_each(|(il, il_plane)| -> Result<(), OpError> {
                if cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                let mut d_mat = vec![0.0f32; m * w_len];
                let mut cov = vec![0.0f64; m * m];
                let mut v = vec![0.0f64; m];
                let mut nv = vec![0.0f64; m];

                for xl in 0..n_xl {
                    let row_off = xl * n_z;
                    for z in 0..n_z {
                        let p = dip.dip_il.get(il, xl, z);
                        let q = dip.dip_xl.get(il, xl, z);

                        // Extract M dip-steered trace windows and remove per-window mean.
                        let mut ti = 0usize;
                        for di in -r_i..=r_i {
                            let ni = (il as isize + di).clamp(0, n_il as isize - 1) as usize;
                            for dx in -r_i..=r_i {
                                let nx = (xl as isize + dx).clamp(0, n_xl as isize - 1) as usize;
                                let z_shift = z as f32 + p * (di as f32) + q * (dx as f32);
                                let row = &mut d_mat[ti * w_len..(ti + 1) * w_len];
                                let mut mean = 0.0f32;
                                for (wi, dz) in (-hw_i..=hw_i).enumerate() {
                                    let val = sample_trilinear_z(&brick, ni, nx, z_shift + dz as f32);
                                    row[wi] = val;
                                    mean += val;
                                }
                                mean /= w_len as f32;
                                for x in row.iter_mut() {
                                    *x -= mean;
                                }
                                ti += 1;
                            }
                        }

                        // Symmetric covariance matrix C = D * D^T
                        let mut trace = 0.0f64;
                        for i in 0..m {
                            let ri = &d_mat[i * w_len..(i + 1) * w_len];
                            for j in i..m {
                                let rj = &d_mat[j * w_len..(j + 1) * w_len];
                                let mut dot = 0.0f64;
                                for k in 0..w_len {
                                    dot += (ri[k] as f64) * (rj[k] as f64);
                                }
                                cov[i * m + j] = dot;
                                cov[j * m + i] = dot;
                                if i == j {
                                    trace += dot;
                                }
                            }
                        }
                        if trace <= 1e-18 {
                            il_plane[row_off + z] = 1.0;
                            continue;
                        }

                        // Dominant eigenvalue λ_max via 10-step Rayleigh power iteration.
                        let inv_s = 1.0 / (m as f64).sqrt();
                        v.fill(inv_s);
                        let mut lambda = trace / (m as f64);
                        for _ in 0..10 {
                            let mut norm2 = 0.0f64;
                            let mut rq = 0.0f64;
                            for i in 0..m {
                                let mut s = 0.0f64;
                                let crow = &cov[i * m..(i + 1) * m];
                                for j in 0..m {
                                    s += crow[j] * v[j];
                                }
                                nv[i] = s;
                                norm2 += s * s;
                                rq += v[i] * s;
                            }
                            lambda = rq;
                            if norm2 <= 1e-30 {
                                break;
                            }
                            let inv_n = 1.0 / norm2.sqrt();
                            for i in 0..m {
                                v[i] = nv[i] * inv_n;
                            }
                        }
                        let c3 = (lambda / trace).clamp(0.0, 1.0) as f32;
                        il_plane[row_off + z] = c3;
                    }
                }
                Ok(())
            })?;
        Ok(())
    }
}

// =================================================================================================
// 3. Roberts (2001) Dip Azimuth + Curvedness + Shape Index (`seis.attrib.shape_curvature`)
// =================================================================================================

pub struct ShapeCurvatureKernel {
    descriptor: OperatorDescriptor,
}

impl ShapeCurvatureKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.shape_curvature"),
                version: 1,
                name: "Dip Azimuth, Curvedness & Shape Index (3 cubes)".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "Roberts (2001) & Koenderink morphometric suite: 3D Dip Azimuth, Curvedness intensity, and Shape Index (bowl/valley/saddle/ridge/dome).".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled(
                        "dip_azimuth_deg",
                        "DipAzimuth",
                        VolumeRole::Attribute,
                        ColormapPreset::Spectrum,
                        true,
                    ),
                    PortSpec::volume_styled(
                        "curvedness",
                        "Curvedness",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "shape_index",
                        "ShapeIndex",
                        VolumeRole::Attribute,
                        ColormapPreset::SeismicRwb,
                        true,
                    ),
                ],
                params: vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 2, 1, 16),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 7,
                    xl_pad: 7,
                    z_pad: 8,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x22d3ee),
                },
                aliases: vec![
                    "shape_curvature".into(),
                    "curvedness".into(),
                    "shape_index".into(),
                    "dip_azimuth".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for ShapeCurvatureKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for ShapeCurvatureKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for ShapeCurvatureKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let sxy = params.get_usize("smooth_xy", 2).clamp(1, 8);
        let sz = params.get_usize("smooth_z", 2).clamp(1, 16);
        TilePattern::Stencil3D {
            il_pad: sxy + 5,
            xl_pad: sxy + 5,
            z_pad: sz + 6,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("smooth_xy", 2).clamp(1, 8),
            p.get_usize("smooth_z", 2).clamp(1, 16),
        ))
    }

    fn eval_tile(
        &self,
        &(sxy, sz): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let dip = compute_structure_tensor_slopes_brick(
            &brick,
            &DipConfig {
                smooth_xy: sxy,
                smooth_z: sz,
                max_dip: 3.0,
            },
        );
        ctx.check_cancelled()?;
        let curv = compute_curvature_3d(&dip.dip_il, &dip.dip_xl, 1, 1);
        ctx.check_cancelled()?;

        let len = brick.data.len();
        let (o0, rest) = outputs.split_at_mut(1);
        let (o1, o2) = rest.split_at_mut(1);
        let az_out = &mut o0[0].data;
        let cv_out = &mut o1[0].data;
        let si_out = &mut o2[0].data;

        for idx in 0..len {
            let p = dip.dip_il.data[idx];
            let q = dip.dip_xl.data[idx];
            let kp = curv.most_positive.data[idx];
            let kn = curv.most_negative.data[idx];
            az_out[idx] = q.atan2(p).to_degrees();
            cv_out[idx] = (0.5 * (kp * kp + kn * kn)).sqrt();
            let diff = (kp - kn).abs();
            si_out[idx] = if diff < 1e-10 && (kp + kn).abs() < 1e-10 {
                0.0
            } else {
                (2.0 / PI) * (kp + kn).atan2(diff.max(1e-10))
            };
        }
        Ok(())
    }
}

// =================================================================================================
// 4. Volumetric Aberrancy / Flexure (Qi & Marfurt 2018) (`seis.attrib.aberrancy`)
// =================================================================================================

pub struct AberrancyKernel {
    descriptor: OperatorDescriptor,
}

impl AberrancyKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.aberrancy"),
                version: 1,
                name: "Volumetric Aberrancy / Flexure (2 cubes)".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "Qi & Marfurt (2018) third-order lateral curvature gradient detecting sub-seismic faults and fracture corridors.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled(
                        "aberrancy_mag",
                        "AberrancyMag",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "aberrancy_az_deg",
                        "AberrancyAz",
                        VolumeRole::Attribute,
                        ColormapPreset::Spectrum,
                        true,
                    ),
                ],
                params: vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 2, 1, 16),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 8,
                    xl_pad: 8,
                    z_pad: 8,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec!["aberrancy".into(), "flexure".into()],
                doc: None,
            },
        }
    }
}

impl Default for AberrancyKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for AberrancyKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for AberrancyKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let sxy = params.get_usize("smooth_xy", 2).clamp(1, 8);
        let sz = params.get_usize("smooth_z", 2).clamp(1, 16);
        TilePattern::Stencil3D {
            il_pad: sxy + 6,
            xl_pad: sxy + 6,
            z_pad: sz + 6,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("smooth_xy", 2).clamp(1, 8),
            p.get_usize("smooth_z", 2).clamp(1, 16),
        ))
    }

    fn eval_tile(
        &self,
        &(sxy, sz): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let dip = compute_structure_tensor_slopes_brick(
            &brick,
            &DipConfig {
                smooth_xy: sxy,
                smooth_z: sz,
                max_dip: 3.0,
            },
        );
        ctx.check_cancelled()?;
        let curv = compute_curvature_3d(&dip.dip_il, &dip.dip_xl, 1, 1);
        ctx.check_cancelled()?;

        let mut k_mean = vec![0.0f32; brick.data.len()];
        for i in 0..k_mean.len() {
            k_mean[i] = 0.5 * (curv.most_positive.data[i] + curv.most_negative.data[i]);
        }
        let at = |il: usize, xl: usize, z: usize| k_mean[(il * n_xl + xl) * n_z + z];

        let (o0, o1) = outputs.split_at_mut(1);
        let mag_out = &mut o0[0].data;
        let az_out = &mut o1[0].data;
        for il in 0..n_il {
            let im = il.saturating_sub(1);
            let ip = (il + 1).min(n_il - 1);
            let di = (ip - im).max(1) as f32;
            for xl in 0..n_xl {
                let xm = xl.saturating_sub(1);
                let xp = (xl + 1).min(n_xl - 1);
                let dx = (xp - xm).max(1) as f32;
                let base = (il * n_xl + xl) * n_z;
                for z in 0..n_z {
                    let a_il = (at(ip, xl, z) - at(im, xl, z)) / di;
                    let a_xl = (at(il, xp, z) - at(il, xm, z)) / dx;
                    mag_out[base + z] = a_il.hypot(a_xl);
                    az_out[base + z] = a_xl.atan2(a_il).to_degrees();
                }
            }
        }
        Ok(())
    }
}

// =================================================================================================
// 5. Reflector Convergence / Divergence (Marfurt & Rich 2010) (`seis.attrib.reflector_convergence`)
// =================================================================================================

pub struct ReflectorConvergenceKernel {
    descriptor: OperatorDescriptor,
}

impl ReflectorConvergenceKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.reflector_convergence"),
                version: 1,
                name: "Reflector Convergence / Pinch-Out".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "Marfurt & Rich (2010) vertical rate of change of 3D reflector normal highlighting stratigraphic pinch-outs, wedges, and unconformities.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "convergence",
                    "Convergence",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                )],
                params: vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 4, 1, 16),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 10,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x34d399),
                },
                aliases: vec!["reflector_convergence".into(), "convergence".into()],
                doc: None,
            },
        }
    }
}

impl Default for ReflectorConvergenceKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for ReflectorConvergenceKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for ReflectorConvergenceKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let sxy = params.get_usize("smooth_xy", 2).clamp(1, 8);
        let sz = params.get_usize("smooth_z", 4).clamp(1, 16);
        TilePattern::Stencil3D {
            il_pad: sxy + 4,
            xl_pad: sxy + 4,
            z_pad: sz + 6,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("smooth_xy", 2).clamp(1, 8),
            p.get_usize("smooth_z", 4).clamp(1, 16),
        ))
    }

    fn eval_tile(
        &self,
        &(sxy, sz): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let dip = compute_structure_tensor_slopes_brick(
            &brick,
            &DipConfig {
                smooth_xy: sxy,
                smooth_z: sz,
                max_dip: 3.0,
            },
        );
        ctx.check_cancelled()?;

        let unit_normal = |il: usize, xl: usize, z: usize| -> [f32; 3] {
            let p = dip.dip_il.get(il, xl, z);
            let q = dip.dip_xl.get(il, xl, z);
            let inv = 1.0 / (p * p + q * q + 1.0).sqrt();
            [-p * inv, -q * inv, inv]
        };

        let out = &mut outputs[0].data;
        for il in 0..n_il {
            for xl in 0..n_xl {
                let base = (il * n_xl + xl) * n_z;
                for z in 0..n_z {
                    let zm = z.saturating_sub(2);
                    let zp = (z + 2).min(n_z - 1);
                    let dz = (zp - zm).max(1) as f32;
                    let nm = unit_normal(il, xl, zm);
                    let np = unit_normal(il, xl, zp);
                    let d0 = (np[0] - nm[0]) / dz;
                    let d1 = (np[1] - nm[1]) / dz;
                    let d2 = (np[2] - nm[2]) / dz;
                    out[base + z] = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                }
            }
        }
        Ok(())
    }
}

// =================================================================================================
// 6. Hale (2013) Thinned Fault Likelihood + Strike & Dip (`seis.attrib.fault_likelihood`)
// =================================================================================================

pub struct FaultLikelihoodKernel {
    descriptor: OperatorDescriptor,
}

impl FaultLikelihoodKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.fault_likelihood"),
                version: 1,
                name: "Thinned Fault Likelihood (Hale 2013, 3 cubes)".into(),
                category: OperatorCategory::Structural,
                description: "Hale (2013) fault-oriented semblance scan across strike & dip with non-maximum thinning -> Fault Likelihood [0,1], Strike, and Dip.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled(
                        "fault_likelihood",
                        "FaultLikelihood",
                        VolumeRole::StructureCoherence,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "fault_strike_deg",
                        "FaultStrike",
                        VolumeRole::Attribute,
                        ColormapPreset::Spectrum,
                        true,
                    ),
                    PortSpec::volume_styled(
                        "fault_dip_deg",
                        "FaultDip",
                        VolumeRole::Attribute,
                        ColormapPreset::Viridis,
                        false,
                    ),
                ],
                params: vec![
                    ParamSpec::float("min_dip_deg", "Min Fault Dip", 32.0, 20.0, 80.0).with_unit("deg"),
                    ParamSpec::float("max_dip_deg", "Max Fault Dip", 87.0, 45.0, 90.0).with_unit("deg"),
                    ParamSpec::int("strike_steps", "Strike Steps", 12, 6, 36),
                    ParamSpec::int("dip_steps", "Dip Steps", 5, 2, 12),
                    ParamSpec::float("power", "Sharpness Exponent p", 4.0, 1.0, 8.0),
                    ParamSpec::bool("thin", "Non-Maximum Thinning", true),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 12,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::StructureCoherence,
                    accent_hex: Some(0xef4444),
                },
                aliases: vec![
                    "fault_likelihood".into(),
                    "thinned_fault_likelihood".into(),
                    "tfl".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for FaultLikelihoodKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FaultLikelihoodKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct FaultLikelihoodPrepared {
    min_dip_deg: f32,
    max_dip_deg: f32,
    strike_steps: usize,
    dip_steps: usize,
    power: f32,
    thin: bool,
}

impl BrickKernel for FaultLikelihoodKernel {
    type Prepared = FaultLikelihoodPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 6,
            xl_pad: 6,
            z_pad: 12,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let min_d = p.get_f32("min_dip_deg", 50.0).clamp(25.0, 80.0);
        let max_d = p.get_f32("max_dip_deg", 85.0).clamp(min_d + 2.0, 90.0);
        Ok(FaultLikelihoodPrepared {
            min_dip_deg: min_d,
            max_dip_deg: max_d,
            strike_steps: p.get_usize("strike_steps", 12).clamp(6, 36),
            dip_steps: p.get_usize("dip_steps", 5).clamp(2, 12),
            power: p.get_f32("power", 4.0).clamp(1.0, 8.0),
            thin: p.get_bool("thin", true),
        })
    }

    fn eval_tile(
        &self,
        prep: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = brick_from_view(inputs[0]);
        let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
        let n_vox = n_il * n_xl * n_z;

        // 1. Estimate local structural dip so reflector semblance has no stair-step bias.
        let dip = compute_structure_tensor_slopes_brick(&brick, &DipConfig::default());
        ctx.check_cancelled()?;

        // 2. Compute per-voxel dip-steered semblance numerator (sum_sq) and denominator (sq_sum).
        let mut s_num = vec![0.0f32; n_vox];
        let mut s_den = vec![0.0f32; n_vox];
        let stride_il = n_xl * n_z;
        let cancel = ctx.cancel;

        s_num
            .par_chunks_mut(stride_il)
            .zip(s_den.par_chunks_mut(stride_il))
            .enumerate()
            .try_for_each(|(il, (num_p, den_p))| -> Result<(), OpError> {
                if cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                for xl in 0..n_xl {
                    let off = xl * n_z;
                    for z in 0..n_z {
                        let p = dip.dip_il.get(il, xl, z);
                        let q = dip.dip_xl.get(il, xl, z);
                        let mut sum = 0.0f32;
                        let mut sq = 0.0f32;
                        let mut cnt = 0.0f32;
                        for di in -1isize..=1 {
                            let ni = (il as isize + di).clamp(0, n_il as isize - 1) as usize;
                            for dx in -1isize..=1 {
                                let nx = (xl as isize + dx).clamp(0, n_xl as isize - 1) as usize;
                                let v = sample_trilinear_z(
                                    &brick,
                                    ni,
                                    nx,
                                    z as f32 + p * di as f32 + q * dx as f32,
                                );
                                sum += v;
                                sq += v * v;
                                cnt += 1.0;
                            }
                        }
                        num_p[off + z] = (sum * sum) / cnt.max(1.0);
                        den_p[off + z] = sq;
                    }
                }
                Ok(())
            })?;

        // 3. Build candidate full 360° right-hand-rule (strike, dip) orientations using TRUE
        // physical bin/sample spacing `[d_il, d_xl, dz_m]` so steep faults (`35°..87°`) on
        // anisotropic real surveys (e.g. 25m traces × 4m Z) map to their exact voxel-space
        // planes instead of scanning flat 5°–15° bedding reflectors!
        let d_il = ctx.spacing[0].max(1.0);
        let d_xl = ctx.spacing[1].max(1.0);
        let dz_m = ctx.spacing[2].max(0.5);
        let n_az = (prep.strike_steps * 2).clamp(12, 36);
        let mut orientations: Vec<(f32, f32, [f32; 3], [f32; 3])> =
            Vec::with_capacity(n_az * prep.dip_steps);
        for si in 0..n_az {
            let phi_deg = (si as f32) * (360.0 / n_az as f32);
            let phi = phi_deg.to_radians();
            let us = [phi.cos(), phi.sin(), 0.0];
            for di in 0..prep.dip_steps {
                let frac = if prep.dip_steps > 1 {
                    di as f32 / (prep.dip_steps - 1) as f32
                } else {
                    0.5
                };
                let phys_dip_deg =
                    (prep.min_dip_deg + frac * (prep.max_dip_deg - prep.min_dip_deg)).clamp(15.0, 89.2);
                let phys_dip_rad = phys_dip_deg.to_radians();
                let run_m = dz_m / phys_dip_rad.tan().max(1e-4);
                let di_per_z = -phi.sin() * run_m / d_il;
                let dx_per_z = phi.cos() * run_m / d_xl;
                let ulen = (di_per_z * di_per_z + dx_per_z * dx_per_z + 1.0).sqrt();
                let ud = [di_per_z / ulen, dx_per_z / ulen, 1.0 / ulen];
                // Exact voxel-space dip angle orthogonal to `nf = [-sin(phi)sin(θ), cos(phi)sin(θ), -cos(θ)]`
                // so downstream OSV voting, thinning, and Fault Skinning trace the exact same 3D plane!
                let theta_vox_deg = (1.0f32).atan2(di_per_z.hypot(dx_per_z)).to_degrees();
                orientations.push((phi_deg, theta_vox_deg, us, ud));
            }
        }

        let mut fl_raw = vec![0.0f32; n_vox];
        let mut strike_raw = vec![0.0f32; n_vox];
        let mut dip_raw = vec![prep.min_dip_deg; n_vox];

        // Precompute raw per-voxel disorder `1 - sem_0` with a global energy floor so
        // water-column / top-mute / zero-amplitude dust (`d ~ 1e-6`) never scores fake `FL = 1.0`!
        let mut mean_den_sum = 0.0f64;
        let mut mean_den_cnt = 0usize;
        for &d in &s_den {
            if d.is_finite() && d > 1e-12 {
                mean_den_sum += d as f64;
                mean_den_cnt += 1;
            }
        }
        let global_mean_den = if mean_den_cnt > 0 {
            (mean_den_sum / mean_den_cnt as f64) as f32
        } else {
            0.0
        };
        let den_floor = (0.006 * global_mean_den).max(1e-10);
        let mut raw_dis = vec![0.0f32; n_vox];
        for idx in 0..n_vox {
            let d = s_den[idx];
            raw_dis[idx] = if d > den_floor {
                (1.0 - (s_num[idx] / d).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }

        let power = prep.power;
        fl_raw
            .par_chunks_mut(stride_il)
            .zip(strike_raw.par_chunks_mut(stride_il))
            .zip(dip_raw.par_chunks_mut(stride_il))
            .enumerate()
            .try_for_each(|(il, ((fl_p, st_p), dp_p))| -> Result<(), OpError> {
                if cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                let il_base = il * stride_il;
                for xl in 0..n_xl {
                    let off = xl * n_z;
                    for z in 0..n_z {
                        // Fast early-out on smooth unbroken reflectors (power >= 2 makes (0.06)^p < 0.004)
                        let c_idx = il_base + off + z;
                        if raw_dis[c_idx] < 0.06
                            && (z == 0 || raw_dis[c_idx - 1] < 0.08)
                            && (z + 1 >= n_z || raw_dis[c_idx + 1] < 0.08)
                        {
                            fl_p[off + z] = 0.0;
                            st_p[off + z] = 0.0;
                            dp_p[off + z] = prep.min_dip_deg;
                            continue;
                        }
                        let mut best_fl = 0.0f32;
                        let mut best_st = 0.0f32;
                        let mut best_dp = prep.min_dip_deg;
                        for &(phi_deg, theta_deg, us, ud) in &orientations {
                            let mut n_acc = 0.0f32;
                            let mut d_acc = 0.0f32;
                            // 3-tap along strike × 5-tap along down-dip (Hale fault-oriented smoothing)
                            for ks in [-1.0f32, 0.0, 1.0] {
                                for kd in [-2.0f32, -1.0, 0.0, 1.0, 2.0] {
                                    let fi = il as f32 + ks * us[0] + kd * ud[0];
                                    let fx = xl as f32 + ks * us[1] + kd * ud[1];
                                    let fz = z as f32 + kd * ud[2];
                                    n_acc += sample_trilinear_3d(&s_num, n_il, n_xl, n_z, fi, fx, fz);
                                    d_acc += sample_trilinear_3d(&s_den, n_il, n_xl, n_z, fi, fx, fz);
                                }
                            }
                            let sem = if d_acc > den_floor * 2.5 {
                                (n_acc / d_acc).clamp(0.0, 1.0)
                            } else {
                                1.0
                            };
                            let fl = (1.0 - sem).clamp(0.0, 1.0).powf(power);
                            if fl > best_fl {
                                best_fl = fl;
                                best_st = phi_deg;
                                best_dp = theta_deg;
                            }
                        }
                        fl_p[off + z] = best_fl;
                        st_p[off + z] = best_st;
                        dp_p[off + z] = best_dp;
                    }
                }
                Ok(())
            })?;

        // 4. Optional non-maximum thinning along the fault normal n_f.
        let (o0, rest) = outputs.split_at_mut(1);
        let (o1, o2) = rest.split_at_mut(1);
        o1[0].data.copy_from_slice(&strike_raw);
        o2[0].data.copy_from_slice(&dip_raw);

        if prep.thin {
            let dst = &mut o0[0].data;
            dst.par_chunks_mut(stride_il)
                .enumerate()
                .try_for_each(|(il, fl_p)| -> Result<(), OpError> {
                    if cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    for xl in 0..n_xl {
                        let off = xl * n_z;
                        for z in 0..n_z {
                            let idx = il * stride_il + off + z;
                            let v = fl_raw[idx];
                            if v <= 1e-4 {
                                fl_p[off + z] = 0.0;
                                continue;
                            }
                            let phi = strike_raw[idx].to_radians();
                            let theta = dip_raw[idx].to_radians();
                            let nf = [-phi.sin() * theta.sin(), phi.cos() * theta.sin(), -theta.cos()];
                            let vp = sample_trilinear_3d(
                                &fl_raw,
                                n_il,
                                n_xl,
                                n_z,
                                il as f32 + nf[0],
                                xl as f32 + nf[1],
                                z as f32 + nf[2],
                            );
                            let vm = sample_trilinear_3d(
                                &fl_raw,
                                n_il,
                                n_xl,
                                n_z,
                                il as f32 - nf[0],
                                xl as f32 - nf[1],
                                z as f32 - nf[2],
                            );
                            fl_p[off + z] = if v >= vp && v >= vm { v } else { 0.0 };
                        }
                    }
                    Ok(())
                })?;
        } else {
            o0[0].data.copy_from_slice(&fl_raw);
        }
        Ok(())
    }
}

// =================================================================================================
// 7. Directional Fault Enhancement Filter (FEF) (`seis.attrib.fault_enhance`)
// =================================================================================================

pub struct FaultEnhanceKernel {
    descriptor: OperatorDescriptor,
}

impl FaultEnhanceKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.fault_enhance"),
                version: 1,
                name: "Directional Fault Enhancement Filter (FEF)".into(),
                category: OperatorCategory::Structural,
                description: "Anisotropic planar fault-enhancement filter connecting fragmented coherence/likelihood ridges while suppressing footprints.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Discontinuity / Coherence Volume")],
                outputs: vec![PortSpec::volume_styled(
                    "fault_enhanced",
                    "FaultEnhanced",
                    VolumeRole::StructureCoherence,
                    ColormapPreset::Turbo,
                    false,
                )],
                params: vec![
                    ParamSpec::int("radius", "Planar Smoothing Radius", 2, 1, 4).with_unit("voxels"),
                    ParamSpec::float("sharpness", "Ridge Sharpness", 2.0, 0.5, 6.0),
                    ParamSpec::bool("invert_coherence", "Invert Input (for Coherence)", true),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 5,
                    xl_pad: 5,
                    z_pad: 5,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::StructureCoherence,
                    accent_hex: Some(0xf97316),
                },
                aliases: vec!["fault_enhance".into(), "fef".into()],
                doc: None,
            },
        }
    }
}

impl Default for FaultEnhanceKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FaultEnhanceKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for FaultEnhanceKernel {
    type Prepared = (usize, f32, bool);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let r = params.get_usize("radius", 2).clamp(1, 4);
        TilePattern::Stencil3D {
            il_pad: r + 3,
            xl_pad: r + 3,
            z_pad: r + 3,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("radius", 2).clamp(1, 4),
            p.get_f32("sharpness", 2.0).clamp(0.5, 6.0),
            p.get_bool("invert_coherence", true),
        ))
    }

    fn eval_tile(
        &self,
        &(radius, sharpness, invert): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let inp = inputs[0];
        let (n_il, n_xl, n_z) = (inp.layout.n_il, inp.layout.n_xl, inp.layout.n_z);
        let n_vox = n_il * n_xl * n_z;

        // Normalize input discontinuity field into [0, 1] where 1 = strongest fault.
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in inp.data {
            if v.is_finite() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
        let span = (max_v - min_v).max(1e-6);
        let mut disc = vec![0.0f32; n_vox];
        for (i, &v) in inp.data.iter().enumerate() {
            let n = if v.is_finite() {
                ((v - min_v) / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            disc[i] = if invert { 1.0 - n } else { n };
        }

        // Candidate steep fault planes (8 strikes × 3 steep dips) for fast directional planar voting.
        let mut planes: Vec<([f32; 3], [f32; 3], [f32; 3])> = Vec::with_capacity(24);
        for si in 0..8 {
            let phi = (si as f32 * 22.5).to_radians();
            let us = [phi.cos(), phi.sin(), 0.0];
            for theta_deg in [55.0f32, 72.0, 86.0] {
                let theta = theta_deg.to_radians();
                let ud = [-phi.sin() * theta.cos(), phi.cos() * theta.cos(), theta.sin()];
                let nf = [-phi.sin() * theta.sin(), phi.cos() * theta.sin(), -theta.cos()];
                planes.push((us, ud, nf));
            }
        }

        let r_i = radius as isize;
        let stride_il = n_xl * n_z;
        let cancel = ctx.cancel;
        let dst = &mut outputs[0].data;

        dst.par_chunks_mut(stride_il)
            .enumerate()
            .try_for_each(|(il, il_plane)| -> Result<(), OpError> {
                if cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                for xl in 0..n_xl {
                    let off = xl * n_z;
                    for z in 0..n_z {
                        let center = disc[il * stride_il + off + z];
                        if center < 0.05 {
                            il_plane[off + z] = 0.0;
                            continue;
                        }
                        let mut best_plane_mean = 0.0f32;
                        let mut best_normal_bg = 1.0f32;
                        for &(us, ud, nf) in &planes {
                            let mut sum = 0.0f32;
                            let mut cnt = 0.0f32;
                            for ks in -r_i..=r_i {
                                let ksf = ks as f32;
                                for kd in -r_i..=r_i {
                                    let kdf = kd as f32;
                                    sum += sample_trilinear_3d(
                                        &disc,
                                        n_il,
                                        n_xl,
                                        n_z,
                                        il as f32 + ksf * us[0] + kdf * ud[0],
                                        xl as f32 + ksf * us[1] + kdf * ud[1],
                                        z as f32 + kdf * ud[2],
                                    );
                                    cnt += 1.0;
                                }
                            }
                            let mean = sum / cnt.max(1.0);
                            if mean > best_plane_mean {
                                best_plane_mean = mean;
                                let vp = sample_trilinear_3d(
                                    &disc,
                                    n_il,
                                    n_xl,
                                    n_z,
                                    il as f32 + 1.5 * nf[0],
                                    xl as f32 + 1.5 * nf[1],
                                    z as f32 + 1.5 * nf[2],
                                );
                                let vm = sample_trilinear_3d(
                                    &disc,
                                    n_il,
                                    n_xl,
                                    n_z,
                                    il as f32 - 1.5 * nf[0],
                                    xl as f32 - 1.5 * nf[1],
                                    z as f32 - 1.5 * nf[2],
                                );
                                best_normal_bg = 0.5 * (vp + vm);
                            }
                        }
                        // Contrast boost along fault plane relative to perpendicular background.
                        let ridge = (best_plane_mean - 0.55 * best_normal_bg).clamp(0.0, 1.0);
                        let enhanced = (best_plane_mean * (0.4 + 0.6 * ridge))
                            .clamp(0.0, 1.0)
                            .powf(1.0 / sharpness.max(0.5));
                        il_plane[off + z] = enhanced;
                    }
                }
                Ok(())
            })?;
        Ok(())
    }
}

/// Register all 7 Phase-2 structural, conditioning & fault-enhancement [`BrickKernel`]s.
pub fn register_phase2_structural_kernels(registry: &OperatorRegistry) {
    registry.register_brick_kernel(Arc::new(SofKuwaharaKernel::new()));
    registry.register_brick_kernel(Arc::new(EigenCoherenceC3Kernel::new()));
    registry.register_brick_kernel(Arc::new(ShapeCurvatureKernel::new()));
    registry.register_brick_kernel(Arc::new(AberrancyKernel::new()));
    registry.register_brick_kernel(Arc::new(ReflectorConvergenceKernel::new()));
    registry.register_brick_kernel(Arc::new(FaultLikelihoodKernel::new()));
    registry.register_brick_kernel(Arc::new(FaultEnhanceKernel::new()));
}
