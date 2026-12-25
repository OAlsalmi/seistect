//! Milestone 1 Conditioning & Discontinuity Kernels:
//! 1. **Hale (2009) Structure-Oriented Fault-Preserving Diffusion** (`seis.attrib.sof_diffusion`)
//! 2. **Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood** (`seis.attrib.unconformity_likelihood`)
//! 3. **Wu & Fomel (2018) Optimal Surface Voting (OSV)** (`seis.attrib.fault_osv`)
//! 4. **3D Acquisition Footprint Audit & Adaptive `kx-ky` Notch Filter** (`seis.attrib.footprint_suppress`)
//!
//! All 3D attribute kernels implement [`BrickKernel`] with bounded stencil halos for
//! out-of-core `.sbrk` streaming. Ops 1–3 also have matching Pure-Mojo ABI v3 overrides in
//! `mojo/milestone1_kernels.mojo` under the identical canonical `OperatorId`s so
//! `BackendPolicy::AutoFastest` dispatches to Mojo automatically when mounted.

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use seis_core::{ColormapPreset, SurvInfo, VolumeBrick};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
    KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    ParamMap, ParamSpec, PortSpec, SafetyTier, TilePattern,
};
use serde::{Deserialize, Serialize};

use crate::dip::{DipConfig, compute_structure_tensor_dip};

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn brick_from_view(inp: BrickView<'_>) -> VolumeBrick {
    VolumeBrick::from_vec(
        inp.layout.n_il,
        inp.layout.n_xl,
        inp.layout.n_z,
        inp.data.to_vec(),
    )
}

#[inline]
fn sample_trilinear_3d(
    data: &[f32],
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    fi: f32,
    fx: f32,
    fz: f32,
) -> f32 {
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
    let at = |i: usize, x: usize, z: usize| data[(i * n_xl + x) * n_z + z];
    let c00 = at(i0, x0, z0) * (1.0 - dz) + at(i0, x0, z1) * dz;
    let c01 = at(i0, x1, z0) * (1.0 - dz) + at(i0, x1, z1) * dz;
    let c10 = at(i1, x0, z0) * (1.0 - dz) + at(i1, x0, z1) * dz;
    let c11 = at(i1, x1, z0) * (1.0 - dz) + at(i1, x1, z1) * dz;
    let c0 = c00 * (1.0 - dx) + c01 * dx;
    let c1 = c10 * (1.0 - dx) + c11 * dx;
    c0 * (1.0 - di) + c1 * di
}

/// Right-hand-rule `360°` strike difference in `[0, 180]`.
#[inline]
pub fn rhr_strike_diff_deg(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

/// Exact 3×3 symmetric Jacobi eigensolver returning `(principal_eigenvector, [e0 >= e1 >= e2])`.
fn jacobi_sym_3x3(
    mut a00: f64,
    mut a01: f64,
    mut a02: f64,
    mut a11: f64,
    mut a12: f64,
    mut a22: f64,
) -> ([f64; 3], [f64; 3]) {
    let trace = a00 + a11 + a22;
    if trace <= 1e-18 {
        return ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
    }
    let tiny = 1e-15 * trace;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..32 {
        let (aa01, aa02, aa12) = (a01.abs(), a02.abs(), a12.abs());
        if aa01 + aa02 + aa12 <= tiny {
            break;
        }
        if aa01 >= aa02 && aa01 >= aa12 {
            let u = a11 - a00;
            let tt = if aa01 < 1e-14 * u.abs() {
                a01 / u
            } else {
                let r = 0.5 * u / a01;
                if r >= 0.0 {
                    1.0 / (r + (1.0 + r * r).sqrt())
                } else {
                    1.0 / (r - (1.0 + r * r).sqrt())
                }
            };
            let c = 1.0 / (1.0 + tt * tt).sqrt();
            let s = tt * c;
            let tau = s / (1.0 + c);
            let h = tt * a01;
            a00 -= h;
            a11 += h;
            a01 = 0.0;
            let (p, q) = (a02, a12);
            a02 = p - s * (q + p * tau);
            a12 = q + s * (p - q * tau);
            for k in 0..3 {
                let (vp, vq) = (v[0][k], v[1][k]);
                v[0][k] = vp - s * (vq + vp * tau);
                v[1][k] = vq + s * (vp - vq * tau);
            }
        } else if aa02 >= aa01 && aa02 >= aa12 {
            let u = a22 - a00;
            let tt = if aa02 < 1e-14 * u.abs() {
                a02 / u
            } else {
                let r = 0.5 * u / a02;
                if r >= 0.0 {
                    1.0 / (r + (1.0 + r * r).sqrt())
                } else {
                    1.0 / (r - (1.0 + r * r).sqrt())
                }
            };
            let c = 1.0 / (1.0 + tt * tt).sqrt();
            let s = tt * c;
            let tau = s / (1.0 + c);
            let h = tt * a02;
            a00 -= h;
            a22 += h;
            a02 = 0.0;
            let (p, q) = (a01, a12);
            a01 = p - s * (q + p * tau);
            a12 = q + s * (p - q * tau);
            for k in 0..3 {
                let (vp, vq) = (v[0][k], v[2][k]);
                v[0][k] = vp - s * (vq + vp * tau);
                v[2][k] = vq + s * (vp - vq * tau);
            }
        } else {
            let u = a22 - a11;
            let tt = if aa12 < 1e-14 * u.abs() {
                a12 / u
            } else {
                let r = 0.5 * u / a12;
                if r >= 0.0 {
                    1.0 / (r + (1.0 + r * r).sqrt())
                } else {
                    1.0 / (r - (1.0 + r * r).sqrt())
                }
            };
            let c = 1.0 / (1.0 + tt * tt).sqrt();
            let s = tt * c;
            let tau = s / (1.0 + c);
            let h = tt * a12;
            a11 -= h;
            a22 += h;
            a12 = 0.0;
            let (p, q) = (a01, a02);
            a01 = p - s * (q + p * tau);
            a02 = q + s * (p - q * tau);
            for k in 0..3 {
                let (vp, vq) = (v[1][k], v[2][k]);
                v[1][k] = vp - s * (vq + vp * tau);
                v[2][k] = vq + s * (vp - vq * tau);
            }
        }
    }

    let mut best_u = v[0];
    let mut best_d = a00;
    if a11 > best_d {
        best_d = a11;
        best_u = v[1];
    }
    if a22 > best_d {
        best_u = v[2];
    }
    let norm = (best_u[0] * best_u[0] + best_u[1] * best_u[1] + best_u[2] * best_u[2]).sqrt();
    if norm > 1e-18 {
        best_u = [best_u[0] / norm, best_u[1] / norm, best_u[2] / norm];
    } else {
        best_u = [0.0, 0.0, 1.0];
    }
    let mut evals = [a00.max(0.0), a11.max(0.0), a22.max(0.0)];
    evals.sort_by(|a, b| b.total_cmp(a));
    (best_u, evals)
}

// =================================================================================================
// 1. Hale (2009) Structure-Oriented Fault-Preserving Diffusion (`seis.attrib.sof_diffusion`)
// =================================================================================================

fn apply_sof_diffusion_lhs(
    x: &[f32],
    y: &mut [f32],
    dip_il: &[f32],
    dip_xl: &[f32],
    w_cell: &[f32],
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    alpha: f32,
) {
    y.copy_from_slice(x);
    if alpha <= 0.0 || n_il < 2 || n_xl < 2 || n_z < 2 {
        return;
    }
    let sil = n_xl * n_z;
    for il in 0..(n_il - 1) {
        let b0 = il * sil;
        let b1 = (il + 1) * sil;
        for xl in 0..(n_xl - 1) {
            let r00 = b0 + xl * n_z;
            let r01 = b0 + (xl + 1) * n_z;
            let r10 = b1 + xl * n_z;
            let r11 = b1 + (xl + 1) * n_z;
            for z in 0..(n_z - 1) {
                let c = r00 + z;
                let w = w_cell[c];
                if w <= 1e-6 {
                    continue;
                }
                let x000 = x[r00 + z];
                let x001 = x[r00 + z + 1];
                let x010 = x[r01 + z];
                let x011 = x[r01 + z + 1];
                let x100 = x[r10 + z];
                let x101 = x[r10 + z + 1];
                let x110 = x[r11 + z];
                let x111 = x[r11 + z + 1];

                let gi = 0.25 * ((x100 + x101 + x110 + x111) - (x000 + x001 + x010 + x011));
                let gx = 0.25 * ((x010 + x011 + x110 + x111) - (x000 + x001 + x100 + x101));
                let gz = 0.25 * ((x001 + x011 + x101 + x111) - (x000 + x010 + x100 + x110));

                let p = dip_il[c];
                let q = dip_xl[c];
                let inv_n = 1.0 / (p * p + q * q + 1.0).sqrt();
                let (ui, ux, uz) = (-p * inv_n, -q * inv_n, inv_n);

                let g_dot_u = gi * ui + gx * ux + gz * uz;
                let sc = alpha * w;
                let q25_i = 0.25 * sc * (gi - g_dot_u * ui);
                let q25_x = 0.25 * sc * (gx - g_dot_u * ux);
                let q25_z = 0.25 * sc * (gz - g_dot_u * uz);

                y[r00 + z] += -q25_i - q25_x - q25_z;
                y[r00 + z + 1] += -q25_i - q25_x + q25_z;
                y[r01 + z] += -q25_i + q25_x - q25_z;
                y[r01 + z + 1] += -q25_i + q25_x + q25_z;
                y[r10 + z] += q25_i - q25_x - q25_z;
                y[r10 + z + 1] += q25_i - q25_x + q25_z;
                y[r11 + z] += q25_i + q25_x - q25_z;
                y[r11 + z + 1] += q25_i + q25_x + q25_z;
            }
        }
    }
}

/// Direct Rust CPU Hale (2009) Structure-Oriented Fault-Preserving Diffusion on a brick.
pub fn compute_sof_diffusion_brick(
    seismic: &VolumeBrick,
    fault_likelihood: Option<&VolumeBrick>,
    sigma: f32,
    ep_power: f32,
    cg_iters: usize,
) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }
    let sig = sigma.clamp(0.25, 10.0);
    let ep_p = ep_power.clamp(0.5, 8.0);
    let iters = cg_iters.clamp(2, 60);
    let alpha = sig * sig;

    let dip_set = compute_structure_tensor_dip(
        seismic,
        &DipConfig {
            smooth_xy: 3,
            smooth_z: 5,
            max_dip: 3.5,
        },
    );
    let mut dip_il = dip_set.dip_il.data;
    let mut dip_xl = dip_set.dip_xl.data;
    let mut vox_w = vec![0.0f32; n_vox];
    let mut u = vec![0.0f32; n_vox];
    let fl_data = fault_likelihood
        .filter(|b| b.layout.n_il == n_il && b.layout.n_xl == n_xl && b.layout.n_z == n_z)
        .map(|b| b.data.as_slice());

    let mut sq_sum = 0.0f64;
    for i in 0..n_vox {
        let v = finite_or_zero(seismic.data[i]);
        u[i] = v;
        sq_sum += (v as f64) * (v as f64);
    }
    let rms2 = ((sq_sum / n_vox.max(1) as f64) as f32).max(1e-12);
    let sil = n_xl * n_z;

    for il in 0..n_il {
        let base = il * sil;
        for xl in 0..n_xl {
            let off = base + xl * n_z;
            for z in 0..n_z {
                let z0 = z.saturating_sub(2);
                let z1 = (z + 2).min(n_z - 1);
                let mut e_loc = 0.0f32;
                for zz in z0..=z1 {
                    let vv = u[off + zz];
                    e_loc += vv * vv;
                }
                e_loc /= (z1 - z0 + 1) as f32;
                let energy_norm = e_loc / (e_loc + rms2);
                let idx = off + z;
                let ep = finite_or_zero(dip_set.coherence.data[idx]).clamp(0.0, 1.0);
                let fault_proxy = energy_norm * (1.0 - ep);
                let mut w = (1.0 - fault_proxy).clamp(0.0, 1.0).powf(ep_p);
                if let Some(fl) = fl_data {
                    let f = finite_or_zero(fl[idx]).clamp(0.0, 1.0);
                    w *= (1.0 - f) * (1.0 - f);
                }
                vox_w[idx] = w;
            }
        }
    }

    let mut w_cell = vec![0.0f32; n_vox];
    if n_il > 1 && n_xl > 1 && n_z > 1 {
        let di_src = dip_il.clone();
        let dx_src = dip_xl.clone();
        let has_fl = fl_data.is_some();
        for il in 0..(n_il - 1) {
            let b0 = il * sil;
            let b1 = (il + 1) * sil;
            for xl in 0..(n_xl - 1) {
                let r00 = b0 + xl * n_z;
                let r01 = b0 + (xl + 1) * n_z;
                let r10 = b1 + xl * n_z;
                let r11 = b1 + (xl + 1) * n_z;
                for z in 0..(n_z - 1) {
                    let w_out = if has_fl {
                        vox_w[r00 + z]
                            .min(vox_w[r00 + z + 1])
                            .min(vox_w[r01 + z])
                            .min(vox_w[r01 + z + 1])
                            .min(vox_w[r10 + z])
                            .min(vox_w[r10 + z + 1])
                            .min(vox_w[r11 + z])
                            .min(vox_w[r11 + z + 1])
                    } else {
                        0.125
                            * (vox_w[r00 + z]
                                + vox_w[r00 + z + 1]
                                + vox_w[r01 + z]
                                + vox_w[r01 + z + 1]
                                + vox_w[r10 + z]
                                + vox_w[r10 + z + 1]
                                + vox_w[r11 + z]
                                + vox_w[r11 + z + 1])
                    };
                    w_cell[r00 + z] = w_out;
                    dip_il[r00 + z] = 0.25
                        * (di_src[r00 + z]
                            + di_src[r10 + z]
                            + di_src[r01 + z]
                            + di_src[r11 + z]);
                    dip_xl[r00 + z] = 0.25
                        * (dx_src[r00 + z]
                            + dx_src[r10 + z]
                            + dx_src[r01 + z]
                            + dx_src[r11 + z]);
                }
            }
        }
    }

    let mut ap = vec![0.0f32; n_vox];
    apply_sof_diffusion_lhs(&u, &mut ap, &dip_il, &dip_xl, &w_cell, n_il, n_xl, n_z, alpha);
    let mut r = vec![0.0f32; n_vox];
    let mut p = vec![0.0f32; n_vox];
    let mut rr = 0.0f64;
    let mut ff = 0.0f64;
    for i in 0..n_vox {
        let ri = u[i] - ap[i];
        r[i] = ri;
        p[i] = ri;
        rr += (ri as f64) * (ri as f64);
        ff += (u[i] as f64) * (u[i] as f64);
    }
    let tol2 = (ff * 1e-8).max(1e-18);

    for _ in 0..iters {
        if rr <= tol2 {
            break;
        }
        apply_sof_diffusion_lhs(&p, &mut ap, &dip_il, &dip_xl, &w_cell, n_il, n_xl, n_z, alpha);
        let pap: f64 = p
            .iter()
            .zip(ap.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        if pap <= 1e-24 {
            break;
        }
        let step = (rr / pap) as f32;
        let mut rr_new = 0.0f64;
        for i in 0..n_vox {
            u[i] += step * p[i];
            let rn = r[i] - step * ap[i];
            r[i] = rn;
            rr_new += (rn as f64) * (rn as f64);
        }
        if rr_new <= tol2 {
            break;
        }
        let beta = (rr_new / rr) as f32;
        for i in 0..n_vox {
            p[i] = r[i] + beta * p[i];
        }
        rr = rr_new;
    }

    for v in &mut u {
        *v = finite_or_zero(*v);
    }
    VolumeBrick::from_vec(n_il, n_xl, n_z, u)
}

pub struct SofDiffusionKernel {
    descriptor: OperatorDescriptor,
}

impl SofDiffusionKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.sof_diffusion"),
                version: 1,
                name: "Structure-Oriented Diffusion (Hale 2009)".into(),
                category: OperatorCategory::Conditioning,
                description: "Hale (2009) fault-preserving anisotropic structure-oriented diffusion (I + α ∇ᵀ D ∇) u = f strictly along dipping reflectors.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("seismic", "Seismic"),
                    PortSpec::volume("fault_likelihood", "Fault Likelihood (Optional)").optional_port(),
                ],
                outputs: vec![PortSpec::volume_styled(
                    "conditioned",
                    "SOF Diffused",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicRwb,
                    true,
                )],
                params: vec![
                    ParamSpec::float("sigma", "Lateral Smooth σ", 2.0, 0.5, 8.0),
                    ParamSpec::float("ep_power", "Edge Lock Power", 4.0, 0.5, 8.0),
                    ParamSpec::int("cg_iters", "CG Iterations", 15, 3, 50),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 8,
                },
                display: DisplayHints::default(),
                aliases: vec!["sof_diffusion".into(), "hale_sof".into()],
                doc: None,
            },
        }
    }
}

impl Default for SofDiffusionKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for SofDiffusionKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct SofDiffusionPrepared {
    sigma: f32,
    ep_power: f32,
    cg_iters: usize,
}

impl BrickKernel for SofDiffusionKernel {
    type Prepared = SofDiffusionPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 6,
            xl_pad: 6,
            z_pad: 8,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok(SofDiffusionPrepared {
            sigma: p.get_f32("sigma", 2.0).clamp(0.25, 10.0),
            ep_power: p.get_f32("ep_power", 4.0).clamp(0.5, 8.0),
            cg_iters: p.get_usize("cg_iters", 15).clamp(2, 60),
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
        let seis = brick_from_view(inputs[0]);
        let fl = inputs.get(1).map(|v| brick_from_view(*v));
        let out = compute_sof_diffusion_brick(&seis, fl.as_ref(), prep.sigma, prep.ep_power, prep.cg_iters);
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&out.data);
        Ok(())
    }
}

// =================================================================================================
// 2. Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood
// =================================================================================================

fn smooth_lateral_2pass(buf: &mut [f32], n_il: usize, n_xl: usize, n_z: usize, sigma_xy: f32) {
    if sigma_xy <= 0.1 || (n_il <= 1 && n_xl <= 1) {
        return;
    }
    // Exact Hale two-sided exponential parameter matching `make_exponential_coefs` in `rgt_math.mojo`
    let s = sigma_xy as f64;
    let ss = s * s;
    let a = ((1.0 + ss - (1.0 + 2.0 * ss).sqrt()) / ss).clamp(0.0, 0.999) as f32;
    let oma = 1.0 - a;
    let sil = n_xl * n_z;

    // Crossline forward + backward exponential pass
    if n_xl > 1 {
        buf.par_chunks_mut(sil).for_each(|slab| {
            let mut tmp = vec![0.0f32; sil];
            for z in 0..n_z {
                let mut y = slab[z];
                tmp[z] = y;
                for xl in 1..n_xl {
                    y = oma * slab[xl * n_z + z] + a * y;
                    tmp[xl * n_z + z] = y;
                }
                let mut yb = tmp[(n_xl - 1) * n_z + z];
                slab[(n_xl - 1) * n_z + z] = yb;
                for xl in (0..(n_xl - 1)).rev() {
                    yb = oma * tmp[xl * n_z + z] + a * yb;
                    slab[xl * n_z + z] = yb;
                }
            }
        });
    }
    // Inline forward + backward exponential pass
    if n_il > 1 {
        let mut tmp = vec![0.0f32; buf.len()];
        for xl in 0..n_xl {
            for z in 0..n_z {
                let off = xl * n_z + z;
                let mut y = buf[off];
                tmp[off] = y;
                for il in 1..n_il {
                    y = oma * buf[il * sil + off] + a * y;
                    tmp[il * sil + off] = y;
                }
                let mut yb = tmp[(n_il - 1) * sil + off];
                buf[(n_il - 1) * sil + off] = yb;
                for il in (0..(n_il - 1)).rev() {
                    yb = oma * tmp[il * sil + off] + a * yb;
                    buf[il * sil + off] = yb;
                }
            }
        }
    }
}

fn one_sided_vertical_2pass(src: &[f32], n_il: usize, n_xl: usize, n_z: usize, a: f32, causal: bool) -> Vec<f32> {
    let oma = 1.0 - a;
    let mut dst = vec![0.0f32; src.len()];
    dst.par_chunks_mut(n_z)
        .zip(src.par_chunks(n_z))
        .for_each(|(d_tr, s_tr)| {
            let mut buf = vec![0.0f32; n_z];
            if causal {
                let mut y = s_tr[0];
                buf[0] = y;
                for z in 1..n_z {
                    y = oma * s_tr[z] + a * y;
                    buf[z] = y;
                }
                // Strictly z' <= z - 1 (zero leakage from z or below!)
                let mut y2 = buf[0];
                d_tr[0] = y2;
                for z in 1..n_z {
                    d_tr[z] = y2;
                    y2 = oma * buf[z] + a * y2;
                }
            } else {
                let mut y = s_tr[n_z - 1];
                buf[n_z - 1] = y;
                for z in (0..(n_z - 1)).rev() {
                    y = oma * s_tr[z] + a * y;
                    buf[z] = y;
                }
                // Strictly z' >= z + 1 (zero leakage from z or above!)
                let mut y2 = buf[n_z - 1];
                d_tr[n_z - 1] = y2;
                for z in (0..(n_z - 1)).rev() {
                    d_tr[z] = y2;
                    y2 = oma * buf[z] + a * y2;
                }
            }
        });
    let _ = (n_il, n_xl);
    dst
}

/// Output triplet from Wu & Hale (2015) asymmetric unconformity likelihood computation.
#[derive(Debug, Clone)]
pub struct UnconformityLikelihoodSet {
    pub likelihood: VolumeBrick,
    pub thinned: VolumeBrick,
    pub discordance_deg: VolumeBrick,
}

/// Direct Rust CPU Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood
/// with explicit physical spacing `[d_il_m, d_xl_m, dz_m]`.
pub fn compute_unconformity_likelihood_brick_with_spacing(
    seismic: &VolumeBrick,
    spacing: [f32; 3],
    sigma_xy: f32,
    sigma_z: f32,
    sat_angle_deg: f32,
    power: f32,
) -> UnconformityLikelihoodSet {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 || n_z < 6 {
        return UnconformityLikelihoodSet {
            likelihood: VolumeBrick::zeros(n_il, n_xl, n_z),
            thinned: VolumeBrick::zeros(n_il, n_xl, n_z),
            discordance_deg: VolumeBrick::zeros(n_il, n_xl, n_z),
        };
    }

    let d_il_m = if spacing[0] > 0.1 { spacing[0] as f64 } else { 25.0 };
    let d_xl_m = if spacing[1] > 0.1 { spacing[1] as f64 } else { 25.0 };
    let dz_m = if spacing[2] > 0.05 { spacing[2] as f64 } else { 4.0 };
    let scale_il = dz_m / d_il_m;
    let scale_xl = dz_m / d_xl_m;

    let sxy = sigma_xy.clamp(0.5, 12.0);
    let sz = sigma_z.clamp(1.5, 24.0);
    let sat_deg = sat_angle_deg.clamp(4.0, 60.0);
    let pwr = power.clamp(0.5, 4.0);
    let sil = n_xl * n_z;

    // Step 0: Global live RMS & per-trace mute-guarded bounds [first_live + guard, last_live - guard]
    let mut live_sq_sum = 0.0f64;
    let mut live_cnt = 0usize;
    for &raw_v in &seismic.data {
        let v = finite_or_zero(raw_v);
        if v.abs() > 1e-12 {
            live_sq_sum += (v as f64) * (v as f64);
            live_cnt += 1;
        }
    }
    let global_live_rms = if live_cnt > 0 {
        (live_sq_sum / live_cnt as f64).sqrt() as f32
    } else {
        0.0
    };
    let live_thresh = 0.02 * global_live_rms;
    let guard = ((sz * 1.2) as usize).max(4);
    let has_live_vol = global_live_rms > 1e-12;
    let n_trc = n_il * n_xl;
    let mut trace_z_bounds = vec![(n_z, 0usize); n_trc];
    if has_live_vol {
        trace_z_bounds
            .par_chunks_mut(n_xl)
            .enumerate()
            .for_each(|(il, row)| {
                for (xl, slot) in row.iter_mut().enumerate() {
                    let mut first_live = n_z;
                    let mut last_live = 0usize;
                    let mut has_live = false;
                    for z in 0..n_z {
                        let v = finite_or_zero(seismic.get(il, xl, z)).abs();
                        if v > live_thresh {
                            if !has_live {
                                first_live = z;
                                has_live = true;
                            }
                            last_live = z;
                        }
                    }
                    if has_live {
                        let lo = (first_live + guard).max(3);
                        if let Some(hi_incl) = last_live.checked_sub(guard) {
                            let hi = hi_incl.min(n_z.saturating_sub(4));
                            if lo <= hi {
                                *slot = (lo, hi + 1);
                            }
                        }
                    }
                }
            });
    }

    let mut s_ii = vec![0.0f32; n_vox];
    let mut s_xx = vec![0.0f32; n_vox];
    let mut s_zz = vec![0.0f32; n_vox];
    let mut s_ix = vec![0.0f32; n_vox];
    let mut s_iz = vec![0.0f32; n_vox];
    let mut s_xz = vec![0.0f32; n_vox];

    for il in 0..n_il {
        let im = il.saturating_sub(1);
        let ip = (il + 1).min(n_il - 1);
        let di_inv = if ip > im { 0.5 } else { 1.0 };
        for xl in 0..n_xl {
            let xm = xl.saturating_sub(1);
            let xp = (xl + 1).min(n_xl - 1);
            let dx_inv = if xp > xm { 0.5 } else { 1.0 };
            let off = il * sil + xl * n_z;
            for z in 0..n_z {
                let zm = z.saturating_sub(1);
                let zp = (z + 1).min(n_z - 1);
                let dz_inv = if zp > zm { 0.5 } else { 1.0 };
                let gi = (finite_or_zero(seismic.get(ip, xl, z))
                    - finite_or_zero(seismic.get(im, xl, z)))
                    * di_inv;
                let gx = (finite_or_zero(seismic.get(il, xp, z))
                    - finite_or_zero(seismic.get(il, xm, z)))
                    * dx_inv;
                let gz = (finite_or_zero(seismic.get(il, xl, zp))
                    - finite_or_zero(seismic.get(il, xl, zm)))
                    * dz_inv;
                let idx = off + z;
                s_ii[idx] = gi * gi;
                s_xx[idx] = gx * gx;
                s_zz[idx] = gz * gz;
                s_ix[idx] = gi * gx;
                s_iz[idx] = gi * gz;
                s_xz[idx] = gx * gz;
            }
        }
    }

    // Global mean live gradient energy -> energy floor gating both T^- and T^+
    let mut grad_e_sum = 0.0f64;
    let mut grad_e_cnt = 0usize;
    for idx in 0..n_vox {
        let ge = s_ii[idx] as f64 + s_xx[idx] as f64 + s_zz[idx] as f64;
        if ge > 1e-12 {
            grad_e_sum += ge;
            grad_e_cnt += 1;
        }
    }
    let global_mean_grad_energy = if grad_e_cnt > 0 {
        grad_e_sum / grad_e_cnt as f64
    } else {
        0.0
    };
    let energy_floor = (0.004 * global_mean_grad_energy).max(1e-12);

    for buf in [&mut s_ii, &mut s_xx, &mut s_zz, &mut s_ix, &mut s_iz, &mut s_xz] {
        smooth_lateral_2pass(buf, n_il, n_xl, n_z, sxy);
    }

    let a_decay = (-1.0f64 / (sz as f64 * 0.6)).exp() as f32;
    let a_ii = one_sided_vertical_2pass(&s_ii, n_il, n_xl, n_z, a_decay, true);
    let a_xx = one_sided_vertical_2pass(&s_xx, n_il, n_xl, n_z, a_decay, true);
    let a_zz = one_sided_vertical_2pass(&s_zz, n_il, n_xl, n_z, a_decay, true);
    let a_ix = one_sided_vertical_2pass(&s_ix, n_il, n_xl, n_z, a_decay, true);
    let a_iz = one_sided_vertical_2pass(&s_iz, n_il, n_xl, n_z, a_decay, true);
    let a_xz = one_sided_vertical_2pass(&s_xz, n_il, n_xl, n_z, a_decay, true);

    let b_ii = one_sided_vertical_2pass(&s_ii, n_il, n_xl, n_z, a_decay, false);
    let b_xx = one_sided_vertical_2pass(&s_xx, n_il, n_xl, n_z, a_decay, false);
    let b_zz = one_sided_vertical_2pass(&s_zz, n_il, n_xl, n_z, a_decay, false);
    let b_ix = one_sided_vertical_2pass(&s_ix, n_il, n_xl, n_z, a_decay, false);
    let b_iz = one_sided_vertical_2pass(&s_iz, n_il, n_xl, n_z, a_decay, false);
    let b_xz = one_sided_vertical_2pass(&s_xz, n_il, n_xl, n_z, a_decay, false);

    let sin_sat = (sat_deg as f64).to_radians().sin().max(0.05);
    let mut ul = vec![0.0f32; n_vox];
    let mut ang = vec![0.0f32; n_vox];

    ul.par_chunks_mut(sil)
        .zip(ang.par_chunks_mut(sil))
        .enumerate()
        .for_each(|(il, (ul_slab, ang_slab))| {
            let base = il * sil;
            let tr_row = il * n_xl;
            for xl in 0..n_xl {
                let xoff = xl * n_z;
                let (z_lo, z_hi_excl) = trace_z_bounds[tr_row + xl];
                for z in z_lo..z_hi_excl {
                    let idx = base + xoff + z;
                    let (ua, ea) = jacobi_sym_3x3(
                        a_ii[idx] as f64,
                        a_ix[idx] as f64,
                        a_iz[idx] as f64,
                        a_xx[idx] as f64,
                        a_xz[idx] as f64,
                        a_zz[idx] as f64,
                    );
                    let epa = if ea[0] > 1e-12 {
                        ((ea[0] - ea[1]) / (ea[0] + 1e-12)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if ua[2].abs() < 0.15 || ea[0] < energy_floor || epa <= 0.05 {
                        continue;
                    }
                    let (ub, eb) = jacobi_sym_3x3(
                        b_ii[idx] as f64,
                        b_ix[idx] as f64,
                        b_iz[idx] as f64,
                        b_xx[idx] as f64,
                        b_xz[idx] as f64,
                        b_zz[idx] as f64,
                    );
                    let epb = if eb[0] > 1e-12 {
                        ((eb[0] - eb[1]) / (eb[0] + 1e-12)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if ub[2].abs() < 0.15 || eb[0] < energy_floor || epb <= 0.05 {
                        continue;
                    }

                    let pa_i = -ua[0] / ua[2];
                    let pa_x = -ua[1] / ua[2];
                    let ax = pa_i * scale_il;
                    let ay = pa_x * scale_xl;
                    let al = (ax * ax + ay * ay + 1.0).sqrt();
                    let na = [ax / al, ay / al, -1.0 / al];

                    let pb_i = -ub[0] / ub[2];
                    let pb_x = -ub[1] / ub[2];
                    let bx = pb_i * scale_il;
                    let by = pb_x * scale_xl;
                    let bl = (bx * bx + by * by + 1.0).sqrt();
                    let nb = [bx / bl, by / bl, -1.0 / bl];

                    let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
                        .abs()
                        .clamp(0.0, 1.0);
                    let th_deg = dot.acos().to_degrees();
                    let sin_th = (1.0 - dot * dot).max(0.0).sqrt();
                    let norm_ang = (sin_th / sin_sat).clamp(0.0, 1.0);
                    let ul_v = (norm_ang as f32).powf(pwr) * (epa * epb).sqrt() as f32;
                    ul_slab[xoff + z] = ul_v.clamp(0.0, 1.0);
                    ang_slab[xoff + z] = (th_deg as f32).clamp(0.0, 90.0);
                }
            }
        });

    let mut thinned = vec![0.0f32; n_vox];
    for il in 0..n_il {
        for xl in 0..n_xl {
            let off = il * sil + xl * n_z;
            for z in 3..n_z.saturating_sub(3) {
                let v = ul[off + z];
                if v > 1e-4 && v >= ul[off + z - 1] && v > ul[off + z + 1] {
                    thinned[off + z] = v;
                }
            }
        }
    }

    UnconformityLikelihoodSet {
        likelihood: VolumeBrick::from_vec(n_il, n_xl, n_z, ul),
        thinned: VolumeBrick::from_vec(n_il, n_xl, n_z, thinned),
        discordance_deg: VolumeBrick::from_vec(n_il, n_xl, n_z, ang),
    }
}

/// Direct Rust CPU Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood.
pub fn compute_unconformity_likelihood_brick(
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    sigma_xy: f32,
    sigma_z: f32,
    sat_angle_deg: f32,
    power: f32,
) -> UnconformityLikelihoodSet {
    compute_unconformity_likelihood_brick_with_spacing(
        seismic,
        survey.physical_spacing_m(),
        sigma_xy,
        sigma_z,
        sat_angle_deg,
        power,
    )
}

pub struct UnconformityLikelihoodKernel {
    descriptor: OperatorDescriptor,
}

impl UnconformityLikelihoodKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.unconformity_likelihood"),
                version: 1,
                name: "Unconformity Likelihood (Wu & Hale 2015)".into(),
                category: OperatorCategory::Structural,
                description: "Wu & Hale (2015) asymmetric one-sided structure tensor unconformity likelihood, vertically thinned ridge, and physical dip discordance angle.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled(
                        "unconformity_likelihood",
                        "Unconformity Likelihood",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "unconformity_thinned",
                        "Unconformity Thinned",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "discordance_deg",
                        "Dip Discordance (°)",
                        VolumeRole::Attribute,
                        ColormapPreset::Viridis,
                        false,
                    ),
                ],
                params: vec![
                    ParamSpec::float("sigma_xy", "Lateral Smooth σ_xy", 3.0, 1.0, 10.0),
                    ParamSpec::float("sigma_z", "One-Sided Vertical σ_z", 6.0, 2.0, 18.0),
                    ParamSpec::float("sat_angle_deg", "Saturation Angle (°)", 20.0, 5.0, 45.0),
                    ParamSpec::float("power", "Sharpness Power", 1.5, 0.5, 4.0),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 12,
                },
                display: DisplayHints::default(),
                aliases: vec!["unconformity_likelihood".into(), "ul".into()],
                doc: None,
            },
        }
    }
}

impl Default for UnconformityLikelihoodKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for UnconformityLikelihoodKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct UnconformityLikelihoodPrepared {
    sigma_xy: f32,
    sigma_z: f32,
    sat_angle_deg: f32,
    power: f32,
}

impl BrickKernel for UnconformityLikelihoodKernel {
    type Prepared = UnconformityLikelihoodPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 6,
            xl_pad: 6,
            z_pad: 12,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok(UnconformityLikelihoodPrepared {
            sigma_xy: p.get_f32("sigma_xy", 3.0).clamp(0.5, 12.0),
            sigma_z: p.get_f32("sigma_z", 6.0).clamp(1.5, 24.0),
            sat_angle_deg: p.get_f32("sat_angle_deg", 20.0).clamp(4.0, 60.0),
            power: p.get_f32("power", 1.5).clamp(0.5, 4.0),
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
        let seis = brick_from_view(inputs[0]);
        let res = compute_unconformity_likelihood_brick_with_spacing(
            &seis,
            ctx.spacing,
            prep.sigma_xy,
            prep.sigma_z,
            prep.sat_angle_deg,
            prep.power,
        );
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&res.likelihood.data);
        if outputs.len() > 1 {
            outputs[1].data.copy_from_slice(&res.thinned.data);
        }
        if outputs.len() > 2 {
            outputs[2].data.copy_from_slice(&res.discordance_deg.data);
        }
        Ok(())
    }
}

// =================================================================================================
// 3. Wu & Fomel (2018) Optimal Surface Voting (`seis.attrib.fault_osv`)
// =================================================================================================

#[derive(Debug, Clone)]
pub struct FaultOsvResult {
    pub score: VolumeBrick,
    pub strike_deg: VolumeBrick,
    pub dip_deg: VolumeBrick,
}

/// Direct Rust CPU Wu & Fomel (2018) Optimal Surface Voting (360° RHR orientation-separated)
/// with explicit physical voxel spacing `[d_il_m, d_xl_m, dz_m]` for anisotropy-aware dip radius.
#[allow(clippy::too_many_arguments)]
pub fn compute_fault_osv_brick_with_spacing(
    fl: &VolumeBrick,
    strike_deg: &VolumeBrick,
    dip_deg: &VolumeBrick,
    spacing: [f32; 3],
    patch_radius: usize,
    normal_radius: usize,
    seed_min: f32,
    seed_spacing: usize,
    do_thin: bool,
) -> FaultOsvResult {
    let (n_il, n_xl, n_z) = (fl.layout.n_il, fl.layout.n_xl, fl.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 {
        return FaultOsvResult {
            score: VolumeBrick::zeros(n_il, n_xl, n_z),
            strike_deg: strike_deg.clone(),
            dip_deg: dip_deg.clone(),
        };
    }
    let r_sd = patch_radius.clamp(3, 12);
    let dil_f = finite_or_zero(spacing[0]);
    let dxl_f = finite_or_zero(spacing[1]);
    let dz_safe = finite_or_zero(spacing[2]).max(0.5);
    let aniso = (0.5 * (dil_f + dxl_f) / dz_safe).clamp(1.0, 3.5);
    let r_dip = ((r_sd as f32 * aniso + 0.5) as usize).clamp(r_sd, 16);
    let r_n = normal_radius.clamp(1, 5);
    let s_min = seed_min.clamp(0.02, 0.85);
    let s_step = seed_spacing.clamp(1, 8);
    let ns = 2 * r_sd + 1;
    let nd = 2 * r_dip + 1;
    let nn = 2 * r_n + 1;
    let patch_cells = ns * nd;
    let sil = n_xl * n_z;

    let mut seeds: Vec<(usize, usize, usize, f32)> = Vec::new();
    let mut bi = 1;
    while bi < n_il.saturating_sub(1) {
        let bi_end = (bi + s_step).min(n_il - 1);
        let mut bx = 1;
        while bx < n_xl.saturating_sub(1) {
            let bx_end = (bx + s_step).min(n_xl - 1);
            let mut bz = 2;
            while bz < n_z.saturating_sub(2) {
                let bz_end = (bz + s_step).min(n_z - 2);
                let mut best_v = s_min;
                let mut best = None;
                for ii in bi..bi_end {
                    for xx in bx..bx_end {
                        for zz in bz..bz_end {
                            let fv = finite_or_zero(fl.get(ii, xx, zz));
                            if fv > best_v {
                                best_v = fv;
                                best = Some((ii, xx, zz, fv));
                            }
                        }
                    }
                }
                if let Some(s) = best {
                    seeds.push(s);
                }
                bz += s_step;
            }
            bx += s_step;
        }
        bi += s_step;
    }

    if seeds.is_empty() {
        return FaultOsvResult {
            score: VolumeBrick::zeros(n_il, n_xl, n_z),
            strike_deg: strike_deg.clone(),
            dip_deg: dip_deg.clone(),
        };
    }

    seeds.sort_by(|a, b| b.3.total_cmp(&a.3));
    seeds.truncate(4096);

    // Parallel optimal surface extraction per seed (race-free, continuous coords for trilinear splat)
    let per_seed_votes: Vec<(f32, f32, f32, Vec<(f32, f32, f32, f32)>)> = seeds
        .par_iter()
        .map(|&(i0, x0, z0, _)| {
            let phi_deg = finite_or_zero(strike_deg.get(i0, x0, z0));
            let theta_deg = finite_or_zero(dip_deg.get(i0, x0, z0)).clamp(15.0, 90.0);
            let phi = phi_deg.to_radians();
            let theta = theta_deg.to_radians();
            let (cphi, sphi) = (phi.cos(), phi.sin());
            let (cth, sth) = (theta.cos(), theta.sin());

            let us = [cphi, sphi, 0.0];
            let ud = [-sphi * cth, cphi * cth, sth];
            let un = [-sphi * sth, cphi * sth, -cth];

            let mut l_sub = vec![0.0f32; ns * nd * nn];
            for s_i in 0..ns {
                let s = s_i as f32 - r_sd as f32;
                for d_i in 0..nd {
                    let d = d_i as f32 - r_dip as f32;
                    let bi_f = i0 as f32 + s * us[0] + d * ud[0];
                    let bx_f = x0 as f32 + s * us[1] + d * ud[1];
                    let bz_f = z0 as f32 + d * ud[2];
                    let sd_off = (s_i * nd + d_i) * nn;
                    for n_i in 0..nn {
                        let nv = n_i as f32 - r_n as f32;
                        let fi = bi_f + nv * un[0];
                        let fx = bx_f + nv * un[1];
                        let fz = bz_f + nv * un[2];
                        let mut fv = sample_trilinear_3d(&fl.data, n_il, n_xl, n_z, fi, fx, fz);
                        if fv > 1e-4 {
                            let qi = (fi.round() as isize).clamp(0, n_il as isize - 1) as usize;
                            let qx = (fx.round() as isize).clamp(0, n_xl as isize - 1) as usize;
                            let qz = (fz.round() as isize).clamp(0, n_z as isize - 1) as usize;
                            let q_st = finite_or_zero(strike_deg.get(qi, qx, qz));
                            let q_dp = finite_or_zero(dip_deg.get(qi, qx, qz));
                            let d_st = rhr_strike_diff_deg(q_st, phi_deg);
                            let d_dp = (q_dp - theta_deg).abs();
                            if d_st < 60.0 && d_dp < 40.0 {
                                let cs = (d_st * 1.5).to_radians().cos().max(0.0);
                                let cd = (d_dp * 2.0).to_radians().cos().max(0.0);
                                fv *= cs * cs * cd * cd;
                            } else {
                                fv = 0.0;
                            }
                        }
                        let tie = 1e-4 * (1.0 - nv.abs() / (r_n as f32 + 1.0));
                        l_sub[sd_off + n_i] = fv + tie;
                    }
                }
            }

            // Separable 2D optimal-surface accumulation along `d` then `s`
            let mut e1 = vec![0.0f32; ns * nd * nn];
            let mut fwd = vec![0.0f32; nd * nn];
            let mut bwd = vec![0.0f32; nd * nn];
            for s_i in 0..ns {
                let s_off = s_i * nd * nn;
                fwd[..nn].copy_from_slice(&l_sub[s_off..s_off + nn]);
                for d_i in 1..nd {
                    for n_i in 0..nn {
                        let p = (d_i - 1) * nn;
                        let mut best = fwd[p + n_i];
                        if n_i > 0 {
                            best = best.max(fwd[p + n_i - 1]);
                        }
                        if n_i + 1 < nn {
                            best = best.max(fwd[p + n_i + 1]);
                        }
                        fwd[d_i * nn + n_i] = l_sub[s_off + d_i * nn + n_i] + best;
                    }
                }
                let ld = (nd - 1) * nn;
                bwd[ld..ld + nn].copy_from_slice(&l_sub[s_off + ld..s_off + ld + nn]);
                for d_i in (0..(nd - 1)).rev() {
                    for n_i in 0..nn {
                        let nxt = (d_i + 1) * nn;
                        let mut best = bwd[nxt + n_i];
                        if n_i > 0 {
                            best = best.max(bwd[nxt + n_i - 1]);
                        }
                        if n_i + 1 < nn {
                            best = best.max(bwd[nxt + n_i + 1]);
                        }
                        bwd[d_i * nn + n_i] = l_sub[s_off + d_i * nn + n_i] + best;
                    }
                }
                for c in 0..(nd * nn) {
                    e1[s_off + c] = fwd[c] + bwd[c] - l_sub[s_off + c];
                }
            }

            let mut e2 = vec![0.0f32; ns * nd * nn];
            let mut sfwd = vec![0.0f32; ns * nn];
            let mut sbwd = vec![0.0f32; ns * nn];
            for d_i in 0..nd {
                for n_i in 0..nn {
                    sfwd[n_i] = e1[d_i * nn + n_i];
                }
                for s_i in 1..ns {
                    for n_i in 0..nn {
                        let p = (s_i - 1) * nn;
                        let mut best = sfwd[p + n_i];
                        if n_i > 0 {
                            best = best.max(sfwd[p + n_i - 1]);
                        }
                        if n_i + 1 < nn {
                            best = best.max(sfwd[p + n_i + 1]);
                        }
                        sfwd[s_i * nn + n_i] = e1[(s_i * nd + d_i) * nn + n_i] + best;
                    }
                }
                let ls = (ns - 1) * nn;
                for n_i in 0..nn {
                    sbwd[ls + n_i] = e1[((ns - 1) * nd + d_i) * nn + n_i];
                }
                for s_i in (0..(ns - 1)).rev() {
                    for n_i in 0..nn {
                        let nxt = (s_i + 1) * nn;
                        let mut best = sbwd[nxt + n_i];
                        if n_i > 0 {
                            best = best.max(sbwd[nxt + n_i - 1]);
                        }
                        if n_i + 1 < nn {
                            best = best.max(sbwd[nxt + n_i + 1]);
                        }
                        sbwd[s_i * nn + n_i] = e1[(s_i * nd + d_i) * nn + n_i] + best;
                    }
                }
                for s_i in 0..ns {
                    let eo = (s_i * nd + d_i) * nn;
                    for n_i in 0..nn {
                        e2[eo + n_i] = sfwd[s_i * nn + n_i] + sbwd[s_i * nn + n_i] - e1[eo + n_i];
                    }
                }
            }

            let step_best = |off: usize, cur: usize| -> usize {
                let mut bn = cur;
                let mut bv = e2[off + cur];
                if cur > 0 && e2[off + cur - 1] > bv {
                    bv = e2[off + cur - 1];
                    bn = cur - 1;
                }
                if cur + 1 < nn && e2[off + cur + 1] > bv {
                    bn = cur + 1;
                }
                bn
            };

            let mut n_star = vec![r_n; patch_cells];
            let mut cur = r_n;
            for d_i in (r_dip + 1)..nd {
                cur = step_best((r_sd * nd + d_i) * nn, cur);
                n_star[r_sd * nd + d_i] = cur;
            }
            cur = r_n;
            for d_i in (0..r_dip).rev() {
                cur = step_best((r_sd * nd + d_i) * nn, cur);
                n_star[r_sd * nd + d_i] = cur;
            }
            for d_i in 0..nd {
                cur = n_star[r_sd * nd + d_i];
                for s_i in (r_sd + 1)..ns {
                    cur = step_best((s_i * nd + d_i) * nn, cur);
                    n_star[s_i * nd + d_i] = cur;
                }
                cur = n_star[r_sd * nd + d_i];
                for s_i in (0..r_sd).rev() {
                    cur = step_best((s_i * nd + d_i) * nn, cur);
                    n_star[s_i * nd + d_i] = cur;
                }
            }

            let q_sum: f32 = (0..patch_cells)
                .map(|c| (l_sub[c * nn + n_star[c]] - 1e-4).max(0.0))
                .sum();
            let q_surf = q_sum / patch_cells as f32;
            if q_surf < 0.03 {
                return (cphi, sphi, theta_deg, Vec::new());
            }

            let inv_2r_s2 = -0.5 / ((r_sd * r_sd) as f32);
            let inv_2r_d2 = -0.5 / ((r_dip * r_dip) as f32);
            let mut entries = Vec::with_capacity(patch_cells);
            for s_i in 0..ns {
                let s = s_i as f32 - r_sd as f32;
                for d_i in 0..nd {
                    let d = d_i as f32 - r_dip as f32;
                    let nv = n_star[s_i * nd + d_i] as f32 - r_n as f32;
                    let fi = i0 as f32 + s * us[0] + d * ud[0] + nv * un[0];
                    let fx = x0 as f32 + s * us[1] + d * ud[1] + nv * un[1];
                    let fz = z0 as f32 + d * ud[2] + nv * un[2];
                    if fi >= 0.0
                        && fi <= (n_il - 1) as f32
                        && fx >= 0.0
                        && fx <= (n_xl - 1) as f32
                        && fz >= 0.0
                        && fz <= (n_z - 1) as f32
                    {
                        let taper = (s * s * inv_2r_s2 + d * d * inv_2r_d2).exp();
                        entries.push((fi, fx, fz, q_surf * taper));
                    }
                }
            }
            (cphi, sphi, theta_deg, entries)
        })
        .collect();

    let mut votes = vec![0.0f32; n_vox];
    let mut cphi_acc = vec![0.0f32; n_vox];
    let mut sphi_acc = vec![0.0f32; n_vox];
    let mut dip_acc = vec![0.0f32; n_vox];
    for (cp, sp, dp, entries) in &per_seed_votes {
        for &(fi, fx, fz, w) in entries {
            let i0 = fi.floor() as usize;
            let x0 = fx.floor() as usize;
            let z0 = fz.floor() as usize;
            let i1 = (i0 + 1).min(n_il - 1);
            let x1 = (x0 + 1).min(n_xl - 1);
            let z1 = (z0 + 1).min(n_z - 1);
            let di = fi - i0 as f32;
            let dx = fx - x0 as f32;
            let dz = fz - z0 as f32;
            let omi = 1.0 - di;
            let omx = 1.0 - dx;
            let omz = 1.0 - dz;
            let corners = [
                (i0 * sil + x0 * n_z + z0, w * omi * omx * omz),
                (i0 * sil + x0 * n_z + z1, w * omi * omx * dz),
                (i0 * sil + x1 * n_z + z0, w * omi * dx * omz),
                (i0 * sil + x1 * n_z + z1, w * omi * dx * dz),
                (i1 * sil + x0 * n_z + z0, w * di * omx * omz),
                (i1 * sil + x0 * n_z + z1, w * di * omx * dz),
                (i1 * sil + x1 * n_z + z0, w * di * dx * omz),
                (i1 * sil + x1 * n_z + z1, w * di * dx * dz),
            ];
            for (vi, cw) in corners {
                votes[vi] += cw;
                cphi_acc[vi] += cw * cp;
                sphi_acc[vi] += cw * sp;
                dip_acc[vi] += cw * dp;
            }
        }
    }

    let max_v = votes.iter().copied().fold(0.0f32, f32::max);
    let inv_max = if max_v > 1e-6 { 1.0 / max_v } else { 0.0 };
    let mut out_st = strike_deg.data.clone();
    let mut out_dp = dip_deg.data.clone();
    for i in 0..n_vox {
        let v = votes[i];
        votes[i] = (v * inv_max).clamp(0.0, 1.0);
        if v > 1e-6 {
            out_st[i] = sphi_acc[i].atan2(cphi_acc[i]).to_degrees().rem_euclid(360.0);
            out_dp[i] = (dip_acc[i] / v).clamp(15.0, 90.0);
        }
    }

    let final_sc = if do_thin {
        let mut thinned = vec![0.0f32; n_vox];
        thinned
            .par_chunks_mut(sil)
            .enumerate()
            .for_each(|(il, slab)| {
                let base = il * sil;
                for xl in 0..n_xl {
                    let xoff = xl * n_z;
                    for z in 0..n_z {
                        let idx = base + xoff + z;
                        let v = votes[idx];
                        if v <= 1e-4 {
                            continue;
                        }
                        let phi = out_st[idx].to_radians();
                        let theta = out_dp[idx].to_radians();
                        let un = [-phi.sin() * theta.sin(), phi.cos() * theta.sin(), -theta.cos()];
                        let vp = sample_trilinear_3d(
                            &votes,
                            n_il,
                            n_xl,
                            n_z,
                            il as f32 + un[0],
                            xl as f32 + un[1],
                            z as f32 + un[2],
                        );
                        let vm = sample_trilinear_3d(
                            &votes,
                            n_il,
                            n_xl,
                            n_z,
                            il as f32 - un[0],
                            xl as f32 - un[1],
                            z as f32 - un[2],
                        );
                        if v >= vp && v >= vm {
                            slab[xoff + z] = v;
                        }
                    }
                }
            });
        thinned
    } else {
        votes
    };

    FaultOsvResult {
        score: VolumeBrick::from_vec(n_il, n_xl, n_z, final_sc),
        strike_deg: VolumeBrick::from_vec(n_il, n_xl, n_z, out_st),
        dip_deg: VolumeBrick::from_vec(n_il, n_xl, n_z, out_dp),
    }
}

/// Direct Rust CPU Wu & Fomel (2018) Optimal Surface Voting (isotropic `[1, 1, 1]` spacing default).
#[allow(clippy::too_many_arguments)]
pub fn compute_fault_osv_brick(
    fl: &VolumeBrick,
    strike_deg: &VolumeBrick,
    dip_deg: &VolumeBrick,
    patch_radius: usize,
    normal_radius: usize,
    seed_min: f32,
    seed_spacing: usize,
    do_thin: bool,
) -> FaultOsvResult {
    compute_fault_osv_brick_with_spacing(
        fl,
        strike_deg,
        dip_deg,
        [1.0, 1.0, 1.0],
        patch_radius,
        normal_radius,
        seed_min,
        seed_spacing,
        do_thin,
    )
}

pub struct FaultOsvKernel {
    descriptor: OperatorDescriptor,
}

impl FaultOsvKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.fault_osv"),
                version: 1,
                name: "Optimal Surface Voting (Wu & Fomel 2018)".into(),
                category: OperatorCategory::Structural,
                description: "Wu & Fomel (2018) 3D Optimal Surface Voting bridging fault likelihood gaps while keeping opposite-dipping conjugate X-faults separated.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("fault_likelihood", "Fault Likelihood"),
                    PortSpec::volume("fault_strike_deg", "Fault Strike (°)"),
                    PortSpec::volume("fault_dip_deg", "Fault Dip (°)"),
                ],
                outputs: vec![
                    PortSpec::volume_styled(
                        "osv_score",
                        "OSV Fault Probability",
                        VolumeRole::FaultProbability,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "osv_strike_deg",
                        "OSV Fault Strike (°)",
                        VolumeRole::Attribute,
                        ColormapPreset::Spectrum,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "osv_dip_deg",
                        "OSV Fault Dip (°)",
                        VolumeRole::Attribute,
                        ColormapPreset::Viridis,
                        false,
                    ),
                ],
                params: vec![
                    ParamSpec::int("patch_radius", "Patch Radius (vox)", 6, 3, 12),
                    ParamSpec::int("normal_radius", "Normal Search Radius", 3, 1, 5),
                    ParamSpec::float("seed_min", "Min Seed Likelihood", 0.15, 0.02, 0.8),
                    ParamSpec::int("seed_spacing", "Seed Spacing (vox)", 3, 1, 8),
                    ParamSpec::bool("thin", "Oriented Normal Thinning", true),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 8,
                    xl_pad: 8,
                    z_pad: 16,
                },
                display: DisplayHints::default(),
                aliases: vec!["fault_osv".into(), "osv".into()],
                doc: None,
            },
        }
    }
}

impl Default for FaultOsvKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FaultOsvKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct FaultOsvPrepared {
    patch_radius: usize,
    normal_radius: usize,
    seed_min: f32,
    seed_spacing: usize,
    thin: bool,
}

impl BrickKernel for FaultOsvKernel {
    type Prepared = FaultOsvPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 8,
            xl_pad: 8,
            z_pad: 16,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok(FaultOsvPrepared {
            patch_radius: p.get_usize("patch_radius", 6).clamp(3, 12),
            normal_radius: p.get_usize("normal_radius", 3).clamp(1, 5),
            seed_min: p.get_f32("seed_min", 0.15).clamp(0.02, 0.85),
            seed_spacing: p.get_usize("seed_spacing", 3).clamp(1, 8),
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
        if inputs.len() < 3 {
            return Err(OpError::Validation(
                "seis.attrib.fault_osv requires fault_likelihood, fault_strike_deg, and fault_dip_deg".into(),
            ));
        }
        let fl = brick_from_view(inputs[0]);
        let st = brick_from_view(inputs[1]);
        let dp = brick_from_view(inputs[2]);
        let res = compute_fault_osv_brick_with_spacing(
            &fl,
            &st,
            &dp,
            ctx.spacing,
            prep.patch_radius,
            prep.normal_radius,
            prep.seed_min,
            prep.seed_spacing,
            prep.thin,
        );
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&res.score.data);
        if outputs.len() > 1 {
            outputs[1].data.copy_from_slice(&res.strike_deg.data);
        }
        if outputs.len() > 2 {
            outputs[2].data.copy_from_slice(&res.dip_deg.data);
        }
        Ok(())
    }
}

// =================================================================================================
// 4. 3D Acquisition Footprint Audit & Adaptive kx–ky Notch Filter (`seis.attrib.footprint_suppress`)
// =================================================================================================

/// Quantitative audit of inline/crossline acquisition footprint striping in the 2D `kx-ky` spectrum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FootprintAudit {
    /// Ratio of mean `kx = 0` (inline-parallel striping) high-k power to off-axis background power.
    pub inline_stripe_ratio: f32,
    /// Ratio of mean `ky = 0` (crossline-parallel striping) high-k power to off-axis background power.
    pub crossline_stripe_ratio: f32,
    /// Maximum of inline/crossline ratios (`> 4.0` indicates measurable acquisition striping).
    pub peak_axis_ratio: f32,
    /// True when periodic inline/crossline footprint striping exceeds the detection gate.
    pub footprint_detected: bool,
    /// Suggested notch attenuation strength in `[0.0, 0.95]`.
    pub recommended_strength: f32,
}

fn fft_2d_forward(
    plane: &mut [Complex<f32>],
    n_il: usize,
    n_xl: usize,
    fft_xl: &Arc<dyn rustfft::Fft<f32>>,
    fft_il: &Arc<dyn rustfft::Fft<f32>>,
) {
    // Row (xl) FFTs
    for il in 0..n_il {
        fft_xl.process(&mut plane[il * n_xl..(il + 1) * n_xl]);
    }
    // Column (il) FFTs
    let mut col = vec![Complex::new(0.0f32, 0.0f32); n_il];
    for xl in 0..n_xl {
        for il in 0..n_il {
            col[il] = plane[il * n_xl + xl];
        }
        fft_il.process(&mut col);
        for il in 0..n_il {
            plane[il * n_xl + xl] = col[il];
        }
    }
}

fn fft_2d_inverse(
    plane: &mut [Complex<f32>],
    n_il: usize,
    n_xl: usize,
    ifft_xl: &Arc<dyn rustfft::Fft<f32>>,
    ifft_il: &Arc<dyn rustfft::Fft<f32>>,
) {
    let mut col = vec![Complex::new(0.0f32, 0.0f32); n_il];
    for xl in 0..n_xl {
        for il in 0..n_il {
            col[il] = plane[il * n_xl + xl];
        }
        ifft_il.process(&mut col);
        for il in 0..n_il {
            plane[il * n_xl + xl] = col[il];
        }
    }
    let scale = 1.0 / ((n_il * n_xl).max(1) as f32);
    for il in 0..n_il {
        let row = &mut plane[il * n_xl..(il + 1) * n_xl];
        ifft_xl.process(row);
        for c in row.iter_mut() {
            c.re *= scale;
            c.im *= scale;
        }
    }
}

/// Inspect representative Z-slices in the **2D Hann-windowed** `kx-ky` wavenumber plane to detect
/// narrowband inline/crossline acquisition footprint striping without boundary cross-hair leakage.
pub fn detect_acquisition_footprint_score(brick: &VolumeBrick) -> FootprintAudit {
    let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
    if n_il < 8 || n_xl < 8 || n_z == 0 {
        return FootprintAudit {
            inline_stripe_ratio: 1.0,
            crossline_stripe_ratio: 1.0,
            peak_axis_ratio: 1.0,
            footprint_detected: false,
            recommended_strength: 0.0,
        };
    }

    let mut planner = FftPlanner::<f32>::new();
    let fft_xl = planner.plan_fft_forward(n_xl);
    let fft_il = planner.plan_fft_forward(n_il);

    // Separable 2D Hann window eliminates rectangular boundary sinc cross-hairs along ki=0 / kx=0
    let w_il: Vec<f32> = (0..n_il)
        .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / (n_il - 1) as f32).cos()))
        .collect();
    let w_xl: Vec<f32> = (0..n_xl)
        .map(|x| 0.5 * (1.0 - (std::f32::consts::TAU * x as f32 / (n_xl - 1) as f32).cos()))
        .collect();

    let n_sample = n_z.min(16);
    let z_step = (n_z / n_sample.max(1)).max(1);
    let ki_min = ((n_il as f32 * 0.14).round() as usize).max(3);
    let kx_min = ((n_xl as f32 * 0.14).round() as usize).max(3);

    let mut il_axis_peak_ratio = 0.0f64;
    let mut xl_axis_peak_ratio = 0.0f64;
    let mut valid_slices = 0usize;

    let mut plane = vec![Complex::new(0.0f32, 0.0f32); n_il * n_xl];
    for z in (0..n_z).step_by(z_step) {
        let mut energy = 0.0f64;
        for il in 0..n_il {
            let wi = w_il[il];
            for xl in 0..n_xl {
                let v = finite_or_zero(brick.get(il, xl, z)) * wi * w_xl[xl];
                energy += (v as f64) * (v as f64);
                plane[il * n_xl + xl] = Complex::new(v, 0.0);
            }
        }
        if energy < 1e-10 {
            continue;
        }
        fft_2d_forward(&mut plane, n_il, n_xl, &fft_xl, &fft_il);

        // Total interior spectrum floor so tiny near-zero numerical noise never inflates ratios
        let total_p: f64 = plane.iter().map(|c| c.norm_sqr() as f64).sum();
        let mean_p = (total_p / (n_il * n_xl) as f64).max(1e-12);
        let floor_p = mean_p * 0.08;

        // Compare on-axis power at `ki == 0, dx >= kx_min` against adjacent off-axis bands `|ki| in 2..=3`
        let mut max_il_r = 1.0f64;
        for kx in kx_min..=(n_xl / 2) {
            let p_on = plane[kx].norm_sqr() as f64;
            let mut p_adj = 0.0f64;
            let mut c_adj = 0usize;
            for d in 2usize..=3 {
                if d < n_il {
                    p_adj += plane[d * n_xl + kx].norm_sqr() as f64;
                    p_adj += plane[(n_il - d) * n_xl + kx].norm_sqr() as f64;
                    c_adj += 2;
                }
            }
            let ref_p = (p_adj / c_adj.max(1) as f64).max(floor_p);
            let r = p_on / ref_p;
            if r > max_il_r {
                max_il_r = r;
            }
        }

        // Compare on-axis power at `kx == 0, di >= ki_min` against adjacent off-axis bands `|kx| in 2..=3`
        let mut max_xl_r = 1.0f64;
        for ki in ki_min..=(n_il / 2) {
            let p_on = plane[ki * n_xl].norm_sqr() as f64;
            let mut p_adj = 0.0f64;
            let mut c_adj = 0usize;
            for d in 2usize..=3 {
                if d < n_xl {
                    p_adj += plane[ki * n_xl + d].norm_sqr() as f64;
                    p_adj += plane[ki * n_xl + (n_xl - d)].norm_sqr() as f64;
                    c_adj += 2;
                }
            }
            let ref_p = (p_adj / c_adj.max(1) as f64).max(floor_p);
            let r = p_on / ref_p;
            if r > max_xl_r {
                max_xl_r = r;
            }
        }

        il_axis_peak_ratio += max_il_r;
        xl_axis_peak_ratio += max_xl_r;
        valid_slices += 1;
    }

    if valid_slices == 0 {
        return FootprintAudit {
            inline_stripe_ratio: 1.0,
            crossline_stripe_ratio: 1.0,
            peak_axis_ratio: 1.0,
            footprint_detected: false,
            recommended_strength: 0.0,
        };
    }
    let il_ratio = (il_axis_peak_ratio / valid_slices as f64) as f32;
    let xl_ratio = (xl_axis_peak_ratio / valid_slices as f64) as f32;
    let peak = il_ratio.max(xl_ratio);
    let detected = peak >= 6.0;
    let rec_strength = if detected {
        ((peak - 4.0) / 16.0).clamp(0.40, 0.78)
    } else {
        0.0
    };

    FootprintAudit {
        inline_stripe_ratio: il_ratio,
        crossline_stripe_ratio: xl_ratio,
        peak_axis_ratio: peak,
        footprint_detected: detected,
        recommended_strength: rec_strength,
    }
}

/// Adaptive 2D `kx-ky` acquisition footprint notch filter applied per Z-slice.
/// Detects genuine narrowband on-axis spikes in the **Hann-windowed** 2D spectrum (eliminating
/// boundary sinc cross-hair false positives!) and notches ONLY those verified footprint bins in
/// the unwindowed slice FFT, leaving clean dipping geology and oblique channels untouched.
pub fn compute_footprint_suppress_brick(
    brick: &VolumeBrick,
    strength: f32,
    min_wavenumber_frac: f32,
    adaptive_ratio: f32,
) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
    if n_il < 8 || n_xl < 8 || n_z == 0 || strength <= 1e-4 {
        return brick.clone();
    }
    let atten = strength.clamp(0.0, 0.98);
    let k_frac = min_wavenumber_frac.clamp(0.04, 0.45);
    let ratio_gate = adaptive_ratio.clamp(1.5, 50.0) as f64;
    let ki_min = ((n_il as f32 * k_frac).round() as usize).max(3);
    let kx_min = ((n_xl as f32 * k_frac).round() as usize).max(3);

    let w_il: Vec<f32> = (0..n_il)
        .map(|i| 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / (n_il - 1) as f32).cos()))
        .collect();
    let w_xl: Vec<f32> = (0..n_xl)
        .map(|x| 0.5 * (1.0 - (std::f32::consts::TAU * x as f32 / (n_xl - 1) as f32).cos()))
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft_xl = planner.plan_fft_forward(n_xl);
    let fft_il = planner.plan_fft_forward(n_il);
    let ifft_xl = planner.plan_fft_inverse(n_xl);
    let ifft_il = planner.plan_fft_inverse(n_il);

    let filtered_slices: Vec<Vec<f32>> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut raw_plane = vec![Complex::new(0.0f32, 0.0f32); n_il * n_xl];
            let mut win_plane = vec![Complex::new(0.0f32, 0.0f32); n_il * n_xl];
            let mut energy = 0.0f64;
            for il in 0..n_il {
                let wi = w_il[il];
                for xl in 0..n_xl {
                    let v = finite_or_zero(brick.get(il, xl, z));
                    energy += (v as f64) * (v as f64);
                    raw_plane[il * n_xl + xl] = Complex::new(v, 0.0);
                    win_plane[il * n_xl + xl] = Complex::new(v * wi * w_xl[xl], 0.0);
                }
            }
            if energy < 1e-12 {
                return vec![0.0f32; n_il * n_xl];
            }
            fft_2d_forward(&mut win_plane, n_il, n_xl, &fft_xl, &fft_il);
            fft_2d_forward(&mut raw_plane, n_il, n_xl, &fft_xl, &fft_il);

            let total_wp: f64 = win_plane.iter().map(|c| c.norm_sqr() as f64).sum();
            let floor_p = (total_wp / (n_il * n_xl) as f64).max(1e-12) * 0.08;

            // Notch verified inline-stripe bins (`ki == 0, dx >= kx_min`)
            for kx in 0..n_xl {
                let dx = kx.min(n_xl - kx);
                if dx >= kx_min {
                    let p_on = win_plane[kx].norm_sqr() as f64;
                    let mut p_adj = 0.0f64;
                    let mut c_adj = 0usize;
                    for d in 2usize..=3 {
                        if d < n_il {
                            p_adj += win_plane[d * n_xl + kx].norm_sqr() as f64;
                            p_adj += win_plane[(n_il - d) * n_xl + kx].norm_sqr() as f64;
                            c_adj += 2;
                        }
                    }
                    let gate = (p_adj / c_adj.max(1) as f64).max(floor_p) * ratio_gate;
                    if p_on > gate {
                        let excess = ((p_on - gate) / p_on) as f32;
                        raw_plane[kx] *= 1.0 - atten * excess;
                    }
                }
            }

            // Notch verified crossline-stripe bins (`kx == 0, di >= ki_min`)
            for ki in 0..n_il {
                let di = ki.min(n_il - ki);
                if di >= ki_min {
                    let idx = ki * n_xl;
                    let p_on = win_plane[idx].norm_sqr() as f64;
                    let mut p_adj = 0.0f64;
                    let mut c_adj = 0usize;
                    for d in 2usize..=3 {
                        if d < n_xl {
                            p_adj += win_plane[idx + d].norm_sqr() as f64;
                            p_adj += win_plane[idx + (n_xl - d)].norm_sqr() as f64;
                            c_adj += 2;
                        }
                    }
                    let gate = (p_adj / c_adj.max(1) as f64).max(floor_p) * ratio_gate;
                    if p_on > gate {
                        let excess = ((p_on - gate) / p_on) as f32;
                        raw_plane[idx] *= 1.0 - atten * excess;
                    }
                }
            }

            fft_2d_inverse(&mut raw_plane, n_il, n_xl, &ifft_xl, &ifft_il);
            raw_plane.into_iter().map(|c| finite_or_zero(c.re)).collect()
        })
        .collect();

    let mut out = vec![0.0f32; n_il * n_xl * n_z];
    let sil = n_xl * n_z;
    for z in 0..n_z {
        let sl = &filtered_slices[z];
        for il in 0..n_il {
            let ioff = il * sil;
            let row = il * n_xl;
            for xl in 0..n_xl {
                out[ioff + xl * n_z + z] = sl[row + xl];
            }
        }
    }
    VolumeBrick::from_vec(n_il, n_xl, n_z, out)
}

pub struct FootprintSuppressKernel {
    descriptor: OperatorDescriptor,
}

impl FootprintSuppressKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.footprint_suppress"),
                version: 1,
                name: "Acquisition Footprint Suppress (kx-ky Notch)".into(),
                category: OperatorCategory::Conditioning,
                description: "Adaptive 2D kx-ky spectral notch removing inline/crossline acquisition striping on time/stratal slices while preserving dipping geology and channels.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "defootprinted",
                    "Footprint Suppressed",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicRwb,
                    true,
                )],
                params: vec![
                    ParamSpec::float("strength", "Notch Strength", 0.75, 0.0, 0.98),
                    ParamSpec::float("min_wavenumber_frac", "Min Wavenumber Cutoff", 0.12, 0.04, 0.45),
                    ParamSpec::float("adaptive_ratio", "Spike Excess Ratio", 3.0, 1.0, 30.0),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 8,
                    xl_pad: 8,
                    z_pad: 0,
                },
                display: DisplayHints::default(),
                aliases: vec!["footprint_suppress".into(), "kxky_notch".into()],
                doc: None,
            },
        }
    }
}

impl Default for FootprintSuppressKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FootprintSuppressKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct FootprintSuppressPrepared {
    strength: f32,
    min_wavenumber_frac: f32,
    adaptive_ratio: f32,
}

impl BrickKernel for FootprintSuppressKernel {
    type Prepared = FootprintSuppressPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 8,
            xl_pad: 8,
            z_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok(FootprintSuppressPrepared {
            strength: p.get_f32("strength", 0.75).clamp(0.0, 0.98),
            min_wavenumber_frac: p.get_f32("min_wavenumber_frac", 0.12).clamp(0.04, 0.45),
            adaptive_ratio: p.get_f32("adaptive_ratio", 3.0).clamp(1.0, 50.0),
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
        let seis = brick_from_view(inputs[0]);
        let out = compute_footprint_suppress_brick(
            &seis,
            prep.strength,
            prep.min_wavenumber_frac,
            prep.adaptive_ratio,
        );
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&out.data);
        Ok(())
    }
}

/// Register all 4 Milestone 1 Conditioning & Discontinuity Rust CPU [`BrickKernel`]s.
pub fn register_milestone1_kernels(registry: &OperatorRegistry) {
    registry.register_brick_kernel(Arc::new(SofDiffusionKernel::new()));
    registry.register_brick_kernel(Arc::new(UnconformityLikelihoodKernel::new()));
    registry.register_brick_kernel(Arc::new(FaultOsvKernel::new()));
    registry.register_brick_kernel(Arc::new(FootprintSuppressKernel::new()));
}
