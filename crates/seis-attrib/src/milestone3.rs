//! Milestone 3 Flattened-Domain Seismic Geomorphology Kernel:
//! **2D Multi-Scale Frangi Hessian Vesselness** (`seis.attrib.frangi_vesselness`)
//!
//! Reference: Frangi, A. F., Niessen, W. J., Vincken, K. L., & Viergever, M. A. (1998),
//! *"Multiscale vessel enhancement filtering"*, MICCAI 1998, LNCS 1496, 130–137.
//!
//! Portable Rust CPU [`BrickKernel`] matching Pure-Mojo Op 13 (`mojo/milestone3_vesselness.mojo`)
//! so `BackendPolicy::AutoFastest` dispatches to Mojo automatically when mounted.

use std::sync::Arc;

use rayon::prelude::*;
use seis_core::{ColormapPreset, SurvInfo, VolumeBrick};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
    KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    ParamMap, ParamSpec, PortSpec, SafetyTier, TilePattern,
};

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn gauss_blur_2d(src: &[f32], dst: &mut [f32], tmp: &mut [f32], n_il: usize, n_xl: usize, sigma: f32) {
    let rad = ((sigma * 2.5).round() as usize).clamp(1, 12);
    let klen = 2 * rad + 1;
    let inv_2s2 = -0.5 / (sigma * sigma);
    let mut kern = vec![0.0f32; klen];
    let mut ksum = 0.0f32;
    for k in 0..klen {
        let d = k as f32 - rad as f32;
        let w = (d * d * inv_2s2).exp();
        kern[k] = w;
        ksum += w;
    }
    let inv_sum = if ksum > 1e-12 { 1.0 / ksum } else { 1.0 };
    for w in &mut kern {
        *w *= inv_sum;
    }

    for il in 0..n_il {
        let row = il * n_xl;
        for xl in 0..n_xl {
            let mut acc = 0.0f32;
            for k in 0..klen {
                let qx = (xl as isize + k as isize - rad as isize).clamp(0, n_xl as isize - 1) as usize;
                acc += src[row + qx] * kern[k];
            }
            tmp[row + xl] = acc;
        }
    }
    for il in 0..n_il {
        let row = il * n_xl;
        for xl in 0..n_xl {
            let mut acc = 0.0f32;
            for k in 0..klen {
                let qi = (il as isize + k as isize - rad as isize).clamp(0, n_il as isize - 1) as usize;
                acc += tmp[qi * n_xl + xl] * kern[k];
            }
            dst[row + xl] = acc;
        }
    }
}

/// Output pair `(vesselness [0..1], tangent_azimuth_deg [0..180))` from 2D Multi-Scale Frangi filter.
#[derive(Debug, Clone)]
pub struct FrangiVesselnessResult {
    pub vesselness: VolumeBrick,
    pub azimuth_deg: VolumeBrick,
}

/// Direct Rust CPU 2D Multi-Scale Frangi Hessian Vesselness per stratal Z-slice.
pub fn compute_frangi_vesselness_brick(
    brick: &VolumeBrick,
    sigma_min: f32,
    sigma_max: f32,
    num_scales: usize,
    beta: f32,
    detect_bright: bool,
) -> FrangiVesselnessResult {
    let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_il < 3 || n_xl < 3 || n_z == 0 {
        return FrangiVesselnessResult {
            vesselness: VolumeBrick::zeros(n_il, n_xl, n_z),
            azimuth_deg: VolumeBrick::zeros(n_il, n_xl, n_z),
        };
    }

    let s_lo = sigma_min.clamp(0.6, 6.0);
    let s_hi = sigma_max.clamp(s_lo, 10.0);
    let n_sc = num_scales.clamp(1, 6);
    let b_val = beta.clamp(0.15, 2.0);
    let inv_2b2 = -0.5 / (b_val * b_val);
    let n_xy = n_il * n_xl;

    let per_z: Vec<(Vec<f32>, Vec<f32>)> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let mut raw = vec![0.0f32; n_xy];
            let mut mean_s = 0.0f64;
            let mut mean_abs = 0.0f64;
            for il in 0..n_il {
                let row = il * n_xl;
                for xl in 0..n_xl {
                    let v = finite_or_zero(brick.get(il, xl, z));
                    raw[row + xl] = v;
                    mean_s += v as f64;
                    mean_abs += v.abs() as f64;
                }
            }
            mean_s /= n_xy as f64;
            mean_abs /= n_xy as f64;
            let c_floor = ((0.10 * mean_abs) as f32).max(1e-4);
            let var_s: f64 = raw.iter().map(|&v| (v as f64 - mean_s).powi(2)).sum();
            let mut best_v = vec![0.0f32; n_xy];
            let mut best_az = vec![0.0f32; n_xy];
            if var_s < 1e-10 * n_xy as f64 {
                return (best_v, best_az);
            }

            let mut blur = vec![0.0f32; n_xy];
            let mut tmp = vec![0.0f32; n_xy];
            let mut h_ii = vec![0.0f32; n_xy];
            let mut h_xx = vec![0.0f32; n_xy];
            let mut h_ix = vec![0.0f32; n_xy];

            for sc in 0..n_sc {
                let frac = if n_sc > 1 {
                    sc as f32 / (n_sc - 1) as f32
                } else {
                    0.0
                };
                let sigma = s_lo + frac * (s_hi - s_lo);
                gauss_blur_2d(&raw, &mut blur, &mut tmp, n_il, n_xl, sigma);
                let s2 = sigma * sigma;
                let mut s_max = 0.0f32;

                for il in 0..n_il {
                    let im = il.saturating_sub(1);
                    let ip = (il + 1).min(n_il - 1);
                    let (row, rm, rp) = (il * n_xl, im * n_xl, ip * n_xl);
                    for xl in 0..n_xl {
                        let xm = xl.saturating_sub(1);
                        let xp = (xl + 1).min(n_xl - 1);
                        let vc = blur[row + xl];
                        let dii = s2 * (blur[rp + xl] - 2.0 * vc + blur[rm + xl]);
                        let dxx = s2 * (blur[row + xp] - 2.0 * vc + blur[row + xm]);
                        let dix = s2
                            * 0.25
                            * (blur[rp + xp] - blur[rp + xm] - blur[rm + xp] + blur[rm + xm]);
                        let idx = row + xl;
                        h_ii[idx] = dii;
                        h_xx[idx] = dxx;
                        h_ix[idx] = dix;
                        let frob = (dii * dii + dxx * dxx + 2.0 * dix * dix).sqrt();
                        if frob > s_max {
                            s_max = frob;
                        }
                    }
                }
                let c_scale = (0.32 * s_max).max(c_floor);
                let inv_2c2 = -0.5 / (c_scale * c_scale);

                for idx in 0..n_xy {
                    let (a, b, d) = (h_ii[idx], h_xx[idx], h_ix[idx]);
                    let tr = a + b;
                    let disc = ((a - b) * (a - b) + 4.0 * d * d).sqrt();
                    let ea = 0.5 * (tr + disc);
                    let eb = 0.5 * (tr - disc);
                    let (lam1, lam2) = if ea.abs() <= eb.abs() {
                        (ea, eb)
                    } else {
                        (eb, ea)
                    };
                    if detect_bright && lam2 >= -1e-7 {
                        continue;
                    }
                    if !detect_bright && lam2 <= 1e-7 {
                        continue;
                    }
                    let rb = lam1.abs() / (lam2.abs() + 1e-9);
                    let s_sq = lam1 * lam1 + lam2 * lam2;
                    let v_resp = (rb * rb * inv_2b2).exp() * (1.0 - (s_sq * inv_2c2).exp());
                    if v_resp > best_v[idx] {
                        best_v[idx] = v_resp.clamp(0.0, 1.0);
                        let mut vx = lam1 - b;
                        let mut vy = d;
                        if vx.abs() + vy.abs() < 1e-9 {
                            vx = if (a - lam1).abs() <= (b - lam1).abs() {
                                1.0
                            } else {
                                0.0
                            };
                            vy = 1.0 - vx;
                        }
                        best_az[idx] = (vy as f64).atan2(vx as f64).to_degrees().rem_euclid(180.0) as f32;
                    }
                }
            }
            (best_v, best_az)
        })
        .collect();

    let mut out_v = vec![0.0f32; n_vox];
    let mut out_az = vec![0.0f32; n_vox];
    let sil = n_xl * n_z;
    for z in 0..n_z {
        let (ref v_sl, ref az_sl) = per_z[z];
        for il in 0..n_il {
            let ioff = il * sil;
            let row = il * n_xl;
            for xl in 0..n_xl {
                let idx3 = ioff + xl * n_z + z;
                out_v[idx3] = v_sl[row + xl];
                out_az[idx3] = az_sl[row + xl];
            }
        }
    }

    FrangiVesselnessResult {
        vesselness: VolumeBrick::from_vec(n_il, n_xl, n_z, out_v),
        azimuth_deg: VolumeBrick::from_vec(n_il, n_xl, n_z, out_az),
    }
}

pub struct FrangiVesselnessKernel {
    descriptor: OperatorDescriptor,
}

impl FrangiVesselnessKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.frangi_vesselness"),
                version: 1,
                name: "Multi-Scale Frangi Channel Vesselness".into(),
                category: OperatorCategory::Structural,
                description: "2D multi-scale Hessian vesselness per stratal slice illuminating meandering channels & tributaries while suppressing flat sheets and circular blobs.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Flattened Attribute / Sweetness")],
                outputs: vec![
                    PortSpec::volume_styled(
                        "vesselness",
                        "Channel Vesselness",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "channel_azimuth_deg",
                        "Channel Tangent Azimuth (°)",
                        VolumeRole::Azimuth,
                        ColormapPreset::Spectrum,
                        false,
                    ),
                ],
                params: vec![
                    ParamSpec::float("sigma_min", "Min Scale σ (traces)", 1.0, 0.6, 6.0),
                    ParamSpec::float("sigma_max", "Max Scale σ (traces)", 4.0, 1.0, 10.0),
                    ParamSpec::int("num_scales", "Scale Count", 4, 1, 6),
                    ParamSpec::float("beta", "Blob Suppression β", 0.5, 0.15, 2.0),
                    ParamSpec::bool("detect_bright", "Detect Bright Ridges", true),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 8,
                    xl_pad: 8,
                    z_pad: 0,
                },
                display: DisplayHints::default(),
                aliases: vec![
                    "frangi_vesselness".into(),
                    "vesselness".into(),
                    "channel_ridge".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for FrangiVesselnessKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for FrangiVesselnessKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct FrangiVesselnessPrepared {
    sigma_min: f32,
    sigma_max: f32,
    num_scales: usize,
    beta: f32,
    detect_bright: bool,
}

impl BrickKernel for FrangiVesselnessKernel {
    type Prepared = FrangiVesselnessPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::Stencil3D {
            il_pad: 8,
            xl_pad: 8,
            z_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let s_lo = p.get_f32("sigma_min", 1.0).clamp(0.6, 6.0);
        let s_hi = p.get_f32("sigma_max", 4.0).clamp(s_lo, 10.0);
        Ok(FrangiVesselnessPrepared {
            sigma_min: s_lo,
            sigma_max: s_hi,
            num_scales: p.get_usize("num_scales", 4).clamp(1, 6),
            beta: p.get_f32("beta", 0.5).clamp(0.15, 2.0),
            detect_bright: p.get_bool("detect_bright", true),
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
        let inp = inputs[0];
        let brick = VolumeBrick::from_vec(
            inp.layout.n_il,
            inp.layout.n_xl,
            inp.layout.n_z,
            inp.data.to_vec(),
        );
        let res = compute_frangi_vesselness_brick(
            &brick,
            prep.sigma_min,
            prep.sigma_max,
            prep.num_scales,
            prep.beta,
            prep.detect_bright,
        );
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&res.vesselness.data);
        if outputs.len() > 1 {
            outputs[1].data.copy_from_slice(&res.azimuth_deg.data);
        }
        Ok(())
    }
}

pub fn register_milestone3_kernels(registry: &OperatorRegistry) {
    registry.register_brick_kernel(Arc::new(FrangiVesselnessKernel::new()));
}
