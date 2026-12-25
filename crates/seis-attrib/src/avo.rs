//! Multi-Angle Stack AVO & Rock-Physics Engine (Shuey 2-Term Linearized Inversion).
//!
//! Computes physically grounded Amplitude-Versus-Offset (AVO) attributes from 2 or 3 co-registered
//! angle stacks (`Near`, optional `Mid`, `Far`) in **strictly bounded memory** (streaming `64×64×n_z`
//! brick columns directly to `.sbrk` when large):
//!
//! - **Shuey Intercept (`I`)** and **Gradient (`G`)**: `R(θ) = I + G · sin²(θ)`
//! - **Auto-Calibrated Background Wet Trend (`k_bg`)**: robust trimmed regression of background
//!   shale/wet-sand `I–G` slope (zero hardcoding per basin)
//! - **Fluid Factor (`FF = G − k_bg · I`)**: collapses background wet trend to ~0 while making
//!   hydrocarbon-bearing sands pop cleanly
//! - **Scaled Poisson's Ratio Change (`I + G`)**
//! - **Rutherford–Williams / Castagna AVO Class (`0=Background, 1=Class I, 2=Class II, 3=Class III, 4=Class IV`)**
//! - Stratified `(I, G, class)` scatter sample for `I-vs-G` crossplot visualization & QC.

use std::f32::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use rayon::prelude::*;
use seis_core::{
    ColormapPreset, RangeStep, SliceAxis, SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain, ZRange,
};
use seis_io::{DEFAULT_BRICK_DIM, InMemoryVolume, VolumeRole, VolumeStore};
use seis_ops::{ExecContext, OpError, OutputStorage, SbrkOutputGuard};
use serde::{Deserialize, Serialize};

/// Configuration for Shuey 2-term AVO attribute computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvoShueyParams {
    /// Incidence angle (degrees) for the Near stack (default `10°`).
    pub theta_near_deg: f32,
    /// Optional incidence angle (degrees) for the Mid stack (default `22°`).
    pub theta_mid_deg: Option<f32>,
    /// Incidence angle (degrees) for the Far stack (default `35°`).
    pub theta_far_deg: f32,
    /// Minimum standardized Fluid Factor `|FF| / σ_FF` required to classify a non-background AVO anomaly.
    pub fluid_factor_sigma: f32,
    /// Optional explicit background wet trend slope `k_bg` (`G_wet = k_bg * I_wet`).
    /// When `None`, estimated automatically via robust trimmed regression on the survey!
    pub background_slope_override: Option<f32>,
}

impl Default for AvoShueyParams {
    fn default() -> Self {
        Self {
            theta_near_deg: 10.0,
            theta_mid_deg: Some(22.0),
            theta_far_deg: 35.0,
            fluid_factor_sigma: 2.0,
            background_slope_override: None,
        }
    }
}

/// Summary statistics & stratified crossplot cloud produced by [`compute_avo_shuey_streaming`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AvoAnalysisSummary {
    pub angles_deg: Vec<f32>,
    pub background_trend_slope: f32,
    pub sigma_i: f32,
    pub sigma_g: f32,
    pub sigma_ff: f32,
    pub fluid_factor_sigma: f32,
    /// `[Background, Class I, Class II, Class III, Class IV]` voxel counts.
    pub class_counts: [usize; 5],
    /// `[Background, Class I, Class II, Class III, Class IV]` percentage of active voxels.
    pub class_pct: [f32; 5],
    /// Grid index `[il, xl, z]` of strongest Class III hydrocarbon anomaly (if any).
    pub top_class3_focus: Option<[usize; 3]>,
    pub top_class3_ff: f32,
    /// Grid index `[il, xl, z]` of strongest Class I high-impedance anomaly (if any).
    pub top_class1_focus: Option<[usize; 3]>,
    /// Stratified `(I, G, class_code)` points (up to ~10,000) for AVO I-vs-G crossplot rendering.
    #[serde(skip_serializing)]
    pub scatter_points: Vec<[f32; 3]>,
}

/// Single output volume emitted by [`compute_avo_shuey_streaming`].
pub struct AvoOutputVolume {
    pub port_key: String,
    pub name: String,
    pub role: VolumeRole,
    pub storage_label: String,
    pub store: Arc<dyn VolumeStore>,
    pub sbrk_path: Option<PathBuf>,
    pub colormap: ColormapPreset,
    pub symmetric: bool,
}

/// Complete output bundle of [`compute_avo_shuey_streaming`].
pub struct AvoShueyResult {
    pub volumes: Vec<AvoOutputVolume>,
    pub summary: AvoAnalysisSummary,
}

/// Exact Shuey 2-term OLS weights (`I = Σ w_i[k]*R_k`, `G = Σ w_g[k]*R_k`) for 2 or 3 angle stacks.
#[derive(Clone, Copy)]
struct ShueyWeights {
    n_stacks: usize,
    wi: [f32; 3],
    wg: [f32; 3],
}

impl ShueyWeights {
    fn from_angles(angles_deg: &[f32]) -> Result<Self, OpError> {
        if angles_deg.len() < 2 || angles_deg.len() > 3 {
            return Err(OpError::Validation(
                "AVO Shuey inversion requires 2 or 3 angle stacks".into(),
            ));
        }
        let mut x = [0.0f64; 3];
        let n = angles_deg.len();
        let mut x_mean = 0.0f64;
        for i in 0..n {
            let s = (angles_deg[i].to_radians() as f64).sin();
            x[i] = s * s;
            x_mean += x[i];
        }
        x_mean /= n as f64;
        let mut sxx = 0.0f64;
        for i in 0..n {
            let d = x[i] - x_mean;
            sxx += d * d;
        }
        if sxx < 1e-8 {
            return Err(OpError::Validation(
                "Angle stacks must have distinct incidence angles (e.g. 10° and 35°)".into(),
            ));
        }
        let mut wi = [0.0f32; 3];
        let mut wg = [0.0f32; 3];
        for i in 0..n {
            let g_coef = (x[i] - x_mean) / sxx;
            let i_coef = (1.0 / n as f64) - g_coef * x_mean;
            wi[i] = i_coef as f32;
            wg[i] = g_coef as f32;
        }
        Ok(Self { n_stacks: n, wi, wg })
    }

    #[inline]
    fn solve(&self, r0: f32, r1: f32, r2: f32) -> (f32, f32) {
        if self.n_stacks == 2 {
            (
                self.wi[0] * r0 + self.wi[1] * r1,
                self.wg[0] * r0 + self.wg[1] * r1,
            )
        } else {
            (
                self.wi[0] * r0 + self.wi[1] * r1 + self.wi[2] * r2,
                self.wg[0] * r0 + self.wg[1] * r1 + self.wg[2] * r2,
            )
        }
    }
}

#[inline]
fn classify_avo_voxel(
    i_val: f32,
    g_val: f32,
    ff_val: f32,
    sigma_i: f32,
    sigma_g: f32,
    sigma_ff: f32,
    ff_thr_sigma: f32,
) -> u8 {
    let i_norm = i_val / sigma_i.max(1e-6);
    let g_norm = g_val / sigma_g.max(1e-6);
    let ff_norm = ff_val.abs() / sigma_ff.max(1e-6);
    let amp_mag = i_norm.hypot(g_norm);
    // Require clear departure from the background wet trend OR strong amplitude contrast
    if ff_norm < ff_thr_sigma || amp_mag < 1.25 {
        return 0;
    }
    if i_norm < -0.55 && g_norm < -0.20 {
        3 // Class III: classic low-impedance bright gas sand (negative I, negative G)
    } else if i_norm > 0.55 && g_norm < -0.10 {
        1 // Class I: high-impedance cemented sand / carbonate (positive I, negative G)
    } else if i_norm.abs() <= 0.55 && g_norm < -0.45 {
        2 // Class II: near-zero intercept, negative gradient (phase-reversal / dim-to-bright)
    } else if i_norm < -0.55 && g_norm > 0.20 {
        4 // Class IV: low-impedance sand with positive gradient (dims with offset)
    } else {
        0
    }
}

/// Compute Shuey 2-term AVO volumes (`Intercept`, `Gradient`, `Fluid Factor`, `Scaled Poisson`,
/// `AVO Class`) in **strictly bounded memory** using two streaming passes:
/// - Pass 1 samples a strided slice subset to calibrate background wet trend `k_bg`, `σ_I`, `σ_G`, `σ_FF`.
/// - Pass 2 streams `64×64×n_z` brick columns directly into `.sbrk` (or RAM for small cubes).
pub fn compute_avo_shuey_streaming(
    near: &dyn VolumeStore,
    mid: Option<&dyn VolumeStore>,
    far: &dyn VolumeStore,
    params: &AvoShueyParams,
    name_prefix: &str,
    storage: &OutputStorage,
    ctx: &ExecContext,
) -> Result<AvoShueyResult, OpError> {
    let survey = near.survey().clone();
    let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
    if far.survey().n_il() != n_il || far.survey().n_xl() != n_xl || far.survey().n_z() != n_z {
        return Err(OpError::Validation(format!(
            "Near ({n_il}x{n_xl}x{n_z}) and Far ({}x{}x{}) volumes must have identical grid dimensions",
            far.survey().n_il(),
            far.survey().n_xl(),
            far.survey().n_z()
        )));
    }
    if let Some(m) = mid
        && (m.survey().n_il() != n_il || m.survey().n_xl() != n_xl || m.survey().n_z() != n_z)
    {
        return Err(OpError::Validation(
            "Mid stack grid dimensions must match Near and Far volumes".into(),
        ));
    }

    let angles_deg: Vec<f32> = if mid.is_some() {
        vec![
            params.theta_near_deg,
            params.theta_mid_deg.unwrap_or(0.5 * (params.theta_near_deg + params.theta_far_deg)),
            params.theta_far_deg,
        ]
    } else {
        vec![params.theta_near_deg, params.theta_far_deg]
    };
    let weights = ShueyWeights::from_angles(&angles_deg)?;

    // Pass 1: Bounded strided sampling for robust background wet-trend slope & normalization sigmas
    let p1_scope = ctx.scope(0.0, 0.25, "AVO Pass 1: Calibrating background wet trend");
    let total_vox = n_il.saturating_mul(n_xl).saturating_mul(n_z);
    let target_samples = 400_000usize;
    let il_step = ((n_il as f64 / 32.0).ceil() as usize).max(1);
    let xl_step = ((n_xl as f64 / 32.0).ceil() as usize).max(1);
    let z_step = (((total_vox / (il_step * xl_step)).max(1) as f64 / target_samples as f64).ceil()
        as usize)
        .max(1);

    let mut ig_samples: Vec<(f32, f32)> = Vec::with_capacity(65_536);
    let mut sum_i2 = 0.0f64;
    let mut sum_g2 = 0.0f64;
    let mut active_cnt = 0usize;

    for il in (0..n_il).step_by(il_step) {
        ctx.check_cancelled()?;
        let sl_n = near.read_slice(SliceAxis::Inline, il);
        let sl_m = mid.map(|m| m.read_slice(SliceAxis::Inline, il));
        let sl_f = far.read_slice(SliceAxis::Inline, il);
        for xl in (0..n_xl).step_by(xl_step) {
            for z in (0..n_z).step_by(z_step) {
                let idx = z * n_xl + xl;
                let rn = sl_n.values[idx];
                let rf = sl_f.values[idx];
                let (i_v, g_v) = if let Some(ref sm) = sl_m {
                    let rm = sm.values[idx];
                    if !rn.is_finite() || !rm.is_finite() || !rf.is_finite() {
                        continue;
                    }
                    weights.solve(rn, rm, rf)
                } else {
                    if !rn.is_finite() || !rf.is_finite() {
                        continue;
                    }
                    weights.solve(rn, rf, 0.0)
                };
                if i_v.abs() < 1e-7 && g_v.abs() < 1e-7 {
                    continue;
                }
                sum_i2 += (i_v as f64) * (i_v as f64);
                sum_g2 += (g_v as f64) * (g_v as f64);
                active_cnt += 1;
                ig_samples.push((i_v, g_v));
            }
        }
    }
    p1_scope.finish();

    let sigma_i = if active_cnt > 0 {
        (sum_i2 / active_cnt as f64).sqrt().max(1e-6) as f32
    } else {
        1.0
    };
    let sigma_g = if active_cnt > 0 {
        (sum_g2 / active_cnt as f64).sqrt().max(1e-6) as f32
    } else {
        1.0
    };

    // Robust trimmed OLS for background wet trend `G_bg = k_bg * I_bg` (ignores extreme >2.2σ DHI outliers!)
    let background_trend_slope = if let Some(k_ov) = params.background_slope_override {
        k_ov
    } else {
        let mut s_ii = 0.0f64;
        let mut s_ig = 0.0f64;
        for &(i_v, g_v) in &ig_samples {
            if (i_v / sigma_i).abs() <= 2.2 && (g_v / sigma_g).abs() <= 2.2 {
                s_ii += (i_v as f64) * (i_v as f64);
                s_ig += (i_v as f64) * (g_v as f64);
            }
        }
        if s_ii > 1e-10 {
            (s_ig / s_ii).clamp(-3.5, 1.5) as f32
        } else {
            -1.0
        }
    };

    let mut sum_ff2 = 0.0f64;
    for &(i_v, g_v) in &ig_samples {
        let ff = g_v - background_trend_slope * i_v;
        sum_ff2 += (ff as f64) * (ff as f64);
    }
    let sigma_ff = if !ig_samples.is_empty() {
        (sum_ff2 / ig_samples.len() as f64).sqrt().max(1e-6) as f32
    } else {
        1.0
    };

    // Collect up to 9,000 stratified scatter points for I-vs-G crossplot
    let scatter_stride = (ig_samples.len() / 9_000).max(1);
    let mut scatter_points = Vec::with_capacity(9_500);
    for (idx, &(i_v, g_v)) in ig_samples.iter().enumerate() {
        let ff = g_v - background_trend_slope * i_v;
        let cls = classify_avo_voxel(
            i_v,
            g_v,
            ff,
            sigma_i,
            sigma_g,
            sigma_ff,
            params.fluid_factor_sigma,
        );
        // Always retain rare anomaly points (up to cap) + strided background cloud
        if (cls != 0 && scatter_points.len() < 12_000) || (idx % scatter_stride == 0) {
            scatter_points.push([i_v, g_v, cls as f32]);
        }
    }

    // Pass 2: Stream 64x64xn_z brick columns to output storage (BrickedDir or InMemory)
    let p2_scope = ctx.scope(0.25, 1.0, "AVO Pass 2: Streaming Shuey Intercept/Gradient/FluidFactor/Class");
    let use_bricked = match storage {
        OutputStorage::BrickedDir { .. } => true,
        OutputStorage::InMemory => total_vox > 16_000_000,
    };
    let (out_dir, brick_dim) = match storage {
        OutputStorage::BrickedDir { dir, brick_dim } => (Some(dir.clone()), (*brick_dim).max(32)),
        OutputStorage::InMemory => {
            if use_bricked {
                (
                    Some(std::env::temp_dir().join("seistect_avo_sbrk")),
                    DEFAULT_BRICK_DIM,
                )
            } else {
                (None, DEFAULT_BRICK_DIM)
            }
        }
    };

    let make_guard = |slug: &str| -> Result<Option<SbrkOutputGuard>, OpError> {
        let Some(ref dir) = out_dir else {
            return Ok(None);
        };
        std::fs::create_dir_all(dir)
            .map_err(|e| OpError::Io(format!("Failed creating AVO output dir: {e}")))?;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = dir.join(format!("avo_{slug}_{}_{ts}.sbrk", std::process::id()));
        let guard = SbrkOutputGuard::create(&path, survey.clone(), brick_dim)?;
        Ok(Some(guard))
    };

    let mut w_i = make_guard("intercept")?;
    let mut w_g = make_guard("gradient")?;
    let mut w_ff = make_guard("fluid_factor")?;
    let mut w_pr = make_guard("poisson")?;
    let mut w_cls = make_guard("class")?;

    let mut b_i = if w_i.is_none() { Some(VolumeBrick::zeros(n_il, n_xl, n_z)) } else { None };
    let mut b_g = if w_g.is_none() { Some(VolumeBrick::zeros(n_il, n_xl, n_z)) } else { None };
    let mut b_ff = if w_ff.is_none() { Some(VolumeBrick::zeros(n_il, n_xl, n_z)) } else { None };
    let mut b_pr = if w_pr.is_none() { Some(VolumeBrick::zeros(n_il, n_xl, n_z)) } else { None };
    let mut b_cls = if w_cls.is_none() { Some(VolumeBrick::zeros(n_il, n_xl, n_z)) } else { None };

    let mut class_counts = [0usize; 5];
    let mut top_class3_focus: Option<[usize; 3]> = None;
    let mut top_class3_score = 0.0f32;
    let mut top_class3_ff = 0.0f32;
    let mut top_class1_focus: Option<[usize; 3]> = None;
    let mut top_class1_score = 0.0f32;

    let tile_il = brick_dim.min(n_il).max(1);
    let tile_xl = brick_dim.min(n_xl).max(1);
    let n_tiles_il = n_il.div_ceil(tile_il);
    let n_tiles_xl = n_xl.div_ceil(tile_xl);
    let total_tiles = (n_tiles_il * n_tiles_xl).max(1);
    let mut done_tiles = 0usize;

    for bi in 0..n_tiles_il {
        let il0 = bi * tile_il;
        let il1 = (il0 + tile_il).min(n_il);
        let cur_il = il1 - il0;
        for bx in 0..n_tiles_xl {
            ctx.check_cancelled()?;
            let xl0 = bx * tile_xl;
            let xl1 = (xl0 + tile_xl).min(n_xl);
            let cur_xl = xl1 - xl0;
            let samp = TrcKeyZSampling {
                il_start: il0,
                il_end: il1,
                xl_start: xl0,
                xl_end: xl1,
                z_start: 0,
                z_end: n_z,
            };
            let bn = near.read_brick(samp);
            let bm = mid.map(|m| m.read_brick(samp));
            let bf = far.read_brick(samp);

            let tile_n = cur_il * cur_xl * n_z;
            let mut ti = vec![0.0f32; tile_n];
            let mut tg = vec![0.0f32; tile_n];
            let mut tff = vec![0.0f32; tile_n];
            let mut tpr = vec![0.0f32; tile_n];
            let mut tcls = vec![0.0f32; tile_n];

            for li in 0..cur_il {
                for lx in 0..cur_xl {
                    let base = (li * cur_xl + lx) * n_z;
                    for z in 0..n_z {
                        let rn = bn.get(li, lx, z);
                        let rf = bf.get(li, lx, z);
                        let (iv, gv) = if let Some(ref bmv) = bm {
                            let rm = bmv.get(li, lx, z);
                            if !rn.is_finite() || !rm.is_finite() || !rf.is_finite() {
                                continue;
                            }
                            weights.solve(rn, rm, rf)
                        } else {
                            if !rn.is_finite() || !rf.is_finite() {
                                continue;
                            }
                            weights.solve(rn, rf, 0.0)
                        };
                        let ff = gv - background_trend_slope * iv;
                        let pr = iv + gv;
                        let cls = classify_avo_voxel(
                            iv,
                            gv,
                            ff,
                            sigma_i,
                            sigma_g,
                            sigma_ff,
                            params.fluid_factor_sigma,
                        );
                        ti[base + z] = iv;
                        tg[base + z] = gv;
                        tff[base + z] = ff;
                        tpr[base + z] = pr;
                        tcls[base + z] = cls as f32;
                        class_counts[cls as usize] += 1;

                        if cls == 3 {
                            let score = (-iv / sigma_i) + (-ff / sigma_ff);
                            if score > top_class3_score {
                                top_class3_score = score;
                                top_class3_ff = ff;
                                top_class3_focus = Some([il0 + li, xl0 + lx, z]);
                            }
                        } else if cls == 1 {
                            let score = (iv / sigma_i) + (ff.abs() / sigma_ff);
                            if score > top_class1_score {
                                top_class1_score = score;
                                top_class1_focus = Some([il0 + li, xl0 + lx, z]);
                            }
                        }
                    }
                }
            }

            if let Some(ref mut wr) = w_i {
                let n_bz = n_z.div_ceil(brick_dim);
                let write_col = |wr: &mut SbrkOutputGuard, src: &[f32]| -> Result<(), OpError> {
                    for bz in 0..n_bz {
                        let z0 = bz * brick_dim;
                        let z1 = (z0 + brick_dim).min(n_z);
                        let cur_z = z1 - z0;
                        let mut sub = VolumeBrick::zeros(cur_il, cur_xl, cur_z);
                        for li in 0..cur_il {
                            for lx in 0..cur_xl {
                                let src_off = (li * cur_xl + lx) * n_z + z0;
                                for dz in 0..cur_z {
                                    sub.set(li, lx, dz, src[src_off + dz]);
                                }
                            }
                        }
                        wr.write_brick(bi, bx, bz, &sub)?;
                    }
                    Ok(())
                };
                write_col(wr, &ti)?;
                if let Some(ref mut wr) = w_g {
                    write_col(wr, &tg)?;
                }
                if let Some(ref mut wr) = w_ff {
                    write_col(wr, &tff)?;
                }
                if let Some(ref mut wr) = w_pr {
                    write_col(wr, &tpr)?;
                }
                if let Some(ref mut wr) = w_cls {
                    write_col(wr, &tcls)?;
                }
            } else {
                let copy_into = |dst: &mut VolumeBrick, src: &[f32]| {
                    for li in 0..cur_il {
                        for lx in 0..cur_xl {
                            let src_off = (li * cur_xl + lx) * n_z;
                            for z in 0..n_z {
                                dst.set(il0 + li, xl0 + lx, z, src[src_off + z]);
                            }
                        }
                    }
                };
                if let Some(ref mut d) = b_i {
                    copy_into(d, &ti);
                }
                if let Some(ref mut d) = b_g {
                    copy_into(d, &tg);
                }
                if let Some(ref mut d) = b_ff {
                    copy_into(d, &tff);
                }
                if let Some(ref mut d) = b_pr {
                    copy_into(d, &tpr);
                }
                if let Some(ref mut d) = b_cls {
                    copy_into(d, &tcls);
                }
            }

            done_tiles += 1;
            p2_scope.set_units(done_tiles as u64, total_tiles as u64);
        }
    }

    let finalize_vol = |port_key: &str,
                        label: &str,
                        cmap: ColormapPreset,
                        sym: bool,
                        w: Option<SbrkOutputGuard>,
                        b: Option<VolumeBrick>|
     -> Result<AvoOutputVolume, OpError> {
        let full_name = if name_prefix.trim().is_empty() {
            label.to_string()
        } else {
            format!("{} — {label}", name_prefix.trim())
        };
        if let Some(guard) = w {
            let path = guard.final_path().to_path_buf();
            let fin_scope = ctx.scope(0.92, 1.0, format!("Finalizing {label} .sbrk"));
            let opened = guard.finish(&ctx.cancel, &fin_scope)?;
            Ok(AvoOutputVolume {
                port_key: port_key.to_string(),
                name: full_name,
                role: VolumeRole::Attribute,
                storage_label: "Bricked .sbrk".to_string(),
                store: Arc::new(opened),
                sbrk_path: Some(path),
                colormap: cmap,
                symmetric: sym,
            })
        } else {
            let brick = b.expect("in-memory AVO brick");
            Ok(AvoOutputVolume {
                port_key: port_key.to_string(),
                name: full_name,
                role: VolumeRole::Attribute,
                storage_label: "RAM Cube".to_string(),
                store: Arc::new(InMemoryVolume::new(survey.clone(), brick)),
                sbrk_path: None,
                colormap: cmap,
                symmetric: sym,
            })
        }
    };

    let volumes = vec![
        finalize_vol("intercept", "AVO Intercept (I)", ColormapPreset::SeismicRwb, true, w_i, b_i)?,
        finalize_vol("gradient", "AVO Gradient (G)", ColormapPreset::SeismicBwr, true, w_g, b_g)?,
        finalize_vol("fluid_factor", "AVO Fluid Factor (FF)", ColormapPreset::SeismicBwr, true, w_ff, b_ff)?,
        finalize_vol("scaled_poisson", "AVO Scaled Poisson (I+G)", ColormapPreset::SeismicRwb, true, w_pr, b_pr)?,
        finalize_vol("avo_class", "AVO Class (I-IV)", ColormapPreset::Turbo, false, w_cls, b_cls)?,
    ];
    p2_scope.finish();

    let total_c = class_counts.iter().sum::<usize>().max(1) as f32;
    let mut class_pct = [0.0f32; 5];
    for k in 0..5 {
        class_pct[k] = (class_counts[k] as f32 / total_c) * 100.0;
    }

    Ok(AvoShueyResult {
        volumes,
        summary: AvoAnalysisSummary {
            angles_deg,
            background_trend_slope,
            sigma_i,
            sigma_g,
            sigma_ff,
            fluid_factor_sigma: params.fluid_factor_sigma,
            class_counts,
            class_pct,
            top_class3_focus,
            top_class3_ff,
            top_class1_focus,
            scatter_points,
        },
    })
}

/// Generate a physically realistic synthetic 3-angle stack suite (`Near 10°`, `Mid 22°`, `Far 35°`)
/// following Shuey's equation `R(θ) = I + G · sin²(θ)`:
/// - Background wet clastic stratigraphy along the Castagna mudrock trend (`G ≈ -1.1 · I`)
/// - **Class III Gas Sand** on the upper anticline crest (`I = -0.85, G = -0.80` -> brightens with offset)
/// - **Class I Cemented Carbonate** on the lower flank (`I = +0.92, G = -0.70` -> dims with offset)
/// - **Class II Phase-Reversal Sand** (`I = +0.06, G = -0.78`)
/// - Zero-phase Ricker wavelet + small independent per-stack noise.
pub fn generate_synthetic_avo_stacks(
    survey_opt: Option<&SurvInfo>,
    n_il: usize,
    n_xl: usize,
    n_z: usize,
) -> (SurvInfo, VolumeBrick, VolumeBrick, VolumeBrick) {
    let survey = survey_opt.cloned().unwrap_or_else(|| SurvInfo {
        name: format!("Synthetic AVO 3-Angle ({n_il}x{n_xl}x{n_z})"),
        inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
        crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
        z: ZRange::new(400.0, 4.0, n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: [520_000.0, 6_180_000.0],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 0.0,
    });
    let (ni, nx, nz) = (survey.n_il(), survey.n_xl(), survey.n_z());
    let dt_s = match survey.z_domain {
        ZDomain::TimeMs => (survey.z.step.abs() * 0.001).clamp(0.001, 0.01),
        _ => 0.004,
    };
    let hw = 18isize;
    let mut wav = Vec::with_capacity((2 * hw + 1) as usize);
    for k in -hw..=hw {
        let t = k as f32 * dt_s;
        let u = PI * 28.0 * t;
        wav.push((1.0 - 2.0 * u * u) * (-(u * u)).exp());
    }

    let sin2 = [
        10.0f32.to_radians().sin().powi(2),
        22.0f32.to_radians().sin().powi(2),
        35.0f32.to_radians().sin().powi(2),
    ];

    let mut near = VolumeBrick::zeros(ni, nx, nz);
    let mut mid = VolumeBrick::zeros(ni, nx, nz);
    let mut far = VolumeBrick::zeros(ni, nx, nz);

    let bg_layers: &[(f32, f32)] = &[
        (0.14, 0.32),
        (0.24, -0.28),
        (0.35, 0.36),
        (0.47, -0.30),
        (0.58, 0.34),
        (0.70, -0.35),
        (0.82, 0.42),
    ];

    let build_stack = |stack_idx: usize, s2: f32, target: &mut VolumeBrick| {
        let slice_len = nx * nz;
        target
            .data
            .par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(il, plane)| {
                let u = il as f32 / (ni.saturating_sub(1).max(1) as f32);
                let mut rc = vec![0.0f32; nz];
                for xl in 0..nx {
                    let v = xl as f32 / (nx.saturating_sub(1).max(1) as f32);
                    rc.fill(0.0);
                    let dip = 0.05 * (u - 0.5) + 0.04 * (v - 0.5);
                    let du_g = u - 0.42;
                    let dv_g = v - 0.48;
                    let dome = -0.075 * (-(du_g * du_g / 0.045 + dv_g * dv_g / 0.040)).exp();

                    for &(zf0, i_bg) in bg_layers {
                        let zpos = ((zf0 + dip + dome * 0.65) * (nz - 1) as f32)
                            .clamp(4.0, (nz - 5) as f32);
                        let g_bg = -1.10 * i_bg; // Wet Castagna mudrock trend
                        let r = i_bg + g_bg * s2;
                        let zi = zpos.round() as usize;
                        rc[zi] += r;
                    }

                    // Class III Bright Gas Sand on anticline crest (I < 0, G < 0 -> brightens with offset!)
                    let gas_env = (-(du_g * du_g / 0.012 + dv_g * dv_g / 0.012)).exp();
                    if gas_env > 0.05 {
                        let z_top = ((0.40 + dip + dome) * (nz - 1) as f32)
                            .clamp(6.0, (nz - 10) as f32)
                            .round() as usize;
                        let i_gas = -0.88 * gas_env;
                        let g_gas = -0.82 * gas_env;
                        rc[z_top] += i_gas + g_gas * s2;
                        // Base of gas sand (opposite polarity)
                        if z_top + 4 < nz {
                            rc[z_top + 4] -= 0.70 * (i_gas + g_gas * s2);
                        }
                    }

                    // Class I Hard Carbonate / Cemented Sand on lower flank (I > 0, G < 0 -> dims with offset!)
                    let du_c = u - 0.72;
                    let dv_c = v - 0.68;
                    let carb_env = (-(du_c * du_c / 0.014 + dv_c * dv_c / 0.014)).exp();
                    if carb_env > 0.05 {
                        let z_carb = ((0.64 + dip) * (nz - 1) as f32)
                            .clamp(6.0, (nz - 6) as f32)
                            .round() as usize;
                        let i_c = 0.92 * carb_env;
                        let g_c = -0.72 * carb_env;
                        rc[z_carb] += i_c + g_c * s2;
                    }

                    // Class II Phase-Reversal Sand (I ≈ 0, G << 0)
                    let du_2 = u - 0.24;
                    let dv_2 = v - 0.72;
                    let c2_env = (-(du_2 * du_2 / 0.010 + dv_2 * dv_2 / 0.010)).exp();
                    if c2_env > 0.05 {
                        let z_c2 = ((0.52 + dip) * (nz - 1) as f32)
                            .clamp(6.0, (nz - 6) as f32)
                            .round() as usize;
                        let i_2 = 0.05 * c2_env;
                        let g_2 = -0.84 * c2_env;
                        rc[z_c2] += i_2 + g_2 * s2;
                    }

                    // Convolve with Ricker wavelet + deterministic tiny stack noise
                    let row_off = xl * nz;
                    for z in 0..nz {
                        let mut acc = 0.0f32;
                        for (wi, &wv) in wav.iter().enumerate() {
                            let src = z as isize - (wi as isize - hw);
                            if src >= 0 && (src as usize) < nz {
                                acc += rc[src as usize] * wv;
                            }
                        }
                        // SplitMix32 avalanched white noise (zero lattice striping across XL/Z)
                        let mut h = (il as u32)
                            .wrapping_mul(0x9E37_79B9)
                            ^ (xl as u32).wrapping_mul(0x85EB_CA6B)
                            ^ (z as u32).wrapping_mul(0xC2B2_AE35)
                            ^ (stack_idx as u32).wrapping_mul(0x27D4_EB2F);
                        h ^= h >> 16;
                        h = h.wrapping_mul(0x7FEB_352D);
                        h ^= h >> 15;
                        h = h.wrapping_mul(0x846C_A68B);
                        h ^= h >> 16;
                        let noise = (((h & 0xFFFF) as f32 / 32768.0) - 1.0) * 0.008;
                        plane[row_off + z] = acc + noise;
                    }
                }
            });
    };

    build_stack(0, sin2[0], &mut near);
    build_stack(1, sin2[1], &mut mid);
    build_stack(2, sin2[2], &mut far);
    (survey, near, mid, far)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuey_avo_recovers_wet_trend_and_separates_class3_gas_from_class1_carbonate() {
        let (survey, near_b, mid_b, far_b) = generate_synthetic_avo_stacks(None, 32, 32, 96);
        let near = InMemoryVolume::new(survey.clone(), near_b);
        let mid = InMemoryVolume::new(survey.clone(), mid_b);
        let far = InMemoryVolume::new(survey.clone(), far_b);

        let res = compute_avo_shuey_streaming(
            &near,
            Some(&mid),
            &far,
            &AvoShueyParams::default(),
            "Synth",
            &OutputStorage::InMemory,
            &ExecContext::default(),
        )
        .expect("Shuey AVO succeeds");

        assert_eq!(res.volumes.len(), 5);
        // Background wet trend was synthesized at -1.10 -> recovered slope must be strongly negative
        assert!(
            res.summary.background_trend_slope < -0.5 && res.summary.background_trend_slope > -1.8,
            "Expected background slope near -1.1, got {:.3}",
            res.summary.background_trend_slope
        );
        // Class III gas sand and Class I carbonate must both be cleanly detected!
        assert!(
            res.summary.class_counts[3] >= 30,
            "Expected >= 30 Class III gas voxels, got {}",
            res.summary.class_counts[3]
        );
        assert!(
            res.summary.class_counts[1] >= 20,
            "Expected >= 20 Class I carbonate voxels, got {}",
            res.summary.class_counts[1]
        );
        assert!(res.summary.top_class3_focus.is_some());
        // Verify top Class III focus lands near the synthetic anticline crest (u≈0.42, v≈0.48 -> il≈13, xl≈15)
        let [ci, cx, _cz] = res.summary.top_class3_focus.unwrap();
        assert!(
            (ci as isize - 13).abs() <= 5 && (cx as isize - 15).abs() <= 5,
            "Expected Class III peak near (13, 15), got ({ci}, {cx})"
        );
    }
}
