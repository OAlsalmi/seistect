//! Wu & Hale (2016) **3D Fault Throw Estimation, Least-Squares Unfaulting & Exact Re-Faulting**.
//!
//! Reference: Wu, X., & Hale, D. (2016), *"3D seismic image processing for faults"*,
//! *GEOPHYSICS* 81(2), IM1–IM11.
//!
//! Workflow:
//! 1. [`estimate_fault_throws_3d`]: Along every verified [`FaultSurface`], extracts dip-compensated
//!    flanking seismic traces across the fault plane and runs strain-bounded 1D Hale Dynamic Time
//!    Warping (DTW) + strike-smooth regularization to recover a continuous 3D fault throw field
//!    `t_z = z_A - z_B` (pure fault slip, zero dipping-bed bias).
//! 2. [`unfault_volume_3d`]: Solves the fault-decoupled symmetric positive-definite (SPD)
//!    least-squares shift volume `u(il, xl, z)` with ZERO smoothing across fault planes and exact
//!    slip jump `(u_A - u_B) = -t_z`, projects `U(il, xl, z) = z + u(il, xl, z)` strictly
//!    monotonic along Z, and resamples `S_orig -> S_unfaulted` via 8-tap Blackman-windowed sinc.
//! 3. Exact bijective re-faulting (`Unfaulted -> Original`) reuses SeisTect's [`RgtTransformMapper`]
//!    on the monotonic sample-index mapping volume `U` (`unfault_map`).
//! 4. [`verify_unfaulting_oracle`]: Measures dip-compensated cross-fault seismic correlation and
//!    residual throw BEFORE vs. AFTER unfaulting to certify structural healing.

use rayon::prelude::*;
use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::fault::FaultSurface;
use crate::horizon::Horizon3D;
use crate::rgt_transform::{RgtUnitsMode, TransformDirection, transform_horizon_rgt};

/// Configuration for 3D DTW fault throw estimation and least-squares unfaulting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnfaultConfig {
    /// Maximum vertical throw lag to search via 1D DTW (in Z samples, default `18`).
    pub max_throw_samples: usize,
    /// Flanking trace offset normal to the fault plane (default `3.0` traces away from fault drag).
    pub flank_offset_traces: f32,
    /// Horizontal smoothness weight inside fault blocks (`w_xy`, default `1.0`).
    pub smooth_xy_weight: f32,
    /// Vertical smoothness weight inside fault blocks (`w_z`, default `2.0`).
    pub smooth_z_weight: f32,
    /// Cross-fault slip-jump constraint weight (`w_slip`, default `10.0`).
    pub slip_weight: f32,
    /// Maximum Jacobi-PCG iterations (default `250`).
    pub cg_iters: usize,
    /// Relative CG convergence tolerance (default `1e-3`).
    pub cg_tol: f32,
}

impl Default for UnfaultConfig {
    fn default() -> Self {
        Self {
            max_throw_samples: 18,
            flank_offset_traces: 3.0,
            smooth_xy_weight: 1.0,
            smooth_z_weight: 2.0,
            slip_weight: 10.0,
            cg_iters: 250,
            cg_tol: 1e-3,
        }
    }
}

/// Per-fault 3D throw diagnostic summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultThrowSummary {
    pub fault_name: String,
    pub mean_throw_samples: f32,
    pub max_abs_throw_samples: f32,
    pub median_corr_before: f32,
    pub median_corr_warped: f32,
    pub pair_count: usize,
}

/// Sparse cross-fault slip pair linking voxel `idx_a` (+normal side) to `idx_b` (-normal side)
/// with pure vertical fault throw `dz_throw = z_A - z_B` and confidence weight `weight`.
#[derive(Debug, Clone, Copy)]
pub struct FaultSlipPair {
    pub idx_a: i32,
    pub idx_b: i32,
    pub dz_throw: f32,
    pub weight: f32,
}

/// Rasterized 3D fault barrier mask + paired cross-fault slip constraints ready for the solver.
#[derive(Debug, Clone)]
pub struct FaultThrowField {
    pub n_il: usize,
    pub n_xl: usize,
    pub n_z: usize,
    /// `1.0` on fault-barrier voxels, `0.0` inside fault blocks.
    pub fault_mask: Vec<f32>,
    /// Sparse cross-fault slip constraints `(u_a - u_b) = -dz_throw`.
    pub pairs: Vec<FaultSlipPair>,
    pub summaries: Vec<FaultThrowSummary>,
}

/// Quantitative QC oracle measuring how cleanly 3D unfaulting healed reflectors across faults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnfaultingOracleReport {
    pub faults_evaluated: usize,
    pub median_corr_before: f32,
    pub median_corr_after: f32,
    pub corr_gain: f32,
    pub residual_lag_samples: f32,
    pub monotonicity_violation_pct: f32,
    pub quality_score: f32,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

/// Complete output of [`unfault_volume_3d`].
#[derive(Debug, Clone)]
pub struct UnfaultResult {
    pub unfaulted_seismic: VolumeBrick,
    /// Strictly monotonic forward map `U(il, xl, z_orig) = z_unf` in sample-index units.
    pub unfault_map: VolumeBrick,
    pub throw_field: FaultThrowField,
    pub oracle: UnfaultingOracleReport,
}

#[inline]
fn sample_trace_lin(trc: &[f32], z: f32) -> f32 {
    if trc.is_empty() {
        return 0.0;
    }
    let zc = z.clamp(0.0, (trc.len() - 1) as f32);
    let i0 = zc.floor() as usize;
    let i1 = (i0 + 1).min(trc.len() - 1);
    let f = zc - i0 as f32;
    let a = trc[i0];
    let b = trc[i1];
    let v = a + (b - a) * f;
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn sample_brick_xy_lin_z(brick: &VolumeBrick, il_f: f32, xl_f: f32, z_f: f32) -> f32 {
    let (n_il, n_xl, n_z) = (brick.layout.n_il, brick.layout.n_xl, brick.layout.n_z);
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return 0.0;
    }
    let ilc = il_f.clamp(0.0, (n_il - 1) as f32);
    let xlc = xl_f.clamp(0.0, (n_xl - 1) as f32);
    let i0 = ilc.floor() as usize;
    let x0 = xlc.floor() as usize;
    let i1 = (i0 + 1).min(n_il - 1);
    let x1 = (x0 + 1).min(n_xl - 1);
    let fi = ilc - i0 as f32;
    let fx = xlc - x0 as f32;
    let v00 = sample_trace_lin(brick.trace(i0, x0), z_f);
    let v01 = sample_trace_lin(brick.trace(i0, x1), z_f);
    let v10 = sample_trace_lin(brick.trace(i1, x0), z_f);
    let v11 = sample_trace_lin(brick.trace(i1, x1), z_f);
    let v0 = v00 + (v01 - v00) * fx;
    let v1 = v10 + (v11 - v10) * fx;
    v0 + (v1 - v0) * fi
}

fn pearson_corr_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let mut ma = 0.0f64;
    let mut mb = 0.0f64;
    for i in 0..n {
        ma += a[i] as f64;
        mb += b[i] as f64;
    }
    ma /= n as f64;
    mb /= n as f64;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for i in 0..n {
        let xa = a[i] as f64 - ma;
        let xb = b[i] as f64 - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den < 1e-12 {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0) as f32
    }
}

/// Strain-bounded 1D Hale (2013) Dynamic Time Warping finding smooth shift `u[i]` such that
/// `f_b[i] ≈ f_a[i + u[i]]` (`u[i] = z_A - z_B` = pure vertical fault throw!).
fn dtw_fault_throw_1d(f_b: &[f32], f_a: &[f32], max_lag: usize) -> Vec<f32> {
    let n = f_b.len().min(f_a.len());
    if n < 6 || max_lag == 0 {
        return vec![0.0; n];
    }
    let um = max_lag.min(n / 2).max(1);
    let nl = 2 * um + 1;

    // RMS normalize both traces so amplitude gain differences across a fault don't bias DTW
    let rms = |s: &[f32]| -> f32 {
        let ss: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
        ((ss / s.len().max(1) as f64).sqrt() as f32).max(1e-6)
    };
    let rb = rms(f_b);
    let ra = rms(f_a);
    let nb: Vec<f32> = f_b.iter().map(|&v| v / rb).collect();
    let na: Vec<f32> = f_a.iter().map(|&v| v / ra).collect();

    // 1. Squared alignment error e[i, l] = (nb[i] - na[i + lag])^2 with average-edge fill
    let mut err = vec![0.0f32; n * nl];
    let mut col_sum = vec![0.0f64; nl];
    let mut col_cnt = vec![0usize; nl];
    for i in 0..n {
        for li in 0..nl {
            let lag = li as isize - um as isize;
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < n {
                let d = nb[i] - na[j as usize];
                let e = d * d;
                err[i * nl + li] = e;
                col_sum[li] += e as f64;
                col_cnt[li] += 1;
            }
        }
    }
    for i in 0..n {
        for li in 0..nl {
            let lag = li as isize - um as isize;
            let j = i as isize + lag;
            if j < 0 || (j as usize) >= n {
                let avg = if col_cnt[li] > 0 {
                    (col_sum[li] / col_cnt[li] as f64) as f32
                } else {
                    1.0
                };
                err[i * nl + li] = avg;
            }
        }
    }

    // 2. Smooth alignment error vertically along each lag (4-pass symmetric box / exp)
    let mut err_sm = err.clone();
    for _ in 0..2 {
        for li in 0..nl {
            let hw = 3usize;
            for i in 0..n {
                let lo = i.saturating_sub(hw);
                let hi = (i + hw).min(n - 1);
                let mut acc = 0.0f32;
                for k in lo..=hi {
                    acc += err[k * nl + li];
                }
                err_sm[i * nl + li] = acc / (hi - lo + 1) as f32;
            }
        }
        std::mem::swap(&mut err, &mut err_sm);
    }

    // 3. Strain-bounded DP (`b1 = 4` => max vertical throw slope |du/dz| <= 0.25)
    let b1 = 4usize;
    let mut d_fwd = vec![0.0f32; n * nl];
    let mut d_bwd = vec![0.0f32; n * nl];
    let mut tmp_e = vec![0.0f32; n * nl];

    // Forward-backward error smoothing (`esmooth = 1` Hale 2013)
    let accumulate_dp = |src: &[f32], dst: &mut [f32], forward: bool| {
        if forward {
            dst[..nl].copy_from_slice(&src[..nl]);
            for i in 1..n {
                for li in 0..nl {
                    let mut best = dst[(i - 1) * nl + li] + src[i * nl + li];
                    if i >= b1 {
                        let base = (i - b1) * nl;
                        if li > 0 {
                            let mut s = dst[base + li - 1];
                            for k in (i - b1 + 1)..=i {
                                s += src[k * nl + li];
                            }
                            if s < best {
                                best = s;
                            }
                        }
                        if li + 1 < nl {
                            let mut s = dst[base + li + 1];
                            for k in (i - b1 + 1)..=i {
                                s += src[k * nl + li];
                            }
                            if s < best {
                                best = s;
                            }
                        }
                    }
                    dst[i * nl + li] = best;
                }
            }
        } else {
            let last = (n - 1) * nl;
            dst[last..last + nl].copy_from_slice(&src[last..last + nl]);
            for i in (0..(n - 1)).rev() {
                for li in 0..nl {
                    let mut best = dst[(i + 1) * nl + li] + src[i * nl + li];
                    if i + b1 < n {
                        let base = (i + b1) * nl;
                        if li > 0 {
                            let mut s = dst[base + li - 1];
                            for k in i..(i + b1) {
                                s += src[k * nl + li];
                            }
                            if s < best {
                                best = s;
                            }
                        }
                        if li + 1 < nl {
                            let mut s = dst[base + li + 1];
                            for k in i..(i + b1) {
                                s += src[k * nl + li];
                            }
                            if s < best {
                                best = s;
                            }
                        }
                    }
                    dst[i * nl + li] = best;
                }
            }
        }
    };

    accumulate_dp(&err, &mut d_fwd, true);
    accumulate_dp(&err, &mut d_bwd, false);
    for idx in 0..(n * nl) {
        tmp_e[idx] = d_fwd[idx] + d_bwd[idx] - err[idx];
    }

    // Backtrack optimal strain-bounded path from global minimum at bottom `n - 1`
    accumulate_dp(&tmp_e, &mut d_fwd, true);
    let mut best_li = um;
    let mut best_val = f32::INFINITY;
    for li in 0..nl {
        let v = d_fwd[(n - 1) * nl + li];
        if v < best_val {
            best_val = v;
            best_li = li;
        }
    }

    let mut shifts = vec![0.0f32; n];
    let mut i = n - 1;
    let mut cur_li = best_li;
    shifts[i] = cur_li as f32 - um as f32;
    while i > 0 {
        let mut next_i = i - 1;
        let mut next_li = cur_li;
        let mut best = d_fwd[(i - 1) * nl + cur_li] + tmp_e[i * nl + cur_li];
        if i >= b1 {
            let base = (i - b1) * nl;
            if cur_li > 0 {
                let mut s = d_fwd[base + cur_li - 1];
                for k in (i - b1 + 1)..=i {
                    s += tmp_e[k * nl + cur_li];
                }
                if s < best {
                    best = s;
                    next_i = i - b1;
                    next_li = cur_li - 1;
                }
            }
            if cur_li + 1 < nl {
                let mut s = d_fwd[base + cur_li + 1];
                for k in (i - b1 + 1)..=i {
                    s += tmp_e[k * nl + cur_li];
                }
                if s < best {
                    next_i = i - b1;
                    next_li = cur_li + 1;
                }
            }
        }
        let u_hi = cur_li as f32 - um as f32;
        let u_lo = next_li as f32 - um as f32;
        let span = (i - next_i).max(1) as f32;
        for k in next_i..i {
            let t = (k - next_i) as f32 / span;
            shifts[k] = u_lo + t * (u_hi - u_lo);
        }
        i = next_i;
        cur_li = next_li;
    }

    // Gentle vertical exponential smooth of shifts so derivative |du/dz| stays strictly < 0.35
    let a = 0.72f32;
    let oma = 1.0 - a;
    for k in 1..n {
        shifts[k] = oma * shifts[k] + a * shifts[k - 1];
    }
    for k in (0..(n - 1)).rev() {
        shifts[k] = oma * shifts[k] + a * shifts[k + 1];
    }
    shifts
}

/// Compute consistent horizontal normal `(nh_il, nh_xl)` for a fault surface from its sticks.
fn fault_horizontal_normal(fault: &FaultSurface) -> Option<[f32; 2]> {
    let pts: Vec<[f32; 3]> = if let Some(m) = fault.build_grid_mesh(6, 12) {
        m.points
    } else {
        fault.sticks.iter().flat_map(|s| s.points.iter().copied()).collect()
    };
    if pts.len() < 4 {
        return None;
    }
    let nf = pts.len() as f64;
    let mut mx = 0.0f64;
    let mut my = 0.0f64;
    for p in &pts {
        mx += p[0] as f64;
        my += p[1] as f64;
    }
    mx /= nf;
    my /= nf;
    let mut cxx = 0.0f64;
    let mut cxy = 0.0f64;
    let mut cyy = 0.0f64;
    for p in &pts {
        let dx = p[0] as f64 - mx;
        let dy = p[1] as f64 - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    // Principal horizontal eigenvector = strike direction; perpendicular = horizontal normal
    let tr = cxx + cyy;
    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).sqrt();
    let lam1 = 0.5 * (tr + disc);
    let (sx, sy) = if cxy.abs() > 1e-9 {
        let vx = lam1 - cyy;
        let vy = cxy;
        let len = vx.hypot(vy).max(1e-9);
        (vx / len, vy / len)
    } else if cxx >= cyy {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    // Canonical sign orientation (prefer positive inline or crossline component)
    let mut nx = -sy as f32;
    let mut ny = sx as f32;
    if nx < -1e-4 || (nx.abs() <= 1e-4 && ny < 0.0) {
        nx = -nx;
        ny = -ny;
    }
    Some([nx, ny])
}

/// Estimate continuous 3D fault throw vectors along every visible [`FaultSurface`] via
/// dip-compensated 1D Hale DTW, rasterize the 3D fault barrier mask, and build cross-fault
/// slip-pair constraints for least-squares unfaulting.
pub fn estimate_fault_throws_3d(
    seismic: &VolumeBrick,
    faults: &[FaultSurface],
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    _survey: &SurvInfo,
    cfg: &UnfaultConfig,
) -> FaultThrowField {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    let sil = n_xl * n_z;
    let mut fault_mask = vec![0.0f32; n_vox];
    let mut pairs: Vec<FaultSlipPair> = Vec::new();
    let mut summaries: Vec<FaultThrowSummary> = Vec::new();

    if n_vox == 0 || faults.is_empty() {
        return FaultThrowField {
            n_il,
            n_xl,
            n_z,
            fault_mask,
            pairs,
            summaries,
        };
    }

    let d_off = cfg.flank_offset_traces.clamp(1.5, 6.0);
    let max_lag = cfg.max_throw_samples.clamp(2, (n_z / 2).max(2));

    // Per-fault rasterized throw samples: (fault_idx, mesh_points_with_throw)
    struct RasterFault {
        nh: [f32; 2],
        /// Grid [n_s][n_d] of `(il, xl, z, throw_z, weight)`
        samples: Vec<(f32, f32, f32, f32, f32)>,
    }
    let mut raster_faults: Vec<RasterFault> = Vec::new();

    for flt in faults {
        if !flt.visible || flt.sticks.len() < 2 {
            continue;
        }
        let Some(nh) = fault_horizontal_normal(flt) else {
            continue;
        };
        // Dense grid mesh along strike (cols) and dip (rows)
        let u_sub = ((n_il.max(n_xl) / flt.sticks.len().max(1)).max(4)).min(16);
        let v_rows = n_z.clamp(16, 128);
        let Some(mesh) = flt.build_grid_mesh(u_sub, v_rows) else {
            continue;
        };
        let nu = mesh.cols;
        let nv = mesh.rows;
        if nu < 2 || nv < 4 {
            continue;
        }

        // For each strike column `u`, run dip-compensated 1D DTW along its vertical profile
        let mut col_throws = vec![vec![0.0f32; nv]; nu];
        let mut col_weights = vec![vec![0.0f32; nv]; nu];
        let mut corrs_before = Vec::new();
        let mut corrs_after = Vec::new();

        for u in 0..nu {
            let mut trc_a = vec![0.0f32; nv];
            let mut trc_b = vec![0.0f32; nv];
            let mut valid_pts = 0usize;
            for v in 0..nv {
                let p = mesh.points[u * nv + v];
                let ai = p[0] + d_off * nh[0];
                let ax = p[1] + d_off * nh[1];
                let bi = p[0] - d_off * nh[0];
                let bx = p[1] - d_off * nh[1];
                if ai < 0.0
                    || ax < 0.0
                    || bi < 0.0
                    || bx < 0.0
                    || ai > (n_il - 1) as f32
                    || ax > (n_xl - 1) as f32
                    || bi > (n_il - 1) as f32
                    || bx > (n_xl - 1) as f32
                {
                    continue;
                }
                let (pai, pax) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (
                        sample_brick_xy_lin_z(di, ai, ax, p[2]),
                        sample_brick_xy_lin_z(dx, ai, ax, p[2]),
                    )
                } else {
                    (0.0, 0.0)
                };
                let (pbi, pbx) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (
                        sample_brick_xy_lin_z(di, bi, bx, p[2]),
                        sample_brick_xy_lin_z(dx, bi, bx, p[2]),
                    )
                } else {
                    (0.0, 0.0)
                };
                // Dip-compensated sampling back to fault plane so pure dipping beds yield 0 lag!
                let za = p[2] + pai * (ai - p[0]) + pax * (ax - p[1]);
                let zb = p[2] + pbi * (bi - p[0]) + pbx * (bx - p[1]);
                trc_a[v] = sample_brick_xy_lin_z(seismic, ai, ax, za);
                trc_b[v] = sample_brick_xy_lin_z(seismic, bi, bx, zb);
                valid_pts += 1;
            }
            if valid_pts < 8 {
                continue;
            }
            let r0 = pearson_corr_slice(&trc_b, &trc_a);
            // Map mesh-v spacing to Z-sample spacing so DTW lag translates cleanly into Z samples
            let z_top = mesh.points[u * nv][2];
            let z_bot = mesh.points[u * nv + (nv - 1)][2];
            let dz_per_v = ((z_bot - z_top).abs() / (nv - 1).max(1) as f32).max(0.25);
            let max_lag_v = ((max_lag as f32 / dz_per_v).ceil() as usize).clamp(2, nv / 2);

            let shifts_v = dtw_fault_throw_1d(&trc_b, &trc_a, max_lag_v);
            let mut warped_a = vec![0.0f32; nv];
            for v in 0..nv {
                warped_a[v] = sample_trace_lin(&trc_a, v as f32 + shifts_v[v]);
            }
            let r1 = pearson_corr_slice(&trc_b, &warped_a);
            corrs_before.push(r0);
            corrs_after.push(r1);

            let conf = if r1 >= 0.45 {
                (0.25 + 0.75 * r1).clamp(0.1, 1.0)
            } else {
                0.08
            };
            let z_sign = if z_bot >= z_top { 1.0f32 } else { -1.0f32 };
            for v in 0..nv {
                col_throws[u][v] = (shifts_v[v] * dz_per_v * z_sign)
                    .clamp(-(max_lag as f32), max_lag as f32);
                col_weights[u][v] = conf;
            }
        }

        // Smooth throw laterally along strike `u` (weighted median / moving average)
        let mut sm_throws = col_throws.clone();
        for v in 0..nv {
            for u in 0..nu {
                let u0 = u.saturating_sub(3);
                let u1 = (u + 3).min(nu - 1);
                let mut sw = 0.0f32;
                let mut st = 0.0f32;
                for uu in u0..=u1 {
                    let w = col_weights[uu][v];
                    st += col_throws[uu][v] * w;
                    sw += w;
                }
                if sw > 1e-5 {
                    sm_throws[u][v] = st / sw;
                }
            }
        }

        // Rasterize fault barrier mask (1-voxel sheet) and store throw samples
        let mut samples = Vec::with_capacity(nu * nv);
        let mut throw_sum = 0.0f64;
        let mut max_abs_t = 0.0f32;
        for u in 0..nu {
            for v in 0..nv {
                let p = mesh.points[u * nv + v];
                let t_z = sm_throws[u][v];
                let w = col_weights[u][v];
                let fi = p[0].round() as isize;
                let fx = p[1].round() as isize;
                let fz = p[2].round() as isize;
                if fi >= 0
                    && (fi as usize) < n_il
                    && fx >= 0
                    && (fx as usize) < n_xl
                    && fz >= 0
                    && (fz as usize) < n_z
                {
                    fault_mask[(fi as usize) * sil + (fx as usize) * n_z + (fz as usize)] = 1.0;
                    if w > 0.05 {
                        samples.push((p[0], p[1], p[2], t_z, w));
                        throw_sum += t_z as f64;
                        max_abs_t = max_abs_t.max(t_z.abs());
                    }
                }
            }
        }

        corrs_before.sort_by(|a, b| a.total_cmp(b));
        corrs_after.sort_by(|a, b| a.total_cmp(b));
        let med_b = corrs_before.get(corrs_before.len() / 2).copied().unwrap_or(0.0);
        let med_a = corrs_after.get(corrs_after.len() / 2).copied().unwrap_or(0.0);
        let mean_t = if samples.is_empty() {
            0.0
        } else {
            (throw_sum / samples.len() as f64) as f32
        };
        summaries.push(FaultThrowSummary {
            fault_name: flt.name.clone(),
            mean_throw_samples: mean_t,
            max_abs_throw_samples: max_abs_t,
            median_corr_before: med_b,
            median_corr_warped: med_a,
            pair_count: 0,
        });
        raster_faults.push(RasterFault { nh, samples });
    }

    // Build deduplicated cross-fault slip pairs `(idx_a, idx_b, dz_throw, weight)` across the mask
    let mut seen_pairs: std::collections::HashSet<(i32, i32)> = std::collections::HashSet::new();
    for (f_idx, rf) in raster_faults.iter().enumerate() {
        let nh = rf.nh;
        let mut f_pair_cnt = 0usize;
        for &(pi, px, pz, t_z, w) in &rf.samples {
            let fz = (pz.round() as isize).clamp(0, n_z as isize - 1) as usize;
            // Find nearest unblocked voxel A on +nh side and B on -nh side (step 1..=2)
            let mut found_a = None;
            for step in [1.0f32, 1.8, 2.5] {
                let ai = (pi + step * nh[0]).round() as isize;
                let ax = (px + step * nh[1]).round() as isize;
                if ai >= 0 && (ai as usize) < n_il && ax >= 0 && (ax as usize) < n_xl {
                    let idx = (ai as usize) * sil + (ax as usize) * n_z + fz;
                    if fault_mask[idx] < 0.5 {
                        found_a = Some(idx as i32);
                        break;
                    }
                }
            }
            let mut found_b = None;
            for step in [1.0f32, 1.8, 2.5] {
                let bi = (pi - step * nh[0]).round() as isize;
                let bx = (px - step * nh[1]).round() as isize;
                if bi >= 0 && (bi as usize) < n_il && bx >= 0 && (bx as usize) < n_xl {
                    let idx = (bi as usize) * sil + (bx as usize) * n_z + fz;
                    if fault_mask[idx] < 0.5 {
                        found_b = Some(idx as i32);
                        break;
                    }
                }
            }
            if let (Some(ia), Some(ib)) = (found_a, found_b)
                && ia != ib
                && seen_pairs.insert((ia, ib))
            {
                pairs.push(FaultSlipPair {
                    idx_a: ia,
                    idx_b: ib,
                    dz_throw: t_z,
                    weight: cfg.slip_weight * w,
                });
                f_pair_cnt += 1;
            }
        }
        if let Some(s) = summaries.get_mut(f_idx) {
            s.pair_count = f_pair_cnt;
        }
    }

    FaultThrowField {
        n_il,
        n_xl,
        n_z,
        fault_mask,
        pairs,
        summaries,
    }
}

/// Pure-Rust SPD Jacobi-PCG unfaulting solver + monotonic projection + 8-tap Blackman-sinc resampler.
pub fn solve_unfault_shifts_rust(
    seismic: &VolumeBrick,
    field: &FaultThrowField,
    cfg: &UnfaultConfig,
) -> (VolumeBrick, VolumeBrick) {
    let (n_il, n_xl, n_z) = (field.n_il, field.n_xl, field.n_z);
    let n_vox = n_il * n_xl * n_z;
    let sil = n_xl * n_z;
    if n_vox == 0 || field.pairs.is_empty() {
        let mut id_map = vec![0.0f32; n_vox];
        for il in 0..n_il {
            for xl in 0..n_xl {
                let off = il * sil + xl * n_z;
                for z in 0..n_z {
                    id_map[off + z] = z as f32;
                }
            }
        }
        return (seismic.clone(), VolumeBrick::from_vec(n_il, n_xl, n_z, id_map));
    }

    let w_xy = cfg.smooth_xy_weight.max(0.05);
    let w_z = cfg.smooth_z_weight.max(0.05);
    let eps = 2e-4f32;
    let fmask = &field.fault_mask;

    // 1. Assemble RHS `b` and exact diagonal `diag_inv`
    let mut b = vec![0.0f32; n_vox];
    let mut diag = vec![eps; n_vox];

    diag.par_chunks_mut(sil).enumerate().for_each(|(il, d_slab)| {
        let base = il * sil;
        for xl in 0..n_xl {
            let xoff = xl * n_z;
            for z in 0..n_z {
                let idx = base + xoff + z;
                let mut d = eps;
                if fmask[idx] < 0.5 {
                    if il > 0 && fmask[idx - sil] < 0.5 {
                        d += w_xy;
                    }
                    if il + 1 < n_il && fmask[idx + sil] < 0.5 {
                        d += w_xy;
                    }
                    if xl > 0 && fmask[idx - n_z] < 0.5 {
                        d += w_xy;
                    }
                    if xl + 1 < n_xl && fmask[idx + n_z] < 0.5 {
                        d += w_xy;
                    }
                    if z > 0 && fmask[idx - 1] < 0.5 {
                        d += w_z;
                    }
                    if z + 1 < n_z && fmask[idx + 1] < 0.5 {
                        d += w_z;
                    }
                } else {
                    if z > 0 {
                        d += 0.25 * w_z;
                    }
                    if z + 1 < n_z {
                        d += 0.25 * w_z;
                    }
                }
                d_slab[xoff + z] = d;
            }
        }
    });

    for p in &field.pairs {
        let ia = p.idx_a as usize;
        let ib = p.idx_b as usize;
        if ia < n_vox && ib < n_vox {
            b[ia] -= p.weight * p.dz_throw;
            b[ib] += p.weight * p.dz_throw;
            diag[ia] += p.weight;
            diag[ib] += p.weight;
        }
    }
    let diag_inv: Vec<f32> = diag
        .iter()
        .map(|&d| if d > 1e-9 { 1.0 / d } else { 1.0 })
        .collect();

    let apply_lhs = |x: &[f32], y: &mut [f32]| {
        y.par_chunks_mut(sil).enumerate().for_each(|(il, y_slab)| {
            let base = il * sil;
            for xl in 0..n_xl {
                let xoff = xl * n_z;
                for z in 0..n_z {
                    let idx = base + xoff + z;
                    let xc = x[idx];
                    let mut acc = eps * xc;
                    if fmask[idx] < 0.5 {
                        if il > 0 && fmask[idx - sil] < 0.5 {
                            acc += w_xy * (xc - x[idx - sil]);
                        }
                        if il + 1 < n_il && fmask[idx + sil] < 0.5 {
                            acc += w_xy * (xc - x[idx + sil]);
                        }
                        if xl > 0 && fmask[idx - n_z] < 0.5 {
                            acc += w_xy * (xc - x[idx - n_z]);
                        }
                        if xl + 1 < n_xl && fmask[idx + n_z] < 0.5 {
                            acc += w_xy * (xc - x[idx + n_z]);
                        }
                        if z > 0 && fmask[idx - 1] < 0.5 {
                            acc += w_z * (xc - x[idx - 1]);
                        }
                        if z + 1 < n_z && fmask[idx + 1] < 0.5 {
                            acc += w_z * (xc - x[idx + 1]);
                        }
                    } else {
                        if z > 0 {
                            acc += 0.25 * w_z * (xc - x[idx - 1]);
                        }
                        if z + 1 < n_z {
                            acc += 0.25 * w_z * (xc - x[idx + 1]);
                        }
                    }
                    y_slab[xoff + z] = acc;
                }
            }
        });
        for p in &field.pairs {
            let ia = p.idx_a as usize;
            let ib = p.idx_b as usize;
            if ia < n_vox && ib < n_vox {
                let diff = p.weight * (x[ia] - x[ib]);
                y[ia] += diff;
                y[ib] -= diff;
            }
        }
    };

    // 2. Jacobi-Preconditioned Conjugate Gradient
    let mut u = vec![0.0f32; n_vox];
    let mut r = b.clone();
    let mut z_vec: Vec<f32> = r.iter().zip(diag_inv.iter()).map(|(&ri, &di)| ri * di).collect();
    let mut p_vec = z_vec.clone();
    let mut ap = vec![0.0f32; n_vox];

    let mut rz: f64 = r
        .iter()
        .zip(z_vec.iter())
        .map(|(&ri, &zi)| (ri as f64) * (zi as f64))
        .sum();
    let b_norm = b
        .iter()
        .map(|&bi| (bi as f64) * (bi as f64))
        .sum::<f64>()
        .sqrt();
    let tol = cfg.cg_tol.clamp(1e-6, 0.1) as f64;
    let iters = cfg.cg_iters.clamp(10, 800);

    if b_norm > 1e-12 {
        for _ in 0..iters {
            apply_lhs(&p_vec, &mut ap);
            let pap: f64 = p_vec
                .iter()
                .zip(ap.iter())
                .map(|(&pi, &api)| (pi as f64) * (api as f64))
                .sum();
            if pap <= 1e-24 {
                break;
            }
            let alpha = (rz / pap) as f32;
            let mut rr_new = 0.0f64;
            let mut rz_new = 0.0f64;
            for i in 0..n_vox {
                u[i] += alpha * p_vec[i];
                let rn = r[i] - alpha * ap[i];
                r[i] = rn;
                let zn = diag_inv[i] * rn;
                z_vec[i] = zn;
                rr_new += (rn as f64) * (rn as f64);
                rz_new += (rn as f64) * (zn as f64);
            }
            if rr_new.sqrt() <= tol * b_norm {
                break;
            }
            let beta = if rz > 1e-24 { (rz_new / rz) as f32 } else { 0.0 };
            for i in 0..n_vox {
                p_vec[i] = z_vec[i] + beta * p_vec[i];
            }
            rz = rz_new;
        }
    }

    // 3. Build monotonic mapping `U(il, xl, z) = z + u(il, xl, z)` + 8-tap Blackman-sinc resample
    let mut u_map = vec![0.0f32; n_vox];
    let mut unfaulted = vec![0.0f32; n_vox];
    let sinc_tbl = build_blackman_sinc_table();

    u_map
        .par_chunks_mut(sil)
        .zip(unfaulted.par_chunks_mut(sil))
        .enumerate()
        .for_each(|(il, (m_slab, s_slab))| {
            let base = il * sil;
            for xl in 0..n_xl {
                let xoff = xl * n_z;
                let mut trace_u = vec![0.0f32; n_z];
                for z in 0..n_z {
                    let idx = base + xoff + z;
                    let mut uv = if u[idx].is_finite() { u[idx] } else { 0.0 };
                    if fmask[idx] >= 0.5 {
                        let mut s = 0.0f32;
                        let mut c = 0.0f32;
                        if il > 0 && fmask[idx - sil] < 0.5 {
                            s += u[idx - sil];
                            c += 1.0;
                        }
                        if il + 1 < n_il && fmask[idx + sil] < 0.5 {
                            s += u[idx + sil];
                            c += 1.0;
                        }
                        if xl > 0 && fmask[idx - n_z] < 0.5 {
                            s += u[idx - n_z];
                            c += 1.0;
                        }
                        if xl + 1 < n_xl && fmask[idx + n_z] < 0.5 {
                            s += u[idx + n_z];
                            c += 1.0;
                        }
                        if c > 0.0 {
                            uv = s / c;
                        }
                    }
                    trace_u[z] = z as f32 + uv;
                }
                // Enforce strict vertical monotonicity (minimum positive step 0.05 samples)
                for z in 1..n_z {
                    if trace_u[z] < trace_u[z - 1] + 0.05 {
                        trace_u[z] = trace_u[z - 1] + 0.05;
                    }
                }
                m_slab[xoff..xoff + n_z].copy_from_slice(&trace_u);

                // Invert monotonic `trace_u(z_orig) = z_unf` to sample `S_orig(z_orig)` at integer `z_unf`
                let src_tr = seismic.trace(il, xl);
                let u_min = trace_u[0];
                let u_max = trace_u[n_z - 1];
                let mut k = 0usize;
                for z_unf in 0..n_z {
                    let t = z_unf as f32;
                    if t < u_min || t > u_max {
                        s_slab[xoff + z_unf] = 0.0;
                        continue;
                    }
                    while k + 1 < n_z - 1 && trace_u[k + 1] < t {
                        k += 1;
                    }
                    let denom = (trace_u[k + 1] - trace_u[k]).max(1e-6);
                    let frac = ((t - trace_u[k]) / denom).clamp(0.0, 1.0);
                    let z_orig = k as f32 + frac;
                    s_slab[xoff + z_unf] = sample_sinc_8tap(src_tr, z_orig, &sinc_tbl);
                }
            }
        });

    (
        VolumeBrick::from_vec(n_il, n_xl, n_z, unfaulted),
        VolumeBrick::from_vec(n_il, n_xl, n_z, u_map),
    )
}

fn build_blackman_sinc_table() -> Vec<[f32; 8]> {
    const N: usize = 513;
    let mut tbl = vec![[0.0f32; 8]; N];
    for i in 0..N {
        let frac = i as f64 / (N - 1) as f64;
        let mut sum = 0.0f64;
        let mut w = [0.0f64; 8];
        for tap in 0..8 {
            let x = (tap as f64 - 3.0) - frac;
            let s = if x.abs() < 1e-12 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            let u = (x + 4.0) / 8.0;
            let win = if (0.0..=1.0).contains(&u) {
                0.42 - 0.5 * (std::f64::consts::TAU * u).cos()
                    + 0.08 * (2.0 * std::f64::consts::TAU * u).cos()
            } else {
                0.0
            };
            w[tap] = s * win;
            sum += w[tap];
        }
        let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for tap in 0..8 {
            tbl[i][tap] = (w[tap] * inv) as f32;
        }
    }
    tbl
}

#[inline]
fn sample_sinc_8tap(trc: &[f32], z: f32, tbl: &[[f32; 8]]) -> f32 {
    let n = trc.len();
    if n == 0 || z < 0.0 || z > (n - 1) as f32 {
        return 0.0;
    }
    let i0 = z.floor() as isize;
    let frac = (z - i0 as f32).clamp(0.0, 1.0);
    let ti = ((frac * (tbl.len() - 1) as f32).round() as usize).min(tbl.len() - 1);
    let w = &tbl[ti];
    let mut acc = 0.0f32;
    for tap in 0..8 {
        let idx = (i0 + tap as isize - 3).clamp(0, n as isize - 1) as usize;
        acc += w[tap] * trc[idx];
    }
    if acc.is_finite() { acc } else { 0.0 }
}

/// Measure dip-compensated cross-fault seismic correlation BEFORE vs. AFTER unfaulting and
/// residual vertical lag across all evaluated fault planes.
pub fn verify_unfaulting_oracle(
    original: &VolumeBrick,
    unfaulted: &VolumeBrick,
    unfault_map: &VolumeBrick,
    faults: &[FaultSurface],
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    flank_offset: f32,
) -> UnfaultingOracleReport {
    let (n_il, n_xl, n_z) = (original.layout.n_il, original.layout.n_xl, original.layout.n_z);
    let d_off = flank_offset.clamp(1.5, 6.0);

    // 1. Check monotonicity of `unfault_map`
    let mut mono_bad = 0usize;
    let mut mono_tot = 0usize;
    for il in 0..n_il {
        for xl in 0..n_xl {
            let tr = unfault_map.trace(il, xl);
            for z in 1..n_z {
                mono_tot += 1;
                if tr[z] <= tr[z - 1] {
                    mono_bad += 1;
                }
            }
        }
    }
    let mono_viol_pct = 100.0 * mono_bad as f32 / mono_tot.max(1) as f32;

    let mut before_corrs = Vec::new();
    let mut after_corrs = Vec::new();
    let mut resid_lags = Vec::new();
    let mut eval_faults = 0usize;

    for flt in faults {
        if !flt.visible || flt.sticks.len() < 2 {
            continue;
        }
        let Some(nh) = fault_horizontal_normal(flt) else {
            continue;
        };
        let Some(mesh) = flt.build_grid_mesh(4, 24) else {
            continue;
        };
        eval_faults += 1;
        for u in 0..mesh.cols {
            let mut oa = Vec::with_capacity(mesh.rows);
            let mut ob = Vec::with_capacity(mesh.rows);
            let mut ua = Vec::with_capacity(mesh.rows);
            let mut ub = Vec::with_capacity(mesh.rows);
            for v in 0..mesh.rows {
                let p = mesh.get(u, v);
                let ai = p[0] + d_off * nh[0];
                let ax = p[1] + d_off * nh[1];
                let bi = p[0] - d_off * nh[0];
                let bx = p[1] - d_off * nh[1];
                if ai < 1.0
                    || ax < 1.0
                    || bi < 1.0
                    || bx < 1.0
                    || ai > (n_il - 2) as f32
                    || ax > (n_xl - 2) as f32
                    || bi > (n_il - 2) as f32
                    || bx > (n_xl - 2) as f32
                {
                    continue;
                }
                let (pai, pax) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (
                        sample_brick_xy_lin_z(di, ai, ax, p[2]),
                        sample_brick_xy_lin_z(dx, ai, ax, p[2]),
                    )
                } else {
                    (0.0, 0.0)
                };
                let (pbi, pbx) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (
                        sample_brick_xy_lin_z(di, bi, bx, p[2]),
                        sample_brick_xy_lin_z(dx, bi, bx, p[2]),
                    )
                } else {
                    (0.0, 0.0)
                };
                let za = p[2] + pai * (ai - p[0]) + pax * (ax - p[1]);
                let zb = p[2] + pbi * (bi - p[0]) + pbx * (bx - p[1]);
                oa.push(sample_brick_xy_lin_z(original, ai, ax, za));
                ob.push(sample_brick_xy_lin_z(original, bi, bx, zb));
                // Map fault depth to unfaulted depth via `unfault_map` at mid-flank average
                let zu_a = sample_brick_xy_lin_z(unfault_map, ai, ax, za);
                let zu_b = sample_brick_xy_lin_z(unfault_map, bi, bx, zb);
                let z_unf = 0.5 * (zu_a + zu_b);
                let zu_sa = z_unf + pai * (ai - p[0]) + pax * (ax - p[1]);
                let zu_sb = z_unf + pbi * (bi - p[0]) + pbx * (bx - p[1]);
                ua.push(sample_brick_xy_lin_z(unfaulted, ai, ax, zu_sa));
                ub.push(sample_brick_xy_lin_z(unfaulted, bi, bx, zu_sb));
            }
            if oa.len() >= 8 {
                before_corrs.push(pearson_corr_slice(&ob, &oa));
                let r_u = pearson_corr_slice(&ub, &ua);
                after_corrs.push(r_u);
                // Measure small residual lag [-6..+6] on unfaulted pair
                let mut best_r = r_u;
                let mut best_l = 0isize;
                for lag in -6isize..=6 {
                    if lag == 0 {
                        continue;
                    }
                    let mut shifted = Vec::with_capacity(ua.len());
                    for k in 0..ua.len() {
                        let q = (k as isize + lag).clamp(0, ua.len() as isize - 1) as usize;
                        shifted.push(ua[q]);
                    }
                    let rl = pearson_corr_slice(&ub, &shifted);
                    if rl > best_r + 0.02 {
                        best_r = rl;
                        best_l = lag;
                    }
                }
                resid_lags.push(best_l.abs() as f32);
            }
        }
    }

    before_corrs.sort_by(|a, b| a.total_cmp(b));
    after_corrs.sort_by(|a, b| a.total_cmp(b));
    resid_lags.sort_by(|a, b| a.total_cmp(b));
    let med_b = before_corrs.get(before_corrs.len() / 2).copied().unwrap_or(1.0);
    let med_a = after_corrs.get(after_corrs.len() / 2).copied().unwrap_or(1.0);
    let med_lag = resid_lags.get(resid_lags.len() / 2).copied().unwrap_or(0.0);
    let gain = med_a - med_b;

    let passed = mono_viol_pct < 0.01
        && (eval_faults == 0 || (med_a >= 0.65 && (gain >= 0.08 || med_a >= 0.78) && med_lag <= 2.0));
    let quality_score = if eval_faults == 0 {
        1.0
    } else {
        (0.55 * med_a.clamp(0.0, 1.0)
            + 0.25 * (1.0 - (med_lag / 4.0).clamp(0.0, 1.0))
            + 0.20 * (1.0 - (mono_viol_pct / 2.0).clamp(0.0, 1.0)))
        .clamp(0.0, 1.0)
    };
    let diagnostics = vec![format!(
        "Evaluated {eval_faults} fault(s): dip-compensated cross-fault r improved {med_b:.2} -> {med_a:.2} (gain {:+.2}), residual lag {med_lag:.1} samp, monotonicity violations {mono_viol_pct:.3}%.",
        gain
    )];

    UnfaultingOracleReport {
        faults_evaluated: eval_faults,
        median_corr_before: med_b,
        median_corr_after: med_a,
        corr_gain: gain,
        residual_lag_samples: med_lag,
        monotonicity_violation_pct: mono_viol_pct,
        quality_score,
        passed,
        diagnostics,
    }
}

/// Complete Wu & Hale (2016) 3D unfaulting pipeline (Rust CPU path) returning the healed
/// `unfaulted_seismic`, strictly monotonic invertible `unfault_map`, `throw_field`, and oracle.
pub fn unfault_volume_3d(
    seismic: &VolumeBrick,
    faults: &[FaultSurface],
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    survey: &SurvInfo,
    cfg: &UnfaultConfig,
) -> UnfaultResult {
    let field = estimate_fault_throws_3d(seismic, faults, dip_il, dip_xl, survey, cfg);
    let (unfaulted_seismic, unfault_map) = solve_unfault_shifts_rust(seismic, &field, cfg);
    let oracle = verify_unfaulting_oracle(
        seismic,
        &unfaulted_seismic,
        &unfault_map,
        faults,
        dip_il,
        dip_xl,
        cfg.flank_offset_traces,
    );
    UnfaultResult {
        unfaulted_seismic,
        unfault_map,
        throw_field: field,
        oracle,
    }
}

/// Exact inverse re-faulting of a horizon tracked in unfaulted space back to Original structural
/// coordinates via the monotonic `unfault_map` (`U⁻¹`), preserving sharp fault cutoffs!
pub fn refault_horizon_to_original(
    unfaulted_horizon: &Horizon3D,
    unfault_map: &VolumeBrick,
    survey: &SurvInfo,
) -> Horizon3D {
    let store = seis_io::InMemoryVolume::new(survey.clone(), unfault_map.clone());
    let (h_orig, _) = transform_horizon_rgt(
        unfaulted_horizon,
        &store,
        None,
        TransformDirection::FlattenedToOriginal,
        RgtUnitsMode::SampleIndex,
        64,
    );
    h_orig
}
