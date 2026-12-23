use rayon::prelude::*;
use seis_core::VolumeBrick;
use serde::{Deserialize, Serialize};

/// Configuration for 3D Gradient Structure Tensor (GST) dip & azimuth estimation
/// (structural dip-steering volume attributes).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DipConfig {
    /// Half-width (in samples) of the box-filter smoothing kernel along IL and XL.
    pub smooth_xy: usize,
    /// Half-width (in samples) of the box-filter smoothing kernel along Z.
    pub smooth_z: usize,
    /// Maximum allowed reflector dip in Z-samples per trace step.
    pub max_dip: f32,
}

impl Default for DipConfig {
    fn default() -> Self {
        Self {
            smooth_xy: 2,
            smooth_z: 4,
            max_dip: 3.0,
        }
    }
}

/// Output cubes from 3D Gradient Structure Tensor analysis.
#[derive(Debug, Clone)]
pub struct DipVolumeSet {
    /// Reflector slope along inline axis (`dz / dil`, samples per inline step).
    pub dip_il: VolumeBrick,
    /// Reflector slope along crossline axis (`dz / dxl`, samples per crossline step).
    pub dip_xl: VolumeBrick,
    /// Total structural dip magnitude `sqrt(dip_il^2 + dip_xl^2)`.
    pub dip_magnitude: VolumeBrick,
    /// Dip azimuth in degrees `[-180, 180]`.
    pub azimuth_deg: VolumeBrick,
    /// Structure-tensor planarity / coherence `(lambda1 - lambda2) / (lambda1 + lambda2 + eps)` in `[0, 1]`.
    pub coherence: VolumeBrick,
    /// Structure-tensor eigenvalue-dispersion Chaos in `[0, 1]`
    /// (0 = organized planar strata, 1 = chaotic/disturbed facies or noise).
    pub chaos: VolumeBrick,
}

/// Lightweight 3-cube slope & planarity output from 3D Gradient Structure Tensor analysis
/// (used by memory-bounded flattening pipelines that do not need azimuth/chaos).
#[derive(Debug, Clone)]
pub struct SlopeVolumeSet {
    pub dip_il: VolumeBrick,
    pub dip_xl: VolumeBrick,
    pub planarity: VolumeBrick,
}

/// In-place separable 3D box smooth reusing a single caller-supplied scratch brick (`tmp`).
/// Cuts transient smoothing RAM from 4× bricks down to 1× brick!
pub(crate) fn smooth_brick_separable_inplace(
    buf: &mut VolumeBrick,
    tmp: &mut VolumeBrick,
    r_xy: usize,
    r_z: usize,
) {
    let n_il = buf.layout.n_il;
    let n_xl = buf.layout.n_xl;
    let n_z = buf.layout.n_z;
    let stride_il = n_xl * n_z;

    // Pass 1: Z smoothing (buf -> tmp) with exact f64 O(1) sliding running sum
    if r_z == 0 || n_z <= 1 {
        tmp.data.copy_from_slice(&buf.data);
    } else {
        tmp.data
            .par_chunks_mut(n_z)
            .enumerate()
            .for_each(|(trace_idx, dst)| {
                let s = &buf.data[trace_idx * n_z..(trace_idx + 1) * n_z];
                let mut acc = 0.0f64;
                let mut cnt = 0usize;
                let init_hi = r_z.min(n_z - 1);
                for &v in &s[0..=init_hi] {
                    acc += v as f64;
                    cnt += 1;
                }
                dst[0] = (acc / cnt as f64) as f32;
                for z in 1..n_z {
                    if z + r_z < n_z {
                        acc += s[z + r_z] as f64;
                        cnt += 1;
                    }
                    if z > r_z {
                        acc -= s[z - r_z - 1] as f64;
                        cnt -= 1;
                    }
                    dst[z] = (acc / (cnt.max(1) as f64)) as f32;
                }
            });
    }

    if r_xy == 0 || (n_il <= 1 && n_xl <= 1) {
        std::mem::swap(&mut buf.data, &mut tmp.data);
        return;
    }

    // Pass 2: XL smoothing (tmp -> buf) with exact f64 O(1) sliding running sum (AVX2-friendly over Z)
    if n_xl <= 1 {
        buf.data.copy_from_slice(&tmp.data);
    } else {
        let init_hi_xl = r_xy.min(n_xl - 1);
        buf.data
            .par_chunks_mut(stride_il)
            .enumerate()
            .for_each_init(
                || vec![0.0f64; n_z],
                |acc, (il, dst_il)| {
                    let src_il = &tmp.data[il * stride_il..(il + 1) * stride_il];
                    acc.fill(0.0);
                    let mut cnt = 0usize;
                    for x in 0..=init_hi_xl {
                        let s = &src_il[x * n_z..(x + 1) * n_z];
                        for z in 0..n_z {
                            acc[z] += s[z] as f64;
                        }
                        cnt += 1;
                    }
                    let inv0 = 1.0 / (cnt.max(1) as f64);
                    let dst0 = &mut dst_il[0..n_z];
                    for z in 0..n_z {
                        dst0[z] = (acc[z] * inv0) as f32;
                    }
                    for xl in 1..n_xl {
                        if xl + r_xy < n_xl {
                            let s_add = &src_il[(xl + r_xy) * n_z..(xl + r_xy + 1) * n_z];
                            for z in 0..n_z {
                                acc[z] += s_add[z] as f64;
                            }
                            cnt += 1;
                        }
                        if xl > r_xy {
                            let s_sub = &src_il[(xl - r_xy - 1) * n_z..(xl - r_xy) * n_z];
                            for z in 0..n_z {
                                acc[z] -= s_sub[z] as f64;
                            }
                            cnt -= 1;
                        }
                        let inv = 1.0 / (cnt.max(1) as f64);
                        let dst = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                        for z in 0..n_z {
                            dst[z] = (acc[z] * inv) as f32;
                        }
                    }
                },
            );
    }

    // Pass 3: IL smoothing (buf -> tmp, then swap back into buf) with L1-resident f64 O(1) running sum
    if n_il <= 1 {
        return;
    }
    let block_il = n_il
        .div_ceil(rayon::current_num_threads().max(1))
        .max(8);
    tmp.data
        .par_chunks_mut(block_il * stride_il)
        .enumerate()
        .for_each_init(
            || vec![0.0f64; n_z],
            |acc, (blk_idx, out_blk)| {
                let il_start = blk_idx * block_il;
                let blk_n_il = out_blk.len() / stride_il;
                if blk_n_il == 0 {
                    return;
                }
                let lo0 = il_start.saturating_sub(r_xy);
                let hi0 = (il_start + r_xy).min(n_il - 1);
                for xl in 0..n_xl {
                    let xl_off = xl * n_z;
                    acc.fill(0.0);
                    let mut cnt = 0usize;
                    for i in lo0..=hi0 {
                        let s = &buf.data[i * stride_il + xl_off..i * stride_il + xl_off + n_z];
                        for z in 0..n_z {
                            acc[z] += s[z] as f64;
                        }
                        cnt += 1;
                    }
                    let inv0 = 1.0 / (cnt.max(1) as f64);
                    let d0 = &mut out_blk[xl_off..xl_off + n_z];
                    for z in 0..n_z {
                        d0[z] = (acc[z] * inv0) as f32;
                    }
                    for local_il in 1..blk_n_il {
                        let il = il_start + local_il;
                        if il + r_xy < n_il {
                            let s_add = &buf.data
                                [(il + r_xy) * stride_il + xl_off..(il + r_xy) * stride_il + xl_off + n_z];
                            for z in 0..n_z {
                                acc[z] += s_add[z] as f64;
                            }
                            cnt += 1;
                        }
                        if il > r_xy {
                            let s_sub = &buf.data[(il - r_xy - 1) * stride_il + xl_off
                                ..(il - r_xy - 1) * stride_il + xl_off + n_z];
                            for z in 0..n_z {
                                acc[z] -= s_sub[z] as f64;
                            }
                            cnt -= 1;
                        }
                        let inv = 1.0 / (cnt.max(1) as f64);
                        let dst = &mut out_blk
                            [local_il * stride_il + xl_off..local_il * stride_il + xl_off + n_z];
                        for z in 0..n_z {
                            dst[z] = (acc[z] * inv) as f32;
                        }
                    }
                }
            },
        );
    std::mem::swap(&mut buf.data, &mut tmp.data);
}

/// Separable 3D box filter smoothing (2 passes approximate a Gaussian cleanly and run in O(N)).
pub(crate) fn smooth_brick_separable(src: &VolumeBrick, r_xy: usize, r_z: usize) -> VolumeBrick {
    let mut out = src.clone();
    let mut tmp = VolumeBrick::zeros(src.layout.n_il, src.layout.n_xl, src.layout.n_z);
    smooth_brick_separable_inplace(&mut out, &mut tmp, r_xy, r_z);
    out
}

/// Exact 3×3 symmetric Jacobi eigensolver for `[[a, d, e], [d, b, f], [e, f, c]]`.
/// Returns `(principal_eigenvector, lambda1, lambda2, lambda3)` with `lambda1 >= lambda2 >= lambda3 >= 0`.
#[inline]
fn principal_eigen_3x3(
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
    f: f32,
) -> ([f32; 3], f32, f32, f32) {
    let trace = (a as f64) + (b as f64) + (c as f64);
    if !trace.is_finite() || trace <= 1e-18 {
        return ([0.0, 0.0, 1.0], 0.0, 0.0, 0.0);
    }

    let mut m = [
        [a as f64, d as f64, e as f64],
        [d as f64, b as f64, f as f64],
        [e as f64, f as f64, c as f64],
    ];
    let mut v = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    // 8 cyclic Jacobi sweeps drive off-diagonals to ~1e-15 on any 3x3 symmetric matrix.
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..8 {
        let mut max_off = 0.0f64;
        for &(p, q) in &PAIRS {
            let apq = m[p][q];
            max_off = max_off.max(apq.abs());
            if apq.abs() <= 1e-15 * trace {
                continue;
            }
            let app = m[p][p];
            let aqq = m[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let cs = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * cs;

            m[p][p] = app - t * apq;
            m[q][q] = aqq + t * apq;
            m[p][q] = 0.0;
            m[q][p] = 0.0;

            let r = 3 - p - q;
            let arp = m[r][p];
            let arq = m[r][q];
            m[r][p] = cs * arp - sn * arq;
            m[p][r] = m[r][p];
            m[r][q] = sn * arp + cs * arq;
            m[q][r] = m[r][q];

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = cs * vp - sn * vq;
                row[q] = sn * vp + cs * vq;
            }
        }
        if max_off <= 1e-14 * trace {
            break;
        }
    }

    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| m[j][j].total_cmp(&m[i][i]));
    let i0 = order[0];
    let i1 = order[1];
    let i2 = order[2];

    let l1 = m[i0][i0].max(0.0) as f32;
    let l2 = m[i1][i1].max(0.0).min(l1 as f64) as f32;
    let l3 = m[i2][i2].max(0.0).min(l2 as f64) as f32;

    let mut vx = v[0][i0];
    let mut vy = v[1][i0];
    let mut vz = v[2][i0];
    let norm = (vx * vx + vy * vy + vz * vz).sqrt();
    if norm > 1e-18 {
        vx /= norm;
        vy /= norm;
        vz /= norm;
    } else {
        vx = 0.0;
        vy = 0.0;
        vz = 1.0;
    }
    ([vx as f32, vy as f32, vz as f32], l1, l2, l3)
}

/// Compute smoothed 6-component structure tensor `(s_ii, s_xx, s_zz, s_ix, s_iz, s_xz)` in-place
/// with zero duplicate slab buffers (peak = 7 bricks total instead of 17 bricks!).
fn compute_smoothed_tensor_components(
    brick: &VolumeBrick,
    cfg: &DipConfig,
) -> (
    VolumeBrick,
    VolumeBrick,
    VolumeBrick,
    VolumeBrick,
    VolumeBrick,
    VolumeBrick,
) {
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;
    let stride_il = n_xl * n_z;

    let mut j_ii = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut j_xx = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut j_zz = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut j_ix = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut j_iz = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut j_xz = VolumeBrick::zeros(n_il, n_xl, n_z);

    // 1. Write gradient outer-products directly into j_* per inline slab (zero duplicate `slabs` Vec!).
    j_ii.data
        .par_chunks_mut(stride_il)
        .zip(j_xx.data.par_chunks_mut(stride_il))
        .zip(j_zz.data.par_chunks_mut(stride_il))
        .zip(j_ix.data.par_chunks_mut(stride_il))
        .zip(j_iz.data.par_chunks_mut(stride_il))
        .zip(j_xz.data.par_chunks_mut(stride_il))
        .enumerate()
        .for_each(|(il, (((((sii, sxx), szz), six), siz), sxz))| {
            let im = il.saturating_sub(1);
            let ip = (il + 1).min(n_il - 1);
            let di_scale = if ip > im { 1.0 / (ip - im) as f32 } else { 0.0 };

            for xl in 0..n_xl {
                let xm = xl.saturating_sub(1);
                let xp = (xl + 1).min(n_xl - 1);
                let dx_scale = if xp > xm { 1.0 / (xp - xm) as f32 } else { 0.0 };

                let t_c = brick.trace(il, xl);
                let t_im = brick.trace(im, xl);
                let t_ip = brick.trace(ip, xl);
                let t_xm = brick.trace(il, xm);
                let t_xp = brick.trace(il, xp);

                let base = xl * n_z;
                for z in 0..n_z {
                    let zm = z.saturating_sub(1);
                    let zp = (z + 1).min(n_z - 1);
                    let dz_scale = if zp > zm { 1.0 / (zp - zm) as f32 } else { 0.0 };

                    let gi = (t_ip[z] - t_im[z]) * di_scale;
                    let gx = (t_xp[z] - t_xm[z]) * dx_scale;
                    let gz = (t_c[zp] - t_c[zm]) * dz_scale;

                    let idx = base + z;
                    sii[idx] = gi * gi;
                    sxx[idx] = gx * gx;
                    szz[idx] = gz * gz;
                    six[idx] = gi * gx;
                    siz[idx] = gi * gz;
                    sxz[idx] = gx * gz;
                }
            }
        });

    // 2. Smooth each component in-place using ONE shared scratch brick (2 passes -> Gaussian-like).
    let mut tmp = VolumeBrick::zeros(n_il, n_xl, n_z);
    for _ in 0..2 {
        smooth_brick_separable_inplace(&mut j_ii, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
        smooth_brick_separable_inplace(&mut j_xx, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
        smooth_brick_separable_inplace(&mut j_zz, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
        smooth_brick_separable_inplace(&mut j_ix, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
        smooth_brick_separable_inplace(&mut j_iz, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
        smooth_brick_separable_inplace(&mut j_xz, &mut tmp, cfg.smooth_xy, cfg.smooth_z);
    }
    drop(tmp);

    (j_ii, j_xx, j_zz, j_ix, j_iz, j_xz)
}

/// Compute memory-minimal 3D local slopes (`dip_il`, `dip_xl`) and `planarity` on a brick.
pub fn compute_structure_tensor_slopes_brick(
    brick: &VolumeBrick,
    cfg: &DipConfig,
) -> SlopeVolumeSet {
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;
    let (s_ii, s_xx, s_zz, s_ix, s_iz, s_xz) = compute_smoothed_tensor_components(brick, cfg);

    let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut planarity = VolumeBrick::zeros(n_il, n_xl, n_z);
    let max_dip = cfg.max_dip.max(0.1);

    dip_il
        .data
        .par_iter_mut()
        .zip(dip_xl.data.par_iter_mut())
        .zip(planarity.data.par_iter_mut())
        .enumerate()
        .for_each(|(i, ((o_il, o_xl), o_pl))| {
            let ([vi, vx, vz], l1, l2, _l3) = principal_eigen_3x3(
                s_ii.data[i],
                s_xx.data[i],
                s_zz.data[i],
                s_ix.data[i],
                s_iz.data[i],
                s_xz.data[i],
            );
            let denom = if vz.abs() < 1e-4 {
                if vz >= 0.0 { 1e-4 } else { -1e-4 }
            } else {
                vz
            };
            *o_il = (-vi / denom).clamp(-max_dip, max_dip);
            *o_xl = (-vx / denom).clamp(-max_dip, max_dip);
            *o_pl = ((l1 - l2) / (l1 + l2 + 1e-12)).clamp(0.0, 1.0);
        });

    SlopeVolumeSet {
        dip_il,
        dip_xl,
        planarity,
    }
}

/// Compute 3D reflector dip (`dip_il`, `dip_xl`, `dip_magnitude`), `azimuth_deg`, and
/// structure-tensor `coherence` across a 3D seismic cube using the Gradient Structure Tensor.
///
/// Writes directly into output buffers in-place (eliminating the previous 13×–25× duplicate
/// slab/tuple allocations).
pub fn compute_structure_tensor_dip(brick: &VolumeBrick, cfg: &DipConfig) -> DipVolumeSet {
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;

    let (s_ii, s_xx, s_zz, s_ix, s_iz, s_xz) = compute_smoothed_tensor_components(brick, cfg);

    // Eigendecompose every voxel directly into output buffers in parallel (zero `results` Vec!).
    let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut dip_magnitude = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut azimuth_deg = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut coherence = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut chaos = VolumeBrick::zeros(n_il, n_xl, n_z);

    let max_dip = cfg.max_dip.max(0.1);
    dip_il
        .data
        .par_iter_mut()
        .zip(dip_xl.data.par_iter_mut())
        .zip(dip_magnitude.data.par_iter_mut())
        .zip(azimuth_deg.data.par_iter_mut())
        .zip(coherence.data.par_iter_mut())
        .zip(chaos.data.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((((o_il, o_xl), o_mag), o_azi), o_coh), o_ch))| {
            let ([vi, vx, vz], l1, l2, l3) = principal_eigen_3x3(
                s_ii.data[i],
                s_xx.data[i],
                s_zz.data[i],
                s_ix.data[i],
                s_iz.data[i],
                s_xz.data[i],
            );
            let denom = if vz.abs() < 1e-4 {
                if vz >= 0.0 { 1e-4 } else { -1e-4 }
            } else {
                vz
            };
            let dil = (-vi / denom).clamp(-max_dip, max_dip);
            let dxl = (-vx / denom).clamp(-max_dip, max_dip);
            *o_il = dil;
            *o_xl = dxl;
            *o_mag = (dil * dil + dxl * dxl).sqrt();
            *o_azi = dxl.atan2(dil).to_degrees();
            *o_coh = ((l1 - l2) / (l1 + l2 + 1e-12)).clamp(0.0, 1.0);
            *o_ch = (1.0 - (l1 - l2) / (l1 + l3 + 1e-12)).clamp(0.0, 1.0);
        });

    DipVolumeSet {
        dip_il,
        dip_xl,
        dip_magnitude,
        azimuth_deg,
        coherence,
        chaos,
    }
}

/// Structurally-oriented Dip-Steered Median Filter (`DipSteeredMedian`).
/// Smooths random seismic noise along local reflector dip while preserving sharp fault breaks.
pub fn dip_steered_median_filter(
    seismic: &VolumeBrick,
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    radius_xy: usize,
) -> VolumeBrick {
    let n_il = seismic.layout.n_il;
    let n_xl = seismic.layout.n_xl;
    let n_z = seismic.layout.n_z;
    let r = radius_xy.clamp(1, 3) as isize;
    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return out;
    }
    let stride_il = n_xl * n_z;

    out.data
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, dst_il)| {
            let mut vals = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
            for xl in 0..n_xl {
                let dst_trc = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                let d_il_trc = dip_il.trace(il, xl);
                let d_xl_trc = dip_xl.trace(il, xl);
                for z in 0..n_z {
                    let p_il = d_il_trc[z];
                    let p_xl = d_xl_trc[z];
                    vals.clear();
                    for di in -r..=r {
                        let ni = (il as isize + di).clamp(0, (n_il - 1) as isize) as usize;
                        let eff_di = (ni as isize - il as isize) as f32;
                        for dx in -r..=r {
                            let nx = (xl as isize + dx).clamp(0, (n_xl - 1) as isize) as usize;
                            let eff_dx = (nx as isize - xl as isize) as f32;
                            let zf = (z as f32 + p_il * eff_di + p_xl * eff_dx)
                                .clamp(0.0, (n_z - 1) as f32);
                            let z0 = zf.floor() as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            let trc = seismic.trace(ni, nx);
                            vals.push(trc[z0] * (1.0 - f) + trc[z1] * f);
                        }
                    }
                    let mid = vals.len() / 2;
                    let (_, med, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    dst_trc[z] = *med;
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structure_tensor_recovers_planar_dip() {
        // Synthetic dipping plane: z_event(il, xl) = 16 + 0.5 * il - 0.25 * xl
        let (n_il, n_xl, n_z) = (18, 18, 48);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = 16.0 + 0.5 * il as f32 - 0.25 * xl as f32;
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    let val = (dz * 0.55).cos() * (-(dz * dz) / 36.0).exp();
                    brick.set(il, xl, z, val);
                }
            }
        }
        let res = compute_structure_tensor_dip(
            &brick,
            &DipConfig {
                smooth_xy: 2,
                smooth_z: 3,
                max_dip: 3.0,
            },
        );
        // Check interior voxel near the dipping reflector
        let il = 9;
        let xl = 9;
        let z = (16.0 + 0.5 * il as f32 - 0.25 * xl as f32).round() as usize;
        let est_il = res.dip_il.get(il, xl, z);
        let est_xl = res.dip_xl.get(il, xl, z);
        let coh = res.coherence.get(il, xl, z);
        assert!(
            (est_il - 0.5).abs() < 0.15,
            "expected dip_il ~ 0.5, got {est_il}"
        );
        assert!(
            (est_xl + 0.25).abs() < 0.15,
            "expected dip_xl ~ -0.25, got {est_xl}"
        );
        assert!(coh > 0.7, "planar reflector coherence should be high: {coh}");

        // Verify dip-steered median filter preserves coherent dipping signal
        let filtered = dip_steered_median_filter(&brick, &res.dip_il, &res.dip_xl, 1);
        assert!(filtered.get(il, xl, z).is_finite());
        assert!((filtered.get(il, xl, z) - brick.get(il, xl, z)).abs() < 0.25);
    }

    #[test]
    fn jacobi_eigensolver_handles_inline_invariant_fault_without_deflation_failure() {
        // Purely 2D dipping fault (gi == 0, only gx & gz nonzero): tensor has an exact zero row/col.
        let ([vi, vx, vz], l1, l2, l3) = principal_eigen_3x3(0.0, 4.0, 9.0, 0.0, 0.0, 5.0);
        assert!(vi.abs() < 1e-5, "expected vi ~ 0, got {vi}");
        assert!(l1 > l2 && l2 >= l3 && l3.abs() < 1e-4, "eigenvalues: {l1}, {l2}, {l3}");
        // Verify A * v = l1 * v
        let avx = 4.0 * vx + 5.0 * vz;
        let avz = 5.0 * vx + 9.0 * vz;
        assert!((avx - l1 * vx).abs() < 1e-4);
        assert!((avz - l1 * vz).abs() < 1e-4);
    }

    #[test]
    fn running_sum_separable_smoother_matches_exact_3d_box_reference() {
        let (n_il, n_xl, n_z) = (25, 19, 29);
        let mut src = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let v = ((il * 7 + xl * 13 + z * 3) as f32 * 0.17).sin() * 10.0 + (il as f32 * 0.2);
                    src.set(il, xl, z, v);
                }
            }
        }
        for &(r_xy, r_z) in &[(1usize, 2usize), (4, 3), (0, 2), (3, 0)] {
            let fast = smooth_brick_separable(&src, r_xy, r_z);
            // Independent exact 3D separable box reference
            let mut p1 = VolumeBrick::zeros(n_il, n_xl, n_z);
            for il in 0..n_il {
                for xl in 0..n_xl {
                    for z in 0..n_z {
                        let lo = z.saturating_sub(r_z);
                        let hi = (z + r_z).min(n_z - 1);
                        let sum: f64 = (lo..=hi).map(|k| src.get(il, xl, k) as f64).sum();
                        p1.set(il, xl, z, (sum / (hi - lo + 1) as f64) as f32);
                    }
                }
            }
            let mut p2 = VolumeBrick::zeros(n_il, n_xl, n_z);
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let lo = xl.saturating_sub(r_xy);
                    let hi = (xl + r_xy).min(n_xl - 1);
                    for z in 0..n_z {
                        let sum: f64 = (lo..=hi).map(|x| p1.get(il, x, z) as f64).sum();
                        p2.set(il, xl, z, (sum / (hi - lo + 1) as f64) as f32);
                    }
                }
            }
            let mut p3 = VolumeBrick::zeros(n_il, n_xl, n_z);
            for il in 0..n_il {
                let lo = il.saturating_sub(r_xy);
                let hi = (il + r_xy).min(n_il - 1);
                for xl in 0..n_xl {
                    for z in 0..n_z {
                        let sum: f64 = (lo..=hi).map(|i| p2.get(i, xl, z) as f64).sum();
                        p3.set(il, xl, z, (sum / (hi - lo + 1) as f64) as f32);
                    }
                }
            }
            let max_err = fast
                .data
                .iter()
                .zip(p3.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "O(1) running sum mismatch for r_xy={r_xy}, r_z={r_z}: max_err={max_err}"
            );
        }
    }
}
