use rayon::prelude::*;
use seis_core::{SliceData, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::dip::{
    DipConfig, compute_structure_tensor_slopes_brick, smooth_brick_separable,
};

/// Output cubes from 3D volumetric multispectral reflector curvature analysis
/// (Al-Dossary & Marfurt, 2006).
#[derive(Debug, Clone)]
pub struct CurvatureVolumeSet {
    /// Most-positive principal curvature `k_pos` (highlights anticlines, mounds, levee crests).
    pub most_positive: VolumeBrick,
    /// Most-negative principal curvature `k_neg` (highlights synclines, channel thalwegs, flexures).
    pub most_negative: VolumeBrick,
    /// Mean curvature `(k_pos + k_neg) / 2`.
    pub mean_curvature: VolumeBrick,
}

/// Gray-Level Co-Occurrence Matrix (GLCM) spatial texture attribute maps for a 2D seismic slice
/// or horizon/stratal surface (Mohebian et al., 2018).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlcmTextureSet {
    pub width: usize,
    pub height: usize,
    /// Angular second moment (order/uniformity; typically lower inside heterogeneous channels).
    pub energy: Vec<f32>,
    /// Inverse difference moment (local smoothness; lower inside channels).
    pub homogeneity: Vec<f32>,
    /// Local intensity contrast.
    pub contrast: Vec<f32>,
    /// Shannon entropy (disorder; typically higher inside coarse-grained channel fills).
    pub entropy: Vec<f32>,
}

/// Fast 3D seismic Sobel edge-detection gradient magnitude normalized by local window energy.
/// Uses the classic 3×3 lateral Sobel kernels along Inline & Crossline averaged over a
/// vertical window `[-z_half_window, +z_half_window]` to highlight faults & channel boundaries.
pub fn compute_sobel_3d(seismic: &VolumeBrick, z_half_window: usize) -> VolumeBrick {
    let n_il = seismic.layout.n_il;
    let n_xl = seismic.layout.n_xl;
    let n_z = seismic.layout.n_z;
    let hw = z_half_window.clamp(0, 16);
    let stride_il = n_xl * n_z;

    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return out;
    }

    out.data
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; n_z + 1], vec![0.0f64; n_z + 1]),
            |(pref_g, pref_e), (il, dst_il)| {
                let im = il.saturating_sub(1);
                let ip = (il + 1).min(n_il - 1);

                for xl in 0..n_xl {
                    let xm = xl.saturating_sub(1);
                    let xp = (xl + 1).min(n_xl - 1);

                    let t_mm = seismic.trace(im, xm);
                    let t_m0 = seismic.trace(im, xl);
                    let t_mp = seismic.trace(im, xp);
                    let t_0m = seismic.trace(il, xm);
                    let t_00 = seismic.trace(il, xl);
                    let t_0p = seismic.trace(il, xp);
                    let t_pm = seismic.trace(ip, xm);
                    let t_p0 = seismic.trace(ip, xl);
                    let t_pp = seismic.trace(ip, xp);

                    // Exact f64 prefix sums give O(n_z) regardless of `z_half_window` with zero per-trace allocs!
                    pref_g[0] = 0.0;
                    pref_e[0] = 0.0;
                    for z in 0..n_z {
                        let g_il = (t_pm[z] + 2.0 * t_p0[z] + t_pp[z])
                            - (t_mm[z] + 2.0 * t_m0[z] + t_mp[z]);
                        let g_xl = (t_mp[z] + 2.0 * t_0p[z] + t_pp[z])
                            - (t_mm[z] + 2.0 * t_0m[z] + t_pm[z]);
                        pref_g[z + 1] = pref_g[z] + (g_il as f64) * (g_il as f64)
                            + (g_xl as f64) * (g_xl as f64);
                        pref_e[z + 1] = pref_e[z]
                            + (t_mm[z] as f64) * (t_mm[z] as f64)
                            + (t_m0[z] as f64) * (t_m0[z] as f64)
                            + (t_mp[z] as f64) * (t_mp[z] as f64)
                            + (t_0m[z] as f64) * (t_0m[z] as f64)
                            + (t_00[z] as f64) * (t_00[z] as f64)
                            + (t_0p[z] as f64) * (t_0p[z] as f64)
                            + (t_pm[z] as f64) * (t_pm[z] as f64)
                            + (t_p0[z] as f64) * (t_p0[z] as f64)
                            + (t_pp[z] as f64) * (t_pp[z] as f64);
                    }

                    let dst_trc = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                    for z in 0..n_z {
                        let z0 = z.saturating_sub(hw);
                        let z1 = (z + hw + 1).min(n_z);
                        let sum_g = (pref_g[z1] - pref_g[z0]).max(0.0);
                        let sum_e = (pref_e[z1] - pref_e[z0]).max(0.0);
                        // Normalized Sobel discontinuity in [0, 1]
                        let norm = (sum_g / (16.0 * sum_e + 1e-10)).sqrt() as f32;
                        dst_trc[z] = norm.clamp(0.0, 1.0);
                    }
                }
            },
        );

    out
}

/// Dip-Guided Variance (`1.0 - semblance`) calculated after aligning neighboring traces along
/// the local reflector dip `(dip_il, dip_xl)`. Suppresses false edge artifacts on dipping strata.
pub fn compute_dip_guided_variance(
    seismic: &VolumeBrick,
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    radius_xy: usize,
    z_half_window: usize,
) -> VolumeBrick {
    let n_il = seismic.layout.n_il;
    let n_xl = seismic.layout.n_xl;
    let n_z = seismic.layout.n_z;
    let r = radius_xy.clamp(1, 2) as isize;
    let hw = z_half_window.max(1) as isize;
    let stride_il = n_xl * n_z;

    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return out;
    }
    out.data
        .par_chunks_mut(stride_il)
        .enumerate()
        .for_each(|(il, dst_il)| {
            let mut offsets = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
            for di in -r..=r {
                let ni = (il as isize + di).clamp(0, (n_il - 1) as isize) as usize;
                let eff_di = (ni as isize - il as isize) as f32;
                for dx in -r..=r {
                    offsets.push((eff_di, dx, ni));
                }
            }

            for xl in 0..n_xl {
                let dst_trc = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                let d_il_trc = dip_il.trace(il, xl);
                let d_xl_trc = dip_xl.trace(il, xl);

                for z in 0..n_z {
                    let p_il = d_il_trc[z];
                    let p_xl = d_xl_trc[z];
                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    let mut n_traces = 0usize;

                    for dz in -hw..=hw {
                        let z_base = z as isize + dz;
                        if z_base < 0 || z_base >= n_z as isize {
                            continue;
                        }
                        let mut sum_t = 0.0f64;
                        let mut sum_sq = 0.0f64;
                        let mut cnt = 0usize;

                        for &(eff_di, dx, ni) in &offsets {
                            let nx = (xl as isize + dx).clamp(0, (n_xl - 1) as isize) as usize;
                            let eff_dx = (nx as isize - xl as isize) as f32;
                            let zf = (z_base as f32 + p_il * eff_di + p_xl * eff_dx)
                                .clamp(0.0, (n_z - 1) as f32);
                            let z0 = zf.floor() as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            let trc = seismic.trace(ni, nx);
                            let v = (trc[z0] * (1.0 - f) + trc[z1] * f) as f64;
                            sum_t += v;
                            sum_sq += v * v;
                            cnt += 1;
                        }
                        num += sum_t * sum_t;
                        den += (cnt as f64) * sum_sq;
                        n_traces = cnt;
                    }

                    let semblance = if den > 1e-12 && n_traces > 0 {
                        (num / den).clamp(0.0, 1.0) as f32
                    } else {
                        1.0
                    };
                    dst_trc[z] = (1.0 - semblance).clamp(0.0, 1.0);
                }
            }
        });

    out
}

/// Compute 3D volumetric multispectral reflector curvature (`k_pos`, `k_neg`, `k_mean`)
/// from the smoothed dip field `(dip_il, dip_xl)`. Larger `smooth_xy` produces regional
/// long-wavelength curvature; smaller `smooth_xy` captures fine geomorphic channel relief.
pub fn compute_curvature_3d(
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    smooth_xy: usize,
    smooth_z: usize,
) -> CurvatureVolumeSet {
    let p = if smooth_xy > 0 || smooth_z > 0 {
        smooth_brick_separable(dip_il, smooth_xy, smooth_z)
    } else {
        dip_il.clone()
    };
    let q = if smooth_xy > 0 || smooth_z > 0 {
        smooth_brick_separable(dip_xl, smooth_xy, smooth_z)
    } else {
        dip_xl.clone()
    };

    let n_il = p.layout.n_il;
    let n_xl = p.layout.n_xl;
    let n_z = p.layout.n_z;
    let stride_il = n_xl * n_z;

    let mut most_positive = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut most_negative = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut mean_curvature = VolumeBrick::zeros(n_il, n_xl, n_z);

    let slabs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_il)
        .into_par_iter()
        .map(|il| {
            let im = il.saturating_sub(1);
            let ip = (il + 1).min(n_il - 1);
            let di_scale = if ip > im { 1.0 / (ip - im) as f32 } else { 0.0 };

            let mut kpos = vec![0.0f32; stride_il];
            let mut kneg = vec![0.0f32; stride_il];
            let mut kmean = vec![0.0f32; stride_il];

            for xl in 0..n_xl {
                let xm = xl.saturating_sub(1);
                let xp = (xl + 1).min(n_xl - 1);
                let dx_scale = if xp > xm { 1.0 / (xp - xm) as f32 } else { 0.0 };

                let p_im = p.trace(im, xl);
                let p_ip = p.trace(ip, xl);
                let p_xm = p.trace(il, xm);
                let p_xp = p.trace(il, xp);

                let q_im = q.trace(im, xl);
                let q_ip = q.trace(ip, xl);
                let q_xm = q.trace(il, xm);
                let q_xp = q.trace(il, xp);

                let base = xl * n_z;
                for z in 0..n_z {
                    // Small-slope Hessian of reflector surface z(il, xl):
                    // a = d^2z/dil^2 = dp/dil, b = d^2z/dxl^2 = dq/dxl, c = 0.5*(dp/dxl + dq/dil)
                    let a = (p_ip[z] - p_im[z]) * di_scale;
                    let b = (q_xp[z] - q_xm[z]) * dx_scale;
                    let c = 0.5 * ((p_xp[z] - p_xm[z]) * dx_scale + (q_ip[z] - q_im[z]) * di_scale);
                    let km = 0.5 * (a + b);
                    let disc = ((0.5 * (a - b)).powi(2) + c * c).sqrt();
                    let idx = base + z;
                    kpos[idx] = km + disc;
                    kneg[idx] = km - disc;
                    kmean[idx] = km;
                }
            }
            (kpos, kneg, kmean)
        })
        .collect();

    for (il, (kp, kn, km)) in slabs.into_iter().enumerate() {
        let off = il * stride_il;
        most_positive.data[off..off + stride_il].copy_from_slice(&kp);
        most_negative.data[off..off + stride_il].copy_from_slice(&kn);
        mean_curvature.data[off..off + stride_il].copy_from_slice(&km);
    }

    CurvatureVolumeSet {
        most_positive,
        most_negative,
        mean_curvature,
    }
}

/// Convenience helper: compute structure tensor + dip-guided variance in a single call
/// for demand-driven attribute evaluation.
pub fn compute_dip_guided_variance_direct(
    seismic: &VolumeBrick,
    radius_xy: usize,
    z_half_window: usize,
) -> VolumeBrick {
    let dip = compute_structure_tensor_slopes_brick(
        seismic,
        &DipConfig {
            smooth_xy: 2,
            smooth_z: 3,
            max_dip: 3.0,
        },
    );
    compute_dip_guided_variance(seismic, &dip.dip_il, &dip.dip_xl, radius_xy, z_half_window)
}

/// Convenience helper: compute structure tensor + 3D curvature directly on a brick.
pub fn compute_curvature_direct(
    seismic: &VolumeBrick,
    smooth_xy: usize,
    smooth_z: usize,
) -> CurvatureVolumeSet {
    let dip = compute_structure_tensor_slopes_brick(
        seismic,
        &DipConfig {
            smooth_xy: 2,
            smooth_z: 3,
            max_dip: 3.0,
        },
    );
    compute_curvature_3d(&dip.dip_il, &dip.dip_xl, smooth_xy, smooth_z)
}

/// Compute Gray-Level Co-Occurrence Matrix (GLCM) spatial texture attributes on a 2D slice
/// (horizontal + vertical symmetric co-occurrence pairs in a `(2*radius + 1)^2` neighborhood).
pub fn compute_glcm_slice(slice: &SliceData, levels: usize, window_radius: usize) -> GlcmTextureSet {
    let w = slice.width;
    let h = slice.height;
    let n_levels = levels.clamp(4, 32);
    let r = window_radius.clamp(1, 6) as isize;
    let n = w * h;

    // Quantize finite slice values to `[0, n_levels - 1]`.
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in &slice.values {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    let span = (vmax - vmin).max(1e-9);
    let quant: Vec<u8> = slice
        .values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                0u8
            } else {
                let norm = ((v - vmin) / span).clamp(0.0, 1.0);
                (norm * (n_levels - 1) as f32).round() as u8
            }
        })
        .collect();

    let rows: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut en = vec![0.0f32; w];
            let mut ho = vec![0.0f32; w];
            let mut co = vec![0.0f32; w];
            let mut ent = vec![0.0f32; w];
            let mut mat = vec![0u32; n_levels * n_levels];

            for x in 0..w {
                mat.fill(0);
                let mut total_pairs = 0u32;
                let y0 = (y as isize - r).max(0) as usize;
                let y1 = (y as isize + r).min(h as isize - 1) as usize;
                let x0 = (x as isize - r).max(0) as usize;
                let x1 = (x as isize + r).min(w as isize - 1) as usize;

                for yy in y0..=y1 {
                    let row_off = yy * w;
                    for xx in x0..=x1 {
                        let a = quant[row_off + xx] as usize;
                        // Horizontal neighbor
                        if xx + 1 <= x1 {
                            let b = quant[row_off + xx + 1] as usize;
                            mat[a * n_levels + b] += 1;
                            mat[b * n_levels + a] += 1;
                            total_pairs += 2;
                        }
                        // Vertical neighbor
                        if yy + 1 <= y1 {
                            let b = quant[(yy + 1) * w + xx] as usize;
                            mat[a * n_levels + b] += 1;
                            mat[b * n_levels + a] += 1;
                            total_pairs += 2;
                        }
                    }
                }

                if total_pairs == 0 {
                    continue;
                }
                let inv_tot = 1.0 / total_pairs as f32;
                let mut e_acc = 0.0f32;
                let mut h_acc = 0.0f32;
                let mut c_acc = 0.0f32;
                let mut s_acc = 0.0f32;

                for i in 0..n_levels {
                    for j in 0..n_levels {
                        let cnt = mat[i * n_levels + j];
                        if cnt == 0 {
                            continue;
                        }
                        let p = cnt as f32 * inv_tot;
                        let diff = (i as f32 - j as f32).abs();
                        e_acc += p * p;
                        h_acc += p / (1.0 + diff * diff);
                        c_acc += p * diff * diff;
                        s_acc -= p * p.ln();
                    }
                }
                en[x] = e_acc;
                ho[x] = h_acc;
                co[x] = c_acc;
                ent[x] = s_acc;
            }
            (en, ho, co, ent)
        })
        .collect();

    let mut energy = Vec::with_capacity(n);
    let mut homogeneity = Vec::with_capacity(n);
    let mut contrast = Vec::with_capacity(n);
    let mut entropy = Vec::with_capacity(n);
    for (en, ho, co, ent) in rows {
        energy.extend_from_slice(&en);
        homogeneity.extend_from_slice(&ho);
        contrast.extend_from_slice(&co);
        entropy.extend_from_slice(&ent);
    }

    GlcmTextureSet {
        width: w,
        height: h,
        energy,
        homogeneity,
        contrast,
        entropy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::SliceAxis;

    #[test]
    fn dip_guided_variance_suppresses_dipping_layer_false_edges() {
        // Coherent dipping reflector with a sharp vertical fault offset at xl = 10.
        let (n_il, n_xl, n_z) = (12, 20, 48);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let fault_throw = if xl >= 10 { 5.0 } else { 0.0 };
                let z0 = 16.0 + 0.6 * xl as f32 + fault_throw;
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    brick.set(il, xl, z, (dz * 0.55).cos() * (-(dz * dz) / 36.0).exp());
                }
            }
        }
        let dip = compute_structure_tensor_slopes_brick(&brick, &DipConfig::default());
        let var = compute_dip_guided_variance(&brick, &dip.dip_il, &dip.dip_xl, 1, 3);
        let smooth_z = (16.0 + 0.6 * 4.0) as usize;
        let fault_z = (16.0 + 0.6 * 10.0 + 2.5) as usize;
        let v_smooth = var.get(6, 4, smooth_z);
        let v_fault = var.get(6, 10, fault_z);
        assert!(
            v_smooth < 0.15 && v_fault > 0.35,
            "expected dipping smooth ({v_smooth}) << fault ({v_fault})"
        );
    }

    #[test]
    fn curvature_3d_distinguishes_syncline_channel_from_anticline_mound() {
        // Construct a clean parabolic dome/anticline (z increases away from center -> d^2z/dx^2 > 0)
        // vs a trough/channel (z decreases away from center -> d^2z/dx^2 < 0).
        let (n_il, n_xl, n_z) = (16, 16, 64);
        let mut mound = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut channel = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let r2 = ((il as f32 - 8.0).powi(2) + (xl as f32 - 8.0).powi(2)) * 0.06;
                let z_mound = 24.0 + r2; // shallowest at center -> positive second derivative in z(x)
                let z_chan = 38.0 - r2; // deepest at center -> negative second derivative in z(x)
                for z in 0..n_z {
                    let dm = z as f32 - z_mound;
                    let dc = z as f32 - z_chan;
                    mound.set(il, xl, z, (dm * 0.5).cos() * (-(dm * dm) / 32.0).exp());
                    channel.set(il, xl, z, (dc * 0.5).cos() * (-(dc * dc) / 32.0).exp());
                }
            }
        }
        let cm = compute_curvature_direct(&mound, 1, 1);
        let cc = compute_curvature_direct(&channel, 1, 1);
        assert!(
            cm.mean_curvature.get(8, 8, 24) > 0.02,
            "expected positive curvature at anticline crest, got {}",
            cm.mean_curvature.get(8, 8, 24)
        );
        assert!(
            cc.mean_curvature.get(8, 8, 38) < -0.02,
            "expected negative curvature at channel base, got {}",
            cc.mean_curvature.get(8, 8, 38)
        );
    }

    #[test]
    fn sobel_3d_peaks_sharply_at_fault_discontinuity() {
        let (n_il, n_xl, n_z) = (12, 16, 48);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let throw = if xl >= 8 { 5.0 } else { 0.0 };
                for z in 0..n_z {
                    let dz = z as f32 - (20.0 + throw);
                    brick.set(il, xl, z, (dz * 0.5).cos() * (-(dz * dz) / 14.0).exp());
                }
            }
        }
        let sob = compute_sobel_3d(&brick, 2);
        let smooth_val = sob.get(6, 3, 20);
        let fault_val = sob.get(6, 8, 22);
        assert!(
            smooth_val < 0.05 && fault_val > 0.35,
            "expected Sobel smooth ({smooth_val}) << fault ({fault_val})"
        );
    }

    #[test]
    fn glcm_texture_separates_uniform_background_from_heterogeneous_channel() {
        let (w, h) = (24, 24);
        let mut vals = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                // Uniform left half; checkerboard/heterogeneous right half
                vals[y * w + x] = if x < 12 {
                    0.5
                } else if (x + y) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
            }
        }
        let slice = SliceData::new(SliceAxis::ZSlice, 0, w, h, vals);
        let tex = compute_glcm_slice(&slice, 8, 2);
        let bg_idx = 12 * w + 4;
        let ch_idx = 12 * w + 18;
        assert!(tex.energy[bg_idx] > tex.energy[ch_idx] * 1.5);
        assert!(tex.entropy[ch_idx] > tex.entropy[bg_idx] + 0.3);
        assert!(tex.homogeneity[bg_idx] > tex.homogeneity[ch_idx]);
    }
}
