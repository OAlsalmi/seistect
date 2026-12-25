//! Milestone 4 Geobody, Texture & Unsupervised 3D Seismic Facies Kernels:
//! 1. **3D Gas Chimney / Fluid-Escape Pipe Likelihood** (`seis.attrib.gas_chimney`)
//! 2. **3D Local Texture / GLCM-Proxy Chaos & Variance** (`seis.attrib.local_chaos_texture`)
//! 3. **Bounded-Memory Unsupervised 3D Seismic Facies Clustering** (`compute_seismic_facies_clusters`)
//!
//! Kernels 1 & 2 implement [`BrickKernel`] with bounded stencil halos for out-of-core `.sbrk`
//! streaming and match Pure-Mojo ABI v3 Ops 14–15 (`mojo/milestone4_geobody_kernels.mojo`)
//! under identical canonical `OperatorId`s so `BackendPolicy::AutoFastest` dispatches to Mojo
//! automatically when mounted.

use std::sync::Arc;

use rayon::prelude::*;
use seis_core::{ColormapPreset, SurvInfo, VolumeBrick};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
    KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    ParamMap, ParamSpec, PortSpec, SafetyTier, TilePattern,
};
use serde::{Deserialize, Serialize};

use crate::dip::smooth_brick_separable_inplace;

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn compute_tile_rms(seismic: &VolumeBrick) -> f64 {
    let n_vox = seismic.data.len();
    if n_vox == 0 {
        return 0.0;
    }
    let total: f64 = seismic
        .data
        .par_chunks(16_384)
        .map(|chunk| {
            let mut acc = 0.0f64;
            for &raw in chunk {
                let v = finite_or_zero(raw) as f64;
                acc += v * v;
            }
            acc
        })
        .sum();
    if total <= 0.0 {
        0.0
    } else {
        (total / n_vox as f64).sqrt()
    }
}

#[inline]
fn ring_offsets(ring_radius: usize) -> [(isize, isize); 8] {
    let r = ring_radius.clamp(2, 8) as isize;
    let d = (((r as f32) * 0.70710678 + 0.5) as isize).max(1);
    [
        (-r, 0),
        (r, 0),
        (0, -r),
        (0, r),
        (-d, -d),
        (-d, d),
        (d, -d),
        (d, d),
    ]
}

// =============================================================================
// 1. 3D Gas Chimney / Fluid-Escape Pipe Likelihood (`seis.attrib.gas_chimney`)
// =============================================================================

/// Compute 3D Gas Chimney / Fluid-Escape Pipe Likelihood in `[0.0, 1.0]`.
///
/// Combines dip-invariant 3D gradient structure tensor chaos, dip-tolerant 4-neighbor waveform
/// decorrelation, lateral ring amplitude dimming, and vertical column aggregation (`±z_half`)
/// minus horizontal background contrast at `ring_radius`. Strictly `0.0` inside mute/dead zones
/// (`local_rms < 0.02 * tile_rms`), strictly finite, and scale-invariant across SEG-Y amplitude
/// ranges. Matches Pure-Mojo Op 14 (`mojo/milestone4_geobody_kernels.mojo`).
pub fn compute_gas_chimney_brick(
    seismic: &VolumeBrick,
    z_half: usize,
    ring_radius: usize,
) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }

    let zh = z_half.clamp(3, 20);
    let r_ring = ring_radius.clamp(2, 8);
    let offsets = ring_offsets(r_ring);

    let tile_rms = compute_tile_rms(seismic);
    if tile_rms < 1e-10 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }

    let inv_rms = (1.0 / tile_rms) as f32;
    let mute_thresh = 0.02f32;
    let rms_eps = 1e-6f32;
    let sil = n_xl * n_z;

    let mut local_rms = vec![0.0f32; n_vox];
    let mut disruption = vec![0.0f32; n_vox];

    // Pass 1: per-inline local RMS, 3x3x7 dip-invariant GST chaos, and dip-tolerant 4-neighbor similarity
    local_rms
        .par_chunks_mut(sil)
        .zip(disruption.par_chunks_mut(sil))
        .enumerate()
        .for_each(|(il, (lrms_il, disp_il))| {
            let row_sz = n_xl * n_z;
            let mut gi3 = vec![0.0f32; 3 * row_sz];
            let mut gx3 = vec![0.0f32; 3 * row_sz];
            let mut gz3 = vec![0.0f32; 3 * row_sz];

            let il_m = il.saturating_sub(1);
            let il_p = (il + 1).min(n_il - 1);
            let row_ids = [il_m, il, il_p];

            for (slot, &ri) in row_ids.iter().enumerate() {
                let rim = ri.saturating_sub(1);
                let rip = (ri + 1).min(n_il - 1);
                let slot_off = slot * row_sz;
                for xl in 0..n_xl {
                    let xm = xl.saturating_sub(1);
                    let xp = (xl + 1).min(n_xl - 1);
                    let tc = seismic.trace(ri, xl);
                    let tim = seismic.trace(rim, xl);
                    let tip = seismic.trace(rip, xl);
                    let txm = seismic.trace(ri, xm);
                    let txp = seismic.trace(ri, xp);
                    let goff = slot_off + xl * n_z;
                    for z in 0..n_z {
                        let zm = z.saturating_sub(1);
                        let zp = (z + 1).min(n_z - 1);
                        gi3[goff + z] =
                            0.5 * inv_rms * (finite_or_zero(tip[z]) - finite_or_zero(tim[z]));
                        gx3[goff + z] =
                            0.5 * inv_rms * (finite_or_zero(txp[z]) - finite_or_zero(txm[z]));
                        gz3[goff + z] =
                            0.5 * inv_rms * (finite_or_zero(tc[zp]) - finite_or_zero(tc[zm]));
                    }
                }
            }

            let mut pref_e = vec![0.0f64; n_z + 1];
            let mut p_ii = vec![0.0f64; n_z + 1];
            let mut p_xx = vec![0.0f64; n_z + 1];
            let mut p_zz = vec![0.0f64; n_z + 1];
            let mut p_ix = vec![0.0f64; n_z + 1];
            let mut p_iz = vec![0.0f64; n_z + 1];
            let mut p_xz = vec![0.0f64; n_z + 1];
            let mut p_ab = vec![0.0f64; n_z + 1];
            let mut p_bb = vec![0.0f64; n_z + 1];
            let mut sim_sum = vec![0.0f32; n_z];
            let mut best_c = vec![0.0f32; n_z];
            let mut trc_a = vec![0.0f32; n_z];

            for xl in 0..n_xl {
                let xm = xl.saturating_sub(1);
                let xp = (xl + 1).min(n_xl - 1);
                let src_a = seismic.trace(il, xl);
                pref_e[0] = 0.0;
                for z in 0..n_z {
                    let v = finite_or_zero(src_a[z]) * inv_rms;
                    trc_a[z] = v;
                    pref_e[z + 1] = pref_e[z] + (v as f64) * (v as f64);
                    sim_sum[z] = 0.0;
                }

                p_ii[0] = 0.0;
                p_xx[0] = 0.0;
                p_zz[0] = 0.0;
                p_ix[0] = 0.0;
                p_iz[0] = 0.0;
                p_xz[0] = 0.0;
                let nx_cols = [xm, xl, xp];
                for z in 0..n_z {
                    let (mut sii, mut sxx, mut szz) = (0.0f64, 0.0f64, 0.0f64);
                    let (mut six, mut siz, mut sxz) = (0.0f64, 0.0f64, 0.0f64);
                    for slot in 0..3 {
                        let sbase = slot * row_sz;
                        for &nx in &nx_cols {
                            let k = sbase + nx * n_z + z;
                            let gi = gi3[k] as f64;
                            let gx = gx3[k] as f64;
                            let gz = gz3[k] as f64;
                            sii += gi * gi;
                            sxx += gx * gx;
                            szz += gz * gz;
                            six += gi * gx;
                            siz += gi * gz;
                            sxz += gx * gz;
                        }
                    }
                    p_ii[z + 1] = p_ii[z] + sii;
                    p_xx[z + 1] = p_xx[z] + sxx;
                    p_zz[z + 1] = p_zz[z] + szz;
                    p_ix[z + 1] = p_ix[z] + six;
                    p_iz[z + 1] = p_iz[z] + siz;
                    p_xz[z + 1] = p_xz[z] + sxz;
                }

                let mut nb_cnt = 0usize;
                let nbs = [
                    (il > 0).then(|| (il - 1, xl)),
                    (il + 1 < n_il).then(|| (il + 1, xl)),
                    (xl > 0).then(|| (il, xl - 1)),
                    (xl + 1 < n_xl).then(|| (il, xl + 1)),
                ];
                for (ni, nx) in nbs.into_iter().flatten() {
                    nb_cnt += 1;
                    best_c.fill(0.0);
                    let src_b = seismic.trace(ni, nx);
                    for lag in -1isize..=1 {
                        p_ab[0] = 0.0;
                        p_bb[0] = 0.0;
                        for z in 0..n_z {
                            let zb = (z as isize + lag).clamp(0, n_z as isize - 1) as usize;
                            let a = trc_a[z] as f64;
                            let b = (finite_or_zero(src_b[zb]) * inv_rms) as f64;
                            p_ab[z + 1] = p_ab[z] + a * b;
                            p_bb[z + 1] = p_bb[z] + b * b;
                        }
                        for z in 0..n_z {
                            let lo = z.saturating_sub(3);
                            let hi = (z + 4).min(n_z);
                            let ea = pref_e[hi] - pref_e[lo];
                            let eb = p_bb[hi] - p_bb[lo];
                            let ab = p_ab[hi] - p_ab[lo];
                            let denom = (ea * eb).max(0.0).sqrt() + 1e-12;
                            let c = (ab / denom).clamp(0.0, 1.0) as f32;
                            if c > best_c[z] {
                                best_c[z] = c;
                            }
                        }
                    }
                    for z in 0..n_z {
                        sim_sum[z] += best_c[z];
                    }
                }

                let dst_lrms = &mut lrms_il[xl * n_z..(xl + 1) * n_z];
                let dst_disp = &mut disp_il[xl * n_z..(xl + 1) * n_z];
                for z in 0..n_z {
                    let lo = z.saturating_sub(3);
                    let hi = (z + 4).min(n_z);
                    let wlen = (hi - lo).max(1) as f64;
                    let msq = (pref_e[hi] - pref_e[lo]) / wlen;
                    dst_lrms[z] = msq.max(0.0).sqrt() as f32;

                    let jii = p_ii[hi] - p_ii[lo];
                    let jxx = p_xx[hi] - p_xx[lo];
                    let jzz = p_zz[hi] - p_zz[lo];
                    let jix = p_ix[hi] - p_ix[lo];
                    let jiz = p_iz[hi] - p_iz[lo];
                    let jxz = p_xz[hi] - p_xz[lo];
                    let tr = jii + jxx + jzz;
                    let chaos = if tr > 1e-18 {
                        let frob2 = jii * jii
                            + jxx * jxx
                            + jzz * jzz
                            + 2.0 * (jix * jix + jiz * jiz + jxz * jxz);
                        let aniso_sq = ((3.0 * frob2 / (tr * tr) - 1.0) * 0.5).clamp(0.0, 1.0);
                        (1.0 - aniso_sq.sqrt()) as f32
                    } else {
                        0.0
                    };
                    let sim = if nb_cnt > 0 {
                        sim_sum[z] / nb_cnt as f32
                    } else {
                        1.0
                    };
                    dst_disp[z] = (0.55 * chaos + 0.45 * (1.0 - sim)).clamp(0.0, 1.0);
                }
            }
        });

    // Pass 2: lateral ring amplitude dimming + vertical column aggregation over ±z_half
    let mut v_col = vec![0.0f32; n_vox];
    v_col
        .par_chunks_mut(n_z)
        .enumerate()
        .for_each_init(
            || vec![0.0f64; n_z + 1],
            |pref_raw, (t_idx, dst_vc)| {
                let il = t_idx / n_xl;
                let xl = t_idx % n_xl;
                let c_base = il * sil + xl * n_z;

                let mut tap_bases = [0usize; 8];
                let mut n_taps = 0usize;
                for &(di, dx) in &offsets {
                    let ni = (il as isize + di).clamp(0, n_il as isize - 1) as usize;
                    let nx = (xl as isize + dx).clamp(0, n_xl as isize - 1) as usize;
                    if ni != il || nx != xl {
                        tap_bases[n_taps] = ni * sil + nx * n_z;
                        n_taps += 1;
                    }
                }

                pref_raw[0] = 0.0;
                for z in 0..n_z {
                    let lrms = local_rms[c_base + z];
                    let raw_ind = if lrms >= mute_thresh {
                        let ring_rms = if n_taps > 0 {
                            let mut rsum = 0.0f32;
                            for &tb in &tap_bases[..n_taps] {
                                rsum += local_rms[tb + z];
                            }
                            rsum / n_taps as f32
                        } else {
                            lrms
                        };
                        let ratio = (lrms / (ring_rms + rms_eps)).clamp(0.0, 1.5);
                        let dimming = (1.0 - ratio).clamp(0.0, 1.0);
                        let disp = disruption[c_base + z];
                        (disp * (0.65 + 0.45 * dimming)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    pref_raw[z + 1] = pref_raw[z] + raw_ind as f64;
                }

                for z in 0..n_z {
                    let lo = z.saturating_sub(zh);
                    let hi = (z + zh + 1).min(n_z);
                    let cnt = (hi - lo).max(1) as f64;
                    dst_vc[z] = ((pref_raw[hi] - pref_raw[lo]) / cnt) as f32;
                }
            },
        );

    drop(disruption);

    // Pass 3: vertical column minus horizontal ring background contrast (strictly 0 in mute)
    let mut out = vec![0.0f32; n_vox];
    out.par_chunks_mut(n_z).enumerate().for_each(|(t_idx, dst)| {
        let il = t_idx / n_xl;
        let xl = t_idx % n_xl;
        let c_base = il * sil + xl * n_z;

        let mut tap_bases = [0usize; 8];
        let mut n_taps = 0usize;
        for &(di, dx) in &offsets {
            let ni = (il as isize + di).clamp(0, n_il as isize - 1) as usize;
            let nx = (xl as isize + dx).clamp(0, n_xl as isize - 1) as usize;
            if ni != il || nx != xl {
                tap_bases[n_taps] = ni * sil + nx * n_z;
                n_taps += 1;
            }
        }

        for z in 0..n_z {
            if local_rms[c_base + z] < mute_thresh {
                dst[z] = 0.0;
                continue;
            }
            let vc = v_col[c_base + z];
            let h_bg = if n_taps > 0 {
                let mut bsum = 0.0f32;
                for &tb in &tap_bases[..n_taps] {
                    bsum += v_col[tb + z];
                }
                bsum / n_taps as f32
            } else {
                0.0
            };
            let contrast = (vc - 0.85 * h_bg).max(0.0);
            dst[z] = (contrast * 1.65).clamp(0.0, 1.0);
        }
    });

    VolumeBrick::from_vec(n_il, n_xl, n_z, out)
}

/// 3D Gas Chimney / Fluid-Escape Pipe Likelihood [`BrickKernel`] (`seis.attrib.gas_chimney`).
pub struct GasChimneyKernel {
    descriptor: OperatorDescriptor,
}

impl GasChimneyKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.gas_chimney"),
                version: 1,
                name: "3D Gas Chimney Likelihood".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "3D fluid-escape pipe & gas chimney likelihood combining dip-invariant chaos, waveform decorrelation, lateral amplitude dimming, and vertical column contrast.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "chimney_likelihood",
                    "Gas Chimney",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                )],
                params: vec![
                    ParamSpec::int("z_half", "Vertical Column Half-Height", 8, 3, 20)
                        .with_unit("samples"),
                    ParamSpec::int("ring_radius", "Background Ring Radius", 4, 2, 8)
                        .with_unit("traces"),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 8,
                    xl_pad: 8,
                    z_pad: 16,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xf97316),
                },
                aliases: vec![
                    "gas_chimney".into(),
                    "chimney".into(),
                    "fluid_escape".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for GasChimneyKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for GasChimneyKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for GasChimneyKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let zh = params.get_usize("z_half", 8).clamp(3, 20);
        let rr = params.get_usize("ring_radius", 4).clamp(2, 8);
        TilePattern::Stencil3D {
            il_pad: (rr + 2).min(10),
            xl_pad: (rr + 2).min(10),
            z_pad: (zh + 4).min(24),
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("z_half", 8).clamp(3, 20),
            p.get_usize("ring_radius", 4).clamp(2, 8),
        ))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let inp = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let out = outputs
            .first_mut()
            .ok_or_else(|| OpError::Validation("Missing output brick".into()))?;
        let brick = inp.to_owned_brick();
        let res = compute_gas_chimney_brick(&brick, prepared.0, prepared.1);
        ctx.check_cancelled()?;
        out.data.copy_from_slice(&res.data);
        Ok(())
    }
}

// =============================================================================
// 2. 3D Local Texture / GLCM-Proxy Chaos & Variance (`seis.attrib.local_chaos_texture`)
// =============================================================================

/// Compute 3D Local Texture / GLCM-Proxy Chaos & Variance in `[0.0, 1.0]` over `±r_xy × ±r_z`.
///
/// Combines rotationally invariant 3D gradient structure-tensor disorder (`0.65`) with
/// dip-tolerant normalized lateral Laplacian texture roughness (`0.35`). Used for Salt, MTC
/// slumps, and unsupervised 3D seismic facies clustering. Matches Pure-Mojo Op 15
/// (`mojo/milestone4_geobody_kernels.mojo`).
pub fn compute_local_chaos_texture_brick(
    seismic: &VolumeBrick,
    r_xy: usize,
    r_z: usize,
) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }

    let rxy = r_xy.clamp(1, 6);
    let rz = r_z.clamp(1, 10);

    let tile_rms = compute_tile_rms(seismic);
    if tile_rms < 1e-10 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }

    let inv_rms = (1.0 / tile_rms) as f32;
    let mute_thresh = 0.005f32;
    let sil = n_xl * n_z;

    let mut work = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut tmp = VolumeBrick::zeros(n_il, n_xl, n_z);
    let mut tr_buf = vec![0.0f32; n_vox];
    let mut frob2_buf = vec![0.0f32; n_vox];

    for comp in 0..6usize {
        work.data
            .par_chunks_mut(sil)
            .enumerate()
            .for_each(|(il, dst_il)| {
                let im = il.saturating_sub(1);
                let ip = (il + 1).min(n_il - 1);
                for xl in 0..n_xl {
                    let xm = xl.saturating_sub(1);
                    let xp = (xl + 1).min(n_xl - 1);
                    let tc = seismic.trace(il, xl);
                    let tim = seismic.trace(im, xl);
                    let tip = seismic.trace(ip, xl);
                    let txm = seismic.trace(il, xm);
                    let txp = seismic.trace(il, xp);
                    let dst = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                    for z in 0..n_z {
                        let zm = z.saturating_sub(1);
                        let zp = (z + 1).min(n_z - 1);
                        let gi =
                            0.5 * inv_rms * (finite_or_zero(tip[z]) - finite_or_zero(tim[z]));
                        let gx =
                            0.5 * inv_rms * (finite_or_zero(txp[z]) - finite_or_zero(txm[z]));
                        let gz =
                            0.5 * inv_rms * (finite_or_zero(tc[zp]) - finite_or_zero(tc[zm]));
                        dst[z] = match comp {
                            0 => gi * gi,
                            1 => gx * gx,
                            2 => gz * gz,
                            3 => gi * gx,
                            4 => gi * gz,
                            _ => gx * gz,
                        };
                    }
                }
            });

        smooth_brick_separable_inplace(&mut work, &mut tmp, rxy, rz);
        let is_diag = comp < 3;
        let frob_w = if is_diag { 1.0f32 } else { 2.0f32 };
        tr_buf
            .par_iter_mut()
            .zip(frob2_buf.par_iter_mut())
            .zip(work.data.par_iter())
            .for_each(|((t, f), &w)| {
                if is_diag {
                    *t += w;
                }
                *f += frob_w * w * w;
            });
    }

    // Lateral Laplacian roughness squared -> smoothed into `rough_buf`
    work.data
        .par_chunks_mut(sil)
        .enumerate()
        .for_each(|(il, dst_il)| {
            let im = il.saturating_sub(1);
            let ip = (il + 1).min(n_il - 1);
            for xl in 0..n_xl {
                let xm = xl.saturating_sub(1);
                let xp = (xl + 1).min(n_xl - 1);
                let tc = seismic.trace(il, xl);
                let tim = seismic.trace(im, xl);
                let tip = seismic.trace(ip, xl);
                let txm = seismic.trace(il, xm);
                let txp = seismic.trace(il, xp);
                let dst = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                for z in 0..n_z {
                    let vc = finite_or_zero(tc[z]) * inv_rms;
                    let avg = 0.25
                        * inv_rms
                        * (finite_or_zero(tim[z])
                            + finite_or_zero(tip[z])
                            + finite_or_zero(txm[z])
                            + finite_or_zero(txp[z]));
                    let lap = avg - vc;
                    dst[z] = lap * lap;
                }
            }
        });
    smooth_brick_separable_inplace(&mut work, &mut tmp, rxy, rz);
    let rough_buf = work.data.clone();

    // Local energy squared v^2 -> smoothed in `work`
    work.data
        .par_iter_mut()
        .zip(seismic.data.par_iter())
        .for_each(|(dst, &raw)| {
            let vc = finite_or_zero(raw) * inv_rms;
            *dst = vc * vc;
        });
    smooth_brick_separable_inplace(&mut work, &mut tmp, rxy, rz);
    drop(tmp);

    // Combine GST chaos + lateral Laplacian roughness into [0.0, 1.0]
    let out: Vec<f32> = (0..n_vox)
        .into_par_iter()
        .map(|k| {
            let e2 = work.data[k].max(0.0);
            let lrms = e2.sqrt();
            if lrms < mute_thresh {
                return 0.0;
            }
            let tr = tr_buf[k] as f64;
            let frob2 = frob2_buf[k] as f64;
            let gst_chaos = if tr > 1e-18 {
                let aniso_sq = ((3.0 * frob2 / (tr * tr) - 1.0) * 0.5).clamp(0.0, 1.0);
                (1.0 - aniso_sq.sqrt()) as f32
            } else {
                0.0
            };
            let lap2 = rough_buf[k].max(0.0);
            let roughness = (lap2 / (e2 + 1e-12)).sqrt().clamp(0.0, 1.0);
            (0.65 * gst_chaos + 0.35 * roughness).clamp(0.0, 1.0)
        })
        .collect();

    VolumeBrick::from_vec(n_il, n_xl, n_z, out)
}

/// 3D Local Texture / GLCM-Proxy Chaos & Variance [`BrickKernel`] (`seis.attrib.local_chaos_texture`).
pub struct LocalChaosTextureKernel {
    descriptor: OperatorDescriptor,
}

impl LocalChaosTextureKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.local_chaos_texture"),
                version: 1,
                name: "3D Local Chaos & Texture".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "3D local texture & GLCM-proxy chaos combining rotationally invariant structure-tensor disorder with dip-tolerant lateral roughness for salt, MTC slumps, and seismic facies.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![PortSpec::volume_styled(
                    "chaos_texture",
                    "Local Chaos Texture",
                    VolumeRole::Attribute,
                    ColormapPreset::Turbo,
                    false,
                )],
                params: vec![
                    ParamSpec::int("r_xy", "Lateral Window Radius", 2, 1, 6).with_unit("traces"),
                    ParamSpec::int("r_z", "Vertical Window Radius", 3, 1, 10).with_unit("samples"),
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
                    accent_hex: Some(0xa855f7),
                },
                aliases: vec![
                    "local_chaos_texture".into(),
                    "chaos_texture".into(),
                    "texture_chaos".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for LocalChaosTextureKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for LocalChaosTextureKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for LocalChaosTextureKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let rxy = params.get_usize("r_xy", 2).clamp(1, 6);
        let rz = params.get_usize("r_z", 3).clamp(1, 10);
        TilePattern::Stencil3D {
            il_pad: rxy + 1,
            xl_pad: rxy + 1,
            z_pad: rz + 1,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("r_xy", 2).clamp(1, 6),
            p.get_usize("r_z", 3).clamp(1, 10),
        ))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let inp = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let out = outputs
            .first_mut()
            .ok_or_else(|| OpError::Validation("Missing output brick".into()))?;
        let brick = inp.to_owned_brick();
        let res = compute_local_chaos_texture_brick(&brick, prepared.0, prepared.1);
        ctx.check_cancelled()?;
        out.data.copy_from_slice(&res.data);
        Ok(())
    }
}

/// Register Milestone 4 geobody & local texture [`BrickKernel`]s into `registry`.
pub fn register_geobody_attribute_kernels(registry: &OperatorRegistry) {
    registry.register_brick_kernel(Arc::new(GasChimneyKernel::new()));
    registry.register_brick_kernel(Arc::new(LocalChaosTextureKernel::new()));
}

// =============================================================================
// 3. Bounded-Memory Unsupervised 3D Seismic Facies Clustering
// =============================================================================

/// Physics-derived summary statistics for a single unsupervised 3D seismic facies class.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaciesClassSummary {
    pub class_id: usize,
    pub label: String,
    pub voxel_count: usize,
    pub volume_fraction: f32,
    pub z_min_phys: f32,
    pub z_max_phys: f32,
    pub z_mean_phys: f32,
    pub mean_envelope: f32,
    pub mean_coherence: f32,
    pub mean_chaos: f32,
    pub mean_dip_mag: f32,
}

/// Output volume and class summaries from unsupervised 3D seismic facies clustering.
#[derive(Debug, Clone)]
pub struct SeismicFaciesResult {
    /// Class index `0.0..(k-1)` as `f32` for live voxels, or `-1.0` inside dead mute zones.
    pub facies_volume: VolumeBrick,
    pub summaries: Vec<FaciesClassSummary>,
    pub num_classes: usize,
}

#[inline]
fn lcg_next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

#[inline]
fn lcg_next_f64(state: &mut u64) -> f64 {
    let bits = lcg_next_u64(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn compute_local_rms_and_zc_freq(seismic: &VolumeBrick) -> (Vec<f32>, Vec<f32>) {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    let mut local_rms = vec![0.0f32; n_vox];
    let mut zc_freq = vec![0.0f32; n_vox];
    if n_vox == 0 {
        return (local_rms, zc_freq);
    }

    local_rms
        .par_chunks_mut(n_z)
        .zip(zc_freq.par_chunks_mut(n_z))
        .enumerate()
        .for_each_init(
            || (vec![0.0f64; n_z + 1], vec![0u32; n_z + 1]),
            |(pref_e, pref_zc), (t_idx, (dst_rms, dst_zc))| {
                let src = &seismic.data[t_idx * n_z..(t_idx + 1) * n_z];
                pref_e[0] = 0.0;
                pref_zc[0] = 0;
                let mut prev = finite_or_zero(src[0]);
                for z in 0..n_z {
                    let v = finite_or_zero(src[z]);
                    pref_e[z + 1] = pref_e[z] + (v as f64) * (v as f64);
                    let crossed = if z > 0 && ((prev < 0.0 && v > 0.0) || (prev > 0.0 && v < 0.0)) {
                        1u32
                    } else {
                        0u32
                    };
                    pref_zc[z + 1] = pref_zc[z] + crossed;
                    if v != 0.0 {
                        prev = v;
                    }
                }
                for z in 0..n_z {
                    let lo_r = z.saturating_sub(4);
                    let hi_r = (z + 5).min(n_z);
                    let msq = (pref_e[hi_r] - pref_e[lo_r]) / (hi_r - lo_r).max(1) as f64;
                    dst_rms[z] = msq.max(0.0).sqrt() as f32;

                    let lo_f = z.saturating_sub(6);
                    let hi_f = (z + 7).min(n_z);
                    let span = (hi_f - lo_f).saturating_sub(1).max(1) as f32;
                    dst_zc[z] = ((pref_zc[hi_f] - pref_zc[lo_f]) as f32) / span;
                }
            },
        );

    (local_rms, zc_freq)
}

fn compute_fallback_coherence(seismic: &VolumeBrick) -> VolumeBrick {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    if n_vox == 0 {
        return VolumeBrick::zeros(n_il, n_xl, n_z);
    }
    let sil = n_xl * n_z;
    let mut out = vec![0.0f32; n_vox];

    out.par_chunks_mut(sil)
        .enumerate()
        .for_each(|(il, dst_il)| {
            let mut pref_a = vec![0.0f64; n_z + 1];
            let mut pref_b = vec![0.0f64; n_z + 1];
            let mut pref_ab = vec![0.0f64; n_z + 1];
            let mut sim_sum = vec![0.0f32; n_z];
            let mut best_c = vec![0.0f32; n_z];

            for xl in 0..n_xl {
                let ta = seismic.trace(il, xl);
                pref_a[0] = 0.0;
                for z in 0..n_z {
                    let a = finite_or_zero(ta[z]) as f64;
                    pref_a[z + 1] = pref_a[z] + a * a;
                    sim_sum[z] = 0.0;
                }
                let nbs = [
                    (il > 0).then(|| (il - 1, xl)),
                    (il + 1 < n_il).then(|| (il + 1, xl)),
                    (xl > 0).then(|| (il, xl - 1)),
                    (xl + 1 < n_xl).then(|| (il, xl + 1)),
                ];
                let mut nb_cnt = 0usize;
                for (ni, nx) in nbs.into_iter().flatten() {
                    nb_cnt += 1;
                    best_c.fill(0.0);
                    let tb = seismic.trace(ni, nx);
                    for lag in -1isize..=1 {
                        pref_b[0] = 0.0;
                        pref_ab[0] = 0.0;
                        for z in 0..n_z {
                            let zb = (z as isize + lag).clamp(0, n_z as isize - 1) as usize;
                            let a = finite_or_zero(ta[z]) as f64;
                            let b = finite_or_zero(tb[zb]) as f64;
                            pref_b[z + 1] = pref_b[z] + b * b;
                            pref_ab[z + 1] = pref_ab[z] + a * b;
                        }
                        for z in 0..n_z {
                            let lo = z.saturating_sub(4);
                            let hi = (z + 5).min(n_z);
                            let ea = pref_a[hi] - pref_a[lo];
                            let eb = pref_b[hi] - pref_b[lo];
                            let ab = pref_ab[hi] - pref_ab[lo];
                            let denom = (ea * eb).max(0.0).sqrt() + 1e-12;
                            let c = (ab / denom).clamp(0.0, 1.0) as f32;
                            if c > best_c[z] {
                                best_c[z] = c;
                            }
                        }
                    }
                    for z in 0..n_z {
                        sim_sum[z] += best_c[z];
                    }
                }
                let dst = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                if nb_cnt == 0 {
                    dst.fill(1.0);
                } else {
                    let inv = 1.0 / nb_cnt as f32;
                    for z in 0..n_z {
                        dst[z] = (sim_sum[z] * inv).clamp(0.0, 1.0);
                    }
                }
            }
        });

    VolumeBrick::from_vec(n_il, n_xl, n_z, out)
}

fn auto_label_facies_class(
    mean_env: f32,
    mean_coh: f32,
    mean_chaos: f32,
    mean_dip: f32,
    z_frac: f32,
    g_env: f32,
    g_dip: f32,
) -> String {
    let env_rel = mean_env / (g_env + 1e-9);
    let depth_tag = if z_frac >= 0.67 {
        "Deep "
    } else if z_frac <= 0.33 {
        "Shallow "
    } else {
        ""
    };

    if mean_chaos >= 0.42 && env_rel < 0.72 {
        format!("Transparent/Chaotic {depth_tag}Core")
    } else if mean_chaos >= 0.45 || mean_coh < 0.40 {
        format!("Low-Coherence {depth_tag}Disrupted Unit")
    } else if env_rel >= 1.25 && mean_coh >= 0.50 {
        "High-Amp Stratified Package".into()
    } else if env_rel >= 1.25 {
        "High-Amp Bright Anomaly".into()
    } else if mean_dip >= 0.30 && mean_dip >= 1.30 * g_dip.max(0.15) {
        "Dipping Progradational Unit".into()
    } else if env_rel < 0.68 && mean_coh >= 0.45 {
        format!("Low-Amp Quiet {depth_tag}Package")
    } else if mean_coh >= 0.65 {
        "Continuous Parallel Strata".into()
    } else {
        format!("Moderately Layered {depth_tag}Package")
    }
}

/// Bounded-memory unsupervised 3D seismic facies classification via deterministic K-Means++
/// clustering over 7 standardized acoustic, geometric, and stratigraphic features, followed by
/// 1-pass 3×3×3 spatial majority-mode smoothing and deterministic stratigraphic relabeling.
///
/// Classes are deterministically ordered in geological ascending stratigraphic order:
/// **Class 0 = deepest/oldest (largest physical `z`) .. Class `k-1` = shallowest/youngest
/// (smallest physical `z`)**, matching geological convention (and Alaudah et al. 2019 ordering).
/// Dead mute voxels (`local_rms < 0.01 * global_rms`) receive `-1.0`.
#[allow(clippy::too_many_arguments)]
pub fn compute_seismic_facies_clusters(
    seismic: &VolumeBrick,
    coherence: Option<&VolumeBrick>,
    dip_mag: Option<&VolumeBrick>,
    chaos_texture: Option<&VolumeBrick>,
    rgt: Option<&VolumeBrick>,
    survey: &SurvInfo,
    num_classes: usize,
    max_iters: usize,
) -> SeismicFaciesResult {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let n_vox = n_il * n_xl * n_z;
    let k = num_classes.clamp(3, 10);
    let iters = if max_iters == 0 {
        20
    } else {
        max_iters.clamp(1, 100)
    };

    let empty_result = || SeismicFaciesResult {
        facies_volume: VolumeBrick::from_vec(n_il, n_xl, n_z, vec![-1.0f32; n_vox]),
        summaries: Vec::new(),
        num_classes: 0,
    };

    if n_vox == 0 {
        return empty_result();
    }

    let global_rms = compute_tile_rms(seismic) as f32;
    if global_rms < 1e-10 {
        return empty_result();
    }
    let mute_thresh = 0.01 * global_rms;
    let inv_global_rms = 1.0 / (global_rms + 1e-12);

    let (local_rms, zc_freq) = compute_local_rms_and_zc_freq(seismic);

    let coh_owned = match coherence {
        Some(c) if c.layout == seismic.layout => None,
        _ => Some(compute_fallback_coherence(seismic)),
    };
    let coh_data: &[f32] = match (coherence, &coh_owned) {
        (Some(c), None) => &c.data,
        (_, Some(owned)) => &owned.data,
        _ => unreachable!(),
    };

    let chaos_owned = match chaos_texture {
        Some(ch) if ch.layout == seismic.layout => None,
        _ => Some(compute_local_chaos_texture_brick(seismic, 2, 3)),
    };
    let chaos_data: &[f32] = match (chaos_texture, &chaos_owned) {
        (Some(ch), None) => &ch.data,
        (_, Some(owned)) => &owned.data,
        _ => unreachable!(),
    };

    let dip_data: Option<&[f32]> = dip_mag
        .filter(|d| d.layout == seismic.layout)
        .map(|d| d.data.as_slice());

    let rgt_data: Option<&[f32]> = rgt
        .filter(|r| r.layout == seismic.layout)
        .map(|r| r.data.as_slice());

    // Precompute RGT range over live voxels when RGT is supplied
    let (rgt_min, rgt_inv_span) = if let Some(rdata) = rgt_data {
        let (rmin, rmax) = (0..n_vox)
            .into_par_iter()
            .filter(|&idx| local_rms[idx] >= mute_thresh && rdata[idx].is_finite())
            .fold(
                || (f32::INFINITY, f32::NEG_INFINITY),
                |(lo, hi), idx| (lo.min(rdata[idx]), hi.max(rdata[idx])),
            )
            .reduce(
                || (f32::INFINITY, f32::NEG_INFINITY),
                |(a0, b0), (a1, b1)| (a0.min(a1), b0.max(b1)),
            );
        if rmin.is_finite() && rmax.is_finite() && (rmax - rmin) > 1e-6 {
            (rmin, 1.0 / (rmax - rmin))
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    // Precompute per-Z-slice median RMS for depth-independent local RMS contrast
    let n_xy = n_il * n_xl;
    let z_median_rms: Vec<f32> = (0..n_z)
        .into_par_iter()
        .map(|z| {
            let stride_xy = (n_xy / 4096).max(1);
            let mut vals: Vec<f32> = Vec::with_capacity(n_xy.min(4096));
            let mut t = 0usize;
            while t < n_xy {
                let r = local_rms[t * n_z + z];
                if r >= mute_thresh {
                    vals.push(r);
                }
                t += stride_xy;
            }
            if vals.is_empty() {
                global_rms
            } else {
                let mid = vals.len() / 2;
                vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                vals[mid]
            }
        })
        .collect();

    let inv_nz_m1 = 1.0 / (n_z.saturating_sub(1).max(1) as f32);
    let raw_features_at = |idx: usize| -> [f32; 7] {
        let z = idx % n_z;
        let lrms = local_rms[idx];
        let f0 = (lrms * inv_global_rms).ln_1p();
        let f1 = zc_freq[idx];
        let f2 = finite_or_zero(coh_data[idx]).clamp(0.0, 1.0);
        let f3 = finite_or_zero(chaos_data[idx]).clamp(0.0, 1.0);
        let f4 = dip_data
            .map(|d| finite_or_zero(d[idx]).max(0.0))
            .unwrap_or(0.0);
        let f5 = if let Some(rdata) = rgt_data {
            if rgt_inv_span > 0.0 && rdata[idx].is_finite() {
                ((rdata[idx] - rgt_min) * rgt_inv_span).clamp(0.0, 1.0)
            } else {
                z as f32 * inv_nz_m1
            }
        } else {
            z as f32 * inv_nz_m1
        };
        let f6 = (lrms / (z_median_rms[z] + 0.05 * global_rms)).clamp(0.0, 5.0);
        [f0, f1, f2, f3, f4, f5, f6]
    };

    // Pass 1: streaming z-score mean & variance across all live voxels (no N×7 allocation!)
    let (sum_f, sum2_f, live_count) = (0..n_vox)
        .into_par_iter()
        .filter(|&idx| local_rms[idx] >= mute_thresh)
        .fold(
            || ([0.0f64; 7], [0.0f64; 7], 0usize),
            |(mut s, mut s2, cnt), idx| {
                let f = raw_features_at(idx);
                for j in 0..7 {
                    let v = f[j] as f64;
                    s[j] += v;
                    s2[j] += v * v;
                }
                (s, s2, cnt + 1)
            },
        )
        .reduce(
            || ([0.0f64; 7], [0.0f64; 7], 0usize),
            |(mut a, mut a2, ca), (b, b2, cb)| {
                for j in 0..7 {
                    a[j] += b[j];
                    a2[j] += b2[j];
                }
                (a, a2, ca + cb)
            },
        );

    if live_count == 0 {
        return empty_result();
    }

    let weights: [f32; 7] = [1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 1.0];
    let mut feat_mean = [0.0f32; 7];
    let mut feat_scale = [0.0f32; 7];
    let inv_live = 1.0 / (live_count as f64);
    for j in 0..7 {
        let m = sum_f[j] * inv_live;
        let var = (sum2_f[j] * inv_live - m * m).max(0.0);
        let std = var.sqrt();
        feat_mean[j] = m as f32;
        feat_scale[j] = if std > 1e-6 {
            weights[j] / (std as f32)
        } else {
            0.0
        };
    }

    let std_features_at = |idx: usize| -> [f32; 7] {
        let raw = raw_features_at(idx);
        let mut out = [0.0f32; 7];
        for j in 0..7 {
            out[j] = (raw[j] - feat_mean[j]) * feat_scale[j];
        }
        out
    };

    // Pass 2: evenly subsample up to 50,000 live voxels for deterministic K-Means++
    const MAX_SAMPLES: usize = 50_000;
    let target_samples = live_count.min(MAX_SAMPLES);
    let mut samples: Vec<[f32; 7]> = Vec::with_capacity(target_samples);
    if live_count <= MAX_SAMPLES {
        for idx in 0..n_vox {
            if local_rms[idx] >= mute_thresh {
                samples.push(std_features_at(idx));
            }
        }
    } else {
        let step = (live_count as f64) / (MAX_SAMPLES as f64);
        let mut next_pick = 0.0f64;
        let mut seen = 0usize;
        for idx in 0..n_vox {
            if local_rms[idx] >= mute_thresh {
                if (seen as f64) >= next_pick && samples.len() < MAX_SAMPLES {
                    samples.push(std_features_at(idx));
                    next_pick += step;
                }
                seen += 1;
            }
        }
    }

    let eff_k = k.min(samples.len()).max(1);

    // Pass 3: deterministic multi-restart K-Means++ initialization + Lloyd iterations (lowest SSE wins)
    const NUM_RESTARTS: usize = 4;
    let mut best_centroids: Vec<[f32; 7]> = Vec::new();
    let mut best_inertia = f64::INFINITY;
    let mut rng_state: u64 = 0x5E15_FAC1_E500_0001u64;
    let mut min_d2 = vec![f64::INFINITY; samples.len()];
    let mut sample_assign = vec![0usize; samples.len()];
    let mut sample_d2 = vec![0.0f64; samples.len()];

    for _restart in 0..NUM_RESTARTS {
        let mut centroids: Vec<[f32; 7]> = Vec::with_capacity(eff_k);
        let first_idx = (lcg_next_u64(&mut rng_state) as usize) % samples.len();
        centroids.push(samples[first_idx]);
        min_d2.fill(f64::INFINITY);

        for _c in 1..eff_k {
            let last_c = *centroids.last().unwrap();
            let mut total_d2 = 0.0f64;
            for (i, s) in samples.iter().enumerate() {
                let mut d2 = 0.0f64;
                for j in 0..7 {
                    let diff = (s[j] - last_c[j]) as f64;
                    d2 += diff * diff;
                }
                if d2 < min_d2[i] {
                    min_d2[i] = d2;
                }
                total_d2 += min_d2[i];
            }
            let chosen = if total_d2 <= 1e-18 {
                (lcg_next_u64(&mut rng_state) as usize) % samples.len()
            } else {
                let target = lcg_next_f64(&mut rng_state) * total_d2;
                let mut acc = 0.0f64;
                let mut pick = samples.len() - 1;
                for (i, &d2) in min_d2.iter().enumerate() {
                    acc += d2;
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            centroids.push(samples[chosen]);
        }

        sample_assign.fill(usize::MAX);
        let mut inertia = f64::INFINITY;
        for _iter in 0..iters {
            let mut changed = false;
            let mut sums = vec![[0.0f64; 7]; eff_k];
            let mut counts = vec![0usize; eff_k];
            let mut iter_sse = 0.0f64;

            for (i, s) in samples.iter().enumerate() {
                let mut best_c = 0usize;
                let mut best_d2 = f64::INFINITY;
                for (c_idx, cen) in centroids.iter().enumerate() {
                    let mut d2 = 0.0f64;
                    for j in 0..7 {
                        let diff = (s[j] - cen[j]) as f64;
                        d2 += diff * diff;
                    }
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_c = c_idx;
                    }
                }
                if sample_assign[i] != best_c {
                    sample_assign[i] = best_c;
                    changed = true;
                }
                sample_d2[i] = best_d2;
                iter_sse += best_d2;
                counts[best_c] += 1;
                for j in 0..7 {
                    sums[best_c][j] += s[j] as f64;
                }
            }
            inertia = iter_sse;

            for c_idx in 0..eff_k {
                if counts[c_idx] > 0 {
                    let inv = 1.0 / (counts[c_idx] as f64);
                    for j in 0..7 {
                        centroids[c_idx][j] = (sums[c_idx][j] * inv) as f32;
                    }
                } else {
                    // Re-seed empty cluster at the farthest sample point deterministically
                    let mut far_i = 0usize;
                    let mut far_d = -1.0f64;
                    for (i, &d) in sample_d2.iter().enumerate() {
                        if d > far_d {
                            far_d = d;
                            far_i = i;
                        }
                    }
                    centroids[c_idx] = samples[far_i];
                    sample_d2[far_i] = 0.0;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        if inertia < best_inertia {
            best_inertia = inertia;
            best_centroids = centroids;
        }
    }
    let centroids = best_centroids;
    drop(samples);
    drop(sample_assign);
    drop(sample_d2);
    drop(min_d2);

    // Pass 4: parallel assignment of all live voxels
    const MUTE_LABEL: u8 = 255;
    let raw_labels: Vec<u8> = (0..n_vox)
        .into_par_iter()
        .map(|idx| {
            if local_rms[idx] < mute_thresh {
                return MUTE_LABEL;
            }
            let f = std_features_at(idx);
            let mut best_c = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (c_idx, cen) in centroids.iter().enumerate() {
                let mut d2 = 0.0f32;
                for j in 0..7 {
                    let diff = f[j] - cen[j];
                    d2 += diff * diff;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_c = c_idx;
                }
            }
            best_c as u8
        })
        .collect();

    // Pass 5: 1-pass 3x3x3 spatial majority-mode smoothing to suppress isolated speckle
    let sil = n_xl * n_z;
    let mut smooth_labels = vec![MUTE_LABEL; n_vox];
    smooth_labels
        .par_chunks_mut(sil)
        .enumerate()
        .for_each(|(il, dst_il)| {
            let i0 = il.saturating_sub(1);
            let i1 = (il + 1).min(n_il - 1);
            for xl in 0..n_xl {
                let x0 = xl.saturating_sub(1);
                let x1 = (xl + 1).min(n_xl - 1);
                let dst = &mut dst_il[xl * n_z..(xl + 1) * n_z];
                for z in 0..n_z {
                    let c_lbl = raw_labels[il * sil + xl * n_z + z];
                    if c_lbl == MUTE_LABEL {
                        dst[z] = MUTE_LABEL;
                        continue;
                    }
                    let z0 = z.saturating_sub(1);
                    let z1 = (z + 1).min(n_z - 1);
                    let mut hist = [0u16; 10];
                    // Slight center bias (+1) breaks ties cleanly in favor of the center class
                    hist[c_lbl as usize] = 1;
                    for ni in i0..=i1 {
                        let nb_il = ni * sil;
                        for nx in x0..=x1 {
                            let nb_xl = nb_il + nx * n_z;
                            for nz in z0..=z1 {
                                let lbl = raw_labels[nb_xl + nz];
                                if (lbl as usize) < eff_k {
                                    hist[lbl as usize] += 1;
                                }
                            }
                        }
                    }
                    let mut mode_c = c_lbl as usize;
                    let mut mode_cnt = hist[mode_c];
                    for (c_idx, &cnt) in hist.iter().take(eff_k).enumerate() {
                        if cnt > mode_cnt {
                            mode_cnt = cnt;
                            mode_c = c_idx;
                        }
                    }
                    dst[z] = mode_c as u8;
                }
            }
        });
    drop(raw_labels);

    // Pass 6: accumulate per-class physical statistics in parallel & relabel deepest=0 .. shallowest=k-1
    #[derive(Clone)]
    struct ClassAccum {
        count: usize,
        z_min: f32,
        z_max: f32,
        z_sum: f64,
        env_sum: f64,
        coh_sum: f64,
        chaos_sum: f64,
        dip_sum: f64,
    }
    impl Default for ClassAccum {
        fn default() -> Self {
            Self {
                count: 0,
                z_min: f32::INFINITY,
                z_max: f32::NEG_INFINITY,
                z_sum: 0.0,
                env_sum: 0.0,
                coh_sum: 0.0,
                chaos_sum: 0.0,
                dip_sum: 0.0,
            }
        }
    }

    // Map brick z_idx into physical Z coordinates cleanly even when brick is decimated vs survey
    let z_phys_start = survey.z.start;
    let z_phys_stop = survey.z.stop();
    let z_phys_at = |z_idx: usize| -> f32 {
        if n_z == survey.n_z() {
            survey.z.value_at(z_idx)
        } else if n_z <= 1 {
            z_phys_start
        } else {
            let frac = z_idx as f32 / (n_z - 1) as f32;
            z_phys_start + frac * (z_phys_stop - z_phys_start)
        }
    };

    let accums: Vec<ClassAccum> = (0..n_vox)
        .into_par_iter()
        .fold(
            || vec![ClassAccum::default(); eff_k],
            |mut acc, idx| {
                let lbl = smooth_labels[idx] as usize;
                if lbl < eff_k {
                    let z = idx % n_z;
                    let zp = z_phys_at(z);
                    let a = &mut acc[lbl];
                    a.count += 1;
                    if zp < a.z_min {
                        a.z_min = zp;
                    }
                    if zp > a.z_max {
                        a.z_max = zp;
                    }
                    a.z_sum += zp as f64;
                    a.env_sum += local_rms[idx] as f64;
                    a.coh_sum += finite_or_zero(coh_data[idx]).clamp(0.0, 1.0) as f64;
                    a.chaos_sum += finite_or_zero(chaos_data[idx]).clamp(0.0, 1.0) as f64;
                    a.dip_sum += dip_data
                        .map(|d| finite_or_zero(d[idx]).max(0.0))
                        .unwrap_or(0.0) as f64;
                }
                acc
            },
        )
        .reduce(
            || vec![ClassAccum::default(); eff_k],
            |mut a, b| {
                for c in 0..eff_k {
                    a[c].count += b[c].count;
                    a[c].z_min = a[c].z_min.min(b[c].z_min);
                    a[c].z_max = a[c].z_max.max(b[c].z_max);
                    a[c].z_sum += b[c].z_sum;
                    a[c].env_sum += b[c].env_sum;
                    a[c].coh_sum += b[c].coh_sum;
                    a[c].chaos_sum += b[c].chaos_sum;
                    a[c].dip_sum += b[c].dip_sum;
                }
                a
            },
        );

    let total_assigned: usize = accums.iter().map(|a| a.count).sum();
    if total_assigned == 0 {
        return empty_result();
    }

    let g_env = (accums.iter().map(|a| a.env_sum).sum::<f64>() / total_assigned as f64) as f32;
    let g_dip = (accums.iter().map(|a| a.dip_sum).sum::<f64>() / total_assigned as f64) as f32;
    let z_span = (z_phys_stop - z_phys_start).abs().max(1e-6);

    // Sort populated classes in ascending stratigraphic order:
    // deepest/oldest (largest z_mean_phys) = Class 0 .. shallowest/youngest (smallest z_mean_phys) = Class k-1
    let mut order: Vec<(usize, f32)> = accums
        .iter()
        .enumerate()
        .filter(|(_, a)| a.count > 0)
        .map(|(old_id, a)| (old_id, (a.z_sum / a.count as f64) as f32))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let final_k = order.len();
    let mut remap = [MUTE_LABEL; 10];
    let mut summaries = Vec::with_capacity(final_k);

    for (new_id, &(old_id, z_mean_phys)) in order.iter().enumerate() {
        remap[old_id] = new_id as u8;
        let a = &accums[old_id];
        let inv_c = 1.0 / (a.count as f64);
        let mean_envelope = (a.env_sum * inv_c) as f32;
        let mean_coherence = (a.coh_sum * inv_c) as f32;
        let mean_chaos = (a.chaos_sum * inv_c) as f32;
        let mean_dip_mag = (a.dip_sum * inv_c) as f32;
        let z_frac = ((z_mean_phys - z_phys_start) / z_span).clamp(0.0, 1.0);
        let label = auto_label_facies_class(
            mean_envelope,
            mean_coherence,
            mean_chaos,
            mean_dip_mag,
            z_frac,
            g_env,
            g_dip,
        );
        summaries.push(FaciesClassSummary {
            class_id: new_id,
            label,
            voxel_count: a.count,
            volume_fraction: (a.count as f32) / (total_assigned as f32),
            z_min_phys: a.z_min,
            z_max_phys: a.z_max,
            z_mean_phys,
            mean_envelope,
            mean_coherence,
            mean_chaos,
            mean_dip_mag,
        });
    }

    let facies_data: Vec<f32> = smooth_labels
        .into_par_iter()
        .map(|old_lbl| {
            if (old_lbl as usize) < eff_k && remap[old_lbl as usize] != MUTE_LABEL {
                remap[old_lbl as usize] as f32
            } else {
                -1.0f32
            }
        })
        .collect();

    SeismicFaciesResult {
        facies_volume: VolumeBrick::from_vec(n_il, n_xl, n_z, facies_data),
        summaries,
        num_classes: final_k,
    }
}

#[cfg(test)]
mod tests {
    use seis_core::{RangeStep, ZDomain, ZRange};
    use seis_ops::{CancelToken, ProgressReporter};

    use super::*;

    fn hash_signed(seed: u32) -> f32 {
        let mut x = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
        let u = ((x >> 22) ^ x) as f32 / (u32::MAX as f32);
        u * 2.0 - 1.0
    }

    fn make_test_survey(n_il: usize, n_xl: usize, n_z: usize) -> SurvInfo {
        SurvInfo {
            name: "Synthetic Facies Survey".into(),
            inline: RangeStep::new(100, 100 + (n_il as i32) - 1, 1),
            crossline: RangeStep::new(200, 200 + (n_xl as i32) - 1, 1),
            z: ZRange::new(1000.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    #[test]
    fn gas_chimney_detects_vertical_pipe_and_suppresses_flat_chaotic_bed_and_mute() {
        let (n_il, n_xl, n_z) = (32usize, 32usize, 80usize);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);

        // Coherent layered background in z=8..80; top mute dead zone in z=0..8.
        // Vertical gas chimney pipe centered at (16, 16), radius 2.5, z=14..64 (chaotic + dimmed).
        // Broad flat horizontal chaotic bed across the entire XY footprint at z=68..76.
        for il in 0..n_il {
            for xl in 0..n_xl {
                let d_pipe = (((il as f32 - 16.0).powi(2) + (xl as f32 - 16.0).powi(2))).sqrt();
                for z in 0..n_z {
                    if z < 8 {
                        brick.set(il, xl, z, 0.0);
                        continue;
                    }
                    let mut val = (z as f32 * 0.55).sin();
                    if z >= 14 && z < 64 && d_pipe <= 2.2 {
                        let n = hash_signed(
                            (il as u32)
                                .wrapping_mul(73_856_093)
                                ^ (xl as u32).wrapping_mul(19_349_663)
                                ^ (z as u32).wrapping_mul(83_492_791),
                        );
                        val = 0.32 * n;
                    } else if (68..76).contains(&z) {
                        let n = hash_signed(
                            (il as u32)
                                .wrapping_mul(2_654_435_761)
                                ^ (xl as u32).wrapping_mul(40_503)
                                ^ (z as u32).wrapping_mul(97_531),
                        );
                        val = 0.85 * n;
                    }
                    brick.set(il, xl, z, val);
                }
            }
        }

        let out = compute_gas_chimney_brick(&brick, 8, 4);
        assert!(out.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        // 1. Mute zone strictly 0.0 (away from transition at z=5..7)
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..4 {
                    assert_eq!(out.get(il, xl, z), 0.0, "mute zone must be strictly 0.0");
                }
            }
        }

        // 2. Compare interior vertical chimney vs flat chaotic bed vs clean background strata
        let mut pipe_sum = 0.0f32;
        let mut pipe_cnt = 0usize;
        for il in 15..=17 {
            for xl in 15..=17 {
                for z in 24..54 {
                    pipe_sum += out.get(il, xl, z);
                    pipe_cnt += 1;
                }
            }
        }
        let pipe_mean = pipe_sum / pipe_cnt as f32;

        let mut flat_bed_sum = 0.0f32;
        let mut flat_bed_cnt = 0usize;
        for il in 4..28 {
            for xl in 4..28 {
                if ((il as f32 - 16.0).powi(2) + (xl as f32 - 16.0).powi(2)).sqrt() < 6.0 {
                    continue;
                }
                for z in 70..75 {
                    flat_bed_sum += out.get(il, xl, z);
                    flat_bed_cnt += 1;
                }
            }
        }
        let flat_bed_mean = flat_bed_sum / flat_bed_cnt as f32;

        let mut bg_sum = 0.0f32;
        let mut bg_cnt = 0usize;
        for il in 3..10 {
            for xl in 3..10 {
                for z in 24..54 {
                    bg_sum += out.get(il, xl, z);
                    bg_cnt += 1;
                }
            }
        }
        let bg_mean = bg_sum / bg_cnt as f32;

        assert!(
            pipe_mean > 0.55,
            "expected strong vertical gas chimney response, got pipe_mean={pipe_mean:.3}"
        );
        assert!(
            pipe_mean > flat_bed_mean * 3.0,
            "expected vertical chimney ({pipe_mean:.3}) >> flat chaotic bed ({flat_bed_mean:.3})"
        );
        assert!(
            bg_mean < 0.05,
            "expected clean background strata near 0, got bg_mean={bg_mean:.3}"
        );

        // 3. Verify BrickKernel lifecycle + cooperative cancellation
        let kernel = GasChimneyKernel::new();
        let survey = make_test_survey(n_il, n_xl, n_z);
        let prep = kernel.prepare(&ParamMap::new(), &survey).unwrap();
        let mut out_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let inp_view = BrickView::from_brick(&brick);
        let mut out_view = BrickViewMut::from_brick(&mut out_brick);
        let cancel = CancelToken::new();
        let scope = ProgressReporter::default().sub_scope(0.0, 1.0, "test");
        let ctx = KernelCtx {
            cancel: &cancel,
            progress: &scope,
            spacing: [25.0, 25.0, 4.0],
        };
        kernel
            .eval_tile(&prep, &[inp_view], std::slice::from_mut(&mut out_view), &ctx)
            .unwrap();
        assert_eq!(out_brick.data, out.data);

        cancel.cancel();
        let mut out_view_c = BrickViewMut::from_brick(&mut out_brick);
        let err = kernel.eval_tile(
            &prep,
            &[inp_view],
            std::slice::from_mut(&mut out_view_c),
            &ctx,
        );
        assert!(matches!(err, Err(OpError::Cancelled)));
    }

    #[test]
    fn local_chaos_texture_separates_chaotic_body_from_flat_and_dipping_strata() {
        let (n_il, n_xl, n_z) = (28usize, 28usize, 60usize);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    if z < 6 {
                        brick.set(il, xl, z, 0.0); // dead mute
                    } else if z < 24 {
                        // Flat layered strata
                        brick.set(il, xl, z, (z as f32 * 0.6).sin());
                    } else if z < 42 {
                        // Dipping coherent planar strata (dip = 0.5 samp/trc)
                        let phase = (z as f32 - 0.5 * il as f32 - 0.35 * xl as f32) * 0.55;
                        brick.set(il, xl, z, phase.sin());
                    } else {
                        // Chaotic / disordered slump or salt texture
                        let n = hash_signed(
                            (il as u32)
                                .wrapping_mul(1_664_525)
                                ^ (xl as u32).wrapping_mul(1_013_904_223)
                                ^ (z as u32).wrapping_mul(2_246_822_519),
                        );
                        brick.set(il, xl, z, 0.65 * n);
                    }
                }
            }
        }

        let tex = compute_local_chaos_texture_brick(&brick, 2, 3);
        assert!(tex.data.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        // Mute strictly zero away from window edge
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..2 {
                    assert_eq!(tex.get(il, xl, z), 0.0);
                }
            }
        }

        let mean_zone = |z0: usize, z1: usize| -> f32 {
            let mut s = 0.0f32;
            let mut c = 0usize;
            for il in 4..(n_il - 4) {
                for xl in 4..(n_xl - 4) {
                    for z in z0..z1 {
                        s += tex.get(il, xl, z);
                        c += 1;
                    }
                }
            }
            s / c as f32
        };

        let flat_m = mean_zone(10, 20);
        let dip_m = mean_zone(28, 38);
        let chaos_m = mean_zone(46, 56);
        assert!(flat_m < 0.05, "expected flat strata near 0, got {flat_m:.3}");
        assert!(
            dip_m < 0.15,
            "expected smooth dipping strata low chaos, got {dip_m:.3}"
        );
        assert!(
            chaos_m > 0.65,
            "expected chaotic zone > 0.65, got {chaos_m:.3}"
        );

        // Scale invariance test across huge (1e6) and tiny (1e-5) amplitude scales
        let scaled_big = VolumeBrick::from_vec(
            n_il,
            n_xl,
            n_z,
            brick.data.iter().map(|&v| v * 1e6).collect(),
        );
        let tex_big = compute_local_chaos_texture_brick(&scaled_big, 2, 3);
        let max_diff = tex
            .data
            .iter()
            .zip(tex_big.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "expected scale invariance, max_diff={max_diff}");

        // BrickKernel pre-cancelled test
        let kernel = LocalChaosTextureKernel::new();
        let survey = make_test_survey(n_il, n_xl, n_z);
        let prep = kernel.prepare(&ParamMap::new(), &survey).unwrap();
        let mut out_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let inp_view = BrickView::from_brick(&brick);
        let mut out_view = BrickViewMut::from_brick(&mut out_brick);
        let cancel = CancelToken::new();
        cancel.cancel();
        let scope = ProgressReporter::default().sub_scope(0.0, 1.0, "test");
        let ctx = KernelCtx {
            cancel: &cancel,
            progress: &scope,
            spacing: [25.0, 25.0, 4.0],
        };
        let err = kernel.eval_tile(&prep, &[inp_view], std::slice::from_mut(&mut out_view), &ctx);
        assert!(matches!(err, Err(OpError::Cancelled)));
    }

    #[test]
    fn seismic_facies_clusters_separates_four_layers_plus_salt_deterministically() {
        let (n_il, n_xl, n_z) = (32usize, 32usize, 96usize);
        let survey = make_test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_mag = VolumeBrick::zeros(n_il, n_xl, n_z);

        // Top dead mute: z in 0..8
        // Layer 1 (shallow, z=8..28): low-amp high-freq parallel strata
        // Layer 2 (upper-mid, z=28..50): bright high-amp medium-freq stratified sand package
        // Layer 3 (lower-mid, z=50..72): moderate-amp dipping progradational clinoforms
        // Layer 4 (deep, z=72..96): moderate-low-amp very-low-freq continuous deep strata
        // Piercing Salt Diapir: centered at (16, 16), radius 4.5, z=44..96 (transparent chaotic core!)
        let is_salt = |il: usize, xl: usize, z: usize| -> bool {
            let r2 = (il as f32 - 16.0).powi(2) + (xl as f32 - 16.0).powi(2);
            z >= 44 && r2 <= 4.5f32.powi(2)
        };

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    if z < 8 {
                        seis.set(il, xl, z, 0.0);
                        continue;
                    }
                    if is_salt(il, xl, z) {
                        let n = hash_signed(
                            (il as u32)
                                .wrapping_mul(374_761)
                                ^ (xl as u32).wrapping_mul(668_265)
                                ^ (z as u32).wrapping_mul(214_748),
                        );
                        seis.set(il, xl, z, 0.12 * n);
                        dip_mag.set(il, xl, z, 0.05);
                    } else if z < 28 {
                        seis.set(il, xl, z, 0.45 * (z as f32 * 1.15).sin());
                        dip_mag.set(il, xl, z, 0.02);
                    } else if z < 50 {
                        seis.set(il, xl, z, 2.50 * (z as f32 * 0.55).sin());
                        dip_mag.set(il, xl, z, 0.04);
                    } else if z < 72 {
                        let phase = (z as f32 - 0.65 * il as f32) * 0.72;
                        seis.set(il, xl, z, 1.05 * phase.sin());
                        dip_mag.set(il, xl, z, 0.65);
                    } else {
                        seis.set(il, xl, z, 0.75 * (z as f32 * 0.22).sin());
                        dip_mag.set(il, xl, z, 0.03);
                    }
                }
            }
        }

        let res1 = compute_seismic_facies_clusters(
            &seis,
            None,
            Some(&dip_mag),
            None,
            None,
            &survey,
            5,
            20,
        );
        let res2 = compute_seismic_facies_clusters(
            &seis,
            None,
            Some(&dip_mag),
            None,
            None,
            &survey,
            5,
            20,
        );

        // 1. Bit-exact determinism & valid class range
        assert_eq!(res1.num_classes, 5);
        assert_eq!(res1.summaries.len(), 5);
        assert_eq!(res1.facies_volume.data, res2.facies_volume.data);
        assert!(res1.facies_volume.data.iter().all(|v| v.is_finite()));

        // 2. Dead mute voxels strictly -1.0 (away from local_rms transition at z=0..1)
        assert_eq!(res1.facies_volume.get(2, 2, 0), -1.0);

        // 3. Geological ordering: Class 0 = deepest/oldest (largest z_mean_phys) .. Class 4 = shallowest
        for w in res1.summaries.windows(2) {
            assert!(
                w[0].z_mean_phys >= w[1].z_mean_phys,
                "expected deepest->shallowest ordering: class {} ({:.1}) >= class {} ({:.1})",
                w[0].class_id,
                w[0].z_mean_phys,
                w[1].class_id,
                w[1].z_mean_phys
            );
        }
        let frac_sum: f32 = res1.summaries.iter().map(|s| s.volume_fraction).sum();
        assert!((frac_sum - 1.0).abs() < 1e-4, "frac_sum={frac_sum}");

        // 4. Verify piercing salt diapir core forms a coherent, high-purity class distinct from host layers
        let mut salt_hist = [0usize; 5];
        let mut salt_total = 0usize;
        for il in 13..=19 {
            for xl in 13..=19 {
                if ((il as f32 - 16.0).powi(2) + (xl as f32 - 16.0).powi(2)).sqrt() <= 3.0 {
                    for z in 52..88 {
                        let c = res1.facies_volume.get(il, xl, z);
                        assert!(c >= 0.0 && c < 5.0);
                        salt_hist[c as usize] += 1;
                        salt_total += 1;
                    }
                }
            }
        }
        let (salt_dom_class, &salt_dom_cnt) = salt_hist
            .iter()
            .enumerate()
            .max_by_key(|(_, cnt)| *cnt)
            .unwrap();
        let salt_purity = salt_dom_cnt as f32 / salt_total as f32;
        assert!(
            salt_purity >= 0.80,
            "expected salt diapir core purity >= 0.80, got {salt_purity:.3} (hist={salt_hist:?})"
        );
        // Salt class should exhibit high chaos and low amplitude relative to bright layer
        let salt_sum = &res1.summaries[salt_dom_class];
        assert!(
            salt_sum.mean_chaos > 0.40,
            "expected salt class high chaos, got {:?}",
            salt_sum
        );

        // Verify the 4 host stratigraphic layers have distinct dominant facies classes
        let dom_class_in = |z0: usize, z1: usize| -> usize {
            let mut h = [0usize; 5];
            for il in 1..8 {
                for xl in 1..8 {
                    for z in z0..z1 {
                        let c = res1.facies_volume.get(il, xl, z);
                        if c >= 0.0 {
                            h[c as usize] += 1;
                        }
                    }
                }
            }
            h.iter()
                .enumerate()
                .max_by_key(|(_, cnt)| *cnt)
                .map(|(i, _)| i)
                .unwrap()
        };
        let c_l1 = dom_class_in(11, 25);
        let c_l2 = dom_class_in(31, 47);
        let c_l3 = dom_class_in(53, 69);
        let c_l4 = dom_class_in(75, 92);
        let mut distinct = vec![c_l1, c_l2, c_l3, c_l4, salt_dom_class];
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(
            distinct.len(),
            5,
            "expected 4 layers + salt to map to 5 distinct facies classes, got L1={c_l1}, L2={c_l2}, L3={c_l3}, L4={c_l4}, Salt={salt_dom_class}"
        );
    }

    #[test]
    fn geobody_kernels_register_and_mojo_v3_manifest_deserializes_cleanly() {
        let registry = OperatorRegistry::new();
        crate::kernels::register_builtin_attribute_kernels(&registry);
        assert!(
            registry
                .resolve_brick_kernel("seis.attrib.gas_chimney", seis_ops::BackendPolicy::AutoFastest)
                .is_ok()
        );
        assert!(
            registry
                .resolve_brick_kernel("gas_chimney", seis_ops::BackendPolicy::AutoFastest)
                .is_ok()
        );
        assert!(
            registry
                .resolve_brick_kernel(
                    "seis.attrib.local_chaos_texture",
                    seis_ops::BackendPolicy::AutoFastest
                )
                .is_ok()
        );
        assert!(
            registry
                .resolve_brick_kernel("chaos_texture", seis_ops::BackendPolicy::AutoFastest)
                .is_ok()
        );

        // Verify the real `mojo/seis_kernels_v3.mojo` MANIFEST_JSON deserializes through ABI v3 loader
        let mojo_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mojo/seis_kernels_v3.mojo");
        let src = std::fs::read_to_string(&mojo_path).expect("read seis_kernels_v3.mojo");
        let marker = "comptime MANIFEST_JSON: StaticString = \"\"\"";
        let start = src.find(marker).expect("find MANIFEST_JSON start") + marker.len();
        let end = src[start..].find("\"\"\"").expect("find MANIFEST_JSON end") + start;
        let manifest_json = &src[start..end];

        unsafe extern "C" fn dummy_exec(
            _op_idx: usize,
            _handle: *mut std::ffi::c_void,
            _inputs: *const seis_ops::CTensorView,
            _n_in: usize,
            _outputs: *const seis_ops::CTensorViewMut,
            _n_out: usize,
            _params: *const seis_ops::CParamValue,
            _n_params: usize,
            _ctx: *const seis_ops::CExecContext,
        ) -> i32 {
            seis_ops::SEIS_OK
        }

        let bundle = seis_ops::LoadedPlugin::from_v3_fns(
            "test_manifest",
            manifest_json,
            None,
            dummy_exec,
            None,
        )
        .expect("Mojo v3 manifest JSON must parse cleanly");
        let ids: Vec<&str> = bundle
            .brick_kernels
            .iter()
            .map(|k| k.descriptor().id.as_str())
            .collect();
        assert!(ids.contains(&"seis.attrib.gas_chimney"));
        assert!(ids.contains(&"seis.attrib.local_chaos_texture"));
    }
}
