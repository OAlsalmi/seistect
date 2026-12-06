use std::f32::consts::PI;

use rayon::prelude::*;
use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};

use crate::volume::InMemoryVolume;

/// Configuration for the synthetic 3D geological seismic survey generator.
#[derive(Debug, Clone)]
pub struct SyntheticConfig {
    pub n_il: usize,
    pub n_xl: usize,
    pub n_z: usize,
    pub dt_ms: f32,
    pub wavelet_freq_hz: f32,
    pub noise_level: f32,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            n_il: 128,
            n_xl: 128,
            n_z: 256,
            dt_ms: 4.0,
            wavelet_freq_hz: 28.0,
            noise_level: 0.045,
        }
    }
}

/// Generates a realistic 3D synthetic seismic survey featuring:
/// 1. Gently dipping multi-layer stratigraphy
/// 2. A structural anticline dome (hydrocarbon trap) with a bright-spot crest anomaly
/// 3. A dipping normal fault displacing reflectors across the volume
/// 4. A sinuous meandering fluvial channel around mid-depth (visible on Z-slices)
/// 5. Zero-phase Ricker wavelet convolution + coherent & random background noise
pub fn generate_synthetic_volume(cfg: &SyntheticConfig) -> InMemoryVolume {
    let survey = SurvInfo {
        name: "Synthetic Basin 3D (Anticline + Fault + Channel)".to_string(),
        inline: RangeStep::new(100, 100 + (cfg.n_il as i32 - 1), 1),
        crossline: RangeStep::new(200, 200 + (cfg.n_xl as i32 - 1), 1),
        z: ZRange::new(0.0, cfg.dt_ms, cfg.n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: [524_000.0, 6_180_000.0],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 12.0,
    };

    let n_il = cfg.n_il;
    let n_xl = cfg.n_xl;
    let n_z = cfg.n_z;
    let dt_s = cfg.dt_ms * 0.001;

    // Precompute zero-phase Ricker wavelet kernel.
    let half_w = 24isize;
    let w_len = (2 * half_w + 1) as usize;
    let mut wavelet = vec![0.0f32; w_len];
    let f = cfg.wavelet_freq_hz;
    for i in 0..w_len {
        let t = ((i as isize) - half_w) as f32 * dt_s;
        let a = PI * f * t;
        let a2 = a * a;
        wavelet[i] = (1.0 - 2.0 * a2) * (-a2).exp();
    }

    // Horizon base depths (in normalized Z fraction [0, 1]) and reflection coefficients.
    let horizons: &[(f32, f32)] = &[
        (0.11, 0.55),  // Seabed / shallow marker
        (0.19, -0.35), // Shallow shale
        (0.27, 0.45),  // Unconformity
        (0.36, -0.62), // Top seal
        (0.44, 0.78),  // Reservoir top (hosts bright spot on anticline crest!)
        (0.51, -0.48), // Reservoir base / channel horizon
        (0.60, 0.42),  // Mid-basin limestone
        (0.68, -0.52), // Lower shale
        (0.76, 0.68),  // Deep carbonate
        (0.85, -0.44), // Pre-rift
        (0.92, 0.85),  // Acoustic basement
    ];

    let mut data = vec![0.0f32; n_il * n_xl * n_z];

    data.par_chunks_mut(n_xl * n_z)
        .enumerate()
        .for_each(|(il, il_plane)| {
            let u = il as f32 / (n_il.saturating_sub(1).max(1) as f32);
            let mut refl = vec![0.0f32; n_z];

            for xl in 0..n_xl {
                let v = xl as f32 / (n_xl.saturating_sub(1).max(1) as f32);
                refl.fill(0.0);

                // Regional dip + gentle fold.
                let regional_dip = 0.065 * (u - 0.5) + 0.04 * (v - 0.5);

                // Anticline dome centered around (u=0.38, v=0.45).
                let du = u - 0.38;
                let dv = v - 0.45;
                let r2 = (du * du) / 0.055 + (dv * dv) / 0.042;
                let anticline = -0.095 * (-r2).exp();

                // Steep dipping normal fault plane cutting diagonally across cube.
                // Fault position shifts with depth so it dips naturally in 3D.
                for (h_idx, &(base_z, base_rc)) in horizons.iter().enumerate() {
                    // Depth-attenuated anticline (stronger in mid-section, flatter shallow).
                    let dome_weight = ((base_z - 0.12) / 0.55).clamp(0.15, 1.15);
                    let mut z_frac = base_z + regional_dip + anticline * dome_weight;

                    // Subtle undulation per horizon for realism.
                    z_frac += 0.008 * (u * 9.0 + h_idx as f32).sin() * (v * 7.0).cos();

                    // Dipping normal fault plane: f(u, v, z) = 0.
                    let fault_dist = (u * 0.82 + v * 0.57) - (0.78 + 0.18 * (z_frac - 0.5));
                    // Smooth step over ~1.5 traces to avoid jagged aliasing.
                    let throw = if z_frac > 0.16 {
                        0.058 * (0.5 + 0.5 * (fault_dist * 45.0).tanh())
                    } else {
                        0.0
                    };
                    z_frac += throw;

                    // Bright-spot gas anomaly at anticline crest on reservoir horizon (#4).
                    let mut rc = base_rc;
                    if h_idx == 4 {
                        let gas_cap = (-((du * du) / 0.015 + (dv * dv) / 0.012)).exp();
                        rc += 0.95 * gas_cap;
                    } else if h_idx == 5 {
                        // Flat-spot / polarity reversal beneath gas cap.
                        let gas_cap = (-((du * du) / 0.014 + (dv * dv) / 0.011)).exp();
                        rc -= 0.72 * gas_cap;
                    }

                    // Faintly attenuate right on the fault zone (mimics fault shadow / smear).
                    let fault_shadow = 1.0 - 0.45 * (-(fault_dist * 28.0).powi(2)).exp();
                    rc *= fault_shadow;

                    add_fractional_spike(&mut refl, z_frac * (n_z as f32 - 1.0), rc);
                }

                // Meandering fluvial channel around z_frac ≈ 0.53 (classic Z-slice showcase!).
                let chan_center_v = 0.56 + 0.18 * (u * 2.0 * PI * 1.15 - 0.5).sin()
                    + 0.05 * (u * 2.0 * PI * 2.4).cos();
                let dist_to_chan = (v - chan_center_v).abs();
                let chan_half_w = 0.042;
                if dist_to_chan < chan_half_w {
                    let profile = ((dist_to_chan / chan_half_w) * PI * 0.5).cos();
                    let chan_z = 0.53 + regional_dip * 0.6 + 0.012 * profile;
                    add_fractional_spike(&mut refl, chan_z * (n_z as f32 - 1.0), -0.92 * profile);
                    add_fractional_spike(
                        &mut refl,
                        (chan_z + 0.016) * (n_z as f32 - 1.0),
                        0.75 * profile,
                    );
                }

                // Fine background stratigraphy (deterministic hash per sample, smooth horizontally).
                for (z, r) in refl.iter_mut().enumerate() {
                    let strat = hash_signed(z as u32 * 7919 + 17) * 0.07;
                    let noise = hash_signed((il as u32) * 374_761 + (xl as u32) * 668_265 + (z as u32) * 214_748)
                        * cfg.noise_level;
                    *r += strat + noise;
                }

                // Convolve reflectivity series with zero-phase Ricker wavelet.
                let out_trc = &mut il_plane[xl * n_z..(xl + 1) * n_z];
                for z in 0..n_z {
                    let mut acc = 0.0f32;
                    for (k, &w_val) in wavelet.iter().enumerate() {
                        let sz = z as isize + (k as isize - half_w);
                        if sz >= 0 && (sz as usize) < n_z {
                            acc += refl[sz as usize] * w_val;
                        }
                    }
                    out_trc[z] = acc;
                }
            }
        });

    let brick = VolumeBrick::from_vec(n_il, n_xl, n_z, data);
    InMemoryVolume::new(survey, brick)
}

#[inline]
fn add_fractional_spike(refl: &mut [f32], pos: f32, amp: f32) {
    if pos < 0.0 || pos >= (refl.len() as f32 - 1.0) {
        return;
    }
    let idx = pos.floor() as usize;
    let frac = pos - idx as f32;
    refl[idx] += amp * (1.0 - frac);
    if idx + 1 < refl.len() {
        refl[idx + 1] += amp * frac;
    }
}

#[inline]
fn hash_signed(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    (x as f32 / (u32::MAX as f32)) * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::VolumeStore;
    use seis_core::SliceAxis;

    #[test]
    fn synthetic_volume_generates_non_zero_signal() {
        let cfg = SyntheticConfig {
            n_il: 32,
            n_xl: 32,
            n_z: 64,
            ..Default::default()
        };
        let vol = generate_synthetic_volume(&cfg);
        assert_eq!(vol.survey().n_il(), 32);
        assert_eq!(vol.survey().n_xl(), 32);
        assert_eq!(vol.survey().n_z(), 64);
        assert!(vol.stats().rms > 0.05);

        let il_slice = vol.read_slice(SliceAxis::Inline, 16);
        assert_eq!(il_slice.width, 32);
        assert_eq!(il_slice.height, 64);
        assert!(il_slice.max > 0.1 && il_slice.min < -0.1);
    }
}
