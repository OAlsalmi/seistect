use std::f32::consts::PI;
use std::path::Path;

use rayon::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use seis_core::{BrickLayout, ColormapPreset, VolumeBrick};

use crate::spec::AttributeKind;
use crate::spectral::compute_gsd_brick;

/// Parameter descriptor exposed by a custom Mojo/C-ABI kernel so the UI can
/// automatically render interactive sliders and re-run the kernel live.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomKernelParam {
    pub name: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

/// Metadata for a dynamically discovered custom kernel exported from a Mojo plugin library.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomKernelInfo {
    pub index: usize,
    pub name: String,
    pub description: String,
    pub il_stepout: usize,
    pub xl_stepout: usize,
    pub z_stepout: usize,
    pub colormap: ColormapPreset,
    pub symmetric: bool,
    pub params: Vec<CustomKernelParam>,
}

impl CustomKernelInfo {
    pub fn default_params(&self) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (i, p) in self.params.iter().take(4).enumerate() {
            out[i] = p.default;
        }
        out
    }

    pub fn to_attribute_kind(&self, override_params: Option<[f32; 4]>) -> AttributeKind {
        AttributeKind::Custom {
            kernel_index: self.index,
            name: self.name.clone(),
            il_stepout: self.il_stepout,
            xl_stepout: self.xl_stepout,
            z_stepout: self.z_stepout,
            colormap: self.colormap,
            symmetric: self.symmetric,
            params: override_params.unwrap_or_else(|| self.default_params()),
            param_count: self.params.len().min(4),
        }
    }
}

/// C-ABI brick descriptor designed for zero-copy FFI interop with external SIMD/GPU kernels
/// (such as a Mojo shared library exporting `@export("seis_mojo_run_kernel", ABI="C")`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CBrickView {
    pub ptr: *const f32,
    pub layout: BrickLayout,
    pub dt_ms: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CBrickViewMut {
    pub ptr: *mut f32,
    pub layout: BrickLayout,
    pub dt_ms: f32,
}

/// Pluggable compute backend for seismic attribute evaluation.
///
/// The default `RustCpuBackend` uses `rayon` + `rustfft`. Because every operator maps
/// a contiguous `VolumeBrick` (`[il][xl][z]`) to an output `VolumeBrick`, a `WgpuComputeBackend`
/// or C-ABI `MojoBackend` can be swapped in without touching the UI or attribute engine.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &str;
    fn compute_brick(&self, input: &VolumeBrick, kind: &AttributeKind, dt_ms: f32) -> VolumeBrick;
    fn custom_kernels(&self) -> &[CustomKernelInfo] {
        &[]
    }
    fn has_accelerated_rms(&self) -> bool {
        false
    }
    fn has_accelerated_similarity(&self) -> bool {
        false
    }
    fn library_path(&self) -> Option<&Path> {
        None
    }
}

/// High-performance multi-threaded pure-Rust CPU backend (`rayon` + `rustfft`).
#[derive(Debug, Default)]
pub struct RustCpuBackend;

impl ComputeBackend for RustCpuBackend {
    fn name(&self) -> &str {
        "Rust CPU (rayon + rustfft)"
    }

    fn compute_brick(&self, input: &VolumeBrick, kind: &AttributeKind, dt_ms: f32) -> VolumeBrick {
        match *kind {
            AttributeKind::RawAmplitude => input.clone(),
            AttributeKind::Envelope => compute_hilbert_family(input, dt_ms, HilbertMode::Envelope),
            AttributeKind::InstantaneousPhase => {
                compute_hilbert_family(input, dt_ms, HilbertMode::PhaseDeg)
            }
            AttributeKind::InstantaneousFrequency => {
                compute_hilbert_family(input, dt_ms, HilbertMode::FreqHz)
            }
            AttributeKind::RmsEnergy { half_window } => compute_rms_energy(input, half_window),
            AttributeKind::Bandpass { low_hz, high_hz } => {
                compute_bandpass(input, dt_ms, low_hz, high_hz)
            }
            AttributeKind::Gsd {
                freq_hz,
                cycles,
                phase_deg,
                mode,
                max_filter_len,
            } => compute_gsd_brick(input, dt_ms, freq_hz, cycles, phase_deg, mode, max_filter_len),
            AttributeKind::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => compute_similarity(input, il_stepout, xl_stepout, z_half_window),
            AttributeKind::Custom { .. } => input.clone(),
        }
    }
}

#[derive(Clone, Copy)]
enum HilbertMode {
    Envelope,
    PhaseDeg,
    FreqHz,
}

fn compute_hilbert_family(input: &VolumeBrick, dt_ms: f32, mode: HilbertMode) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let fft_len = n_z.next_power_of_two().max(8);
    let dt_s = (dt_ms * 0.001).max(1e-6);

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(fft_len);
    let fft_inv = planner.plan_fft_inverse(fft_len);

    let mut out_data = vec![0.0f32; layout.len()];
    let inv_n = 1.0 / (fft_len as f32);

    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each(|(dst, src)| {
            let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_len];
            for (i, &v) in src.iter().enumerate() {
                buf[i].re = v;
            }
            fft_fwd.process(&mut buf);

            // Analytic signal multiplier in frequency domain:
            // DC (0) & Nyquist (N/2): * 1, positive freqs (1..N/2): * 2, negative freqs: * 0
            let half = fft_len / 2;
            for c in &mut buf[1..half] {
                *c *= 2.0;
            }
            for c in &mut buf[(half + 1)..fft_len] {
                *c = Complex::new(0.0, 0.0);
            }

            fft_inv.process(&mut buf);

            match mode {
                HilbertMode::Envelope => {
                    for (i, d) in dst.iter_mut().enumerate() {
                        let a = buf[i] * inv_n;
                        *d = a.norm();
                    }
                }
                HilbertMode::PhaseDeg => {
                    for (i, d) in dst.iter_mut().enumerate() {
                        let a = buf[i] * inv_n;
                        *d = a.im.atan2(a.re).to_degrees();
                    }
                }
                HilbertMode::FreqHz => {
                    let nyquist = 0.5 / dt_s;
                    let mut phases = vec![0.0f32; n_z];
                    for i in 0..n_z {
                        let a = buf[i] * inv_n;
                        phases[i] = a.im.atan2(a.re);
                    }
                    for i in 0..n_z {
                        let dphi = if i == 0 && n_z > 1 {
                            wrap_pi(phases[1] - phases[0])
                        } else if i + 1 == n_z && n_z > 1 {
                            wrap_pi(phases[n_z - 1] - phases[n_z - 2])
                        } else if n_z > 2 {
                            0.5 * (wrap_pi(phases[i + 1] - phases[i])
                                + wrap_pi(phases[i] - phases[i - 1]))
                        } else {
                            0.0
                        };
                        let freq = dphi / (2.0 * PI * dt_s);
                        dst[i] = freq.clamp(0.0, nyquist);
                    }
                }
            }
        });

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

#[inline]
fn wrap_pi(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle < -PI {
        angle += 2.0 * PI;
    }
    angle
}

fn compute_rms_energy(input: &VolumeBrick, half_window: usize) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let hw = half_window.max(1);
    let mut out_data = vec![0.0f32; layout.len()];

    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each(|(dst, src)| {
            // Prefix sum of squares gives O(n_z) regardless of window size!
            let mut prefix = vec![0.0f64; n_z + 1];
            for (i, &v) in src.iter().enumerate() {
                prefix[i + 1] = prefix[i] + (v as f64) * (v as f64);
            }
            for (z, d) in dst.iter_mut().enumerate() {
                let lo = z.saturating_sub(hw);
                let hi = (z + hw + 1).min(n_z);
                let count = (hi - lo).max(1) as f64;
                *d = ((prefix[hi] - prefix[lo]) / count).max(0.0).sqrt() as f32;
            }
        });

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

fn compute_bandpass(input: &VolumeBrick, dt_ms: f32, low_hz: f32, high_hz: f32) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let fft_len = n_z.next_power_of_two().max(8);
    let dt_s = (dt_ms * 0.001).max(1e-6);
    let df = 1.0 / (fft_len as f32 * dt_s);
    let low = low_hz.max(0.0);
    let high = high_hz.max(low + 2.0);
    let taper = ((high - low) * 0.15).clamp(2.0, 8.0);

    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(fft_len);
    let fft_inv = planner.plan_fft_inverse(fft_len);
    let inv_n = 1.0 / (fft_len as f32);

    // Precompute cosine-tapered frequency response.
    let mut mask = vec![0.0f32; fft_len];
    for (k, m) in mask.iter_mut().enumerate() {
        let bin = if k <= fft_len / 2 { k } else { fft_len - k };
        let freq = bin as f32 * df;
        let lo_gain = if freq <= low - taper {
            0.0
        } else if freq < low {
            0.5 * (1.0 - ((low - freq) / taper * PI).cos())
        } else {
            1.0
        };
        let hi_gain = if freq >= high + taper {
            0.0
        } else if freq > high {
            0.5 * (1.0 - ((freq - high) / taper * PI).cos())
        } else {
            1.0
        };
        *m = lo_gain * hi_gain;
    }

    let mut out_data = vec![0.0f32; layout.len()];
    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each(|(dst, src)| {
            let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_len];
            for (i, &v) in src.iter().enumerate() {
                buf[i].re = v;
            }
            fft_fwd.process(&mut buf);
            for (c, &gain) in buf.iter_mut().zip(mask.iter()) {
                *c *= gain;
            }
            fft_inv.process(&mut buf);
            for (i, d) in dst.iter_mut().enumerate() {
                *d = buf[i].re * inv_n;
            }
        });

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

/// Multi-trace waveform Similarity (`Similarity`):
/// Treats each trace segment `[z - hw ..= z + hw]` as a vector and computes
/// `sim(a, b) = 1.0 - ||a - b|| / (||a|| + ||b||)` across neighbor pairs, returning the
/// minimum pairwise similarity so structural discontinuities (faults, channel edges) drop sharply.
fn compute_similarity(
    input: &VolumeBrick,
    il_stepout: usize,
    xl_stepout: usize,
    z_half_window: usize,
) -> VolumeBrick {
    let layout = input.layout;
    let n_il = layout.n_il;
    let n_xl = layout.n_xl;
    let n_z = layout.n_z;
    let hw = z_half_window.max(1);
    let dil = il_stepout.max(1) as isize;
    let dxl = xl_stepout.max(1) as isize;

    // Symmetric cross-pairs around each trace (inline pair + crossline pair + diagonals).
    let pairs: &[(isize, isize, isize, isize)] = &[
        (-dil, 0, dil, 0),
        (0, -dxl, 0, dxl),
        (-dil, -dxl, dil, dxl),
        (-dil, dxl, dil, -dxl),
    ];

    let mut out_data = vec![1.0f32; layout.len()];

    out_data
        .par_chunks_mut(n_xl * n_z)
        .enumerate()
        .for_each(|(il, il_plane)| {
            for xl in 0..n_xl {
                let dst_trc = &mut il_plane[xl * n_z..(xl + 1) * n_z];
                let mut valid_pairs = Vec::with_capacity(pairs.len());
                for &(ai, ax, bi, bx) in pairs {
                    let i0 = (il as isize + ai).clamp(0, n_il as isize - 1) as usize;
                    let x0 = (xl as isize + ax).clamp(0, n_xl as isize - 1) as usize;
                    let i1 = (il as isize + bi).clamp(0, n_il as isize - 1) as usize;
                    let x1 = (xl as isize + bx).clamp(0, n_xl as isize - 1) as usize;
                    if (i0, x0) != (i1, x1) {
                        valid_pairs.push((input.trace(i0, x0), input.trace(i1, x1)));
                    }
                }

                if valid_pairs.is_empty() {
                    dst_trc.fill(1.0);
                    continue;
                }

                for (z, out_v) in dst_trc.iter_mut().enumerate() {
                    let lo = z.saturating_sub(hw);
                    let hi = (z + hw + 1).min(n_z);
                    let mut min_sim = 1.0f32;

                    for &(trc_a, trc_b) in &valid_pairs {
                        let mut diff_sq = 0.0f32;
                        let mut a_sq = 0.0f32;
                        let mut b_sq = 0.0f32;
                        for k in lo..hi {
                            let va = trc_a[k];
                            let vb = trc_b[k];
                            let d = va - vb;
                            diff_sq += d * d;
                            a_sq += va * va;
                            b_sq += vb * vb;
                        }
                        let denom = a_sq.sqrt() + b_sq.sqrt();
                        let sim = if denom > 1e-6 {
                            (1.0 - diff_sq.sqrt() / denom).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        if sim < min_sim {
                            min_sim = sim;
                        }
                    }
                    *out_v = min_sim;
                }
            }
        });

    VolumeBrick::from_vec(n_il, n_xl, n_z, out_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_io::{SyntheticConfig, VolumeStore, generate_synthetic_volume};

    #[test]
    fn envelope_and_rms_are_non_negative() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 12,
            n_xl: 12,
            n_z: 64,
            ..Default::default()
        });
        let brick = vol.read_brick(vol.survey().full_sampling());
        let backend = RustCpuBackend;

        let env = backend.compute_brick(&brick, &AttributeKind::Envelope, 4.0);
        assert!(env.data.iter().all(|&v| v >= 0.0 && v.is_finite()));
        assert!(env.data.iter().copied().fold(0.0f32, f32::max) > 0.1);

        let rms = backend.compute_brick(&brick, &AttributeKind::RmsEnergy { half_window: 4 }, 4.0);
        assert!(rms.data.iter().all(|&v| v >= 0.0 && v.is_finite()));
    }

    #[test]
    fn similarity_detects_fault_discontinuity() {
        // Construct a small cube with a clean vertical fault step at xl = 4.
        let (n_il, n_xl, n_z) = (8, 9, 48);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let shift = if xl < 4 { 0.0 } else { 5.0 };
                for z in 0..n_z {
                    let v = ((z as f32 - shift) * 0.4).sin();
                    brick.set(il, xl, z, v);
                }
            }
        }
        let sim = RustCpuBackend.compute_brick(
            &brick,
            &AttributeKind::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 4,
            },
            4.0,
        );
        let smooth_zone = sim.get(4, 1, 24);
        let fault_zone = sim.get(4, 4, 24);
        assert!(
            smooth_zone > 0.95 && fault_zone < 0.65,
            "expected fault_zone ({fault_zone}) << smooth_zone ({smooth_zone})"
        );
    }
}
