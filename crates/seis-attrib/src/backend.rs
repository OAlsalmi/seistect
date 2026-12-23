use std::f32::consts::PI;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use seis_core::{BrickLayout, ColormapPreset, VolumeBrick};

use crate::dip::{DipConfig, compute_structure_tensor_dip};
use crate::geometry::{
    compute_curvature_direct, compute_dip_guided_variance_direct, compute_sobel_3d,
};
use crate::spec::AttributeKind;
use crate::spectral::{GsdMode, compute_gsd_brick, compute_gsd_rgb_fused_bricks};

/// Process-wide cached `FftPlanner` so repeated slice/tile calls never rebuild twiddle tables.
fn global_fft_planner() -> &'static Mutex<FftPlanner<f32>> {
    static PLANNER: OnceLock<Mutex<FftPlanner<f32>>> = OnceLock::new();
    PLANNER.get_or_init(|| Mutex::new(FftPlanner::<f32>::new()))
}

/// Fetch a cached forward FFT plan for `len`.
pub(crate) fn cached_fft_forward(len: usize) -> Arc<dyn Fft<f32>> {
    let mut planner = global_fft_planner()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    planner.plan_fft_forward(len)
}

/// Fetch a cached `(forward, inverse)` FFT plan pair for `len`.
pub(crate) fn cached_fft_pair(len: usize) -> (Arc<dyn Fft<f32>>, Arc<dyn Fft<f32>>) {
    let mut planner = global_fft_planner()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    (
        planner.plan_fft_forward(len),
        planner.plan_fft_inverse(len),
    )
}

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
    /// Compute 3-frequency GSD RGB bricks. Defaults to 3 individual calls; CPU backends can
    /// override with a single shared-FFT fused pass.
    fn compute_gsd_rgb_bricks(
        &self,
        input: &VolumeBrick,
        dt_ms: f32,
        freqs_hz: [f32; 3],
        cycles: f32,
        phase_deg: f32,
        mode: GsdMode,
        max_filter_len: f32,
    ) -> [VolumeBrick; 3] {
        [
            self.compute_brick(
                input,
                &AttributeKind::Gsd {
                    freq_hz: freqs_hz[0],
                    cycles,
                    phase_deg,
                    mode,
                    max_filter_len,
                },
                dt_ms,
            ),
            self.compute_brick(
                input,
                &AttributeKind::Gsd {
                    freq_hz: freqs_hz[1],
                    cycles,
                    phase_deg,
                    mode,
                    max_filter_len,
                },
                dt_ms,
            ),
            self.compute_brick(
                input,
                &AttributeKind::Gsd {
                    freq_hz: freqs_hz[2],
                    cycles,
                    phase_deg,
                    mode,
                    max_filter_len,
                },
                dt_ms,
            ),
        ]
    }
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

    fn compute_gsd_rgb_bricks(
        &self,
        input: &VolumeBrick,
        dt_ms: f32,
        freqs_hz: [f32; 3],
        cycles: f32,
        phase_deg: f32,
        mode: GsdMode,
        max_filter_len: f32,
    ) -> [VolumeBrick; 3] {
        compute_gsd_rgb_fused_bricks(input, dt_ms, freqs_hz, cycles, phase_deg, mode, max_filter_len)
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
            AttributeKind::Sweetness => compute_sweetness(input, dt_ms),
            AttributeKind::RelativeAcousticImpedance { low_cut_hz } => {
                compute_relative_acoustic_impedance(input, dt_ms, low_cut_hz)
            }
            AttributeKind::ApparentPolarity => {
                compute_hilbert_family(input, dt_ms, HilbertMode::ApparentPolarity)
            }
            AttributeKind::FirstDerivative => compute_first_derivative(input, dt_ms),
            AttributeKind::SecondDerivative => compute_second_derivative(input, dt_ms),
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
            AttributeKind::DipGuidedVariance {
                radius_xy,
                z_half_window,
            } => compute_dip_guided_variance_direct(input, radius_xy, z_half_window),
            AttributeKind::Sobel { z_half_window } => compute_sobel_3d(input, z_half_window),
            AttributeKind::Chaos {
                smooth_xy,
                smooth_z,
            } => compute_structure_tensor_dip(
                input,
                &DipConfig {
                    smooth_xy,
                    smooth_z,
                    max_dip: 3.0,
                },
            )
            .chaos,
            AttributeKind::CurvatureMostPos {
                smooth_xy,
                smooth_z,
            } => compute_curvature_direct(input, smooth_xy, smooth_z).most_positive,
            AttributeKind::CurvatureMostNeg {
                smooth_xy,
                smooth_z,
            } => compute_curvature_direct(input, smooth_xy, smooth_z).most_negative,
            AttributeKind::Custom { .. } => input.clone(),
        }
    }
}

#[derive(Clone, Copy)]
enum HilbertMode {
    Envelope,
    PhaseDeg,
    FreqHz,
    ApparentPolarity,
}

fn compute_hilbert_family(input: &VolumeBrick, dt_ms: f32, mode: HilbertMode) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let fft_len = n_z.next_power_of_two().max(8);
    let dt_s = (dt_ms * 0.001).max(1e-6);

    let (fft_fwd, fft_inv) = cached_fft_pair(fft_len);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());

    let mut out_data = vec![0.0f32; layout.len()];
    let inv_n = 1.0 / (fft_len as f32);
    let half = fft_len / 2;
    let nyquist = 0.5 / dt_s;
    let inv_2pi_dt = 1.0 / (2.0 * PI * dt_s);
    let need_phases = matches!(mode, HilbertMode::FreqHz);

    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each_init(
            || {
                (
                    vec![Complex::new(0.0f32, 0.0f32); fft_len],
                    vec![Complex::new(0.0f32, 0.0f32); scratch_len],
                    if need_phases {
                        vec![0.0f32; n_z]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(buf, scratch, phases), (dst, src)| {
                for (i, &v) in src.iter().enumerate() {
                    buf[i] = Complex::new(v, 0.0);
                }
                buf[n_z..fft_len].fill(Complex::new(0.0, 0.0));
                fft_fwd.process_with_scratch(buf, scratch);

                // Analytic signal multiplier in frequency domain:
                // DC (0) & Nyquist (N/2): * 1, positive freqs (1..N/2): * 2, negative freqs: * 0
                for c in &mut buf[1..half] {
                    *c *= 2.0;
                }
                buf[(half + 1)..fft_len].fill(Complex::new(0.0, 0.0));

                fft_inv.process_with_scratch(buf, scratch);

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
                            let freq = dphi * inv_2pi_dt;
                            dst[i] = freq.clamp(0.0, nyquist);
                        }
                    }
                    HilbertMode::ApparentPolarity => {
                        for (i, d) in dst.iter_mut().enumerate() {
                            let a = buf[i] * inv_n;
                            let env = a.norm();
                            let sign = if src[i] >= 0.0 { 1.0 } else { -1.0 };
                            *d = env * sign;
                        }
                    }
                }
            },
        );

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
        .for_each_init(
            || vec![0.0f64; n_z + 1],
            |prefix, (dst, src)| {
                // Prefix sum of squares gives O(n_z) regardless of window size!
                prefix[0] = 0.0;
                for (i, &v) in src.iter().enumerate() {
                    prefix[i + 1] = prefix[i] + (v as f64) * (v as f64);
                }
                for (z, d) in dst.iter_mut().enumerate() {
                    let lo = z.saturating_sub(hw);
                    let hi = (z + hw + 1).min(n_z);
                    let count = (hi - lo).max(1) as f64;
                    *d = ((prefix[hi] - prefix[lo]) / count).max(0.0).sqrt() as f32;
                }
            },
        );

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

/// Single-pass fused Sweetness (`Envelope / sqrt(max(|InstFreq|, 2.0))`): computes one analytic
/// signal FFT per trace instead of two full Hilbert passes (2x faster, 2x less peak RAM).
fn compute_sweetness(input: &VolumeBrick, dt_ms: f32) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let fft_len = n_z.next_power_of_two().max(8);
    let dt_s = (dt_ms * 0.001).max(1e-6);

    let (fft_fwd, fft_inv) = cached_fft_pair(fft_len);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());

    let mut out_data = vec![0.0f32; layout.len()];
    let inv_n = 1.0 / (fft_len as f32);
    let half = fft_len / 2;
    let nyquist = 0.5 / dt_s;
    let inv_2pi_dt = 1.0 / (2.0 * PI * dt_s);

    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each_init(
            || {
                (
                    vec![Complex::new(0.0f32, 0.0f32); fft_len],
                    vec![Complex::new(0.0f32, 0.0f32); scratch_len],
                    vec![0.0f32; n_z],
                )
            },
            |(buf, scratch, phases), (dst, src)| {
                for (i, &v) in src.iter().enumerate() {
                    buf[i] = Complex::new(v, 0.0);
                }
                buf[n_z..fft_len].fill(Complex::new(0.0, 0.0));
                fft_fwd.process_with_scratch(buf, scratch);

                for c in &mut buf[1..half] {
                    *c *= 2.0;
                }
                buf[(half + 1)..fft_len].fill(Complex::new(0.0, 0.0));
                fft_inv.process_with_scratch(buf, scratch);

                for i in 0..n_z {
                    let a = buf[i] * inv_n;
                    phases[i] = a.im.atan2(a.re);
                }
                for i in 0..n_z {
                    let env = (buf[i] * inv_n).norm();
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
                    let freq = (dphi * inv_2pi_dt).clamp(0.0, nyquist);
                    dst[i] = env / freq.abs().max(2.0).sqrt();
                }
            },
        );

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

/// Band-limited cumulative integration of seismic reflectivity (`1 / (i * omega)` with
/// cosine low-cut taper below `low_cut_hz` to prevent DC drift).
fn compute_relative_acoustic_impedance(
    input: &VolumeBrick,
    dt_ms: f32,
    low_cut_hz: f32,
) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let fft_len = n_z.next_power_of_two().max(8);
    let dt_s = (dt_ms * 0.001).max(1e-6);
    let df = 1.0 / (fft_len as f32 * dt_s);
    let lo = low_cut_hz.clamp(2.0, 25.0);
    let taper = (lo * 0.6).max(2.0);

    let (fft_fwd, fft_inv) = cached_fft_pair(fft_len);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());
    let inv_n = 1.0 / (fft_len as f32);

    // Precompute stabilized `1 / (i * omega) = -i / omega` filter.
    let mut filter = vec![Complex::new(0.0f32, 0.0f32); fft_len];
    let half = fft_len / 2;
    for k in 1..fft_len {
        if fft_len % 2 == 0 && k == half {
            // Preserve exact Hermitian symmetry for real-valued IFFT at Nyquist.
            filter[k] = Complex::new(0.0, 0.0);
            continue;
        }
        let signed_bin = if k < half {
            k as f32
        } else {
            (k as isize - fft_len as isize) as f32
        };
        let abs_freq = signed_bin.abs() * df;
        let gain = if abs_freq <= lo - taper {
            0.0
        } else if abs_freq < lo {
            0.5 * (1.0 + ((lo - abs_freq) / taper * PI).cos())
        } else {
            1.0
        };
        let omega = 2.0 * PI * signed_bin * df;
        // Scale by 2*pi*lo so RAI retains comparable amplitude order to input seismic.
        let scale = gain * (2.0 * PI * lo) / omega;
        filter[k] = Complex::new(0.0, -scale);
    }

    let mut out_data = vec![0.0f32; layout.len()];
    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each_init(
            || {
                (
                    vec![Complex::new(0.0f32, 0.0f32); fft_len],
                    vec![Complex::new(0.0f32, 0.0f32); scratch_len],
                )
            },
            |(buf, scratch), (dst, src)| {
                for (i, &v) in src.iter().enumerate() {
                    buf[i] = Complex::new(v, 0.0);
                }
                buf[n_z..fft_len].fill(Complex::new(0.0, 0.0));
                fft_fwd.process_with_scratch(buf, scratch);
                for (c, &h) in buf.iter_mut().zip(filter.iter()) {
                    *c *= h;
                }
                fft_inv.process_with_scratch(buf, scratch);
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = buf[i].re * inv_n;
                }
            },
        );

    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

fn compute_first_derivative(input: &VolumeBrick, dt_ms: f32) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let inv_2dt = 1.0 / (2.0 * (dt_ms * 0.001).max(1e-6));
    let mut out_data = vec![0.0f32; layout.len()];
    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each(|(dst, src)| {
            if n_z < 2 {
                return;
            }
            dst[0] = (src[1] - src[0]) * (2.0 * inv_2dt);
            for z in 1..(n_z - 1) {
                dst[z] = (src[z + 1] - src[z - 1]) * inv_2dt;
            }
            dst[n_z - 1] = (src[n_z - 1] - src[n_z - 2]) * (2.0 * inv_2dt);
        });
    VolumeBrick::from_vec(layout.n_il, layout.n_xl, layout.n_z, out_data)
}

fn compute_second_derivative(input: &VolumeBrick, dt_ms: f32) -> VolumeBrick {
    let layout = input.layout;
    let n_z = layout.n_z;
    let dt_s = (dt_ms * 0.001).max(1e-6);
    let inv_dt2 = 1.0 / (dt_s * dt_s);
    let mut out_data = vec![0.0f32; layout.len()];
    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each(|(dst, src)| {
            if n_z < 3 {
                return;
            }
            dst[0] = (src[2] - 2.0 * src[1] + src[0]) * inv_dt2;
            for z in 1..(n_z - 1) {
                dst[z] = (src[z + 1] - 2.0 * src[z] + src[z - 1]) * inv_dt2;
            }
            dst[n_z - 1] = (src[n_z - 1] - 2.0 * src[n_z - 2] + src[n_z - 3]) * inv_dt2;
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

    let (fft_fwd, fft_inv) = cached_fft_pair(fft_len);
    let scratch_len = fft_fwd
        .get_inplace_scratch_len()
        .max(fft_inv.get_inplace_scratch_len());
    let inv_n = 1.0 / (fft_len as f32);

    // Precompute cosine-tapered frequency response.
    let mut mask = vec![0.0f32; fft_len];
    for (k, m) in mask.iter_mut().enumerate() {
        let bin = if k <= fft_len / 2 { k } else { fft_len - k };
        let freq = bin as f32 * df;
        let lo_gain = if freq <= low - taper {
            0.0
        } else if freq < low {
            0.5 * (1.0 + ((low - freq) / taper * PI).cos())
        } else {
            1.0
        };
        let hi_gain = if freq >= high + taper {
            0.0
        } else if freq > high {
            0.5 * (1.0 + ((freq - high) / taper * PI).cos())
        } else {
            1.0
        };
        *m = lo_gain * hi_gain;
    }

    let mut out_data = vec![0.0f32; layout.len()];
    out_data
        .par_chunks_mut(n_z)
        .zip(input.data.par_chunks(n_z))
        .for_each_init(
            || {
                (
                    vec![Complex::new(0.0f32, 0.0f32); fft_len],
                    vec![Complex::new(0.0f32, 0.0f32); scratch_len],
                )
            },
            |(buf, scratch), (dst, src)| {
                for (i, &v) in src.iter().enumerate() {
                    buf[i] = Complex::new(v, 0.0);
                }
                buf[n_z..fft_len].fill(Complex::new(0.0, 0.0));
                fft_fwd.process_with_scratch(buf, scratch);
                for (c, &gain) in buf.iter_mut().zip(mask.iter()) {
                    *c *= gain;
                }
                fft_inv.process_with_scratch(buf, scratch);
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = buf[i].re * inv_n;
                }
            },
        );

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

    #[test]
    fn bandpass_passes_inband_and_attenuates_taper_stopband() {
        // dt = 4 ms (Nyquist = 125 Hz), N = 256 -> df = 0.9765625 Hz
        let n_z = 256;
        let dt_ms = 4.0f32;
        let dt_s = dt_ms * 0.001;
        let make_sine = |freq_hz: f32| {
            let mut b = VolumeBrick::zeros(1, 1, n_z);
            for z in 0..n_z {
                b.set(0, 0, z, (2.0 * PI * freq_hz * (z as f32) * dt_s).sin());
            }
            b
        };
        let rms_of = |b: &VolumeBrick| -> f32 {
            let s: f32 = b.data.iter().map(|v| v * v).sum();
            (s / b.data.len() as f32).sqrt()
        };

        let kind = AttributeKind::Bandpass {
            low_hz: 15.0,
            high_hz: 45.0,
        };
        // In-band (30 Hz) -> gain ~ 1.0
        let in_in = make_sine(30.0);
        let in_out = RustCpuBackend.compute_brick(&in_in, &kind, dt_ms);
        let in_gain = rms_of(&in_out) / rms_of(&in_in);
        assert!(in_gain > 0.95, "expected in-band gain ~1.0, got {in_gain}");

        // Mid-taper near passband edge (13.5 Hz, taper = 4.5 Hz, so 13.5 is closer to 15 than 10.5)
        // must have HIGHER gain than near stopband edge (11.5 Hz)!
        let near_pass = make_sine(13.5);
        let near_stop = make_sine(11.5);
        let g_pass = rms_of(&RustCpuBackend.compute_brick(&near_pass, &kind, dt_ms)) / rms_of(&near_pass);
        let g_stop = rms_of(&RustCpuBackend.compute_brick(&near_stop, &kind, dt_ms)) / rms_of(&near_stop);
        assert!(
            g_pass > 0.7 && g_stop < 0.3 && g_pass > g_stop,
            "cosine taper must rise monotonically into passband: g_pass={g_pass}, g_stop={g_stop}"
        );

        // Deep stopband (4 Hz) -> gain ~ 0.0
        let stop_in = make_sine(4.0);
        let stop_out = RustCpuBackend.compute_brick(&stop_in, &kind, dt_ms);
        let stop_gain = rms_of(&stop_out) / rms_of(&stop_in);
        assert!(stop_gain < 0.05, "expected stopband gain ~0.0, got {stop_gain}");
    }

    #[test]
    fn fused_sweetness_matches_two_pass_envelope_over_sqrt_freq() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 8,
            n_xl: 8,
            n_z: 96,
            ..Default::default()
        });
        let brick = vol.read_brick(vol.survey().full_sampling());
        let env = compute_hilbert_family(&brick, 4.0, HilbertMode::Envelope);
        let freq = compute_hilbert_family(&brick, 4.0, HilbertMode::FreqHz);
        let sweet = compute_sweetness(&brick, 4.0);

        let mut max_diff = 0.0f32;
        for i in 0..brick.data.len() {
            let expected = env.data[i] / freq.data[i].abs().max(2.0).sqrt();
            let diff = (sweet.data[i] - expected).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(
            max_diff < 1e-5,
            "fused single-pass sweetness must match two-pass reference (max_diff={max_diff})"
        );
    }
}
