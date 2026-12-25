//! Interactive Well-Tie & Synthetic Seismogram Studio.
//!
//! Performs full geophysical seismic-to-well calibration on a bounded local seismic brick:
//! 1. Acoustic Impedance (`AI = Vp * RHOB`, with Gardner `0.31 * Vp^0.25` density fallback) and
//!    Reflection Coefficient (`RC`) synthesis resampled cleanly along the true 3D wellbore path.
//! 2. Multi-mode wavelet extraction:
//!    - **Statistical** zero-phase wavelet from averaged local 3D seismic amplitude spectrum,
//!    - **Deterministic** regularized frequency-domain Wiener wavelet matched to well `RC`,
//!    - **Ricker** analytic zero-phase wavelet (user frequency or auto-estimated peak frequency).
//! 3. Joint **bulk time/depth shift (`Δz`)** + **constant phase rotation (`Δφ`)** optimization
//!    via Hilbert analytic signal rotation (`s_φ = cos φ · s + sin φ · H[s]`).
//! 4. **Regularized smooth piecewise stretch/squeeze** time-depth calibration with strict interval
//!    velocity strain bounds (`|d(Δz)/dz| <= max_stretch_pct / 100`) so T-D curves remain physical.

use std::f32::consts::{PI, TAU};

use rustfft::{FftPlanner, num_complex::Complex};
use seis_core::{SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::well::WellBore;

/// Wavelet extraction / synthesis strategy for Well-Tie Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaveletExtractionMode {
    /// Zero-phase statistical wavelet extracted from the averaged local seismic amplitude spectrum.
    Statistical,
    /// Regularized frequency-domain Wiener wavelet matched directly to well reflectivity `RC`.
    Deterministic,
    /// Analytic zero-phase Ricker wavelet at `wavelet_hz`.
    Ricker,
}

impl WaveletExtractionMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "deterministic" | "wiener" | "matched" => Self::Deterministic,
            "ricker" | "analytic" => Self::Ricker,
            _ => Self::Statistical,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Statistical => "statistical",
            Self::Deterministic => "deterministic",
            Self::Ricker => "ricker",
        }
    }
}

/// Parameters controlling [`run_well_tie_studio`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellTieStudioParams {
    pub wavelet_mode: WaveletExtractionMode,
    /// Nominal Ricker frequency (Hz) when `wavelet_mode == Ricker` (or fallback).
    pub wavelet_hz: f32,
    /// Half-length of extracted wavelet in samples (clamped to `8..=48`).
    pub wavelet_half_samples: usize,
    /// Search range `[-max_bulk_shift_samples..=+max_bulk_shift_samples]` for bulk T-D shift.
    pub max_bulk_shift_samples: isize,
    /// Whether to jointly optimize constant phase rotation `φ ∈ [-180°, +180°)`.
    pub optimize_phase: bool,
    /// Whether to follow bulk+phase tie with bounded-strain piecewise stretch/squeeze.
    pub enable_stretch_squeeze: bool,
    /// Maximum allowed interval velocity / time-depth strain (%) during stretch/squeeze (default 12%).
    pub max_stretch_pct: f32,
    /// Maximum residual local shift (samples) during stretch/squeeze (default 6).
    pub max_local_shift_samples: isize,
    /// Whether to apply the calibrated T-D shift back to the `WellBore` (z_values, trajectory, markers).
    pub apply_calibration: bool,
}

impl Default for WellTieStudioParams {
    fn default() -> Self {
        Self {
            wavelet_mode: WaveletExtractionMode::Statistical,
            wavelet_hz: 28.0,
            wavelet_half_samples: 24,
            max_bulk_shift_samples: 16,
            optimize_phase: true,
            enable_stretch_squeeze: true,
            max_stretch_pct: 12.0,
            max_local_shift_samples: 6,
            apply_calibration: false,
        }
    }
}

/// Marker shift entry produced by Well-Tie Studio.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedMarkerShift {
    pub name: String,
    pub old_z: f32,
    pub new_z: f32,
    pub delta_z: f32,
}

/// Complete quantitative & waveform output of [`run_well_tie_studio`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellTieStudioReport {
    pub well_name: String,
    pub wavelet_mode: String,
    pub wavelet_peak_hz: f32,
    pub wavelet_half_len: usize,
    pub wavelet_samples: Vec<f32>,
    pub z_lo: usize,
    pub z_hi: usize,
    pub z_unit: String,
    pub z_values_valid: Vec<f32>,
    pub ai_curve: Vec<f32>,
    pub rc_curve: Vec<f32>,
    pub seismic_trace: Vec<f32>,
    pub initial_synthetic: Vec<f32>,
    pub bulk_phase_synthetic: Vec<f32>,
    pub tied_synthetic: Vec<f32>,
    pub initial_corr: f32,
    pub bulk_phase_corr: f32,
    pub tied_corr: f32,
    pub optimal_bulk_shift_samples: f32,
    pub optimal_bulk_shift_z: f32,
    pub optimal_phase_deg: f32,
    pub max_local_stretch_pct: f32,
    /// Total shift `Δz(z)` in physical survey Z units at each sample in `z_lo..=z_hi`.
    pub total_shift_z: Vec<f32>,
    /// Lag correlation curve `(lag_z_phys, signed_pearson_r)` across `[-max_bulk..+max_bulk]`.
    pub lag_corr_curve: Vec<(f32, f32)>,
    pub calibrated_markers: Vec<CalibratedMarkerShift>,
    pub applied_calibration: bool,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 6 {
        return 0.0;
    }
    let (mut ma, mut mb) = (0.0f64, 0.0f64);
    let mut cnt = 0usize;
    for i in 0..n {
        if a[i].is_finite() && b[i].is_finite() {
            ma += a[i] as f64;
            mb += b[i] as f64;
            cnt += 1;
        }
    }
    if cnt < 6 {
        return 0.0;
    }
    ma /= cnt as f64;
    mb /= cnt as f64;
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        if a[i].is_finite() && b[i].is_finite() {
            let x = a[i] as f64 - ma;
            let y = b[i] as f64 - mb;
            num += x * y;
            da += x * x;
            db += y * y;
        }
    }
    let denom = (da * db).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Compute discrete Hilbert quadrature trace `H[x]` via zero-padded FFT.
fn hilbert_quadrature(x: &[f32]) -> Vec<f32> {
    let n = x.len();
    if n < 4 {
        return vec![0.0; n];
    }
    let nfft = (n * 2).next_power_of_two().max(64);
    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let mut buf: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); nfft];
    for (i, &v) in x.iter().enumerate() {
        buf[i] = Complex::new(if v.is_finite() { v } else { 0.0 }, 0.0);
    }
    fft_fwd.process(&mut buf);

    // Analytic signal multiplier: DC & Nyquist * 1, positive freqs * 2, negative freqs * 0
    for (k, c) in buf.iter_mut().enumerate() {
        if k == 0 || k == nfft / 2 {
            // keep
        } else if k < nfft / 2 {
            *c *= 2.0;
        } else {
            *c = Complex::new(0.0, 0.0);
        }
    }
    fft_inv.process(&mut buf);
    let scale = 1.0 / nfft as f32;
    (0..n).map(|i| buf[i].im * scale).collect()
}

/// Rotate trace phase by `phase_deg` degrees: `s_φ = cos(φ)·s + sin(φ)·H[s]`.
fn phase_rotate_trace(x: &[f32], hilb: &[f32], phase_deg: f32) -> Vec<f32> {
    let rad = phase_deg.to_radians();
    let c = rad.cos();
    let s = rad.sin();
    x.iter()
        .zip(hilb.iter())
        .map(|(&re, &im)| c * re + s * im)
        .collect()
}

#[inline]
fn sample_linear(vals: &[f32], pos: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let max_i = (vals.len() - 1) as f32;
    if pos < 0.0 || pos > max_i {
        return 0.0;
    }
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(vals.len() - 1);
    let f = pos - i0 as f32;
    vals[i0] * (1.0 - f) + vals[i1] * f
}

fn convolve_centered(rc: &[f32], wavelet: &[f32], hw: usize) -> Vec<f32> {
    let n = rc.len();
    let mut out = vec![0.0f32; n];
    let hw_i = hw as isize;
    for z in 0..n {
        let mut acc = 0.0f32;
        for (wi, &w) in wavelet.iter().enumerate() {
            let src = z as isize - (wi as isize - hw_i);
            if src >= 0 && (src as usize) < n {
                acc += rc[src as usize] * w;
            }
        }
        out[z] = acc;
    }
    out
}

fn estimate_wavelet_peak_hz(wavelet: &[f32], dt_s: f32) -> f32 {
    let nfft = (wavelet.len() * 4).next_power_of_two().max(256);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(nfft);
    let mut buf = vec![Complex::new(0.0f32, 0.0); nfft];
    for (i, &w) in wavelet.iter().enumerate() {
        buf[i] = Complex::new(w, 0.0);
    }
    fft.process(&mut buf);
    let df = 1.0 / (nfft as f32 * dt_s.max(1e-4));
    let mut best_k = 1usize;
    let mut best_mag = -1.0f32;
    for (k, c) in buf.iter().enumerate().take(nfft / 2).skip(1) {
        let mag = c.norm();
        if mag > best_mag {
            best_mag = mag;
            best_k = k;
        }
    }
    (best_k as f32 * df).clamp(4.0, 0.48 / dt_s.max(1e-4))
}

fn build_ricker_wavelet(freq_hz: f32, dt_s: f32, hw: usize) -> Vec<f32> {
    let nyquist = 0.5 / dt_s.max(1e-4);
    let f0 = freq_hz.clamp(5.0, (nyquist * 0.90).max(10.0));
    let mut w = Vec::with_capacity(2 * hw + 1);
    let hw_i = hw as isize;
    for k in -hw_i..=hw_i {
        let t = k as f32 * dt_s;
        let u = PI * f0 * t;
        let u2 = u * u;
        w.push((1.0 - 2.0 * u2) * (-u2).exp());
    }
    w
}

/// Extract a zero-phase statistical wavelet from the averaged amplitude spectrum of all traces in
/// the local seismic brick around the wellbore (over `[z_lo..=z_hi]`).
fn extract_statistical_wavelet(
    seismic: &VolumeBrick,
    z_lo: usize,
    z_hi: usize,
    hw: usize,
) -> Vec<f32> {
    let n_seg = (z_hi + 1).saturating_sub(z_lo);
    if n_seg < 16 {
        return build_ricker_wavelet(28.0, 0.004, hw);
    }
    let nfft = (n_seg * 2).next_power_of_two().max(128);
    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let (n_il, n_xl) = (seismic.layout.n_il, seismic.layout.n_xl);
    let mut avg_amp = vec![0.0f64; nfft];
    let mut trace_cnt = 0usize;
    let mut buf = vec![Complex::new(0.0f32, 0.0); nfft];

    // Hann taper across the Z analysis window
    let denom = (n_seg.saturating_sub(1)).max(1) as f32;
    for il in 0..n_il {
        for xl in 0..n_xl {
            buf.fill(Complex::new(0.0, 0.0));
            let mut energy = 0.0f32;
            for j in 0..n_seg {
                let v = seismic.get(il, xl, z_lo + j);
                if v.is_finite() {
                    let win = 0.5 * (1.0 - (TAU * j as f32 / denom).cos());
                    let tv = v * win;
                    buf[j] = Complex::new(tv, 0.0);
                    energy += tv * tv;
                }
            }
            if energy < 1e-10 {
                continue;
            }
            let rms = (energy / n_seg as f32).sqrt().max(1e-6);
            for b in &mut buf[..n_seg] {
                b.re /= rms;
            }
            fft_fwd.process(&mut buf);
            for (k, c) in buf.iter().enumerate() {
                avg_amp[k] += c.norm() as f64;
            }
            trace_cnt += 1;
        }
    }
    if trace_cnt == 0 {
        return build_ricker_wavelet(28.0, 0.004, hw);
    }
    // Zero-phase amplitude spectrum -> IFFT -> circular-shift centered at hw -> Hann taper
    let mut spec = vec![Complex::new(0.0f32, 0.0); nfft];
    for (k, &a) in avg_amp.iter().enumerate() {
        // Gentle zero-DC suppression so wavelet has zero mean
        let dc_guard = if k == 0 { 0.0 } else { 1.0 };
        spec[k] = Complex::new((a / trace_cnt as f64) as f32 * dc_guard, 0.0);
    }
    fft_inv.process(&mut spec);

    let mut w = vec![0.0f32; 2 * hw + 1];
    let mut max_abs = 0.0f32;
    for k in -(hw as isize)..=(hw as isize) {
        let idx = ((k.rem_euclid(nfft as isize)) as usize) % nfft;
        let win = 0.5 * (1.0 + (PI * k as f32 / hw.max(1) as f32).cos());
        let val = spec[idx].re * win;
        w[(k + hw as isize) as usize] = val;
        max_abs = max_abs.max(val.abs());
    }
    if max_abs > 1e-8 {
        // Enforce positive central peak for zero-phase convention
        let sign = if w[hw] < 0.0 { -1.0 } else { 1.0 };
        for v in &mut w {
            *v = (*v * sign) / max_abs;
        }
    }
    w
}

/// Extract a regularized frequency-domain Wiener deterministic wavelet matching `rc` to `seis`.
fn extract_deterministic_wavelet(rc: &[f32], seis: &[f32], hw: usize) -> Vec<f32> {
    let n = rc.len().min(seis.len());
    if n < 16 {
        return build_ricker_wavelet(28.0, 0.004, hw);
    }
    let nfft = (n * 2).next_power_of_two().max(128);
    let mut planner = FftPlanner::<f32>::new();
    let fft_fwd = planner.plan_fft_forward(nfft);
    let fft_inv = planner.plan_fft_inverse(nfft);

    let mut r_buf = vec![Complex::new(0.0f32, 0.0); nfft];
    let mut s_buf = vec![Complex::new(0.0f32, 0.0); nfft];
    let denom = (n.saturating_sub(1)).max(1) as f32;
    for i in 0..n {
        let win = 0.5 * (1.0 - (TAU * i as f32 / denom).cos());
        r_buf[i] = Complex::new(if rc[i].is_finite() { rc[i] * win } else { 0.0 }, 0.0);
        s_buf[i] = Complex::new(if seis[i].is_finite() { seis[i] * win } else { 0.0 }, 0.0);
    }
    fft_fwd.process(&mut r_buf);
    fft_fwd.process(&mut s_buf);

    let max_r2 = r_buf
        .iter()
        .map(|c| c.norm_sqr())
        .fold(0.0f32, f32::max)
        .max(1e-12);
    let eps = 0.08 * max_r2;

    let mut w_spec = vec![Complex::new(0.0f32, 0.0); nfft];
    for k in 0..nfft {
        if k == 0 {
            continue;
        }
        let num = s_buf[k] * r_buf[k].conj();
        let den = r_buf[k].norm_sqr() + eps;
        w_spec[k] = num / den;
    }
    fft_inv.process(&mut w_spec);

    let mut w = vec![0.0f32; 2 * hw + 1];
    let mut max_abs = 0.0f32;
    for k in -(hw as isize)..=(hw as isize) {
        let idx = ((k.rem_euclid(nfft as isize)) as usize) % nfft;
        let win = 0.5 * (1.0 + (PI * k as f32 / hw.max(1) as f32).cos());
        let val = w_spec[idx].re * win;
        w[(k + hw as isize) as usize] = val;
        max_abs = max_abs.max(val.abs());
    }
    if max_abs > 1e-8 {
        for v in &mut w {
            *v /= max_abs;
        }
    }
    w
}

/// Run the full **Interactive Well-Tie & Synthetic Seismogram Studio** on `well` using a bounded
/// local seismic brick (`seismic` may be either the full cube or a small `read_well_local_brick`).
/// `brick_il0`/`brick_xl0` specify the global origin offset of `seismic` inside `survey`.
pub fn run_well_tie_studio(
    well: &WellBore,
    seismic: &VolumeBrick,
    brick_il0: usize,
    brick_xl0: usize,
    survey: &SurvInfo,
    params: &WellTieStudioParams,
) -> WellTieStudioReport {
    let n_z = survey.n_z().min(seismic.layout.n_z);
    let z_unit = survey.z_domain.unit_label().to_string();
    let empty_fail = |msg: String| WellTieStudioReport {
        well_name: well.name.clone(),
        wavelet_mode: params.wavelet_mode.as_str().to_string(),
        wavelet_peak_hz: params.wavelet_hz,
        wavelet_half_len: params.wavelet_half_samples,
        wavelet_samples: Vec::new(),
        z_lo: 0,
        z_hi: 0,
        z_unit: z_unit.clone(),
        z_values_valid: Vec::new(),
        ai_curve: Vec::new(),
        rc_curve: Vec::new(),
        seismic_trace: Vec::new(),
        initial_synthetic: Vec::new(),
        bulk_phase_synthetic: Vec::new(),
        tied_synthetic: Vec::new(),
        initial_corr: 0.0,
        bulk_phase_corr: 0.0,
        tied_corr: 0.0,
        optimal_bulk_shift_samples: 0.0,
        optimal_bulk_shift_z: 0.0,
        optimal_phase_deg: 0.0,
        max_local_stretch_pct: 0.0,
        total_shift_z: Vec::new(),
        lag_corr_curve: Vec::new(),
        calibrated_markers: Vec::new(),
        applied_calibration: false,
        passed: false,
        diagnostics: vec![msg],
    };

    if well.z_values.len() < 8 || well.trajectory.is_empty() || n_z < 16 {
        return empty_fail("Wellbore has insufficient log samples or trajectory points".into());
    }

    let find_curve = |aliases: &[&str]| -> Option<&[f32]> {
        for a in aliases {
            if let Some(c) = well.logs.iter().find(|c| c.name.eq_ignore_ascii_case(a)) {
                return Some(&c.values);
            }
        }
        None
    };
    let vp_curve = find_curve(&["VP", "VEL", "P_VEL", "V_P"]);
    let dt_curve = find_curve(&["DT", "DTCO", "DTC", "SONIC", "AC"]);
    let rhob_curve = find_curve(&["RHOB", "RHOZ", "DEN", "DENSITY", "RHO"]);
    let fallback_curve = well.logs.first().map(|c| c.values.as_slice());

    let mut ai = vec![f32::NAN; n_z];
    let mut seis_trc = vec![0.0f32; n_z];
    let mut valid_range: Option<(usize, usize)> = None;
    let max_il = seismic.layout.n_il.saturating_sub(1);
    let max_xl = seismic.layout.n_xl.saturating_sub(1);

    for z_idx in 0..n_z {
        let z_val = survey.z.value_at(z_idx);
        let pp = well.z_values.partition_point(|&zv| zv < z_val);
        let pos = if pp == 0 {
            0
        } else if pp >= well.z_values.len() {
            well.z_values.len() - 1
        } else if (z_val - well.z_values[pp - 1]).abs() <= (well.z_values[pp] - z_val).abs() {
            pp - 1
        } else {
            pp
        };

        let (il_f, xl_f) = if well.trajectory.len() == well.z_values.len()
            && well.trajectory.len() >= 2
        {
            if pp == 0 {
                (well.trajectory[0][0], well.trajectory[0][1])
            } else if pp >= well.trajectory.len() {
                let last = well.trajectory[well.trajectory.len() - 1];
                (last[0], last[1])
            } else {
                let z0 = well.z_values[pp - 1];
                let z1 = well.z_values[pp];
                let frac = ((z_val - z0) / (z1 - z0).abs().max(1e-6)).clamp(0.0, 1.0);
                let p0 = well.trajectory[pp - 1];
                let p1 = well.trajectory[pp];
                (p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1]))
            }
        } else {
            let t_idx = pos.min(well.trajectory.len() - 1);
            (well.trajectory[t_idx][0], well.trajectory[t_idx][1])
        };

        let loc_il = ((il_f.round() as isize) - brick_il0 as isize).clamp(0, max_il as isize) as usize;
        let loc_xl = ((xl_f.round() as isize) - brick_xl0 as isize).clamp(0, max_xl as isize) as usize;
        // 3x3 local composite trace average reduces random noise along the wellbore
        let mut s_acc = 0.0f32;
        let mut s_w = 0.0f32;
        for di in -1isize..=1 {
            for dx in -1isize..=1 {
                let ci = (loc_il as isize + di).clamp(0, max_il as isize) as usize;
                let cx = (loc_xl as isize + dx).clamp(0, max_xl as isize) as usize;
                let v = seismic.get(ci, cx, z_idx);
                if v.is_finite() {
                    let wt = if di == 0 && dx == 0 { 2.0 } else { 0.5 };
                    s_acc += v * wt;
                    s_w += wt;
                }
            }
        }
        seis_trc[z_idx] = if s_w > 0.0 { s_acc / s_w } else { 0.0 };

        if (well.z_values[pos] - z_val).abs() <= survey.z.step.abs() * 2.5 {
            let vp = if let Some(vp_c) = vp_curve {
                vp_c.get(pos).copied().filter(|v| v.is_finite() && *v > 100.0)
            } else if let Some(dt_c) = dt_curve {
                dt_c.get(pos)
                    .copied()
                    .filter(|v| v.is_finite() && *v > 20.0)
                    .map(|dt| 304_800.0 / dt) // us/ft -> m/s
            } else {
                None
            };
            let rho = rhob_curve
                .and_then(|r| r.get(pos).copied())
                .filter(|v| v.is_finite() && *v > 0.5);
            // Gardner density fallback (`0.31 * Vp^0.25`) when sonic exists without RHOB
            let ai_val = match (vp, rho) {
                (Some(v), Some(r)) => Some(v * r),
                (Some(v), None) => Some(v * (0.31 * v.powf(0.25)).clamp(1.6, 3.0)),
                (None, Some(r)) => Some(2500.0 * r),
                (None, None) => fallback_curve
                    .and_then(|f| f.get(pos).copied())
                    .filter(|v| v.is_finite())
                    .map(|v| 5000.0 + v * 20.0),
            };
            if let Some(aiv) = ai_val {
                ai[z_idx] = aiv;
                valid_range = Some(match valid_range {
                    None => (z_idx, z_idx),
                    Some((lo, hi)) => (lo.min(z_idx), hi.max(z_idx)),
                });
            }
        }
    }

    let Some((z_lo, z_hi)) = valid_range else {
        return empty_fail("Well logs do not overlap survey Z range".into());
    };
    let seg_len = z_hi + 1 - z_lo;
    if seg_len < 12 {
        return empty_fail(format!(
            "Well overlap too short ({seg_len} samples; need >= 12)"
        ));
    }

    // Fill minor internal gaps in AI linearly
    let mut last_valid = ai[z_lo];
    for v in &mut ai[z_lo..=z_hi] {
        if v.is_finite() {
            last_valid = *v;
        } else {
            *v = last_valid;
        }
    }

    let ai_seg = ai[z_lo..=z_hi].to_vec();
    let seis_seg = seis_trc[z_lo..=z_hi].to_vec();
    let z_vals_seg: Vec<f32> = (z_lo..=z_hi).map(|z| survey.z.value_at(z)).collect();

    let mut rc_seg = vec![0.0f32; seg_len];
    for i in 1..seg_len {
        let denom = ai_seg[i - 1] + ai_seg[i];
        if denom.abs() > 1e-6 {
            rc_seg[i] = (ai_seg[i] - ai_seg[i - 1]) / denom;
        }
    }

    let dt_s = match survey.z_domain {
        ZDomain::TimeMs => (survey.z.step.abs() * 0.001).clamp(1e-4, 0.05),
        _ => (survey.z_step_meters_nominal() as f32 / 1250.0).clamp(0.001, 0.016),
    };
    let hw = params.wavelet_half_samples.clamp(8, 48).min(seg_len / 2);

    let wavelet = match params.wavelet_mode {
        WaveletExtractionMode::Statistical => extract_statistical_wavelet(seismic, z_lo, z_hi, hw),
        WaveletExtractionMode::Deterministic => extract_deterministic_wavelet(&rc_seg, &seis_seg, hw),
        WaveletExtractionMode::Ricker => build_ricker_wavelet(params.wavelet_hz, dt_s, hw),
    };
    let wavelet_peak_hz = estimate_wavelet_peak_hz(&wavelet, dt_s);

    // 1. Initial zero-shift, zero-phase synthetic
    let initial_synth = convolve_centered(&rc_seg, &wavelet, hw);
    let initial_corr = pearson_corr(&initial_synth, &seis_seg);

    // 2. Joint optimal bulk shift (Δz) + constant phase rotation (Δφ) search
    let max_lag = params
        .max_bulk_shift_samples
        .clamp(0, (seg_len as isize / 3).max(1));
    let hilb_init = hilbert_quadrature(&initial_synth);

    let phase_candidates: Vec<f32> = if params.optimize_phase {
        (-36..36).map(|k| k as f32 * 5.0).collect() // -180..+175 deg in 5° steps
    } else {
        vec![0.0]
    };

    let mut best_corr = initial_corr;
    let mut best_lag_i = 0isize;
    let mut best_phase_deg = 0.0f32;
    let mut best_rotated = initial_synth.clone();

    for &ph in &phase_candidates {
        let rot = if ph.abs() < 1e-4 {
            initial_synth.clone()
        } else {
            phase_rotate_trace(&initial_synth, &hilb_init, ph)
        };
        for lag in -max_lag..=max_lag {
            // Positive lag means shifting synthetic DOWN (+lag samples) aligns it with seismic[z + lag]
            let (s_slice, d_slice) = if lag >= 0 {
                let l = lag as usize;
                if l + 8 >= seg_len {
                    continue;
                }
                (&rot[..seg_len - l], &seis_seg[l..])
            } else {
                let l = (-lag) as usize;
                if l + 8 >= seg_len {
                    continue;
                }
                (&rot[l..], &seis_seg[..seg_len - l])
            };
            let r = pearson_corr(s_slice, d_slice);
            if r > best_corr {
                best_corr = r;
                best_lag_i = lag;
                best_phase_deg = ph;
                best_rotated = rot.clone();
            }
        }
    }

    // Refine sub-sample lag around best_lag_i using parabolic peak interpolation on lag curve
    let eval_lag_on_best = |lag: isize| -> f32 {
        if lag >= 0 {
            let l = lag as usize;
            if l + 8 >= seg_len {
                return 0.0;
            }
            pearson_corr(&best_rotated[..seg_len - l], &seis_seg[l..])
        } else {
            let l = (-lag) as usize;
            if l + 8 >= seg_len {
                return 0.0;
            }
            pearson_corr(&best_rotated[l..], &seis_seg[..seg_len - l])
        }
    };
    let mut lag_corr_curve = Vec::with_capacity((2 * max_lag + 1) as usize);
    for lag in -max_lag..=max_lag {
        lag_corr_curve.push((lag as f32 * survey.z.step, eval_lag_on_best(lag)));
    }
    let sub_delta = if best_lag_i > -max_lag && best_lag_i < max_lag {
        let rm = eval_lag_on_best(best_lag_i - 1);
        let r0 = eval_lag_on_best(best_lag_i);
        let rp = eval_lag_on_best(best_lag_i + 1);
        let denom = 2.0 * (rm - 2.0 * r0 + rp);
        if denom.abs() > 1e-6 {
            ((rm - rp) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let bulk_shift_samples = best_lag_i as f32 + sub_delta;

    // Build bulk+phase shifted synthetic aligned onto seismic grid `z`
    let bulk_phase_synth: Vec<f32> = (0..seg_len)
        .map(|i| sample_linear(&best_rotated, i as f32 - bulk_shift_samples))
        .collect();
    let bulk_phase_corr = pearson_corr(&bulk_phase_synth, &seis_seg);

    // 3. Regularized smooth piecewise stretch/squeeze (bounded interval velocity strain)
    let mut local_shift_samples = vec![0.0f32; seg_len];
    let mut max_local_stretch_pct = 0.0f32;
    let mut tied_synth = bulk_phase_synth.clone();
    let mut tied_corr = bulk_phase_corr;

    if params.enable_stretch_squeeze && seg_len >= 28 && params.max_local_shift_samples > 0 {
        let win_half = (seg_len / 8).clamp(8, 22);
        let max_loc = params.max_local_shift_samples.clamp(1, 10);
        let max_strain = (params.max_stretch_pct / 100.0).clamp(0.01, 0.35);

        // Estimate local residual lag inside sliding correlation windows
        let mut raw_loc = vec![0.0f32; seg_len];
        let mut raw_wt = vec![0.0f32; seg_len];
        let step_k = (win_half / 2).max(4);
        let mut center = win_half;
        while center + win_half < seg_len {
            let a0 = center - win_half;
            let a1 = center + win_half;
            let r_zero = pearson_corr(&bulk_phase_synth[a0..=a1], &seis_seg[a0..=a1]);
            let mut loc_best_r = r_zero;
            let mut loc_best_lag = 0isize;
            for dl in -max_loc..=max_loc {
                if dl == 0 {
                    continue;
                }
                let mut sa = Vec::with_capacity(a1 - a0 + 1);
                let mut sb = Vec::with_capacity(a1 - a0 + 1);
                for z in a0..=a1 {
                    let src = z as isize - dl;
                    if src >= 0 && (src as usize) < seg_len {
                        sa.push(bulk_phase_synth[src as usize]);
                        sb.push(seis_seg[z]);
                    }
                }
                let r = pearson_corr(&sa, &sb);
                // Mild penalty on large shifts so we don't chase noise
                let pen = 0.012 * (dl.abs() as f32);
                if r - pen > loc_best_r + 0.025 {
                    loc_best_r = r - pen;
                    loc_best_lag = dl;
                }
            }
            if loc_best_r > 0.25 {
                let wt = (loc_best_r - 0.2).max(0.05);
                for z in a0..=a1 {
                    let d = (z as f32 - center as f32) / win_half.max(1) as f32;
                    let g = (-2.0 * d * d).exp() * wt;
                    raw_loc[z] += loc_best_lag as f32 * g;
                    raw_wt[z] += g;
                }
            }
            center += step_k;
        }
        for i in 0..seg_len {
            if raw_wt[i] > 1e-6 {
                local_shift_samples[i] = raw_loc[i] / raw_wt[i];
            }
        }
        // Gaussian smooth + enforce strict physical velocity strain limit `|d(shift)/dz| <= max_strain`
        for _ in 0..4 {
            let prev = local_shift_samples.clone();
            for i in 1..(seg_len - 1) {
                local_shift_samples[i] = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
            }
        }
        for i in 1..seg_len {
            let diff = local_shift_samples[i] - local_shift_samples[i - 1];
            if diff.abs() > max_strain {
                local_shift_samples[i] = local_shift_samples[i - 1] + diff.signum() * max_strain;
            }
        }
        for i in (0..(seg_len - 1)).rev() {
            let diff = local_shift_samples[i] - local_shift_samples[i + 1];
            if diff.abs() > max_strain {
                local_shift_samples[i] = local_shift_samples[i + 1] + diff.signum() * max_strain;
            }
        }
        for i in 1..seg_len {
            let strain_pct = (local_shift_samples[i] - local_shift_samples[i - 1]).abs() * 100.0;
            max_local_stretch_pct = max_local_stretch_pct.max(strain_pct);
        }

        let candidate: Vec<f32> = (0..seg_len)
            .map(|i| {
                let total_s = bulk_shift_samples + local_shift_samples[i];
                sample_linear(&best_rotated, i as f32 - total_s)
            })
            .collect();
        let cand_corr = pearson_corr(&candidate, &seis_seg);
        if cand_corr > bulk_phase_corr + 0.005 {
            tied_synth = candidate;
            tied_corr = cand_corr;
        } else {
            local_shift_samples.fill(0.0);
            max_local_stretch_pct = 0.0;
        }
    }

    let total_shift_z: Vec<f32> = local_shift_samples
        .iter()
        .map(|&ls| (bulk_shift_samples + ls) * survey.z.step)
        .collect();
    let optimal_bulk_shift_z = bulk_shift_samples * survey.z.step;

    // Predict calibrated marker depths/times
    let interp_shift_at_z = |zv: f32| -> f32 {
        let z_idx_f = (zv - survey.z.start) / survey.z.step.max(1e-6);
        let rel = (z_idx_f - z_lo as f32).clamp(0.0, (seg_len - 1) as f32);
        sample_linear(&total_shift_z, rel)
    };
    let calibrated_markers: Vec<CalibratedMarkerShift> = well
        .markers
        .iter()
        .map(|m| {
            let dz = interp_shift_at_z(m.z_value);
            CalibratedMarkerShift {
                name: m.name.clone(),
                old_z: m.z_value,
                new_z: m.z_value + dz,
                delta_z: dz,
            }
        })
        .collect();

    let passed = tied_corr >= 0.45;
    let mut diagnostics = vec![format!(
        "Wavelet ({}, peak {:.1} Hz): r improved {:.3} -> {:.3} (bulk {:+.1} {}, phase {:+.0}°) -> {:.3} (stretch <= {:.1}%)",
        params.wavelet_mode.as_str(),
        wavelet_peak_hz,
        initial_corr,
        bulk_phase_corr,
        optimal_bulk_shift_z,
        z_unit,
        best_phase_deg,
        tied_corr,
        max_local_stretch_pct,
    )];
    if best_phase_deg.abs() > 135.0 {
        diagnostics.push(format!(
            "Strong phase rotation ({best_phase_deg:+.0}°) indicates polarity inversion relative to well reflectivity"
        ));
    }
    if !passed {
        diagnostics.push(format!(
            "Final synthetic tie r={tied_corr:.2} < 0.45 — check sonic/density editing or checkshot table"
        ));
    }

    WellTieStudioReport {
        well_name: well.name.clone(),
        wavelet_mode: params.wavelet_mode.as_str().to_string(),
        wavelet_peak_hz,
        wavelet_half_len: hw,
        wavelet_samples: wavelet,
        z_lo,
        z_hi,
        z_unit,
        z_values_valid: z_vals_seg,
        ai_curve: ai_seg,
        rc_curve: rc_seg,
        seismic_trace: seis_seg,
        initial_synthetic: initial_synth,
        bulk_phase_synthetic: bulk_phase_synth,
        tied_synthetic: tied_synth,
        initial_corr,
        bulk_phase_corr,
        tied_corr,
        optimal_bulk_shift_samples: bulk_shift_samples,
        optimal_bulk_shift_z,
        optimal_phase_deg: best_phase_deg,
        max_local_stretch_pct,
        total_shift_z,
        lag_corr_curve,
        calibrated_markers,
        applied_calibration: params.apply_calibration,
        passed,
        diagnostics,
    }
}

/// Apply the calibrated smooth time/depth shift `report.total_shift_z` to a clone of `well`,
/// updating `z_values`, `trajectory[*][2]`, and `markers[*].z_value` cleanly.
pub fn apply_well_tie_calibration(
    well: &WellBore,
    report: &WellTieStudioReport,
    survey: &SurvInfo,
) -> WellBore {
    let mut out = well.clone();
    if report.total_shift_z.is_empty() {
        return out;
    }
    let seg_len = report.total_shift_z.len();
    let step = survey.z.step.max(1e-6);
    let shift_at = |zv: f32| -> f32 {
        let z_idx_f = (zv - survey.z.start) / step;
        let rel = (z_idx_f - report.z_lo as f32).clamp(0.0, (seg_len - 1) as f32);
        sample_linear(&report.total_shift_z, rel)
    };
    for zv in &mut out.z_values {
        *zv += shift_at(*zv);
    }
    for pt in &mut out.trajectory {
        let zv = survey.z.start + pt[2] * step;
        let dz = shift_at(zv);
        pt[2] = (pt[2] + dz / step).clamp(0.0, survey.n_z().saturating_sub(1) as f32);
    }
    for m in &mut out.markers {
        m.z_value += shift_at(m.z_value);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZRange};
    use crate::well::generate_synthetic_well;

    #[test]
    fn well_tie_studio_recovers_known_bulk_shift_and_phase_rotation() {
        let survey = SurvInfo {
            name: "WellTieTest".into(),
            inline: RangeStep::new(100, 115, 1),
            crossline: RangeStep::new(200, 215, 1),
            z: ZRange::new(0.0, 4.0, 160),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let well = generate_synthetic_well(&survey);
        // Compute ground-truth RC from well DT & RHOB
        let n_z = survey.n_z();
        let dt = &well.logs.iter().find(|l| l.name == "DT").unwrap().values;
        let rhob = &well.logs.iter().find(|l| l.name == "RHOB").unwrap().values;
        let ai: Vec<f32> = (0..n_z).map(|z| (304_800.0 / dt[z]) * rhob[z]).collect();
        let mut rc = vec![0.0f32; n_z];
        for z in 1..n_z {
            rc[z] = (ai[z] - ai[z - 1]) / (ai[z] + ai[z - 1]);
        }
        let w = build_ricker_wavelet(28.0, 0.004, 24);
        let true_synth = convolve_centered(&rc, &w, 24);
        let h_true = hilbert_quadrature(&true_synth);
        // Rotate true seismic by +60 deg AND shift DOWN by +4 samples (+16 ms)
        let rotated = phase_rotate_trace(&true_synth, &h_true, 60.0);
        let mut brick = VolumeBrick::zeros(16, 16, n_z);
        for il in 0..16 {
            for xl in 0..16 {
                for z in 4..n_z {
                    brick.set(il, xl, z, rotated[z - 4]);
                }
            }
        }

        let params = WellTieStudioParams {
            wavelet_mode: WaveletExtractionMode::Statistical,
            optimize_phase: true,
            enable_stretch_squeeze: true,
            ..Default::default()
        };
        let rep = run_well_tie_studio(&well, &brick, 0, 0, &survey, &params);
        assert!(
            rep.tied_corr > 0.92,
            "Expected high tied correlation > 0.92, got {:.3} (init {:.3})",
            rep.tied_corr,
            rep.initial_corr
        );
        assert!(
            (rep.optimal_bulk_shift_samples - 4.0).abs() <= 0.75,
            "Expected bulk shift ~+4.0 samples, got {:.2}",
            rep.optimal_bulk_shift_samples
        );
        assert!(
            (rep.optimal_phase_deg - 60.0).abs() <= 10.0,
            "Expected phase ~+60°, got {:.1}°",
            rep.optimal_phase_deg
        );
        assert!(rep.passed);

        let cal_well = apply_well_tie_calibration(&well, &rep, &survey);
        assert!(
            (cal_well.markers[2].z_value - (well.markers[2].z_value + 16.0)).abs() <= 4.0,
            "Expected marker shifted by ~+16 ms"
        );
    }
}
