use std::f32::consts::PI;
use std::sync::Arc;

use rayon::prelude::*;
use rustfft::num_complex::Complex;
use seis_core::{ColormapPreset, SurvInfo};
use seis_io::VolumeRole;
use seis_ops::{
    BrickKernel, BrickView, BrickViewMut, DisplayHints, ExecutionHint, JobClass, KernelCtx,
    KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId, OperatorRegistry,
    ParamMap, ParamSpec, PortSpec, SafetyTier, TilePattern,
};

use crate::backend::cached_fft_pair;

// =================================================================================================
// Shared FFT / Analytic-Signal Trace Primitives (zero-allocation per-trace workspace helpers)
// =================================================================================================

fn next_pow2(n: usize) -> usize {
    n.max(2).next_power_of_two()
}

/// Compute the Hilbert quadrature trace `H[x]` for a 1D trace using a pre-planned forward/inverse FFT.
fn compute_hilbert_1d(
    trace: &[f32],
    fft_fwd: &Arc<dyn rustfft::Fft<f32>>,
    fft_inv: &Arc<dyn rustfft::Fft<f32>>,
    buf: &mut [Complex<f32>],
    out_imag: &mut [f32],
) {
    let n = trace.len();
    let nfft = buf.len();
    for (i, &v) in trace.iter().enumerate() {
        buf[i] = Complex::new(if v.is_finite() { v } else { 0.0 }, 0.0);
    }
    for slot in &mut buf[n..nfft] {
        *slot = Complex::new(0.0, 0.0);
    }
    fft_fwd.process(buf);
    let half = nfft / 2;
    // Analytic signal spectrum: keep DC & Nyquist at 1x, positive freqs at 2x, negative freqs at 0x.
    for slot in &mut buf[1..half] {
        *slot *= 2.0;
    }
    for slot in &mut buf[(half + 1)..nfft] {
        *slot = Complex::new(0.0, 0.0);
    }
    fft_inv.process(buf);
    let inv = 1.0 / (nfft as f32);
    for i in 0..n {
        let im = buf[i].im * inv;
        out_imag[i] = if im.is_finite() { im } else { 0.0 };
    }
}

/// Smooth cosine taper weight in `[0, 1]` for frequency `f` over passband `[low_hz, high_hz]`.
fn cosine_band_weight(f: f32, low_hz: f32, high_hz: f32) -> f32 {
    let lo_taper = (low_hz * 0.25).clamp(1.5, 6.0);
    let hi_taper = ((high_hz - low_hz) * 0.15).clamp(2.0, 10.0);
    let w_lo = if f <= (low_hz - lo_taper).max(0.0) {
        0.0
    } else if f < low_hz {
        let t = (f - (low_hz - lo_taper).max(0.0)) / (low_hz - (low_hz - lo_taper).max(0.0)).max(1e-5);
        0.5 * (1.0 - (PI * t).cos())
    } else {
        1.0
    };
    let w_hi = if f >= high_hz + hi_taper {
        0.0
    } else if f > high_hz {
        let t = (f - high_hz) / hi_taper.max(1e-5);
        0.5 * (1.0 + (PI * t).cos())
    } else {
        1.0
    };
    (w_lo * w_hi).clamp(0.0, 1.0)
}

fn trace_desc(
    id: &str,
    name: &str,
    category: OperatorCategory,
    description: &str,
    outputs: Vec<PortSpec>,
    params: Vec<ParamSpec>,
    aliases: &[&str],
) -> OperatorDescriptor {
    let display = outputs
        .first()
        .map(|o| DisplayHints {
            colormap: o.default_colormap.unwrap_or(ColormapPreset::Viridis),
            symmetric: o.symmetric.unwrap_or(false),
            role: o.default_role.unwrap_or(VolumeRole::Attribute),
            accent_hex: None,
        })
        .unwrap_or_default();
    OperatorDescriptor {
        id: OperatorId::new(id),
        version: 1,
        name: name.to_string(),
        category,
        description: description.to_string(),
        safety_tier: SafetyTier::InterpretationEdit,
        job_class: JobClass::ComputeHeavy,
        inputs: vec![PortSpec::volume("seismic", "Seismic")],
        outputs,
        params,
        execution: ExecutionHint::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        },
        display,
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        doc: None,
    }
}

// =================================================================================================
// 1. Cosine of Instantaneous Phase (`seis.attrib.cosine_phase`)
// =================================================================================================

pub struct CosinePhaseKernel {
    descriptor: OperatorDescriptor,
}

impl CosinePhaseKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.cosine_phase",
                "Cosine of Instantaneous Phase",
                OperatorCategory::FrequencyWaveform,
                "Amplitude-independent reflector continuity cos(φ(t)) ∈ [-1, 1] without ±180° phase-wrap jumps.",
                vec![PortSpec::volume_styled(
                    "cosine_phase",
                    "CosPhase",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicRwb,
                    true,
                )],
                vec![],
                &["cosine_phase", "cos_phase"],
            ),
        }
    }
}

impl Default for CosinePhaseKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for CosinePhaseKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for CosinePhaseKernel {
    type Prepared = ();

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, _params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        Ok(())
    }

    fn eval_tile(
        &self,
        _prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let (n_il, n_xl, n_z) = (inp.layout.n_il, inp.layout.n_xl, inp.layout.n_z);
        let n_traces = n_il * n_xl;
        let nfft = next_pow2(n_z);
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);

        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::new(0.0f32, 0.0); nfft], vec![0.0f32; n_z]),
                |(buf, imag), (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    compute_hilbert_1d(in_tr, &fft_fwd, &fft_inv, buf, imag);
                    for z in 0..n_z {
                        let re = in_tr[z];
                        let env = re.hypot(imag[z]);
                        out_tr[z] = if env > 1e-12 {
                            (re / env).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                    }
                    Ok(())
                },
            )?;
        let _ = n_traces;
        Ok(())
    }
}

// =================================================================================================
// 2. TecVA / Pseudo-Relief (`seis.attrib.pseudo_relief`)
// =================================================================================================

pub struct PseudoReliefKernel {
    descriptor: OperatorDescriptor,
}

impl PseudoReliefKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.pseudo_relief",
                "TecVA / Pseudo-Relief",
                OperatorCategory::AmplitudeEnergy,
                "Bulhões & Amorim Amplitude Volume Technique (−90° phase-rotated RMS energy) creating outcrop-like structural relief.",
                vec![PortSpec::volume_styled(
                    "pseudo_relief",
                    "TecVA",
                    VolumeRole::Attribute,
                    ColormapPreset::Grayscale,
                    true,
                )],
                vec![ParamSpec::int("half_window", "RMS Half Window", 6, 1, 64).with_unit("samples")],
                &["tecva", "pseudo_relief"],
            ),
        }
    }
}

impl Default for PseudoReliefKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for PseudoReliefKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for PseudoReliefKernel {
    type Prepared = usize;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok(p.get_usize("half_window", 6).clamp(1, 64))
    }

    fn eval_tile(
        &self,
        hw: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let nfft = next_pow2(n_z);
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);
        let w = *hw;
        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![0.0f64; n_z + 1],
                        vec![0.0f32; n_z],
                        vec![Complex::new(0.0f32, 0.0); nfft],
                        vec![0.0f32; n_z],
                    )
                },
                |(prefix, rms, buf, imag), (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    prefix[0] = 0.0;
                    for z in 0..n_z {
                        let v = if in_tr[z].is_finite() { in_tr[z] as f64 } else { 0.0 };
                        prefix[z + 1] = prefix[z] + v * v;
                    }
                    let mut mean = 0.0f64;
                    for z in 0..n_z {
                        let lo = z.saturating_sub(w);
                        let hi = (z + w + 1).min(n_z);
                        let r = ((prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64).sqrt() as f32;
                        rms[z] = r;
                        mean += r as f64;
                    }
                    let mean_f = (mean / n_z.max(1) as f64) as f32;
                    for r in rms.iter_mut() {
                        *r -= mean_f;
                    }
                    compute_hilbert_1d(rms, &fft_fwd, &fft_inv, buf, imag);
                    // −90° phase shift of detrended RMS energy = −H[rms_detrended]
                    for z in 0..n_z {
                        out_tr[z] = -imag[z];
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

// =================================================================================================
// 3. Constant Phase Rotation (`seis.attrib.phase_rotate`)
// =================================================================================================

pub struct PhaseRotateKernel {
    descriptor: OperatorDescriptor,
}

impl PhaseRotateKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.phase_rotate",
                "Constant Phase Rotation",
                OperatorCategory::FrequencyWaveform,
                "Rotates seismic wavelet phase by θ degrees (e.g. −90° Zeng & Backus lithology/layer view).",
                vec![PortSpec::volume_styled(
                    "phase_rotated",
                    "PhaseRot",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                vec![ParamSpec::float("angle_deg", "Phase Angle", -90.0, -180.0, 180.0).with_unit("deg")],
                &["phase_rotate", "phase_shift"],
            ),
        }
    }
}

impl Default for PhaseRotateKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for PhaseRotateKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for PhaseRotateKernel {
    type Prepared = (f32, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let rad = p.get_f32("angle_deg", -90.0).to_radians();
        Ok((rad.cos(), rad.sin()))
    }

    fn eval_tile(
        &self,
        &(cos_t, sin_t): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let nfft = next_pow2(n_z);
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);
        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::new(0.0f32, 0.0); nfft], vec![0.0f32; n_z]),
                |(buf, imag), (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    compute_hilbert_1d(in_tr, &fft_fwd, &fft_inv, buf, imag);
                    for z in 0..n_z {
                        let x = if in_tr[z].is_finite() { in_tr[z] } else { 0.0 };
                        out_tr[z] = x * cos_t - imag[z] * sin_t;
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

// =================================================================================================
// 4. Envelope-Weighted Instantaneous Frequency & Bandwidth (`seis.attrib.weighted_freq_bw`)
// =================================================================================================

pub struct WeightedFreqBandwidthKernel {
    descriptor: OperatorDescriptor,
}

impl WeightedFreqBandwidthKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.weighted_freq_bw",
                "Envelope-Weighted Freq & Bandwidth",
                OperatorCategory::FrequencyWaveform,
                "Barnes (1993) envelope-squared weighted instantaneous frequency and bandwidth suppressing low-amplitude spikes.",
                vec![
                    PortSpec::volume_styled(
                        "weighted_freq_hz",
                        "WeightedFreq",
                        VolumeRole::Attribute,
                        ColormapPreset::Turbo,
                        false,
                    ),
                    PortSpec::volume_styled(
                        "inst_bandwidth_hz",
                        "InstBandwidth",
                        VolumeRole::Attribute,
                        ColormapPreset::Viridis,
                        false,
                    ),
                ],
                vec![ParamSpec::int("half_window", "Smoothing Half Window", 4, 1, 32).with_unit("samples")],
                &["weighted_freq", "weighted_freq_bw", "inst_bandwidth"],
            ),
        }
    }
}

impl Default for WeightedFreqBandwidthKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for WeightedFreqBandwidthKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

fn trace_inst_freq_and_env(
    in_tr: &[f32],
    imag: &[f32],
    dt_sec: f32,
    nyq: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_z = in_tr.len();
    let mut env = vec![0.0f32; n_z];
    let mut freq = vec![0.0f32; n_z];
    let mut bw = vec![0.0f32; n_z];
    for z in 0..n_z {
        env[z] = in_tr[z].hypot(imag[z]);
    }
    let scale = 1.0 / (2.0 * PI * dt_sec.max(1e-5));
    for z in 0..n_z {
        let zm = z.saturating_sub(1);
        let zp = (z + 1).min(n_z.saturating_sub(1));
        let denom_step = (zp - zm).max(1) as f32;
        let dx = (in_tr[zp] - in_tr[zm]) / denom_step;
        let dh = (imag[zp] - imag[zm]) / denom_step;
        let e2 = env[z] * env[z];
        let f = if e2 > 1e-12 {
            ((in_tr[z] * dh - dx * imag[z]) / e2) * scale
        } else {
            0.0
        };
        freq[z] = f.clamp(0.0, nyq);
        let de = (env[zp] - env[zm]).abs() / denom_step;
        let b = if env[z] > 1e-10 {
            (de / env[z]) * scale
        } else {
            0.0
        };
        bw[z] = b.clamp(0.0, nyq);
    }
    (env, freq, bw)
}

impl BrickKernel for WeightedFreqBandwidthKernel {
    type Prepared = (usize, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let hw = p.get_usize("half_window", 4).clamp(1, 32);
        let dt_ms = survey.z.step.max(0.5);
        Ok((hw, dt_ms * 0.001))
    }

    fn eval_tile(
        &self,
        &(hw, dt_sec): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let nyq = 0.5 / dt_sec.max(1e-5);
        let nfft = next_pow2(n_z);
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);

        let src = inp.data;
        let cancel = ctx.cancel;
        let (out0, rest) = outputs.split_at_mut(1);
        let out1 = &mut rest[0];

        out0[0]
            .data
            .par_chunks_mut(n_z)
            .zip(out1.data.par_chunks_mut(n_z))
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::new(0.0f32, 0.0); nfft], vec![0.0f32; n_z]),
                |(buf, imag), (ti, (wf, wbw))| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    compute_hilbert_1d(in_tr, &fft_fwd, &fft_inv, buf, imag);
                    let (env, freq, bw) = trace_inst_freq_and_env(in_tr, imag, dt_sec, nyq);
                    for z in 0..n_z {
                        let lo = z.saturating_sub(hw);
                        let hi = (z + hw + 1).min(n_z);
                        let mut sum_w = 0.0f64;
                        let mut sum_f = 0.0f64;
                        let mut sum_b = 0.0f64;
                        for k in lo..hi {
                            let w2 = (env[k] as f64) * (env[k] as f64);
                            sum_w += w2;
                            sum_f += w2 * (freq[k] as f64);
                            sum_b += w2 * (bw[k] as f64);
                        }
                        if sum_w > 1e-18 {
                            wf[z] = (sum_f / sum_w) as f32;
                            wbw[z] = (sum_b / sum_w) as f32;
                        } else {
                            wf[z] = 0.0;
                            wbw[z] = 0.0;
                        }
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

// =================================================================================================
// 5. Thin-Bed Indicator (`seis.attrib.thin_bed_indicator`)
// =================================================================================================

pub struct ThinBedIndicatorKernel {
    descriptor: OperatorDescriptor,
}

impl ThinBedIndicatorKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.thin_bed_indicator",
                "Thin-Bed Indicator",
                OperatorCategory::FrequencyWaveform,
                "Taner thin-bed tuning indicator (f_inst − f_weighted) flagging sub-resolution interference and pinch-outs.",
                vec![PortSpec::volume_styled(
                    "thin_bed",
                    "ThinBed",
                    VolumeRole::Attribute,
                    ColormapPreset::SeismicRwb,
                    true,
                )],
                vec![ParamSpec::int("half_window", "Weight Window", 4, 1, 32).with_unit("samples")],
                &["thin_bed", "thin_bed_indicator"],
            ),
        }
    }
}

impl Default for ThinBedIndicatorKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for ThinBedIndicatorKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for ThinBedIndicatorKernel {
    type Prepared = (usize, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let hw = p.get_usize("half_window", 4).clamp(1, 32);
        Ok((hw, survey.z.step.max(0.5) * 0.001))
    }

    fn eval_tile(
        &self,
        &(hw, dt_sec): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let nyq = 0.5 / dt_sec.max(1e-5);
        let nfft = next_pow2(n_z);
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);
        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || (vec![Complex::new(0.0f32, 0.0); nfft], vec![0.0f32; n_z]),
                |(buf, imag), (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    compute_hilbert_1d(in_tr, &fft_fwd, &fft_inv, buf, imag);
                    let (env, freq, _) = trace_inst_freq_and_env(in_tr, imag, dt_sec, nyq);
                    for z in 0..n_z {
                        let lo = z.saturating_sub(hw);
                        let hi = (z + hw + 1).min(n_z);
                        let mut sum_w = 0.0f64;
                        let mut sum_f = 0.0f64;
                        for k in lo..hi {
                            let w2 = (env[k] as f64) * (env[k] as f64);
                            sum_w += w2;
                            sum_f += w2 * (freq[k] as f64);
                        }
                        let fw = if sum_w > 1e-18 {
                            (sum_f / sum_w) as f32
                        } else {
                            freq[z]
                        };
                        out_tr[z] = (freq[z] - fw).clamp(-nyq, nyq);
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

// =================================================================================================
// 6. Trace Automatic Gain Control (`seis.attrib.agc`)
// =================================================================================================

pub struct TraceAgcKernel {
    descriptor: OperatorDescriptor,
}

impl TraceAgcKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.agc",
                "Trace AGC (Automatic Gain Control)",
                OperatorCategory::Conditioning,
                "Sliding-window RMS trace equalization restoring deep attenuated reflectors while preserving polarity.",
                vec![PortSpec::volume_styled(
                    "agc",
                    "AGC",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                vec![
                    ParamSpec::int("half_window", "AGC Half Window", 25, 3, 256).with_unit("samples"),
                    ParamSpec::float("target_rms", "Target RMS", 1.0, 0.1, 10.0),
                ],
                &["agc", "trace_agc"],
            ),
        }
    }
}

impl Default for TraceAgcKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for TraceAgcKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for TraceAgcKernel {
    type Prepared = (usize, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        Ok((
            p.get_usize("half_window", 25).clamp(3, 256),
            p.get_f32("target_rms", 1.0).clamp(0.1, 10.0),
        ))
    }

    fn eval_tile(
        &self,
        &(hw, target_rms): &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || vec![0.0f64; n_z + 1],
                |prefix, (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 128 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    prefix[0] = 0.0;
                    for z in 0..n_z {
                        let v = if in_tr[z].is_finite() { in_tr[z] as f64 } else { 0.0 };
                        prefix[z + 1] = prefix[z] + v * v;
                    }
                    let global_rms = (prefix[n_z] / n_z.max(1) as f64).sqrt();
                    let floor = 0.02 * global_rms + 1e-12;
                    for z in 0..n_z {
                        let lo = z.saturating_sub(hw);
                        let hi = (z + hw + 1).min(n_z);
                        let local_rms = ((prefix[hi] - prefix[lo]) / (hi - lo).max(1) as f64).sqrt();
                        let gain = (target_rms as f64) / (local_rms + floor);
                        let v = if in_tr[z].is_finite() { in_tr[z] as f64 } else { 0.0 };
                        out_tr[z] = (v * gain) as f32;
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

// =================================================================================================
// 7. Spectral Whitening / Spectral Blueing (`seis.attrib.spectral_whitening`)
// =================================================================================================

pub struct SpectralWhiteningKernel {
    descriptor: OperatorDescriptor,
}

impl SpectralWhiteningKernel {
    pub fn new() -> Self {
        Self {
            descriptor: trace_desc(
                "seis.attrib.spectral_whitening",
                "Spectral Whitening / Blueing",
                OperatorCategory::Conditioning,
                "Balances weak high frequencies within the usable band (β=0 whitening, β>0 spectral blueing) to sharpen thin beds.",
                vec![PortSpec::volume_styled(
                    "whitened",
                    "SpecWhiten",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                vec![
                    ParamSpec::float("low_hz", "Low Cut", 8.0, 1.0, 100.0).with_unit("Hz"),
                    ParamSpec::float("high_hz", "High Cut", 65.0, 8.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("blueing_exp", "Blueing Slope β", 0.0, 0.0, 0.6),
                    ParamSpec::float("prewhite_pct", "Stabilization %", 5.0, 0.5, 50.0)
                        .with_unit("%")
                        .advanced(),
                ],
                &["spectral_whitening", "spectral_blueing", "whiten"],
            ),
        }
    }
}

impl Default for SpectralWhiteningKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for SpectralWhiteningKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

pub struct WhiteningPrepared {
    low_hz: f32,
    high_hz: f32,
    blueing_exp: f32,
    prewhite_frac: f32,
    dt_sec: f32,
}

impl BrickKernel for SpectralWhiteningKernel {
    type Prepared = WhiteningPrepared;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let p = params.resolve_against(&self.descriptor.params)?;
        let low_hz = p.get_f32("low_hz", 8.0);
        let high_hz = p.get_f32("high_hz", 65.0).max(low_hz + 4.0);
        Ok(WhiteningPrepared {
            low_hz,
            high_hz,
            blueing_exp: p.get_f32("blueing_exp", 0.0).clamp(0.0, 0.6),
            prewhite_frac: (p.get_f32("prewhite_pct", 5.0) * 0.01).clamp(0.005, 0.5),
            dt_sec: survey.z.step.max(0.5) * 0.001,
        })
    }

    fn eval_tile(
        &self,
        prep: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let inp = inputs[0];
        let n_z = inp.layout.n_z;
        let nfft = next_pow2(n_z);
        let df = 1.0 / ((nfft as f32) * prep.dt_sec.max(1e-5));
        let half = nfft / 2;
        let (fft_fwd, fft_inv) = cached_fft_pair(nfft);
        let src = inp.data;
        let dst = &mut outputs[0].data;
        let cancel = ctx.cancel;

        let f_ref = ((prep.low_hz + prep.high_hz) * 0.5).max(1.0);
        // Precompute static band * blueing frequency curve once for the entire tile.
        let band_blue: Vec<f32> = (0..=half)
            .map(|k| {
                let f = (k as f32) * df;
                let band = cosine_band_weight(f, prep.low_hz, prep.high_hz);
                let blue = if prep.blueing_exp > 0.0 && f > 0.0 {
                    (f / f_ref).powf(prep.blueing_exp)
                } else {
                    1.0
                };
                band * blue
            })
            .collect();

        dst.par_chunks_mut(n_z)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![Complex::new(0.0f32, 0.0); nfft],
                        vec![0.0f32; half + 1],
                        vec![0.0f32; half + 1],
                    )
                },
                |(buf, mag, smooth), (ti, out_tr)| -> Result<(), OpError> {
                    if ti % 64 == 0 && cancel.is_cancelled() {
                        return Err(OpError::Cancelled);
                    }
                    let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                    let mut in_e = 0.0f64;
                    for z in 0..n_z {
                        let v = if in_tr[z].is_finite() { in_tr[z] } else { 0.0 };
                        in_e += (v as f64) * (v as f64);
                        buf[z] = Complex::new(v, 0.0);
                    }
                    buf[n_z..nfft].fill(Complex::new(0.0, 0.0));
                    let in_rms = (in_e / n_z.max(1) as f64).sqrt();
                    if in_rms < 1e-12 {
                        out_tr.fill(0.0);
                        return Ok(());
                    }
                    fft_fwd.process(buf);

                    let mut max_mag = 0.0f32;
                    for k in 0..=half {
                        let m = buf[k].norm();
                        mag[k] = m;
                        if m > max_mag {
                            max_mag = m;
                        }
                    }
                    let stab = max_mag * prep.prewhite_frac + 1e-12;
                    for k in 0..=half {
                        let lo = k.saturating_sub(2);
                        let hi = (k + 3).min(half + 1);
                        let sum: f32 = mag[lo..hi].iter().sum();
                        smooth[k] = sum / ((hi - lo) as f32);
                    }

                    for k in 0..=half {
                        let gain = band_blue[k] / (smooth[k] + stab);
                        buf[k] *= gain;
                        if k > 0 && k < half {
                            buf[nfft - k] *= gain;
                        }
                    }
                    fft_inv.process(buf);
                    let inv = 1.0 / (nfft as f32);
                    let mut out_e = 0.0f64;
                    for z in 0..n_z {
                        let v = buf[z].re * inv;
                        out_tr[z] = if v.is_finite() { v } else { 0.0 };
                        out_e += (out_tr[z] as f64) * (out_tr[z] as f64);
                    }
                    let out_rms = (out_e / n_z.max(1) as f64).sqrt();
                    if out_rms > 1e-12 {
                        let norm = (in_rms / out_rms) as f32;
                        for v in out_tr.iter_mut() {
                            *v *= norm;
                        }
                    }
                    Ok(())
                },
            )?;
        Ok(())
    }
}

/// Register all 7 Phase-1 trace/frequency/conditioning [`BrickKernel`]s.
pub fn register_phase1_trace_kernels(registry: &OperatorRegistry) {
    registry.register_brick_kernel(Arc::new(CosinePhaseKernel::new()));
    registry.register_brick_kernel(Arc::new(PseudoReliefKernel::new()));
    registry.register_brick_kernel(Arc::new(PhaseRotateKernel::new()));
    registry.register_brick_kernel(Arc::new(WeightedFreqBandwidthKernel::new()));
    registry.register_brick_kernel(Arc::new(ThinBedIndicatorKernel::new()));
    registry.register_brick_kernel(Arc::new(TraceAgcKernel::new()));
    registry.register_brick_kernel(Arc::new(SpectralWhiteningKernel::new()));
}
