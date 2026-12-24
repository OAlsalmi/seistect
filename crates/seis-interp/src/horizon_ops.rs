use std::collections::HashMap;

use seis_core::{ColorMapper, SliceAxis, SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::horizon::Horizon3D;

/// Attribute operator to extract along a 3D interpreted horizon surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HorizonAttrMode {
    /// Trilinearly-interpolated instantaneous seismic amplitude directly on the surface.
    Amplitude,
    /// Root-Mean-Square amplitude in `[z - half_window, z + half_window]` around the surface.
    RmsWindow { half_window: usize },
    /// Peak absolute amplitude in `[z - half_window, z + half_window]` around the surface.
    MaxAbsWindow { half_window: usize },
    /// Mean positive-lobe amplitude (bright-spot indicator) in `[z - half_window, z + half_window]`.
    MeanPositive { half_window: usize },
    /// Strongest positive peak sample in `[z - half_window, z + half_window]` (polarity-preserving).
    MaxPositive { half_window: usize },
    /// Most negative trough sample in `[z - half_window, z + half_window]` (polarity-preserving).
    MinNegative { half_window: usize },
    /// Signed average amplitude over `[z - half_window, z + half_window]` scaled by sample interval
    /// (preserves polarity sign; distinct from RMS energy).
    ReflectionIntensity { half_window: usize, dt_ms_x10: u16 },
}

impl HorizonAttrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Amplitude => "Amplitude",
            Self::RmsWindow { .. } => "RMS Window",
            Self::MaxAbsWindow { .. } => "Max |Amp|",
            Self::MeanPositive { .. } => "Mean Pos",
            Self::MaxPositive { .. } => "Max Positive",
            Self::MinNegative { .. } => "Min Negative",
            Self::ReflectionIntensity { .. } => "Reflection Intensity",
        }
    }
}

/// 2D map grid `(n_il x n_xl)` extracted onto a horizon, isopach, or RGT stratal surface.
/// Unpicked or undefined cells store `f32::NAN`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonAttributeMap {
    pub name: String,
    pub unit: String,
    pub n_il: usize,
    pub n_xl: usize,
    pub values: Vec<f32>,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub valid_count: usize,
    pub symmetric: bool,
}

impl HorizonAttributeMap {
    pub fn from_grid(
        name: impl Into<String>,
        unit: impl Into<String>,
        n_il: usize,
        n_xl: usize,
        values: Vec<f32>,
        symmetric: bool,
    ) -> Self {
        assert_eq!(values.len(), n_il * n_xl);
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut valid_count = 0usize;
        for &v in &values {
            if v.is_finite() {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
                sum += v as f64;
                valid_count += 1;
            }
        }
        if valid_count == 0 {
            min = 0.0;
            max = 1.0;
        }
        let mean = if valid_count > 0 {
            (sum / valid_count as f64) as f32
        } else {
            0.0
        };
        Self {
            name: name.into(),
            unit: unit.into(),
            n_il,
            n_xl,
            values,
            min,
            max,
            mean,
            valid_count,
            symmetric,
        }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> Option<f32> {
        let v = self.values[il * self.n_xl + xl];
        v.is_finite().then_some(v)
    }
}

/// 2D Chronostratigraphic Wheeler Diagram (`width` traces x `n_geo_time` geologic time bins).
/// Bins where no seismic sample maps (erosion / non-deposition hiatus) are stored as `f32::NAN`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WheelerSection {
    pub axis: SliceAxis,
    pub slice_idx: usize,
    pub width: usize,
    pub n_geo_time: usize,
    pub rgt_min: f32,
    pub rgt_max: f32,
    /// Row-major `[geo_time * width + x]`: amplitude in geologic time (`NaN` = hiatus).
    pub values: Vec<f32>,
    /// Fraction of grid cells occupied by hiatus / non-deposition gaps `[0, 1]`.
    pub hiatus_fraction: f32,
}

#[inline]
fn sample_trace_linear(trace: &[f32], zf: f32) -> f32 {
    if trace.is_empty() {
        return 0.0;
    }
    let zc = zf.clamp(0.0, (trace.len() - 1) as f32);
    let z0 = zc.floor() as usize;
    let z1 = (z0 + 1).min(trace.len() - 1);
    let f = zc - z0 as f32;
    trace[z0] * (1.0 - f) + trace[z1] * f
}

/// Extract a seismic attribute along an interpreted 3D horizon surface.
pub fn extract_horizon_attribute(
    brick: &VolumeBrick,
    horizon: &Horizon3D,
    mode: HorizonAttrMode,
) -> HorizonAttributeMap {
    let n_il = horizon.n_il.min(brick.layout.n_il);
    let n_xl = horizon.n_xl.min(brick.layout.n_xl);
    let n_z = brick.layout.n_z;
    let mut vals = vec![f32::NAN; n_il * n_xl];

    for il in 0..n_il {
        for xl in 0..n_xl {
            let Some(zf) = horizon.get(il, xl) else {
                continue;
            };
            let trc = brick.trace(il, xl);
            let out = match mode {
                HorizonAttrMode::Amplitude => sample_trace_linear(trc, zf),
                HorizonAttrMode::RmsWindow { half_window } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    let mut ss = 0.0f64;
                    let cnt = (hi - lo + 1).max(1);
                    for &s in &trc[lo..=hi] {
                        ss += (s as f64) * (s as f64);
                    }
                    (ss / cnt as f64).sqrt() as f32
                }
                HorizonAttrMode::MaxAbsWindow { half_window } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    trc[lo..=hi]
                        .iter()
                        .fold(0.0f32, |acc, &s| acc.max(s.abs()))
                }
                HorizonAttrMode::MeanPositive { half_window } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    let mut sum = 0.0f32;
                    let cnt = (hi - lo + 1).max(1) as f32;
                    for &s in &trc[lo..=hi] {
                        if s > 0.0 {
                            sum += s;
                        }
                    }
                    sum / cnt
                }
                HorizonAttrMode::MaxPositive { half_window } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    trc[lo..=hi]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max)
                }
                HorizonAttrMode::MinNegative { half_window } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    trc[lo..=hi].iter().copied().fold(f32::INFINITY, f32::min)
                }
                HorizonAttrMode::ReflectionIntensity {
                    half_window,
                    dt_ms_x10,
                } => {
                    let zc = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                    let lo = zc.saturating_sub(half_window);
                    let hi = (zc + half_window).min(n_z - 1);
                    let sum: f32 = trc[lo..=hi].iter().sum();
                    let cnt = (hi - lo + 1).max(1) as f32;
                    let dt = (dt_ms_x10 as f32 * 0.1).max(0.1);
                    (sum / cnt) * dt
                }
            };
            vals[il * n_xl + xl] = out;
        }
    }

    HorizonAttributeMap::from_grid(
        format!("{} · {}", horizon.name, mode.label()),
        "amp",
        n_il,
        n_xl,
        vals,
        matches!(
            mode,
            HorizonAttrMode::Amplitude
                | HorizonAttrMode::MaxPositive { .. }
                | HorizonAttrMode::MinNegative { .. }
                | HorizonAttrMode::ReflectionIntensity { .. }
        ),
    )
}

/// Compute vertical isopach / isochore thickness map `lower - upper` in physical survey Z units.
pub fn compute_isopach(
    upper: &Horizon3D,
    lower: &Horizon3D,
    survey: &SurvInfo,
) -> (HorizonAttributeMap, usize) {
    let n_il = upper.n_il.min(lower.n_il);
    let n_xl = upper.n_xl.min(lower.n_xl);
    let mut vals = vec![f32::NAN; n_il * n_xl];
    let mut crossings = 0usize;

    for il in 0..n_il {
        for xl in 0..n_xl {
            if let (Some(zu), Some(zl)) = (upper.get(il, xl), lower.get(il, xl)) {
                let dz = (zl - zu) * survey.z.step;
                if dz < 0.0 {
                    crossings += 1;
                }
                vals[il * n_xl + xl] = dz;
            }
        }
    }

    let map = HorizonAttributeMap::from_grid(
        format!("Isopach ({} - {})", lower.name, upper.name),
        survey.z_domain.unit_label(),
        n_il,
        n_xl,
        vals,
        false,
    );
    (map, crossings)
}

/// Extract an iso-chronostratigraphic stratal slice where `rgt(il, xl, z) == target_rgt`.
pub fn extract_rgt_stratal_slice(
    seismic: &VolumeBrick,
    rgt: &VolumeBrick,
    target_rgt: f32,
) -> HorizonAttributeMap {
    let n_il = seismic.layout.n_il.min(rgt.layout.n_il);
    let n_xl = seismic.layout.n_xl.min(rgt.layout.n_xl);
    let n_z = seismic.layout.n_z.min(rgt.layout.n_z);
    let mut vals = vec![f32::NAN; n_il * n_xl];

    for il in 0..n_il {
        for xl in 0..n_xl {
            let rtrc = rgt.trace(il, xl);
            let strc = seismic.trace(il, xl);
            for z in 0..n_z.saturating_sub(1) {
                let r0 = rtrc[z];
                let r1 = rtrc[z + 1];
                if (r0 <= target_rgt && target_rgt <= r1) || (r1 <= target_rgt && target_rgt <= r0)
                {
                    let denom = r1 - r0;
                    let f = if denom.abs() > 1e-6 {
                        ((target_rgt - r0) / denom).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    vals[il * n_xl + xl] = strc[z] * (1.0 - f) + strc[z + 1] * f;
                    break;
                }
            }
        }
    }

    HorizonAttributeMap::from_grid(
        format!("Stratal Slice (RGT={target_rgt:.1})"),
        "amp",
        n_il,
        n_xl,
        vals,
        true,
    )
}

/// Proportional stratal slice between two horizons (`alpha = 0.0` at upper, `1.0` at lower).
pub fn extract_proportional_stratal_slice(
    seismic: &VolumeBrick,
    upper: &Horizon3D,
    lower: &Horizon3D,
    alpha: f32,
) -> HorizonAttributeMap {
    let a = alpha.clamp(0.0, 1.0);
    let n_il = seismic.layout.n_il.min(upper.n_il).min(lower.n_il);
    let n_xl = seismic.layout.n_xl.min(upper.n_xl).min(lower.n_xl);
    let mut vals = vec![f32::NAN; n_il * n_xl];

    for il in 0..n_il {
        for xl in 0..n_xl {
            if let (Some(zu), Some(zl)) = (upper.get(il, xl), lower.get(il, xl)) {
                let zf = zu + a * (zl - zu);
                vals[il * n_xl + xl] = sample_trace_linear(seismic.trace(il, xl), zf);
            }
        }
    }

    HorizonAttributeMap::from_grid(
        format!("Proportional Stratal ({:.0}%)", a * 100.0),
        "amp",
        n_il,
        n_xl,
        vals,
        true,
    )
}

/// Derived Normalized Amplitude Extraction across multiple formation-relative levels
/// (`alphas` in `[0.0, 1.0]` between `upper` and `lower` horizons): extracts each level,
/// normalizes each level to unit RMS magnitude, and averages them to suppress single-slice
/// noise while reinforcing multi-level channel architecture.
pub fn compute_derived_normalized_amplitude(
    seismic: &VolumeBrick,
    upper: &Horizon3D,
    lower: &Horizon3D,
    alphas: &[f32],
) -> HorizonAttributeMap {
    let n_il = seismic.layout.n_il.min(upper.n_il).min(lower.n_il);
    let n_xl = seismic.layout.n_xl.min(upper.n_xl).min(lower.n_xl);
    let n = n_il * n_xl;
    if alphas.is_empty() {
        return HorizonAttributeMap::from_grid(
            "Derived Normalized Amplitude",
            "norm",
            n_il,
            n_xl,
            vec![f32::NAN; n],
            false,
        );
    }

    let mut sum_grid = vec![0.0f64; n];
    let mut cnt_grid = vec![0u32; n];

    for &alpha in alphas {
        let level = extract_proportional_stratal_slice(seismic, upper, lower, alpha);
        let mut ss = 0.0f64;
        let mut valid = 0usize;
        for &v in &level.values {
            if v.is_finite() {
                ss += (v as f64) * (v as f64);
                valid += 1;
            }
        }
        let rms = if valid > 0 {
            (ss / valid as f64).sqrt().max(1e-9)
        } else {
            1.0
        };
        for i in 0..n {
            let v = level.values[i];
            if v.is_finite() {
                sum_grid[i] += (v as f64).abs() / rms;
                cnt_grid[i] += 1;
            }
        }
    }

    let mut vals = vec![f32::NAN; n];
    for i in 0..n {
        if cnt_grid[i] > 0 {
            vals[i] = (sum_grid[i] / cnt_grid[i] as f64) as f32;
        }
    }

    HorizonAttributeMap::from_grid(
        format!("Derived Normalized Amp ({} levels)", alphas.len()),
        "norm",
        n_il,
        n_xl,
        vals,
        false,
    )
}

/// Frequency-safe 3-channel RGB map extracted along a horizon or proportional Top-Base
/// stratal surface from *unstretched* GSD/spectral volumes (preserves true seismic frequency
/// content and true X,Y spatial coordinates for well planning).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratalRgbProbe {
    pub label: String,
    pub freqs_hz: [f32; 3],
    pub n_il: usize,
    pub n_xl: usize,
    /// Red (low-frequency) channel values (`f32::NAN` where unpicked).
    pub r_grid: Vec<f32>,
    /// Green (mid-frequency) channel values (`f32::NAN` where unpicked).
    pub g_grid: Vec<f32>,
    /// Blue (high-frequency) channel values (`f32::NAN` where unpicked).
    pub b_grid: Vec<f32>,
    pub valid_count: usize,
    pub is_stratal: bool,
}

fn sample_window_rms(trace: &[f32], zf: f32, half_window: usize) -> f32 {
    if trace.is_empty() {
        return 0.0;
    }
    if half_window == 0 {
        return sample_trace_linear(trace, zf).abs();
    }
    let zc = zf.round().clamp(0.0, (trace.len() - 1) as f32) as usize;
    let lo = zc.saturating_sub(half_window);
    let hi = (zc + half_window).min(trace.len() - 1);
    let mut ss = 0.0f64;
    let cnt = (hi - lo + 1).max(1) as f64;
    for &v in &trace[lo..=hi] {
        ss += (v as f64) * (v as f64);
    }
    (ss / cnt).sqrt() as f32
}

/// Extract a frequency-safe RGB **Horizon Probe** from three unstretched spectral volumes
/// along an interpreted 3D horizon with a narrow vertical window `[z - half_window, z + half_window]`.
pub fn extract_horizon_rgb_probe(
    r_brick: &VolumeBrick,
    g_brick: &VolumeBrick,
    b_brick: &VolumeBrick,
    horizon: &Horizon3D,
    half_window: usize,
    freqs_hz: [f32; 3],
) -> StratalRgbProbe {
    let n_il = horizon
        .n_il
        .min(r_brick.layout.n_il)
        .min(g_brick.layout.n_il)
        .min(b_brick.layout.n_il);
    let n_xl = horizon
        .n_xl
        .min(r_brick.layout.n_xl)
        .min(g_brick.layout.n_xl)
        .min(b_brick.layout.n_xl);
    let n = n_il * n_xl;
    let mut r_grid = vec![f32::NAN; n];
    let mut g_grid = vec![f32::NAN; n];
    let mut b_grid = vec![f32::NAN; n];
    let mut valid_count = 0usize;

    for il in 0..n_il {
        for xl in 0..n_xl {
            let Some(zf) = horizon.get(il, xl) else {
                continue;
            };
            let idx = il * n_xl + xl;
            r_grid[idx] = sample_window_rms(r_brick.trace(il, xl), zf, half_window);
            g_grid[idx] = sample_window_rms(g_brick.trace(il, xl), zf, half_window);
            b_grid[idx] = sample_window_rms(b_brick.trace(il, xl), zf, half_window);
            valid_count += 1;
        }
    }

    StratalRgbProbe {
        label: format!(
            "Horizon Probe RGB ({}, ±{} smp)",
            horizon.name, half_window
        ),
        freqs_hz,
        n_il,
        n_xl,
        r_grid,
        g_grid,
        b_grid,
        valid_count,
        is_stratal: false,
    }
}

/// Extract a frequency-safe **Proportional Stratal RGB Probe** at formation-relative level
/// `alpha` in `[0.0, 1.0]` between `upper` and `lower` horizons by sampling *unstretched*
/// spectral volumes—guaranteeing that trace frequency content is never distorted by vertical stretch.
pub fn extract_stratal_rgb_probe(
    r_brick: &VolumeBrick,
    g_brick: &VolumeBrick,
    b_brick: &VolumeBrick,
    upper: &Horizon3D,
    lower: &Horizon3D,
    alpha: f32,
    half_window: usize,
    freqs_hz: [f32; 3],
) -> StratalRgbProbe {
    let a = alpha.clamp(0.0, 1.0);
    let n_il = upper
        .n_il
        .min(lower.n_il)
        .min(r_brick.layout.n_il)
        .min(g_brick.layout.n_il)
        .min(b_brick.layout.n_il);
    let n_xl = upper
        .n_xl
        .min(lower.n_xl)
        .min(r_brick.layout.n_xl)
        .min(g_brick.layout.n_xl)
        .min(b_brick.layout.n_xl);
    let n = n_il * n_xl;
    let mut r_grid = vec![f32::NAN; n];
    let mut g_grid = vec![f32::NAN; n];
    let mut b_grid = vec![f32::NAN; n];
    let mut valid_count = 0usize;

    for il in 0..n_il {
        for xl in 0..n_xl {
            let (Some(zu), Some(zl)) = (upper.get(il, xl), lower.get(il, xl)) else {
                continue;
            };
            let zf = zu + a * (zl - zu);
            let idx = il * n_xl + xl;
            r_grid[idx] = sample_window_rms(r_brick.trace(il, xl), zf, half_window);
            g_grid[idx] = sample_window_rms(g_brick.trace(il, xl), zf, half_window);
            b_grid[idx] = sample_window_rms(b_brick.trace(il, xl), zf, half_window);
            valid_count += 1;
        }
    }

    StratalRgbProbe {
        label: format!(
            "Stratal Probe RGB ({:.0}% {}→{}, ±{} smp)",
            a * 100.0,
            upper.name,
            lower.name,
            half_window
        ),
        freqs_hz,
        n_il,
        n_xl,
        r_grid,
        g_grid,
        b_grid,
        valid_count,
        is_stratal: true,
    }
}

/// Build a 2D Chronostratigraphic Wheeler Diagram from a 3D seismic cube + 3D RGT volume.
/// Maps each vertical trace's seismic samples into uniform geologic time bins `[rgt_min, rgt_max]`
/// and leaves eroded / non-depositional gaps as `NaN` (hiatus).
pub fn build_wheeler_section(
    seismic: &VolumeBrick,
    rgt: &VolumeBrick,
    axis: SliceAxis,
    slice_idx: usize,
    n_geo_time: usize,
) -> WheelerSection {
    let n_il = seismic.layout.n_il.min(rgt.layout.n_il);
    let n_xl = seismic.layout.n_xl.min(rgt.layout.n_xl);
    let n_z = seismic.layout.n_z.min(rgt.layout.n_z);
    let n_gt = n_geo_time.max(16);

    let (width, clamped_idx) = match axis {
        SliceAxis::Crossline => (n_il, slice_idx.min(n_xl.saturating_sub(1))),
        _ => (n_xl, slice_idx.min(n_il.saturating_sub(1))),
    };

    // Determine global RGT bounds along this section
    let mut rgt_min = f32::INFINITY;
    let mut rgt_max = f32::NEG_INFINITY;
    for x in 0..width {
        let (il, xl) = if axis == SliceAxis::Crossline {
            (x, clamped_idx)
        } else {
            (clamped_idx, x)
        };
        for &rv in rgt.trace(il, xl) {
            if rv.is_finite() {
                rgt_min = rgt_min.min(rv);
                rgt_max = rgt_max.max(rv);
            }
        }
    }
    if !rgt_min.is_finite() || !rgt_max.is_finite() || (rgt_max - rgt_min).abs() < 1e-5 {
        rgt_min = 0.0;
        rgt_max = (n_z.saturating_sub(1)).max(1) as f32;
    }

    let span = (rgt_max - rgt_min).max(1e-5);
    let mut sum_grid = vec![0.0f32; width * n_gt];
    let mut cnt_grid = vec![0u32; width * n_gt];
    // Continuous deposition spans <= ~3.5 average RGT steps per depth sample; larger jumps are true hiatuses.
    let expected_step = span / (n_z.saturating_sub(1).max(1) as f32);
    let max_cont_drgt = (expected_step * 3.5).max(1e-4);

    for x in 0..width {
        let (il, xl) = if axis == SliceAxis::Crossline {
            (x, clamped_idx)
        } else {
            (clamped_idx, x)
        };
        let strc = seismic.trace(il, xl);
        let rtrc = rgt.trace(il, xl);

        for z in 0..n_z {
            let rv = rtrc[z];
            if !rv.is_finite() {
                continue;
            }
            let gt_f = ((rv - rgt_min) / span) * (n_gt - 1) as f32;
            let gt = gt_f.round().clamp(0.0, (n_gt - 1) as f32) as usize;
            let idx = gt * width + x;
            sum_grid[idx] += strc[z];
            cnt_grid[idx] += 1;

            // Interpolate across adjacent continuous samples so oversampled Wheeler grids
            // (n_gt > n_z) don't show fake 1-bin hiatus stripes between depositional samples.
            if z + 1 < n_z {
                let rv_next = rtrc[z + 1];
                let drgt = rv_next - rv;
                if rv_next.is_finite() && drgt > 0.0 && drgt <= max_cont_drgt {
                    let gt_next_f = ((rv_next - rgt_min) / span) * (n_gt - 1) as f32;
                    let gt_next = gt_next_f.round().clamp(0.0, (n_gt - 1) as f32) as usize;
                    if gt_next > gt + 1 {
                        let span_bins = (gt_next - gt) as f32;
                        for g in (gt + 1)..gt_next {
                            let f = (g - gt) as f32 / span_bins;
                            let interp_amp = strc[z] * (1.0 - f) + strc[z + 1] * f;
                            let gidx = g * width + x;
                            sum_grid[gidx] += interp_amp;
                            cnt_grid[gidx] += 1;
                        }
                    }
                }
            }
        }
    }

    let mut values = vec![f32::NAN; width * n_gt];
    let mut hiatus_cells = 0usize;
    for i in 0..values.len() {
        if cnt_grid[i] > 0 {
            values[i] = sum_grid[i] / cnt_grid[i] as f32;
        } else {
            hiatus_cells += 1;
        }
    }

    let hiatus_fraction = hiatus_cells as f32 / (values.len().max(1) as f32);
    WheelerSection {
        axis,
        slice_idx: clamped_idx,
        width,
        n_geo_time: n_gt,
        rgt_min,
        rgt_max,
        values,
        hiatus_fraction,
    }
}

/// A single continuous iso-elevation contour polyline extracted on a 2D horizon grid.
#[derive(Debug, Clone)]
pub struct ContourPolyline {
    /// Physical Z value of this contour line (in survey units: `ms`, `m`, or `ft`).
    pub level_phys: f32,
    /// `true` for major index contours (every 5th minor interval).
    pub is_major: bool,
    /// Ordered continuous polyline vertices in `[il_f, xl_f]` survey grid indices.
    pub points: Vec<[f32; 2]>,
}

/// Cartographic elevation annotation placed along an extracted [`ContourPolyline`].
///
/// Positioned on the straightest, lowest-curvature interior segments (never on corners, edges,
/// or fault tears) with guaranteed per-level coverage and spatial decluttering for both 3D
/// perspective projection and 2D horizon structure maps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContourLabel {
    /// Anchor position in survey grid coordinates `[il_f, xl_f, z_idx_f]`.
    pub grid_pos: [f32; 3],
    /// Unit tangent vector along the contour in `[d_il, d_xl]` survey grid space.
    pub tangent_grid: [f32; 2],
    /// Exact physical elevation value (in `survey.z_domain` units: `ms`, `m`, or `ft`).
    pub level_phys: f32,
    /// Compact numeric elevation string (e.g. `"1450"` or `"1450.5"`).
    pub text: String,
    /// Full elevation string including physical unit (e.g. `"1450 m"` or `"2100 ms"`).
    pub text_with_unit: String,
    /// `true` when anchored on a major index contour (every `major_every` minor interval).
    pub is_major: bool,
    /// Total arc length of the parent contour polyline in survey trace units.
    pub arc_length: f32,
    /// Index into [`HorizonContourSet::polylines`].
    pub polyline_index: usize,
}

/// Complete set of fault-tear-respecting elevation contours and annotations extracted from a [`Horizon3D`].
#[derive(Debug, Clone, Default)]
pub struct HorizonContourSet {
    pub interval_phys: f32,
    pub major_every: usize,
    pub unit: String,
    pub polylines: Vec<ContourPolyline>,
    /// Non-overlapping cartographic contour annotations covering major and minor contour levels.
    pub labels: Vec<ContourLabel>,
}

/// Recommend a clean cartographic contour interval (in survey physical Z units: `ms`, `m`, or `ft`)
/// that yields roughly 14–22 minor contours (3–4 major index contours) across `z_span_phys`.
pub fn recommend_contour_interval(z_span_phys: f32) -> f32 {
    let span = z_span_phys.abs();
    if !span.is_finite() || span <= 1e-4 {
        return 10.0;
    }
    let raw = (span / 18.0).max(0.05);
    let mag = 10.0f32.powf(raw.log10().floor());
    let norm = raw / mag;
    let nice = if norm <= 1.35 {
        1.0
    } else if norm <= 2.25 {
        2.0
    } else if norm <= 3.6 {
        2.5
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    (nice * mag).max(0.1)
}

/// Extract the horizon's physical Z elevation (TWT ms or Depth m/ft) as a 2D structure map.
pub fn extract_horizon_structure_map(horizon: &Horizon3D, survey: &SurvInfo) -> HorizonAttributeMap {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let mut vals = vec![f32::NAN; n_il * n_xl];
    for il in 0..n_il {
        for xl in 0..n_xl {
            if let Some(zf) = horizon.get(il, xl) {
                vals[il * n_xl + xl] = survey.z.start + zf * survey.z.step;
            }
        }
    }
    HorizonAttributeMap::from_grid(
        format!("{} · Structure ({})", horizon.name, survey.z_domain.axis_label()),
        survey.z_domain.unit_label(),
        n_il,
        n_xl,
        vals,
        false,
    )
}

/// Extract fault-tear-respecting Marching-Squares elevation contours for a [`Horizon3D`].
///
/// Automatically subsamples ultra-large grids (`> 256` per side) for instant `< 3 ms` interactive
/// extraction while preserving sub-cell linear accuracy and snapping levels to round physical
/// TWT/Depth multiples (`k * interval_phys`).
pub fn extract_horizon_contours(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    interval_phys: Option<f32>,
    max_fault_tear_samples: f32,
) -> HorizonContourSet {
    let unit = survey.z_domain.unit_label().to_string();
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    if n_il < 2 || n_xl < 2 {
        return HorizonContourSet {
            interval_phys: interval_phys.unwrap_or(10.0),
            major_every: 5,
            unit,
            polylines: Vec::new(),
            labels: Vec::new(),
        };
    }

    let (z_lo_idx, z_hi_idx) = match horizon.z_bounds() {
        Some(b) if b.1 > b.0 + 1e-4 => b,
        _ => {
            return HorizonContourSet {
                interval_phys: interval_phys.unwrap_or(10.0),
                major_every: 5,
                unit,
                polylines: Vec::new(),
                labels: Vec::new(),
            };
        }
    };

    let z_lo_phys = survey.z.start + z_lo_idx * survey.z.step;
    let z_hi_phys = survey.z.start + z_hi_idx * survey.z.step;
    let span_phys = (z_hi_phys - z_lo_phys).max(1e-4);

    let mut dz_phys = interval_phys
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| recommend_contour_interval(span_phys));
    // Guard against ultra-dense intervals on massive relief
    while span_phys / dz_phys > 52.0 {
        dz_phys *= 2.0;
    }

    let step = (n_il.max(n_xl) / 220).max(1);
    let g_il = (n_il - 1) / step + 1;
    let g_xl = (n_xl - 1) / step + 1;
    let mut grid = vec![f32::NAN; g_il * g_xl];
    for gi in 0..g_il {
        let il = (gi * step).min(n_il - 1);
        for gx in 0..g_xl {
            let xl = (gx * step).min(n_xl - 1);
            if let Some(zf) = horizon.get(il, xl) {
                grid[gi * g_xl + gx] = survey.z.start + zf * survey.z.step;
            }
        }
    }

    // 1 fault-tear-aware gentle smoothing pass eliminates tiny single-trace contour jitter
    let max_tear_phys = (max_fault_tear_samples.max(1.0) * survey.z.step) * (step as f32).sqrt();
    let smoothed = smooth_contour_grid_tear_safe(&grid, g_il, g_xl, max_tear_phys);

    let k_start = (z_lo_phys / dz_phys).ceil() as i32;
    let k_end = (z_hi_phys / dz_phys).floor() as i32;
    let mut polylines = Vec::new();
    let major_every = 5usize;

    for k in k_start..=k_end {
        let level = k as f32 * dz_phys;
        let is_major = k.rem_euclid(major_every as i32) == 0;
        let segs = marching_squares_segments(
            &smoothed,
            g_il,
            g_xl,
            step as f32,
            (n_il - 1) as f32,
            (n_xl - 1) as f32,
            level,
            max_tear_phys,
        );
        if segs.is_empty() {
            continue;
        }
        for pts in chain_contour_segments_fast(&segs) {
            let smooth_pts = smooth_contour_polyline_chaikin(&pts, 1);
            if smooth_pts.len() >= 2 {
                polylines.push(ContourPolyline {
                    level_phys: level,
                    is_major,
                    points: smooth_pts,
                });
            }
        }
    }

    let labels = build_contour_labels(&polylines, survey, n_il, n_xl, &unit);

    HorizonContourSet {
        interval_phys: dz_phys,
        major_every,
        unit,
        polylines,
        labels,
    }
}

fn format_contour_level(level_phys: f32) -> String {
    if (level_phys - level_phys.round()).abs() < 0.05 {
        format!("{:.0}", level_phys.round())
    } else {
        format!("{:.1}", level_phys)
    }
}

/// Place clean, non-overlapping cartographic contour labels on straight interior segments across
/// EVERY major and minor contour level (with repeated labels along long contours).
fn build_contour_labels(
    polylines: &[ContourPolyline],
    survey: &SurvInfo,
    n_il: usize,
    n_xl: usize,
    unit: &str,
) -> Vec<ContourLabel> {
    if polylines.is_empty() || n_il < 2 || n_xl < 2 {
        return Vec::new();
    }
    let n_il_m1 = (n_il - 1).max(1) as f32;
    let n_xl_m1 = (n_xl - 1).max(1) as f32;
    let z_step = survey.z.step.max(1e-5);
    let max_z_f = survey.n_z().saturating_sub(1) as f32;

    // Precompute arc-length geometry for every polyline
    struct PolyInfo {
        idx: usize,
        arc_grid: f32,
        arc_norm: f32,
        cum_norm: Vec<f32>,
        is_closed: bool,
    }
    let mut infos: Vec<PolyInfo> = Vec::with_capacity(polylines.len());
    for (idx, pl) in polylines.iter().enumerate() {
        if pl.points.len() < 2 {
            continue;
        }
        let mut cum_norm = Vec::with_capacity(pl.points.len());
        cum_norm.push(0.0f32);
        let mut arc_grid = 0.0f32;
        let mut arc_norm = 0.0f32;
        for w in pl.points.windows(2) {
            let di = w[1][0] - w[0][0];
            let dx = w[1][1] - w[0][1];
            arc_grid += di.hypot(dx);
            arc_norm += (di / n_il_m1).hypot(dx / n_xl_m1);
            cum_norm.push(arc_norm);
        }
        let first = pl.points[0];
        let last = *pl.points.last().unwrap();
        let is_closed = ((last[0] - first[0]) / n_il_m1).hypot((last[1] - first[1]) / n_xl_m1) < 0.02;
        infos.push(PolyInfo {
            idx,
            arc_grid,
            arc_norm,
            cum_norm,
            is_closed,
        });
    }

    // Group polylines by rounded physical level so Pass 1/2 guarantee EVERY contour level gets a
    // label on its longest smooth branch before repeating labels on already-annotated levels!
    let mut placed_norm: Vec<(f32, f32, bool)> = Vec::new(); // (u_il, u_xl, is_major)
    let mut labels: Vec<ContourLabel> = Vec::new();

    // Helper: pick the straightest interior vertex in `[s_lo..=s_hi]` clear of existing labels
    let pick_best_anchor = |info: &PolyInfo,
                            s_lo: f32,
                            s_hi: f32,
                            min_dist_norm: f32,
                            placed: &[(f32, f32, bool)]|
     -> Option<([f32; 2], [f32; 2])> {
        let pts = &polylines[info.idx].points;
        let n = pts.len();
        let mut best_score = f32::NEG_INFINITY;
        let mut best_res: Option<([f32; 2], [f32; 2])> = None;

        for k in 0..n {
            let s = info.cum_norm[k];
            if s < s_lo || s > s_hi {
                continue;
            }
            let p = pts[k];
            let u = p[0] / n_il_m1;
            let v = p[1] / n_xl_m1;
            let edge_margin = u.min(1.0 - u).min(v).min(1.0 - v);
            if edge_margin < 0.025 {
                continue;
            }
            if placed
                .iter()
                .any(|&(pu, pv, _)| (u - pu).hypot(v - pv) < min_dist_norm)
            {
                continue;
            }
            // Local tangent & straightness (cos of turning angle over ±2 vertex span)
            let k_prev = k.saturating_sub(2);
            let k_next = (k + 2).min(n - 1);
            let tan_v = [pts[k_next][0] - pts[k_prev][0], pts[k_next][1] - pts[k_prev][1]];
            let tlen = tan_v[0].hypot(tan_v[1]).max(1e-5);
            let tangent = [tan_v[0] / tlen, tan_v[1] / tlen];

            let straightness = if k > 0 && k + 1 < n {
                let a = [p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]];
                let b = [pts[k + 1][0] - p[0], pts[k + 1][1] - p[1]];
                let la = a[0].hypot(a[1]).max(1e-5);
                let lb = b[0].hypot(b[1]).max(1e-5);
                ((a[0] * b[0] + a[1] * b[1]) / (la * lb)).clamp(-1.0, 1.0)
            } else {
                0.25
            };
            // Prefer center of target arc bucket + straight segments + interior margin
            let s_mid = 0.5 * (s_lo + s_hi);
            let s_half = (0.5 * (s_hi - s_lo)).max(1e-4);
            let center_bias = 1.0 - ((s - s_mid).abs() / s_half).min(1.0);
            let sc = 0.55 * straightness + 0.30 * center_bias + 0.15 * (edge_margin * 5.0).min(1.0);
            if sc > best_score {
                best_score = sc;
                best_res = Some((p, tangent));
            }
        }
        best_res
    };

    let try_annotate_poly = |info: &PolyInfo,
                                 repeat_step: f32,
                                 max_repeats: usize,
                                 min_dist: f32,
                                 placed: &mut Vec<(f32, f32, bool)>,
                                 out: &mut Vec<ContourLabel>|
     -> usize {
        let pl = &polylines[info.idx];
        let min_arc = if pl.is_major { 0.045 } else { 0.055 };
        if info.arc_norm < min_arc {
            return 0;
        }
        let n_slots = ((info.arc_norm / repeat_step).floor() as usize)
            .clamp(1, max_repeats);
        let pad_frac = if info.is_closed { 0.03 } else { 0.10 };
        let s_start = info.arc_norm * pad_frac;
        let s_end = info.arc_norm * (1.0 - pad_frac);
        if s_end <= s_start {
            return 0;
        }
        let slot_w = (s_end - s_start) / n_slots as f32;
        let z_idx = ((pl.level_phys - survey.z.start) / z_step).clamp(0.0, max_z_f);
        let num_text = format_contour_level(pl.level_phys);
        let full_text = if unit.is_empty() {
            num_text.clone()
        } else {
            format!("{num_text} {unit}")
        };
        let mut added = 0usize;
        for slot in 0..n_slots {
            let lo = s_start + slot as f32 * slot_w;
            let hi = lo + slot_w;
            if let Some((pt, tangent)) = pick_best_anchor(info, lo, hi, min_dist, placed) {
                placed.push((pt[0] / n_il_m1, pt[1] / n_xl_m1, pl.is_major));
                out.push(ContourLabel {
                    grid_pos: [pt[0], pt[1], z_idx],
                    tangent_grid: tangent,
                    level_phys: pl.level_phys,
                    text: num_text.clone(),
                    text_with_unit: full_text.clone(),
                    is_major: pl.is_major,
                    arc_length: info.arc_grid,
                    polyline_index: info.idx,
                });
                added += 1;
            }
        }
        added
    };

    // Pass 1: Major index contours first (longest first -> guaranteed clean primary hierarchy)
    let mut major_order: Vec<usize> = (0..infos.len())
        .filter(|&i| polylines[infos[i].idx].is_major)
        .collect();
    major_order.sort_by(|&a, &b| infos[b].arc_norm.total_cmp(&infos[a].arc_norm));
    for ii in major_order {
        try_annotate_poly(&infos[ii], 0.42, 4, 0.095, &mut placed_norm, &mut labels);
    }

    // Pass 2A: One guaranteed label on the longest polyline of EVERY distinct minor contour level
    let mut best_minor_per_level: HashMap<i32, usize> = HashMap::new();
    for (ii, info) in infos.iter().enumerate() {
        let pl = &polylines[info.idx];
        if pl.is_major {
            continue;
        }
        let lkey = (pl.level_phys * 100.0).round() as i32;
        best_minor_per_level
            .entry(lkey)
            .and_modify(|cur| {
                if info.arc_norm > infos[*cur].arc_norm {
                    *cur = ii;
                }
            })
            .or_insert(ii);
    }
    let mut level_reps: Vec<usize> = best_minor_per_level.into_values().collect();
    level_reps.sort_by(|&a, &b| infos[b].arc_norm.total_cmp(&infos[a].arc_norm));
    let mut annotated_polys = std::collections::HashSet::<usize>::new();
    for ii in level_reps {
        if try_annotate_poly(&infos[ii], 0.58, 3, 0.055, &mut placed_norm, &mut labels) > 0 {
            annotated_polys.insert(ii);
        }
    }

    // Pass 2B: Remaining long secondary minor branches (e.g. separate fault blocks at same level!)
    let mut rest_minor: Vec<usize> = (0..infos.len())
        .filter(|&i| !polylines[infos[i].idx].is_major && !annotated_polys.contains(&i))
        .collect();
    rest_minor.sort_by(|&a, &b| infos[b].arc_norm.total_cmp(&infos[a].arc_norm));
    for ii in rest_minor {
        if labels.len() >= 180 {
            break;
        }
        try_annotate_poly(&infos[ii], 0.65, 2, 0.068, &mut placed_norm, &mut labels);
    }

    labels
}

/// Extract continuous Marching-Squares intersection polylines where `horizon(il, xl) == target_z_idx`
/// (used on 2D Z-Slice / Map views for crisp horizon intersection curves instead of scattered dots).
pub fn extract_horizon_level_contours(
    horizon: &Horizon3D,
    target_z_idx: f32,
    max_fault_tear_samples: f32,
) -> Vec<Vec<[f32; 2]>> {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    if n_il < 2 || n_xl < 2 {
        return Vec::new();
    }
    let step = (n_il.max(n_xl) / 220).max(1);
    let g_il = (n_il - 1) / step + 1;
    let g_xl = (n_xl - 1) / step + 1;
    let mut grid = vec![f32::NAN; g_il * g_xl];
    for gi in 0..g_il {
        let il = (gi * step).min(n_il - 1);
        for gx in 0..g_xl {
            let xl = (gx * step).min(n_xl - 1);
            if let Some(zf) = horizon.get(il, xl) {
                grid[gi * g_xl + gx] = zf;
            }
        }
    }
    let max_tear = max_fault_tear_samples.max(1.0) * (step as f32).sqrt();
    let segs = marching_squares_segments(
        &grid,
        g_il,
        g_xl,
        step as f32,
        (n_il - 1) as f32,
        (n_xl - 1) as f32,
        target_z_idx,
        max_tear,
    );
    chain_contour_segments_fast(&segs)
        .into_iter()
        .map(|pts| smooth_contour_polyline_chaikin(&pts, 1))
        .collect()
}

/// 1-or-more passes of Chaikin corner-cutting smoothing for Marching-Squares contour polylines.
/// Preserves exact open endpoints (cleanly meeting fault tears & survey boundaries) and wraps
/// smoothly across closed contour loops without kinks.
pub fn smooth_contour_polyline_chaikin(pts: &[[f32; 2]], passes: usize) -> Vec<[f32; 2]> {
    if pts.len() < 3 || passes == 0 {
        return pts.to_vec();
    }
    let first = pts[0];
    let last = *pts.last().unwrap();
    let is_closed = (last[0] - first[0]).hypot(last[1] - first[1]) < 1e-2 && pts.len() >= 4;

    let mut cur = if is_closed {
        pts[..pts.len() - 1].to_vec()
    } else {
        pts.to_vec()
    };

    for _ in 0..passes {
        let n = cur.len();
        if n < 3 {
            break;
        }
        let mut next = Vec::with_capacity(n * 2);
        if is_closed {
            for i in 0..n {
                let p0 = cur[i];
                let p1 = cur[(i + 1) % n];
                next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]);
                next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]);
            }
        } else {
            next.push(cur[0]);
            for i in 0..(n - 1) {
                let p0 = cur[i];
                let p1 = cur[i + 1];
                next.push([0.75 * p0[0] + 0.25 * p1[0], 0.75 * p0[1] + 0.25 * p1[1]]);
                next.push([0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1]]);
            }
            next.push(cur[n - 1]);
        }
        cur = next;
    }

    if is_closed && !cur.is_empty() {
        cur.push(cur[0]);
    }
    cur
}

/// Fault-tear-aware 2D physical surface derivatives `(dz_dxl, dz_dil, smoothed_z_phys)` for
/// structural dip, azimuth, curvature, and directional shaded-relief maps.
fn compute_horizon_physical_gradients(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    max_fault_tear_samples: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let n = n_il * n_xl;
    let mut raw_phys = vec![f32::NAN; n];
    for il in 0..n_il {
        for xl in 0..n_xl {
            if let Some(zf) = horizon.get(il, xl) {
                raw_phys[il * n_xl + xl] = survey.z.start + zf * survey.z.step;
            }
        }
    }
    let max_tear_phys = (max_fault_tear_samples.max(1.0) * survey.z.step.abs()).max(1e-3);
    // Match 3D's 3-pass non-shrinking fault-tear-preserving Taubin visual fairing so 2D hillshade,
    // dip, azimuth, and curvature have zero bilinear/quantization square facets while fault scarps stay sharp.
    let smooth = crate::mesh::smooth_horizon_grid_visual(&raw_phys, n_il, n_xl, max_tear_phys, 3);
    let dx_m = survey.crossline_bin_size.abs().max(1.0);
    let dy_m = survey.inline_bin_size.abs().max(1.0);

    let mut dz_dx = vec![f32::NAN; n];
    let mut dz_dy = vec![f32::NAN; n];

    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            let zc = smooth[idx];
            if !zc.is_finite() {
                continue;
            }
            let sample_ok = |i: usize, x: usize| -> Option<f32> {
                let v = smooth[i * n_xl + x];
                if v.is_finite() && (v - zc).abs() <= max_tear_phys {
                    Some(v)
                } else {
                    None
                }
            };

            let gx = match (
                (xl > 0).then(|| sample_ok(il, xl - 1)).flatten(),
                (xl + 1 < n_xl).then(|| sample_ok(il, xl + 1)).flatten(),
            ) {
                (Some(zl), Some(zr)) => (zr - zl) / (2.0 * dx_m),
                (Some(zl), None) => (zc - zl) / dx_m,
                (None, Some(zr)) => (zr - zc) / dx_m,
                (None, None) => 0.0,
            };
            let gy = match (
                (il > 0).then(|| sample_ok(il - 1, xl)).flatten(),
                (il + 1 < n_il).then(|| sample_ok(il + 1, xl)).flatten(),
            ) {
                (Some(zu), Some(zd)) => (zd - zu) / (2.0 * dy_m),
                (Some(zu), None) => (zc - zu) / dy_m,
                (None, Some(zd)) => (zd - zc) / dy_m,
                (None, None) => 0.0,
            };
            dz_dx[idx] = gx;
            dz_dy[idx] = gy;
        }
    }
    (dz_dx, dz_dy, smooth)
}

/// Extract a fault-tear-safe 2D Structural Dip Magnitude map (`deg` in depth surveys, `ms/km` in time surveys).
pub fn extract_horizon_dip_map(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    max_fault_tear_samples: f32,
) -> HorizonAttributeMap {
    let (dz_dx, dz_dy, _) =
        compute_horizon_physical_gradients(horizon, survey, max_fault_tear_samples);
    let is_depth = matches!(survey.z_domain, ZDomain::DepthMeters | ZDomain::DepthFeet);
    let z_to_m = if survey.z_domain == ZDomain::DepthFeet {
        0.3048f32
    } else {
        1.0f32
    };
    let mut vals = vec![f32::NAN; dz_dx.len()];
    for i in 0..dz_dx.len() {
        let (gx, gy) = (dz_dx[i], dz_dy[i]);
        if gx.is_finite() && gy.is_finite() {
            let g = gx.hypot(gy);
            vals[i] = if is_depth {
                (g * z_to_m).atan().to_degrees()
            } else {
                g * 1000.0
            };
        }
    }
    let unit = if is_depth { "deg" } else { "ms/km" };
    HorizonAttributeMap::from_grid(
        format!("{} · Dip Magnitude", horizon.name),
        unit,
        horizon.n_il,
        horizon.n_xl,
        vals,
        false,
    )
}

/// Extract a fault-tear-safe 2D Structural Dip Azimuth map (`[0°, 360°)`, `0° = North`, adjusted for `survey.azimuth_deg`).
pub fn extract_horizon_azimuth_map(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    max_fault_tear_samples: f32,
) -> HorizonAttributeMap {
    let (dz_dx, dz_dy, _) =
        compute_horizon_physical_gradients(horizon, survey, max_fault_tear_samples);
    let mut vals = vec![f32::NAN; dz_dx.len()];
    for i in 0..dz_dx.len() {
        let (gx, gy) = (dz_dx[i], dz_dy[i]);
        if gx.is_finite() && gy.is_finite() {
            // Down-dip vector in survey (xl=East-like, -il=North-like) rotated by survey azimuth
            let az = (gx.atan2(-gy).to_degrees() + survey.azimuth_deg).rem_euclid(360.0);
            vals[i] = az;
        }
    }
    HorizonAttributeMap::from_grid(
        format!("{} · Dip Azimuth", horizon.name),
        "deg",
        horizon.n_il,
        horizon.n_xl,
        vals,
        false,
    )
}

/// Extract a fault-tear-safe 2D Mean Structural Curvature map (`+` = anticline crest/ridge, `-` = syncline/channel).
pub fn extract_horizon_curvature_map(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    max_fault_tear_samples: f32,
) -> HorizonAttributeMap {
    let (dz_dx, dz_dy, smooth) =
        compute_horizon_physical_gradients(horizon, survey, max_fault_tear_samples);
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let dx_km = (survey.crossline_bin_size.abs().max(1.0)) * 1e-3;
    let dy_km = (survey.inline_bin_size.abs().max(1.0)) * 1e-3;
    let max_tear_phys = (max_fault_tear_samples.max(1.0) * survey.z.step.abs()).max(1e-3);
    let mut vals = vec![f32::NAN; n_il * n_xl];

    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            let zc = smooth[idx];
            if !zc.is_finite() {
                continue;
            }
            let ok = |i: usize, x: usize| -> bool {
                let v = smooth[i * n_xl + x];
                v.is_finite() && (v - zc).abs() <= max_tear_phys
            };
            let d2x = if xl > 0 && xl + 1 < n_xl && ok(il, xl - 1) && ok(il, xl + 1) {
                (dz_dx[il * n_xl + (xl + 1)] - dz_dx[il * n_xl + (xl - 1)]) / (2.0 * dx_km)
            } else {
                0.0
            };
            let d2y = if il > 0 && il + 1 < n_il && ok(il - 1, xl) && ok(il + 1, xl) {
                (dz_dy[(il + 1) * n_xl + xl] - dz_dy[(il - 1) * n_xl + xl]) / (2.0 * dy_km)
            } else {
                0.0
            };
            // In depth/time-downward coordinates, an anticline (shallower crest) has d²z > 0 -> positive curvature
            vals[idx] = 0.5 * (d2x + d2y);
        }
    }
    HorizonAttributeMap::from_grid(
        format!("{} · Structural Curvature", horizon.name),
        "1/km",
        n_il,
        n_xl,
        vals,
        true,
    )
}

/// Parameters for OpendTect / GMT / QGIS-style directional shaded relief (hillshade).
#[derive(Debug, Clone, Copy)]
pub struct HillshadeConfig {
    /// Compass sun azimuth in degrees (`315°` = classic NW cartographic illumination).
    pub sun_azimuth_deg: f32,
    /// Sun elevation above horizon in degrees (`42°` default).
    pub sun_elevation_deg: f32,
    /// Shaded-relief modulation strength in `[0.0, 1.0]`.
    pub relief_strength: f32,
    /// Fault-tear jump guard (in Z samples) so faults cast crisp scarps without smearing.
    pub max_fault_tear_samples: f32,
}

impl Default for HillshadeConfig {
    fn default() -> Self {
        Self {
            sun_azimuth_deg: 315.0,
            sun_elevation_deg: 42.0,
            relief_strength: 0.78,
            max_fault_tear_samples: 5.0,
        }
    }
}

/// Compute a GMT/QGIS-normalized directional shaded-relief illumination grid (`shade ∈ [0.42, 1.28]`)
/// from a 3D horizon surface, preserving razor-sharp fault scarps.
pub fn compute_horizon_hillshade(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    cfg: HillshadeConfig,
) -> Vec<f32> {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let n = n_il * n_xl;
    if n == 0 || cfg.relief_strength <= 0.005 {
        return vec![1.0f32; n];
    }

    let (dz_dx, dz_dy, smooth_phys) =
        compute_horizon_physical_gradients(horizon, survey, cfg.max_fault_tear_samples);

    // GMT `grdgradient -Nt`-style robust slope normalization using P90 gradient magnitude so
    // gentle continental shelves AND steep salt-flank domes both render with balanced 3D relief.
    let mut slopes: Vec<f32> = dz_dx
        .iter()
        .zip(dz_dy.iter())
        .filter_map(|(&gx, &gy)| (gx.is_finite() && gy.is_finite()).then(|| gx.hypot(gy)))
        .collect();
    let slope_scale = if slopes.is_empty() {
        1.0
    } else {
        let k = ((slopes.len() - 1) as f32 * 0.90) as usize;
        let (_, nth, _) = slopes.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        (*nth).max(1e-5)
    };

    let az = cfg.sun_azimuth_deg.to_radians();
    let el = cfg.sun_elevation_deg.clamp(5.0, 85.0).to_radians();
    // Primary key sun vector: +X = East (crossline+), +Y = South (inline+), +Z = Up (shallower!)
    let lx = el.cos() * az.sin();
    let ly = -el.cos() * az.cos();
    let lz = el.sin();
    // Swiss / PaleoScan multi-directional secondary oblique fill (+65° azimuth, lower grazing angle)
    // so structural lineaments aligned parallel to the main sun still show crisp sculptural relief.
    let az2 = (cfg.sun_azimuth_deg + 65.0).to_radians();
    let el2 = (cfg.sun_elevation_deg * 0.72).clamp(8.0, 75.0).to_radians();
    let l2x = el2.cos() * az2.sin();
    let l2y = -el2.cos() * az2.cos();
    let l2z = el2.sin();

    let k_relief = cfg.relief_strength.clamp(0.0, 1.0);
    let vert_exag = 1.85 / slope_scale;
    let flat_illum = (0.78 * lz + 0.22 * l2z).max(0.15);
    let tear_lim_phys = (cfg.max_fault_tear_samples.max(1.0) * survey.z.step.abs()).max(1e-3);
    let dx_m = survey.crossline_bin_size.abs().max(1.0);
    let dy_m = survey.inline_bin_size.abs().max(1.0);
    let avg_bin = 0.5 * (dx_m + dy_m);
    let curv_norm = (slope_scale * avg_bin * 0.65).max(1e-4);

    let mut shade = vec![f32::NAN; n];
    for il in 0..n_il {
        for xl in 0..n_xl {
            let i = il * n_xl + xl;
            let (gx, gy) = (dz_dx[i], dz_dy[i]);
            if !gx.is_finite() || !gy.is_finite() {
                continue;
            }
            // Surface height h = -z (shallower = higher), so upward normal n = normalize(dz/dx, dz/dy, 1)
            let nx = (gx * vert_exag).clamp(-4.5, 4.5);
            let ny = (gy * vert_exag).clamp(-4.5, 4.5);
            let inv_len = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
            let ndotl1 = ((nx * lx + ny * ly + lz) * inv_len).clamp(0.0, 1.0);
            let ndotl2 = ((nx * l2x + ny * l2y + l2z) * inv_len).clamp(0.0, 1.0);
            // Subtle ambient sky occlusion on very steep flanks/scarps (inv_len = cos(slope_angle))
            let slope_ao = 0.86 + 0.14 * inv_len;
            let illum = (0.78 * ndotl1 + 0.22 * ndotl2) * slope_ao;

            // Swiss / PaleoScan tear-guarded micro-curvature cavity relief computed on the
            // Taubin-faired surface (eliminates grid-cell square artifacts completely).
            let mut cavity = 0.0f32;
            let zc = smooth_phys[i];
            if zc.is_finite() {
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let ni = il as isize + di;
                    let nx_i = xl as isize + dx;
                    if ni >= 0 && ni < n_il as isize && nx_i >= 0 && nx_i < n_xl as isize {
                        let zn = smooth_phys[ni as usize * n_xl + nx_i as usize];
                        if zn.is_finite() && (zn - zc).abs() <= tear_lim_phys {
                            sum += zn;
                            cnt += 1;
                        }
                    }
                }
                if cnt >= 2 {
                    let lap_phys = (sum / cnt as f32) - zc;
                    cavity = (lap_phys / curv_norm).clamp(-1.0, 1.0) * 0.085;
                }
            }

            // Smooth nonlinear relief curve centered at 1.0 on flat terrain
            let delta = (illum - flat_illum) / flat_illum;
            let factor =
                (1.0 + k_relief * ((delta * 0.58).clamp(-0.56, 0.28) + cavity)).clamp(0.40, 1.30);
            shade[i] = factor;
        }
    }
    shade
}

/// Robust percentile clip bounds `[lo, hi]` for scientific 2D surface & attribute maps so isolated
/// outlier spikes never wash out structural or stratigraphic color contrast.
pub fn percentile_clip_range(
    values: &[f32],
    lo_pct: f32,
    hi_pct: f32,
    symmetric: bool,
) -> (f32, f32) {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return if symmetric { (-1.0, 1.0) } else { (0.0, 1.0) };
    }
    let last = finite.len() - 1;
    if symmetric {
        for v in &mut finite {
            *v = v.abs();
        }
        let k = ((last as f32) * hi_pct.clamp(0.5, 0.999)).round() as usize;
        let (_, bound, _) = finite.select_nth_unstable_by(k.min(last), |a, b| a.total_cmp(b));
        let b = (*bound).max(1e-5);
        (-b, b)
    } else {
        let k_lo = ((last as f32) * lo_pct.clamp(0.0, 0.49)).round() as usize;
        let (_, lo_ref, _) = finite.select_nth_unstable_by(k_lo.min(last), |a, b| a.total_cmp(b));
        let lo = *lo_ref;
        let k_hi = ((last as f32) * hi_pct.clamp(0.51, 1.0)).round() as usize;
        let (_, hi_ref, _) = finite.select_nth_unstable_by(k_hi.min(last), |a, b| a.total_cmp(b));
        let hi = (*hi_ref).max(lo + 1e-5);
        (lo, hi)
    }
}

/// Rendering options for high-resolution upsampled 2D surface & attribute maps.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceMapRenderOptions {
    /// Target maximum dimension in pixels (upsamples coarse grids smoothly up to this size).
    pub max_dim: usize,
    /// Optional physical contour interval for GMT/QGIS-style filled hypsometric color bands.
    pub banded_contour_step: Option<f32>,
    /// Jump threshold above which bilinear upsampling switches to nearest (preserves sharp fault tears).
    pub tear_threshold: f32,
    /// Background color for unpicked / `NaN` cells.
    pub bg_rgba: [u8; 4],
}

impl Default for SurfaceMapRenderOptions {
    fn default() -> Self {
        Self {
            max_dim: 768,
            banded_contour_step: None,
            tear_threshold: f32::INFINITY,
            bg_rgba: [13, 17, 24, 255],
        }
    }
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let c = x.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Tear-safe 2D Catmull-Rom bicubic sampler returning `(value, is_fault_scarp_edge)`.
/// Falls back cleanly to guarded bilinear or nearest-valid corner across fault tears and NaN edges
/// so smooth stratigraphy stays silky while fault scarps stay razor-sharp with zero overshoot.
#[inline]
fn sample_bicubic_guarded(
    grid: &[f32],
    n_il: usize,
    n_xl: usize,
    fi: f32,
    fx: f32,
    guard: f32,
) -> (f32, bool) {
    let i0 = (fi.floor() as isize).clamp(0, (n_il - 1) as isize) as usize;
    let x0 = (fx.floor() as isize).clamp(0, (n_xl - 1) as isize) as usize;
    let i1 = (i0 + 1).min(n_il - 1);
    let x1 = (x0 + 1).min(n_xl - 1);
    let ti = (fi - i0 as f32).clamp(0.0, 1.0);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);

    let v00 = grid[i0 * n_xl + x0];
    let v01 = grid[i0 * n_xl + x1];
    let v10 = grid[i1 * n_xl + x0];
    let v11 = grid[i1 * n_xl + x1];

    let all4 = v00.is_finite() && v01.is_finite() && v10.is_finite() && v11.is_finite();
    if !all4 {
        let ni = if ti < 0.5 { i0 } else { i1 };
        let nx = if tx < 0.5 { x0 } else { x1 };
        return (grid[ni * n_xl + nx], false);
    }

    let vmin = v00.min(v01).min(v10).min(v11);
    let vmax = v00.max(v01).max(v10).max(v11);
    let span = vmax - vmin;
    if span > guard {
        // Real fault tear -> pick nearest valid corner cleanly and flag scarp for crisp relief bevel
        let ni = if ti < 0.5 { i0 } else { i1 };
        let nx = if tx < 0.5 { x0 } else { x1 };
        return (grid[ni * n_xl + nx], true);
    }

    // Attempt full 4x4 Catmull-Rom bicubic when interior stencil is smooth and finite
    if n_il >= 4 && n_xl >= 4 {
        let im1 = i0.saturating_sub(1);
        let ip2 = (i0 + 2).min(n_il - 1);
        let xm1 = x0.saturating_sub(1);
        let xp2 = (x0 + 2).min(n_xl - 1);
        let ri = [im1, i0, i1, ip2];
        let cx = [xm1, x0, x1, xp2];
        let mut ok16 = true;
        let mut lo16 = f32::INFINITY;
        let mut hi16 = f32::NEG_INFINITY;
        let mut patch = [[0.0f32; 4]; 4];
        for r in 0..4 {
            let row_off = ri[r] * n_xl;
            for c in 0..4 {
                let v = grid[row_off + cx[c]];
                if !v.is_finite() {
                    ok16 = false;
                    break;
                }
                lo16 = lo16.min(v);
                hi16 = hi16.max(v);
                patch[r][c] = v;
            }
            if !ok16 {
                break;
            }
        }
        if ok16 && (hi16 - lo16) <= guard * 1.45 {
            let wx = catmull_rom_weights(tx);
            let wy = catmull_rom_weights(ti);
            let mut sum = 0.0f32;
            for r in 0..4 {
                let row_val = patch[r][0] * wx[0]
                    + patch[r][1] * wx[1]
                    + patch[r][2] * wx[2]
                    + patch[r][3] * wx[3];
                sum += row_val * wy[r];
            }
            // Anti-ringing clamp around the local 2x2 bracket keeps ridges & troughs crisp
            let pad = span * 0.14;
            return (sum.clamp(vmin - pad, vmax + pad), false);
        }
    }

    let top = v00 * (1.0 - tx) + v01 * tx;
    let bot = v10 * (1.0 - tx) + v11 * tx;
    (top * (1.0 - ti) + bot * ti, false)
}

/// Render a [`HorizonAttributeMap`] to a high-DPI, fault-tear-safe RGBA image with
/// Catmull-Rom bicubic smoothing, 3D-matched linear-light studio shaded relief + specular sheen,
/// optional hypsometric contour banding, and Rayon row-level parallelism.
pub fn render_surface_map_rgba(
    map: &HorizonAttributeMap,
    mapper: &ColorMapper,
    hillshade: Option<&[f32]>,
    opts: SurfaceMapRenderOptions,
) -> (u32, u32, Vec<u8>) {
    let n_il = map.n_il.max(1);
    let n_xl = map.n_xl.max(1);
    let max_src = n_il.max(n_xl);
    let target_max = opts.max_dim.clamp(64, 2048);
    // Upsample small/medium grids smoothly (up to 16x, capped at target_max); downsample huge grids cleanly
    let scale = if max_src < target_max {
        (target_max as f32 / max_src as f32).min(16.0)
    } else {
        target_max as f32 / max_src as f32
    };
    let out_w = ((n_xl as f32 * scale).round() as usize).clamp(1, target_max);
    let out_h = ((n_il as f32 * scale).round() as usize).clamp(1, target_max);
    render_surface_map_crop_rgba(
        map,
        mapper,
        hillshade,
        (0.0, 1.0, 0.0, 1.0),
        out_w,
        out_h,
        opts,
    )
}

/// Render a normalized sub-window `uv_crop = (u0, u1, v0, v1)` of a [`HorizonAttributeMap`]
/// directly to exact physical viewport pixel dimensions `(out_w, out_h)` so zoomed-in 2D
/// Surface Viewers & Maps stay razor-crisp at 1:1 HiDPI pixels with zero bitmap stretching.
pub fn render_surface_map_crop_rgba(
    map: &HorizonAttributeMap,
    mapper: &ColorMapper,
    hillshade: Option<&[f32]>,
    uv_crop: (f32, f32, f32, f32),
    out_w: usize,
    out_h: usize,
    opts: SurfaceMapRenderOptions,
) -> (u32, u32, Vec<u8>) {
    use rayon::prelude::*;

    let n_il = map.n_il.max(1);
    let n_xl = map.n_xl.max(1);
    let out_w = out_w.clamp(1, 3200);
    let out_h = out_h.clamp(1, 2160);
    let u0 = uv_crop.0.clamp(0.0, 1.0);
    let u1 = uv_crop.1.clamp(u0 + 1e-5, 1.0).min(1.0);
    let v0 = uv_crop.2.clamp(0.0, 1.0);
    let v1 = uv_crop.3.clamp(v0 + 1e-5, 1.0).min(1.0);

    let hs_slice = hillshade.filter(|hs| hs.len() == n_il * n_xl);
    let tear_lim = opts.tear_threshold.abs();
    let band_step = opts.banded_contour_step.filter(|v| v.is_finite() && *v > 1e-5);

    // Precompute linear-light LUT matching the 3D `fs_mesh` studio pipeline
    let lut_srgb = mapper.build_lut_256();
    let mut lut_lin = [[0.0f32; 3]; 256];
    for i in 0..256 {
        lut_lin[i] = [
            srgb_u8_to_linear(lut_srgb[i][0]),
            srgb_u8_to_linear(lut_srgb[i][1]),
            srgb_u8_to_linear(lut_srgb[i][2]),
        ];
    }

    let (clip_lo, clip_hi) = mapper.effective_range();
    let clip_span = (clip_hi - clip_lo).max(1e-6);
    let inv_span = 1.0 / clip_span;
    let soft = mapper.gain_softness.clamp(0.0, 1.0);
    let use_soft = mapper.symmetric && soft > 0.005;
    let mid = 0.5 * (clip_lo + clip_hi);
    let inv_half = 1.0 / (clip_span * 0.5).max(1e-6);
    let soft_k = 1.0 + soft * 2.4;
    let inv_tanh_k = 1.0 / soft_k.tanh();

    let max_il_f = (n_il.saturating_sub(1)) as f32;
    let max_xl_f = (n_xl.saturating_sub(1)) as f32;
    let dv = if out_h > 1 {
        (v1 - v0) / (out_h - 1) as f32
    } else {
        0.0
    };
    let du = if out_w > 1 {
        (u1 - u0) / (out_w - 1) as f32
    } else {
        0.0
    };

    let mut rgba = vec![0u8; out_w * out_h * 4];
    rgba.par_chunks_mut(out_w * 4)
        .enumerate()
        .for_each(|(py, row_bytes)| {
            let fi = (v0 + py as f32 * dv) * max_il_f;
            for px in 0..out_w {
                let fx = (u0 + px as f32 * du) * max_xl_f;
                let (raw_v, is_scarp) =
                    sample_bicubic_guarded(&map.values, n_il, n_xl, fi, fx, tear_lim);
                let off = px * 4;
                if !raw_v.is_finite() {
                    // Clean solid dark-slate canvas on ungridded NaN regions (no square drafting pattern)
                    row_bytes[off..off + 4].copy_from_slice(&opts.bg_rgba);
                    continue;
                }

                let (mapped_v, band_edge_shade) = if let Some(dz) = band_step {
                    let q = (raw_v / dz).floor();
                    let frac = (raw_v / dz) - q;
                    // Whisper-crisp subtle step bevel along hypsometric color band edges
                    let edge_d = frac.min(1.0 - frac);
                    let bevel = if edge_d < 0.045 {
                        0.86 + 0.14 * (edge_d / 0.045)
                    } else {
                        1.0
                    };
                    (q * dz + 0.5 * dz, bevel)
                } else {
                    (raw_v, 1.0)
                };

                let t = if use_soft {
                    let xn = ((mapped_v - mid) * inv_half).clamp(-3.5, 3.5);
                    (0.5 + 0.5 * (xn * soft_k).tanh() * inv_tanh_k).clamp(0.0, 1.0)
                } else {
                    ((mapped_v - clip_lo) * inv_span).clamp(0.0, 1.0)
                };
                // Smooth linear interpolation between adjacent 256-LUT entries in linear light!
                let pos = t * 255.0;
                let idx0 = (pos.floor() as usize).min(255);
                let idx1 = (idx0 + 1).min(255);
                let frac = pos - idx0 as f32;
                let c0 = lut_lin[idx0];
                let c1 = lut_lin[idx1];
                let mut lin = [
                    c0[0] + (c1[0] - c0[0]) * frac,
                    c0[1] + (c1[1] - c0[1]) * frac,
                    c0[2] + (c1[2] - c0[2]) * frac,
                ];

                if let Some(hs) = hs_slice {
                    let (s, _) = sample_bicubic_guarded(hs, n_il, n_xl, fi, fx, 0.45);
                    if s.is_finite() {
                        // 3D `fs_mesh`-matched linear-light studio shading:
                        // warm NW key tint on sunlit crests + cool atmospheric fill in shadow valleys
                        let delta = (s - 1.0).clamp(-0.58, 0.30);
                        let shade_lin = (1.0 + delta * 1.18).clamp(0.26, 1.44);
                        let warm_w = (delta / 0.28).clamp(0.0, 1.0);
                        let cool_w = (-delta / 0.55).clamp(0.0, 1.0);
                        let tint = [
                            1.0 + warm_w * 0.055 - cool_w * 0.095,
                            1.0 + warm_w * 0.015 - cool_w * 0.025,
                            1.0 - warm_w * 0.045 + cool_w * 0.115,
                        ];
                        // Subtle studio Blinn-Phong specular sheen on sunlit structural ridges
                        // (kept intentionally gentle so quantitative colormap hues stay accurate)
                        let sp = ((s - 1.02).max(0.0) / 0.26).clamp(0.0, 1.0);
                        let sp2 = sp * sp;
                        let spec = sp2 * 0.020 + sp2 * sp2 * 0.045;
                        for ch in 0..3 {
                            let spec_col = lin[ch] * 0.28 + 0.72;
                            lin[ch] = lin[ch] * shade_lin * tint[ch] + spec_col * spec;
                        }
                    }
                }

                // Only apply fault-scarp edge darkening when shaded relief is active so raw
                // unshaded quantitative attribute maps (RMS/Amplitude bright spots, channels)
                // never get artificial dark rims along sharp amplitude transitions.
                let scarp_mult = if is_scarp && hs_slice.is_some() { 0.80 } else { 1.0 };
                let edge_mult = band_edge_shade * scarp_mult;
                if edge_mult < 0.999 {
                    lin[0] *= edge_mult;
                    lin[1] *= edge_mult;
                    lin[2] *= edge_mult;
                }

                row_bytes[off] = linear_to_srgb_u8(lin[0]);
                row_bytes[off + 1] = linear_to_srgb_u8(lin[1]);
                row_bytes[off + 2] = linear_to_srgb_u8(lin[2]);
                row_bytes[off + 3] = 255;
            }
        });
    (out_w as u32, out_h as u32, rgba)
}

fn smooth_contour_grid_tear_safe(
    raw: &[f32],
    g_il: usize,
    g_xl: usize,
    max_tear: f32,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; raw.len()];
    let tear_lim = max_tear * 0.75;
    for i in 0..g_il {
        for j in 0..g_xl {
            let c = raw[i * g_xl + j];
            if !c.is_finite() {
                continue;
            }
            let mut sum = c * 4.0;
            let mut wsum = 4.0f32;
            let i0 = i.saturating_sub(1);
            let i1 = (i + 1).min(g_il - 1);
            let j0 = j.saturating_sub(1);
            let j1 = (j + 1).min(g_xl - 1);
            for ni in i0..=i1 {
                for nj in j0..=j1 {
                    if ni == i && nj == j {
                        continue;
                    }
                    let v = raw[ni * g_xl + nj];
                    if v.is_finite() && (v - c).abs() <= tear_lim {
                        let w = if ni == i || nj == j { 2.0 } else { 1.0 };
                        sum += v * w;
                        wsum += w;
                    }
                }
            }
            out[i * g_xl + j] = sum / wsum;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn marching_squares_segments(
    grid: &[f32],
    g_il: usize,
    g_xl: usize,
    step_f: f32,
    max_il_f: f32,
    max_xl_f: f32,
    level: f32,
    max_tear: f32,
) -> Vec<([f32; 2], [f32; 2])> {
    let mut segs = Vec::new();
    let interp = |va: f32, vb: f32| -> f32 {
        let d = vb - va;
        if d.abs() < 1e-6 {
            0.5
        } else {
            ((level - va) / d).clamp(0.0, 1.0)
        }
    };

    for i in 0..(g_il - 1) {
        let il0 = (i as f32 * step_f).min(max_il_f);
        let il1 = ((i + 1) as f32 * step_f).min(max_il_f);
        for j in 0..(g_xl - 1) {
            let v00 = grid[i * g_xl + j];
            let v10 = grid[(i + 1) * g_xl + j];
            let v11 = grid[(i + 1) * g_xl + j + 1];
            let v01 = grid[i * g_xl + j + 1];
            if !(v00.is_finite() && v10.is_finite() && v11.is_finite() && v01.is_finite()) {
                continue;
            }
            let vmin = v00.min(v10).min(v11).min(v01);
            let vmax = v00.max(v10).max(v11).max(v01);
            if level < vmin || level > vmax || (vmax - vmin) > max_tear {
                continue;
            }

            let mut mask = 0u8;
            if v00 >= level {
                mask |= 1;
            }
            if v10 >= level {
                mask |= 2;
            }
            if v11 >= level {
                mask |= 4;
            }
            if v01 >= level {
                mask |= 8;
            }
            if mask == 0 || mask == 15 {
                continue;
            }

            let xl0 = (j as f32 * step_f).min(max_xl_f);
            let xl1 = ((j + 1) as f32 * step_f).min(max_xl_f);

            // Edge indices:
            // 0: v00 -> v10 (left: xl0)
            // 1: v10 -> v11 (bottom: il1)
            // 2: v01 -> v11 (right: xl1)
            // 3: v00 -> v01 (top: il0)
            let edge_pt = |e: u8| -> [f32; 2] {
                match e {
                    0 => [il0 + (il1 - il0) * interp(v00, v10), xl0],
                    1 => [il1, xl0 + (xl1 - xl0) * interp(v10, v11)],
                    2 => [il0 + (il1 - il0) * interp(v01, v11), xl1],
                    _ => [il0, xl0 + (xl1 - xl0) * interp(v00, v01)],
                }
            };

            let emit = |ea: u8, eb: u8, out: &mut Vec<([f32; 2], [f32; 2])>| {
                let pa = edge_pt(ea);
                let pb = edge_pt(eb);
                if (pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) > 1e-8 {
                    out.push((pa, pb));
                }
            };

            match mask {
                1 | 14 => emit(0, 3, &mut segs),
                2 | 13 => emit(0, 1, &mut segs),
                3 | 12 => emit(1, 3, &mut segs),
                4 | 11 => emit(1, 2, &mut segs),
                5 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= level {
                        emit(0, 1, &mut segs);
                        emit(2, 3, &mut segs);
                    } else {
                        emit(0, 3, &mut segs);
                        emit(1, 2, &mut segs);
                    }
                }
                6 | 9 => emit(0, 2, &mut segs),
                7 | 8 => emit(2, 3, &mut segs),
                10 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center >= level {
                        emit(0, 3, &mut segs);
                        emit(1, 2, &mut segs);
                    } else {
                        emit(0, 1, &mut segs);
                        emit(2, 3, &mut segs);
                    }
                }
                _ => {}
            }
        }
    }
    segs
}

/// O(N) hash-bucketed segment chainer turning Marching-Squares edge segments into smooth polylines.
fn chain_contour_segments_fast(segs: &[([f32; 2], [f32; 2])]) -> Vec<Vec<[f32; 2]>> {
    if segs.is_empty() {
        return Vec::new();
    }
    const Q: f32 = 256.0;
    let key_of = |p: [f32; 2]| -> (i32, i32) { ((p[0] * Q).round() as i32, (p[1] * Q).round() as i32) };

    let mut buckets: HashMap<(i32, i32), Vec<(usize, u8)>> = HashMap::with_capacity(segs.len() * 2);
    for (i, &(a, b)) in segs.iter().enumerate() {
        buckets.entry(key_of(a)).or_default().push((i, 0));
        buckets.entry(key_of(b)).or_default().push((i, 1));
    }

    let mut used = vec![false; segs.len()];
    let mut chains: Vec<Vec<[f32; 2]>> = Vec::new();

    for start_i in 0..segs.len() {
        if used[start_i] {
            continue;
        }
        used[start_i] = true;
        let (a, b) = segs[start_i];
        let mut chain = vec![a, b];

        for _dir in 0..2 {
            loop {
                let tail = *chain.last().unwrap();
                let k = key_of(tail);
                let mut next_match: Option<(usize, [f32; 2])> = None;
                if let Some(list) = buckets.get(&k) {
                    for &(seg_idx, end_idx) in list {
                        if used[seg_idx] {
                            continue;
                        }
                        let other = if end_idx == 0 { segs[seg_idx].1 } else { segs[seg_idx].0 };
                        next_match = Some((seg_idx, other));
                        break;
                    }
                }
                if let Some((si, next_pt)) = next_match {
                    used[si] = true;
                    chain.push(next_pt);
                } else {
                    break;
                }
            }
            chain.reverse();
        }
        chains.push(chain);
    }
    chains
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn horizon_attr_isopach_stratal_and_wheeler_work() {
        let survey = SurvInfo {
            name: "Test".into(),
            inline: RangeStep::new(100, 107, 1),
            crossline: RangeStep::new(200, 207, 1),
            z: ZRange::new(1000.0, 4.0, 32),
            z_domain: ZDomain::DepthMeters,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut seismic = VolumeBrick::zeros(8, 8, 32);
        let mut rgt = VolumeBrick::zeros(8, 8, 32);
        let mut h1 = Horizon3D::new("Top", 8, 8, [1.0, 0.8, 0.2, 1.0]);
        let mut h2 = Horizon3D::new("Base", 8, 8, [0.2, 0.8, 1.0, 1.0]);

        for il in 0..8 {
            for xl in 0..8 {
                let z_top = 8.0 + 0.5 * il as f32;
                let z_bot = 18.0 + 0.5 * il as f32;
                h1.set(il, xl, z_top);
                h2.set(il, xl, z_bot);
                for z in 0..32 {
                    let g = z as f32 - 0.5 * il as f32;
                    rgt.set(il, xl, z, g);
                    seismic.set(il, xl, z, (g * 0.7).cos());
                }
            }
        }

        let rms = extract_horizon_attribute(&seismic, &h1, HorizonAttrMode::RmsWindow { half_window: 2 });
        assert_eq!(rms.valid_count, 64);
        assert!(rms.min >= 0.0 && rms.max > 0.1);

        let (iso, crossings) = compute_isopach(&h1, &h2, &survey);
        assert_eq!(crossings, 0);
        assert!((iso.mean - 40.0).abs() < 1e-3);

        let stratal = extract_rgt_stratal_slice(&seismic, &rgt, 8.0);
        assert!(stratal.valid_count >= 50);

        let prop = extract_proportional_stratal_slice(&seismic, &h1, &h2, 0.5);
        assert_eq!(prop.valid_count, 64);

        let max_pos = extract_horizon_attribute(&seismic, &h1, HorizonAttrMode::MaxPositive { half_window: 3 });
        let min_neg = extract_horizon_attribute(&seismic, &h1, HorizonAttrMode::MinNegative { half_window: 3 });
        let ri = extract_horizon_attribute(
            &seismic,
            &h1,
            HorizonAttrMode::ReflectionIntensity {
                half_window: 3,
                dt_ms_x10: 40,
            },
        );
        assert!(max_pos.mean > 0.0 && min_neg.mean < 0.0 && ri.valid_count == 64);

        let dna = compute_derived_normalized_amplitude(&seismic, &h1, &h2, &[0.2, 0.5, 0.8]);
        assert_eq!(dna.valid_count, 64);
        assert!(dna.mean > 0.0);

        let hprobe = extract_horizon_rgb_probe(&seismic, &seismic, &seismic, &h1, 2, [18.0, 32.0, 48.0]);
        assert_eq!(hprobe.valid_count, 64);
        assert!(!hprobe.is_stratal);
        let sprobe =
            extract_stratal_rgb_probe(&seismic, &seismic, &seismic, &h1, &h2, 0.5, 2, [18.0, 32.0, 48.0]);
        assert_eq!(sprobe.valid_count, 64);
        assert!(sprobe.is_stratal);

        let wheeler = build_wheeler_section(&seismic, &rgt, SliceAxis::Inline, 4, 32);
        assert_eq!(wheeler.width, 8);
        assert_eq!(wheeler.n_geo_time, 32);
        assert!(wheeler.hiatus_fraction < 0.5);

        let struct_map = extract_horizon_structure_map(&h1, &survey);
        assert_eq!(struct_map.valid_count, 64);
        assert!(struct_map.min >= 1031.0 && struct_map.max <= 1047.0);

        let cset = extract_horizon_contours(&h1, &survey, Some(4.0), 5.0);
        assert!(!cset.polylines.is_empty(), "expected extracted elevation contour polylines");
        assert!(cset.polylines.iter().all(|pl| pl.points.len() >= 2));
        assert!(
            !cset.labels.is_empty(),
            "expected cartographic contour annotations on extracted contour levels"
        );
        // Every extracted level with sufficient length should receive an annotation with unit
        let distinct_levels: std::collections::HashSet<i32> = cset
            .polylines
            .iter()
            .map(|pl| (pl.level_phys * 10.0).round() as i32)
            .collect();
        let labeled_levels: std::collections::HashSet<i32> = cset
            .labels
            .iter()
            .map(|lb| (lb.level_phys * 10.0).round() as i32)
            .collect();
        assert!(
            labeled_levels.len() >= distinct_levels.len().saturating_sub(1),
            "expected nearly all contour levels annotated: labeled={labeled_levels:?} vs levels={distinct_levels:?}"
        );
        for lb in &cset.labels {
            assert!(lb.text_with_unit.ends_with(" m"), "expected physical unit: {}", lb.text_with_unit);
            let z_from_idx = survey.z.start + lb.grid_pos[2] * survey.z.step;
            assert!(
                (z_from_idx - lb.level_phys).abs() < 0.05,
                "label grid_pos[2] must match exact contour elevation"
            );
            let tlen = lb.tangent_grid[0].hypot(lb.tangent_grid[1]);
            assert!((tlen - 1.0).abs() < 1e-3, "tangent must be unit length");
        }

        let z_level = extract_horizon_level_contours(&h1, 10.0, 5.0);
        assert!(!z_level.is_empty(), "expected horizon Z-slice intersection contour");

        let dip_map = extract_horizon_dip_map(&h1, &survey, 5.0);
        assert_eq!(dip_map.valid_count, 64);
        assert!(dip_map.mean > 1.0 && dip_map.mean < 20.0);

        let az_map = extract_horizon_azimuth_map(&h1, &survey, 5.0);
        assert_eq!(az_map.valid_count, 64);
        assert!(az_map.min >= 0.0 && az_map.max <= 360.0);

        let curv_map = extract_horizon_curvature_map(&h1, &survey, 5.0);
        assert_eq!(curv_map.valid_count, 64);
        assert!(curv_map.mean.abs() < 1e-3, "planar horizon must have ~0 curvature");

        let hs = compute_horizon_hillshade(&h1, &survey, HillshadeConfig::default());
        assert_eq!(hs.len(), 64);
        assert!(hs.iter().all(|v| v.is_finite() && *v >= 0.4 && *v <= 1.3));

        let (lo, hi) = percentile_clip_range(&struct_map.values, 0.02, 0.98, false);
        assert!(hi > lo);
        let mapper = ColorMapper {
            preset: seis_core::ColormapPreset::Roma,
            clip_min: lo,
            clip_max: hi,
            symmetric: false,
            reverse: false,
            opacity: 1.0,
            gain_softness: 0.0,
        };
        let (ow, oh, rgba) = render_surface_map_rgba(
            &struct_map,
            &mapper,
            Some(&hs),
            SurfaceMapRenderOptions {
                max_dim: 64,
                banded_contour_step: Some(4.0),
                tear_threshold: 20.0,
                bg_rgba: [13, 17, 24, 255],
            },
        );
        assert_eq!(ow, 64);
        assert_eq!(oh, 64);
        assert_eq!(rgba.len(), 64 * 64 * 4);

        // Verify tear-safe bicubic & fault-scarp edge preservation + NaN drafting grid
        let mut torn = HorizonAttributeMap::from_grid(
            "Faulted",
            "ms",
            8,
            8,
            vec![f32::NAN; 64],
            false,
        );
        for il in 0..8 {
            for xl in 0..8 {
                if il == 0 && xl == 0 {
                    torn.values[0] = f32::NAN;
                } else {
                    torn.values[il * 8 + xl] = if xl < 4 { 100.0 } else { 200.0 };
                }
            }
        }
        let mapper2 = ColorMapper {
            preset: seis_core::ColormapPreset::Roma,
            clip_min: 100.0,
            clip_max: 200.0,
            symmetric: false,
            reverse: false,
            opacity: 1.0,
            gain_softness: 0.0,
        };
        let (tw, th, trgba) = render_surface_map_rgba(
            &torn,
            &mapper2,
            None,
            SurfaceMapRenderOptions {
                max_dim: 64,
                banded_contour_step: None,
                tear_threshold: 25.0,
                bg_rgba: [11, 15, 22, 255],
            },
        );
        assert_eq!(tw, 64);
        assert_eq!(th, 64);
        assert_eq!(trgba.len(), 64 * 64 * 4);
        // Top-left NaN cell stays near dark studio backdrop with opaque alpha
        assert_eq!(trgba[3], 255);
        assert!(trgba[0] < 32 && trgba[1] < 36 && trgba[2] < 48);
    }
}
