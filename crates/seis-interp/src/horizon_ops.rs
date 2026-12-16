use seis_core::{SliceAxis, SurvInfo, VolumeBrick};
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
    }
}
