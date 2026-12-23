use seis_core::ColormapPreset;
use serde::{Deserialize, Serialize};

use crate::spectral::GsdMode;

/// Disciplined 3-family taxonomy for multi-attribute seismic interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttributeFamily {
    AmplitudeEnergy,
    FrequencyWaveform,
    GeometryContinuity,
    Custom,
}

impl AttributeFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::AmplitudeEnergy => "Amplitude / Energy",
            Self::FrequencyWaveform => "Frequency / Waveform",
            Self::GeometryContinuity => "Geometry / Continuity",
            Self::Custom => "Custom Kernel",
        }
    }
}

/// Core seismic attribute operators,
/// plus dynamically discovered custom Mojo/C-ABI plugin kernels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AttributeKind {
    /// Original seismic trace amplitude.
    RawAmplitude,
    /// Instantaneous amplitude (Hilbert envelope): `sqrt(x^2 + H(x)^2)`.
    Envelope,
    /// Instantaneous phase in degrees `[-180, 180]`: `atan2(H(x), x)`.
    InstantaneousPhase,
    /// Instantaneous frequency in Hz (derivative of unwrapped phase).
    InstantaneousFrequency,
    /// Sliding-window Root-Mean-Square energy (`Attrib::Energy`).
    RmsEnergy { half_window: usize },
    /// Composite Sweetness (`Envelope / sqrt(max(|InstFreq|, 2.0))`) highlighting
    /// high-amplitude, low-frequency sand channels and gas bright spots.
    Sweetness,
    /// Band-limited cumulative trace integration approximating relative acoustic impedance
    /// (low-cut tapered at `low_cut_hz` to suppress DC drift).
    RelativeAcousticImpedance { low_cut_hz: f32 },
    /// Signed envelope response preserving local peak/trough polarity identity.
    ApparentPolarity,
    /// First vertical time derivative `dx/dt` (sharpens transitions and zero crossings).
    FirstDerivative,
    /// Second vertical time derivative `d^2x/dt^2` (emphasizes waveform curvature).
    SecondDerivative,
    /// Zero-phase frequency-domain bandpass filter (`Attrib::FreqFilter`).
    Bandpass { low_hz: f32, high_hz: f32 },
    /// Generalized Spectral Decomposition (hybrid STFT/CWT wavelet transform).
    /// Controls vertical vs. frequency resolution via `cycles`, explicit lithology
    /// polarity via `phase_deg`, and 2x vertical sharpening via `GsdMode::Correlation`.
    Gsd {
        freq_hz: f32,
        cycles: f32,
        phase_deg: f32,
        mode: GsdMode,
        max_filter_len: f32,
    },
    /// Multi-trace waveform similarity / coherence (`Attrib::Similarity`).
    /// Returns values in `[0, 1]` where low values highlight faults & channel edges.
    Similarity {
        il_stepout: usize,
        xl_stepout: usize,
        z_half_window: usize,
    },
    /// Dip-guided variance (`1.0 - semblance`) aligned along local 3D structure-tensor dip.
    DipGuidedVariance {
        radius_xy: usize,
        z_half_window: usize,
    },
    /// Fast 3D seismic Sobel edge-detection gradient magnitude normalized by local RMS energy
    /// (highlights faults, fractures, salt flanks, and channel edges in milliseconds).
    Sobel { z_half_window: usize },
    /// Structure-tensor eigenvalue-dispersion Chaos in `[0, 1]`.
    Chaos { smooth_xy: usize, smooth_z: usize },
    /// Multispectral 3D most-positive reflector curvature (`k_pos`).
    CurvatureMostPos { smooth_xy: usize, smooth_z: usize },
    /// Multispectral 3D most-negative reflector curvature (`k_neg`).
    CurvatureMostNeg { smooth_xy: usize, smooth_z: usize },
    /// User-defined custom high-performance kernel exported from a loaded Mojo (`.so`) library.
    Custom {
        kernel_index: usize,
        name: String,
        il_stepout: usize,
        xl_stepout: usize,
        z_stepout: usize,
        colormap: ColormapPreset,
        symmetric: bool,
        params: [f32; 4],
        param_count: usize,
    },
}

/// Cacheable attribute specification key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AttributeSpec {
    pub kind_tag: u8,
    pub param_a: u32,
    pub param_b: u32,
    pub param_c: u32,
    pub param_d: u32,
    pub param_e: u32,
}

impl AttributeSpec {
    pub fn from_kind(kind: &AttributeKind) -> Self {
        match kind {
            AttributeKind::RawAmplitude => Self {
                kind_tag: 0,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Envelope => Self {
                kind_tag: 1,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::InstantaneousPhase => Self {
                kind_tag: 2,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::InstantaneousFrequency => Self {
                kind_tag: 3,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::RmsEnergy { half_window } => Self {
                kind_tag: 4,
                param_a: *half_window as u32,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Sweetness => Self {
                kind_tag: 9,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::RelativeAcousticImpedance { low_cut_hz } => Self {
                kind_tag: 10,
                param_a: low_cut_hz.to_bits(),
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::ApparentPolarity => Self {
                kind_tag: 11,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::FirstDerivative => Self {
                kind_tag: 12,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::SecondDerivative => Self {
                kind_tag: 13,
                param_a: 0,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Bandpass { low_hz, high_hz } => Self {
                kind_tag: 5,
                param_a: low_hz.to_bits(),
                param_b: high_hz.to_bits(),
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Gsd {
                freq_hz,
                cycles,
                phase_deg,
                mode,
                max_filter_len,
            } => Self {
                kind_tag: 8,
                param_a: freq_hz.to_bits(),
                param_b: cycles.to_bits(),
                param_c: phase_deg.to_bits(),
                param_d: max_filter_len.to_bits(),
                param_e: match mode {
                    GsdMode::Convolution => 0,
                    GsdMode::Correlation => 1,
                },
            },
            AttributeKind::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => Self {
                kind_tag: 6,
                param_a: *il_stepout as u32,
                param_b: *xl_stepout as u32,
                param_c: *z_half_window as u32,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::DipGuidedVariance {
                radius_xy,
                z_half_window,
            } => Self {
                kind_tag: 14,
                param_a: *radius_xy as u32,
                param_b: *z_half_window as u32,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Sobel { z_half_window } => Self {
                kind_tag: 18,
                param_a: *z_half_window as u32,
                param_b: 0,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Chaos {
                smooth_xy,
                smooth_z,
            } => Self {
                kind_tag: 15,
                param_a: *smooth_xy as u32,
                param_b: *smooth_z as u32,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::CurvatureMostPos {
                smooth_xy,
                smooth_z,
            } => Self {
                kind_tag: 16,
                param_a: *smooth_xy as u32,
                param_b: *smooth_z as u32,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::CurvatureMostNeg {
                smooth_xy,
                smooth_z,
            } => Self {
                kind_tag: 17,
                param_a: *smooth_xy as u32,
                param_b: *smooth_z as u32,
                param_c: 0,
                param_d: 0,
                param_e: 0,
            },
            AttributeKind::Custom {
                kernel_index,
                params,
                ..
            } => Self {
                kind_tag: 7,
                param_a: *kernel_index as u32,
                param_b: params[0].to_bits(),
                param_c: params[1].to_bits(),
                param_d: params[2].to_bits(),
                param_e: params[3].to_bits(),
            },
        }
    }
}

impl AttributeKind {
    pub fn family(&self) -> AttributeFamily {
        match self {
            Self::RawAmplitude
            | Self::Envelope
            | Self::RmsEnergy { .. }
            | Self::Sweetness
            | Self::RelativeAcousticImpedance { .. } => AttributeFamily::AmplitudeEnergy,
            Self::InstantaneousPhase
            | Self::InstantaneousFrequency
            | Self::ApparentPolarity
            | Self::FirstDerivative
            | Self::SecondDerivative
            | Self::Bandpass { .. }
            | Self::Gsd { .. } => AttributeFamily::FrequencyWaveform,
            Self::Similarity { .. }
            | Self::DipGuidedVariance { .. }
            | Self::Sobel { .. }
            | Self::Chaos { .. }
            | Self::CurvatureMostPos { .. }
            | Self::CurvatureMostNeg { .. } => AttributeFamily::GeometryContinuity,
            Self::Custom { .. } => AttributeFamily::Custom,
        }
    }

    pub fn display_name(&self) -> &str {
        match self {
            Self::RawAmplitude => "Raw Amplitude",
            Self::Envelope => "Envelope (Hilbert)",
            Self::InstantaneousPhase => "Instantaneous Phase",
            Self::InstantaneousFrequency => "Instantaneous Freq (Hz)",
            Self::RmsEnergy { .. } => "RMS Energy",
            Self::Sweetness => "Sweetness",
            Self::RelativeAcousticImpedance { .. } => "Rel. Acoustic Impedance",
            Self::ApparentPolarity => "Apparent Polarity",
            Self::FirstDerivative => "First Derivative",
            Self::SecondDerivative => "Second Derivative",
            Self::Bandpass { .. } => "Bandpass Filter",
            Self::Gsd { .. } => "Spectral Decomposition (GSD)",
            Self::Similarity { .. } => "Similarity / Coherence",
            Self::DipGuidedVariance { .. } => "Dip-Guided Variance",
            Self::Sobel { .. } => "Sobel Filter (3D Edge)",
            Self::Chaos { .. } => "Chaos (Disorder)",
            Self::CurvatureMostPos { .. } => "Curvature (Most Pos)",
            Self::CurvatureMostNeg { .. } => "Curvature (Most Neg)",
            Self::Custom { name, .. } => name.as_str(),
        }
    }

    pub fn presets() -> Vec<Self> {
        vec![
            Self::RawAmplitude,
            Self::Envelope,
            Self::RmsEnergy { half_window: 6 },
            Self::Sweetness,
            Self::RelativeAcousticImpedance { low_cut_hz: 6.0 },
            Self::Gsd {
                freq_hz: 30.0,
                cycles: 3.0,
                phase_deg: 0.0,
                mode: GsdMode::Correlation,
                max_filter_len: 0.5,
            },
            Self::InstantaneousFrequency,
            Self::InstantaneousPhase,
            Self::ApparentPolarity,
            Self::FirstDerivative,
            Self::SecondDerivative,
            Self::Bandpass {
                low_hz: 10.0,
                high_hz: 45.0,
            },
            Self::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 6,
            },
            Self::DipGuidedVariance {
                radius_xy: 1,
                z_half_window: 4,
            },
            Self::Sobel { z_half_window: 2 },
            Self::Chaos {
                smooth_xy: 2,
                smooth_z: 4,
            },
            Self::CurvatureMostPos {
                smooth_xy: 2,
                smooth_z: 2,
            },
            Self::CurvatureMostNeg {
                smooth_xy: 2,
                smooth_z: 2,
            },
        ]
    }

    /// Required `(il_pad, xl_pad, z_pad)` spatial/vertical halo around the target slice.
    /// Note: FFT-based trace attributes need the full trace in Z, so `needs_full_z()` signals that.
    pub fn stepout(&self) -> (usize, usize, usize) {
        match *self {
            Self::RawAmplitude => (0, 0, 0),
            Self::Envelope
            | Self::InstantaneousPhase
            | Self::InstantaneousFrequency
            | Self::Sweetness
            | Self::RelativeAcousticImpedance { .. }
            | Self::ApparentPolarity => (0, 0, 0),
            Self::FirstDerivative | Self::SecondDerivative => (0, 0, 2),
            Self::RmsEnergy { half_window } => (0, 0, half_window),
            Self::Bandpass { .. } | Self::Gsd { .. } => (0, 0, 0),
            Self::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => (il_stepout, xl_stepout, z_half_window),
            Self::DipGuidedVariance {
                radius_xy,
                z_half_window,
            } => (
                radius_xy + 5,
                radius_xy + 5,
                z_half_window + radius_xy * 4 + 7,
            ),
            Self::Sobel { z_half_window } => (1, 1, z_half_window),
            Self::Chaos {
                smooth_xy,
                smooth_z,
            } => (smooth_xy * 2 + 2, smooth_xy * 2 + 2, smooth_z * 2 + 2),
            Self::CurvatureMostPos {
                smooth_xy,
                smooth_z,
            }
            | Self::CurvatureMostNeg {
                smooth_xy,
                smooth_z,
            } => (smooth_xy + 5, smooth_xy + 5, smooth_z + 6),
            Self::Custom {
                il_stepout,
                xl_stepout,
                z_stepout,
                ..
            } => (il_stepout, xl_stepout, z_stepout),
        }
    }

    pub fn needs_full_z(&self) -> bool {
        matches!(
            self,
            Self::Envelope
                | Self::InstantaneousPhase
                | Self::InstantaneousFrequency
                | Self::Sweetness
                | Self::RelativeAcousticImpedance { .. }
                | Self::ApparentPolarity
                | Self::Bandpass { .. }
                | Self::Gsd { .. }
        )
    }

    pub fn default_colormap(&self) -> ColormapPreset {
        match self {
            Self::RawAmplitude
            | Self::Bandpass { .. }
            | Self::RelativeAcousticImpedance { .. }
            | Self::ApparentPolarity
            | Self::FirstDerivative
            | Self::SecondDerivative
            | Self::CurvatureMostPos { .. }
            | Self::CurvatureMostNeg { .. } => ColormapPreset::SeismicRwb,
            Self::Envelope | Self::RmsEnergy { .. } | Self::Sweetness | Self::Gsd { .. } => {
                ColormapPreset::Viridis
            }
            Self::InstantaneousPhase => ColormapPreset::Spectrum,
            Self::InstantaneousFrequency => ColormapPreset::Turbo,
            Self::Similarity { .. }
            | Self::DipGuidedVariance { .. }
            | Self::Sobel { .. }
            | Self::Chaos { .. } => {
                ColormapPreset::Coherence
            }
            Self::Custom { colormap, .. } => *colormap,
        }
    }

    pub fn is_symmetric(&self) -> bool {
        match self {
            Self::RawAmplitude
            | Self::Bandpass { .. }
            | Self::InstantaneousPhase
            | Self::RelativeAcousticImpedance { .. }
            | Self::ApparentPolarity
            | Self::FirstDerivative
            | Self::SecondDerivative
            | Self::CurvatureMostPos { .. }
            | Self::CurvatureMostNeg { .. } => true,
            Self::Custom { symmetric, .. } => *symmetric,
            _ => false,
        }
    }
}
