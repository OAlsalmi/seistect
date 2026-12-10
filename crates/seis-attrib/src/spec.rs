use seis_core::ColormapPreset;

use crate::spectral::GsdMode;

/// Core seismic attribute operators,
/// plus dynamically discovered custom Mojo/C-ABI plugin kernels.
#[derive(Debug, Clone, PartialEq)]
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
    pub fn display_name(&self) -> &str {
        match self {
            Self::RawAmplitude => "Raw Amplitude",
            Self::Envelope => "Envelope (Hilbert)",
            Self::InstantaneousPhase => "Instantaneous Phase",
            Self::InstantaneousFrequency => "Instantaneous Freq (Hz)",
            Self::RmsEnergy { .. } => "RMS Energy",
            Self::Bandpass { .. } => "Bandpass Filter",
            Self::Gsd { .. } => "Spectral Decomp (GSD)",
            Self::Similarity { .. } => "Similarity / Coherence",
            Self::Custom { name, .. } => name.as_str(),
        }
    }

    pub fn presets() -> Vec<Self> {
        vec![
            Self::RawAmplitude,
            Self::Envelope,
            Self::InstantaneousPhase,
            Self::InstantaneousFrequency,
            Self::RmsEnergy { half_window: 6 },
            Self::Bandpass {
                low_hz: 10.0,
                high_hz: 45.0,
            },
            Self::Gsd {
                freq_hz: 30.0,
                cycles: 3.0,
                phase_deg: 0.0,
                mode: GsdMode::Correlation,
                max_filter_len: 0.5,
            },
            Self::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 6,
            },
        ]
    }

    /// Required `(il_pad, xl_pad, z_pad)` spatial/vertical halo around the target slice.
    /// Note: FFT-based trace attributes need the full trace in Z, so `needs_full_z()` signals that.
    pub fn stepout(&self) -> (usize, usize, usize) {
        match *self {
            Self::RawAmplitude => (0, 0, 0),
            Self::Envelope | Self::InstantaneousPhase | Self::InstantaneousFrequency => (0, 0, 0),
            Self::RmsEnergy { half_window } => (0, 0, half_window),
            Self::Bandpass { .. } | Self::Gsd { .. } => (0, 0, 0),
            Self::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => (il_stepout, xl_stepout, z_half_window),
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
                | Self::Bandpass { .. }
                | Self::Gsd { .. }
        )
    }

    pub fn default_colormap(&self) -> ColormapPreset {
        match self {
            Self::RawAmplitude | Self::Bandpass { .. } => ColormapPreset::SeismicRwb,
            Self::Envelope | Self::RmsEnergy { .. } | Self::Gsd { .. } => ColormapPreset::Viridis,
            Self::InstantaneousPhase => ColormapPreset::Spectrum,
            Self::InstantaneousFrequency => ColormapPreset::Turbo,
            Self::Similarity { .. } => ColormapPreset::Coherence,
            Self::Custom { colormap, .. } => *colormap,
        }
    }

    pub fn is_symmetric(&self) -> bool {
        match self {
            Self::RawAmplitude | Self::Bandpass { .. } | Self::InstantaneousPhase => true,
            Self::Custom { symmetric, .. } => *symmetric,
            _ => false,
        }
    }
}
