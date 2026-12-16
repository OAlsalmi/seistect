use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_attrib::{
    AttributeKind, BrickedGstDipSet, DipConfig, GsdMode, compute_attribute_to_sbrk,
    compute_dip_steered_median_to_sbrk, compute_gst_dip_set_to_sbrk, compute_structure_tensor_dip,
    dip_steered_median_filter,
};
use seis_core::{ColormapPreset, TrcKeyZSampling};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, VolumeBacking, VolumeId, VolumeRole,
    format_bytes,
};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE,
    BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

/// Operator category tabs shown inside the Compute Attribute dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttributeDialogFamily {
    AmplitudeEnergy,
    FrequencyWaveform,
    GeometryContinuity,
    Conditioning,
    CustomMojo,
}

impl AttributeDialogFamily {
    pub fn label(self) -> &'static str {
        match self {
            Self::AmplitudeEnergy => "Amplitude / Energy",
            Self::FrequencyWaveform => "Frequency / Waveform",
            Self::GeometryContinuity => "Geometry / Continuity",
            Self::Conditioning => "Conditioning",
            Self::CustomMojo => "Mojo Kernels",
        }
    }
}

/// Concrete seismic attribute / volume operator selectable inside the Compute Attribute dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttributeDialogOp {
    // Amplitude / Energy
    Envelope,
    RmsEnergy,
    Sweetness,
    RelativeAcousticImpedance,
    // Frequency / Waveform
    Gsd,
    Bandpass,
    InstantaneousFrequency,
    InstantaneousPhase,
    ApparentPolarity,
    FirstDerivative,
    SecondDerivative,
    // Geometry / Continuity
    Similarity,
    DipGuidedVariance,
    Sobel,
    Chaos,
    CurvatureMostPos,
    CurvatureMostNeg,
    GstDipSet,
    // Conditioning
    DipSteeredMedian,
    // Custom Mojo kernel index
    CustomMojo(usize),
}

impl AttributeDialogOp {
    pub fn family(self) -> AttributeDialogFamily {
        match self {
            Self::Envelope
            | Self::RmsEnergy
            | Self::Sweetness
            | Self::RelativeAcousticImpedance => AttributeDialogFamily::AmplitudeEnergy,
            Self::Gsd
            | Self::Bandpass
            | Self::InstantaneousFrequency
            | Self::InstantaneousPhase
            | Self::ApparentPolarity
            | Self::FirstDerivative
            | Self::SecondDerivative => AttributeDialogFamily::FrequencyWaveform,
            Self::Similarity
            | Self::DipGuidedVariance
            | Self::Sobel
            | Self::Chaos
            | Self::CurvatureMostPos
            | Self::CurvatureMostNeg
            | Self::GstDipSet => AttributeDialogFamily::GeometryContinuity,
            Self::DipSteeredMedian => AttributeDialogFamily::Conditioning,
            Self::CustomMojo(_) => AttributeDialogFamily::CustomMojo,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Envelope => "Envelope (Hilbert)",
            Self::RmsEnergy => "RMS Energy",
            Self::Sweetness => "Sweetness",
            Self::RelativeAcousticImpedance => "Rel. Acoustic Impedance",
            Self::Gsd => "Spectral Decomp (GSD)",
            Self::Bandpass => "Bandpass Filter",
            Self::InstantaneousFrequency => "Instantaneous Freq (Hz)",
            Self::InstantaneousPhase => "Instantaneous Phase",
            Self::ApparentPolarity => "Apparent Polarity",
            Self::FirstDerivative => "First Derivative",
            Self::SecondDerivative => "Second Derivative",
            Self::Similarity => "Similarity / Coherence",
            Self::DipGuidedVariance => "Dip-Guided Variance",
            Self::Sobel => "Sobel Filter (3D Edge)",
            Self::Chaos => "Chaos (Disorder)",
            Self::CurvatureMostPos => "Curvature (Most Pos)",
            Self::CurvatureMostNeg => "Curvature (Most Neg)",
            Self::GstDipSet => "GST Dip & Coherence (5 cubes)",
            Self::DipSteeredMedian => "Dip-Steered Median Filter",
            Self::CustomMojo(_) => "Custom Mojo Kernel",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Envelope => "Instantaneous analytic-trace magnitude; phase-independent bright-spot energy.",
            Self::RmsEnergy => "Sliding-window root-mean-square amplitude highlighting coarse facies & unconformities.",
            Self::Sweetness => "Envelope / sqrt(max(|InstFreq|, 2 Hz)) emphasizing high-amplitude, low-frequency sand bodies.",
            Self::RelativeAcousticImpedance => "Band-limited trace integration with low-cut stabilization approximating relative impedance.",
            Self::Gsd => "Hybrid STFT/CWT wavelet decomposition with Gabor cycle control, phase targeting, and 2× correlation sharpening.",
            Self::Bandpass => "Zero-phase cosine-tapered frequency-domain bandpass filter.",
            Self::InstantaneousFrequency => "Time derivative of unwrapped analytic phase (bed thinning, tuning, attenuation).",
            Self::InstantaneousPhase => "Amplitude-independent wave-cycle phase in [-180°, 180°] for reflector continuity & terminations.",
            Self::ApparentPolarity => "Envelope magnitude signed by local trace polarity (distinguishes peaks vs. troughs).",
            Self::FirstDerivative => "First temporal derivative dx/dt sharpening reflection transitions & zero crossings.",
            Self::SecondDerivative => "Second temporal derivative d²x/dt² emphasizing waveform curvature (sensitive to noise).",
            Self::Similarity => "Multi-trace waveform similarity [0..1] highlighting faults and channel margins.",
            Self::DipGuidedVariance => "1 - semblance computed along local 3D structure-tensor dip (suppresses dipping-bed false edges).",
            Self::Sobel => "Fast 3D seismic Sobel edge-detection gradient magnitude highlighting faults, fractures & channel margins.",
            Self::Chaos => "Structure-tensor eigenvalue dispersion [0..1] quantifying reflector disorder & chaotic channel fills.",
            Self::CurvatureMostPos => "Multispectral 3D most-positive reflector curvature k+ (mounds, anticlines, levee crests).",
            Self::CurvatureMostNeg => "Multispectral 3D most-negative reflector curvature k- (channel thalwegs, synclines, flexures).",
            Self::GstDipSet => "Computes 5 structure-tensor volumes: Dip IL, Dip XL, Dip Mag, Planarity Coherence, and Chaos.",
            Self::DipSteeredMedian => "Structurally-oriented median noise filter along local reflector dip while preserving fault breaks.",
            Self::CustomMojo(_) => "Dynamically loaded SIMD Mojo/C-ABI custom seismic kernel.",
        }
    }

    pub fn ops_in_family(family: AttributeDialogFamily) -> &'static [Self] {
        match family {
            AttributeDialogFamily::AmplitudeEnergy => &[
                Self::Envelope,
                Self::RmsEnergy,
                Self::Sweetness,
                Self::RelativeAcousticImpedance,
            ],
            AttributeDialogFamily::FrequencyWaveform => &[
                Self::Gsd,
                Self::Bandpass,
                Self::InstantaneousFrequency,
                Self::InstantaneousPhase,
                Self::ApparentPolarity,
                Self::FirstDerivative,
                Self::SecondDerivative,
            ],
            AttributeDialogFamily::GeometryContinuity => &[
                Self::Similarity,
                Self::DipGuidedVariance,
                Self::Sobel,
                Self::Chaos,
                Self::CurvatureMostPos,
                Self::CurvatureMostNeg,
                Self::GstDipSet,
            ],
            AttributeDialogFamily::Conditioning => &[Self::DipSteeredMedian],
            AttributeDialogFamily::CustomMojo => &[],
        }
    }
}

/// Currently focused editable text input inside the Compute Attribute dialog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttributeDialogFocus {
    None,
    OutputName,
    NumericParam(u8),
}

/// Storage destination for full-cube computed seismic attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttributeStorageTarget {
    /// Automatically stream brick-by-brick to `<project>/volumes/*.sbrk` when above RAM budget.
    #[default]
    AutoSpill,
    /// Always stream out-of-core directly into `<project>/volumes/*.sbrk` (`mmap`).
    ProjectDisk,
    /// Keep the resulting volume in RAM (`InMemoryVolume`) until project Save.
    RamMemory,
}

impl AttributeStorageTarget {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoSpill => "Auto Spill",
            Self::ProjectDisk => "Disk (.sbrk)",
            Self::RamMemory => "RAM",
        }
    }
}

/// Interactive state for the Compute Attribute modal / popover dialog.
#[derive(Debug, Clone)]
pub struct AttributeComputeDialogState {
    pub open: bool,
    pub input_volume_id: VolumeId,
    pub family: AttributeDialogFamily,
    pub op: AttributeDialogOp,
    pub output_name: String,
    pub output_name_customized: bool,
    pub activate_after_compute: bool,
    pub storage_target: AttributeStorageTarget,
    pub focus: AttributeDialogFocus,
    pub numeric_buf: String,

    // Parameter values across all operators (preserved as user explores options)
    pub rms_half_window: usize,
    pub rai_low_cut_hz: f32,
    pub bp_low_hz: f32,
    pub bp_high_hz: f32,
    pub gsd_freq_hz: f32,
    pub gsd_cycles: f32,
    pub gsd_phase_deg: f32,
    pub gsd_mode: GsdMode,
    pub gsd_max_filter_len: f32,
    pub sim_il_stepout: usize,
    pub sim_xl_stepout: usize,
    pub sim_z_half_window: usize,
    pub dip_var_radius_xy: usize,
    pub dip_var_z_half_window: usize,
    pub smooth_xy: usize,
    pub smooth_z: usize,
    pub gst_max_dip: f32,
    pub dsm_radius_xy: usize,
    pub mojo_params: [f32; 4],
}

impl Default for AttributeComputeDialogState {
    fn default() -> Self {
        Self {
            open: false,
            input_volume_id: VolumeId(0),
            family: AttributeDialogFamily::FrequencyWaveform,
            op: AttributeDialogOp::Gsd,
            output_name: "F3_GSD_30Hz_3c_Corr".into(),
            output_name_customized: false,
            activate_after_compute: true,
            storage_target: AttributeStorageTarget::AutoSpill,
            focus: AttributeDialogFocus::None,
            numeric_buf: String::new(),
            rms_half_window: 6,
            rai_low_cut_hz: 6.0,
            bp_low_hz: 10.0,
            bp_high_hz: 45.0,
            gsd_freq_hz: 30.0,
            gsd_cycles: 3.0,
            gsd_phase_deg: 0.0,
            gsd_mode: GsdMode::Correlation,
            gsd_max_filter_len: 0.5,
            sim_il_stepout: 1,
            sim_xl_stepout: 1,
            sim_z_half_window: 6,
            dip_var_radius_xy: 1,
            dip_var_z_half_window: 4,
            smooth_xy: 2,
            smooth_z: 4,
            gst_max_dip: 3.0,
            dsm_radius_xy: 1,
            mojo_params: [0.0; 4],
        }
    }
}

/// Produce a short, clean prefix for default output volume names (e.g. `"F3"` from
/// `"Netherlands F3 Block (North Sea 3D) (Raw)"`, or a trimmed stem for derived cubes).
fn short_volume_prefix(vol_name: &str) -> String {
    if vol_name.contains("F3") {
        return "F3".into();
    }
    let cleaned: String = vol_name
        .split('(')
        .next()
        .unwrap_or(vol_name)
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "Seis".into()
    } else if trimmed.len() > 18 {
        trimmed[..18].trim_end_matches('_').to_string()
    } else {
        trimmed.to_string()
    }
}

impl AttributeComputeDialogState {
    /// Generate a sensible, descriptive default output volume name from input volume + operator + parameters.
    pub fn default_output_name(&self, input_vol_name: &str, custom_kernel_name: Option<&str>) -> String {
        let pfx = short_volume_prefix(input_vol_name);
        match self.op {
            AttributeDialogOp::Envelope => format!("{pfx}_Envelope"),
            AttributeDialogOp::RmsEnergy => format!("{pfx}_RMS_w{}", self.rms_half_window),
            AttributeDialogOp::Sweetness => format!("{pfx}_Sweetness"),
            AttributeDialogOp::RelativeAcousticImpedance => {
                format!("{pfx}_RAI_{:.0}Hz", self.rai_low_cut_hz)
            }
            AttributeDialogOp::Gsd => {
                let m = match self.gsd_mode {
                    GsdMode::Correlation => "Corr",
                    GsdMode::Convolution => "Conv",
                };
                if self.gsd_phase_deg.abs() > 0.5 {
                    format!(
                        "{pfx}_GSD_{:.0}Hz_{:.0}c_{:+.0}deg_{m}",
                        self.gsd_freq_hz, self.gsd_cycles, self.gsd_phase_deg
                    )
                } else {
                    format!(
                        "{pfx}_GSD_{:.0}Hz_{:.0}c_{m}",
                        self.gsd_freq_hz, self.gsd_cycles
                    )
                }
            }
            AttributeDialogOp::Bandpass => {
                format!("{pfx}_BP_{:.0}_{:.0}Hz", self.bp_low_hz, self.bp_high_hz)
            }
            AttributeDialogOp::InstantaneousFrequency => format!("{pfx}_InstFreq"),
            AttributeDialogOp::InstantaneousPhase => format!("{pfx}_InstPhase"),
            AttributeDialogOp::ApparentPolarity => format!("{pfx}_AppPolarity"),
            AttributeDialogOp::FirstDerivative => format!("{pfx}_Deriv1"),
            AttributeDialogOp::SecondDerivative => format!("{pfx}_Deriv2"),
            AttributeDialogOp::Similarity => format!(
                "{pfx}_Sim_{}x{}x{}",
                self.sim_il_stepout, self.sim_xl_stepout, self.sim_z_half_window
            ),
            AttributeDialogOp::DipGuidedVariance => format!(
                "{pfx}_DipVar_r{}_w{}",
                self.dip_var_radius_xy, self.dip_var_z_half_window
            ),
            AttributeDialogOp::Sobel => format!("{pfx}_Sobel_w{}", self.dip_var_z_half_window),
            AttributeDialogOp::Chaos => {
                format!("{pfx}_Chaos_{}x{}", self.smooth_xy, self.smooth_z)
            }
            AttributeDialogOp::CurvatureMostPos => {
                format!("{pfx}_CurvPos_{}x{}", self.smooth_xy, self.smooth_z)
            }
            AttributeDialogOp::CurvatureMostNeg => {
                format!("{pfx}_CurvNeg_{}x{}", self.smooth_xy, self.smooth_z)
            }
            AttributeDialogOp::GstDipSet => {
                format!("{pfx}_GST_{}x{}", self.smooth_xy, self.smooth_z)
            }
            AttributeDialogOp::DipSteeredMedian => {
                format!("{pfx}_DipMedian_r{}", self.dsm_radius_xy)
            }
            AttributeDialogOp::CustomMojo(_) => {
                let kn = custom_kernel_name.unwrap_or("MojoKernel").replace(' ', "_");
                format!("{pfx}_{kn}")
            }
        }
    }

    fn current_numeric_param(&self, slot: u8) -> Option<f32> {
        match (self.op, slot) {
            (AttributeDialogOp::RmsEnergy, 0) => Some(self.rms_half_window as f32),
            (AttributeDialogOp::RelativeAcousticImpedance, 0) => Some(self.rai_low_cut_hz),
            (AttributeDialogOp::Bandpass, 0) => Some(self.bp_low_hz),
            (AttributeDialogOp::Bandpass, 1) => Some(self.bp_high_hz),
            (AttributeDialogOp::Gsd, 0) => Some(self.gsd_freq_hz),
            (AttributeDialogOp::Gsd, 1) => Some(self.gsd_cycles),
            (AttributeDialogOp::Gsd, 2) => Some(self.gsd_phase_deg),
            (AttributeDialogOp::Gsd, 3) => Some(self.gsd_max_filter_len),
            (AttributeDialogOp::Similarity, 0) => Some(self.sim_il_stepout as f32),
            (AttributeDialogOp::Similarity, 1) => Some(self.sim_xl_stepout as f32),
            (AttributeDialogOp::Similarity, 2) => Some(self.sim_z_half_window as f32),
            (AttributeDialogOp::DipGuidedVariance, 0) => Some(self.dip_var_radius_xy as f32),
            (AttributeDialogOp::DipGuidedVariance, 1) => Some(self.dip_var_z_half_window as f32),
            (AttributeDialogOp::Sobel, 0) => Some(self.dip_var_z_half_window as f32),
            (
                AttributeDialogOp::Chaos
                | AttributeDialogOp::CurvatureMostPos
                | AttributeDialogOp::CurvatureMostNeg
                | AttributeDialogOp::GstDipSet,
                0,
            ) => Some(self.smooth_xy as f32),
            (
                AttributeDialogOp::Chaos
                | AttributeDialogOp::CurvatureMostPos
                | AttributeDialogOp::CurvatureMostNeg
                | AttributeDialogOp::GstDipSet,
                1,
            ) => Some(self.smooth_z as f32),
            (AttributeDialogOp::GstDipSet, 2) => Some(self.gst_max_dip),
            (AttributeDialogOp::DipSteeredMedian, 0) => Some(self.dsm_radius_xy as f32),
            (AttributeDialogOp::CustomMojo(_), s) if (s as usize) < 4 => {
                Some(self.mojo_params[s as usize])
            }
            _ => None,
        }
    }

    fn apply_numeric_param(&mut self, slot: u8, val: f32) {
        match (self.op, slot) {
            (AttributeDialogOp::RmsEnergy, 0) => {
                self.rms_half_window = (val.round() as isize).clamp(1, 64) as usize;
            }
            (AttributeDialogOp::RelativeAcousticImpedance, 0) => {
                self.rai_low_cut_hz = val.clamp(2.0, 25.0);
            }
            (AttributeDialogOp::Bandpass, 0) => {
                self.bp_low_hz = val.clamp(1.0, (self.bp_high_hz - 2.0).max(2.0));
            }
            (AttributeDialogOp::Bandpass, 1) => {
                self.bp_high_hz = val.clamp(self.bp_low_hz + 2.0, 125.0);
            }
            (AttributeDialogOp::Gsd, 0) => {
                self.gsd_freq_hz = val.clamp(2.0, 125.0);
            }
            (AttributeDialogOp::Gsd, 1) => {
                self.gsd_cycles = val.clamp(1.0, 20.0);
            }
            (AttributeDialogOp::Gsd, 2) => {
                self.gsd_phase_deg = val.clamp(-180.0, 180.0);
            }
            (AttributeDialogOp::Gsd, 3) => {
                self.gsd_max_filter_len = val.clamp(0.0, 2.0);
            }
            (AttributeDialogOp::Similarity, 0) => {
                self.sim_il_stepout = (val.round() as isize).clamp(1, 4) as usize;
            }
            (AttributeDialogOp::Similarity, 1) => {
                self.sim_xl_stepout = (val.round() as isize).clamp(1, 4) as usize;
            }
            (AttributeDialogOp::Similarity, 2) => {
                self.sim_z_half_window = (val.round() as isize).clamp(1, 32) as usize;
            }
            (AttributeDialogOp::DipGuidedVariance, 0) => {
                self.dip_var_radius_xy = (val.round() as isize).clamp(1, 2) as usize;
            }
            (AttributeDialogOp::DipGuidedVariance, 1) => {
                self.dip_var_z_half_window = (val.round() as isize).clamp(1, 24) as usize;
            }
            (AttributeDialogOp::Sobel, 0) => {
                self.dip_var_z_half_window = (val.round() as isize).clamp(0, 16) as usize;
            }
            (
                AttributeDialogOp::Chaos
                | AttributeDialogOp::CurvatureMostPos
                | AttributeDialogOp::CurvatureMostNeg
                | AttributeDialogOp::GstDipSet,
                0,
            ) => {
                self.smooth_xy = (val.round() as isize).clamp(1, 8) as usize;
            }
            (
                AttributeDialogOp::Chaos
                | AttributeDialogOp::CurvatureMostPos
                | AttributeDialogOp::CurvatureMostNeg
                | AttributeDialogOp::GstDipSet,
                1,
            ) => {
                self.smooth_z = (val.round() as isize).clamp(1, 16) as usize;
            }
            (AttributeDialogOp::GstDipSet, 2) => {
                self.gst_max_dip = val.clamp(0.5, 10.0);
            }
            (AttributeDialogOp::DipSteeredMedian, 0) => {
                self.dsm_radius_xy = (val.round() as isize).clamp(1, 3) as usize;
            }
            (AttributeDialogOp::CustomMojo(_), s) if (s as usize) < 4 => {
                self.mojo_params[s as usize] = val;
            }
            _ => {}
        }
    }
}

impl SeisWorkstation {
    /// Helper to refresh the auto-generated default output volume name whenever input volume
    /// or operator parameters change (unless the user explicitly edited the output name).
    pub fn refresh_attr_dialog_default_name(&mut self) {
        if self.attr_dialog.output_name_customized {
            return;
        }
        let in_name = self
            .volumes
            .get(self.attr_dialog.input_volume_id)
            .map(|e| e.meta.name.clone())
            .unwrap_or_else(|| self.volumes.active().meta.name.clone());
        let custom_name = match self.attr_dialog.op {
            AttributeDialogOp::CustomMojo(ki) => self
                .engine
                .custom_kernels()
                .get(ki)
                .map(|k| k.name.as_str()),
            _ => None,
        };
        self.attr_dialog.output_name = self
            .attr_dialog
            .default_output_name(&in_name, custom_name);
    }

    /// Open the Compute Attribute modal dialog pre-configured for a specific operator.
    pub fn open_attribute_dialog(&mut self, op: AttributeDialogOp) {
        self.attr_dialog.open = true;
        self.attr_dialog.input_volume_id = self.volumes.active_id();
        self.attr_dialog.op = op;
        self.attr_dialog.family = op.family();
        self.attr_dialog.output_name_customized = false;
        self.attr_dialog.focus = AttributeDialogFocus::None;
        self.attr_dialog.numeric_buf.clear();
        if let AttributeDialogOp::CustomMojo(ki) = op
            && let Some(ck) = self.engine.custom_kernels().get(ki)
        {
            self.attr_dialog.mojo_params = ck.default_params();
        }
        self.refresh_attr_dialog_default_name();
    }

    /// Open the Compute Attribute modal dialog pre-populated from an `AttributeKind` preset.
    pub fn open_attribute_dialog_for_kind(&mut self, kind: &AttributeKind) {
        let op = match kind {
            AttributeKind::RawAmplitude | AttributeKind::Envelope => AttributeDialogOp::Envelope,
            AttributeKind::RmsEnergy { half_window } => {
                self.attr_dialog.rms_half_window = *half_window;
                AttributeDialogOp::RmsEnergy
            }
            AttributeKind::Sweetness => AttributeDialogOp::Sweetness,
            AttributeKind::RelativeAcousticImpedance { low_cut_hz } => {
                self.attr_dialog.rai_low_cut_hz = *low_cut_hz;
                AttributeDialogOp::RelativeAcousticImpedance
            }
            AttributeKind::Gsd {
                freq_hz,
                cycles,
                phase_deg,
                mode,
                max_filter_len,
            } => {
                self.attr_dialog.gsd_freq_hz = *freq_hz;
                self.attr_dialog.gsd_cycles = *cycles;
                self.attr_dialog.gsd_phase_deg = *phase_deg;
                self.attr_dialog.gsd_mode = *mode;
                self.attr_dialog.gsd_max_filter_len = *max_filter_len;
                AttributeDialogOp::Gsd
            }
            AttributeKind::Bandpass { low_hz, high_hz } => {
                self.attr_dialog.bp_low_hz = *low_hz;
                self.attr_dialog.bp_high_hz = *high_hz;
                AttributeDialogOp::Bandpass
            }
            AttributeKind::InstantaneousFrequency => AttributeDialogOp::InstantaneousFrequency,
            AttributeKind::InstantaneousPhase => AttributeDialogOp::InstantaneousPhase,
            AttributeKind::ApparentPolarity => AttributeDialogOp::ApparentPolarity,
            AttributeKind::FirstDerivative => AttributeDialogOp::FirstDerivative,
            AttributeKind::SecondDerivative => AttributeDialogOp::SecondDerivative,
            AttributeKind::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => {
                self.attr_dialog.sim_il_stepout = *il_stepout;
                self.attr_dialog.sim_xl_stepout = *xl_stepout;
                self.attr_dialog.sim_z_half_window = *z_half_window;
                AttributeDialogOp::Similarity
            }
            AttributeKind::DipGuidedVariance {
                radius_xy,
                z_half_window,
            } => {
                self.attr_dialog.dip_var_radius_xy = *radius_xy;
                self.attr_dialog.dip_var_z_half_window = *z_half_window;
                AttributeDialogOp::DipGuidedVariance
            }
            AttributeKind::Sobel { z_half_window } => {
                self.attr_dialog.dip_var_z_half_window = *z_half_window;
                AttributeDialogOp::Sobel
            }
            AttributeKind::Chaos {
                smooth_xy,
                smooth_z,
            } => {
                self.attr_dialog.smooth_xy = *smooth_xy;
                self.attr_dialog.smooth_z = *smooth_z;
                AttributeDialogOp::Chaos
            }
            AttributeKind::CurvatureMostPos {
                smooth_xy,
                smooth_z,
            } => {
                self.attr_dialog.smooth_xy = *smooth_xy;
                self.attr_dialog.smooth_z = *smooth_z;
                AttributeDialogOp::CurvatureMostPos
            }
            AttributeKind::CurvatureMostNeg {
                smooth_xy,
                smooth_z,
            } => {
                self.attr_dialog.smooth_xy = *smooth_xy;
                self.attr_dialog.smooth_z = *smooth_z;
                AttributeDialogOp::CurvatureMostNeg
            }
            AttributeKind::Custom {
                kernel_index,
                params,
                ..
            } => {
                self.attr_dialog.mojo_params = *params;
                AttributeDialogOp::CustomMojo(*kernel_index)
            }
        };
        self.open_attribute_dialog(op);
    }

    fn commit_dialog_numeric_buf(&mut self) {
        if let AttributeDialogFocus::NumericParam(slot) = self.attr_dialog.focus {
            if let Ok(val) = self.attr_dialog.numeric_buf.trim().parse::<f32>() {
                self.attr_dialog.apply_numeric_param(slot, val);
                self.refresh_attr_dialog_default_name();
            }
            self.attr_dialog.numeric_buf.clear();
            self.attr_dialog.focus = AttributeDialogFocus::None;
        }
    }

    /// Handle keyboard events while the Compute Attribute modal dialog is open.
    /// Returns `true` when the key was consumed so global shortcuts (1/2/3/4/r/m) don't fire while typing.
    pub fn handle_attribute_dialog_key(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.attr_dialog.open {
            return false;
        }
        let key = ev.keystroke.key.as_str();
        let ctrl = ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform;

        match key {
            "escape" => {
                if self.attr_dialog.focus != AttributeDialogFocus::None {
                    self.attr_dialog.focus = AttributeDialogFocus::None;
                    self.attr_dialog.numeric_buf.clear();
                } else {
                    self.attr_dialog.open = false;
                }
                return true;
            }
            "enter" | "return" => {
                if matches!(self.attr_dialog.focus, AttributeDialogFocus::NumericParam(_)) {
                    self.commit_dialog_numeric_buf();
                } else {
                    self.execute_attribute_dialog_async(window, cx);
                }
                return true;
            }
            "backspace" => {
                match self.attr_dialog.focus {
                    AttributeDialogFocus::OutputName => {
                        self.attr_dialog.output_name.pop();
                        self.attr_dialog.output_name_customized = true;
                    }
                    AttributeDialogFocus::NumericParam(_) => {
                        self.attr_dialog.numeric_buf.pop();
                    }
                    AttributeDialogFocus::None => {}
                }
                return true;
            }
            _ => {}
        }

        if ctrl {
            match key.to_ascii_lowercase().as_str() {
                "c" => {
                    let copied = match self.attr_dialog.focus {
                        AttributeDialogFocus::OutputName => Some(self.attr_dialog.output_name.clone()),
                        AttributeDialogFocus::NumericParam(_) => {
                            Some(self.attr_dialog.numeric_buf.clone())
                        }
                        AttributeDialogFocus::None => None,
                    };
                    if let Some(txt) = copied {
                        cx.write_to_clipboard(gpui::ClipboardItem::new_string(txt));
                    }
                    return true;
                }
                "v" => {
                    if let Some(txt) = cx.read_from_clipboard().and_then(|c| c.text()) {
                        match self.attr_dialog.focus {
                            AttributeDialogFocus::OutputName => {
                                for ch in txt.chars() {
                                    if (ch.is_ascii_graphic() || ch == ' ')
                                        && self.attr_dialog.output_name.len() < 48
                                    {
                                        self.attr_dialog.output_name.push(ch);
                                        self.attr_dialog.output_name_customized = true;
                                    }
                                }
                            }
                            AttributeDialogFocus::NumericParam(_) => {
                                for ch in txt.chars() {
                                    if (ch.is_ascii_digit() || ch == '.' || ch == '-')
                                        && self.attr_dialog.numeric_buf.len() < 12
                                    {
                                        self.attr_dialog.numeric_buf.push(ch);
                                    }
                                }
                            }
                            AttributeDialogFocus::None => {}
                        }
                    }
                    return true;
                }
                "u" => {
                    match self.attr_dialog.focus {
                        AttributeDialogFocus::OutputName => {
                            self.attr_dialog.output_name.clear();
                            self.attr_dialog.output_name_customized = true;
                        }
                        AttributeDialogFocus::NumericParam(_) => {
                            self.attr_dialog.numeric_buf.clear();
                        }
                        AttributeDialogFocus::None => {}
                    }
                    return true;
                }
                "a" => {
                    // Preserve field text on Ctrl+A (do not wipe); use Ctrl+U or Backspace to clear.
                    return true;
                }
                _ => {}
            }
        }

        if !ctrl {
            let typed = ev
                .keystroke
                .key_char
                .as_deref()
                .or_else(|| if key.len() == 1 { Some(key) } else { None });
            if let Some(s) = typed {
                match self.attr_dialog.focus {
                    AttributeDialogFocus::OutputName => {
                        for ch in s.chars() {
                            if ch.is_ascii_graphic() || ch == ' ' {
                                if self.attr_dialog.output_name.len() < 48 {
                                    self.attr_dialog.output_name.push(ch);
                                    self.attr_dialog.output_name_customized = true;
                                }
                            }
                        }
                    }
                    AttributeDialogFocus::NumericParam(_) => {
                        for ch in s.chars() {
                            if ch.is_ascii_digit() || ch == '.' || ch == '-' {
                                if self.attr_dialog.numeric_buf.len() < 12 {
                                    self.attr_dialog.numeric_buf.push(ch);
                                }
                            }
                        }
                    }
                    AttributeDialogFocus::None => {}
                }
            }
        }
        true
    }

    /// Execute the configured attribute from `self.attr_dialog` asynchronously on a worker thread,
    /// registering the resulting 3D seismic attribute volume(s) into `self.volumes` on completion.
    pub fn execute_attribute_dialog_async(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_dialog_numeric_buf();
        let d = self.attr_dialog.clone();

        let input_entry = self
            .volumes
            .get(d.input_volume_id)
            .cloned()
            .unwrap_or_else(|| self.volumes.active().clone());
        let input_name = input_entry.meta.name.clone();
        let store = input_entry.store.clone();
        let survey = store.survey().clone();
        let dt_ms = survey.z.step.max(1.0);

        let custom_name = match d.op {
            AttributeDialogOp::CustomMojo(ki) => self
                .engine
                .custom_kernels()
                .get(ki)
                .map(|k| k.name.as_str()),
            _ => None,
        };
        let out_name = {
            let t = d.output_name.trim();
            if t.is_empty() {
                d.default_output_name(&input_name, custom_name)
            } else {
                t.to_string()
            }
        };

        // Close modal right away so the user stays productive while computing in the background.
        self.attr_dialog.open = false;

        let cube_bytes = (survey.n_il() as u64)
            .saturating_mul(survey.n_xl() as u64)
            .saturating_mul(survey.n_z() as u64)
            .saturating_mul(4);
        let est_out_bytes = if d.op == AttributeDialogOp::GstDipSet {
            cube_bytes.saturating_mul(5)
        } else {
            cube_bytes
        };
        let stream_to_disk = match d.storage_target {
            AttributeStorageTarget::ProjectDisk => true,
            AttributeStorageTarget::RamMemory => false,
            AttributeStorageTarget::AutoSpill => self
                .project
                .should_auto_spill(est_out_bytes, self.volumes.derived_ram_bytes()),
        };

        match d.op {
            AttributeDialogOp::GstDipSet => {
                let cfg = DipConfig {
                    smooth_xy: d.smooth_xy,
                    smooth_z: d.smooth_z,
                    max_dip: d.gst_max_dip,
                };
                let (job_id, cancel) = self.begin_bg_job(
                    format!(
                        "Computing GST Dip '{}'{}",
                        out_name,
                        if stream_to_disk { " -> .sbrk" } else { "" }
                    ),
                    window,
                    cx,
                );
                let progress = self.active_job_progress(job_id);
                let cancel_bg = cancel.clone();
                let survey_bg = survey.clone();

                if stream_to_disk {
                    let base_id = self.volumes.next_volume_id();
                    let rels = [
                        self.project
                            .allocate_volume_rel_path(base_id, &format!("{out_name}_DipIL")),
                        self.project
                            .allocate_volume_rel_path(base_id + 1, &format!("{out_name}_DipXL")),
                        self.project
                            .allocate_volume_rel_path(base_id + 2, &format!("{out_name}_DipMag")),
                        self.project
                            .allocate_volume_rel_path(base_id + 3, &format!("{out_name}_Coherence")),
                        self.project
                            .allocate_volume_rel_path(base_id + 4, &format!("{out_name}_Chaos")),
                    ];
                    let abs_res: Result<Vec<std::path::PathBuf>, String> = rels
                        .iter()
                        .map(|r| self.project.resolve_rel_path(r))
                        .collect();
                    let Ok(abs_paths) = abs_res else {
                        self.finish_bg_job(job_id);
                        self.push_toast(
                            crate::state::ToastLevel::Error,
                            "Failed resolving project volume paths for GST Dip",
                        );
                        return;
                    };
                    let (tx, rx) =
                        async_channel::bounded::<Result<(BrickedGstDipSet, f32), String>>(1);
                    let progress_bg = progress.clone();
                    std::thread::spawn(move || {
                        let t0 = Instant::now();
                        let refs: [&std::path::Path; 5] = [
                            &abs_paths[0],
                            &abs_paths[1],
                            &abs_paths[2],
                            &abs_paths[3],
                            &abs_paths[4],
                        ];
                        let res = compute_gst_dip_set_to_sbrk(
                            store.as_ref(),
                            &cfg,
                            refs,
                            DEFAULT_BRICK_DIM,
                            Some(&cancel_bg),
                            progress_bg.as_deref(),
                        )
                        .map(|set| (set, t0.elapsed().as_secs_f32() * 1000.0));
                        let _ = tx.send_blocking(res);
                    });
                    let task = cx.spawn_in(window, async move |this, cx| {
                        if let Ok(res) = rx.recv().await {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(Ordering::Relaxed) {
                                    cx.notify();
                                    return;
                                }
                                match res {
                                    Ok((set, ms)) => {
                                        let prov = format!(
                                            "GST ({}x{}, max_dip={:.1}) from {}",
                                            d.smooth_xy, d.smooth_z, d.gst_max_dip, input_name
                                        );
                                        let lbl = set.dip_magnitude.storage_badge_label();
                                        let _il = this.volumes.upsert_with_backing(
                                            format!("{out_name}_DipIL"),
                                            VolumeRole::DipInline,
                                            &lbl,
                                            &prov,
                                            VolumeBacking::ProjectBricked {
                                                rel_path: rels[0].clone(),
                                            },
                                            Arc::new(set.dip_il),
                                        );
                                        let _xl = this.volumes.upsert_with_backing(
                                            format!("{out_name}_DipXL"),
                                            VolumeRole::DipCrossline,
                                            &lbl,
                                            &prov,
                                            VolumeBacking::ProjectBricked {
                                                rel_path: rels[1].clone(),
                                            },
                                            Arc::new(set.dip_xl),
                                        );
                                        let mag_id = this.volumes.upsert_with_backing(
                                            format!("{out_name}_DipMag"),
                                            VolumeRole::DipMagnitude,
                                            &lbl,
                                            &prov,
                                            VolumeBacking::ProjectBricked {
                                                rel_path: rels[2].clone(),
                                            },
                                            Arc::new(set.dip_magnitude),
                                        );
                                        let _coh = this.volumes.upsert_with_backing(
                                            format!("{out_name}_Coherence"),
                                            VolumeRole::StructureCoherence,
                                            &lbl,
                                            &prov,
                                            VolumeBacking::ProjectBricked {
                                                rel_path: rels[3].clone(),
                                            },
                                            Arc::new(set.coherence),
                                        );
                                        let _ch = this.volumes.upsert_with_backing(
                                            format!("{out_name}_Chaos"),
                                            VolumeRole::Attribute,
                                            &lbl,
                                            &prov,
                                            VolumeBacking::ProjectBricked {
                                                rel_path: rels[4].clone(),
                                            },
                                            Arc::new(set.chaos),
                                        );
                                        this.has_unsaved_changes = true;
                                        if d.activate_after_compute {
                                            this.select_volume(mag_id);
                                        }
                                        this.record_compute_duration("GST Dip (.sbrk)", ms);
                                        this.push_toast(
                                            crate::state::ToastLevel::Success,
                                            format!(
                                                "Streamed 5 GST volumes '{out_name}_*' to .sbrk in {ms:.0} ms"
                                            ),
                                        );
                                    }
                                    Err(err) => {
                                        this.push_toast(
                                            crate::state::ToastLevel::Error,
                                            format!("GST Dip compute failed: {err}"),
                                        );
                                    }
                                }
                                cx.notify();
                            });
                        }
                    });
                    self.set_bg_job_task(job_id, task);
                    return;
                }

                let (tx, rx) = async_channel::bounded::<(seis_attrib::DipVolumeSet, f32)>(1);
                std::thread::spawn(move || {
                    let t0 = Instant::now();
                    let input_brick = store.read_brick(TrcKeyZSampling::full(&survey_bg));
                    if cancel_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    let dip_set = compute_structure_tensor_dip(&input_brick, &cfg);
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send_blocking((dip_set, ms));
                });
                let task = cx.spawn_in(window, async move |this, cx| {
                    if let Ok((dip_set, ms)) = rx.recv().await {
                        let _ = this.update_in(cx, |this, _, cx| {
                            this.finish_bg_job(job_id);
                            if cancel.load(Ordering::Relaxed) {
                                cx.notify();
                                return;
                            }
                            let prov = format!(
                                "GST ({}x{}, max_dip={:.1}) from {}",
                                d.smooth_xy, d.smooth_z, d.gst_max_dip, input_name
                            );
                            let _il = this.volumes.upsert(
                                format!("{out_name}_DipIL"),
                                VolumeRole::DipInline,
                                "RAM GST",
                                &prov,
                                Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_il)),
                            );
                            let _xl = this.volumes.upsert(
                                format!("{out_name}_DipXL"),
                                VolumeRole::DipCrossline,
                                "RAM GST",
                                &prov,
                                Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_xl)),
                            );
                            let mag_id = this.volumes.upsert(
                                format!("{out_name}_DipMag"),
                                VolumeRole::DipMagnitude,
                                "RAM GST",
                                &prov,
                                Arc::new(InMemoryVolume::new(
                                    survey.clone(),
                                    dip_set.dip_magnitude,
                                )),
                            );
                            let _coh = this.volumes.upsert(
                                format!("{out_name}_Coherence"),
                                VolumeRole::StructureCoherence,
                                "RAM GST",
                                &prov,
                                Arc::new(InMemoryVolume::new(survey.clone(), dip_set.coherence)),
                            );
                            let _ch = this.volumes.upsert(
                                format!("{out_name}_Chaos"),
                                VolumeRole::Attribute,
                                "RAM GST",
                                &prov,
                                Arc::new(InMemoryVolume::new(survey, dip_set.chaos)),
                            );
                            this.has_unsaved_changes = true;
                            if d.activate_after_compute {
                                this.select_volume(mag_id);
                            }
                            this.push_toast(
                                crate::state::ToastLevel::Success,
                                format!("Created 5 GST volumes '{out_name}_*' in {ms:.0} ms"),
                            );
                            cx.notify();
                        });
                    }
                });
                self.set_bg_job_task(job_id, task);
                return;
            }
            AttributeDialogOp::DipSteeredMedian => {
                let (job_id, cancel) = self.begin_bg_job(
                    format!(
                        "Computing Dip-Steered Median '{}'{}",
                        out_name,
                        if stream_to_disk { " -> .sbrk" } else { "" }
                    ),
                    window,
                    cx,
                );
                let progress = self.active_job_progress(job_id);
                let cancel_bg = cancel.clone();
                let survey_bg = survey.clone();

                if stream_to_disk {
                    let next_id = self.volumes.next_volume_id();
                    let rel_path = self.project.allocate_volume_rel_path(next_id, &out_name);
                    let Ok(abs_path) = self.project.resolve_rel_path(&rel_path) else {
                        self.finish_bg_job(job_id);
                        return;
                    };
                    let (tx, rx) =
                        async_channel::bounded::<Result<(BrickedVolume, f32), String>>(1);
                    let progress_bg = progress.clone();
                    std::thread::spawn(move || {
                        let t0 = Instant::now();
                        let res = compute_dip_steered_median_to_sbrk(
                            store.as_ref(),
                            d.dsm_radius_xy,
                            &abs_path,
                            DEFAULT_BRICK_DIM,
                            Some(&cancel_bg),
                            progress_bg.as_deref(),
                        )
                        .map(|bv| (bv, t0.elapsed().as_secs_f32() * 1000.0));
                        let _ = tx.send_blocking(res);
                    });
                    let task = cx.spawn_in(window, async move |this, cx| {
                        if let Ok(res) = rx.recv().await {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(Ordering::Relaxed) {
                                    cx.notify();
                                    return;
                                }
                                match res {
                                    Ok((bv, ms)) => {
                                        let prov = format!(
                                            "Dip-Steered Median (r={}) from {}",
                                            d.dsm_radius_xy, input_name
                                        );
                                        let lbl = bv.storage_badge_label();
                                        let id = this.volumes.upsert_with_backing(
                                            out_name.clone(),
                                            VolumeRole::Attribute,
                                            lbl,
                                            prov,
                                            VolumeBacking::ProjectBricked { rel_path },
                                            Arc::new(bv),
                                        );
                                        this.has_unsaved_changes = true;
                                        if d.activate_after_compute {
                                            this.select_volume(id);
                                            this.primary_mapper.preset = ColormapPreset::SeismicRwb;
                                            this.primary_mapper.symmetric = true;
                                            this.auto_clip_primary();
                                            this.dirty_luts = true;
                                        }
                                        this.record_compute_duration("DSM (.sbrk)", ms);
                                        this.push_toast(
                                            crate::state::ToastLevel::Success,
                                            format!(
                                                "Streamed '{out_name}' to project .sbrk in {ms:.0} ms"
                                            ),
                                        );
                                    }
                                    Err(err) => {
                                        this.push_toast(
                                            crate::state::ToastLevel::Error,
                                            format!("Dip-Steered Median failed: {err}"),
                                        );
                                    }
                                }
                                cx.notify();
                            });
                        }
                    });
                    self.set_bg_job_task(job_id, task);
                    return;
                }

                let (tx, rx) = async_channel::bounded::<(seis_core::VolumeBrick, f32)>(1);
                std::thread::spawn(move || {
                    let t0 = Instant::now();
                    let input_brick = store.read_brick(TrcKeyZSampling::full(&survey_bg));
                    if cancel_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    let dip_set = compute_structure_tensor_dip(&input_brick, &DipConfig::default());
                    if cancel_bg.load(Ordering::Relaxed) {
                        return;
                    }
                    let filtered = dip_steered_median_filter(
                        &input_brick,
                        &dip_set.dip_il,
                        &dip_set.dip_xl,
                        d.dsm_radius_xy,
                    );
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send_blocking((filtered, ms));
                });
                let task = cx.spawn_in(window, async move |this, cx| {
                    if let Ok((filtered, ms)) = rx.recv().await {
                        let _ = this.update_in(cx, |this, _, cx| {
                            this.finish_bg_job(job_id);
                            if cancel.load(Ordering::Relaxed) {
                                cx.notify();
                                return;
                            }
                            let prov = format!(
                                "Dip-Steered Median (r={}) from {}",
                                d.dsm_radius_xy, input_name
                            );
                            let id = this.volumes.upsert(
                                out_name.clone(),
                                VolumeRole::Attribute,
                                "RAM DSM",
                                prov,
                                Arc::new(InMemoryVolume::new(survey, filtered)),
                            );
                            this.has_unsaved_changes = true;
                            if d.activate_after_compute {
                                this.select_volume(id);
                                this.primary_mapper.preset = ColormapPreset::SeismicRwb;
                                this.primary_mapper.symmetric = true;
                                this.auto_clip_primary();
                                this.dirty_luts = true;
                            }
                            this.push_toast(
                                crate::state::ToastLevel::Success,
                                format!("Created '{out_name}' in {ms:.0} ms"),
                            );
                            cx.notify();
                        });
                    }
                });
                self.set_bg_job_task(job_id, task);
                return;
            }
            _ => {}
        }

        // Standard single-volume AttributeKind (including Custom Mojo!) execution off UI thread
        let kind = match d.op {
            AttributeDialogOp::Envelope => AttributeKind::Envelope,
            AttributeDialogOp::RmsEnergy => AttributeKind::RmsEnergy {
                half_window: d.rms_half_window,
            },
            AttributeDialogOp::Sweetness => AttributeKind::Sweetness,
            AttributeDialogOp::RelativeAcousticImpedance => {
                AttributeKind::RelativeAcousticImpedance {
                    low_cut_hz: d.rai_low_cut_hz,
                }
            }
            AttributeDialogOp::Gsd => AttributeKind::Gsd {
                freq_hz: d.gsd_freq_hz,
                cycles: d.gsd_cycles,
                phase_deg: d.gsd_phase_deg,
                mode: d.gsd_mode,
                max_filter_len: d.gsd_max_filter_len,
            },
            AttributeDialogOp::Bandpass => AttributeKind::Bandpass {
                low_hz: d.bp_low_hz,
                high_hz: d.bp_high_hz,
            },
            AttributeDialogOp::InstantaneousFrequency => AttributeKind::InstantaneousFrequency,
            AttributeDialogOp::InstantaneousPhase => AttributeKind::InstantaneousPhase,
            AttributeDialogOp::ApparentPolarity => AttributeKind::ApparentPolarity,
            AttributeDialogOp::FirstDerivative => AttributeKind::FirstDerivative,
            AttributeDialogOp::SecondDerivative => AttributeKind::SecondDerivative,
            AttributeDialogOp::Similarity => AttributeKind::Similarity {
                il_stepout: d.sim_il_stepout,
                xl_stepout: d.sim_xl_stepout,
                z_half_window: d.sim_z_half_window,
            },
            AttributeDialogOp::DipGuidedVariance => AttributeKind::DipGuidedVariance {
                radius_xy: d.dip_var_radius_xy,
                z_half_window: d.dip_var_z_half_window,
            },
            AttributeDialogOp::Sobel => AttributeKind::Sobel {
                z_half_window: d.dip_var_z_half_window,
            },
            AttributeDialogOp::Chaos => AttributeKind::Chaos {
                smooth_xy: d.smooth_xy,
                smooth_z: d.smooth_z,
            },
            AttributeDialogOp::CurvatureMostPos => AttributeKind::CurvatureMostPos {
                smooth_xy: d.smooth_xy,
                smooth_z: d.smooth_z,
            },
            AttributeDialogOp::CurvatureMostNeg => AttributeKind::CurvatureMostNeg {
                smooth_xy: d.smooth_xy,
                smooth_z: d.smooth_z,
            },
            AttributeDialogOp::CustomMojo(ki) => {
                let Some(ck) = self.engine.custom_kernels().get(ki).cloned() else {
                    self.push_toast(
                        crate::state::ToastLevel::Warning,
                        "Selected Mojo kernel is no longer loaded",
                    );
                    return;
                };
                ck.to_attribute_kind(Some(d.mojo_params))
            }
            AttributeDialogOp::GstDipSet | AttributeDialogOp::DipSteeredMedian => unreachable!(),
        };

        let backend = self.engine.backend_arc();
        let kind_label = kind.display_name().to_string();
        let (job_id, cancel) = self.begin_bg_job(
            format!(
                "Computing {kind_label} -> '{out_name}'{}",
                if stream_to_disk { " (.sbrk)" } else { "" }
            ),
            window,
            cx,
        );
        let progress = self.active_job_progress(job_id);
        let cancel_bg = cancel.clone();
        let survey_bg = survey.clone();
        let kind_bg = kind.clone();

        enum AttrComputeOutcome {
            Disk(BrickedVolume, String),
            Ram(seis_core::VolumeBrick),
        }

        let disk_target: Option<(String, std::path::PathBuf)> = if stream_to_disk {
            let next_id = self.volumes.next_volume_id();
            let rel = self.project.allocate_volume_rel_path(next_id, &out_name);
            self.project
                .resolve_rel_path(&rel)
                .ok()
                .map(|abs| (rel, abs))
        } else {
            None
        };

        let (tx, rx) = async_channel::bounded::<Result<(AttrComputeOutcome, f32), String>>(1);
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let res = if let Some((rel, abs)) = disk_target {
                compute_attribute_to_sbrk(
                    store.as_ref(),
                    &backend,
                    &kind_bg,
                    dt_ms,
                    &abs,
                    DEFAULT_BRICK_DIM,
                    Some(&cancel_bg),
                    progress.as_deref(),
                )
                .map(|bv| AttrComputeOutcome::Disk(bv, rel))
            } else {
                let input_brick = store.read_brick(TrcKeyZSampling::full(&survey_bg));
                if cancel_bg.load(Ordering::Relaxed) {
                    return;
                }
                Ok(AttrComputeOutcome::Ram(
                    backend.compute_brick(&input_brick, &kind_bg, dt_ms),
                ))
            };
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking(res.map(|o| (o, ms)));
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(result) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok((outcome, ms)) => {
                            let role = match d.op {
                                AttributeDialogOp::Similarity
                                | AttributeDialogOp::DipGuidedVariance
                                | AttributeDialogOp::Sobel => VolumeRole::StructureCoherence,
                                AttributeDialogOp::CustomMojo(_) => VolumeRole::Custom,
                                _ => VolumeRole::Attribute,
                            };
                            let prov = format!("{} from {}", kind.display_name(), input_name);
                            let (id, suffix) = match outcome {
                                AttrComputeOutcome::Disk(bv, rel_path) => {
                                    let lbl = format!("MMAP {}³", bv.brick_dim());
                                    let id = this.volumes.upsert_with_backing(
                                        out_name.clone(),
                                        role,
                                        lbl,
                                        prov,
                                        VolumeBacking::ProjectBricked { rel_path },
                                        Arc::new(bv),
                                    );
                                    (id, " [disk .sbrk]")
                                }
                                AttrComputeOutcome::Ram(out_brick) => {
                                    let storage_lbl = match d.op {
                                        AttributeDialogOp::Gsd => "RAM GSD",
                                        AttributeDialogOp::CustomMojo(_) => "RAM MOJO",
                                        _ => "RAM ATTR",
                                    };
                                    let id = this.volumes.upsert_with_backing(
                                        out_name.clone(),
                                        role,
                                        storage_lbl,
                                        prov,
                                        VolumeBacking::Memory,
                                        Arc::new(InMemoryVolume::new(survey, out_brick)),
                                    );
                                    (id, " [RAM]")
                                }
                            };
                            this.has_unsaved_changes = true;
                            if d.activate_after_compute {
                                this.select_volume(id);
                                this.primary_mapper.preset = kind.default_colormap();
                                this.primary_mapper.symmetric = kind.is_symmetric();
                                this.auto_clip_primary();
                                this.dirty_luts = true;
                            }
                            this.record_compute_duration(kind.display_name(), ms);
                            this.push_toast(
                                crate::state::ToastLevel::Success,
                                format!(
                                    "Created '{out_name}' ({}){suffix} in {ms:.0} ms",
                                    kind.display_name()
                                ),
                            );
                        }
                        Err(err) => {
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                format!("Attribute compute failed: {err}"),
                            );
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Render the interactive **Compute Seismic Attribute** modal popover dialog.
    pub fn render_attribute_dialog(&self, cx: &mut Context<Self>) -> AnyElement {
        let d = &self.attr_dialog;
        let has_mojo = !self.engine.custom_kernels().is_empty();

        // Helper for a numeric parameter row with click-to-type box + (- / +) steppers
        let num_param_row = |slot: u8,
                             label: &'static str,
                             unit: &'static str,
                             cur_val: f32,
                             step: f32,
                             decimals: usize|
         -> AnyElement {
            let focused = d.focus == AttributeDialogFocus::NumericParam(slot);
            let display_str = if focused {
                format!("{}|", d.numeric_buf)
            } else if decimals == 0 {
                format!("{cur_val:.0}")
            } else {
                format!("{cur_val:.decimals$}")
            };
            let init_edit = if decimals == 0 {
                format!("{cur_val:.0}")
            } else {
                format!("{cur_val:.decimals$}")
            };
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.))
                .py(px(3.))
                .child(
                    div()
                        .text_size(px(11.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(if unit.is_empty() {
                            label.to_string()
                        } else {
                            format!("{label} ({unit})")
                        }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .child(
                            div()
                                .id(("ad-p-dn", slot as usize))
                                .w(px(26.))
                                .h(px(24.))
                                .rounded(px(5.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .border_1()
                                .border_color(c(BORDER_SUBTLE))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(12.))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.commit_dialog_numeric_buf();
                                        let live = this
                                            .attr_dialog
                                            .current_numeric_param(slot)
                                            .unwrap_or(cur_val);
                                        this.attr_dialog.apply_numeric_param(slot, live - step);
                                        this.refresh_attr_dialog_default_name();
                                        cx.notify();
                                    }),
                                )
                                .child("−"),
                        )
                        .child(
                            div()
                                .id(("ad-p-in", slot as usize))
                                .w(px(74.))
                                .h(px(24.))
                                .px(px(6.))
                                .rounded(px(5.))
                                .bg(c(0x0b0f17))
                                .border_1()
                                .border_color(if focused {
                                    c(ACCENT_BLUE)
                                } else {
                                    c(BORDER_STRONG)
                                })
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(11.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.commit_dialog_numeric_buf();
                                        this.attr_dialog.focus =
                                            AttributeDialogFocus::NumericParam(slot);
                                        this.attr_dialog.numeric_buf = init_edit.clone();
                                        cx.notify();
                                    }),
                                )
                                .child(display_str),
                        )
                        .child(
                            div()
                                .id(("ad-p-up", slot as usize))
                                .w(px(26.))
                                .h(px(24.))
                                .rounded(px(5.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .border_1()
                                .border_color(c(BORDER_SUBTLE))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(12.))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.commit_dialog_numeric_buf();
                                        let live = this
                                            .attr_dialog
                                            .current_numeric_param(slot)
                                            .unwrap_or(cur_val);
                                        this.attr_dialog.apply_numeric_param(slot, live + step);
                                        this.refresh_attr_dialog_default_name();
                                        cx.notify();
                                    }),
                                )
                                .child("+"),
                        ),
                )
                .into_any_element()
        };

        // 1. Input Seismic Volume Picker
        let mut vol_list = div().flex().flex_wrap().gap(px(5.));
        for entry in self.volumes.entries() {
            let vid = entry.meta.id;
            let selected = vid == d.input_volume_id;
            let badge = entry.meta.role.short_badge();
            let accent = entry.meta.role.accent_hex();
            let vname = entry.meta.name.clone();
            vol_list = vol_list.child(
                div()
                    .id(("ad-in-vol", vid.0))
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if selected {
                        c(BG_ACTIVE_TINT)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(move |s| {
                        if selected {
                            s.bg(c(BG_ACTIVE_TINT))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .border_1()
                    .border_color(if selected {
                        c(accent)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.commit_dialog_numeric_buf();
                            this.attr_dialog.input_volume_id = vid;
                            this.refresh_attr_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .px(px(4.))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(c(accent))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0x0b0e14))
                            .child(badge),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(if selected {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if selected {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .child(vname),
                    ),
            );
        }

        // 2. Family Tabs & Operator Selector
        let mut fam_row = div().flex().flex_wrap().gap(px(4.));
        let mut families = vec![
            AttributeDialogFamily::AmplitudeEnergy,
            AttributeDialogFamily::FrequencyWaveform,
            AttributeDialogFamily::GeometryContinuity,
            AttributeDialogFamily::Conditioning,
        ];
        if has_mojo {
            families.push(AttributeDialogFamily::CustomMojo);
        }
        for (fi, fam) in families.into_iter().enumerate() {
            let active = d.family == fam;
            fam_row = fam_row.child(
                div()
                    .id(("ad-fam", fi))
                    .px(px(8.))
                    .py(px(4.))
                    .rounded(px(5.))
                    .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                    .hover(move |s| {
                        if active {
                            s.bg(c(ACCENT_BLUE))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.commit_dialog_numeric_buf();
                            this.attr_dialog.family = fam;
                            if fam == AttributeDialogFamily::CustomMojo {
                                if !this.engine.custom_kernels().is_empty() {
                                    this.attr_dialog.op = AttributeDialogOp::CustomMojo(0);
                                    this.attr_dialog.mojo_params =
                                        this.engine.custom_kernels()[0].default_params();
                                }
                            } else if let Some(&first_op) =
                                AttributeDialogOp::ops_in_family(fam).first()
                            {
                                this.attr_dialog.op = first_op;
                            }
                            this.refresh_attr_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(fam.label()),
            );
        }

        let mut ops_row = div().flex().flex_wrap().gap(px(5.));
        if d.family == AttributeDialogFamily::CustomMojo {
            for (ki, ck) in self.engine.custom_kernels().iter().enumerate() {
                let op = AttributeDialogOp::CustomMojo(ki);
                let active = d.op == op;
                let kname = ck.name.clone();
                let defaults = ck.default_params();
                ops_row = ops_row.child(
                    div()
                        .id(("ad-op-mojo", ki))
                        .px(px(9.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(if active {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(BG_CONTROL)
                        })
                        .border_1()
                        .border_color(if active {
                            c(ACCENT_HORIZON)
                        } else {
                            c(BORDER_SUBTLE)
                        })
                        .cursor_pointer()
                        .text_size(px(11.))
                        .text_color(if active {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.commit_dialog_numeric_buf();
                                this.attr_dialog.op = op;
                                this.attr_dialog.mojo_params = defaults;
                                this.refresh_attr_dialog_default_name();
                                cx.notify();
                            }),
                        )
                        .child(kname),
                );
            }
        } else {
            for (oi, &op) in AttributeDialogOp::ops_in_family(d.family).iter().enumerate() {
                let active = d.op == op;
                ops_row = ops_row.child(
                    div()
                        .id(("ad-op", oi))
                        .px(px(9.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(if active {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(BG_CONTROL)
                        })
                        .hover(move |s| {
                            if active {
                                s.bg(c(BG_ACTIVE_TINT))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .border_1()
                        .border_color(if active {
                            c(ACCENT_INLINE)
                        } else {
                            c(BORDER_SUBTLE)
                        })
                        .cursor_pointer()
                        .text_size(px(11.))
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if active {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.commit_dialog_numeric_buf();
                                this.attr_dialog.op = op;
                                this.refresh_attr_dialog_default_name();
                                cx.notify();
                            }),
                        )
                        .child(op.label()),
                );
            }
        }

        // 3. Operator-specific Parameters Panel
        let mut params_box = div()
            .p(px(10.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child(d.op.description()),
            );

        match d.op {
            AttributeDialogOp::RmsEnergy => {
                params_box = params_box.child(num_param_row(
                    0,
                    "Half Window",
                    "samples",
                    d.rms_half_window as f32,
                    1.0,
                    0,
                ));
            }
            AttributeDialogOp::RelativeAcousticImpedance => {
                params_box = params_box.child(num_param_row(
                    0,
                    "Low-Cut Stabilization",
                    "Hz",
                    d.rai_low_cut_hz,
                    1.0,
                    0,
                ));
            }
            AttributeDialogOp::Bandpass => {
                params_box = params_box
                    .child(num_param_row(0, "Low Cutoff", "Hz", d.bp_low_hz, 2.0, 0))
                    .child(num_param_row(1, "High Cutoff", "Hz", d.bp_high_hz, 2.0, 0));
            }
            AttributeDialogOp::Gsd => {
                let is_corr = d.gsd_mode == GsdMode::Correlation;
                params_box = params_box
                    .child(
                        div()
                            .flex()
                            .gap(px(5.))
                            .py(px(2.))
                            .child(
                                div()
                                    .id("ad-gsd-corr")
                                    .flex_1()
                                    .py(px(4.))
                                    .rounded(px(5.))
                                    .bg(if is_corr {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .cursor_pointer()
                                    .flex()
                                    .justify_center()
                                    .text_size(px(10.5))
                                    .text_color(if is_corr {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.attr_dialog.gsd_mode = GsdMode::Correlation;
                                            this.refresh_attr_dialog_default_name();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Correlation (2× Vertical Res)"),
                            )
                            .child(
                                div()
                                    .id("ad-gsd-conv")
                                    .flex_1()
                                    .py(px(4.))
                                    .rounded(px(5.))
                                    .bg(if !is_corr {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .cursor_pointer()
                                    .flex()
                                    .justify_center()
                                    .text_size(px(10.5))
                                    .text_color(if !is_corr {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.attr_dialog.gsd_mode = GsdMode::Convolution;
                                            this.refresh_attr_dialog_default_name();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Convolution (Band-pass Env)"),
                            ),
                    )
                    .child(num_param_row(
                        0,
                        "Carrier Frequency",
                        "Hz",
                        d.gsd_freq_hz,
                        2.0,
                        0,
                    ))
                    .child(num_param_row(
                        1,
                        "Wavelet Cycles (Gabor Limit)",
                        "cycles",
                        d.gsd_cycles,
                        1.0,
                        1,
                    ))
                    .child(num_param_row(
                        2,
                        "Phase Rotation (+90° Pk-Tr / -90° Tr-Pk)",
                        "deg",
                        d.gsd_phase_deg,
                        15.0,
                        0,
                    ));
                if is_corr {
                    params_box = params_box.child(num_param_row(
                        3,
                        "Max Filter Length (0.5 = optimal)",
                        "λ",
                        d.gsd_max_filter_len,
                        0.1,
                        1,
                    ));
                }
            }
            AttributeDialogOp::Similarity => {
                params_box = params_box
                    .child(num_param_row(
                        0,
                        "Inline Stepout",
                        "traces",
                        d.sim_il_stepout as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        1,
                        "Crossline Stepout",
                        "traces",
                        d.sim_xl_stepout as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        2,
                        "Vertical Half-Window",
                        "samples",
                        d.sim_z_half_window as f32,
                        1.0,
                        0,
                    ));
            }
            AttributeDialogOp::DipGuidedVariance => {
                params_box = params_box
                    .child(num_param_row(
                        0,
                        "Lateral Aperture Radius",
                        "traces",
                        d.dip_var_radius_xy as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        1,
                        "Vertical Half-Window",
                        "samples",
                        d.dip_var_z_half_window as f32,
                        1.0,
                        0,
                    ));
            }
            AttributeDialogOp::Sobel => {
                params_box = params_box.child(num_param_row(
                    0,
                    "Vertical Half-Window",
                    "samples",
                    d.dip_var_z_half_window as f32,
                    1.0,
                    0,
                ));
            }
            AttributeDialogOp::Chaos
            | AttributeDialogOp::CurvatureMostPos
            | AttributeDialogOp::CurvatureMostNeg => {
                params_box = params_box
                    .child(num_param_row(
                        0,
                        "Lateral Smoothing Aperture",
                        "traces",
                        d.smooth_xy as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        1,
                        "Vertical Smoothing Aperture",
                        "samples",
                        d.smooth_z as f32,
                        1.0,
                        0,
                    ));
            }
            AttributeDialogOp::GstDipSet => {
                params_box = params_box
                    .child(num_param_row(
                        0,
                        "Tensor Lateral Smooth",
                        "traces",
                        d.smooth_xy as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        1,
                        "Tensor Vertical Smooth",
                        "samples",
                        d.smooth_z as f32,
                        1.0,
                        0,
                    ))
                    .child(num_param_row(
                        2,
                        "Max Allowed Dip",
                        "smp/trc",
                        d.gst_max_dip,
                        0.5,
                        1,
                    ));
            }
            AttributeDialogOp::DipSteeredMedian => {
                params_box = params_box.child(num_param_row(
                    0,
                    "Filter Radius XY",
                    "traces",
                    d.dsm_radius_xy as f32,
                    1.0,
                    0,
                ));
            }
            AttributeDialogOp::CustomMojo(ki) => {
                if let Some(ck) = self.engine.custom_kernels().get(ki) {
                    if ck.params.is_empty() {
                        params_box = params_box.child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_SECONDARY))
                                .child("No tunable parameters for this Mojo kernel."),
                        );
                    } else {
                        for (pi, p) in ck.params.iter().take(4).enumerate() {
                            let step = ((p.max - p.min) / 20.0).max(0.1);
                            let name_static: &'static str = match pi {
                                0 => "Param 1",
                                1 => "Param 2",
                                2 => "Param 3",
                                _ => "Param 4",
                            };
                            params_box = params_box.child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .text_color(c(ACCENT_HORIZON))
                                            .child(format!(
                                                "{} [{:.1}..{:.1}]",
                                                p.name, p.min, p.max
                                            )),
                                    )
                                    .child(num_param_row(
                                        pi as u8,
                                        name_static,
                                        "",
                                        d.mojo_params[pi],
                                        step,
                                        2,
                                    )),
                            );
                        }
                    }
                }
            }
            AttributeDialogOp::Envelope
            | AttributeDialogOp::Sweetness
            | AttributeDialogOp::InstantaneousFrequency
            | AttributeDialogOp::InstantaneousPhase
            | AttributeDialogOp::ApparentPolarity
            | AttributeDialogOp::FirstDerivative
            | AttributeDialogOp::SecondDerivative => {
                params_box = params_box.child(
                    div()
                        .text_size(px(11.))
                        .text_color(c(ACCENT_ZSLICE))
                        .child("Parameter-free analytic trace operator — ready to compute."),
                );
            }
        }

        // 4. Output Volume Name Input + Reset Default + Activate Toggle
        let name_focused = d.focus == AttributeDialogFocus::OutputName;
        let name_display = if name_focused {
            format!("{}|", d.output_name)
        } else if d.output_name.is_empty() {
            "(enter output volume name)".to_string()
        } else {
            d.output_name.clone()
        };

        let in_survey = self
            .volumes
            .get(d.input_volume_id)
            .map(|e| e.store.survey().clone())
            .unwrap_or_else(|| self.volume.survey().clone());
        let mvox = (in_survey.n_il() * in_survey.n_xl() * in_survey.n_z()) as f32 / 1_000_000.0;
        let est_cube_bytes = (in_survey.n_il() as u64)
            .saturating_mul(in_survey.n_xl() as u64)
            .saturating_mul(in_survey.n_z() as u64)
            .saturating_mul(4)
            .saturating_mul(if d.op == AttributeDialogOp::GstDipSet {
                5
            } else {
                1
            });
        let will_spill = match d.storage_target {
            AttributeStorageTarget::ProjectDisk => true,
            AttributeStorageTarget::RamMemory => false,
            AttributeStorageTarget::AutoSpill => self
                .project
                .should_auto_spill(est_cube_bytes, self.volumes.derived_ram_bytes()),
        };

        let storage_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("STORAGE:"),
                    )
                    .children(
                        [
                            AttributeStorageTarget::AutoSpill,
                            AttributeStorageTarget::ProjectDisk,
                            AttributeStorageTarget::RamMemory,
                        ]
                        .into_iter()
                        .enumerate()
                        .map(|(si, tgt)| {
                            let active = d.storage_target == tgt;
                            div()
                                .id(("ad-storage-tgt", si))
                                .px(px(7.))
                                .py(px(2.5))
                                .rounded(px(4.))
                                .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.))
                                .text_color(if active {
                                    rgb(0xffffff)
                                } else {
                                    c(TEXT_SECONDARY)
                                })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.attr_dialog.storage_target = tgt;
                                        cx.notify();
                                    }),
                                )
                                .child(tgt.label())
                        }),
                    ),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(if will_spill {
                        c(0x34d399)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .child(format!(
                        "{} -> {}",
                        format_bytes(est_cube_bytes),
                        if will_spill {
                            "stream .sbrk (low RAM)"
                        } else {
                            "in RAM"
                        }
                    )),
            );

        let output_section = div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(storage_row)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child(if d.op == AttributeDialogOp::GstDipSet {
                                "OUTPUT VOLUME PREFIX (CREATES 5 VOLUMES)"
                            } else {
                                "OUTPUT SEISMIC ATTRIBUTE VOLUME NAME"
                            }),
                    )
                    .child(
                        div()
                            .id("ad-reset-name")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.attr_dialog.output_name_customized = false;
                                    this.refresh_attr_dialog_default_name();
                                    cx.notify();
                                }),
                            )
                            .child("Reset Default"),
                    ),
            )
            .child(
                div()
                    .id("ad-out-name-input")
                    .h(px(32.))
                    .px(px(10.))
                    .rounded(px(6.))
                    .bg(c(0x0b0f17))
                    .border_1()
                    .border_color(if name_focused {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_STRONG)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.commit_dialog_numeric_buf();
                            this.attr_dialog.focus = AttributeDialogFocus::OutputName;
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if d.output_name.is_empty() && !name_focused {
                                c(TEXT_MUTED)
                            } else {
                                c(TEXT_PRIMARY)
                            })
                            .child(name_display),
                    )
                    .child(
                        div()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(if name_focused {
                                "Typing... (Enter to run)"
                            } else {
                                "Click to rename"
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .id("ad-activate-toggle")
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.attr_dialog.activate_after_compute =
                                        !this.attr_dialog.activate_after_compute;
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .w(px(14.))
                                    .h(px(14.))
                                    .rounded(px(3.))
                                    .bg(if d.activate_after_compute {
                                        c(ACCENT_WELL)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .border_1()
                                    .border_color(if d.activate_after_compute {
                                        c(ACCENT_WELL)
                                    } else {
                                        c(BORDER_STRONG)
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_size(px(10.))
                                    .text_color(rgb(0x0b0e14))
                                    .child(if d.activate_after_compute { "✓" } else { "" }),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("Activate output volume in viewport after compute"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .child(format!(
                                "{}×{}×{} ({mvox:.1}M vox) · {}",
                                in_survey.n_il(),
                                in_survey.n_xl(),
                                in_survey.n_z(),
                                self.engine.backend_name()
                            )),
                    ),
            );

        let will_overwrite = self
            .volumes
            .entries()
            .iter()
            .any(|e| e.meta.name.eq_ignore_ascii_case(d.output_name.trim()));
        // Modal dialog container (stops backdrop click propagation)
        let modal = div()
            .id("attr-compute-modal")
            .w(px(640.))
            .max_h(px(660.))
            .rounded(px(12.))
            .bg(c(BG_HEADER))
            .border_1()
            .border_color(if will_overwrite {
                c(0xf59e0b)
            } else {
                c(BORDER_STRONG)
            })
            .shadow_lg()
            .overflow_hidden()
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            // Header
            .child(
                div()
                    .px(px(16.))
                    .py(px(12.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon(Icon::Sliders, 15.0, ACCENT_BLUE))
                            .child(
                                div()
                                    .text_size(px(13.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Compute Seismic Attribute Volume"),
                            ),
                    )
                    .child(
                        div()
                            .id("ad-close-x")
                            .px(px(7.))
                            .py(px(2.))
                            .rounded(px(5.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(13.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.attr_dialog.open = false;
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            // Body
            .child(
                div()
                    .id("ad-scroll-body")
                    .overflow_y_scroll()
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(12.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("1. INPUT SEISMIC VOLUME"),
                            )
                            .child(vol_list),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("2. ATTRIBUTE OPERATOR"),
                            )
                            .child(fam_row)
                            .child(ops_row),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("3. PARAMETERS (CLICK NUMBER TO TYPE OR STEP)"),
                            )
                            .child(params_box),
                    )
                    .child(output_section),
            )
            // Footer
            .child(
                div()
                    .px(px(16.))
                    .py(px(11.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_MUTED))
                            .child("Creates a new 3D volume in Input Tree · Esc cancel · Enter run"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8.))
                            .child(
                                div()
                                    .id("ad-cancel-btn")
                                    .px(px(12.))
                                    .py(px(6.))
                                    .rounded(px(6.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .text_size(px(11.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.attr_dialog.open = false;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("ad-run-btn")
                                    .px(px(14.))
                                    .py(px(6.))
                                    .rounded(px(6.))
                                    .bg(c(ACCENT_BLUE))
                                    .hover(|s| s.bg(c(0x2563eb)))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            this.execute_attribute_dialog_async(window, cx);
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Bolt, 12.0, 0xffffff))
                                    .child(if d.op == AttributeDialogOp::GstDipSet {
                                        "Compute 5 Volumes"
                                    } else {
                                        "Compute & Create Volume"
                                    }),
                            ),
                    ),
            );

        // Backdrop overlay
        let _ = ACCENT_FAULT;
        div()
            .id("attr-dialog-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05070bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.attr_dialog.open = false;
                    cx.notify();
                }),
            )
            .child(modal)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_output_names_are_sensible_and_track_parameters() {
        let mut st = AttributeComputeDialogState::default();
        assert_eq!(
            st.default_output_name("Netherlands F3 Block (North Sea 3D) (Raw)", None),
            "F3_GSD_30Hz_3c_Corr"
        );
        st.gsd_freq_hz = 42.0;
        st.gsd_phase_deg = 90.0;
        assert_eq!(
            st.default_output_name("Netherlands F3 Block (North Sea 3D) (Raw)", None),
            "F3_GSD_42Hz_3c_+90deg_Corr"
        );
        st.op = AttributeDialogOp::RmsEnergy;
        st.rms_half_window = 8;
        assert_eq!(st.default_output_name("F3_DipMedian_r1", None), "F3_RMS_w8");
        st.op = AttributeDialogOp::Bandpass;
        st.bp_low_hz = 12.0;
        st.bp_high_hz = 55.0;
        assert_eq!(st.default_output_name("Survey_A (Raw)", None), "Survey_A_BP_12_55Hz");
    }
}
