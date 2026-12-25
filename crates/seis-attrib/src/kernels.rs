use std::sync::Arc;

use rayon::prelude::*;
use seis_core::{ColormapPreset, SliceAxis, SliceData, SurvInfo, VolumeBrick};
use seis_io::VolumeRole;
use seis_ops::{
    BackendKind, BrickKernel, BrickView, BrickViewMut, DisplayHints, EnumChoice, ExecutionHint,
    JobClass, KernelCtx, KernelMeta, OpError, OperatorCategory, OperatorDescriptor, OperatorId,
    OperatorRegistry, ParamMap, ParamSpec, ParamValue, PortSpec, SafetyTier, TilePattern,
};

use crate::backend::{ComputeBackend, RustCpuBackend};
use crate::dip::{
    DipConfig, compute_structure_tensor_dip, compute_structure_tensor_slopes_brick,
    dip_steered_median_filter,
};
use crate::geometry::compute_glcm_slice;
use crate::gpu_compute::WgpuComputeBackend;
use crate::spec::AttributeKind;
use crate::spectral::{
    GsdMode, IsaConfig, compute_gsd_rgb_fused_into, compute_isa_trace,
    compute_low_freq_shadow_brick,
};

type KindBuilderFn = fn(&ParamMap) -> AttributeKind;

/// Adapter wrapping any single-output [`AttributeKind`] evaluated on a [`ComputeBackend`]
/// (`RustCpuBackend` or `WgpuComputeBackend`) into a first-class [`BrickKernel`].
pub struct BuiltinAttrKernel {
    descriptor: OperatorDescriptor,
    backend_kind: BackendKind,
    backend_label: String,
    backend: Arc<dyn ComputeBackend>,
    build_kind: KindBuilderFn,
}

impl BuiltinAttrKernel {
    pub fn new(
        descriptor: OperatorDescriptor,
        backend_kind: BackendKind,
        backend: Arc<dyn ComputeBackend>,
        build_kind: KindBuilderFn,
    ) -> Self {
        let backend_label = backend.name().to_string();
        Self {
            descriptor,
            backend_kind,
            backend_label,
            backend,
            build_kind,
        }
    }
}

impl KernelMeta for BuiltinAttrKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        self.backend_kind
    }

    fn backend_label(&self) -> &str {
        &self.backend_label
    }
}

impl BrickKernel for BuiltinAttrKernel {
    type Prepared = AttributeKind;

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let kind = (self.build_kind)(params);
        let (il_pad, xl_pad, z_pad) = kind.stepout();
        if kind.needs_full_z() {
            TilePattern::TraceColumn { il_pad, xl_pad }
        } else if il_pad == 0 && xl_pad == 0 && z_pad == 0 {
            TilePattern::Pointwise
        } else {
            TilePattern::Stencil3D {
                il_pad,
                xl_pad,
                z_pad,
            }
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let resolved = params.resolve_against(&self.descriptor.params)?;
        Ok((self.build_kind)(&resolved))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let inp = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let out = outputs
            .first_mut()
            .ok_or_else(|| OpError::Validation("Missing output brick".into()))?;
        let brick = inp.to_owned_brick();
        let computed = self.backend.compute_brick(&brick, prepared, ctx.dt_ms());
        ctx.check_cancelled()?;
        if computed.data.len() != out.data.len() {
            return Err(OpError::BackendFault {
                backend: self.backend_label.clone(),
                code: -2,
                message: "Computed brick length mismatch".into(),
            });
        }
        out.data.copy_from_slice(&computed.data);
        Ok(())
    }
}

/// Multi-output 3D Gradient Structure Tensor Dip & Coherence [`BrickKernel`] producing all 5
/// cubes (`dip_il`, `dip_xl`, `dip_mag`, `coherence`, `chaos`) in a single out-of-core pass!
pub struct GstDipSetKernel {
    descriptor: OperatorDescriptor,
}

impl GstDipSetKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.gst_dip_set"),
                version: 1,
                name: "GST Dip, Coherence & Chaos (5 cubes)".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "3D Gradient Structure Tensor computing Inline Dip, Crossline Dip, Dip Magnitude, Coherence, and Chaos in a single pass.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled("dip_il", "DipIL", VolumeRole::DipInline, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("dip_xl", "DipXL", VolumeRole::DipCrossline, ColormapPreset::SeismicRwb, true),
                    PortSpec::volume_styled("dip_mag", "DipMag", VolumeRole::DipMagnitude, ColormapPreset::Turbo, false),
                    PortSpec::volume_styled("coherence", "Coherence", VolumeRole::StructureCoherence, ColormapPreset::Coherence, false),
                    PortSpec::volume_styled("chaos", "Chaos", VolumeRole::Attribute, ColormapPreset::Turbo, false),
                ],
                params: vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8).with_desc("Inline/crossline tensor smoothing radius (traces)"),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 4, 1, 16).with_desc("Vertical tensor smoothing radius (samples)"),
                    ParamSpec::float("max_dip", "Max Dip", 3.0, 0.5, 10.0).with_desc("Maximum structural dip clamp (samples/trace)"),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 6,
                    xl_pad: 6,
                    z_pad: 10,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Coherence,
                    symmetric: false,
                    role: VolumeRole::StructureCoherence,
                    accent_hex: Some(0x22d3ee),
                },
                aliases: vec!["gst_dip_set".into(), "dip_set".into(), "gst_dip".into()],
                doc: None,
            },
        }
    }
}

impl Default for GstDipSetKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for GstDipSetKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for GstDipSetKernel {
    type Prepared = DipConfig;

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let sxy = params.get_usize("smooth_xy", 2).clamp(1, 8);
        let sz = params.get_usize("smooth_z", 4).clamp(1, 16);
        TilePattern::Stencil3D {
            il_pad: sxy * 2 + 2,
            xl_pad: sxy * 2 + 2,
            z_pad: sz * 2 + 2,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        Ok(DipConfig {
            smooth_xy: r.get_usize("smooth_xy", 2).clamp(1, 8),
            smooth_z: r.get_usize("smooth_z", 4).clamp(1, 16),
            max_dip: r.get_f32("max_dip", 3.0).clamp(0.5, 10.0),
        })
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        if outputs.len() < 5 {
            return Err(OpError::Validation(
                "GST Dip Set requires 5 output bricks".into(),
            ));
        }
        let brick = inputs[0].to_owned_brick();
        let dip = compute_structure_tensor_dip(&brick, prepared);
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&dip.dip_il.data);
        outputs[1].data.copy_from_slice(&dip.dip_xl.data);
        outputs[2].data.copy_from_slice(&dip.dip_magnitude.data);
        outputs[3].data.copy_from_slice(&dip.coherence.data);
        outputs[4].data.copy_from_slice(&dip.chaos.data);
        Ok(())
    }
}

/// Structurally-oriented Dip-Steered Median noise filter [`BrickKernel`] accepting optional
/// precomputed `dip_il` and `dip_xl` inputs (or computing local GST dip per tile if omitted).
pub struct DipSteeredMedianKernel {
    descriptor: OperatorDescriptor,
}

impl DipSteeredMedianKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.dip_steered_median"),
                version: 1,
                name: "Dip-Steered Median Filter".into(),
                category: OperatorCategory::Structural,
                description: "Edge-preserving noise suppression filtering along local 3D structural dip.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![
                    PortSpec::volume("seismic", "Seismic"),
                    PortSpec::volume("dip_il", "Dip IL").optional_port(),
                    PortSpec::volume("dip_xl", "Dip XL").optional_port(),
                ],
                outputs: vec![PortSpec::volume_styled(
                    "filtered",
                    "DipMedian",
                    VolumeRole::Attribute,
                    ColormapPreset::PetrelRwb,
                    true,
                )],
                params: vec![
                    ParamSpec::int("radius_xy", "Spatial Radius", 1, 1, 3)
                        .with_desc("Lateral dip-steered filter half-width (traces)"),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 7,
                    xl_pad: 7,
                    z_pad: 10,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::PetrelRwb,
                    symmetric: true,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x60a5fa),
                },
                aliases: vec!["dip_steered_median".into(), "dip_filter".into()],
                doc: None,
            },
        }
    }
}

impl Default for DipSteeredMedianKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for DipSteeredMedianKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for DipSteeredMedianKernel {
    type Prepared = usize;

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let r = params.get_usize("radius_xy", 1).clamp(1, 3);
        let cfg = DipConfig::default();
        TilePattern::Stencil3D {
            il_pad: r + cfg.smooth_xy * 2 + 2,
            xl_pad: r + cfg.smooth_xy * 2 + 2,
            z_pad: (r * 3).max(cfg.smooth_z * 2 + 2),
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        Ok(r.get_usize("radius_xy", 1).clamp(1, 3))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let seismic = inputs[0].to_owned_brick();
        let filtered: VolumeBrick = if inputs.len() >= 3 {
            let dil = inputs[1].to_owned_brick();
            let dxl = inputs[2].to_owned_brick();
            dip_steered_median_filter(&seismic, &dil, &dxl, *prepared)
        } else {
            let dip = compute_structure_tensor_slopes_brick(&seismic, &DipConfig::default());
            ctx.check_cancelled()?;
            dip_steered_median_filter(&seismic, &dip.dip_il, &dip.dip_xl, *prepared)
        };
        outputs[0].data.copy_from_slice(&filtered.data);
        Ok(())
    }
}

fn single_desc(
    id: &str,
    name: &str,
    category: OperatorCategory,
    description: &str,
    role: VolumeRole,
    colormap: ColormapPreset,
    symmetric: bool,
    execution: ExecutionHint,
    params: Vec<ParamSpec>,
    aliases: &[&str],
) -> OperatorDescriptor {
    OperatorDescriptor {
        id: OperatorId::new(id),
        version: 1,
        name: name.into(),
        category,
        description: description.into(),
        safety_tier: SafetyTier::InterpretationEdit,
        job_class: JobClass::ComputeHeavy,
        inputs: vec![PortSpec::volume("seismic", "Seismic")],
        outputs: vec![PortSpec::volume_styled("out", name, role, colormap, symmetric)],
        params,
        execution,
        display: DisplayHints {
            colormap,
            symmetric,
            role,
            accent_hex: None,
        },
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        doc: None,
    }
}

fn build_envelope(_: &ParamMap) -> AttributeKind {
    AttributeKind::Envelope
}
fn build_rms(p: &ParamMap) -> AttributeKind {
    AttributeKind::RmsEnergy {
        half_window: p.get_usize("half_window", 6).clamp(1, 64),
    }
}
fn build_sweetness(_: &ParamMap) -> AttributeKind {
    AttributeKind::Sweetness
}
fn build_rai(p: &ParamMap) -> AttributeKind {
    AttributeKind::RelativeAcousticImpedance {
        low_cut_hz: p.get_f32("low_hz", 6.0).clamp(2.0, 25.0),
    }
}
fn build_inst_phase(_: &ParamMap) -> AttributeKind {
    AttributeKind::InstantaneousPhase
}
fn build_inst_freq(_: &ParamMap) -> AttributeKind {
    AttributeKind::InstantaneousFrequency
}
fn build_apparent_polarity(_: &ParamMap) -> AttributeKind {
    AttributeKind::ApparentPolarity
}
fn build_deriv1(_: &ParamMap) -> AttributeKind {
    AttributeKind::FirstDerivative
}
fn build_deriv2(_: &ParamMap) -> AttributeKind {
    AttributeKind::SecondDerivative
}
fn build_bandpass(p: &ParamMap) -> AttributeKind {
    let lo = p.get_f32("low_hz", 10.0).clamp(1.0, 120.0);
    let hi = p.get_f32("high_hz", 45.0).clamp(lo + 2.0, 125.0);
    AttributeKind::Bandpass {
        low_hz: lo,
        high_hz: hi,
    }
}
fn build_gsd(p: &ParamMap) -> AttributeKind {
    let mode = if p.get_bool("correlation", false)
        || p.get_str("mode", "convolution")
            .eq_ignore_ascii_case("correlation")
    {
        GsdMode::Correlation
    } else {
        GsdMode::Convolution
    };
    AttributeKind::Gsd {
        freq_hz: p.get_f32("freq_hz", 20.0).clamp(2.0, 125.0),
        cycles: p.get_f32("cycles", 3.0).clamp(1.0, 20.0),
        phase_deg: p.get_f32("phase_deg", 0.0).clamp(-180.0, 180.0),
        mode,
        max_filter_len: p.get_f32("max_filter_len", 0.5).clamp(0.0, 2.0),
    }
}
fn build_similarity(p: &ParamMap) -> AttributeKind {
    AttributeKind::Similarity {
        il_stepout: p.get_usize("il_stepout", 1).clamp(1, 4),
        xl_stepout: p.get_usize("xl_stepout", 1).clamp(1, 4),
        z_half_window: p.get_usize("half_window", 6).clamp(1, 32),
    }
}
fn build_dip_var(p: &ParamMap) -> AttributeKind {
    AttributeKind::DipGuidedVariance {
        radius_xy: p.get_usize("radius_xy", 1).clamp(1, 2),
        z_half_window: p.get_usize("half_window", 4).clamp(1, 24),
    }
}
fn build_sobel(p: &ParamMap) -> AttributeKind {
    AttributeKind::Sobel {
        z_half_window: p.get_usize("half_window", 2).clamp(0, 16),
    }
}
fn build_chaos(p: &ParamMap) -> AttributeKind {
    AttributeKind::Chaos {
        smooth_xy: p.get_usize("smooth_xy", 2).clamp(1, 8),
        smooth_z: p.get_usize("smooth_z", 4).clamp(1, 16),
    }
}
fn build_curv_pos(p: &ParamMap) -> AttributeKind {
    AttributeKind::CurvatureMostPos {
        smooth_xy: p.get_usize("smooth_xy", 2).clamp(1, 8),
        smooth_z: p.get_usize("smooth_z", 2).clamp(1, 16),
    }
}
fn build_curv_neg(p: &ParamMap) -> AttributeKind {
    AttributeKind::CurvatureMostNeg {
        smooth_xy: p.get_usize("smooth_xy", 2).clamp(1, 8),
        smooth_z: p.get_usize("smooth_z", 2).clamp(1, 16),
    }
}

fn all_single_attr_defs() -> Vec<(OperatorDescriptor, KindBuilderFn)> {
    vec![
        (
            single_desc(
                "seis.attrib.envelope",
                "Envelope (Hilbert)",
                OperatorCategory::AmplitudeEnergy,
                "Instantaneous amplitude sqrt(x² + H(x)²) highlighting bright spots and impedance contrasts.",
                VolumeRole::Attribute,
                ColormapPreset::Viridis,
                false,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![],
                &["envelope"],
            ),
            build_envelope,
        ),
        (
            single_desc(
                "seis.attrib.rms_energy",
                "RMS Energy",
                OperatorCategory::AmplitudeEnergy,
                "Sliding-window Root-Mean-Square seismic energy.",
                VolumeRole::Attribute,
                ColormapPreset::Viridis,
                false,
                ExecutionHint::Stencil3D { il_pad: 0, xl_pad: 0, z_pad: 6 },
                vec![ParamSpec::int("half_window", "Half Window", 6, 1, 64).with_unit("samples")],
                &["rms", "rms_energy"],
            ),
            build_rms,
        ),
        (
            single_desc(
                "seis.attrib.sweetness",
                "Sweetness (DHI)",
                OperatorCategory::AmplitudeEnergy,
                "Envelope / sqrt(|InstFreq|) highlighting high-amplitude, low-frequency sand channels & gas bright spots.",
                VolumeRole::Attribute,
                ColormapPreset::Viridis,
                false,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![],
                &["sweetness"],
            ),
            build_sweetness,
        ),
        (
            single_desc(
                "seis.attrib.rai",
                "Rel. Acoustic Impedance",
                OperatorCategory::AmplitudeEnergy,
                "Band-limited cumulative integration approximating relative acoustic impedance.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![ParamSpec::float("low_hz", "Low Cut", 6.0, 2.0, 25.0).with_unit("Hz")],
                &["rai", "relative_acoustic_impedance"],
            ),
            build_rai,
        ),
        (
            single_desc(
                "seis.attrib.inst_phase",
                "Instantaneous Phase",
                OperatorCategory::FrequencyWaveform,
                "Amplitude-independent reflector continuity phase in [-180°, +180°].",
                VolumeRole::Attribute,
                ColormapPreset::Spectrum,
                true,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![],
                &["inst_phase", "instantaneous_phase"],
            ),
            build_inst_phase,
        ),
        (
            single_desc(
                "seis.attrib.inst_freq",
                "Instantaneous Frequency",
                OperatorCategory::FrequencyWaveform,
                "Vertical derivative of unwrapped instantaneous phase (Hz) for low-frequency shadow detection.",
                VolumeRole::Attribute,
                ColormapPreset::Turbo,
                false,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![],
                &["inst_freq", "instantaneous_frequency"],
            ),
            build_inst_freq,
        ),
        (
            single_desc(
                "seis.attrib.apparent_polarity",
                "Apparent Polarity",
                OperatorCategory::FrequencyWaveform,
                "Signed envelope response preserving local peak/trough polarity identity.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![],
                &["apparent_polarity", "polarity"],
            ),
            build_apparent_polarity,
        ),
        (
            single_desc(
                "seis.attrib.deriv1",
                "First Derivative",
                OperatorCategory::FrequencyWaveform,
                "First vertical time derivative dx/dt sharpening zero crossings.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::Stencil3D { il_pad: 0, xl_pad: 0, z_pad: 2 },
                vec![],
                &["deriv1", "first_derivative"],
            ),
            build_deriv1,
        ),
        (
            single_desc(
                "seis.attrib.deriv2",
                "Second Derivative",
                OperatorCategory::FrequencyWaveform,
                "Second vertical derivative d²x/dt² emphasizing thin-bed waveform curvature.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::Stencil3D { il_pad: 0, xl_pad: 0, z_pad: 2 },
                vec![],
                &["deriv2", "second_derivative"],
            ),
            build_deriv2,
        ),
        (
            single_desc(
                "seis.attrib.bandpass",
                "Bandpass Filter",
                OperatorCategory::FrequencyWaveform,
                "Zero-phase cosine-tapered frequency-domain bandpass filter.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![
                    ParamSpec::float("low_hz", "Low Hz", 10.0, 1.0, 120.0).with_unit("Hz"),
                    ParamSpec::float("high_hz", "High Hz", 45.0, 4.0, 125.0).with_unit("Hz"),
                ],
                &["bandpass", "bp"],
            ),
            build_bandpass,
        ),
        (
            single_desc(
                "seis.attrib.gsd",
                "Spectral Decomposition (GSD / CWT)",
                OperatorCategory::FrequencyWaveform,
                "Generalized Spectral Decomposition isolating thin-bed tuning at target carrier frequency.",
                VolumeRole::Attribute,
                ColormapPreset::Viridis,
                false,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![
                    ParamSpec::float("freq_hz", "Frequency", 20.0, 2.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("cycles", "Wavelet Cycles", 3.0, 1.0, 20.0),
                    ParamSpec::float("phase_deg", "Phase Rotation", 0.0, -180.0, 180.0).with_unit("deg"),
                    ParamSpec::enumeration(
                        "mode",
                        "Mode",
                        "convolution",
                        vec![
                            EnumChoice::new("convolution", "Convolution"),
                            EnumChoice::new("correlation", "Correlation (2x Sharp)"),
                        ],
                    ),
                    ParamSpec::bool("correlation", "Correlation Mode", false).advanced(),
                    ParamSpec::float("max_filter_len", "Max Filter Len", 0.5, 0.0, 2.0).advanced(),
                ],
                &["gsd", "spectral", "spectral_decomposition", "spec_decomp"],
            ),
            build_gsd,
        ),
        (
            single_desc(
                "seis.attrib.similarity",
                "Similarity / Coherence",
                OperatorCategory::GeometryContinuity,
                "Multi-trace waveform similarity in [0, 1] highlighting faults and channel edges.",
                VolumeRole::StructureCoherence,
                ColormapPreset::Coherence,
                false,
                ExecutionHint::Stencil3D { il_pad: 1, xl_pad: 1, z_pad: 6 },
                vec![
                    ParamSpec::int("il_stepout", "IL Stepout", 1, 1, 4),
                    ParamSpec::int("xl_stepout", "XL Stepout", 1, 1, 4),
                    ParamSpec::int("half_window", "Z Half Window", 6, 1, 32),
                ],
                &["similarity", "coherence"],
            ),
            build_similarity,
        ),
        (
            single_desc(
                "seis.attrib.dip_guided_variance",
                "Dip-Guided Variance",
                OperatorCategory::GeometryContinuity,
                "1 - semblance computed strictly along local 3D structural dip to eliminate stair-stepping artifacts.",
                VolumeRole::StructureCoherence,
                ColormapPreset::Coherence,
                false,
                ExecutionHint::Stencil3D { il_pad: 6, xl_pad: 6, z_pad: 15 },
                vec![
                    ParamSpec::int("radius_xy", "Spatial Radius", 1, 1, 2),
                    ParamSpec::int("half_window", "Z Half Window", 4, 1, 24),
                ],
                &["dip_guided_variance", "dip_var"],
            ),
            build_dip_var,
        ),
        (
            single_desc(
                "seis.attrib.sobel",
                "Sobel 3D Edge",
                OperatorCategory::GeometryContinuity,
                "Normalized 3D seismic Sobel gradient magnitude sharpening faults, salt flanks, and channel margins.",
                VolumeRole::StructureCoherence,
                ColormapPreset::Coherence,
                false,
                ExecutionHint::Stencil3D { il_pad: 1, xl_pad: 1, z_pad: 2 },
                vec![ParamSpec::int("half_window", "Z Half Window", 2, 0, 16)],
                &["sobel", "sobel_3d"],
            ),
            build_sobel,
        ),
        (
            single_desc(
                "seis.attrib.chaos",
                "Chaos (Disorder)",
                OperatorCategory::GeometryContinuity,
                "Structure-tensor eigenvalue dispersion in [0, 1] delineating salt diapirs, gas chimneys, and chaotic slump zones.",
                VolumeRole::Attribute,
                ColormapPreset::Coherence,
                false,
                ExecutionHint::Stencil3D { il_pad: 6, xl_pad: 6, z_pad: 10 },
                vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 4, 1, 16),
                ],
                &["chaos"],
            ),
            build_chaos,
        ),
        (
            single_desc(
                "seis.attrib.curv_pos",
                "Curvature (Most Pos)",
                OperatorCategory::GeometryContinuity,
                "Most-positive 3D structural curvature highlighting anticlines, footwall highs, and ridges.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::Stencil3D { il_pad: 7, xl_pad: 7, z_pad: 8 },
                vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 2, 1, 16),
                ],
                &["curv_pos", "curvature_pos"],
            ),
            build_curv_pos,
        ),
        (
            single_desc(
                "seis.attrib.curv_neg",
                "Curvature (Most Neg)",
                OperatorCategory::GeometryContinuity,
                "Most-negative 3D structural curvature highlighting channels, synclines, and hanging-wall lows.",
                VolumeRole::Attribute,
                ColormapPreset::SeismicRwb,
                true,
                ExecutionHint::Stencil3D { il_pad: 7, xl_pad: 7, z_pad: 8 },
                vec![
                    ParamSpec::int("smooth_xy", "Spatial Smooth", 2, 1, 8),
                    ParamSpec::int("smooth_z", "Vertical Smooth", 2, 1, 16),
                ],
                &["curv_neg", "curvature_neg"],
            ),
            build_curv_neg,
        ),
    ]
}

/// Low-Frequency Shadow DHI ratio [`BrickKernel`] (`low_freq_gsd / (high_freq_gsd + eps)`)
/// highlighting hydrocarbon attenuation shadows beneath gas sands.
pub struct LowFreqShadowKernel {
    descriptor: OperatorDescriptor,
}

impl LowFreqShadowKernel {
    pub fn new() -> Self {
        Self {
            descriptor: single_desc(
                "seis.attrib.low_freq_shadow",
                "Low-Frequency Shadow (DHI)",
                OperatorCategory::FrequencyWaveform,
                "Ratio of low-frequency to high-frequency GSD energy highlighting attenuation shadows beneath gas sands.",
                VolumeRole::Attribute,
                ColormapPreset::Turbo,
                false,
                ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                vec![
                    ParamSpec::float("low_hz", "Low Frequency", 10.0, 2.0, 60.0).with_unit("Hz"),
                    ParamSpec::float("high_hz", "High Frequency", 30.0, 8.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("cycles", "Wavelet Cycles", 3.0, 1.0, 12.0),
                ],
                &["low_freq_shadow", "lf_shadow"],
            ),
        }
    }
}

impl Default for LowFreqShadowKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for LowFreqShadowKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for LowFreqShadowKernel {
    type Prepared = (f32, f32, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        let low = r.get_f32("low_hz", 10.0).clamp(2.0, 60.0);
        let high = r.get_f32("high_hz", 30.0).clamp(low + 2.0, 125.0);
        let cycles = r.get_f32("cycles", 3.0).clamp(1.0, 12.0);
        Ok((low, high, cycles))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let brick = inputs[0].to_owned_brick();
        let out = compute_low_freq_shadow_brick(&brick, ctx.dt_ms(), prepared.0, prepared.1, prepared.2);
        ctx.check_cancelled()?;
        outputs[0].data.copy_from_slice(&out.data);
        Ok(())
    }
}

/// Multi-output 3-frequency Generalized Spectral Decomposition RGB [`BrickKernel`] streaming
/// `Red (low Hz)`, `Green (mid Hz)`, and `Blue (high Hz)` spectral cubes in a single pass.
pub struct GsdSpectralRgbKernel {
    descriptor: OperatorDescriptor,
}

impl GsdSpectralRgbKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.gsd_rgb_cubes"),
                version: 1,
                name: "Spectral Decomposition — 3-Band RGB Cubes".into(),
                category: OperatorCategory::FrequencyWaveform,
                description: "Computes Red (low), Green (mid), and Blue (high) Generalized Spectral Decomposition 3D volumes in one pass.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled("red", "GSD_Red", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                    PortSpec::volume_styled("green", "GSD_Green", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                    PortSpec::volume_styled("blue", "GSD_Blue", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                ],
                params: vec![
                    ParamSpec::float("freq_r_hz", "Red Freq (Low)", 10.0, 2.0, 110.0).with_unit("Hz"),
                    ParamSpec::float("freq_g_hz", "Green Freq (Mid)", 22.0, 4.0, 120.0).with_unit("Hz"),
                    ParamSpec::float("freq_b_hz", "Blue Freq (High)", 38.0, 6.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("cycles", "Wavelet Cycles", 3.0, 1.0, 20.0),
                    ParamSpec::float("phase_deg", "Phase Rotation", 0.0, -180.0, 180.0).with_unit("deg"),
                    ParamSpec::enumeration(
                        "mode",
                        "Mode",
                        "convolution",
                        vec![
                            EnumChoice::new("convolution", "Convolution"),
                            EnumChoice::new("correlation", "Correlation (2x Sharp)"),
                        ],
                    ),
                    ParamSpec::float("max_filter_len", "Max Filter Len", 0.5, 0.0, 2.0).advanced(),
                ],
                execution: ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                display: DisplayHints {
                    colormap: ColormapPreset::Viridis,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0x38bdf8),
                },
                aliases: vec![
                    "gsd_rgb_cubes".into(),
                    "spectral_rgb_cubes".into(),
                    "spectral_decomposition_rgb".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for GsdSpectralRgbKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for GsdSpectralRgbKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for GsdSpectralRgbKernel {
    type Prepared = ([f32; 3], f32, f32, GsdMode, f32);

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        let freqs = [
            r.get_f32("freq_r_hz", 10.0).clamp(2.0, 125.0),
            r.get_f32("freq_g_hz", 22.0).clamp(2.0, 125.0),
            r.get_f32("freq_b_hz", 38.0).clamp(2.0, 125.0),
        ];
        let cycles = r.get_f32("cycles", 3.0).clamp(1.0, 20.0);
        let phase_deg = r.get_f32("phase_deg", 0.0).clamp(-180.0, 180.0);
        let mode = if r.get_str("mode", "convolution").eq_ignore_ascii_case("correlation") {
            GsdMode::Correlation
        } else {
            GsdMode::Convolution
        };
        let max_len = r.get_f32("max_filter_len", 0.5).clamp(0.0, 2.0);
        Ok((freqs, cycles, phase_deg, mode, max_len))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        if outputs.len() < 3 {
            return Err(OpError::Validation(
                "GSD RGB Cubes requires 3 output bricks".into(),
            ));
        }
        let (freqs, cycles, phase_deg, mode, max_len) = *prepared;
        let dt = ctx.dt_ms();
        let inp = &inputs[0];
        let (out0, rest) = outputs.split_at_mut(1);
        let (out1, out2) = rest.split_at_mut(1);
        compute_gsd_rgb_fused_into(
            inp.data,
            inp.layout.n_z,
            dt,
            freqs,
            cycles,
            phase_deg,
            mode,
            max_len,
            out0[0].data,
            out1[0].data,
            out2[0].data,
        );
        ctx.check_cancelled()?;
        Ok(())
    }
}

/// Multi-output 3D Gray-Level Co-Occurrence Matrix (GLCM) spatial texture [`BrickKernel`]
/// emitting `Energy`, `Homogeneity`, `Contrast`, and `Entropy` volumes on horizontal time slices.
pub struct GlcmTexture3DKernel {
    descriptor: OperatorDescriptor,
}

impl GlcmTexture3DKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.glcm_texture"),
                version: 1,
                name: "GLCM Seismic Texture (4 cubes)".into(),
                category: OperatorCategory::GeometryContinuity,
                description: "Computes 3D Gray-Level Co-Occurrence Matrix Energy, Homogeneity, Contrast, and Entropy cubes along horizontal horizons/Z-slices for seismic facies classification.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled("energy", "GLCM_Energy", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                    PortSpec::volume_styled("homogeneity", "GLCM_Homogeneity", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                    PortSpec::volume_styled("contrast", "GLCM_Contrast", VolumeRole::Attribute, ColormapPreset::Turbo, false),
                    PortSpec::volume_styled("entropy", "GLCM_Entropy", VolumeRole::Attribute, ColormapPreset::Turbo, false),
                ],
                params: vec![
                    ParamSpec::int("levels", "Quantization Levels", 16, 4, 32),
                    ParamSpec::int("window_radius", "Window Radius", 2, 1, 6).with_unit("traces"),
                ],
                execution: ExecutionHint::Stencil3D {
                    il_pad: 2,
                    xl_pad: 2,
                    z_pad: 0,
                },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xa78bfa),
                },
                aliases: vec!["glcm".into(), "glcm_texture".into()],
                doc: None,
            },
        }
    }
}

impl Default for GlcmTexture3DKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for GlcmTexture3DKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for GlcmTexture3DKernel {
    type Prepared = (usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let r = params.get_usize("window_radius", 2).clamp(1, 6);
        TilePattern::Stencil3D {
            il_pad: r,
            xl_pad: r,
            z_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        Ok((
            r.get_usize("levels", 16).clamp(4, 32),
            r.get_usize("window_radius", 2).clamp(1, 6),
        ))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        if outputs.len() < 4 {
            return Err(OpError::Validation(
                "GLCM Texture requires 4 output bricks".into(),
            ));
        }
        let (levels, radius) = *prepared;
        let inp = &inputs[0];
        let (n_il, n_xl, n_z) = (inp.layout.n_il, inp.layout.n_xl, inp.layout.n_z);
        let mut slice_vals = vec![0.0f32; n_il * n_xl];

        for z in 0..n_z {
            ctx.check_cancelled()?;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    slice_vals[il * n_xl + xl] = inp.get(il, xl, z);
                }
            }
            let slice = SliceData::new(SliceAxis::ZSlice, z, n_xl, n_il, slice_vals.clone());
            let tex = compute_glcm_slice(&slice, levels, radius);
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let sidx = il * n_xl + xl;
                    outputs[0].set(il, xl, z, tex.energy[sidx]);
                    outputs[1].set(il, xl, z, tex.homogeneity[sidx]);
                    outputs[2].set(il, xl, z, tex.contrast[sidx]);
                    outputs[3].set(il, xl, z, tex.entropy[sidx]);
                }
            }
        }
        Ok(())
    }
}

/// Windowless Instantaneous Spectral Analysis (ISA Matching Pursuit) [`BrickKernel`] producing
/// `Dominant Frequency (Hz)` and `Peak Spectral Amplitude` 3D cubes without window smearing.
pub struct IsaMatchingPursuitKernel {
    descriptor: OperatorDescriptor,
}

impl IsaMatchingPursuitKernel {
    pub fn new() -> Self {
        Self {
            descriptor: OperatorDescriptor {
                id: OperatorId::new("seis.attrib.isa_dominant_freq"),
                version: 1,
                name: "Spectral Decomposition — ISA Matching Pursuit (2 cubes)".into(),
                category: OperatorCategory::FrequencyWaveform,
                description: "Windowless Matching Pursuit Morlet spectral decomposition emitting Dominant Frequency (Hz) and Peak Spectral Amplitude cubes.".into(),
                safety_tier: SafetyTier::InterpretationEdit,
                job_class: JobClass::ComputeHeavy,
                inputs: vec![PortSpec::volume("seismic", "Seismic")],
                outputs: vec![
                    PortSpec::volume_styled("dominant_freq_hz", "ISA_DomFreq", VolumeRole::Attribute, ColormapPreset::Turbo, false),
                    PortSpec::volume_styled("peak_spectral_amp", "ISA_PeakAmp", VolumeRole::Attribute, ColormapPreset::Viridis, false),
                ],
                params: vec![
                    ParamSpec::float("min_freq_hz", "Min Freq", 6.0, 2.0, 60.0).with_unit("Hz"),
                    ParamSpec::float("max_freq_hz", "Max Freq", 70.0, 12.0, 125.0).with_unit("Hz"),
                    ParamSpec::float("freq_step_hz", "Freq Step", 4.0, 1.0, 15.0).with_unit("Hz"),
                    ParamSpec::float("cycles", "Atom Cycles", 3.0, 1.5, 10.0),
                    ParamSpec::int("max_atoms", "Max Atoms / Trace", 16, 4, 48),
                ],
                execution: ExecutionHint::TraceColumn { il_pad: 0, xl_pad: 0 },
                display: DisplayHints {
                    colormap: ColormapPreset::Turbo,
                    symmetric: false,
                    role: VolumeRole::Attribute,
                    accent_hex: Some(0xf59e0b),
                },
                aliases: vec![
                    "isa".into(),
                    "isa_dominant_freq".into(),
                    "spectral_decomposition_isa".into(),
                ],
                doc: None,
            },
        }
    }
}

impl Default for IsaMatchingPursuitKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelMeta for IsaMatchingPursuitKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }
}

impl BrickKernel for IsaMatchingPursuitKernel {
    type Prepared = IsaConfig;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::TraceColumn {
            il_pad: 0,
            xl_pad: 0,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let r = params.resolve_against(&self.descriptor.params)?;
        let f_min = r.get_f32("min_freq_hz", 6.0).clamp(2.0, 60.0);
        let f_max = r.get_f32("max_freq_hz", 70.0).clamp(f_min + 2.0, 125.0);
        Ok(IsaConfig {
            min_freq_hz: f_min,
            max_freq_hz: f_max,
            freq_step_hz: r.get_f32("freq_step_hz", 4.0).clamp(1.0, 15.0),
            cycles: r.get_f32("cycles", 3.0).clamp(1.5, 10.0),
            max_atoms: r.get_usize("max_atoms", 16).clamp(4, 48),
            residual_energy_ratio: 0.03,
        })
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        if outputs.len() < 2 {
            return Err(OpError::Validation(
                "ISA Matching Pursuit requires 2 output bricks".into(),
            ));
        }
        let inp = &inputs[0];
        let n_z = inp.layout.n_z;
        let dt_ms = ctx.dt_ms();
        let src = inp.data;
        let cancel = ctx.cancel;
        let (out0_slice, rest) = outputs.split_at_mut(1);
        let out_freq = &mut out0_slice[0];
        let out_amp = &mut rest[0];

        out_freq
            .data
            .par_chunks_mut(n_z)
            .zip(out_amp.data.par_chunks_mut(n_z))
            .enumerate()
            .try_for_each(|(ti, (dst_f, dst_a))| -> Result<(), OpError> {
                if ti % 16 == 0 && cancel.is_cancelled() {
                    return Err(OpError::Cancelled);
                }
                let in_tr = &src[ti * n_z..(ti + 1) * n_z];
                let gather = compute_isa_trace(in_tr, dt_ms, prepared);
                let n_freq = gather.freqs_hz.len();
                for z in 0..n_z {
                    let mut best_a = 0.0f32;
                    let mut best_f = 0.0f32;
                    let row = z * n_freq;
                    for fi in 0..n_freq {
                        let a = gather.amplitudes[row + fi];
                        if a > best_a {
                            best_a = a;
                            best_f = gather.freqs_hz[fi];
                        }
                    }
                    dst_f[z] = best_f;
                    dst_a[z] = best_a;
                }
                Ok(())
            })?;
        Ok(())
    }
}

/// Map any built-in [`AttributeKind`] (except `RawAmplitude` and legacy v1 `Custom`) into its
/// canonical [`OperatorId`] & typed [`ParamMap`] so live 2D/3D slicing evaluates directly through
/// [`OperatorRegistry`] (`RustCpu`, `WgpuCompute`, or hot-loaded `MojoCpu`/`MojoGpu` ABI v3!).
pub fn attribute_kind_to_operator_call(kind: &AttributeKind) -> Option<(&'static str, ParamMap)> {
    match kind {
        AttributeKind::RawAmplitude | AttributeKind::Custom { .. } => None,
        AttributeKind::Envelope => Some(("seis.attrib.envelope", ParamMap::new())),
        AttributeKind::InstantaneousPhase => Some(("seis.attrib.inst_phase", ParamMap::new())),
        AttributeKind::InstantaneousFrequency => Some(("seis.attrib.inst_freq", ParamMap::new())),
        AttributeKind::RmsEnergy { half_window } => Some((
            "seis.attrib.rms_energy",
            ParamMap::new().with("half_window", ParamValue::Int(*half_window as i64)),
        )),
        AttributeKind::Sweetness => Some(("seis.attrib.sweetness", ParamMap::new())),
        AttributeKind::RelativeAcousticImpedance { low_cut_hz } => Some((
            "seis.attrib.rai",
            ParamMap::new().with("low_hz", ParamValue::Float(*low_cut_hz)),
        )),
        AttributeKind::ApparentPolarity => {
            Some(("seis.attrib.apparent_polarity", ParamMap::new()))
        }
        AttributeKind::FirstDerivative => Some(("seis.attrib.deriv1", ParamMap::new())),
        AttributeKind::SecondDerivative => Some(("seis.attrib.deriv2", ParamMap::new())),
        AttributeKind::Bandpass { low_hz, high_hz } => Some((
            "seis.attrib.bandpass",
            ParamMap::new()
                .with("low_hz", ParamValue::Float(*low_hz))
                .with("high_hz", ParamValue::Float(*high_hz)),
        )),
        AttributeKind::Gsd {
            freq_hz,
            cycles,
            phase_deg,
            mode,
            max_filter_len,
        } => Some((
            "seis.attrib.gsd",
            ParamMap::new()
                .with("freq_hz", ParamValue::Float(*freq_hz))
                .with("cycles", ParamValue::Float(*cycles))
                .with("phase_deg", ParamValue::Float(*phase_deg))
                .with(
                    "mode",
                    ParamValue::Enum(
                        match mode {
                            GsdMode::Convolution => "convolution",
                            GsdMode::Correlation => "correlation",
                        }
                        .into(),
                    ),
                )
                .with(
                    "correlation",
                    ParamValue::Bool(matches!(mode, GsdMode::Correlation)),
                )
                .with("max_filter_len", ParamValue::Float(*max_filter_len)),
        )),
        AttributeKind::Similarity {
            il_stepout,
            xl_stepout,
            z_half_window,
        } => Some((
            "seis.attrib.similarity",
            ParamMap::new()
                .with("il_stepout", ParamValue::Int(*il_stepout as i64))
                .with("xl_stepout", ParamValue::Int(*xl_stepout as i64))
                .with("half_window", ParamValue::Int(*z_half_window as i64)),
        )),
        AttributeKind::DipGuidedVariance {
            radius_xy,
            z_half_window,
        } => Some((
            "seis.attrib.dip_guided_variance",
            ParamMap::new()
                .with("radius_xy", ParamValue::Int(*radius_xy as i64))
                .with("half_window", ParamValue::Int(*z_half_window as i64)),
        )),
        AttributeKind::Sobel { z_half_window } => Some((
            "seis.attrib.sobel",
            ParamMap::new().with("half_window", ParamValue::Int(*z_half_window as i64)),
        )),
        AttributeKind::Chaos {
            smooth_xy,
            smooth_z,
        } => Some((
            "seis.attrib.chaos",
            ParamMap::new()
                .with("smooth_xy", ParamValue::Int(*smooth_xy as i64))
                .with("smooth_z", ParamValue::Int(*smooth_z as i64)),
        )),
        AttributeKind::CurvatureMostPos {
            smooth_xy,
            smooth_z,
        } => Some((
            "seis.attrib.curv_pos",
            ParamMap::new()
                .with("smooth_xy", ParamValue::Int(*smooth_xy as i64))
                .with("smooth_z", ParamValue::Int(*smooth_z as i64)),
        )),
        AttributeKind::CurvatureMostNeg {
            smooth_xy,
            smooth_z,
        } => Some((
            "seis.attrib.curv_neg",
            ParamMap::new()
                .with("smooth_xy", ParamValue::Int(*smooth_xy as i64))
                .with("smooth_z", ParamValue::Int(*smooth_z as i64)),
        )),
    }
}

/// Register all 39 built-in Rust CPU seismic attribute, conditioning, texture, spectral,
/// structural, geobody & fault-likelihood [`BrickKernel`]s into `registry`.
pub fn register_builtin_attribute_kernels(registry: &OperatorRegistry) {
    let cpu: Arc<dyn ComputeBackend> = Arc::new(RustCpuBackend);
    for (desc, builder) in all_single_attr_defs() {
        registry.register_brick_kernel(Arc::new(BuiltinAttrKernel::new(
            desc,
            BackendKind::RustCpu,
            Arc::clone(&cpu),
            builder,
        )));
    }
    registry.register_brick_kernel(Arc::new(GstDipSetKernel::new()));
    registry.register_brick_kernel(Arc::new(DipSteeredMedianKernel::new()));
    registry.register_brick_kernel(Arc::new(LowFreqShadowKernel::new()));
    registry.register_brick_kernel(Arc::new(GsdSpectralRgbKernel::new()));
    registry.register_brick_kernel(Arc::new(GlcmTexture3DKernel::new()));
    registry.register_brick_kernel(Arc::new(IsaMatchingPursuitKernel::new()));
    crate::advanced_trace::register_phase1_trace_kernels(registry);
    crate::advanced_structural::register_phase2_structural_kernels(registry);
    crate::milestone1::register_milestone1_kernels(registry);
    crate::milestone3::register_milestone3_kernels(registry);
    crate::geobody_kernels::register_geobody_attribute_kernels(registry);
}

/// Register hardware-accelerated `wgpu` Compute Shader backends directly under the canonical
/// IDs (`rms_energy`, `envelope`, `similarity`, `gsd`) so `BackendPolicy::AutoFastest` /
/// `PreferGpu` selects them transparently!
pub fn register_wgpu_attribute_kernels(
    registry: &OperatorRegistry,
    wgpu_backend: Arc<WgpuComputeBackend>,
) {
    let gpu: Arc<dyn ComputeBackend> = wgpu_backend;
    let gpu_ids = [
        "seis.attrib.rms_energy",
        "seis.attrib.envelope",
        "seis.attrib.similarity",
        "seis.attrib.gsd",
    ];
    for (desc, builder) in all_single_attr_defs() {
        if gpu_ids.contains(&desc.id.as_str()) {
            registry.register_brick_kernel(Arc::new(BuiltinAttrKernel::new(
                desc,
                BackendKind::WgpuCompute,
                Arc::clone(&gpu),
                builder,
            )));
        }
    }
}
