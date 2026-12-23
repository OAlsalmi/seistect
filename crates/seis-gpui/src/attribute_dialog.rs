use gpui::{Context, Window};
use seis_attrib::AttributeKind;
use seis_runtime::{JobOrigin, OperatorRequest};

use crate::state::{SeisWorkstation, ToastLevel};

/// Concrete seismic attribute / volume operator selectable from Quick Actions or `Ctrl+K`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum AttributeDialogOp {
    Envelope,
    RmsEnergy,
    Sweetness,
    RelativeAcousticImpedance,
    Gsd,
    Bandpass,
    InstantaneousFrequency,
    InstantaneousPhase,
    ApparentPolarity,
    FirstDerivative,
    SecondDerivative,
    Similarity,
    DipGuidedVariance,
    Sobel,
    Chaos,
    CurvatureMostPos,
    CurvatureMostNeg,
    GstDipSet,
    DipSteeredMedian,
    CustomMojo(usize),
}

impl AttributeDialogOp {
    #[allow(dead_code)]
    pub fn operator_key(self) -> &'static str {
        match self {
            Self::Envelope => "envelope",
            Self::RmsEnergy => "rms",
            Self::Sweetness => "sweetness",
            Self::RelativeAcousticImpedance => "rai",
            Self::Gsd => "gsd",
            Self::Bandpass => "bandpass",
            Self::InstantaneousFrequency => "inst_freq",
            Self::InstantaneousPhase => "inst_phase",
            Self::ApparentPolarity => "apparent_polarity",
            Self::FirstDerivative => "deriv1",
            Self::SecondDerivative => "deriv2",
            Self::Similarity => "similarity",
            Self::DipGuidedVariance => "dip_guided_variance",
            Self::Sobel => "sobel",
            Self::Chaos => "chaos",
            Self::CurvatureMostPos => "curv_pos",
            Self::CurvatureMostNeg => "curv_neg",
            Self::GstDipSet => "gst_dip_set",
            Self::DipSteeredMedian => "dip_steered_median",
            Self::CustomMojo(_) => "envelope",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Envelope => "Envelope (Hilbert)",
            Self::RmsEnergy => "RMS Energy",
            Self::Sweetness => "Sweetness",
            Self::RelativeAcousticImpedance => "Rel. Acoustic Impedance",
            Self::Gsd => "Spectral Decomposition (GSD)",
            Self::Bandpass => "Bandpass Filter",
            Self::InstantaneousFrequency => "Instantaneous Freq",
            Self::InstantaneousPhase => "Instantaneous Phase",
            Self::ApparentPolarity => "Apparent Polarity",
            Self::FirstDerivative => "First Derivative",
            Self::SecondDerivative => "Second Derivative",
            Self::Similarity => "Similarity / Coherence",
            Self::DipGuidedVariance => "Dip-Guided Variance",
            Self::Sobel => "Sobel 3D Edge",
            Self::Chaos => "Chaos (Disorder)",
            Self::CurvatureMostPos => "Curvature (Most Pos)",
            Self::CurvatureMostNeg => "Curvature (Most Neg)",
            Self::GstDipSet => "GST Dip & Coherence (5 cubes)",
            Self::DipSteeredMedian => "Dip-Steered Median",
            Self::CustomMojo(_) => "Custom Mojo Kernel",
        }
    }
}

impl SeisWorkstation {
    /// Stream any 3D attribute operator out-of-core to `.sbrk` via the unified [`seis_runtime::RuntimeCatalog`]
    /// and multi-lane [`seis_runtime::JobManager`] (automatically picking Rust CPU, wgpu GPU, or hot-loaded
    /// Mojo ABI v3 according to `self.op_backend_policy`).
    pub fn run_streaming_attribute_op(
        &mut self,
        op_key: &str,
        activate: bool,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let req = OperatorRequest::new(op_key)
            .activate(activate)
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(req, JobOrigin::UserUi, None, None, cx) {
            self.push_toast(ToastLevel::Error, format!("Attribute failed: {err}"));
        }
    }

    /// Redirect legacy `open_attribute_dialog` triggers cleanly to the `Ctrl+K` Command Palette.
    pub fn open_attribute_dialog(&mut self, op: AttributeDialogOp) {
        self.cmd_palette_open = true;
        self.cmd_palette_query = op.label().to_string();
    }

    /// Redirect legacy `open_attribute_dialog_for_kind` triggers to the `Ctrl+K` Command Palette.
    pub fn open_attribute_dialog_for_kind(&mut self, kind: &AttributeKind) {
        self.cmd_palette_open = true;
        self.cmd_palette_query = kind.display_name().to_string();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_ops_map_to_valid_streaming_keys() {
        assert_eq!(AttributeDialogOp::GstDipSet.operator_key(), "gst_dip_set");
        assert_eq!(AttributeDialogOp::Sweetness.operator_key(), "sweetness");
        assert_eq!(AttributeDialogOp::Chaos.operator_key(), "chaos");
        assert_eq!(AttributeDialogOp::DipGuidedVariance.operator_key(), "dip_guided_variance");
    }
}
