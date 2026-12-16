use std::sync::atomic::Ordering;

use gpui::{Context, Window};
use seis_attrib::{AttributeKind, VolumeOpParams, execute_volume_op, resolve_volume_op};
use seis_io::{DEFAULT_BRICK_DIM, VolumeBacking, VolumeId, VolumeRole};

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
            Self::Gsd => "Spectral Decomp (GSD)",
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
    /// Stream any 3D attribute operator out-of-core to `.sbrk` on a background thread with live `%` progress.
    pub fn run_streaming_attribute_op(
        &mut self,
        op_key: &str,
        activate: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let in_entry = self.volumes.active().clone();
        let params = VolumeOpParams {
            operator: op_key.to_string(),
            ..Default::default()
        };
        let resolved = match resolve_volume_op(&params, &in_entry.meta.name) {
            Ok(r) => r,
            Err(e) => {
                self.push_toast(ToastLevel::Error, e);
                return;
            }
        };
        let (job_id, cancel) = self.begin_bg_job(
            format!("Streaming 3D {op_key} (.sbrk)"),
            window,
            cx,
        );
        let progress = self.active_job_progress(job_id);
        let (tx, rx) = async_channel::bounded::<Result<seis_attrib::VolumeOpResult, String>>(1);
        let store = in_entry.store.clone();
        let in_name = in_entry.meta.name.clone();
        let backend = self.engine.backend_arc();
        let sbrk_dir = self.project.volumes_dir();
        let cancel_bg = cancel.clone();

        std::thread::spawn(move || {
            let res = execute_volume_op(
                store.as_ref(),
                &in_name,
                &resolved,
                Some(backend),
                Some(&sbrk_dir),
                DEFAULT_BRICK_DIM,
                Some(cancel_bg.as_ref()),
                progress.as_deref(),
            );
            let _ = tx.send_blocking(res);
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(res) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        this.push_toast(ToastLevel::Warning, "Attribute compute cancelled");
                        cx.notify();
                        return;
                    }
                    match res {
                        Ok(done) => {
                            let mut primary_id: Option<VolumeId> = None;
                            let mut names = Vec::new();
                            for out in done.outputs {
                                let backing = out
                                    .sbrk_path
                                    .as_ref()
                                    .and_then(|p| p.file_name())
                                    .map(|f| VolumeBacking::ProjectBricked {
                                        rel_path: format!("volumes/{}", f.to_string_lossy()),
                                    })
                                    .unwrap_or(VolumeBacking::Memory);
                                let id = this.volumes.upsert_with_backing(
                                    out.name.clone(),
                                    out.role,
                                    out.storage_label,
                                    out.provenance,
                                    backing,
                                    out.store,
                                );
                                if primary_id.is_none() || out.role == VolumeRole::StructureCoherence {
                                    primary_id = Some(id);
                                }
                                names.push(out.name);
                            }
                            if activate && let Some(pid) = primary_id {
                                this.select_volume(pid);
                            }
                            this.has_unsaved_changes = true;
                            this.record_compute_duration(&done.operator_label, done.elapsed_ms);
                            this.push_toast(
                                ToastLevel::Success,
                                format!(
                                    "Computed {} ({:.0} ms)",
                                    names.join(", "),
                                    done.elapsed_ms
                                ),
                            );
                        }
                        Err(e) => {
                            this.push_toast(ToastLevel::Error, format!("Attribute failed: {e}"));
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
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
