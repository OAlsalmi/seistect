use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use gpui::{
    AnyElement, ClipboardItem, Context, InteractiveElement, IntoElement, MouseButton,
    ParentElement, StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_agent::{
    AgentCommand, DomainViewMut, LiveBridgeListener, LiveBridgeRequest, LiveBridgeResponse,
    LiveBridgeShutdown, MutationFlags, ProvenanceEntry, default_socket_path,
    render_section_probe_png, serve_connection,
};
use seis_attrib::{
    AttributeDag, AttributeEngine, AttributeKind, DipConfig, GsdMode,
    compute_structure_tensor_dip, dip_steered_median_filter,
};
use seis_core::{ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::run_autonomous_discovery_scan;
use seis_io::{InMemoryVolume, SharedVolume, VolumeId, VolumeRole};
use serde_json::json;

use crate::export_hub::render_image_to_rgba;
use crate::icons::{Icon, icon};
use crate::rgb_blend_dialog::{RgbProbeGeometry, RgbScalingMode, RgbSourceMode};
use crate::state::{RibbonTab, SeisWorkstation, ToastLevel};
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER,
    BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::{Map2DMode, VizWindowKind};

/// Single live IPC call forwarded from the background Unix-socket server thread to GPUI's UI thread.
pub struct IncomingBridgeCall {
    pub req: LiveBridgeRequest,
    pub reply_tx: mpsc::SyncSender<LiveBridgeResponse>,
}

/// Handle to the live desktop IPC listener thread.
///
/// Implements [`Drop`] so closing `seistect-gpui` immediately closes the IPC channel, wakes the
/// blocking `accept()` loop, unlinks the Unix socket or Windows TCP discovery file, and waits
/// briefly for the acceptor thread to exit cleanly.
pub struct LiveBridgeHandle {
    pub socket_path: PathBuf,
    pub endpoint_label: String,
    pub child_env: Vec<(String, String)>,
    pub init_error: Option<String>,
    pub call_tx: async_channel::Sender<IncomingBridgeCall>,
    shutdown: Option<LiveBridgeShutdown>,
    accept_done: Option<Arc<(Mutex<bool>, Condvar)>>,
}

fn pid_fallback_socket_path(default_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let stem = default_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("seistect-live");
    let ext = default_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("sock");
    let file_name = format!("{stem}-{pid}.{ext}");
    default_path
        .parent()
        .map(|p| p.join(&file_name))
        .unwrap_or_else(|| PathBuf::from(file_name))
}

fn validate_read_only_temp_output_path(path_str: &str) -> Result<PathBuf, String> {
    let raw = PathBuf::from(path_str);
    let temp_dir = std::env::temp_dir();
    let temp_canon = std::fs::canonicalize(&temp_dir).unwrap_or(temp_dir);

    let candidate = if raw.is_absolute() {
        raw
    } else {
        temp_canon.join(raw)
    };

    // Lexical normalization + canonicalizing the deepest existing ancestor prevents `..` or symlink escapes.
    let mut normalized = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(comp);
                }
            }
            other => normalized.push(other),
        }
    }
    let resolved = if let Ok(c) = std::fs::canonicalize(&normalized) {
        c
    } else if let Some(parent) = normalized.parent()
        && let Ok(pc) = std::fs::canonicalize(parent)
        && let Some(fname) = normalized.file_name()
    {
        pc.join(fname)
    } else {
        normalized
    };

    if !resolved.starts_with(&temp_canon) {
        return Err(format!(
            "Read-Only Lock is active: output_path '{}' must reside inside temp dir '{}'",
            path_str,
            temp_canon.display()
        ));
    }
    Ok(resolved)
}

impl LiveBridgeHandle {
    /// Bind the per-user live IPC socket/endpoint and spawn a zero-polling acceptor thread that delivers
    /// incoming agent requests directly into GPUI's async foreground receiver.
    /// If another SeisTect instance already owns the default endpoint, bind a per-PID fallback endpoint
    /// so embedded ACP harnesses in secondary windows still control their own window.
    pub fn spawn() -> (Self, async_channel::Receiver<IncomingBridgeCall>) {
        let default_path = default_socket_path();
        let (tx, rx) = async_channel::bounded::<IncomingBridgeCall>(64);
        let call_tx = tx.clone();

        let (socket_path, bind_res) = match LiveBridgeListener::bind(&default_path) {
            Ok(listener) => (default_path, Ok(listener)),
            Err(err) if err.kind() == std::io::ErrorKind::AddrInUse => {
                let fallback = pid_fallback_socket_path(&default_path);
                let res = LiveBridgeListener::bind(&fallback);
                (fallback, res)
            }
            Err(err) => (default_path, Err(err)),
        };

        match bind_res {
            Ok(listener) => {
                let endpoint_label = listener.display_endpoint();
                let child_env = listener.child_env_vars();
                let shutdown = listener.shutdown_handle();
                let shutdown_loop = shutdown.clone();
                let accept_done = Arc::new((Mutex::new(false), Condvar::new()));
                let done_loop = accept_done.clone();
                let _ = thread::Builder::new()
                    .name("seistect-ipc-server".into())
                    .spawn(move || {
                        loop {
                            let Ok(stream) = listener.accept() else {
                                break;
                            };
                            if shutdown_loop.is_shutdown() {
                                break;
                            }
                            let tx_conn = tx.clone();
                            // Handle each client connection on a lightweight worker so multiple agents
                            // never stall the acceptor loop.
                            let _ = thread::Builder::new()
                                .name("seistect-ipc-conn".into())
                                .spawn(move || {
                                    serve_connection(stream, |req| {
                                        let req_id = req.id;
                                        let (reply_tx, reply_rx) =
                                            mpsc::sync_channel::<LiveBridgeResponse>(1);
                                        if tx_conn
                                            .send_blocking(IncomingBridgeCall { req, reply_tx })
                                            .is_err()
                                        {
                                            return LiveBridgeResponse::err(
                                                req_id,
                                                "SeisTect desktop window is shutting down",
                                            );
                                        }
                                        reply_rx.recv().unwrap_or_else(|_| {
                                            LiveBridgeResponse::err(
                                                req_id,
                                                "SeisTect desktop dropped IPC reply channel",
                                            )
                                        })
                                    });
                                });
                        }
                        drop(listener);
                        let (lock, cvar) = &*done_loop;
                        if let Ok(mut finished) = lock.lock() {
                            *finished = true;
                            cvar.notify_all();
                        }
                    });

                (
                    Self {
                        socket_path,
                        endpoint_label,
                        child_env,
                        init_error: None,
                        call_tx,
                        shutdown: Some(shutdown),
                        accept_done: Some(accept_done),
                    },
                    rx,
                )
            }
            Err(err) => (
                Self {
                    endpoint_label: socket_path.display().to_string(),
                    socket_path,
                    child_env: Vec::new(),
                    init_error: Some(err.to_string()),
                    call_tx,
                    shutdown: None,
                    accept_done: None,
                },
                rx,
            ),
        }
    }

    pub fn is_listening(&self) -> bool {
        self.init_error.is_none()
    }
}

impl Drop for LiveBridgeHandle {
    fn drop(&mut self) {
        self.call_tx.close();
        if let Some(ref shutdown) = self.shutdown {
            shutdown.trigger();
        }
        if let Some(ref done) = self.accept_done {
            let (lock, cvar) = &**done;
            if let Ok(guard) = lock.lock() {
                let _ = cvar.wait_timeout_while(guard, Duration::from_millis(500), |&mut f| !f);
            }
        }
    }
}

impl SeisWorkstation {
    /// Handle an incoming real-time MCP agent command on the GPUI UI thread,
    /// mutate live state/GPU/tabs atomically, and reply immediately to the agent.
    pub fn handle_live_ipc_call(
        &mut self,
        call: IncomingBridgeCall,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let req_id = call.req.id;
        let actor = call.req.actor.clone();
        let cmd = call.req.command;
        let cmd_name = cmd.name();
        let is_mutating = cmd.is_mutating();
        let t0 = Instant::now();

        if self.agent_read_only && is_mutating {
            let msg = format!(
                "Desktop workspace is in Read-Only Lock — cannot execute mutating command '{cmd_name}'. Unlock 'MCP Live' in the SeisTect header to allow live mutations."
            );
            let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, msg));
            return;
        }
        if self.agent_read_only {
            let check_path = match &cmd {
                AgentCommand::CaptureLiveViewport { output_path } => Some(output_path.as_str()),
                AgentCommand::RenderVisualProbe { output_path, .. } => Some(output_path.as_str()),
                _ => None,
            };
            if let Some(p) = check_path
                && let Err(msg) = validate_read_only_temp_output_path(p)
            {
                let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, msg));
                return;
            }
        }

        // Offload heavy full-cube agent compute commands off the GPUI UI thread so live
        // co-presence never freezes the 3D viewport while the agent scans the volume.
        match &cmd {
            AgentCommand::ComputeDipVolumes => {
                let store = self.volumes.primary_raw().store.clone();
                let survey = store.survey().clone();
                let (job_id, cancel) = self.begin_bg_job(
                    format!("[{actor}] Computing 3D GST Dip volumes"),
                    window,
                    cx,
                );
                let (tx, rx) = async_channel::bounded::<(seis_attrib::DipVolumeSet, f32)>(1);
                let reply_tx = call.reply_tx;
                let s_bg = survey.clone();
                thread::spawn(move || {
                    let t_bg = Instant::now();
                    let brick = store.read_brick(TrcKeyZSampling::full(&s_bg));
                    let dip = compute_structure_tensor_dip(&brick, &DipConfig::default());
                    let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send_blocking((dip, ms));
                });
                cx.spawn_in(window, async move |this, cx| {
                    match rx.recv().await {
                        Ok((dip, ms)) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                                    let _ = reply_tx.send(LiveBridgeResponse::err(
                                        req_id,
                                        "Cancelled by desktop user",
                                    ));
                                    cx.notify();
                                    return;
                                }
                                let il_id = this.register_or_spill_volume(
                                    "Dip Inline (GST)",
                                    VolumeRole::DipInline,
                                    "RAM GST",
                                    "3D Structure Tensor",
                                    InMemoryVolume::new(survey.clone(), dip.dip_il),
                                );
                                let xl_id = this.register_or_spill_volume(
                                    "Dip Crossline (GST)",
                                    VolumeRole::DipCrossline,
                                    "RAM GST",
                                    "3D Structure Tensor",
                                    InMemoryVolume::new(survey.clone(), dip.dip_xl),
                                );
                                let mag_id = this.register_or_spill_volume(
                                    "Dip Magnitude (GST)",
                                    VolumeRole::DipMagnitude,
                                    "RAM GST",
                                    "3D Structure Tensor",
                                    InMemoryVolume::new(survey.clone(), dip.dip_magnitude),
                                );
                                let coh_id = this.register_or_spill_volume(
                                    "Structure Coherence (GST)",
                                    VolumeRole::StructureCoherence,
                                    "RAM GST",
                                    "3D Structure Tensor",
                                    InMemoryVolume::new(survey, dip.coherence),
                                );
                                this.agent_ops_count += 1;
                                this.record_compute_duration("GST Dip (Agent)", ms);
                                this.push_agent_provenance(
                                    &actor,
                                    "compute_dip_volumes",
                                    format!("Computed 4 GST Dip/Coherence volumes in {ms:.0} ms"),
                                    ms,
                                );
                                this.sync_after_agent_mutation(
                                    MutationFlags {
                                        volumes_changed: true,
                                        ..Default::default()
                                    },
                                    "compute_dip_volumes",
                                    true,
                                );
                                let _ = reply_tx.send(LiveBridgeResponse::ok(
                                    req_id,
                                    json!({
                                        "dip_il_id": il_id.0,
                                        "dip_xl_id": xl_id.0,
                                        "dip_mag_id": mag_id.0,
                                        "coherence_id": coh_id.0,
                                        "elapsed_ms": ms,
                                    }),
                                ));
                                cx.notify();
                            });
                        }
                        Err(_) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                cx.notify();
                            });
                            let _ = reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                "GST Dip background worker terminated unexpectedly",
                            ));
                        }
                    }
                })
                .detach();
                cx.notify();
                return;
            }
            AgentCommand::RunDiscoveryScan => {
                let store = self.volumes.primary_raw().store.clone();
                let survey = store.survey().clone();
                let horizons = self.horizons.clone();
                let wells = self.wells.clone();
                let (job_id, cancel) = self.begin_bg_job(
                    format!("[{actor}] Autonomous Discovery Scan"),
                    window,
                    cx,
                );
                let (tx, rx) = async_channel::bounded::<(seis_interp::DiscoveryScanResult, f32)>(1);
                let reply_tx = call.reply_tx;
                thread::spawn(move || {
                    let t_bg = Instant::now();
                    let brick = store.read_brick(TrcKeyZSampling::full(&survey));
                    let scan = run_autonomous_discovery_scan(&brick, &survey, &horizons, &wells);
                    let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                    let _ = tx.send_blocking((scan, ms));
                });
                cx.spawn_in(window, async move |this, cx| {
                    match rx.recv().await {
                        Ok((scan, ms)) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                                    let _ = reply_tx.send(LiveBridgeResponse::err(
                                        req_id,
                                        "Cancelled by desktop user",
                                    ));
                                    cx.notify();
                                    return;
                                }
                                this.geobodies = scan.geobodies;
                                this.hypotheses = scan.hypotheses;
                                this.agent_ops_count += 1;
                                this.record_compute_duration("Discovery Scan (Agent)", ms);
                                this.push_agent_provenance(
                                    &actor,
                                    "run_discovery_scan",
                                    format!(
                                        "Emitted {} proposed hypotheses + {} geobodies in {ms:.0} ms",
                                        this.hypotheses.len(),
                                        this.geobodies.len()
                                    ),
                                    ms,
                                );
                                this.sync_after_agent_mutation(
                                    MutationFlags {
                                        geobodies_changed: true,
                                        hypotheses_changed: true,
                                        ..Default::default()
                                    },
                                    "run_discovery_scan",
                                    true,
                                );
                                let _ = reply_tx.send(LiveBridgeResponse::ok(
                                    req_id,
                                    json!({
                                        "hypotheses": &this.hypotheses,
                                        "geobody_count": this.geobodies.len(),
                                        "elapsed_ms": ms,
                                    }),
                                ));
                                cx.notify();
                            });
                        }
                        Err(_) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                cx.notify();
                            });
                            let _ = reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                "Discovery scan background worker terminated unexpectedly",
                            ));
                        }
                    }
                })
                .detach();
                cx.notify();
                return;
            }
            AgentCommand::ComputeSweetnessDag => {
                let store = self.volumes.primary_raw().store.clone();
                let survey = store.survey().clone();
                let (job_id, cancel) = self.begin_bg_job(
                    format!("[{actor}] Computing Sweetness (DAG)"),
                    window,
                    cx,
                );
                let (tx, rx) =
                    async_channel::bounded::<Result<(seis_core::VolumeBrick, f32), String>>(1);
                let reply_tx = call.reply_tx;
                let s_bg = survey.clone();
                thread::spawn(move || {
                    let t_bg = Instant::now();
                    let brick = store.read_brick(TrcKeyZSampling::full(&s_bg));
                    let dag = AttributeDag::preset_sweetness("raw");
                    let mut map = std::collections::HashMap::new();
                    map.insert("raw".to_string(), &brick);
                    let mut engine = AttributeEngine::default();
                    let res = dag
                        .execute(&map, s_bg.z.step, &mut engine)
                        .map(|out| (out, t_bg.elapsed().as_secs_f32() * 1000.0));
                    let _ = tx.send_blocking(res);
                });
                cx.spawn_in(window, async move |this, cx| {
                    match rx.recv().await {
                        Ok(Ok((out, ms))) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                                    let _ = reply_tx.send(LiveBridgeResponse::err(
                                        req_id,
                                        "Cancelled by desktop user",
                                    ));
                                    cx.notify();
                                    return;
                                }
                                let id = this.register_or_spill_volume(
                                    "Sweetness (DAG)",
                                    VolumeRole::Attribute,
                                    "RAM DAG",
                                    "Envelope / sqrt(|InstFreq|)",
                                    InMemoryVolume::new(survey, out),
                                );
                                this.agent_ops_count += 1;
                                this.record_compute_duration("Sweetness (Agent)", ms);
                                this.push_agent_provenance(
                                    &actor,
                                    "compute_sweetness_dag",
                                    format!("Computed Sweetness volume (id={}) in {ms:.1} ms", id.0),
                                    ms,
                                );
                                this.sync_after_agent_mutation(
                                    MutationFlags {
                                        volumes_changed: true,
                                        ..Default::default()
                                    },
                                    "compute_sweetness_dag",
                                    true,
                                );
                                let _ = reply_tx.send(LiveBridgeResponse::ok(
                                    req_id,
                                    json!({ "volume_id": id.0, "elapsed_ms": ms }),
                                ));
                                cx.notify();
                            });
                        }
                        Ok(Err(err)) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                cx.notify();
                            });
                            let _ = reply_tx.send(LiveBridgeResponse::err(req_id, err));
                        }
                        Err(_) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                cx.notify();
                            });
                            let _ = reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                "Sweetness background worker terminated unexpectedly",
                            ));
                        }
                    }
                })
                .detach();
                cx.notify();
                return;
            }
            AgentCommand::ComputeAttributeVolume {
                input_volume_id,
                operator,
                output_name,
                activate,
                half_window,
                low_hz,
                high_hz,
                freq_hz,
                cycles,
                phase_deg,
                correlation,
                max_filter_len,
                il_stepout,
                xl_stepout,
                radius_xy,
                smooth_xy,
                smooth_z,
                max_dip,
            } => {
                let in_entry = match *input_volume_id {
                    Some(id) => match self.volumes.get(VolumeId(id)) {
                        Some(e) => e.clone(),
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("Input VolumeId({id}) not found"),
                            ));
                            return;
                        }
                    },
                    None => self.volumes.active().clone(),
                };
                let s = in_entry.store.survey().clone();
                let dt_ms = s.z.step.max(1.0);
                let op_lc = operator.to_ascii_lowercase();
                let in_name = in_entry.meta.name.clone();
                let pfx = if in_name.contains("F3") {
                    "F3".to_string()
                } else {
                    in_name
                        .split('(')
                        .next()
                        .unwrap_or("Seis")
                        .trim()
                        .replace(' ', "_")
                };
                let output_name_c = output_name.clone();
                let activate_c = *activate;
                let (half_window, low_hz, high_hz, freq_hz, cycles, phase_deg, correlation) = (
                    *half_window,
                    *low_hz,
                    *high_hz,
                    *freq_hz,
                    *cycles,
                    *phase_deg,
                    *correlation,
                );
                let (max_filter_len, il_stepout, xl_stepout, radius_xy, smooth_xy, smooth_z, max_dip) = (
                    *max_filter_len,
                    *il_stepout,
                    *xl_stepout,
                    *radius_xy,
                    *smooth_xy,
                    *smooth_z,
                    *max_dip,
                );

                enum BgAttrResult {
                    GstDipSet {
                        base: String,
                        prov: String,
                        dip: seis_attrib::DipVolumeSet,
                        ms: f32,
                    },
                    Single {
                        name: String,
                        role: VolumeRole,
                        storage_tag: &'static str,
                        prov: String,
                        op_label: String,
                        default_cmap: &'static str,
                        symmetric: bool,
                        brick: seis_core::VolumeBrick,
                        ms: f32,
                    },
                }

                // Validate operator eagerly before spawning background thread.
                let single_spec = if op_lc == "gst_dip_set"
                    || op_lc == "dip_set"
                    || op_lc == "dip_steered_median"
                    || op_lc == "dip_filter"
                {
                    None
                } else {
                    let parsed = match op_lc.as_str() {
                        "envelope" => Ok((AttributeKind::Envelope, "Envelope".to_string(), VolumeRole::Attribute)),
                        "rms" | "rms_energy" => {
                            let hw = half_window.unwrap_or(6).clamp(1, 64);
                            Ok((AttributeKind::RmsEnergy { half_window: hw }, format!("RMS_w{hw}"), VolumeRole::Attribute))
                        }
                        "sweetness" => Ok((AttributeKind::Sweetness, "Sweetness".to_string(), VolumeRole::Attribute)),
                        "rai" | "relative_acoustic_impedance" => {
                            let lc = low_hz.unwrap_or(6.0).clamp(2.0, 25.0);
                            Ok((AttributeKind::RelativeAcousticImpedance { low_cut_hz: lc }, format!("RAI_{lc:.0}Hz"), VolumeRole::Attribute))
                        }
                        "gsd" | "spectral" => {
                            let f = freq_hz.unwrap_or(20.0).clamp(2.0, 125.0);
                            let c = cycles.unwrap_or(3.0).clamp(1.0, 20.0);
                            let ph = phase_deg.unwrap_or(0.0).clamp(-180.0, 180.0);
                            let corr = correlation.unwrap_or(false);
                            let m = if corr { GsdMode::Correlation } else { GsdMode::Convolution };
                            let mf = max_filter_len.unwrap_or(0.5).clamp(0.0, 2.0);
                            let tag = if corr { "Corr" } else { "Conv" };
                            Ok((
                                AttributeKind::Gsd { freq_hz: f, cycles: c, phase_deg: ph, mode: m, max_filter_len: mf },
                                format!("GSD_{f:.0}Hz_{c:.0}c_{tag}"),
                                VolumeRole::Attribute,
                            ))
                        }
                        "bandpass" | "bp" => {
                            let lo = low_hz.unwrap_or(10.0).clamp(1.0, 120.0);
                            let hi = high_hz.unwrap_or(45.0).clamp(lo + 2.0, 125.0);
                            Ok((AttributeKind::Bandpass { low_hz: lo, high_hz: hi }, format!("BP_{lo:.0}_{hi:.0}Hz"), VolumeRole::Attribute))
                        }
                        "inst_freq" | "instantaneous_frequency" => Ok((AttributeKind::InstantaneousFrequency, "InstFreq".to_string(), VolumeRole::Attribute)),
                        "inst_phase" | "instantaneous_phase" => Ok((AttributeKind::InstantaneousPhase, "InstPhase".to_string(), VolumeRole::Attribute)),
                        "apparent_polarity" | "polarity" => Ok((AttributeKind::ApparentPolarity, "AppPolarity".to_string(), VolumeRole::Attribute)),
                        "deriv1" | "first_derivative" => Ok((AttributeKind::FirstDerivative, "Deriv1".to_string(), VolumeRole::Attribute)),
                        "deriv2" | "second_derivative" => Ok((AttributeKind::SecondDerivative, "Deriv2".to_string(), VolumeRole::Attribute)),
                        "similarity" | "coherence" => {
                            let il = il_stepout.unwrap_or(1).clamp(1, 4);
                            let xl = xl_stepout.unwrap_or(1).clamp(1, 4);
                            let zw = half_window.unwrap_or(6).clamp(1, 32);
                            Ok((AttributeKind::Similarity { il_stepout: il, xl_stepout: xl, z_half_window: zw }, format!("Sim_{il}x{xl}x{zw}"), VolumeRole::StructureCoherence))
                        }
                        "dip_guided_variance" | "dip_var" => {
                            let r = radius_xy.unwrap_or(1).clamp(1, 2);
                            let zw = half_window.unwrap_or(4).clamp(1, 24);
                            Ok((AttributeKind::DipGuidedVariance { radius_xy: r, z_half_window: zw }, format!("DipVar_r{r}_w{zw}"), VolumeRole::StructureCoherence))
                        }
                        "sobel" | "sobel_3d" => {
                            let zw = half_window.unwrap_or(2).clamp(0, 16);
                            Ok((AttributeKind::Sobel { z_half_window: zw }, format!("Sobel_w{zw}"), VolumeRole::StructureCoherence))
                        }
                        "chaos" => {
                            let sxy = smooth_xy.unwrap_or(2).clamp(1, 8);
                            let sz = smooth_z.unwrap_or(4).clamp(1, 16);
                            Ok((AttributeKind::Chaos { smooth_xy: sxy, smooth_z: sz }, format!("Chaos_{sxy}x{sz}"), VolumeRole::Attribute))
                        }
                        "curv_pos" | "curvature_pos" => {
                            let sxy = smooth_xy.unwrap_or(2).clamp(1, 8);
                            let sz = smooth_z.unwrap_or(2).clamp(1, 16);
                            Ok((AttributeKind::CurvatureMostPos { smooth_xy: sxy, smooth_z: sz }, format!("CurvPos_{sxy}x{sz}"), VolumeRole::Attribute))
                        }
                        "curv_neg" | "curvature_neg" => {
                            let sxy = smooth_xy.unwrap_or(2).clamp(1, 8);
                            let sz = smooth_z.unwrap_or(2).clamp(1, 16);
                            Ok((AttributeKind::CurvatureMostNeg { smooth_xy: sxy, smooth_z: sz }, format!("CurvNeg_{sxy}x{sz}"), VolumeRole::Attribute))
                        }
                        other => Err(format!(
                            "Unknown operator '{other}'. Supported: envelope, rms, sweetness, rai, gsd, bandpass, inst_freq, inst_phase, apparent_polarity, deriv1, deriv2, similarity, dip_guided_variance, sobel, chaos, curv_pos, curv_neg, dip_steered_median, gst_dip_set"
                        )),
                    };
                    match parsed {
                        Ok(spec) => Some(spec),
                        Err(e) => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, e));
                            return;
                        }
                    }
                };

                let (job_id, cancel) = self.begin_bg_job(
                    format!("[{actor}] Computing 3D {op_lc}"),
                    window,
                    cx,
                );
                let (tx, rx) = async_channel::bounded::<BgAttrResult>(1);
                let reply_tx = call.reply_tx;
                let store = in_entry.store.clone();
                let s_bg = s.clone();
                thread::spawn(move || {
                    let t_bg = Instant::now();
                    let in_brick = store.read_brick(TrcKeyZSampling::full(&s_bg));
                    let out = if op_lc == "gst_dip_set" || op_lc == "dip_set" {
                        let sxy = smooth_xy.unwrap_or(2).clamp(1, 8);
                        let sz = smooth_z.unwrap_or(4).clamp(1, 16);
                        let md = max_dip.unwrap_or(3.0).clamp(0.5, 10.0);
                        let base = output_name_c.unwrap_or_else(|| format!("{pfx}_GST_{sxy}x{sz}"));
                        let dip = compute_structure_tensor_dip(
                            &in_brick,
                            &DipConfig {
                                smooth_xy: sxy,
                                smooth_z: sz,
                                max_dip: md,
                            },
                        );
                        BgAttrResult::GstDipSet {
                            base,
                            prov: format!("GST ({sxy}x{sz}) from {in_name}"),
                            dip,
                            ms: t_bg.elapsed().as_secs_f32() * 1000.0,
                        }
                    } else if op_lc == "dip_steered_median" || op_lc == "dip_filter" {
                        let r = radius_xy.unwrap_or(1).clamp(1, 3);
                        let out_name = output_name_c.unwrap_or_else(|| format!("{pfx}_DipMedian_r{r}"));
                        let dip = compute_structure_tensor_dip(&in_brick, &DipConfig::default());
                        let filtered = dip_steered_median_filter(&in_brick, &dip.dip_il, &dip.dip_xl, r);
                        BgAttrResult::Single {
                            name: out_name,
                            role: VolumeRole::Attribute,
                            storage_tag: "RAM DSM",
                            prov: format!("Dip-Steered Median (r={r}) from {in_name}"),
                            op_label: "dip_steered_median".into(),
                            default_cmap: ColormapPreset::SeismicRwb.name(),
                            symmetric: true,
                            brick: filtered,
                            ms: t_bg.elapsed().as_secs_f32() * 1000.0,
                        }
                    } else {
                        let (kind, default_suffix, role) = single_spec.unwrap();
                        let out_name = output_name_c.unwrap_or_else(|| format!("{pfx}_{default_suffix}"));
                        let mut engine = AttributeEngine::default();
                        let (out_brick, ms) = engine.compute_full_brick(&in_brick, &kind, dt_ms);
                        BgAttrResult::Single {
                            name: out_name,
                            role,
                            storage_tag: "RAM ATTR",
                            prov: format!("{} from {in_name}", kind.display_name()),
                            op_label: kind.display_name().to_string(),
                            default_cmap: kind.default_colormap().name(),
                            symmetric: kind.is_symmetric(),
                            brick: out_brick,
                            ms,
                        }
                    };
                    let _ = tx.send_blocking(out);
                });

                cx.spawn_in(window, async move |this, cx| {
                    match rx.recv().await {
                        Ok(res) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                                    let _ = reply_tx.send(LiveBridgeResponse::err(
                                        req_id,
                                        "Cancelled by desktop user",
                                    ));
                                    cx.notify();
                                    return;
                                }
                                let data = match res {
                                    BgAttrResult::GstDipSet { base, prov, dip, ms } => {
                                        let id_il = this.register_or_spill_volume(
                                            format!("{base}_DipIL"),
                                            VolumeRole::DipInline,
                                            "RAM GST",
                                            &prov,
                                            InMemoryVolume::new(s.clone(), dip.dip_il),
                                        );
                                        let id_xl = this.register_or_spill_volume(
                                            format!("{base}_DipXL"),
                                            VolumeRole::DipCrossline,
                                            "RAM GST",
                                            &prov,
                                            InMemoryVolume::new(s.clone(), dip.dip_xl),
                                        );
                                        let id_mag = this.register_or_spill_volume(
                                            format!("{base}_DipMag"),
                                            VolumeRole::DipMagnitude,
                                            "RAM GST",
                                            &prov,
                                            InMemoryVolume::new(s.clone(), dip.dip_magnitude),
                                        );
                                        let id_coh = this.register_or_spill_volume(
                                            format!("{base}_Coherence"),
                                            VolumeRole::StructureCoherence,
                                            "RAM GST",
                                            &prov,
                                            InMemoryVolume::new(s.clone(), dip.coherence),
                                        );
                                        let id_ch = this.register_or_spill_volume(
                                            format!("{base}_Chaos"),
                                            VolumeRole::Attribute,
                                            "RAM GST",
                                            &prov,
                                            InMemoryVolume::new(s, dip.chaos),
                                        );
                                        if activate_c {
                                            this.volumes.set_active(id_mag);
                                        }
                                        this.agent_ops_count += 1;
                                        this.record_compute_duration("gst_dip_set", ms);
                                        this.push_agent_provenance(
                                            &actor,
                                            "compute_attribute",
                                            format!("Created 5 GST volumes '{base}_*'"),
                                            ms,
                                        );
                                        json!({
                                            "operator": "gst_dip_set",
                                            "dip_il_id": id_il.0,
                                            "dip_xl_id": id_xl.0,
                                            "dip_mag_id": id_mag.0,
                                            "coherence_id": id_coh.0,
                                            "chaos_id": id_ch.0,
                                            "activated": activate_c,
                                            "elapsed_ms": ms,
                                        })
                                    }
                                    BgAttrResult::Single {
                                        name,
                                        role,
                                        storage_tag,
                                        prov,
                                        op_label,
                                        default_cmap,
                                        symmetric,
                                        brick,
                                        ms,
                                    } => {
                                        let id = this.register_or_spill_volume(
                                            name.clone(),
                                            role,
                                            storage_tag,
                                            &prov,
                                            InMemoryVolume::new(s, brick),
                                        );
                                        if activate_c {
                                            this.volumes.set_active(id);
                                        }
                                        this.agent_ops_count += 1;
                                        this.record_compute_duration(&op_label, ms);
                                        this.push_agent_provenance(
                                            &actor,
                                            "compute_attribute",
                                            format!("Created '{name}' ({op_label})"),
                                            ms,
                                        );
                                        json!({
                                            "volume_id": id.0,
                                            "name": name,
                                            "operator": op_label,
                                            "default_colormap": default_cmap,
                                            "symmetric": symmetric,
                                            "activated": activate_c,
                                            "elapsed_ms": ms,
                                        })
                                    }
                                };
                                this.sync_after_agent_mutation(
                                    MutationFlags {
                                        volumes_changed: true,
                                        ..Default::default()
                                    },
                                    "compute_attribute",
                                    true,
                                );
                                let _ = reply_tx.send(LiveBridgeResponse::ok(req_id, data));
                                cx.notify();
                            });
                        }
                        Err(_) => {
                            let _ = this.update_in(cx, |this, _, cx| {
                                this.finish_bg_job(job_id);
                                cx.notify();
                            });
                            let _ = reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                "Attribute background worker terminated unexpectedly",
                            ));
                        }
                    }
                })
                .detach();
                cx.notify();
                return;
            }
            _ => {}
        }

        let result: Result<(serde_json::Value, MutationFlags), String> = match cmd {
            AgentCommand::FocusGrid {
                il_idx,
                xl_idx,
                z_idx,
            } => {
                self.focus_grid_point([il_idx, xl_idx, z_idx]);
                let s = self.volume.survey().clone();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "focus_grid",
                    format!(
                        "Focused IL {} · XL {} · Z {:.0} {}",
                        s.inline.value_at(self.il_idx),
                        s.crossline.value_at(self.xl_idx),
                        s.z.value_at(self.z_idx),
                        s.z_domain.unit_label()
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "il_idx": self.il_idx,
                        "xl_idx": self.xl_idx,
                        "z_idx": self.z_idx,
                        "inline_num": s.inline.value_at(self.il_idx),
                        "crossline_num": s.crossline.value_at(self.xl_idx),
                        "z_phys": s.z.value_at(self.z_idx),
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SetCamera {
                yaw_deg,
                pitch_deg,
                distance,
                reset,
            } => {
                self.cancel_active_drags();
                if reset {
                    self.camera.reset_isometric();
                }
                if let Some(y) = yaw_deg.filter(|v| v.is_finite()) {
                    self.camera.yaw = y.to_radians();
                }
                if let Some(p) = pitch_deg.filter(|v| v.is_finite()) {
                    self.camera.pitch = p.clamp(-85.0, 85.0).to_radians();
                }
                if let Some(d) = distance.filter(|v| v.is_finite()) {
                    self.camera.distance = d.clamp(0.4, 8.0);
                }
                self.sync_camera_to_3d_tabs();
                self.mark_frame_dirty();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "set_camera",
                    format!(
                        "3D camera yaw={:.1}° pitch={:.1}° dist={:.2}",
                        self.camera.yaw.to_degrees(),
                        self.camera.pitch.to_degrees(),
                        self.camera.distance
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "yaw_deg": self.camera.yaw.to_degrees(),
                        "pitch_deg": self.camera.pitch.to_degrees(),
                        "distance": self.camera.distance,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::OpenVizWindow {
                kind,
                tile_2up,
                axis,
                map_mode,
            } => {
                let kind_lc = kind.to_ascii_lowercase();
                let target_kind = match kind_lc.as_str() {
                    "3d" | "scene3d" => VizWindowKind::Scene3D,
                    "2d" | "section2d" => VizWindowKind::Section2D,
                    "map" | "map2d" => VizWindowKind::Map2D,
                    "log" | "logs" | "welllogs" => VizWindowKind::WellLogs,
                    "wheeler" => VizWindowKind::Wheeler,
                    "crossplot" | "xplot" => VizWindowKind::Crossplot,
                    other => {
                        let _ = call.reply_tx.send(LiveBridgeResponse::err(
                            req_id,
                            format!("Unknown window kind '{other}'"),
                        ));
                        return;
                    }
                };

                match target_kind {
                    VizWindowKind::Scene3D => self.add_3d_tab(),
                    VizWindowKind::Section2D => {
                        let ax = match axis.as_deref().unwrap_or("inline") {
                            "crossline" | "xl" => SliceAxis::Crossline,
                            _ => SliceAxis::Inline,
                        };
                        self.add_2d_tab(ax);
                        if axis.as_deref() == Some("well_composite")
                            && let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                        {
                            tab.section_well_composite = true;
                            tab.title = "2D Well Section".into();
                            self.well_section_cache_key = None;
                        }
                    }
                    VizWindowKind::Map2D => {
                        self.add_map_tab();
                        if let Some(mm) = map_mode.as_deref()
                            && let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                        {
                            tab.map_mode = match mm.to_ascii_lowercase().as_str() {
                                "spectral_rgb" | "rgb" | "gsd_rgb" => Map2DMode::SpectralRgb,
                                "probe_rgb" | "horizon_probe_rgb" | "stratal_rgb" => {
                                    Map2DMode::HorizonProbeRgb
                                }
                                "horizon_rms" => Map2DMode::HorizonRms,
                                "horizon_amp" => Map2DMode::HorizonAmplitude,
                                "isopach" => Map2DMode::Isopach,
                                "stratal" | "stratal_rgt" => Map2DMode::StratalRgt,
                                _ => Map2DMode::ZSlice,
                            };
                            self.map_attr_cache_key = None;
                        }
                    }
                    VizWindowKind::WellLogs => self.add_log_tab(),
                    VizWindowKind::Wheeler => self.add_wheeler_tab(),
                    VizWindowKind::Crossplot => self.add_crossplot_tab(),
                }

                if let Some(tile) = tile_2up {
                    self.tile_split_mode = tile && self.viz_tabs.len() >= 2;
                }
                self.dirty_section_2d = true;
                self.mark_frame_dirty();

                let title = self
                    .active_viz_window()
                    .map(|t| t.title.clone())
                    .unwrap_or_default();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "open_viz_window",
                    format!(
                        "Opened '{}' (tiled={})",
                        title, self.tile_split_mode
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "active_tab_title": title,
                        "tab_count": self.viz_tabs.len(),
                        "tile_split_mode": self.tile_split_mode,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SelectVolume { volume_id } => {
                if self.volumes.get(VolumeId(volume_id)).is_none() {
                    Err(format!("VolumeId({volume_id}) not found"))
                } else {
                    self.select_volume(VolumeId(volume_id));
                    let meta = self.volumes.active().meta.clone();
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.push_agent_provenance(
                        &actor,
                        "select_volume",
                        format!("Switched live volume -> {}", meta.name),
                        ms,
                    );
                    Ok((
                        json!({
                            "execution_mode": "live_desktop",
                            "active_volume": meta,
                        }),
                        MutationFlags::default(),
                    ))
                }
            }

            AgentCommand::ConfigureRgbBlend {
                source_mode,
                input_volume_id,
                freqs_hz,
                cycles,
                phase_deg,
                gsd_mode,
                save_gsd_volumes,
                vol_r_id,
                vol_g_id,
                vol_b_id,
                geometry,
                horizon_name,
                top_horizon_name,
                base_horizon_name,
                stratal_alpha,
                half_window,
                smooth_horizon,
                fill_horizon_gaps,
                scaling_mode,
                clip_pct,
                log_scale,
                open_window,
            } => {
                self.rgb_dialog.source_mode = match source_mode.to_ascii_lowercase().as_str() {
                    "existing_volumes" | "volumes" => RgbSourceMode::ExistingVolumes,
                    _ => RgbSourceMode::OnTheFlyGsd,
                };
                if let Some(vid) = input_volume_id {
                    self.rgb_dialog.input_volume_id = VolumeId(vid);
                }
                if let Some(f) = freqs_hz {
                    self.rgb_dialog.freqs_hz = f;
                }
                if let Some(c) = cycles {
                    self.rgb_dialog.cycles = c.clamp(1.0, 20.0);
                }
                if let Some(p) = phase_deg {
                    self.rgb_dialog.phase_deg = p.clamp(-180.0, 180.0);
                }
                if let Some(gm) = gsd_mode.as_deref() {
                    self.rgb_dialog.gsd_mode = match gm.to_ascii_lowercase().as_str() {
                        "correlation" | "corr" => seis_attrib::GsdMode::Correlation,
                        _ => seis_attrib::GsdMode::Convolution,
                    };
                }
                if let Some(sv) = save_gsd_volumes {
                    self.rgb_dialog.save_gsd_volumes = sv;
                }
                if let Some(vr) = vol_r_id {
                    self.rgb_dialog.vol_r_id = VolumeId(vr);
                }
                if let Some(vg) = vol_g_id {
                    self.rgb_dialog.vol_g_id = VolumeId(vg);
                }
                if let Some(vb) = vol_b_id {
                    self.rgb_dialog.vol_b_id = VolumeId(vb);
                }
                self.rgb_dialog.geometry = match geometry.to_ascii_lowercase().as_str() {
                    "single_horizon" | "horizon" => RgbProbeGeometry::SingleHorizon,
                    "stratal" | "proportional_stratal" => RgbProbeGeometry::ProportionalStratal,
                    _ => RgbProbeGeometry::ZSlice,
                };
                if let Some(hn) = horizon_name.as_deref()
                    && let Some(idx) = self
                        .horizons
                        .iter()
                        .position(|h| h.name.eq_ignore_ascii_case(hn))
                {
                    self.rgb_dialog.horizon_idx = idx;
                }
                if let Some(tn) = top_horizon_name.as_deref()
                    && let Some(idx) = self
                        .horizons
                        .iter()
                        .position(|h| h.name.eq_ignore_ascii_case(tn))
                {
                    self.rgb_dialog.top_horizon_idx = idx;
                }
                if let Some(bn) = base_horizon_name.as_deref()
                    && let Some(idx) = self
                        .horizons
                        .iter()
                        .position(|h| h.name.eq_ignore_ascii_case(bn))
                {
                    self.rgb_dialog.base_horizon_idx = idx;
                }
                if let Some(a) = stratal_alpha {
                    self.rgb_dialog.stratal_alpha = a.clamp(0.0, 1.0);
                }
                if let Some(hw) = half_window {
                    self.rgb_dialog.probe_half_window = hw.min(16);
                }
                if let Some(sm) = smooth_horizon {
                    self.rgb_dialog.smooth_horizon = sm;
                }
                if let Some(fg) = fill_horizon_gaps {
                    self.rgb_dialog.fill_horizon_gaps = fg;
                }
                if let Some(sc) = scaling_mode.as_deref() {
                    self.rgb_dialog.scaling_mode = match sc.to_ascii_lowercase().as_str() {
                        "independent" => RgbScalingMode::Independent,
                        _ => RgbScalingMode::Balanced,
                    };
                }
                if let Some(cp) = clip_pct {
                    self.rgb_dialog.clip_pct = cp.clamp(0.5, 0.999);
                }
                if let Some(ls) = log_scale {
                    self.rgb_dialog.log_scale = ls;
                }
                if open_window {
                    self.apply_rgb_blend_dialog();
                } else {
                    self.rgb_dialog.configured = true;
                    self.map_attr_cache_key = None;
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "configure_rgb_blend",
                    format!("Configured RGB Blend ({source_mode}, {geometry})"),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "source_mode": source_mode,
                        "geometry": geometry,
                        "freqs_hz": self.rgb_dialog.freqs_hz,
                        "smooth_horizon": self.rgb_dialog.smooth_horizon,
                        "fill_horizon_gaps": self.rgb_dialog.fill_horizon_gaps,
                        "open_window": open_window,
                        "elapsed_ms": ms,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::ManageTabs {
                focus_tab_index,
                close_tab_index,
                tile_2up,
                ribbon_tab,
                inspector_open,
                drawer_open,
            } => {
                if let Some(idx) = focus_tab_index
                    && idx < self.viz_tabs.len()
                {
                    self.focus_viz_tab(idx);
                }
                if let Some(idx) = close_tab_index
                    && idx < self.viz_tabs.len()
                {
                    self.close_viz_tab(idx);
                }
                if let Some(t2) = tile_2up {
                    self.tile_split_mode = t2 && self.viz_tabs.len() >= 2;
                }
                if let Some(rt) = ribbon_tab.as_deref() {
                    self.ribbon_tab = match rt.to_ascii_lowercase().as_str() {
                        "home" => RibbonTab::Home,
                        "interp" | "seismic_interp" => RibbonTab::SeismicInterp,
                        "attributes" | "attr" => RibbonTab::Attributes,
                        "flattening" | "rgt" => RibbonTab::Flattening,
                        "wells" | "logs" => RibbonTab::WellsLogs,
                        "mojo" | "kernels" => RibbonTab::MojoKernels,
                        "agent" | "discovery" => RibbonTab::AgentDiscovery,
                        _ => self.ribbon_tab,
                    };
                }
                if let Some(io) = inspector_open {
                    self.inspector_open = io;
                }
                if let Some(dr) = drawer_open {
                    self.drawer_open = dr;
                }
                self.mark_frame_dirty();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "manage_tabs",
                    format!(
                        "Ribbon={}, active_tab={}, tiled={}",
                        self.ribbon_tab.label(),
                        self.active_viz_tab,
                        self.tile_split_mode
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "ribbon_tab": self.ribbon_tab.label(),
                        "active_tab_index": self.active_viz_tab,
                        "tab_count": self.viz_tabs.len(),
                        "tile_split_mode": self.tile_split_mode,
                        "inspector_open": self.inspector_open,
                        "drawer_open": self.drawer_open,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SetDisplay {
                colormap,
                clip_min,
                clip_max,
                auto_clip,
                symmetric,
                reverse,
                z_exaggeration,
                overlay_enabled,
                overlay_colormap,
                overlay_opacity,
                cloud_enabled,
                cloud_deadband,
                cloud_density,
            } => {
                let parse_cmap = |s: &str| -> Option<ColormapPreset> {
                    match s.to_ascii_lowercase().as_str() {
                        "rwb" | "seismic_rwb" => Some(ColormapPreset::SeismicRwb),
                        "bwr" | "seismic_bwr" => Some(ColormapPreset::SeismicBwr),
                        "gray" | "grayscale" => Some(ColormapPreset::Grayscale),
                        "spectrum" | "rainbow" => Some(ColormapPreset::Spectrum),
                        "viridis" => Some(ColormapPreset::Viridis),
                        "turbo" => Some(ColormapPreset::Turbo),
                        "coherence" | "coh" => Some(ColormapPreset::Coherence),
                        _ => None,
                    }
                };
                if let Some(cm) = colormap.as_deref().and_then(parse_cmap) {
                    self.primary_mapper.preset = cm;
                }
                if let Some(sym) = symmetric {
                    self.primary_mapper.symmetric = sym;
                }
                if let Some(rev) = reverse {
                    self.primary_mapper.reverse = rev;
                }
                if let Some(lo) = clip_min {
                    self.primary_mapper.clip_min = lo;
                }
                if let Some(hi) = clip_max {
                    self.primary_mapper.clip_max = hi;
                }
                if auto_clip == Some(true) {
                    self.auto_clip_primary();
                }
                if let Some(zex) = z_exaggeration {
                    self.z_exaggeration = zex.clamp(0.25, 6.0);
                }
                if let Some(oe) = overlay_enabled {
                    self.overlay_enabled = oe;
                    self.refresh_all_slices();
                }
                if let Some(ocm) = overlay_colormap.as_deref().and_then(parse_cmap) {
                    self.overlay_mapper.preset = ocm;
                }
                if let Some(oop) = overlay_opacity {
                    self.overlay_mapper.opacity = oop.clamp(0.0, 1.0);
                }
                if let Some(ce) = cloud_enabled {
                    self.vol_render.enabled = ce;
                    self.sync_runtime_into_active_tab();
                }
                if let Some(db) = cloud_deadband {
                    self.vol_render.deadband = db.clamp(0.0, 0.95);
                }
                if let Some(dn) = cloud_density {
                    self.vol_render.density = dn.clamp(0.1, 10.0);
                }
                self.dirty_luts = true;
                self.dirty_section_2d = true;
                self.section_2d_dirty_axes = [true, true, true];
                self.mark_frame_dirty();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "set_display",
                    format!(
                        "Display cmap={}, cloud={}, overlay={}",
                        self.primary_mapper.preset.name(),
                        self.vol_render.enabled,
                        self.overlay_enabled
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "colormap": self.primary_mapper.preset.name(),
                        "clip_min": self.primary_mapper.clip_min,
                        "clip_max": self.primary_mapper.clip_max,
                        "z_exaggeration": self.z_exaggeration,
                        "overlay_enabled": self.overlay_enabled,
                        "cloud_enabled": self.vol_render.enabled,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SetObjectVisibility {
                show_inline,
                show_crossline,
                show_zslice,
                show_volume_cloud,
                horizon_name,
                horizon_visible,
                fault_name,
                fault_visible,
                well_name,
                well_visible,
                geobody_id,
                geobody_visible,
                pointset_name,
                pointset_visible,
                polygon_name,
                polygon_visible,
                pin_well_names,
                pin_log_tracks,
            } => {
                if let Some(v) = show_inline {
                    self.show_inline = v;
                }
                if let Some(v) = show_crossline {
                    self.show_crossline = v;
                }
                if let Some(v) = show_zslice {
                    self.show_zslice = v;
                }
                if let Some(v) = show_volume_cloud {
                    self.vol_render.enabled = v;
                }
                if let (Some(hn), Some(vis)) = (horizon_name.as_deref(), horizon_visible)
                    && let Some(h) = self
                        .horizons
                        .iter_mut()
                        .find(|h| h.name.eq_ignore_ascii_case(hn))
                {
                    h.visible = vis;
                }
                if let (Some(fnm), Some(vis)) = (fault_name.as_deref(), fault_visible)
                    && let Some(f) = self
                        .faults
                        .iter_mut()
                        .find(|f| f.name.eq_ignore_ascii_case(fnm))
                {
                    f.visible = vis;
                }
                if let (Some(wn), Some(vis)) = (well_name.as_deref(), well_visible)
                    && let Some(w) = self
                        .wells
                        .iter_mut()
                        .find(|w| w.name.eq_ignore_ascii_case(wn))
                {
                    w.visible = vis;
                }
                if let (Some(gid), Some(vis)) = (geobody_id, geobody_visible)
                    && let Some(g) = self.geobodies.iter_mut().find(|g| g.id == gid)
                {
                    g.visible = vis;
                }
                if let (Some(pn), Some(vis)) = (pointset_name.as_deref(), pointset_visible)
                    && let Some(p) = self
                        .point_sets
                        .iter_mut()
                        .find(|p| p.name.eq_ignore_ascii_case(pn))
                {
                    p.visible = vis;
                }
                if let (Some(pln), Some(vis)) = (polygon_name.as_deref(), polygon_visible)
                    && let Some(pl) = self
                        .polygons
                        .iter_mut()
                        .find(|p| p.name.eq_ignore_ascii_case(pln))
                {
                    pl.visible = vis;
                }
                if let Some(pwells) = pin_well_names {
                    let mut idxs = Vec::new();
                    for name in &pwells {
                        if let Some(i) = self
                            .wells
                            .iter()
                            .position(|w| w.name.eq_ignore_ascii_case(name))
                        {
                            idxs.push(i);
                        }
                    }
                    self.pinned_log_wells = idxs;
                }
                if let Some(ptracks) = pin_log_tracks {
                    self.pinned_log_tracks = ptracks;
                }
                self.sync_runtime_into_active_tab();
                self.dirty_interp = true;
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "set_object_visibility",
                    "Updated Object Tree visibility checkboxes".into(),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "show_inline": self.show_inline,
                        "show_crossline": self.show_crossline,
                        "show_zslice": self.show_zslice,
                        "show_volume_cloud": self.vol_render.enabled,
                        "pinned_log_wells": self.pinned_log_wells,
                        "pinned_log_tracks": self.pinned_log_tracks,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SetCrossplot {
                x_curve,
                y_curve,
                brush,
                clear_brush,
                open_window,
            } => {
                if let Some(x) = x_curve {
                    self.xplot_x_curve = x;
                }
                if let Some(y) = y_curve {
                    self.xplot_y_curve = y;
                }
                if clear_brush == Some(true) {
                    self.xplot_brush = None;
                }
                if let Some([x0, x1, y0, y1]) = brush {
                    self.xplot_brush = Some((x0, x1, y0, y1));
                }
                if open_window == Some(true) {
                    self.add_crossplot_tab();
                }
                self.dirty_interp = true;
                self.mark_frame_dirty();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "set_crossplot",
                    format!("Crossplot {} vs {}", self.xplot_x_curve, self.xplot_y_curve),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "x_curve": self.xplot_x_curve,
                        "y_curve": self.xplot_y_curve,
                        "brush": self.xplot_brush,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::ManageHorizon {
                ref action,
                ref horizon_name,
                ..
            } if action.eq_ignore_ascii_case("select") => {
                if let Some(idx) = self
                    .horizons
                    .iter()
                    .position(|h| h.name.eq_ignore_ascii_case(horizon_name))
                {
                    self.active_horizon = idx;
                    self.map_attr_cache_key = None;
                    let name = self.horizons[idx].name.clone();
                    Ok((
                        json!({
                            "execution_mode": "live_desktop",
                            "active_horizon_index": idx,
                            "active_horizon_name": name,
                        }),
                        MutationFlags::default(),
                    ))
                } else {
                    Err(format!("Horizon '{horizon_name}' not found"))
                }
            }

            AgentCommand::BuildHorizonRgt {
                horizon_name,
                open_wheeler,
            } => {
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    polygons: &mut self.polygons,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                let res = view.execute(
                    &actor,
                    AgentCommand::BuildHorizonRgt {
                        horizon_name,
                        open_wheeler,
                    },
                    "live_desktop",
                );
                if res.is_ok() && open_wheeler == Some(true) {
                    self.add_wheeler_tab();
                    self.wheeler_cache_key = None;
                }
                res
            }

            AgentCommand::ManageSlices {
                action,
                axis,
                index,
                slice_id,
                volume_id,
                attribute,
                colormap,
                name,
                visible,
            } => {
                let parse_axis = |s: Option<&str>| match s.unwrap_or("inline").to_ascii_lowercase().as_str() {
                    "crossline" | "xl" => SliceAxis::Crossline,
                    "zslice" | "z" | "z_slice" => SliceAxis::ZSlice,
                    _ => SliceAxis::Inline,
                };
                let parse_cmap = |s: &str| match s.to_ascii_lowercase().as_str() {
                    "rwb" | "seismic_rwb" => Some(seis_core::ColormapPreset::SeismicRwb),
                    "bwr" | "seismic_bwr" => Some(seis_core::ColormapPreset::SeismicBwr),
                    "gray" | "grayscale" => Some(seis_core::ColormapPreset::Grayscale),
                    "coherence" | "coh" => Some(seis_core::ColormapPreset::Coherence),
                    "viridis" => Some(seis_core::ColormapPreset::Viridis),
                    "spectrum" | "rainbow" => Some(seis_core::ColormapPreset::Spectrum),
                    "turbo" => Some(seis_core::ColormapPreset::Turbo),
                    _ => None,
                };
                let parse_attr = |s: Option<&str>| match s.unwrap_or("raw").to_ascii_lowercase().as_str() {
                    "envelope" => seis_attrib::AttributeKind::Envelope,
                    "rms" | "rms_energy" => seis_attrib::AttributeKind::RmsEnergy { half_window: 9 },
                    "sweetness" => seis_attrib::AttributeKind::Sweetness,
                    "similarity" => seis_attrib::AttributeKind::Similarity {
                        il_stepout: 1,
                        xl_stepout: 1,
                        z_half_window: 4,
                    },
                    "dip_variance" | "dip_guided_variance" => {
                        seis_attrib::AttributeKind::DipGuidedVariance {
                            radius_xy: 1,
                            z_half_window: 4,
                        }
                    }
                    "sobel" | "sobel_3d" => seis_attrib::AttributeKind::Sobel { z_half_window: 2 },
                    "chaos" => seis_attrib::AttributeKind::Chaos {
                        smooth_xy: 1,
                        smooth_z: 3,
                    },
                    "gsd" => seis_attrib::AttributeKind::Gsd {
                        freq_hz: 20.0,
                        cycles: 3.0,
                        phase_deg: 0.0,
                        mode: seis_attrib::GsdMode::Convolution,
                        max_filter_len: 0.5,
                    },
                    "inst_freq" => seis_attrib::AttributeKind::InstantaneousFrequency,
                    "inst_phase" => seis_attrib::AttributeKind::InstantaneousPhase,
                    "curv_pos" => seis_attrib::AttributeKind::CurvatureMostPos {
                        smooth_xy: 2,
                        smooth_z: 3,
                    },
                    _ => seis_attrib::AttributeKind::RawAmplitude,
                };

                let res_val: Result<serde_json::Value, String> = (|| {
                    let v = match action.to_ascii_lowercase().as_str() {
                        "add" => {
                            let ax = parse_axis(axis.as_deref());
                            let idx = index.unwrap_or_else(|| self.slice_index(ax));
                            let vid = volume_id
                                .map(seis_io::VolumeId)
                                .unwrap_or_else(|| self.volumes.active_id());
                            let attr = parse_attr(attribute.as_deref());
                            let cm = colormap.as_deref().and_then(parse_cmap);
                            let src = crate::slice_dialog::SliceSource::Volume {
                                volume_id: vid,
                                attribute: attr,
                            };
                            let id = self.add_extra_slice_object(ax, idx, src, cm, name);
                            let sl = self.extra_slices.iter().find(|s| s.id == id);
                            json!({
                                "execution_mode": "live_desktop",
                                "action": "add",
                                "slice_id": id,
                                "name": sl.map(|s| s.name.clone()).unwrap_or_default(),
                                "axis": ax.label(),
                                "index": sl.map(|s| s.index).unwrap_or(idx),
                            })
                        }
                        "move" => {
                            let id = slice_id.ok_or_else(|| "slice_id required for move".to_string())?;
                            let idx = index.ok_or_else(|| "index required for move".to_string())?;
                            self.set_extra_slice_index(id, idx);
                            json!({
                                "execution_mode": "live_desktop",
                                "action": "move",
                                "slice_id": id,
                                "index": idx,
                            })
                        }
                        "set_visible" => {
                            let id = slice_id
                                .ok_or_else(|| "slice_id required for set_visible".to_string())?;
                            let vis = visible.unwrap_or(true);
                            let sl = self
                                .extra_slices
                                .iter_mut()
                                .find(|s| s.id == id)
                                .ok_or_else(|| format!("Extra slice id {id} not found"))?;
                            sl.visible = vis;
                            self.sync_runtime_into_active_tab();
                            self.dirty_extra_slices = true;
                            self.mark_frame_dirty();
                            json!({
                                "execution_mode": "live_desktop",
                                "action": "set_visible",
                                "slice_id": id,
                                "visible": vis,
                            })
                        }
                        "remove" => {
                            let id =
                                slice_id.ok_or_else(|| "slice_id required for remove".to_string())?;
                            self.remove_extra_slice(id);
                            json!({
                                "execution_mode": "live_desktop",
                                "action": "remove",
                                "slice_id": id,
                            })
                        }
                        _ => {
                            let extras: Vec<_> = self
                                .extra_slices
                                .iter()
                                .map(|s| {
                                    json!({
                                        "id": s.id,
                                        "name": s.name,
                                        "axis": s.axis.label(),
                                        "index": s.index,
                                        "visible": s.visible,
                                        "source": self.slice_source_badge(&s.source),
                                        "colormap": format!("{:?}", s.mapper.preset),
                                    })
                                })
                                .collect();
                            json!({
                                "execution_mode": "live_desktop",
                                "action": "list",
                                "primary": {
                                    "inline": { "index": self.il_idx, "visible": self.show_inline },
                                    "crossline": { "index": self.xl_idx, "visible": self.show_crossline },
                                    "zslice": { "index": self.z_idx, "visible": self.show_zslice },
                                },
                                "extra_slices": extras,
                            })
                        }
                    };
                    Ok(v)
                })();
                match res_val {
                    Ok(val) => {
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.push_agent_provenance(
                            &actor,
                            "manage_slices",
                            format!("Managed 3D slices (action={action})"),
                            ms,
                        );
                        Ok((val, MutationFlags::default()))
                    }
                    Err(e) => Err(e),
                }
            }

            AgentCommand::CaptureLiveViewport { output_path } => {
                let resolved_out = {
                    let p = Path::new(&output_path);
                    if p.is_relative() {
                        self.project.probes_dir().join(p)
                    } else {
                        p.to_path_buf()
                    }
                };
                let out_p = resolved_out.as_path();
                let output_path = resolved_out.to_string_lossy().to_string();
                if let Some(parent) = out_p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    let _ = std::fs::create_dir_all(parent);
                }

                // Prefer capturing the exact live framebuffer of the currently focused tab!
                let active_kind = self.active_viz_kind().unwrap_or(VizWindowKind::Scene3D);
                let live_img = match active_kind {
                    VizWindowKind::Scene3D => self.frame_image.clone(),
                    VizWindowKind::Section2D => {
                        let tab = self.active_viz_window();
                        if tab.is_some_and(|t| t.section_well_composite) {
                            self.well_section_image.clone()
                        } else {
                            let ax = tab.map(|t| t.section_axis).unwrap_or(SliceAxis::Inline);
                            self.section_2d_images[ax as usize].clone()
                        }
                    }
                    VizWindowKind::Map2D => {
                        let tab = self.active_viz_window();
                        if tab.is_some_and(|t| t.map_mode != Map2DMode::ZSlice) {
                            self.map_attr_image.clone()
                        } else {
                            self.section_2d_images[SliceAxis::ZSlice as usize].clone()
                        }
                    }
                    VizWindowKind::Wheeler => self.wheeler_image.clone(),
                    _ => self.frame_image.clone(),
                };

                let res: Result<serde_json::Value, String> = if let Some(ri) = live_img
                    && let Some(rgba) = render_image_to_rgba(&ri)
                {
                    let (w, h) = (rgba.width(), rgba.height());
                    rgba.save(out_p).map_err(|e| e.to_string()).map(|()| {
                        json!({
                            "execution_mode": "live_desktop",
                            "live_gui_capture": true,
                            "window_kind": active_kind.badge(),
                            "path": output_path,
                            "width_px": w,
                            "height_px": h,
                        })
                    })
                } else {
                    // Fallback to deterministic active-slice PNG if GPU framebuffer hasn't painted yet
                    let entry = self.volumes.active().clone();
                    render_section_probe_png(
                        entry.store.as_ref(),
                        SliceAxis::Inline,
                        self.il_idx,
                        &self.horizons,
                        &self.wells,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        out_p,
                    )
                    .map(|meta| {
                        let path_s = meta.path.clone();
                        json!({
                            "execution_mode": "live_desktop",
                            "live_gui_capture": false,
                            "path": path_s,
                            "fallback_probe": meta,
                        })
                    })
                };
                match res {
                    Ok(val) => {
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.push_agent_provenance(
                            &actor,
                            "capture_live_viewport",
                            format!(
                                "Captured live {} viewport -> {}",
                                active_kind.badge(),
                                output_path
                            ),
                            ms,
                        );
                        Ok((val, MutationFlags::default()))
                    }
                    Err(e) => Err(e),
                }
            }

            AgentCommand::GetLiveUiState => {
                let s = self.volume.survey().clone();
                let storage = self.project.storage_summary();
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "gui_attached": true,
                        "read_only_lock": self.agent_read_only,
                        "project": {
                            "name": self.project.name(),
                            "dir": self.project.root().to_string_lossy(),
                            "is_scratch": self.project.is_scratch(),
                            "exports_dir": self.project.exports_dir().to_string_lossy(),
                            "probes_dir": self.project.probes_dir().to_string_lossy(),
                            "has_unsaved_changes": self.has_unsaved_changes,
                            "disk_bytes": storage.total_bytes,
                            "volume_ram_bytes": self.volumes.total_ram_bytes(),
                        },
                        "socket_path": self.agent_socket_path.to_string_lossy(),
                        "agent_ops_count": self.agent_ops_count,
                        "active_volume_id": self.volumes.active_id().0,
                        "active_volume_name": self.volumes.active().meta.name,
                        "il_idx": self.il_idx,
                        "xl_idx": self.xl_idx,
                        "z_idx": self.z_idx,
                        "inline_num": s.inline.value_at(self.il_idx),
                        "crossline_num": s.crossline.value_at(self.xl_idx),
                        "z_phys": s.z.value_at(self.z_idx),
                        "tile_split_mode": self.tile_split_mode,
                        "ribbon_tab": self.ribbon_tab.label(),
                        "inspector_open": self.inspector_open,
                        "drawer_open": self.drawer_open,
                        "colormap": self.primary_mapper.preset.name(),
                        "z_exaggeration": self.z_exaggeration,
                        "overlay_enabled": self.overlay_enabled,
                        "cloud_enabled": self.vol_render.enabled,
                        "rgb_blend_configured": self.rgb_dialog.configured,
                        "active_tab_index": self.active_viz_tab,
                        "tabs": self.viz_tabs.iter().enumerate().map(|(i, t)| json!({
                            "index": i,
                            "title": t.title,
                            "kind": t.kind.badge(),
                            "active": i == self.active_viz_tab,
                        })).collect::<Vec<_>>(),
                        "camera": {
                            "yaw_deg": self.camera.yaw.to_degrees(),
                            "pitch_deg": self.camera.pitch.to_degrees(),
                            "distance": self.camera.distance,
                        },
                        "last_compute": self.last_compute_info.as_ref().map(|(op, ms)| json!({
                            "operation": op,
                            "elapsed_ms": ms,
                        })),
                        "extra_slice_count": self.extra_slices.len(),
                        "polygon_count": self.polygons.len(),
                        "interp_grid": self.interp_grid,
                        "show_interp_grid_box": self.show_interp_grid_box,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SaveProject { directory } => {
                let save_res = if let Some(dir) = directory {
                    self.save_project_as_dir(std::path::PathBuf::from(dir))
                } else if !self.project.is_scratch() {
                    self.save_project_to_workspace()
                } else {
                    Err("Current session is a temporary scratch workspace; pass `directory` (e.g. '/path/to/MyProject.seistect') to save it.".into())
                };
                match save_res {
                    Ok(msg) => {
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.push_agent_provenance(&actor, "save_project", msg.clone(), ms);
                        Ok((
                            json!({
                                "execution_mode": "live_desktop",
                                "saved": true,
                                "project_name": self.project.name(),
                                "project_dir": self.project.root().to_string_lossy(),
                                "summary": msg,
                            }),
                            MutationFlags::default(),
                        ))
                    }
                    Err(err) => Err(err),
                }
            }

            AgentCommand::ListWorkspace => {
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    polygons: &mut self.polygons,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                match view.execute(&actor, AgentCommand::ListWorkspace, "live_desktop") {
                    Ok((mut val, flags)) => {
                        let storage = self.project.storage_summary();
                        if let Some(obj) = val.as_object_mut() {
                            obj.insert(
                                "project".to_string(),
                                json!({
                                    "name": self.project.name(),
                                    "dir": self.project.root().to_string_lossy(),
                                    "is_scratch": self.project.is_scratch(),
                                    "exports_dir": self.project.exports_dir().to_string_lossy(),
                                    "probes_dir": self.project.probes_dir().to_string_lossy(),
                                    "disk_bytes": storage.total_bytes,
                                    "volumes_disk_bytes": storage.volumes_bytes,
                                    "cache_bytes": storage.cache_bytes,
                                    "volume_ram_bytes": self.volumes.total_ram_bytes(),
                                }),
                            );
                        }
                        Ok((val, flags))
                    }
                    Err(e) => Err(e),
                }
            }

            AgentCommand::ExportArtifact {
                kind,
                output_path,
                volume_id,
                horizon_name,
                pointset_name,
                polygon_name,
            } => {
                let resolved_path = {
                    let p = Path::new(&output_path);
                    if p.is_relative() {
                        self.project
                            .exports_dir()
                            .join(p)
                            .to_string_lossy()
                            .to_string()
                    } else {
                        output_path
                    }
                };
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    polygons: &mut self.polygons,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                view.execute(
                    &actor,
                    AgentCommand::ExportArtifact {
                        kind,
                        output_path: resolved_path,
                        volume_id,
                        horizon_name,
                        pointset_name,
                        polygon_name,
                    },
                    "live_desktop",
                )
            }

            AgentCommand::InterpretGrid {
                horizon_name,
                mode,
                volume_id,
                il_min,
                il_max,
                xl_min,
                xl_max,
                z_min,
                z_max,
                il_step,
                xl_step,
                polygon_name,
                seeds,
                event,
                min_correlation,
                max_dip,
                dip_guided,
                snap_after_interpolate,
                smooth_passes,
                show_grid_box,
            } => {
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    polygons: &mut self.polygons,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                let res = view.execute(
                    &actor,
                    AgentCommand::InterpretGrid {
                        horizon_name,
                        mode,
                        volume_id,
                        il_min,
                        il_max,
                        xl_min,
                        xl_max,
                        z_min,
                        z_max,
                        il_step,
                        xl_step,
                        polygon_name,
                        seeds,
                        event,
                        min_correlation,
                        max_dip,
                        dip_guided,
                        snap_after_interpolate,
                        smooth_passes,
                        show_grid_box,
                    },
                    "live_desktop",
                );
                if let Ok((ref val, _)) = res {
                    if let Some(rep) = val.get("report") {
                        let il_r = rep["il_range"].as_array();
                        let xl_r = rep["xl_range"].as_array();
                        let z_r = rep["z_range"].as_array();
                        if let (Some(ir), Some(xr), Some(zr)) = (il_r, xl_r, z_r)
                            && ir.len() == 2
                            && xr.len() == 2
                            && zr.len() == 2
                        {
                            self.interp_grid = seis_interp::InterpGridRegion {
                                il_min: ir[0].as_u64().unwrap_or(0) as usize,
                                il_max: ir[1].as_u64().unwrap_or(0) as usize,
                                xl_min: xr[0].as_u64().unwrap_or(0) as usize,
                                xl_max: xr[1].as_u64().unwrap_or(0) as usize,
                                z_min: zr[0].as_u64().unwrap_or(0) as usize,
                                z_max: zr[1].as_u64().unwrap_or(0) as usize,
                                il_step: rep["il_step"].as_u64().unwrap_or(1) as usize,
                                xl_step: rep["xl_step"].as_u64().unwrap_or(1) as usize,
                            };
                        }
                    }
                    if let Some(show_box) = show_grid_box {
                        self.show_interp_grid_box = show_box;
                    }
                }
                res
            }

            // Delegate all core geophysical / oracle / geobody / hypothesis / probe commands to shared DomainViewMut!
            domain_cmd => {
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    polygons: &mut self.polygons,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                view.execute(&actor, domain_cmd, "live_desktop")
            }
        };

        match result {
            Ok((data, flags)) => {
                self.agent_ops_count += 1;
                let total_ms = t0.elapsed().as_secs_f32() * 1000.0;
                if matches!(
                    cmd_name,
                    "compute_attribute"
                        | "compute_dip_volumes"
                        | "compute_sweetness_dag"
                        | "seed_and_track_horizon"
                        | "extract_geobodies"
                        | "run_gsd_rgb_probe"
                        | "run_spectrum_qc"
                        | "run_discovery_scan"
                        | "build_horizon_rgt"
                        | "manage_slices"
                ) {
                    let reported_ms = data
                        .get("elapsed_ms")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32)
                        .unwrap_or(total_ms);
                    let op_lbl = data
                        .get("operator")
                        .and_then(|v| v.as_str())
                        .or_else(|| data.get("name").and_then(|v| v.as_str()))
                        .unwrap_or(cmd_name);
                    self.record_compute_duration(op_lbl, reported_ms);
                }
                self.sync_after_agent_mutation(flags, cmd_name, is_mutating);
                let _ = call.reply_tx.send(LiveBridgeResponse::ok(req_id, data));
            }
            Err(err) => {
                self.status_msg = format!("[Agent error] {cmd_name}: {err}");
                let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, err));
            }
        }
        cx.notify();
    }

    fn push_agent_provenance(
        &mut self,
        actor: &str,
        cmd_name: &str,
        summary: String,
        elapsed_ms: f32,
    ) {
        let seq = self.agent_next_seq;
        self.agent_next_seq += 1;
        self.agent_provenance.push(ProvenanceEntry {
            seq,
            actor: actor.to_string(),
            command_name: cmd_name.to_string(),
            summary,
            elapsed_ms,
        });
    }

    fn sync_after_agent_mutation(
        &mut self,
        flags: MutationFlags,
        cmd_name: &str,
        is_mutating: bool,
    ) {
        if flags.volumes_changed {
            let entry = self.volumes.active().clone();
            self.volume = Box::new(SharedVolume(entry.store.clone()));
            self.storage_label = entry.meta.storage_label.clone();
            self.engine.invalidate();
            self.dirty_volume_3d = true;
            self.dirty_luts = true;
            self.refresh_all_slices();
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
        }
        if flags.interp_changed {
            self.has_unsaved_changes = true;
            let max_h = self.horizons.len().saturating_sub(1);
            self.active_horizon = self.active_horizon.min(max_h);
            self.rgb_dialog.horizon_idx = self.rgb_dialog.horizon_idx.min(max_h);
            self.rgb_dialog.top_horizon_idx = self.rgb_dialog.top_horizon_idx.min(max_h);
            self.rgb_dialog.base_horizon_idx = self.rgb_dialog.base_horizon_idx.min(max_h);
            self.active_fault = self.active_fault.min(self.faults.len().saturating_sub(1));
            self.active_pointset = self
                .active_pointset
                .min(self.point_sets.len().saturating_sub(1));
            self.active_well = self.active_well.min(self.wells.len().saturating_sub(1));
            self.map_attr_cache_key = None;
            self.normalize_all_window_vis();
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.mark_frame_dirty();
        }
        if flags.geobodies_changed {
            self.has_unsaved_changes = true;
            self.normalize_all_window_vis();
            self.tree_open_geobodies = true;
            self.dirty_interp = true;
            self.mark_frame_dirty();
        }
        if flags.hypotheses_changed {
            self.has_unsaved_changes = true;
            self.tree_open_hypotheses = true;
        }
        let msg = if let Some(last) = self.agent_provenance.last() {
            format!("[{}] {} ({:.0} ms)", last.actor, last.summary, last.elapsed_ms)
        } else {
            format!("[MCP Live] Executed {cmd_name}")
        };
        if is_mutating
            || flags.volumes_changed
            || flags.interp_changed
            || flags.geobodies_changed
            || flags.hypotheses_changed
        {
            self.push_toast(ToastLevel::Info, msg);
        } else {
            self.status_msg = msg;
        }
    }

    /// Floating Agent Co-Presence & Provenance Inspector modal toggled from the top `● MCP Live` badge.
    pub fn render_agent_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let listening = self
            .agent_bridge
            .as_ref()
            .is_some_and(|b| b.is_listening());
        let err_msg = self
            .agent_bridge
            .as_ref()
            .and_then(|b| b.init_error.clone());
        let read_only = self.agent_read_only;

        let status_badge = if !listening {
            ("OFFLINE", 0xf43f5e)
        } else if read_only {
            ("READ-ONLY LOCK", 0xf59e0b)
        } else {
            ("LIVE CO-PRESENCE", 0x34d399)
        };

        let mut prov_rows = div().flex().flex_col().gap(px(4.));
        if self.agent_provenance.is_empty() {
            prov_rows = prov_rows.child(
                div()
                    .p(px(10.))
                    .rounded(px(6.))
                    .bg(c(0x0d121b))
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child("No agent commands received yet. Connect any MCP client to `./target/release/seistect-mcp` — it will automatically attach to this live window."),
            );
        } else {
            for entry in self.agent_provenance.iter().rev() {
                prov_rows = prov_rows.child(
                    div()
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(1.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.))
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(ACCENT_ZSLICE))
                                                .child(format!("#{} · {}", entry.seq, entry.actor)),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .text_color(c(ACCENT_HORIZON))
                                                .child(entry.command_name.clone()),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(entry.summary.clone()),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!("{:.0} ms", entry.elapsed_ms)),
                        ),
                );
            }
        }

        div()
            .id("agent-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05080ecc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.agent_modal_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("agent-modal-card")
                    .w(px(620.))
                    .max_h(px(600.))
                    .p(px(16.))
                    .rounded(px(12.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        // Modal Header
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .child(icon(Icon::Bolt, 16.0, status_badge.1))
                                    .child(
                                        div()
                                            .text_size(px(14.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child("Live Agent ↔ Desktop Co-Presence (MCP Bridge)"),
                                    )
                                    .child(
                                        div()
                                            .px(px(6.))
                                            .py(px(1.5))
                                            .rounded(px(4.))
                                            .bg(c(status_badge.1))
                                            .text_size(px(9.))
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0x0b0e14))
                                            .child(status_badge.0),
                                    ),
                            )
                            .child(
                                div()
                                    .id("agent-modal-close")
                                    .px(px(7.))
                                    .py(px(3.))
                                    .rounded(px(5.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(11.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_modal_open = false;
                                            cx.notify();
                                        }),
                                    )
                                    .child("✕"),
                            ),
                    )
                    .child(
                        // Connection & Policy Card
                        div()
                            .p(px(10.))
                            .rounded(px(8.))
                            .bg(c(BG_HEADER))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .flex_col()
                            .gap(px(6.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(TEXT_SECONDARY))
                                            .child(format!(
                                                "Bridge: {}",
                                                self.agent_bridge
                                                    .as_ref()
                                                    .map(|b| b.endpoint_label.clone())
                                                    .unwrap_or_else(|| {
                                                        self.agent_socket_path.display().to_string()
                                                    })
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .child(
                                                div()
                                                    .id("agent-copy-mcp-cfg")
                                                    .px(px(8.))
                                                    .py(px(3.))
                                                    .rounded(px(5.))
                                                    .bg(c(BG_CONTROL))
                                                    .hover(|s| s.bg(c(BG_HOVER)))
                                                    .border_1()
                                                    .border_color(c(BORDER_SUBTLE))
                                                    .cursor_pointer()
                                                    .text_size(px(10.))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            let mcp_cmd = seis_agent::process::find_sibling_binary("seistect-mcp", None)
                                                                .map(|p| {
                                                                    p.to_string_lossy().to_string()
                                                                })
                                                                .unwrap_or_else(|| {
                                                                    format!(
                                                                        "./target/release/{}",
                                                                        seis_agent::process::exe_name("seistect-mcp")
                                                                    )
                                                                });
                                                            let cfg = serde_json::to_string_pretty(
                                                                &json!({
                                                                    "mcpServers": {
                                                                        "seistect": {
                                                                            "command": mcp_cmd
                                                                        }
                                                                    }
                                                                }),
                                                            )
                                                            .unwrap_or_default();
                                                            cx.write_to_clipboard(
                                                                ClipboardItem::new_string(cfg),
                                                            );
                                                            this.push_toast(
                                                                ToastLevel::Success,
                                                                "Copied MCP client config JSON to clipboard",
                                                            );
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child("Copy MCP Config"),
                                            )
                                            .child(
                                                div()
                                                    .id("agent-ro-toggle")
                                                    .px(px(8.))
                                                    .py(px(3.))
                                                    .rounded(px(5.))
                                                    .bg(if read_only {
                                                        c(0xf59e0b)
                                                    } else {
                                                        c(ACCENT_BLUE)
                                                    })
                                                    .cursor_pointer()
                                                    .text_size(px(10.))
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(if read_only {
                                                        rgb(0x0b0e14)
                                                    } else {
                                                        rgb(0xffffff)
                                                    })
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            let next = !this.agent_read_only;
                                                            this.set_agent_read_only(next);
                                                            this.status_msg = if this.agent_read_only
                                                            {
                                                                "MCP Live Bridge locked to Read-Only"
                                                                    .into()
                                                            } else {
                                                                "MCP Live Bridge unlocked (Read + Write)"
                                                                    .into()
                                                            };
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child(if read_only {
                                                        "Unlock Live Mutations"
                                                    } else {
                                                        "Lock Read-Only"
                                                    }),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child(if let Some(err) = err_msg {
                                        format!("Bridge bind warning: {err}")
                                    } else {
                                        "MCP Client Command: ./target/release/seistect-mcp (auto-attaches live; pass --headless to isolate)".into()
                                    }),
                            ),
                    )
                    .child(
                        // Provenance Feed Header
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(format!(
                                        "LIVE PROVENANCE & ACTIVITY LOG ({} ops)",
                                        self.agent_ops_count
                                    )),
                            )
                            .child(
                                div()
                                    .id("agent-clear-log")
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_provenance.clear();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Clear Log"),
                            ),
                    )
                    .child(
                        div()
                            .id("agent-prov-scroll")
                            .flex_1()
                            .max_h(px(340.))
                            .overflow_y_scroll()
                            .child(prov_rows),
                    ),
            )
            .into_any_element()
    }
}
