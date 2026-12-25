use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpui::{
    AnyElement, ClipboardItem, Context, InteractiveElement, IntoElement, MouseButton,
    ParentElement, StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_agent::{
    AgentCommand, CartographicMapStyle, DomainViewMut, LiveBridgeListener, LiveBridgeRequest,
    LiveBridgeResponse, LiveBridgeShutdown, LoopbackHttpMcpServer, MutationFlags, ProvenanceEntry,
    build_operator_request_from_json, catalog_entry_to_json, default_socket_path,
    parse_backend_kind, parse_op_category, render_cartographic_surface_map_png,
    render_crossplot_probe_png, render_section_probe_annotated_png, render_section_probe_png,
    render_well_composite_probe_png, serve_connection,
};
use seis_attrib::{
    AttributeKind, ComputeBackend, GsdMode, RustCpuBackend, compute_gsd_rgb_fused_bricks,
    tuning_thickness_ms,
};
use seis_core::{ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::{
    DhiDetectContext, Horizon3D, HorizonAttrMode, HorizonTracker, InterpGridRegion, SeedPoint,
    TrackEvent, TrackerConfig, compute_isopach, detect_gas_dhi_anomalies_gated,
    detect_salt_diapirs, evaluate_attribute_qc_stop_gate, extract_horizon_attribute,
    extract_horizon_azimuth_map, extract_horizon_curvature_map, extract_horizon_dip_map,
    extract_horizon_rgb_probe, extract_horizon_structure_map, extract_stratal_rgb_probe,
    verify_slice_parameter_stability,
};
use seis_io::{SharedVolume, VolumeId, VolumeRole};
use seis_render::VolumeOpacityMode;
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
    /// In-process cross-platform loopback Streamable HTTP MCP endpoint (`127.0.0.1:<port>/mcp`).
    pub http_mcp_url: Option<String>,
    pub http_mcp_token: Option<String>,
    http_mcp: Option<LoopbackHttpMcpServer>,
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

        // Spawn in-process loopback Streamable HTTP MCP server wired directly to `call_tx`
        // (eliminates the 3-process `seistect-mcp --embedded` boomerang across Windows/Linux/macOS).
        let http_tx = call_tx.clone();
        let http_seq = Arc::new(std::sync::atomic::AtomicU64::new(50_000));
        let http_mcp = LoopbackHttpMcpServer::spawn(Arc::new(move |actor, command| {
            let req_id = http_seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (reply_tx, reply_rx) = mpsc::sync_channel::<LiveBridgeResponse>(1);
            let req = LiveBridgeRequest {
                id: req_id,
                actor: actor.to_string(),
                command,
            };
            http_tx
                .send_blocking(IncomingBridgeCall { req, reply_tx })
                .map_err(|_| "SeisTect desktop window is shutting down".to_string())?;
            let resp = reply_rx
                .recv()
                .map_err(|_| "SeisTect desktop dropped HTTP MCP reply channel".to_string())?;
            if resp.ok {
                Ok(resp.data.unwrap_or_else(|| json!({})))
            } else {
                Err(resp.error.unwrap_or_else(|| "Unknown MCP error".to_string()))
            }
        }))
        .ok();
        let http_mcp_url = http_mcp.as_ref().map(|s| s.url());
        let http_mcp_token = http_mcp.as_ref().map(|s| s.bearer_token().to_string());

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
                        http_mcp_url,
                        http_mcp_token,
                        http_mcp,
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
                    http_mcp_url,
                    http_mcp_token,
                    http_mcp,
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
        drop(self.http_mcp.take());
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
        _window: &mut Window,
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

        // Coalesced turn-level Undo checkpoint before any mutating agent command (except undo itself)
        if is_mutating
            && !matches!(cmd, AgentCommand::UndoTurn { .. })
            && let Some(tid) = self.agent_chat.active_turn_id
        {
            self.push_undo_checkpoint(format!("Agent turn #{tid}: {cmd_name}"), Some(tid));
        }

        // Offload heavy full-cube agent compute / flattening / QC commands off the GPUI UI thread
        // so live co-presence never freezes the 3D viewport and the footer progress bar + canvas
        // HUD clearly show what the MCP agent is computing.
        match &cmd {
            AgentCommand::ListOperators { category, backend } => {
                let cat_f = category.as_deref().and_then(parse_op_category);
                let bk_f = backend.as_deref().and_then(parse_backend_kind);
                let items: Vec<serde_json::Value> = self
                    .op_catalog
                    .catalog(cat_f, bk_f)
                    .into_iter()
                    .map(catalog_entry_to_json)
                    .collect();
                let plugins: Vec<serde_json::Value> = self
                    .op_catalog
                    .ops
                    .loaded_plugins()
                    .into_iter()
                    .map(|(pid, lbl)| json!({ "plugin_id": pid.0, "label": lbl }))
                    .collect();
                let _ = call.reply_tx.send(LiveBridgeResponse::ok(
                    req_id,
                    json!({
                        "execution_mode": "live_desktop",
                        "count": items.len(),
                        "loaded_plugins": plugins,
                        "operators": items,
                    }),
                ));
                return;
            }
            AgentCommand::RunOperator {
                operator_id,
                inputs,
                params,
                output_name,
                activate,
                backend_policy,
            } => {
                let req = match build_operator_request_from_json(
                    &self.op_catalog,
                    operator_id,
                    inputs.as_ref(),
                    params.as_ref(),
                    output_name.clone(),
                    *activate,
                    backend_policy.as_deref(),
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, e));
                        return;
                    }
                };
                let label = format!("[{actor}] {}", req.operator_id.as_str());
                let survey = self.volume.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        survey.n_il().saturating_sub(1),
                        survey.n_xl().saturating_sub(1),
                        survey.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "run_operator",
                    format!("{actor} · Running {}…", req.operator_id.as_str()),
                    None,
                    Some(full_roi),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_operator".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(label),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Operator rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::MojoCompileAndRun {
                source,
                scaffold,
                action,
                volume_id,
                horizon_name,
                params,
                output_name,
                activate,
                preview_axis,
                preview_index,
                preview_output_path,
                save_to_project,
                skip_sandbox,
            } => {
                let ws_view = self.workspace_read_view();
                let catalog = Arc::clone(&self.op_catalog);
                let kernels_dir = self.project.kernels_dir();
                let src = source.clone();
                let sc = scaffold.clone();
                let act = action.clone();
                let vid = *volume_id;
                let hname = horizon_name.clone();
                let prm = params.clone();
                let oname = output_name.clone();
                let actv = *activate;
                let paxis = preview_axis.clone();
                let pidx = *preview_index;
                let pout = preview_output_path.clone();
                let save_proj = *save_to_project;
                let skip_sb = *skip_sandbox;
                let label_id = sc
                    .as_ref()
                    .map(|s| s.operator_id.clone())
                    .unwrap_or_else(|| "custom_mojo".into());
                if save_proj {
                    let entry = seis_agent::SavedMojoKernel {
                        operator_id: label_id.clone(),
                        label: sc
                            .as_ref()
                            .map(|s| {
                                if s.name.trim().is_empty() {
                                    label_id.clone()
                                } else {
                                    s.name.clone()
                                }
                            })
                            .unwrap_or_else(|| label_id.clone()),
                        category: "Attribute".into(),
                        execution_kind: sc
                            .as_ref()
                            .map(|s| s.execution_kind.clone())
                            .unwrap_or_else(|| "stencil3d".into()),
                        mojo_source: src.clone(),
                        scaffold: sc.clone(),
                        source_file: None,
                        so_file: None,
                        verified_mvox_s: None,
                        created_unix_ms: SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0),
                    };
                    if let Some(pos) = self
                        .saved_mojo_kernels
                        .iter()
                        .position(|k| k.operator_id.eq_ignore_ascii_case(&label_id))
                    {
                        self.saved_mojo_kernels[pos] = entry;
                    } else {
                        self.saved_mojo_kernels.push(entry);
                    }
                    let _ = seis_agent::save_project_mojo_kernels(
                        &kernels_dir,
                        &self.saved_mojo_kernels,
                    );
                }
                self.set_agent_canvas_activity(
                    "mojo_compile_and_run",
                    format!("{actor} · Compiling & verifying Mojo kernel {label_id}…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "mojo_compile_and_run".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.plugin.agent_mojo"),
                    format!("[{actor}] Mojo Lab: {label_id}"),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        seis_agent::execute_mojo_compile_verify_and_run(
                            catalog.as_ref(),
                            &ws_view,
                            ctx,
                            &src,
                            sc.as_ref(),
                            &act,
                            vid,
                            hname.as_deref(),
                            prm.as_ref(),
                            oname.as_deref(),
                            actv,
                            paxis.as_deref(),
                            pidx,
                            pout.as_deref(),
                            save_proj,
                            skip_sb,
                            &kernels_dir,
                        )
                        .map_err(seis_ops::OpError::from)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::RunOperatorDag {
                name,
                nodes,
                output_node,
                volume_bindings,
                output_name,
                activate,
                backend_policy,
                preview_only,
                preview_axis,
                preview_index,
                preview_output_path,
            } => {
                let ws_view = self.workspace_read_view();
                let catalog = Arc::clone(&self.op_catalog);
                let nm = name.clone();
                let nds = nodes.clone();
                let out_n = *output_node;
                let vbind = volume_bindings.clone();
                let oname = output_name.clone();
                let actv = *activate;
                let bpol = backend_policy.clone();
                let prev = *preview_only;
                let paxis = preview_axis.clone();
                let pidx = *preview_index;
                let pout = preview_output_path.clone();
                self.set_agent_canvas_activity(
                    "run_operator_dag",
                    format!("{actor} · Streaming fused DAG '{nm}'…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_operator_dag".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.dag.execute"),
                    format!("[{actor}] Fused DAG: {nm}"),
                    if prev {
                        seis_ops::JobClass::InteractiveFast
                    } else {
                        seis_ops::JobClass::ComputeHeavy
                    },
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        seis_agent::execute_operator_dag_command(
                            catalog.as_ref(),
                            &ws_view,
                            ctx,
                            &nm,
                            &nds,
                            out_n,
                            vbind.as_ref(),
                            oname.as_deref(),
                            actv,
                            bpol.as_deref(),
                            prev,
                            paxis.as_deref(),
                            pidx,
                            pout.as_deref(),
                        )
                        .map_err(seis_ops::OpError::from)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::ExtractFromVolume {
                volume_id,
                mode,
                threshold,
                min_voxels,
                max_bodies,
                classification,
                name_prefix,
                create_polygons,
                create_hypothesis,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("mode", seis_ops::ParamValue::String(mode.clone()));
                pmap.insert("threshold", seis_ops::ParamValue::Float(*threshold));
                pmap.insert("min_voxels", seis_ops::ParamValue::Int(*min_voxels as i64));
                pmap.insert("max_bodies", seis_ops::ParamValue::Int(*max_bodies as i64));
                pmap.insert("classification", seis_ops::ParamValue::String(classification.clone()));
                pmap.insert("create_polygons", seis_ops::ParamValue::Bool(*create_polygons));
                pmap.insert("create_hypothesis", seis_ops::ParamValue::Bool(*create_hypothesis));
                if let Some(pref) = name_prefix {
                    pmap.insert("name_prefix", seis_ops::ParamValue::String(pref.clone()));
                }
                let mut req = seis_runtime::OperatorRequest::new("seis.interp.extract_from_volume")
                    .with_params(pmap);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: *vid });
                }
                self.set_agent_canvas_activity(
                    "extract_from_volume",
                    format!("{actor} · Extracting {classification} geobodies…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "extract_from_volume".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Extract {classification}")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("ExtractFromVolume failed: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::DataHealthScan {
                volume_id,
                auto_condition,
                activate,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("auto_condition", seis_ops::ParamValue::Bool(*auto_condition));
                pmap.insert("activate", seis_ops::ParamValue::Bool(*activate));
                let mut req = seis_runtime::OperatorRequest::new("seis.qc.data_health_scan")
                    .with_params(pmap)
                    .activate(*activate);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: *vid });
                }
                self.set_agent_canvas_activity(
                    "data_health_scan",
                    format!("{actor} · Running Seismic Data Health Pre-Scan…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "data_health_scan".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Seismic Health Scan")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("DataHealthScan failed: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::RetrackHorizonRoi {
                horizon_name,
                volume_id,
                il_min,
                il_max,
                xl_min,
                xl_max,
                polygon_name,
                seed,
                event,
                min_correlation,
                max_dip_samples,
                respect_faults,
                feather_border,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("horizon_name", seis_ops::ParamValue::String(horizon_name.clone()));
                pmap.insert("il_min", seis_ops::ParamValue::Int(*il_min as i64));
                pmap.insert("il_max", seis_ops::ParamValue::Int(*il_max as i64));
                pmap.insert("xl_min", seis_ops::ParamValue::Int(*xl_min as i64));
                pmap.insert("xl_max", seis_ops::ParamValue::Int(*xl_max as i64));
                if let Some(pn) = polygon_name {
                    pmap.insert("polygon_name", seis_ops::ParamValue::String(pn.clone()));
                }
                if let Some([si, sx, sz]) = seed {
                    pmap.insert("seed_il", seis_ops::ParamValue::Float(*si));
                    pmap.insert("seed_xl", seis_ops::ParamValue::Float(*sx));
                    pmap.insert("seed_z", seis_ops::ParamValue::Float(*sz));
                }
                pmap.insert("event", seis_ops::ParamValue::String(event.clone()));
                pmap.insert("min_correlation", seis_ops::ParamValue::Float(*min_correlation));
                pmap.insert("max_dip_samples", seis_ops::ParamValue::Int(*max_dip_samples as i64));
                pmap.insert("respect_faults", seis_ops::ParamValue::Bool(*respect_faults));
                pmap.insert("feather_border", seis_ops::ParamValue::Int(*feather_border as i64));
                let mut req = seis_runtime::OperatorRequest::new("seis.interp.retrack_horizon_roi")
                    .with_params(pmap)
                    .with_input(
                        "horizon",
                        seis_runtime::InputBinding::Horizon {
                            name: horizon_name.clone(),
                        },
                    );
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: *vid });
                }
                let max_z = self.volume.survey().n_z().saturating_sub(1);
                self.set_agent_canvas_activity(
                    "retrack_horizon_roi",
                    format!("{actor} · Surgical re-track '{horizon_name}' (IL {il_min}..{il_max})…"),
                    None,
                    Some(([*il_min, *xl_min, 0], [*il_max, *xl_max, max_z])),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "retrack_horizon_roi".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Surgical Retrack {horizon_name}")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("RetrackHorizonRoi failed: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::RefineGeobodyActiveContour {
                geobody_name,
                volume_id,
                max_iters,
                max_expansion_ratio,
                respect_ceiling,
                max_flank_coherence,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                if let Some(gn) = geobody_name {
                    pmap.insert("geobody_name", seis_ops::ParamValue::String(gn.clone()));
                }
                pmap.insert("max_iters", seis_ops::ParamValue::Int(*max_iters as i64));
                pmap.insert(
                    "max_expansion_ratio",
                    seis_ops::ParamValue::Float(*max_expansion_ratio),
                );
                pmap.insert("respect_ceiling", seis_ops::ParamValue::Bool(*respect_ceiling));
                pmap.insert(
                    "max_flank_coherence",
                    seis_ops::ParamValue::Float(*max_flank_coherence),
                );
                let mut req = seis_runtime::OperatorRequest::new(
                    "seis.interp.refine_geobody_active_contour",
                )
                .with_params(pmap);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: *vid });
                }
                self.set_agent_canvas_activity(
                    "refine_geobody_active_contour",
                    format!("{actor} · Active-contour flank refinement…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "refine_geobody_active_contour".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Active-Contour Geobody Refine")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("RefineGeobody failed: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ManageScenarios {
                action,
                name,
                compare_with,
                compare_mode,
                slice_index,
                preset,
                view,
                output_path,
                ..
            } if action.eq_ignore_ascii_case("compare")
                && (output_path.is_some() || compare_mode.is_some()) =>
            {
                let live_snap = self.snapshot_workspace();
                let branch_a = name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&self.scenarios.active_branch)
                    .to_string();
                let branch_b = match compare_with
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    Some(b) => b.to_string(),
                    None => {
                        let _ = call.reply_tx.send(LiveBridgeResponse::err(
                            req_id,
                            "ManageScenarios(compare) requires `compare_with`",
                        ));
                        return;
                    }
                };
                let pair = (
                    self.scenarios.branch_snapshot(&branch_a, &live_snap),
                    self.scenarios.branch_snapshot(&branch_b, &live_snap),
                );
                let ((na, sa), (nb, sb)) = match pair {
                    (Ok(a), Ok(b)) => (a, b),
                    (Err(e), _) | (_, Err(e)) => {
                        let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, e));
                        return;
                    }
                };
                let store = Arc::clone(&self.volumes.active().store);
                let wells = self.wells.clone();
                let mode = compare_mode
                    .as_deref()
                    .unwrap_or("2d_inline")
                    .trim()
                    .to_ascii_lowercase();
                let s_idx = *slice_index;
                let preset_s = preset.clone().unwrap_or_else(|| "all".into());
                let view_s = view.clone().unwrap_or_else(|| "oblique_ne".into());
                let out_png = output_path
                    .as_deref()
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| {
                        std::env::temp_dir().join(format!(
                            "seistect_scenario_cmp_{}_{}.png",
                            std::process::id(),
                            req_id
                        ))
                    });
                self.set_agent_canvas_activity(
                    "manage_scenarios",
                    format!("{actor} · Comparing scenarios '{na}' vs '{nb}'…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "manage_scenarios".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.scenario.compare"),
                    format!("[{actor}] Compare '{na}' vs '{nb}'"),
                    seis_ops::JobClass::InteractiveFast,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |_ctx| {
                        let survey = store.survey();
                        let cmp = seis_agent::compare_scenarios(
                            store.as_ref(),
                            &wells,
                            &na,
                            &sa,
                            &nb,
                            &sb,
                        );
                        let meta = if mode == "3d_scene" || mode == "3d" {
                            let opts = seis_agent::Scene3dProbeOptions {
                                preset: preset_s,
                                view: view_s,
                                width: 720,
                                height: 520,
                                ..seis_agent::Scene3dProbeOptions::default()
                            };
                            seis_agent::render_scenario_compare_3d_png(
                                store.as_ref(),
                                &na,
                                &sa,
                                &nb,
                                &sb,
                                &wells,
                                &opts,
                                &cmp.verdict,
                                &out_png,
                            )
                        } else {
                            let axis = if mode.contains("crossline") || mode == "xl" {
                                SliceAxis::Crossline
                            } else if mode.contains("zslice") || mode == "z" {
                                SliceAxis::ZSlice
                            } else {
                                SliceAxis::Inline
                            };
                            let max_idx = match axis {
                                SliceAxis::Inline => survey.n_il().saturating_sub(1),
                                SliceAxis::Crossline => survey.n_xl().saturating_sub(1),
                                SliceAxis::ZSlice => survey.n_z().saturating_sub(1),
                            };
                            let idx = s_idx.unwrap_or(max_idx / 2).min(max_idx);
                            seis_agent::render_scenario_compare_2d_png(
                                store.as_ref(),
                                axis,
                                idx,
                                &na,
                                &sa,
                                &nb,
                                &sb,
                                &wells,
                                ColormapPreset::ArStandard,
                                true,
                                &cmp.verdict,
                                &out_png,
                            )
                        }
                        .map_err(seis_ops::OpError::from)?;
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.scenario.compare"),
                            format!("Compare '{na}' vs '{nb}'"),
                            seis_ops::SafetyTier::ReadOnly,
                        );
                        delta.report_json = json!({
                            "ok": true,
                            "action": "compare",
                            "comparison": cmp,
                            "path": meta.path,
                            "probe": meta,
                            "execution_mode": "live_desktop",
                        });
                        delta.provenance_summary = format!("Compared scenarios '{na}' vs '{nb}'");
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::WellTieStudio {
                well_name,
                volume_id,
                wavelet_mode,
                wavelet_hz,
                max_bulk_shift_samples,
                optimize_phase,
                enable_stretch_squeeze,
                max_stretch_pct,
                apply_calibration,
                output_path,
            } => {
                let target_store = volume_id
                    .and_then(|id| self.volumes.get(VolumeId(id)))
                    .map(|e| Arc::clone(&e.store))
                    .unwrap_or_else(|| Arc::clone(&self.volumes.active().store));
                let well = if let Some(wn) = well_name {
                    let q = wn.trim().to_ascii_lowercase();
                    match self
                        .wells
                        .iter()
                        .find(|w| w.name.eq_ignore_ascii_case(wn.trim()))
                        .or_else(|| {
                            self.wells
                                .iter()
                                .find(|w| w.name.to_ascii_lowercase().contains(&q))
                        })
                        .cloned()
                    {
                        Some(w) => w,
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("Well '{wn}' not found"),
                            ));
                            return;
                        }
                    }
                } else {
                    match self.wells.first().cloned() {
                        Some(w) => w,
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                "No wells loaded in workspace",
                            ));
                            return;
                        }
                    }
                };
                let wmode = wavelet_mode.clone();
                let whz = *wavelet_hz;
                let max_bulk = *max_bulk_shift_samples;
                let opt_ph = *optimize_phase;
                let do_ss = *enable_stretch_squeeze;
                let max_str = *max_stretch_pct;
                let apply_cal = *apply_calibration;
                let out_png = output_path.as_deref().map(std::path::PathBuf::from).unwrap_or_else(|| {
                    std::env::temp_dir().join(format!(
                        "seistect_well_tie_{}_{}.png",
                        std::process::id(),
                        req_id
                    ))
                });
                let wlabel = well.name.clone();
                self.set_agent_canvas_activity(
                    "well_tie_studio",
                    format!("{actor} · Running Well-Tie Studio on '{wlabel}'…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "well_tie_studio".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.well.synthetic_tie"),
                    format!("[{actor}] Well-Tie Studio: {wlabel}"),
                    seis_ops::JobClass::InteractiveFast,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |_ctx| {
                        let survey = target_store.survey().clone();
                        let (n_il, n_xl, n_z) = (survey.n_il().max(1), survey.n_xl().max(1), survey.n_z().max(1));
                        let (mut il_min, mut il_max) = (n_il - 1, 0usize);
                        let (mut xl_min, mut xl_max) = (n_xl - 1, 0usize);
                        for &[fi, fx, _] in &well.trajectory {
                            let i = (fi.round().max(0.0) as usize).min(n_il - 1);
                            let x = (fx.round().max(0.0) as usize).min(n_xl - 1);
                            il_min = il_min.min(i);
                            il_max = il_max.max(i);
                            xl_min = xl_min.min(x);
                            xl_max = xl_max.max(x);
                        }
                        let pad = 4usize;
                        let il0 = il_min.saturating_sub(pad);
                        let il1 = (il_max + pad).min(n_il - 1);
                        let xl0 = xl_min.saturating_sub(pad);
                        let xl1 = (xl_max + pad).min(n_xl - 1);
                        let local_brick = target_store.read_brick(TrcKeyZSampling {
                            il_start: il0,
                            il_end: il1 + 1,
                            xl_start: xl0,
                            xl_end: xl1 + 1,
                            z_start: 0,
                            z_end: n_z,
                        });
                        let params = seis_interp::WellTieStudioParams {
                            wavelet_mode: seis_interp::WaveletExtractionMode::parse(&wmode),
                            wavelet_hz: whz,
                            wavelet_half_samples: 24,
                            max_bulk_shift_samples: max_bulk,
                            optimize_phase: opt_ph,
                            enable_stretch_squeeze: do_ss,
                            max_stretch_pct: max_str,
                            max_local_shift_samples: 6,
                            apply_calibration: apply_cal,
                        };
                        let report = seis_interp::run_well_tie_studio(
                            &well,
                            &local_brick,
                            il0,
                            xl0,
                            &survey,
                            &params,
                        );
                        let probe = if report.z_values_valid.len() >= 4 {
                            Some(
                                seis_agent::render_well_tie_studio_png(&report, &out_png)
                                    .map_err(seis_ops::OpError::from)?,
                            )
                        } else {
                            None
                        };
                        let tier = if apply_cal {
                            seis_ops::SafetyTier::InterpretationEdit
                        } else {
                            seis_ops::SafetyTier::ReadOnly
                        };
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.well.synthetic_tie"),
                            format!("Well-Tie Studio: {}", well.name),
                            tier,
                        );
                        if apply_cal && !report.total_shift_z.is_empty() {
                            delta.upsert_wells.push(seis_interp::apply_well_tie_calibration(
                                &well, &report, &survey,
                            ));
                        }
                        delta.provenance_summary = format!(
                            "Well-Tie '{}': r {:.3} -> {:.3} (bulk {:+.1} {}, phase {:+.0}°)",
                            report.well_name,
                            report.initial_corr,
                            report.tied_corr,
                            report.optimal_bulk_shift_z,
                            report.z_unit,
                            report.optimal_phase_deg
                        );
                        let mut rjson = json!({
                            "ok": true,
                            "well_name": report.well_name,
                            "wavelet_mode": report.wavelet_mode,
                            "wavelet_peak_hz": report.wavelet_peak_hz,
                            "initial_corr": report.initial_corr,
                            "bulk_phase_corr": report.bulk_phase_corr,
                            "tied_corr": report.tied_corr,
                            "optimal_bulk_shift_samples": report.optimal_bulk_shift_samples,
                            "optimal_bulk_shift_z": report.optimal_bulk_shift_z,
                            "optimal_phase_deg": report.optimal_phase_deg,
                            "max_local_stretch_pct": report.max_local_stretch_pct,
                            "applied_calibration": report.applied_calibration,
                            "passed": report.passed,
                            "calibrated_markers": report.calibrated_markers,
                            "diagnostics": report.diagnostics,
                            "execution_mode": "live_desktop",
                        });
                        if let Some(pm) = probe {
                            rjson["path"] = json!(pm.path);
                            rjson["probe"] = serde_json::to_value(&pm).unwrap_or(json!(null));
                        }
                        delta.report_json = rjson;
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::ComputeAvo {
                near_volume_id,
                mid_volume_id,
                far_volume_id,
                theta_near_deg,
                theta_mid_deg,
                theta_far_deg,
                fluid_factor_sigma,
                synthesize_if_missing,
                name_prefix,
                activate,
                output_path,
            } => {
                let ws_view = self.workspace_read_view();
                let n_vid = *near_volume_id;
                let m_vid = *mid_volume_id;
                let f_vid = *far_volume_id;
                let tn = *theta_near_deg;
                let tm = *theta_mid_deg;
                let tf = *theta_far_deg;
                let ff_sig = *fluid_factor_sigma;
                let synth_missing = *synthesize_if_missing;
                let prefix = name_prefix.clone().unwrap_or_default();
                let actv = *activate;
                let out_png = output_path.as_deref().map(std::path::PathBuf::from).unwrap_or_else(|| {
                    std::env::temp_dir().join(format!(
                        "seistect_avo_crossplot_{}_{}.png",
                        std::process::id(),
                        req_id
                    ))
                });
                self.set_agent_canvas_activity(
                    "compute_avo",
                    format!("{actor} · Running Shuey 2-Term Multi-Angle AVO…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "compute_avo".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.avo.shuey_attributes"),
                    format!("[{actor}] Shuey Multi-Angle AVO"),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let find_s = |vid: Option<usize>, kw: &str| -> Option<Arc<dyn seis_io::VolumeStore>> {
                            if let Some(id) = vid {
                                return ws_view.volume_by_id(VolumeId(id)).map(|e| Arc::clone(&e.store));
                            }
                            ws_view
                                .volumes
                                .iter()
                                .rev()
                                .find(|e| e.meta.name.to_ascii_lowercase().contains(kw))
                                .map(|e| Arc::clone(&e.store))
                        };
                        let mut extra_vols: Vec<seis_runtime::DeltaVolumeOutput> = Vec::new();
                        let (mut near_s, mut mid_s, mut far_s) = (
                            find_s(n_vid, "near"),
                            find_s(m_vid, "mid"),
                            find_s(f_vid, "far"),
                        );
                        if (near_s.is_none() || far_s.is_none()) && synth_missing {
                            let active_s = ws_view.active_volume().map(|v| v.store.survey());
                            let use_s = active_s.filter(|s| s.total_samples() <= 12_000_000);
                            let (sv, nb, mb, fb) = seis_attrib::generate_synthetic_avo_stacks(use_s, 64, 64, 128);
                            let na: Arc<dyn seis_io::VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(sv.clone(), nb));
                            let ma: Arc<dyn seis_io::VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(sv.clone(), mb));
                            let fa: Arc<dyn seis_io::VolumeStore> = Arc::new(seis_io::InMemoryVolume::new(sv, fb));
                            for (pk, nm, st) in [
                                ("near", "Angle Stack Near (10°)", Arc::clone(&na)),
                                ("mid", "Angle Stack Mid (22°)", Arc::clone(&ma)),
                                ("far", "Angle Stack Far (35°)", Arc::clone(&fa)),
                            ] {
                                extra_vols.push(seis_runtime::DeltaVolumeOutput {
                                    port_key: pk.into(),
                                    name: nm.into(),
                                    role: VolumeRole::SeismicRaw,
                                    storage_label: "RAM Cube".into(),
                                    provenance: "Shuey Synthetic AVO Stack".into(),
                                    store: st,
                                    sbrk_path: None,
                                    default_colormap: ColormapPreset::ArStandard,
                                    symmetric: true,
                                });
                            }
                            near_s = Some(na);
                            mid_s = Some(ma);
                            far_s = Some(fa);
                        }
                        let near_store = near_s.ok_or_else(|| {
                            seis_ops::OpError::MissingInput("Near angle stack not found".into())
                        })?;
                        let far_store = far_s.ok_or_else(|| {
                            seis_ops::OpError::MissingInput("Far angle stack not found".into())
                        })?;
                        let params = seis_attrib::AvoShueyParams {
                            theta_near_deg: tn,
                            theta_mid_deg: mid_s.as_ref().map(|_| tm.unwrap_or(22.0)),
                            theta_far_deg: tf,
                            fluid_factor_sigma: ff_sig,
                            background_slope_override: None,
                        };
                        let avo = seis_attrib::compute_avo_shuey_streaming(
                            near_store.as_ref(),
                            mid_s.as_deref(),
                            far_store.as_ref(),
                            &params,
                            &prefix,
                            &ctx.storage,
                            ctx,
                        )?;
                        let ff_store = Arc::clone(&avo.volumes[2].store);
                        let cls_store = Arc::clone(&avo.volumes[4].store);
                        let probe = seis_agent::render_avo_crossplot_probe_png(
                            &avo.summary,
                            ff_store.as_ref(),
                            cls_store.as_ref(),
                            &out_png,
                        )
                        .map_err(seis_ops::OpError::from)?;

                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.avo.shuey_attributes"),
                            "Shuey 2-Term Multi-Angle AVO",
                            seis_ops::SafetyTier::InterpretationEdit,
                        );
                        let offset = extra_vols.len();
                        delta.upsert_volumes.extend(extra_vols);
                        let prov = format!(
                            "Shuey AVO ({:?}°, k_bg={:.2})",
                            avo.summary.angles_deg, avo.summary.background_trend_slope
                        );
                        for v in avo.volumes {
                            delta.upsert_volumes.push(seis_runtime::DeltaVolumeOutput {
                                port_key: v.port_key,
                                name: v.name,
                                role: v.role,
                                storage_label: v.storage_label,
                                provenance: prov.clone(),
                                store: v.store,
                                sbrk_path: v.sbrk_path,
                                default_colormap: v.colormap,
                                symmetric: v.symmetric,
                            });
                        }
                        if actv {
                            delta.ui_hints.activate_volume_index = Some(offset + 2);
                        }
                        delta.ui_hints.focus_grid = avo.summary.top_class3_focus;
                        delta.provenance_summary = format!(
                            "Shuey AVO ({:?}°): k_bg={:.2} | Class III={} ({:.2}%), Class I={} ({:.2}%)",
                            avo.summary.angles_deg,
                            avo.summary.background_trend_slope,
                            avo.summary.class_counts[3],
                            avo.summary.class_pct[3],
                            avo.summary.class_counts[1],
                            avo.summary.class_pct[1],
                        );
                        delta.report_json = json!({
                            "ok": true,
                            "summary": avo.summary,
                            "path": probe.path,
                            "probe": probe,
                            "focus_grid": avo.summary.top_class3_focus,
                            "execution_mode": "live_desktop",
                        });
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::ClassifyTerminations {
                volume_id,
                min_downlap_pct,
                min_discordance_deg,
                promote_sequence_boundaries,
                emit_volume,
                slice_axis,
                slice_index,
                output_path,
            } => {
                let ws_view = self.workspace_read_view();
                let catalog = Arc::clone(&self.op_catalog);
                let vid = *volume_id;
                let min_dl = *min_downlap_pct;
                let min_deg = *min_discordance_deg;
                let promote = *promote_sequence_boundaries;
                let emit_vol = *emit_volume;
                let ax_s = slice_axis.clone().unwrap_or_else(|| "inline".into());
                let sidx_opt = *slice_index;
                let out_png = output_path.as_deref().map(std::path::PathBuf::from).unwrap_or_else(|| {
                    std::env::temp_dir().join(format!(
                        "seistect_wheeler_term_{}_{}.png",
                        std::process::id(),
                        req_id
                    ))
                });
                self.set_agent_canvas_activity(
                    "classify_terminations",
                    format!("{actor} · Classifying 3D stratal terminations & Wheeler hiatuses…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "classify_terminations".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.strat.termination_classify"),
                    format!("[{actor}] Classify Stratal Terminations"),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let mut pmap = seis_ops::ParamMap::new();
                        pmap.insert("min_downlap_pct", seis_ops::ParamValue::Float(min_dl));
                        pmap.insert("min_discordance_deg", seis_ops::ParamValue::Float(min_deg));
                        pmap.insert("promote_sequence_boundaries", seis_ops::ParamValue::Bool(promote));
                        pmap.insert("emit_volume", seis_ops::ParamValue::Bool(emit_vol));
                        let mut req = seis_runtime::OperatorRequest::new("seis.strat.termination_classify")
                            .with_params(pmap);
                        if let Some(id) = vid {
                            req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id });
                        }
                        let op = catalog.resolve_operator(req.operator_id.as_str(), req.backend_policy)?;
                        let mut delta = op.execute(&req, &ws_view, ctx)?;
                        let profiles: Vec<seis_interp::HorizonTerminationProfile> = delta
                            .report_json
                            .get("profiles")
                            .and_then(|v| serde_json::from_value(v.clone()).ok())
                            .unwrap_or_default();
                        let raw_e = vid
                            .and_then(|id| ws_view.volume_by_id(VolumeId(id)))
                            .or_else(|| ws_view.primary_raw_volume())
                            .ok_or_else(|| seis_ops::OpError::MissingInput("seismic".into()))?;
                        let rgt_e = ws_view
                            .paired_rgt_for(raw_e.meta.id)
                            .or_else(|| ws_view.latest_volume_by_role(VolumeRole::RelativeGeologicTime));
                        let ax = if ax_s.eq_ignore_ascii_case("crossline") || ax_s.eq_ignore_ascii_case("xl") {
                            SliceAxis::Crossline
                        } else {
                            SliceAxis::Inline
                        };
                        let survey = raw_e.store.survey();
                        let sidx = sidx_opt.unwrap_or_else(|| match ax {
                            SliceAxis::Crossline => profiles
                                .iter()
                                .find_map(|p| p.focus_grid.map(|f| f[1]))
                                .unwrap_or(survey.n_xl() / 2),
                            _ => profiles
                                .iter()
                                .find_map(|p| p.focus_grid.map(|f| f[0]))
                                .unwrap_or(survey.n_il() / 2),
                        });
                        let mut hors_render = ws_view.horizons.clone();
                        for uh in &delta.upsert_horizons {
                            if let Some(slot) = hors_render
                                .iter_mut()
                                .find(|h| h.name.eq_ignore_ascii_case(&uh.name))
                            {
                                *slot = uh.clone();
                            }
                        }
                        let probe = seis_agent::render_wheeler_terminations_probe_png(
                            raw_e.store.as_ref(),
                            rgt_e.map(|r| r.store.as_ref()),
                            ax,
                            sidx,
                            &hors_render,
                            &ws_view.faults,
                            &profiles,
                            &out_png,
                        )
                        .map_err(seis_ops::OpError::from)?;
                        if let Some(obj) = delta.report_json.as_object_mut() {
                            obj.insert("path".into(), json!(probe.path));
                            obj.insert("probe".into(), serde_json::to_value(&probe).unwrap_or(json!(null)));
                            obj.insert("execution_mode".into(), json!("live_desktop"));
                        }
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::VisualCritique {
                volume_id,
                output_path,
            } => {
                let ws_view = self.workspace_read_view();
                let vid = *volume_id;
                let out_png = output_path.as_deref().map(std::path::PathBuf::from).unwrap_or_else(|| {
                    std::env::temp_dir().join(format!(
                        "seistect_visual_critique_{}_{}.png",
                        std::process::id(),
                        req_id
                    ))
                });
                self.set_agent_canvas_activity(
                    "visual_critique",
                    format!("{actor} · Running Visual & Geometric Critique Suite…"),
                    None,
                    None,
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "visual_critique".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.qc.visual_critique"),
                    format!("[{actor}] Visual Critique Dossier"),
                    seis_ops::JobClass::InteractiveFast,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |_ctx| {
                        let raw_e = vid
                            .and_then(|id| ws_view.volume_by_id(VolumeId(id)))
                            .or_else(|| ws_view.primary_raw_volume())
                            .ok_or_else(|| seis_ops::OpError::MissingInput("seismic".into()))?;
                        let survey = raw_e.store.survey();
                        let critique = seis_interp::run_visual_critique_audit(
                            &ws_view.horizons,
                            &ws_view.faults,
                            &ws_view.polygons,
                            &ws_view.geobodies,
                            survey,
                        );
                        let probe = seis_agent::render_visual_critique_sheet_png(
                            raw_e.store.as_ref(),
                            &ws_view.horizons,
                            &ws_view.faults,
                            &ws_view.geobodies,
                            &ws_view.polygons,
                            &ws_view.wells,
                            &ws_view.structures,
                            &critique,
                            &out_png,
                        )
                        .map_err(seis_ops::OpError::from)?;
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.qc.visual_critique"),
                            "Visual Critique Dossier",
                            seis_ops::SafetyTier::ReadOnly,
                        );
                        delta.ui_hints.focus_grid = critique.primary_hotspot;
                        delta.provenance_summary = format!(
                            "Visual Critique: {:.1}/100 ({} flaw(s), {} high-severity)",
                            critique.visual_quality_score,
                            critique.flaw_count,
                            critique.high_severity_count
                        );
                        delta.report_json = json!({
                            "ok": true,
                            "critique": critique,
                            "path": probe.path,
                            "probe": probe,
                            "focus_grid": critique.primary_hotspot,
                            "execution_mode": "live_desktop",
                        });
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::ComputeDipVolumes => {
                let raw_entry = self.volumes.primary_raw();
                let raw_id = raw_entry.meta.id.0;
                let s = raw_entry.store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "compute_dip_volumes",
                    format!("{actor} · Computing 3D GST Dip & Coherence…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.attrib.gst_dip_set")
                    .with_input("seismic", seis_runtime::InputBinding::Volume { id: raw_id })
                    .activate(false)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "compute_dip_volumes".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Computing 3D GST Dip volumes")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("GST Dip rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::RunDiscoveryScan => {
                let s = self.volumes.primary_raw().store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "run_discovery_scan",
                    format!("{actor} · Running Autonomous Discovery Scan…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.detect.discovery_scan")
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_discovery_scan".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Autonomous Discovery Scan")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Discovery Scan rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ComputeSweetnessDag => {
                let raw_entry = self.volumes.primary_raw();
                let raw_id = raw_entry.meta.id.0;
                let s = raw_entry.store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "compute_sweetness_dag",
                    format!("{actor} · Computing 3D Sweetness…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.attrib.sweetness")
                    .with_input("seismic", seis_runtime::InputBinding::Volume { id: raw_id })
                    .with_output_name("Sweetness (DAG)")
                    .activate(false)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "compute_sweetness_dag".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Computing Sweetness (DAG)")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Sweetness rejected: {err}"));
                }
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
                let mut params = seis_ops::ParamMap::new();
                if let Some(v) = *half_window {
                    params.insert("half_window", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *low_hz {
                    params.insert("low_hz", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *high_hz {
                    params.insert("high_hz", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *freq_hz {
                    params.insert("freq_hz", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *cycles {
                    params.insert("cycles", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *phase_deg {
                    params.insert("phase_deg", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *correlation {
                    params.insert("correlation", seis_ops::ParamValue::Bool(v));
                    params.insert(
                        "mode",
                        seis_ops::ParamValue::Enum(if v {
                            "correlation".into()
                        } else {
                            "convolution".into()
                        }),
                    );
                }
                if let Some(v) = *max_filter_len {
                    params.insert("max_filter_len", seis_ops::ParamValue::Float(v));
                }
                if let Some(v) = *il_stepout {
                    params.insert("il_stepout", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *xl_stepout {
                    params.insert("xl_stepout", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *radius_xy {
                    params.insert("radius_xy", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *smooth_xy {
                    params.insert("smooth_xy", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *smooth_z {
                    params.insert("smooth_z", seis_ops::ParamValue::Int(v as i64));
                }
                if let Some(v) = *max_dip {
                    params.insert("max_dip", seis_ops::ParamValue::Float(v));
                }
                let mut req = seis_runtime::OperatorRequest::new(operator.trim().to_ascii_lowercase())
                    .with_input(
                        "seismic",
                        seis_runtime::InputBinding::Volume {
                            id: in_entry.meta.id.0,
                        },
                    )
                    .with_params(params)
                    .activate(*activate)
                    .with_backend_policy(self.op_backend_policy);
                if let Some(name) = output_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    req = req.with_output_name(name);
                }
                let s_in = in_entry.store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s_in.n_il().saturating_sub(1),
                        s_in.n_xl().saturating_sub(1),
                        s_in.n_z().saturating_sub(1),
                    ],
                );
                let op_title = operator.clone();
                self.set_agent_canvas_activity(
                    "compute_attribute",
                    format!("{actor} · Computing 3D {op_title}…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "compute_attribute".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Computing 3D {op_title}")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Attribute rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::BuildHorizonRgt {
                horizon_name,
                open_wheeler,
            } => {
                let hor_label = if let Some(hname) = horizon_name {
                    match self
                        .horizons
                        .iter()
                        .find(|h| h.name.eq_ignore_ascii_case(hname))
                    {
                        Some(h) => h.name.clone(),
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("Horizon '{hname}' not found"),
                            ));
                            return;
                        }
                    }
                } else if let Some(first) = self.horizons.first() {
                    first.name.clone()
                } else {
                    let _ = call.reply_tx.send(LiveBridgeResponse::err(
                        req_id,
                        "At least 1 interpreted horizon is required to build Horizon RGT",
                    ));
                    return;
                };
                let s = self.volumes.primary_raw().store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "build_horizon_rgt",
                    format!("{actor} · Flattening & building RGT on '{hor_label}'…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let params = seis_ops::ParamMap::new()
                    .with(
                        "horizon_name",
                        seis_ops::ParamValue::String(hor_label.clone()),
                    )
                    .with(
                        "open_wheeler",
                        seis_ops::ParamValue::Bool(open_wheeler.unwrap_or(false)),
                    );
                let req = seis_runtime::OperatorRequest::new("seis.rgt.build_horizon_rgt")
                    .with_params(params)
                    .activate(false)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "build_horizon_rgt".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Flattening & RGT ({hor_label})")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Horizon RGT rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::TransformRgtDomain {
                direction,
                object_types,
                object_names,
                volume_name,
                rgt_volume_name,
                rgt_units,
                create_copy,
            } => {
                let dir_str = direction
                    .clone()
                    .unwrap_or_else(|| "flattened_to_original".to_string());
                let units_str = rgt_units.clone().unwrap_or_else(|| "auto".to_string());
                let only_volume = volume_name.as_deref().is_some_and(|v| !v.trim().is_empty())
                    && object_types
                        .as_deref()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("none"));
                let (op_id, label, mut req) = if only_volume {
                    let vname = volume_name.clone().unwrap_or_default();
                    let req = seis_runtime::OperatorRequest::new("seis.rgt.unflatten_volume")
                        .with_input(
                            "volume",
                            seis_runtime::InputBinding::VolumeName { name: vname.clone() },
                        )
                        .with_params(
                            seis_ops::ParamMap::new()
                                .with("rgt_units", seis_ops::ParamValue::Enum(units_str.clone())),
                        )
                        .activate(true)
                        .with_backend_policy(self.op_backend_policy);
                    (
                        "unflatten_volume",
                        format!("[{actor}] Unflattening volume '{vname}'"),
                        req,
                    )
                } else {
                    let req = seis_runtime::OperatorRequest::new("seis.rgt.transform_objects")
                        .with_params(
                            seis_ops::ParamMap::new()
                                .with("direction", seis_ops::ParamValue::Enum(dir_str.clone()))
                                .with("rgt_units", seis_ops::ParamValue::Enum(units_str.clone()))
                                .with(
                                    "object_types",
                                    seis_ops::ParamValue::String(
                                        object_types
                                            .clone()
                                            .unwrap_or_else(|| "all".to_string()),
                                    ),
                                )
                                .with(
                                    "object_names",
                                    seis_ops::ParamValue::String(
                                        object_names.clone().unwrap_or_default(),
                                    ),
                                )
                                .with(
                                    "create_copy",
                                    seis_ops::ParamValue::Bool(create_copy.unwrap_or(false)),
                                ),
                        )
                        .with_backend_policy(self.op_backend_policy);
                    (
                        "transform_rgt_domain",
                        format!("[{actor}] Warping interps ({dir_str})"),
                        req,
                    )
                };
                if let Some(rgt_n) = rgt_volume_name
                    && !rgt_n.trim().is_empty()
                {
                    req = req.with_input(
                        "rgt",
                        seis_runtime::InputBinding::VolumeName {
                            name: rgt_n.clone(),
                        },
                    );
                }
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: op_id.into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(label),
                    cx,
                ) {
                    self.push_toast(ToastLevel::Error, format!("RGT domain transform rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::VerifyRgtOracle => {
                let s = self.volumes.active().store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "verify_rgt_oracle",
                    format!("{actor} · Verifying RGT monotonicity & flatness…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.qc.verify_rgt")
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "verify_rgt_oracle".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Verifying RGT Oracle")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("RGT Oracle rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::RunSpectrumQc => {
                let active_e = self.volumes.active();
                let vol_id = active_e.meta.id.0;
                let vol_name = active_e.meta.name.clone();
                let s = active_e.store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "run_spectrum_qc",
                    format!("{actor} · Running Amplitude Spectrum QC…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.qc.spectrum")
                    .with_input("seismic", seis_runtime::InputBinding::Volume { id: vol_id })
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_spectrum_qc".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Spectrum QC ({vol_name})")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Spectrum QC rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::RunGsdRgbProbe {
                freq_r_hz,
                freq_g_hz,
                freq_b_hz,
                cycles,
                phase_deg,
                correlation,
                horizon_name,
                base_horizon_name,
                stratal_alpha,
                half_window,
            } => {
                let top_hor = match horizon_name {
                    Some(hname) => match self
                        .horizons
                        .iter()
                        .find(|h| h.name.eq_ignore_ascii_case(hname))
                        .cloned()
                    {
                        Some(h) => Some(h),
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("Horizon '{hname}' not found"),
                            ));
                            return;
                        }
                    },
                    None => None,
                };
                let base_hor = if top_hor.is_some() {
                    match base_horizon_name {
                        Some(bname) => match self
                            .horizons
                            .iter()
                            .find(|h| h.name.eq_ignore_ascii_case(bname))
                            .cloned()
                        {
                            Some(h) => Some(h),
                            None => {
                                let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                    req_id,
                                    format!("Base horizon '{bname}' not found"),
                                ));
                                return;
                            }
                        },
                        None => None,
                    }
                } else {
                    None
                };
                let raw = self.volumes.active().clone();
                let store = raw.store.clone();
                let survey = store.survey().clone();
                let backend = self.engine.backend_arc();
                let freqs = [*freq_r_hz, *freq_g_hz, *freq_b_hz];
                let cycles_c = *cycles;
                let phase_c = *phase_deg;
                let corr_c = *correlation;
                let stratal_alpha_c = *stratal_alpha;
                let half_window_c = *half_window;
                let full_roi = (
                    [0, 0, 0],
                    [
                        survey.n_il().saturating_sub(1),
                        survey.n_xl().saturating_sub(1),
                        survey.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "run_gsd_rgb_probe",
                    format!(
                        "{actor} · Computing GSD RGB ({:.0}/{:.0}/{:.0} Hz)…",
                        freqs[0], freqs[1], freqs[2]
                    ),
                    None,
                    Some(full_roi),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_gsd_rgb_probe".into(),
                };
                let label = format!(
                    "[{actor}] GSD RGB Probe ({:.0}/{:.0}/{:.0} Hz)",
                    freqs[0], freqs[1], freqs[2]
                );
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.qc.gsd_rgb_probe"),
                    label,
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let t_bg = Instant::now();
                        let s0 = ctx.scope(0.0, 0.20, "Streaming volume for GSD RGB Probe");
                        // Preserve 100% native vertical Z Nyquist while capping RAM to ~12 MB even on 6+ GB cubes
                        let recon = seis_runtime::read_recon_volume_full_z(
                            store.as_ref(),
                            &survey,
                            3_000_000,
                            ctx,
                        )?;
                        let _ = &backend;
                        ctx.check_cancelled()?;
                        s0.finish();

                        let mode = if corr_c {
                            GsdMode::Correlation
                        } else {
                            GsdMode::Convolution
                        };
                        let dt_ms = recon.survey.z.step.max(1.0);
                        let s1 = ctx.scope(
                            0.20,
                            0.88,
                            format!(
                                "Fused FFT GSD RGB ({:.0}/{:.0}/{:.0} Hz)",
                                freqs[0], freqs[1], freqs[2]
                            ),
                        );
                        let [low_band, mid_band, high_band] = compute_gsd_rgb_fused_bricks(
                            &recon.brick,
                            dt_ms,
                            freqs,
                            cycles_c,
                            phase_c,
                            mode,
                            0.5,
                        );
                        ctx.check_cancelled()?;
                        s1.finish();

                        let s4 = ctx.scope(0.88, 1.0, "Summarizing RGB Probe");
                        let ds_hor = |h: &Horizon3D| -> Horizon3D {
                            if recon.strides == [1, 1, 1] {
                                return h.clone();
                            }
                            let r_il = recon.survey.n_il();
                            let r_xl = recon.survey.n_xl();
                            let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                            for ri in 0..r_il {
                                let si = (ri * recon.strides[0]).min(h.n_il.saturating_sub(1));
                                for rx in 0..r_xl {
                                    let sx = (rx * recon.strides[1]).min(h.n_xl.saturating_sub(1));
                                    if let Some(z) = h.get(si, sx) {
                                        dh.set(ri, rx, z / recon.strides[2] as f32);
                                    }
                                }
                            }
                            dh
                        };
                        let mean_of = |vals: &[f32]| -> f32 {
                            let mut sum = 0.0f64;
                            let mut cnt = 0usize;
                            for &v in vals {
                                if v.is_finite() {
                                    sum += v as f64;
                                    cnt += 1;
                                }
                            }
                            if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 }
                        };

                        let probe_json = if let Some(ref top) = top_hor {
                            let top_r = ds_hor(top);
                            let probe = if let Some(ref base) = base_hor {
                                let base_r = ds_hor(base);
                                extract_stratal_rgb_probe(
                                    &low_band,
                                    &mid_band,
                                    &high_band,
                                    &top_r,
                                    &base_r,
                                    stratal_alpha_c,
                                    half_window_c,
                                    freqs,
                                )
                            } else {
                                extract_horizon_rgb_probe(
                                    &low_band,
                                    &mid_band,
                                    &high_band,
                                    &top_r,
                                    half_window_c,
                                    freqs,
                                )
                            };
                            json!({
                                "label": probe.label,
                                "is_stratal": probe.is_stratal,
                                "valid_count": probe.valid_count,
                                "mean_r": mean_of(&probe.r_grid),
                                "mean_g": mean_of(&probe.g_grid),
                                "mean_b": mean_of(&probe.b_grid),
                            })
                        } else {
                            json!({
                                "label": "Full 3D GSD RGB Volumes",
                                "mean_r": mean_of(&low_band.data),
                                "mean_g": mean_of(&mid_band.data),
                                "mean_b": mean_of(&high_band.data),
                            })
                        };
                        s4.finish();
                        let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                        let payload = json!({
                            "freqs_hz": freqs,
                            "tuning_thickness_ms": [
                                tuning_thickness_ms(freqs[0]),
                                tuning_thickness_ms(freqs[1]),
                                tuning_thickness_ms(freqs[2]),
                            ],
                            "cycles": cycles_c,
                            "phase_deg": phase_c,
                            "mode": if corr_c { "correlation" } else { "convolution" },
                            "probe": probe_json,
                            "elapsed_ms": ms,
                        });
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.qc.gsd_rgb_probe"),
                            "GSD RGB Probe",
                            seis_ops::SafetyTier::ReadOnly,
                        );
                        delta.elapsed_ms = ms;
                        delta.provenance_summary = format!(
                            "GSD RGB {:.0}/{:.0}/{:.0} Hz ({cycles_c:.1}c, {phase_c:+.0}°)",
                            freqs[0], freqs[1], freqs[2]
                        );
                        delta.ui_hints.canvas_summary = Some(format!(
                            "GSD RGB {:.0}/{:.0}/{:.0} Hz ({ms:.0} ms)",
                            freqs[0], freqs[1], freqs[2]
                        ));
                        delta.report_json = payload;
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::GridHorizon {
                horizon_name,
                algorithm,
                scope,
                max_hole_size,
                max_search_radius,
                tension,
                idw_power,
                respect_faults,
                max_fault_tear,
                polygon_name,
                despike_before,
                smooth_passes,
                follow_seismic_trend,
                snap_to_seismic,
                min_reflector_corr,
                event,
                create_copy,
            } => {
                if !self
                    .horizons
                    .iter()
                    .any(|h| h.name.eq_ignore_ascii_case(horizon_name))
                {
                    let _ = call.reply_tx.send(LiveBridgeResponse::err(
                        req_id,
                        format!("Horizon '{horizon_name}' not found"),
                    ));
                    return;
                }
                if let Some(pn) = polygon_name
                    && !self
                        .polygons
                        .iter()
                        .any(|p| p.name.eq_ignore_ascii_case(pn))
                {
                    let _ = call.reply_tx.send(LiveBridgeResponse::err(
                        req_id,
                        format!("Polygon '{pn}' not found"),
                    ));
                    return;
                }
                let eff_scope = scope.clone().unwrap_or_else(|| {
                    if polygon_name.is_some() {
                        "inside_polygon".to_string()
                    } else {
                        "only_holes".to_string()
                    }
                });
                let eff_algo = algorithm
                    .clone()
                    .unwrap_or_else(|| "dip_guided_trend".to_string());
                let eff_ev = match event
                    .as_deref()
                    .unwrap_or("peak")
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "trough" => "trough",
                    "zero_pos" | "zero_crossing_pos_neg" => "zero_crossing_pos_neg",
                    "zero_neg" | "zero_crossing_neg_pos" => "zero_crossing_neg_pos",
                    _ => "peak",
                };
                let eff_trend = follow_seismic_trend.unwrap_or(true) || eff_algo == "dip_guided_trend";
                let eff_snap = snap_to_seismic.unwrap_or(eff_algo == "dip_guided_trend");
                let params = seis_ops::ParamMap::new()
                    .with(
                        "horizon_name",
                        seis_ops::ParamValue::String(horizon_name.clone()),
                    )
                    .with("algorithm", seis_ops::ParamValue::Enum(eff_algo.clone()))
                    .with("scope", seis_ops::ParamValue::Enum(eff_scope))
                    .with(
                        "max_hole_size",
                        seis_ops::ParamValue::Int(max_hole_size.unwrap_or(2500) as i64),
                    )
                    .with(
                        "max_search_radius",
                        seis_ops::ParamValue::Float(max_search_radius.unwrap_or(48.0)),
                    )
                    .with(
                        "tension",
                        seis_ops::ParamValue::Float(tension.unwrap_or(0.25)),
                    )
                    .with(
                        "idw_power",
                        seis_ops::ParamValue::Float(idw_power.unwrap_or(2.0)),
                    )
                    .with(
                        "respect_faults",
                        seis_ops::ParamValue::Bool(respect_faults.unwrap_or(true)),
                    )
                    .with(
                        "max_fault_tear",
                        seis_ops::ParamValue::Float(max_fault_tear.unwrap_or(5.5)),
                    )
                    .with(
                        "despike_before",
                        seis_ops::ParamValue::Bool(despike_before.unwrap_or(true)),
                    )
                    .with(
                        "smooth_passes",
                        seis_ops::ParamValue::Int(smooth_passes.unwrap_or(0) as i64),
                    )
                    .with(
                        "follow_seismic_trend",
                        seis_ops::ParamValue::Bool(eff_trend),
                    )
                    .with(
                        "snap_to_seismic",
                        seis_ops::ParamValue::Bool(eff_snap),
                    )
                    .with(
                        "min_reflector_corr",
                        seis_ops::ParamValue::Float(min_reflector_corr.unwrap_or(0.58)),
                    )
                    .with("snap_event", seis_ops::ParamValue::Enum(eff_ev.into()))
                    .with(
                        "create_copy",
                        seis_ops::ParamValue::Bool(create_copy.unwrap_or(false)),
                    );
                let mut req = seis_runtime::OperatorRequest::new("seis.interp.grid_horizon")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                if let Some(pn) = polygon_name {
                    req = req.with_input(
                        "polygon",
                        seis_runtime::InputBinding::Polygon { name: pn.clone() },
                    );
                }
                let s = self.volumes.primary_raw().store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "grid_horizon",
                    format!("{actor} · Gridding '{horizon_name}' ({eff_algo})…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "grid_horizon".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Gridding '{horizon_name}' ({eff_algo})")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Horizon grid rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ComputeFaultHorizonCutoffs {
                horizon_name,
                fault_name,
                save_heave_polygons,
            } => {
                let mut params = seis_ops::ParamMap::new()
                    .with(
                        "horizon_name",
                        seis_ops::ParamValue::String(horizon_name.clone()),
                    )
                    .with(
                        "save_polygons",
                        seis_ops::ParamValue::Bool(save_heave_polygons.unwrap_or(false)),
                    );
                if let Some(fnm) = fault_name {
                    params.insert("fault_name", seis_ops::ParamValue::String(fnm.clone()));
                }
                self.set_agent_canvas_activity(
                    "fault_horizon_cutoffs",
                    format!("{actor} · Computing fault cutoffs on '{horizon_name}'…"),
                    None,
                    None,
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.interp.fault_cutoffs")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "fault_horizon_cutoffs".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Fault-Horizon Cutoffs ({horizon_name})")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Fault cutoffs rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::SeedAndTrackHorizon {
                name,
                seed_il,
                seed_xl,
                seed_z,
                min_correlation,
            } => {
                let s = self.volumes.primary_raw().store.survey();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "seed_and_track_horizon",
                    format!("{actor} · Auto-tracking '{name}' (fault-constrained)…"),
                    Some([
                        (*seed_il).min(s.n_il().saturating_sub(1)),
                        (*seed_xl).min(s.n_xl().saturating_sub(1)),
                        (seed_z.round().max(0.0) as usize).min(s.n_z().saturating_sub(1)),
                    ]),
                    Some(full_roi),
                    true,
                );
                let params = seis_ops::ParamMap::new()
                    .with("name", seis_ops::ParamValue::String(name.clone()))
                    .with("seed_il", seis_ops::ParamValue::Int(*seed_il as i64))
                    .with("seed_xl", seis_ops::ParamValue::Int(*seed_xl as i64))
                    .with("seed_z", seis_ops::ParamValue::Float(*seed_z))
                    .with(
                        "min_correlation",
                        seis_ops::ParamValue::Float(min_correlation.clamp(0.3, 0.99)),
                    );
                let req = seis_runtime::OperatorRequest::new("seis.interp.track_horizon")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "seed_and_track_horizon".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Tracking horizon '{name}'")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Track horizon rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::DetectChannels {
                sigma_threshold,
                min_voxels,
                max_channels,
                min_aspect_ratio,
                persist_attributes,
            } => {
                let s = self.volume.survey().clone();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "detect_channels",
                    format!("{actor} · Extracting 3D channels (Sweetness + Curvature)…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let mut params = seis_ops::ParamMap::new();
                if let Some(v) = sigma_threshold {
                    params.insert("sigma_threshold", seis_ops::ParamValue::Float(*v));
                }
                if let Some(v) = min_voxels {
                    params.insert("min_voxels", seis_ops::ParamValue::Int(*v as i64));
                }
                if let Some(v) = max_channels {
                    params.insert("max_channels", seis_ops::ParamValue::Int(*v as i64));
                }
                if let Some(v) = min_aspect_ratio {
                    params.insert("min_aspect_ratio", seis_ops::ParamValue::Float(*v));
                }
                if let Some(v) = persist_attributes {
                    params.insert("persist_attributes", seis_ops::ParamValue::Bool(*v));
                }
                let req = seis_runtime::OperatorRequest::new("seis.detect.extract_channels")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "detect_channels".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Extract 3D Channels")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Channel extraction rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::InterpretFullSurvey {
                include_attributes,
                include_surfaces,
                include_faults,
                include_channels,
                include_salt_dhi,
                include_closures,
                max_faults,
                max_horizons,
                max_channels,
                max_bodies,
                max_closures,
            } => {
                let s = self.volume.survey().clone();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "interpret_full_survey",
                    format!("{actor} · Running Whole-Volume Interpretation Pipeline…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let mut params = seis_ops::ParamMap::new();
                if let Some(v) = include_attributes {
                    params.insert("include_attributes", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(v) = include_surfaces {
                    params.insert("include_surfaces", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(v) = include_faults {
                    params.insert("include_faults", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(v) = include_channels {
                    params.insert("include_channels", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(v) = include_salt_dhi {
                    params.insert("include_salt_dhi", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(v) = include_closures {
                    params.insert("include_closures", seis_ops::ParamValue::Bool(*v));
                }
                if let Some(mf) = max_faults {
                    params.insert("max_faults", seis_ops::ParamValue::Int(*mf as i64));
                }
                if let Some(mh) = max_horizons {
                    params.insert("max_horizons", seis_ops::ParamValue::Int(*mh as i64));
                }
                if let Some(mch) = max_channels {
                    params.insert("max_channels", seis_ops::ParamValue::Int(*mch as i64));
                }
                if let Some(mb) = max_bodies {
                    params.insert("max_salts", seis_ops::ParamValue::Int(*mb as i64));
                    params.insert("max_gas", seis_ops::ParamValue::Int(*mb as i64));
                }
                if let Some(mc) = max_closures {
                    params.insert("max_closures", seis_ops::ParamValue::Int(*mc as i64));
                }
                let req = seis_runtime::OperatorRequest::new("seis.detect.full_survey_pipeline")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "interpret_full_survey".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Whole-Volume Interpretation")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Full survey rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ExtractFaults {
                sigma,
                min_voxels,
                min_z_span,
                max_faults,
                low_is_fault,
                ..
            } => {
                let s = self.volume.survey().clone();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "extract_faults",
                    format!("{actor} · Extracting bedding-separated 3D faults…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let mut params = seis_ops::ParamMap::new();
                if let Some(sg) = sigma {
                    params.insert("sigma", seis_ops::ParamValue::Float(*sg));
                }
                if let Some(mv) = min_voxels {
                    params.insert("min_voxels", seis_ops::ParamValue::Int(*mv as i64));
                }
                if let Some(mz) = min_z_span {
                    params.insert("min_z_span", seis_ops::ParamValue::Int(*mz as i64));
                }
                if let Some(mf) = max_faults {
                    params.insert("max_faults", seis_ops::ParamValue::Int(*mf as i64));
                }
                if let Some(lf) = low_is_fault {
                    params.insert("low_is_fault", seis_ops::ParamValue::Bool(*lf));
                }
                let req = seis_runtime::OperatorRequest::new("seis.detect.extract_faults")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "extract_faults".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Extracting 3D Faults")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Extract faults rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::FindClosures {
                horizon_name,
                min_relief_samples,
                min_cells,
                max_closures,
            } => {
                let mut params = seis_ops::ParamMap::new();
                if let Some(hn) = horizon_name {
                    params.insert("horizon_name", seis_ops::ParamValue::String(hn.clone()));
                }
                if let Some(mr) = min_relief_samples {
                    params.insert("min_relief_samples", seis_ops::ParamValue::Float(*mr));
                }
                if let Some(mc) = min_cells {
                    params.insert("min_cells", seis_ops::ParamValue::Int(*mc as i64));
                }
                if let Some(mx) = max_closures {
                    params.insert("max_closures", seis_ops::ParamValue::Int(*mx as i64));
                }
                let req = seis_runtime::OperatorRequest::new("seis.detect.horizon_closures")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "find_closures".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Detecting Fault-Aware Closures")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Find closures rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::VerifyFramework => {
                let s = self.volume.survey().clone();
                let full_roi = (
                    [0, 0, 0],
                    [
                        s.n_il().saturating_sub(1),
                        s.n_xl().saturating_sub(1),
                        s.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "verify_framework",
                    format!("{actor} · Running Structural & Stratigraphic Framework Oracle…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let req = seis_runtime::OperatorRequest::new("seis.qc.framework_oracle")
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "verify_framework".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Framework Consistency Oracle")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Verify framework rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::DetectSaltAndDhi {
                mode,
                sigma,
                min_voxels,
                max_bodies,
            } => {
                let m = mode.trim().to_ascii_lowercase();
                let want_salt = m == "salt" || m == "both" || m == "all";
                let want_gas = m == "gas" || m == "dhi" || m == "both" || m == "all";
                let raw_store = self.volumes.primary_raw().store.clone();
                let survey = raw_store.survey().clone();
                let coh_store = self
                    .volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.role == VolumeRole::StructureCoherence)
                    .map(|e| e.store.clone());
                let dip_mag_store = self
                    .volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.role == VolumeRole::DipMagnitude)
                    .map(|e| e.store.clone());
                let dip_il_store = self
                    .volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.role == VolumeRole::DipInline)
                    .map(|e| e.store.clone());
                let dip_xl_store = self
                    .volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.role == VolumeRole::DipCrossline)
                    .map(|e| e.store.clone());
                let closures: Vec<seis_interp::Polygon3D> = self
                    .polygons
                    .iter()
                    .filter(|p| p.category.eq_ignore_ascii_case("Closure"))
                    .cloned()
                    .collect();
                let next_gb0 = self.geobodies.iter().map(|g| g.id).max().unwrap_or(0) + 1;
                let next_st0 = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                let sigma_v = sigma.unwrap_or(2.2);
                let min_vox_salt = min_voxels.unwrap_or(40);
                let min_vox_gas = min_voxels.unwrap_or(18);
                let max_b_salt = max_bodies.unwrap_or(3);
                let max_b_gas = max_bodies.unwrap_or(4);
                let full_roi = (
                    [0, 0, 0],
                    [
                        survey.n_il().saturating_sub(1),
                        survey.n_xl().saturating_sub(1),
                        survey.n_z().saturating_sub(1),
                    ],
                );
                self.set_agent_canvas_activity(
                    "detect_salt_and_dhi",
                    format!("{actor} · Scanning Salt & Gas DHI anomalies…"),
                    None,
                    Some(full_roi),
                    true,
                );
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "detect_salt_and_dhi".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.detect.salt_and_dhi"),
                    format!("[{actor}] Salt & DHI Detection ({mode})"),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let t_bg = Instant::now();
                        let s0 = ctx.scope(0.0, 0.25, "Streaming volume for Salt & DHI scan");
                        let recon = seis_runtime::read_recon_volume(
                            raw_store.as_ref(),
                            &survey,
                            4_200_000,
                            ctx,
                        )?;
                        let strides = recon.strides;
                        let reuse_full = strides == [1, 1, 1];
                        let coh_b = if reuse_full {
                            coh_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&survey)))
                        } else {
                            None
                        };
                        let dip_mag_b = if reuse_full {
                            dip_mag_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&survey)))
                        } else {
                            None
                        };
                        let dip_il_b = if reuse_full {
                            dip_il_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&survey)))
                        } else {
                            None
                        };
                        let dip_xl_b = if reuse_full {
                            dip_xl_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&survey)))
                        } else {
                            None
                        };
                        ctx.check_cancelled()?;
                        s0.finish();

                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.detect.salt_and_dhi"),
                            "Salt & DHI Detection",
                            seis_ops::SafetyTier::InterpretationEdit,
                        );
                        let mut created = Vec::new();
                        let mut next_gb = next_gb0;
                        let mut next_st = next_st0;

                        let lift_gb_st =
                            |gb: &mut seis_interp::Geobody3D, st: &mut seis_interp::GeologicalStructure| {
                                if strides == [1, 1, 1] {
                                    return;
                                }
                                let lim = [
                                    survey.n_il().saturating_sub(1),
                                    survey.n_xl().saturating_sub(1),
                                    survey.n_z().saturating_sub(1),
                                ];
                                for k in 0..3 {
                                    gb.bbox_min[k] = (gb.bbox_min[k] * strides[k]).min(lim[k]);
                                    gb.bbox_max[k] =
                                        (gb.bbox_max[k] * strides[k] + strides[k].saturating_sub(1))
                                            .min(lim[k]);
                                    gb.centroid_grid[k] =
                                        (gb.centroid_grid[k] * strides[k] as f32).min(lim[k] as f32);
                                    st.roi_min[k] = (st.roi_min[k] * strides[k]).min(lim[k]);
                                    st.roi_max[k] =
                                        (st.roi_max[k] * strides[k] + strides[k].saturating_sub(1))
                                            .min(lim[k]);
                                    st.focus_grid[k] = (st.focus_grid[k] * strides[k]).min(lim[k]);
                                }
                                gb.voxels.lift_strided(
                                    strides,
                                    [lim[0] as u32, lim[1] as u32, lim[2] as u32],
                                );
                            };

                        if want_salt {
                            let s1 = ctx.scope(0.25, 0.60, "Detecting salt diapirs");
                            let salts = detect_salt_diapirs(
                                &recon.brick,
                                coh_b.as_ref(),
                                dip_mag_b.as_ref(),
                                &recon.survey,
                                min_vox_salt,
                                max_b_salt,
                                next_gb,
                                next_st,
                            );
                            next_gb += salts.len();
                            next_st += salts.len();
                            for (mut gb, mut st) in salts {
                                lift_gb_st(&mut gb, &mut st);
                                created.push(json!({
                                    "structure_id": st.id,
                                    "name": st.name,
                                    "kind": st.kind,
                                    "confidence": st.confidence,
                                    "focus_grid": st.focus_grid,
                                    "summary": st.summary,
                                }));
                                delta.upsert_geobodies.push(gb);
                                delta.upsert_structures.push(st);
                            }
                            ctx.check_cancelled()?;
                            s1.finish();
                        }
                        if want_gas {
                            let s2 = ctx.scope(0.60, 1.0, "Detecting gas bright-spot DHIs");
                            let dhi_ctx = DhiDetectContext {
                                dip_il: dip_il_b.as_ref(),
                                dip_xl: dip_xl_b.as_ref(),
                                closures: if reuse_full { &closures } else { &[] },
                                include_hard_lithology: false,
                            };
                            let gas = detect_gas_dhi_anomalies_gated(
                                &recon.brick,
                                None,
                                None,
                                &dhi_ctx,
                                &recon.survey,
                                sigma_v,
                                min_vox_gas,
                                max_b_gas,
                                next_gb,
                                next_st,
                            );
                            for (mut gb, mut st) in gas {
                                lift_gb_st(&mut gb, &mut st);
                                created.push(json!({
                                    "structure_id": st.id,
                                    "name": st.name,
                                    "kind": st.kind,
                                    "confidence": st.confidence,
                                    "focus_grid": st.focus_grid,
                                    "summary": st.summary,
                                }));
                                delta.upsert_geobodies.push(gb);
                                delta.upsert_structures.push(st);
                            }
                            ctx.check_cancelled()?;
                            s2.finish();
                        }

                        let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                        let n = created.len();
                        delta.elapsed_ms = ms;
                        delta.provenance_summary =
                            format!("Detected {n} salt/DHI structure(s) ({ms:.0} ms)");
                        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
                        delta.ui_hints.reveal_new_interp_objects = n > 0;
                        delta.report_json = json!({
                            "execution_mode": "live_desktop",
                            "detected_count": n,
                            "structures": created,
                            "recon_strides": strides,
                            "elapsed_ms": ms,
                        });
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::SeismicStructureScan {
                volume_id,
                structure_kind,
                mode,
                sigma,
                min_voxels,
                max_bodies,
                polygon_name,
                ..
            } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert(
                    "structure_kind",
                    seis_ops::ParamValue::String(structure_kind.clone()),
                );
                params.insert("mode", seis_ops::ParamValue::Enum(mode.clone()));
                if let Some(sg) = *sigma {
                    params.insert("sigma", seis_ops::ParamValue::Float(sg));
                }
                if let Some(mv) = *min_voxels {
                    params.insert("min_voxels", seis_ops::ParamValue::Int(mv as i64));
                }
                if let Some(mb) = *max_bodies {
                    params.insert("max_bodies", seis_ops::ParamValue::Int(mb as i64));
                }
                let mut req = seis_runtime::OperatorRequest::new("seis.detect.structure_scan")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                if let Some(vid) = *volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                if let Some(pname) = polygon_name {
                    req = req.with_input(
                        "polygon",
                        seis_runtime::InputBinding::Polygon {
                            name: pname.clone(),
                        },
                    );
                }
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "seismic_structure_scan".into(),
                };
                self.set_agent_canvas_activity(
                    "seismic_structure_scan",
                    format!("{actor} · Scanning {structure_kind} structures…"),
                    None,
                    None,
                    true,
                );
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Structure Scan ({structure_kind})")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Structure scan rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ExtractGeobodies {
                volume_id,
                threshold_sigma,
                min_voxels,
                max_bodies,
            } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert("threshold", seis_ops::ParamValue::Float(*threshold_sigma));
                params.insert("min_voxels", seis_ops::ParamValue::Int(*min_voxels as i64));
                params.insert("max_bodies", seis_ops::ParamValue::Int(*max_bodies as i64));
                let mut req = seis_runtime::OperatorRequest::new("seis.detect.extract_geobodies")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                if let Some(vid) = *volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "extract_geobodies".into(),
                };
                self.set_agent_canvas_activity(
                    "extract_geobodies",
                    format!("{actor} · Extracting 3D geobodies…"),
                    None,
                    None,
                    true,
                );
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Extract 3D Geobodies")),
                    cx,
                ) {
                    self.agent_activity = None;
                    self.push_toast(ToastLevel::Error, format!("Extract geobodies rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::VerifyHorizonOracle { horizon_name } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert(
                    "horizon_name",
                    seis_ops::ParamValue::String(horizon_name.clone()),
                );
                let req = seis_runtime::OperatorRequest::new("seis.qc.verify_horizon")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "verify_horizon".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Horizon QC ({horizon_name})")),
                    cx,
                ) {
                    self.push_toast(ToastLevel::Error, format!("Verify horizon rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::VerifyWellTieOracle {
                well_name,
                wavelet_hz,
            } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert("well_name", seis_ops::ParamValue::String(well_name.clone()));
                params.insert("wavelet_hz", seis_ops::ParamValue::Float(*wavelet_hz));
                let req = seis_runtime::OperatorRequest::new("seis.qc.verify_well_tie")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "verify_well_tie".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Well-Tie QC ({well_name})")),
                    cx,
                ) {
                    self.push_toast(ToastLevel::Error, format!("Verify well tie rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::ExtractHorizonAttribute {
                horizon_name,
                mode,
                half_window,
            } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert(
                    "horizon_name",
                    seis_ops::ParamValue::String(horizon_name.clone()),
                );
                params.insert("mode", seis_ops::ParamValue::Enum(mode.clone()));
                params.insert("half_window", seis_ops::ParamValue::Int(*half_window as i64));
                let req = seis_runtime::OperatorRequest::new("seis.surface.horizon_attribute")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "extract_horizon_attribute".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Horizon Attribute ({horizon_name})")),
                    cx,
                ) {
                    self.push_toast(
                        ToastLevel::Error,
                        format!("Horizon attribute rejected: {err}"),
                    );
                }
                cx.notify();
                return;
            }
            AgentCommand::RunFrequencyForwardModel {
                well_name,
                freq_min_hz,
                freq_max_hz,
                step_hz,
            } => {
                let mut params = seis_ops::ParamMap::new();
                params.insert("well_name", seis_ops::ParamValue::String(well_name.clone()));
                params.insert("freq_min_hz", seis_ops::ParamValue::Float(*freq_min_hz));
                params.insert("freq_max_hz", seis_ops::ParamValue::Float(*freq_max_hz));
                params.insert("step_hz", seis_ops::ParamValue::Float(*step_hz));
                let req = seis_runtime::OperatorRequest::new("seis.qc.frequency_sweep")
                    .with_params(params)
                    .with_backend_policy(self.op_backend_policy);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "run_frequency_forward_model".into(),
                };
                if let Err(err) = self.submit_operator_job(
                    req,
                    origin,
                    Some((req_id, call.reply_tx)),
                    Some(format!("[{actor}] Frequency Forward Model ({well_name})")),
                    cx,
                ) {
                    self.push_toast(ToastLevel::Error, format!("Forward model rejected: {err}"));
                }
                cx.notify();
                return;
            }
            AgentCommand::CheckAttributeQcGate {
                horizon_name,
                corr_threshold,
                gsd_freq_hz,
            } => {
                let Some(hor) = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(horizon_name))
                    .cloned()
                else {
                    let _ = call.reply_tx.send(LiveBridgeResponse::err(
                        req_id,
                        format!("Horizon '{horizon_name}' not found"),
                    ));
                    return;
                };
                let store = self.volumes.active().store.clone();
                let survey = store.survey().clone();
                let corr_thr = *corr_threshold;
                let gsd_hz = *gsd_freq_hz;
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "check_attribute_qc_gate".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.qc.attribute_stop_gate"),
                    format!("[{actor}] Attribute QC Gate ({})", hor.name),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let t_bg = Instant::now();
                        let s0 = ctx.scope(0.0, 0.20, "Streaming volume for Attribute QC Gate");
                        let recon = seis_runtime::read_recon_volume_full_z(
                            store.as_ref(),
                            &survey,
                            2_500_000,
                            ctx,
                        )?;
                        let dt_ms = recon.survey.z.step.max(1.0);
                        let eval_h = if recon.strides == [1, 1, 1] {
                            hor.clone()
                        } else {
                            let r_il = recon.survey.n_il();
                            let r_xl = recon.survey.n_xl();
                            let mut dh = Horizon3D::new(hor.name.clone(), r_il, r_xl, hor.color);
                            for ri in 0..r_il {
                                let si = (ri * recon.strides[0]).min(hor.n_il.saturating_sub(1));
                                for rx in 0..r_xl {
                                    let sx = (rx * recon.strides[1]).min(hor.n_xl.saturating_sub(1));
                                    if let Some(z) = hor.get(si, sx) {
                                        dh.set(ri, rx, z / recon.strides[2] as f32);
                                    }
                                }
                            }
                            dh
                        };
                        ctx.check_cancelled()?;
                        s0.finish();

                        let s1 = ctx.scope(0.20, 0.55, "Extracting amplitude & envelope suite");
                        let m_rms = extract_horizon_attribute(
                            &recon.brick,
                            &eval_h,
                            HorizonAttrMode::RmsWindow { half_window: 3 },
                        );
                        let m_ri = extract_horizon_attribute(
                            &recon.brick,
                            &eval_h,
                            HorizonAttrMode::ReflectionIntensity {
                                half_window: 3,
                                dt_ms_x10: (dt_ms * 10.0).round().clamp(1.0, 1000.0) as u16,
                            },
                        );
                        let m_maxp = extract_horizon_attribute(
                            &recon.brick,
                            &eval_h,
                            HorizonAttrMode::MaxPositive { half_window: 3 },
                        );
                        let m_minn = extract_horizon_attribute(
                            &recon.brick,
                            &eval_h,
                            HorizonAttrMode::MinNegative { half_window: 3 },
                        );
                        let env_brick =
                            RustCpuBackend.compute_brick(&recon.brick, &AttributeKind::Envelope, dt_ms);
                        let m_env =
                            extract_horizon_attribute(&env_brick, &eval_h, HorizonAttrMode::Amplitude);
                        drop(env_brick);
                        ctx.check_cancelled()?;
                        s1.finish();

                        let s2 = ctx.scope(0.55, 0.85, "Fused GSD stability & similarity QC");
                        let [gsd_lo, gsd_mid, gsd_hi] = compute_gsd_rgb_fused_bricks(
                            &recon.brick,
                            dt_ms,
                            [(gsd_hz - 2.0).max(5.0), gsd_hz, (gsd_hz + 2.0).min(120.0)],
                            3.0,
                            0.0,
                            GsdMode::Correlation,
                            0.5,
                        );
                        let m_gsd_lo =
                            extract_horizon_attribute(&gsd_lo, &eval_h, HorizonAttrMode::Amplitude);
                        let m_gsd =
                            extract_horizon_attribute(&gsd_mid, &eval_h, HorizonAttrMode::Amplitude);
                        let m_gsd_hi =
                            extract_horizon_attribute(&gsd_hi, &eval_h, HorizonAttrMode::Amplitude);
                        drop((gsd_lo, gsd_mid, gsd_hi));
                        ctx.check_cancelled()?;

                        let sim_brick = RustCpuBackend.compute_brick(
                            &recon.brick,
                            &AttributeKind::Similarity {
                                il_stepout: 1,
                                xl_stepout: 1,
                                z_half_window: 4,
                            },
                            dt_ms,
                        );
                        let m_sim =
                            extract_horizon_attribute(&sim_brick, &eval_h, HorizonAttrMode::Amplitude);
                        drop(sim_brick);
                        s2.finish();

                        let stability = verify_slice_parameter_stability(
                            format!("GSD {gsd_hz:.0} Hz ±2 Hz"),
                            &m_gsd,
                            &m_gsd_lo,
                            &m_gsd_hi,
                            0.70,
                        );
                        let rep = evaluate_attribute_qc_stop_gate(
                            &[
                                ("RMS", &m_rms),
                                ("ReflectionIntensity", &m_ri),
                                ("MaxPositive", &m_maxp),
                                ("MinNegative", &m_minn),
                                ("Envelope", &m_env),
                                ("GSD", &m_gsd),
                                ("Similarity", &m_sim),
                            ],
                            corr_thr,
                            Some(stability),
                        );
                        let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.qc.attribute_stop_gate"),
                            "Attribute QC Stop-Gate",
                            seis_ops::SafetyTier::ReadOnly,
                        );
                        delta.elapsed_ms = ms;
                        delta.provenance_summary = format!(
                            "QC Stop-Gate on '{}': passed={}, retained {}/{} independent attrs ({ms:.0} ms)",
                            hor.name,
                            rep.passed,
                            rep.retained_attributes.len(),
                            rep.attribute_names.len()
                        );
                        delta.report_json = serde_json::to_value(rep).unwrap_or_else(|_| json!({}));
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
            }
            AgentCommand::RenderVisualProbe {
                kind,
                index,
                output_path,
                volume_id,
                horizon_name,
                x_curve,
                y_curve,
                preset,
                view,
                yaw_deg,
                pitch_deg,
                distance,
                show_slices,
                show_horizon_diff,
            } => {
                let entry = match *volume_id {
                    Some(id) => match self.volumes.get(VolumeId(id)) {
                        Some(e) => e.clone(),
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("VolumeId({id}) not found"),
                            ));
                            return;
                        }
                    },
                    None => self.volumes.active().clone(),
                };
                let kind_c = kind.clone();
                let idx_c = *index;
                let out_path_c = PathBuf::from(output_path);
                let h_name_c = horizon_name.clone();
                let x_c = x_curve.clone();
                let y_c = y_curve.clone();
                let horizons_snap = self.horizons.clone();
                let faults_snap = self.faults.clone();
                let geobodies_snap = self.geobodies.clone();
                let polygons_snap = self.polygons.clone();
                let wells_snap = self.wells.clone();
                let structures_snap = self.structures.clone();
                let preset_c = preset.clone();
                let view_c = view.clone();
                let yaw_c = *yaw_deg;
                let pitch_c = *pitch_deg;
                let dist_c = *distance;
                let show_slices_c = *show_slices;
                let show_hdiff_c = show_horizon_diff.clone();
                let cur_slices = [self.il_idx, self.xl_idx, self.z_idx];
                let agent_roi_snap = self.agent_activity.as_ref().and_then(|a| a.roi);
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "render_visual_probe".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.qc.visual_probe"),
                    format!("[{actor}] Visual Probe ({kind_c})"),
                    seis_ops::JobClass::InteractiveFast,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let t_bg = Instant::now();
                        let resolve_h = |name: Option<&str>| -> Result<&Horizon3D, seis_ops::OpError> {
                            if let Some(n) = name {
                                horizons_snap
                                    .iter()
                                    .find(|h| h.name.eq_ignore_ascii_case(n))
                                    .ok_or_else(|| {
                                        seis_ops::OpError::MissingInput(format!("Horizon '{n}' not found"))
                                    })
                            } else {
                                horizons_snap
                                    .iter()
                                    .find(|h| h.visible && h.pick_count() > 0)
                                    .or_else(|| horizons_snap.iter().find(|h| h.pick_count() > 0))
                                    .ok_or_else(|| {
                                        seis_ops::OpError::MissingInput(
                                            "No interpreted horizon available for map probe".into(),
                                        )
                                    })
                            }
                        };
                        let s = entry.store.survey();
                        let map_err = |e: String| seis_ops::OpError::Validation(e);
                        let meta = match kind_c.to_ascii_lowercase().as_str() {
                            "3d_scene" | "3d" | "scene3d" => seis_agent::render_3d_scene_probe_png(
                                entry.store.as_ref(),
                                &horizons_snap,
                                &faults_snap,
                                &geobodies_snap,
                                &polygons_snap,
                                &wells_snap,
                                &structures_snap,
                                &seis_agent::Scene3dProbeOptions {
                                    preset: preset_c.unwrap_or_else(|| "clean".into()),
                                    view: view_c.unwrap_or_else(|| "iso".into()),
                                    yaw_deg: yaw_c,
                                    pitch_deg: pitch_c,
                                    distance: dist_c,
                                    slice_indices: Some(cur_slices),
                                    show_slices: show_slices_c,
                                    horizon_opacity: None,
                                    polygon_style: None,
                                    show_horizon_diff: show_hdiff_c,
                                    agent_scan_roi: agent_roi_snap,
                                    width: 1280,
                                    height: 800,
                                },
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            "horizon_diff" | "diff" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let (m, _) = seis_agent::render_horizon_diff_probe_png(
                                    h,
                                    s,
                                    &out_path_c,
                                )
                                .map_err(map_err)?;
                                m
                            }
                            "inline" => render_section_probe_annotated_png(
                                entry.store.as_ref(),
                                SliceAxis::Inline,
                                idx_c,
                                &horizons_snap,
                                &faults_snap,
                                &geobodies_snap,
                                &polygons_snap,
                                &wells_snap,
                                entry.meta.role.default_colormap(),
                                entry.meta.role.is_symmetric(),
                                None,
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            "crossline" => render_section_probe_annotated_png(
                                entry.store.as_ref(),
                                SliceAxis::Crossline,
                                idx_c,
                                &horizons_snap,
                                &faults_snap,
                                &geobodies_snap,
                                &polygons_snap,
                                &wells_snap,
                                entry.meta.role.default_colormap(),
                                entry.meta.role.is_symmetric(),
                                None,
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            "zslice" => render_section_probe_annotated_png(
                                entry.store.as_ref(),
                                SliceAxis::ZSlice,
                                idx_c,
                                &horizons_snap,
                                &faults_snap,
                                &geobodies_snap,
                                &polygons_snap,
                                &wells_snap,
                                entry.meta.role.default_colormap(),
                                entry.meta.role.is_symmetric(),
                                None,
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            "horizon_structure" | "structure" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let map = extract_horizon_structure_map(h, s);
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(h),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: ColormapPreset::Roma,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "horizon_dip" | "dip" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let map = extract_horizon_dip_map(h, s, 5.0);
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(h),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: ColormapPreset::Viridis,
                                        light_contour_ink: true,
                                        relief_strength: 0.50,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "horizon_azimuth" | "azimuth" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let map = extract_horizon_azimuth_map(h, s, 5.0);
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(h),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: ColormapPreset::Spectrum,
                                        relief_strength: 0.45,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "horizon_curvature" | "curvature" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let map = extract_horizon_curvature_map(h, s, 5.0);
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(h),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: ColormapPreset::SeismicRwb,
                                        relief_strength: 0.50,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "horizon_rms" | "horizon_amp" | "horizon_amplitude" => {
                                let h = resolve_h(h_name_c.as_deref())?;
                                let is_amp = kind_c.eq_ignore_ascii_case("horizon_amp")
                                    || kind_c.eq_ignore_ascii_case("horizon_amplitude");
                                let mode = if is_amp {
                                    HorizonAttrMode::Amplitude
                                } else {
                                    HorizonAttrMode::RmsWindow { half_window: 4 }
                                };
                                let map = seis_runtime::extract_horizon_attribute_streaming_store(
                                    entry.store.as_ref(),
                                    s,
                                    h,
                                    mode,
                                    ctx,
                                )?;
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(h),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: if is_amp {
                                            ColormapPreset::SeismicRwb
                                        } else {
                                            ColormapPreset::Turbo
                                        },
                                        relief_strength: 0.52,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "isopach" => {
                                if horizons_snap.len() < 2 {
                                    return Err(seis_ops::OpError::MissingInput(
                                        "Isopach probe requires at least 2 horizons".into(),
                                    ));
                                }
                                let (map, _) =
                                    compute_isopach(&horizons_snap[0], &horizons_snap[1], s);
                                render_cartographic_surface_map_png(
                                    &map,
                                    s,
                                    Some(&horizons_snap[0]),
                                    &faults_snap,
                                    &wells_snap,
                                    &CartographicMapStyle {
                                        colormap: ColormapPreset::Terrain,
                                        relief_strength: 0.55,
                                        ..CartographicMapStyle::default()
                                    },
                                    &out_path_c,
                                )
                                .map_err(map_err)?
                            }
                            "well_composite" => render_well_composite_probe_png(
                                entry.store.as_ref(),
                                &wells_snap,
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            "crossplot" => render_crossplot_probe_png(
                                &wells_snap,
                                x_c.as_deref().unwrap_or("GR"),
                                y_c.as_deref().unwrap_or("RHOB"),
                                &out_path_c,
                            )
                            .map_err(map_err)?,
                            other => {
                                return Err(seis_ops::OpError::InvalidParam {
                                    key: "kind".into(),
                                    message: format!("Unknown visual probe kind '{other}'"),
                                });
                            }
                        };
                        let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.qc.visual_probe"),
                            "Visual Probe",
                            seis_ops::SafetyTier::ReadOnly,
                        );
                        delta.elapsed_ms = ms;
                        delta.provenance_summary =
                            format!("Rendered {} probe -> {}", meta.kind, meta.path);
                        delta.report_json =
                            serde_json::to_value(&meta).unwrap_or_else(|_| json!({}));
                        Ok(delta)
                    },
                    cx,
                );
                cx.notify();
                return;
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
                let entry = match *volume_id {
                    Some(id) => match self.volumes.get(VolumeId(id)) {
                        Some(e) => e.clone(),
                        None => {
                            let _ = call.reply_tx.send(LiveBridgeResponse::err(
                                req_id,
                                format!("VolumeId({id}) not found"),
                            ));
                            return;
                        }
                    },
                    None => self.volumes.active().clone(),
                };
                let s = entry.store.survey().clone();
                let poly_opt = polygon_name.as_deref().and_then(|pn| {
                    self.polygons
                        .iter()
                        .find(|p| p.name.eq_ignore_ascii_case(pn))
                        .cloned()
                });
                let base_region = poly_opt
                    .as_ref()
                    .and_then(|p| InterpGridRegion::from_polygon(p, &s, 8))
                    .unwrap_or_else(|| InterpGridRegion::full_survey(&s));
                let region = InterpGridRegion {
                    il_min: il_min.unwrap_or(base_region.il_min),
                    il_max: il_max.unwrap_or(base_region.il_max),
                    xl_min: xl_min.unwrap_or(base_region.xl_min),
                    xl_max: xl_max.unwrap_or(base_region.xl_max),
                    z_min: z_min.unwrap_or(base_region.z_min),
                    z_max: z_max.unwrap_or(base_region.z_max),
                    il_step: il_step.unwrap_or(1).max(1),
                    xl_step: xl_step.unwrap_or(1).max(1),
                }
                .clamped(s.n_il(), s.n_xl(), s.n_z());
                self.interp_grid = region;
                if let Some(sb) = *show_grid_box {
                    self.show_interp_grid_box = sb;
                }
                let h_name_c = horizon_name.clone();
                let mode_c = mode.clone();
                let seeds_c = seeds.clone();
                let event_c = event.clone();
                let min_corr_c = min_correlation.unwrap_or(0.68).clamp(0.25, 0.99);
                let max_dip_c = max_dip.unwrap_or(4).clamp(1, 16);
                let dip_guided_c = dip_guided.unwrap_or(false);
                let snap_after_c = snap_after_interpolate.unwrap_or(true);
                let smooth_c = smooth_passes.unwrap_or(0);
                let existing_hor = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(&h_name_c))
                    .cloned();
                let n_hors = self.horizons.len();
                let faults_snap = self.faults.clone();
                let dip_il_store = if dip_guided_c {
                    self.volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::DipInline)
                        .map(|e| e.store.clone())
                } else {
                    None
                };
                let dip_xl_store = if dip_guided_c {
                    self.volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::DipCrossline)
                        .map(|e| e.store.clone())
                } else {
                    None
                };
                let origin = seis_runtime::JobOrigin::Agent {
                    actor: actor.clone(),
                    req_id,
                    tool_name: "interpret_grid".into(),
                };
                self.submit_closure_job(
                    seis_ops::OperatorId::new("seis.interp.interpret_grid"),
                    format!("[{actor}] Interpret Grid ({h_name_c})"),
                    seis_ops::JobClass::ComputeHeavy,
                    origin,
                    Some((req_id, call.reply_tx)),
                    move |ctx| {
                        let t_bg = Instant::now();
                        let track_event = match event_c
                            .as_deref()
                            .unwrap_or("peak")
                            .to_ascii_lowercase()
                            .as_str()
                        {
                            "trough" | "negative" | "-" => TrackEvent::Trough,
                            "zero_pos" | "zero_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
                            "zero_neg" | "zero_neg_pos" => TrackEvent::ZeroCrossingNegPos,
                            _ => TrackEvent::Peak,
                        };
                        let cfg = TrackerConfig {
                            event: track_event,
                            min_correlation: min_corr_c,
                            max_dip_samples: max_dip_c,
                            ..Default::default()
                        };
                        let recon = seis_runtime::read_recon_volume(
                            entry.store.as_ref(),
                            &s,
                            12_000_000,
                            ctx,
                        )?;
                        let strides = recon.strides;
                        let reuse_full = strides == [1, 1, 1];
                        let dip_pair = if dip_guided_c && reuse_full {
                            let d_il = dip_il_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&s)));
                            let d_xl = dip_xl_store
                                .as_ref()
                                .map(|st| st.read_brick(TrcKeyZSampling::full(&s)));
                            d_il.zip(d_xl)
                        } else {
                            None
                        };
                        let cols: [[f32; 4]; 5] = [
                            [1.0, 0.78, 0.22, 0.96],
                            [0.35, 0.78, 1.0, 0.92],
                            [0.34, 0.92, 0.62, 0.92],
                            [0.98, 0.45, 0.72, 0.92],
                            [0.78, 0.56, 1.0, 0.92],
                        ];
                        let mut hor = existing_hor.unwrap_or_else(|| {
                            Horizon3D::new(h_name_c.clone(), s.n_il(), s.n_xl(), cols[n_hors % 5])
                        });
                        if let Some(ref seed_list) = seeds_c {
                            for pt in seed_list {
                                let si = (pt[0].round().max(0.0) as usize)
                                    .min(s.n_il().saturating_sub(1));
                                let sx = (pt[1].round().max(0.0) as usize)
                                    .min(s.n_xl().saturating_sub(1));
                                let sz = pt[2].clamp(0.0, s.n_z().saturating_sub(1) as f32);
                                hor.seeds.push(SeedPoint {
                                    il_idx: si,
                                    xl_idx: sx,
                                    z_idx: sz,
                                });
                            }
                        }
                        let mut eval_hor = if reuse_full {
                            hor.clone()
                        } else {
                            let r_il = recon.survey.n_il();
                            let r_xl = recon.survey.n_xl();
                            let mut dh = Horizon3D::new(hor.name.clone(), r_il, r_xl, hor.color);
                            for ri in 0..r_il {
                                let si = (ri * strides[0]).min(hor.n_il.saturating_sub(1));
                                for rx in 0..r_xl {
                                    let sx = (rx * strides[1]).min(hor.n_xl.saturating_sub(1));
                                    if let Some(z) = hor.get(si, sx) {
                                        dh.set(ri, rx, z / strides[2] as f32);
                                    }
                                }
                            }
                            for sd in &hor.seeds {
                                dh.seeds.push(SeedPoint {
                                    il_idx: (sd.il_idx / strides[0]).min(r_il.saturating_sub(1)),
                                    xl_idx: (sd.xl_idx / strides[1]).min(r_xl.saturating_sub(1)),
                                    z_idx: sd.z_idx / strides[2] as f32,
                                });
                            }
                            dh
                        };
                        let eval_reg = InterpGridRegion {
                            il_min: region.il_min / strides[0],
                            il_max: (region.il_max / strides[0])
                                .min(recon.survey.n_il().saturating_sub(1)),
                            xl_min: region.xl_min / strides[1],
                            xl_max: (region.xl_max / strides[1])
                                .min(recon.survey.n_xl().saturating_sub(1)),
                            z_min: region.z_min / strides[2],
                            z_max: (region.z_max / strides[2])
                                .min(recon.survey.n_z().saturating_sub(1)),
                            il_step: (region.il_step / strides[0]).max(1),
                            xl_step: (region.xl_step / strides[1]).max(1),
                        };
                        let gmode = seis_interp::GridInterpMode::parse(&mode_c).ok_or_else(|| {
                            seis_ops::OpError::InvalidParam {
                                key: "mode".into(),
                                message: format!(
                                    "Unknown grid interpretation mode '{mode_c}'. Use: track, snap_window, interpolate, smooth, clear"
                                ),
                            }
                        })?;
                        let rep = HorizonTracker::interpret_grid_with_faults(
                            &recon.brick,
                            &mut eval_hor,
                            &faults_snap,
                            eval_reg,
                            gmode,
                            &cfg,
                            poly_opt.as_ref().filter(|_| reuse_full),
                            dip_pair.as_ref().map(|(a, b)| (a, b)),
                            snap_after_c,
                            smooth_c,
                        );
                        // Lift back to full survey if strided
                        let final_hor = if reuse_full {
                            eval_hor
                        } else {
                            let mut dst = hor;
                            let r_il = eval_hor.n_il;
                            let r_xl = eval_hor.n_xl;
                            for fi in 0..dst.n_il {
                                let ri = (fi / strides[0]).min(r_il.saturating_sub(1));
                                for fx in 0..dst.n_xl {
                                    let rx = (fx / strides[1]).min(r_xl.saturating_sub(1));
                                    if let Some(z) = eval_hor.get(ri, rx) {
                                        dst.set(
                                            fi,
                                            fx,
                                            (z * strides[2] as f32)
                                                .clamp(0.0, s.n_z().saturating_sub(1) as f32),
                                        );
                                    }
                                }
                            }
                            dst
                        };
                        let ms = t_bg.elapsed().as_secs_f32() * 1000.0;
                        let mut delta = seis_runtime::WorkspaceDelta::empty(
                            seis_ops::OperatorId::new("seis.interp.interpret_grid"),
                            "Interpret Grid",
                            seis_ops::SafetyTier::InterpretationEdit,
                        );
                        delta.upsert_horizons.push(final_hor);
                        delta.elapsed_ms = ms;
                        delta.provenance_summary = format!(
                            "Grid-interpreted '{h_name_c}' ({mode_c}, {} picks, {ms:.0} ms)",
                            rep.total_horizon_picks
                        );
                        delta.ui_hints.select_horizon_name = Some(h_name_c.clone());
                        delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
                        delta.report_json = json!({
                            "execution_mode": "live_desktop",
                            "horizon": h_name_c,
                            "report": rep,
                            "recon_strides": strides,
                            "elapsed_ms": ms,
                        });
                        Ok(delta)
                    },
                    cx,
                );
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
                horizon_name,
                shaded_relief,
                sun_azimuth_deg,
                banded_contours,
                map_colormap,
                contour_style,
                show_graticule,
                show_closures,
            } => {
                let kind_lc = kind.to_ascii_lowercase();
                let is_surface_alias = matches!(kind_lc.as_str(), "surface" | "surface_map" | "2d_surface");
                let target_kind = match kind_lc.as_str() {
                    "3d" | "scene3d" => VizWindowKind::Scene3D,
                    "2d" | "section2d" => VizWindowKind::Section2D,
                    "map" | "map2d" | "surface" | "surface_map" | "2d_surface" => VizWindowKind::Map2D,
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

                let parse_map_cmap = |s: &str| match s.to_ascii_lowercase().as_str() {
                    "ar" | "ar_standard" | "ar standard" | "ar_std" => {
                        Some(ColormapPreset::ArStandard)
                    }
                    "petrel" | "petrel_rwb" => Some(ColormapPreset::PetrelRwb),
                    "rwb" | "seismic_rwb" => Some(ColormapPreset::SeismicRwb),
                    "bwr" | "seismic_bwr" => Some(ColormapPreset::SeismicBwr),
                    "gray" | "grayscale" => Some(ColormapPreset::Grayscale),
                    "spectrum" | "rainbow" => Some(ColormapPreset::Spectrum),
                    "viridis" => Some(ColormapPreset::Viridis),
                    "turbo" => Some(ColormapPreset::Turbo),
                    "coherence" | "coh" => Some(ColormapPreset::Coherence),
                    "terrain" | "hypsometric" => Some(ColormapPreset::Terrain),
                    "roma" => Some(ColormapPreset::Roma),
                    "petrel_structure" | "petrel_str" | "structure" => {
                        Some(ColormapPreset::PetrelStructure)
                    }
                    "opendtect" | "odt" => Some(ColormapPreset::OpendTect),
                    "batlow" => Some(ColormapPreset::Batlow),
                    _ => None,
                };
                let parse_cstyle = |s: &str| match s.to_ascii_lowercase().as_str() {
                    "light" | "white" => Some(crate::viz_tabs::MapContourStyle::Light),
                    "dark" | "black" => Some(crate::viz_tabs::MapContourStyle::Dark),
                    "gold" | "amber" => Some(crate::viz_tabs::MapContourStyle::Gold),
                    "auto" => Some(crate::viz_tabs::MapContourStyle::Auto),
                    _ => None,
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
                        let requested_hi = horizon_name.as_deref().and_then(|hn| {
                            self.horizons
                                .iter()
                                .position(|h| h.name.eq_ignore_ascii_case(hn))
                        });
                        if is_surface_alias
                            || requested_hi.is_some()
                            || map_mode.as_deref().is_some_and(|m| {
                                matches!(
                                    m.to_ascii_lowercase().as_str(),
                                    "structure" | "horizon_structure" | "dip" | "azimuth" | "curvature"
                                )
                            })
                        {
                            self.add_surface_map_tab(requested_hi);
                        } else {
                            self.add_map_tab();
                        }
                        if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab) {
                            if let Some(mm) = map_mode.as_deref() {
                                tab.map_mode = match mm.to_ascii_lowercase().as_str() {
                                    "structure" | "horizon_structure" | "elevation" | "twt" | "depth" => {
                                        Map2DMode::HorizonStructure
                                    }
                                    "dip" | "horizon_dip" => Map2DMode::HorizonDip,
                                    "azimuth" | "horizon_azimuth" => Map2DMode::HorizonAzimuth,
                                    "curvature" | "horizon_curvature" => Map2DMode::HorizonCurvature,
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
                            }
                            if let Some(sr) = shaded_relief {
                                tab.map_shaded_relief = sr;
                            }
                            if let Some(az) = sun_azimuth_deg {
                                tab.map_sun_azimuth_deg = az.rem_euclid(360.0);
                            }
                            if let Some(bc) = banded_contours {
                                tab.map_banded_contours = bc;
                            }
                            if let Some(cm) = map_colormap.as_deref().and_then(parse_map_cmap) {
                                tab.map_colormap = Some(cm);
                            }
                            if let Some(cs) = contour_style.as_deref().and_then(parse_cstyle) {
                                tab.map_contour_style = cs;
                            }
                            if let Some(gr) = show_graticule {
                                tab.map_show_graticule = gr;
                            }
                            if let Some(cl) = show_closures {
                                tab.map_show_closures = cl;
                            }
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

            AgentCommand::OpenArbitraryLine {
                waypoints,
                label,
                tile_2up,
                output_path,
            } => {
                if waypoints.len() < 2 {
                    Err("OpenArbitraryLine requires at least 2 [il, xl] waypoints".into())
                } else {
                    let lbl = label.clone().unwrap_or_else(|| "A — A'".to_string());
                    self.open_arbitrary_line_section(
                        waypoints.clone(),
                        Some(lbl.clone()),
                        tile_2up.unwrap_or(true),
                    );
                    let probe_meta = if let Some(out) = output_path {
                        let out_path = {
                            let p = Path::new(&out);
                            if p.is_relative() {
                                self.project.probes_dir().join(p)
                            } else {
                                p.to_path_buf()
                            }
                        };
                        let entry = self.volumes.active().clone();
                        seis_agent::render_arbitrary_line_probe_png(
                            entry.store.as_ref(),
                            &waypoints,
                            &self.horizons,
                            self.primary_mapper.preset,
                            self.primary_mapper.symmetric,
                            &lbl,
                            &out_path,
                        )
                        .ok()
                    } else {
                        None
                    };
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.push_agent_provenance(
                        &actor,
                        "open_arbitrary_line",
                        format!("Opened arbitrary line '{}' ({} pts)", lbl, waypoints.len()),
                        ms,
                    );
                    Ok((
                        json!({
                            "execution_mode": "live_desktop",
                            "applied_to_gui": true,
                            "label": lbl,
                            "waypoints": waypoints,
                            "tile_split_mode": self.tile_split_mode,
                            "probe": probe_meta,
                        }),
                        MutationFlags::default(),
                    ))
                }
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
                cloud_opacity_mode,
                cloud_gradient_weight,
                cloud_shadow_strength,
                cloud_tricubic,
                cloud_crop_il,
                cloud_crop_xl,
                cloud_crop_z,
                show_contours,
                contour_interval,
                shaded_relief,
                sun_azimuth_deg,
                banded_contours,
                map_colormap,
                contour_style,
                show_graticule,
                show_closures,
                swipe_enabled,
                swipe_split,
                swipe_blink_b,
                swipe_compare_mode,
                swipe_compare_volume_id,
            } => {
                let parse_cmap = |s: &str| -> Option<ColormapPreset> {
                    match s.to_ascii_lowercase().as_str() {
                        "ar" | "ar_standard" | "ar standard" | "ar_std" => {
                            Some(ColormapPreset::ArStandard)
                        }
                        "petrel" | "petrel_rwb" => Some(ColormapPreset::PetrelRwb),
                        "rwb" | "seismic_rwb" => Some(ColormapPreset::SeismicRwb),
                        "bwr" | "seismic_bwr" => Some(ColormapPreset::SeismicBwr),
                        "gray" | "grayscale" => Some(ColormapPreset::Grayscale),
                        "spectrum" | "rainbow" => Some(ColormapPreset::Spectrum),
                        "viridis" => Some(ColormapPreset::Viridis),
                        "turbo" => Some(ColormapPreset::Turbo),
                        "coherence" | "coh" => Some(ColormapPreset::Coherence),
                        "terrain" | "hypsometric" => Some(ColormapPreset::Terrain),
                        "roma" => Some(ColormapPreset::Roma),
                        "petrel_structure" | "petrel_str" | "structure" => {
                            Some(ColormapPreset::PetrelStructure)
                        }
                        "opendtect" | "odt" => Some(ColormapPreset::OpendTect),
                        "batlow" => Some(ColormapPreset::Batlow),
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
                    self.dirty_geom = true;
                    self.dirty_interp = true;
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
                if let Some(mode) = cloud_opacity_mode
                    .as_deref()
                    .and_then(VolumeOpacityMode::parse)
                {
                    self.vol_render.opacity_mode = mode;
                }
                if let Some(gw) = cloud_gradient_weight {
                    self.vol_render.gradient_weight = gw.clamp(0.0, 1.0);
                }
                if let Some(sh) = cloud_shadow_strength {
                    self.vol_render.shadow_strength = sh.clamp(0.0, 1.0);
                }
                if let Some(tri) = cloud_tricubic {
                    self.vol_render.tricubic = tri;
                }
                let mut crop_changed = false;
                if let Some([a, b]) = cloud_crop_il {
                    let lo = a.min(b).clamp(0.0, 0.98);
                    let hi = a.max(b).clamp((lo + 0.02).min(1.0), 1.0);
                    self.vol_render.crop_il = [lo, hi];
                    crop_changed = true;
                }
                if let Some([a, b]) = cloud_crop_xl {
                    let lo = a.min(b).clamp(0.0, 0.98);
                    let hi = a.max(b).clamp((lo + 0.02).min(1.0), 1.0);
                    self.vol_render.crop_xl = [lo, hi];
                    crop_changed = true;
                }
                if let Some([a, b]) = cloud_crop_z {
                    let lo = a.min(b).clamp(0.0, 0.98);
                    let hi = a.max(b).clamp((lo + 0.02).min(1.0), 1.0);
                    self.vol_render.crop_z = [lo, hi];
                    crop_changed = true;
                }
                if crop_changed {
                    self.dirty_volume_3d = true;
                    self.vol_uploaded_crop = None;
                    self.vol_pool_resident.clear();
                    self.vol_pool_needs_reset = true;
                }
                if let Some(sc) = show_contours {
                    self.show_horizon_contours = sc;
                }
                if let Some(iv) = contour_interval {
                    self.contour_interval = if iv > 0.0 { Some(iv) } else { None };
                    self.horizon_contours_cache.clear();
                    self.map_attr_cache_key = None;
                }
                if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                    && tab.kind == VizWindowKind::Map2D
                {
                    let mut map_dirty = false;
                    if let Some(sr) = shaded_relief {
                        tab.map_shaded_relief = sr;
                        map_dirty = true;
                    }
                    if let Some(az) = sun_azimuth_deg {
                        tab.map_sun_azimuth_deg = az.rem_euclid(360.0);
                        map_dirty = true;
                    }
                    if let Some(bc) = banded_contours {
                        tab.map_banded_contours = bc;
                        map_dirty = true;
                    }
                    if let Some(cm_str) = map_colormap.as_deref() {
                        tab.map_colormap = if cm_str.eq_ignore_ascii_case("auto") {
                            None
                        } else {
                            parse_cmap(cm_str)
                        };
                        map_dirty = true;
                    }
                    if let Some(cs_str) = contour_style.as_deref() {
                        tab.map_contour_style = match cs_str.to_ascii_lowercase().as_str() {
                            "light" | "white" => crate::viz_tabs::MapContourStyle::Light,
                            "dark" | "black" => crate::viz_tabs::MapContourStyle::Dark,
                            "gold" | "amber" => crate::viz_tabs::MapContourStyle::Gold,
                            _ => crate::viz_tabs::MapContourStyle::Auto,
                        };
                    }
                    if let Some(gr) = show_graticule {
                        tab.map_show_graticule = gr;
                    }
                    if let Some(cl) = show_closures {
                        tab.map_show_closures = cl;
                    }
                    if map_dirty {
                        let tid = tab.id;
                        self.map_attr_cache_key = None;
                        if let Some(c) = self.tab_caches.get_mut(&tid) {
                            c.map_attr_cache_key = None;
                        }
                    }
                }
                if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                    && matches!(tab.kind, VizWindowKind::Map2D | VizWindowKind::Section2D)
                {
                    let mut swipe_dirty = false;
                    if let Some(se) = swipe_enabled {
                        tab.swipe_enabled = se;
                        if !se {
                            tab.swipe_blink_b = false;
                        }
                    }
                    if let Some(sp) = swipe_split {
                        tab.swipe_split = sp.clamp(0.05, 0.95);
                    }
                    if let Some(bb) = swipe_blink_b {
                        tab.swipe_blink_b = bb;
                        if bb {
                            tab.swipe_enabled = true;
                        }
                    }
                    if let Some(cm) = swipe_compare_mode.as_deref() {
                        tab.swipe_compare_map_mode = match cm.to_ascii_lowercase().as_str() {
                            "auto" => None,
                            "structure" | "horizon_structure" | "z" => {
                                Some(crate::viz_tabs::Map2DMode::HorizonStructure)
                            }
                            "dip" | "horizon_dip" => Some(crate::viz_tabs::Map2DMode::HorizonDip),
                            "azimuth" | "horizon_azimuth" => {
                                Some(crate::viz_tabs::Map2DMode::HorizonAzimuth)
                            }
                            "curvature" | "horizon_curvature" => {
                                Some(crate::viz_tabs::Map2DMode::HorizonCurvature)
                            }
                            "rms" | "horizon_rms" => Some(crate::viz_tabs::Map2DMode::HorizonRms),
                            "amp" | "amplitude" | "horizon_amp" => {
                                Some(crate::viz_tabs::Map2DMode::HorizonAmplitude)
                            }
                            "isopach" => Some(crate::viz_tabs::Map2DMode::Isopach),
                            "stratal" | "rgt" => Some(crate::viz_tabs::Map2DMode::StratalRgt),
                            "zslice" | "z_slice" => Some(crate::viz_tabs::Map2DMode::ZSlice),
                            _ => tab.swipe_compare_map_mode,
                        };
                        tab.swipe_enabled = true;
                        swipe_dirty = true;
                    }
                    if let Some(vid) = swipe_compare_volume_id {
                        tab.swipe_compare_volume_id = Some(vid);
                        tab.swipe_enabled = true;
                        swipe_dirty = true;
                    }
                    if swipe_dirty {
                        let tid = tab.id;
                        if let Some(c) = self.tab_caches.get_mut(&tid) {
                            c.swipe_compare_cache_key = None;
                        }
                    }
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
                        "Display cmap={}, cloud={} ({}), overlay={}",
                        self.primary_mapper.preset.name(),
                        self.vol_render.enabled,
                        self.vol_render.opacity_mode.code(),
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
                        "cloud_opacity_mode": self.vol_render.opacity_mode.code(),
                        "cloud_deadband": self.vol_render.deadband,
                        "cloud_density": self.vol_render.density,
                        "cloud_gradient_weight": self.vol_render.gradient_weight,
                        "cloud_shadow_strength": self.vol_render.shadow_strength,
                        "cloud_tricubic": self.vol_render.tricubic,
                        "cloud_crop_il": self.vol_render.crop_il,
                        "cloud_crop_xl": self.vol_render.crop_xl,
                        "cloud_crop_z": self.vol_render.crop_z,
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
                    self.sync_horizon_residency();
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
                // Sync visibility across active tab regardless of tab kind (3D, Section2D, Map2D, Logs)
                self.sync_runtime_into_active_tab();
                if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab) {
                    if let Some(v) = show_inline {
                        tab.vis.show_inline = v;
                    }
                    if let Some(v) = show_crossline {
                        tab.vis.show_crossline = v;
                    }
                    if let Some(v) = show_zslice {
                        tab.vis.show_zslice = v;
                    }
                    if let Some(v) = show_volume_cloud {
                        tab.vis.show_cloud = v;
                    }
                    for (i, h) in self.horizons.iter().enumerate() {
                        if let Some(slot) = tab.vis.horizons.get_mut(i) {
                            *slot = h.visible;
                        }
                    }
                    for (i, f) in self.faults.iter().enumerate() {
                        if let Some(slot) = tab.vis.faults.get_mut(i) {
                            *slot = f.visible;
                        }
                    }
                    for (i, p) in self.polygons.iter().enumerate() {
                        if let Some(slot) = tab.vis.polygons.get_mut(i) {
                            *slot = p.visible;
                        }
                    }
                    for (i, g) in self.geobodies.iter().enumerate() {
                        if let Some(slot) = tab.vis.geobodies.get_mut(i) {
                            *slot = g.visible;
                        }
                    }
                }
                self.dirty_interp = true;
                self.dirty_section_2d = true;
                self.section_2d_dirty_axes = [true, true, true];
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
                    "terrain" | "hypsometric" => Some(seis_core::ColormapPreset::Terrain),
                    "roma" => Some(seis_core::ColormapPreset::Roma),
                    "petrel_structure" | "petrel_str" | "structure" => {
                        Some(seis_core::ColormapPreset::PetrelStructure)
                    }
                    "opendtect" | "odt" => Some(seis_core::ColormapPreset::OpendTect),
                    "batlow" => Some(seis_core::ColormapPreset::Batlow),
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

                // Prefer capturing a guaranteed-fresh framebuffer of the currently focused tab!
                let active_kind = self.active_viz_kind().unwrap_or(VizWindowKind::Scene3D);
                let active_tab_id = self.active_viz_window().map(|t| t.id);
                let fresh_rgba = if active_kind == VizWindowKind::Scene3D {
                    self.render_active_3d_rgba_sync()
                } else {
                    None
                };

                // If the active window is a 2D Surface Map, export the full cartographic composite
                // (shaded relief + smoothed contours + fault throw ticks + closures + North arrow + scale bar)!
                let carto_map_meta = if active_kind == VizWindowKind::Map2D
                    && self
                        .active_viz_window()
                        .is_some_and(|t| t.map_mode.is_surface_mode() && !matches!(t.map_mode, Map2DMode::HorizonProbeRgb))
                {
                    self.export_map_tab_cartographic_png(self.active_viz_tab, out_p).ok()
                } else {
                    None
                };

                let res: Result<serde_json::Value, String> = if let Some(meta) = carto_map_meta {
                    Ok(json!({
                        "execution_mode": "live_desktop",
                        "live_gui_capture": true,
                        "cartographic_surface_map": true,
                        "window_kind": active_kind.badge(),
                        "path": meta.path,
                        "width_px": meta.width_px,
                        "height_px": meta.height_px,
                        "summary": meta.summary,
                    }))
                } else if let Some(rgba) = fresh_rgba {
                    let (w, h) = (rgba.width(), rgba.height());
                    rgba.save(out_p).map_err(|e| e.to_string()).map(|()| {
                        json!({
                            "execution_mode": "live_desktop",
                            "live_gui_capture": true,
                            "fresh_gpu_flush": true,
                            "window_kind": active_kind.badge(),
                            "path": output_path,
                            "width_px": w,
                            "height_px": h,
                        })
                    })
                } else {
                    let tab_frame = active_tab_id
                        .and_then(|tid| self.tab_caches.get(&tid))
                        .and_then(|c| c.frame_image.clone());
                    let live_img = match active_kind {
                        VizWindowKind::Scene3D => tab_frame.or_else(|| self.frame_image.clone()),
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
                        _ => tab_frame.or_else(|| self.frame_image.clone()),
                    };

                    if let Some(ri) = live_img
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
                    }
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
                match self
                    .domain_view_mut()
                    .execute(&actor, AgentCommand::ListWorkspace, "live_desktop")
                {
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
                self.domain_view_mut().execute(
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

            AgentCommand::HighlightStructures {
                structure_ids,
                structure_names,
                category,
                clear,
                show_labels,
                focus,
            } => {
                let res = self.domain_view_mut().execute(
                    &actor,
                    AgentCommand::HighlightStructures {
                        structure_ids,
                        structure_names,
                        category,
                        clear,
                        show_labels,
                        focus,
                    },
                    "live_desktop",
                );
                if let Ok((ref val, _)) = res
                    && focus.unwrap_or(true)
                    && let Some(arr) = val.get("focus_grid").and_then(|v| v.as_array())
                    && arr.len() == 3
                {
                    let pt = [
                        arr[0].as_u64().unwrap_or(0) as usize,
                        arr[1].as_u64().unwrap_or(0) as usize,
                        arr[2].as_u64().unwrap_or(0) as usize,
                    ];
                    self.focus_grid_point(pt);
                    self.camera.target = seis_interp::grid_to_scene(
                        self.volume.survey(),
                        pt[0] as f32,
                        pt[1] as f32,
                        pt[2] as f32,
                        self.z_exaggeration,
                    );
                    self.sync_camera_to_3d_tabs();
                    self.mark_frame_dirty();
                }
                res
            }

            AgentCommand::ExportReport { output_dir, title } => {
                let dir = output_dir.map(std::path::PathBuf::from);
                let out = self.export_geological_report_with_captures(dir, title);
                match out {
                    Ok(rep) => {
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.push_agent_provenance(
                            &actor,
                            "export_report",
                            format!(
                                "Exported geological report ({} captures) -> {}",
                                rep.image_paths.len(),
                                rep.html_path.display()
                            ),
                            ms,
                        );
                        Ok((
                            json!({
                                "execution_mode": "live_desktop",
                                "output_dir": rep.output_dir.display().to_string(),
                                "markdown_path": rep.markdown_path.display().to_string(),
                                "html_path": rep.html_path.display().to_string(),
                                "image_count": rep.image_paths.len(),
                            }),
                            MutationFlags::default(),
                        ))
                    }
                    Err(e) => Err(e),
                }
            }

            // Delegate all core geophysical / oracle / structure / geobody / query / undo commands!
            domain_cmd => self
                .domain_view_mut()
                .execute(&actor, domain_cmd, "live_desktop"),
        };

        match result {
            Ok((data, flags)) => {
                self.agent_ops_count += 1;
                let total_ms = t0.elapsed().as_secs_f32() * 1000.0;
                // Update Live Canvas Agent Activity HUD so the user sees what the Agent just inspected/mapped!
                let focus_pt = data
                    .get("focus_grid")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() >= 3)
                    .and_then(|a| {
                        Some([
                            a[0].as_u64()? as usize,
                            a[1].as_u64()? as usize,
                            a[2].as_u64()? as usize,
                        ])
                    });
                let roi_box = data
                    .get("roi_min")
                    .and_then(|v| v.as_array())
                    .zip(data.get("roi_max").and_then(|v| v.as_array()))
                    .filter(|(lo, hi)| lo.len() >= 3 && hi.len() >= 3)
                    .and_then(|(lo, hi)| {
                        Some((
                            [
                                lo[0].as_u64()? as usize,
                                lo[1].as_u64()? as usize,
                                lo[2].as_u64()? as usize,
                            ],
                            [
                                hi[0].as_u64()? as usize,
                                hi[1].as_u64()? as usize,
                                hi[2].as_u64()? as usize,
                            ],
                        ))
                    });
                self.set_agent_canvas_activity(
                    cmd_name,
                    format!("{actor} · {cmd_name} ({total_ms:.0} ms)"),
                    focus_pt,
                    roi_box,
                    false,
                );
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

    /// Single helper assembling the borrowed [`DomainViewMut`] over live workstation state.
    pub fn domain_view_mut(&mut self) -> DomainViewMut<'_> {
        self.ensure_all_horizons_resident();
        DomainViewMut {
            volumes: &mut self.volumes,
            engine: &mut self.engine,
            horizons: &mut self.horizons,
            faults: &mut self.faults,
            point_sets: &mut self.point_sets,
            polygons: &mut self.polygons,
            wells: &mut self.wells,
            geobodies: &mut self.geobodies,
            hypotheses: &mut self.hypotheses,
            structures: &mut self.structures,
            synthesis: &mut self.synthesis,
            highlight: &mut self.highlight,
            undo: &mut self.undo_stack,
            provenance: &mut self.agent_provenance,
            geology_memory: &mut self.geology_memory,
            scenarios: &mut self.scenarios,
            saved_mojo_kernels: &mut self.saved_mojo_kernels,
            next_seq: &mut self.agent_next_seq,
            catalog: self.op_catalog.as_ref(),
            output_storage: seis_ops::OutputStorage::BrickedDir {
                dir: self.project.volumes_dir(),
                brick_dim: seis_io::DEFAULT_BRICK_DIM,
            },
        }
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
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.agent_provenance.push(ProvenanceEntry {
            seq,
            timestamp_unix_ms,
            turn_id: self.agent_chat.active_turn_id,
            actor: actor.to_string(),
            command_name: cmd_name.to_string(),
            command_json: None,
            affected_objects: Vec::new(),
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
            self.has_unsaved_changes = true;
            let entry = self.volumes.active().clone();
            self.volume = Box::new(SharedVolume(entry.store.clone()));
            self.storage_label = entry.meta.storage_label.clone();
            self.engine.invalidate();
            self.dirty_volume_3d = true;
            self.vol_uploaded_crop = None;
            self.vol_pool_resident.clear();
            self.vol_pool_needs_reset = true;
            self.dirty_luts = true;
            self.refresh_all_slices_fast();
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
            self.active_polygon = self
                .active_polygon
                .min(self.polygons.len().saturating_sub(1));
            self.active_well = self.active_well.min(self.wells.len().saturating_sub(1));
            self.map_attr_cache_key = None;
            self.normalize_all_window_vis();
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
        }
        if flags.memory_changed {
            self.has_unsaved_changes = true;
            if !self.project.is_scratch() {
                let _ = crate::project_io::save_geology_memory(
                    &self.project,
                    &self.geology_memory,
                );
            }
        }
        if flags.geobodies_changed {
            self.has_unsaved_changes = true;
            self.normalize_all_window_vis();
            // Auto-make newly extracted geobodies visible in active tab so agent scans appear immediately!
            if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab) {
                for (i, gb) in self.geobodies.iter().enumerate() {
                    if let Some(slot) = tab.vis.geobodies.get_mut(i) {
                        *slot = gb.visible;
                    }
                }
            }
            self.tree_open_geobodies = true;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
        }
        if flags.hypotheses_changed {
            self.has_unsaved_changes = true;
            self.tree_open_hypotheses = true;
        }
        if flags.structures_changed {
            self.has_unsaved_changes = true;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
        }
        if flags.highlight_changed {
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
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
            || flags.structures_changed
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
