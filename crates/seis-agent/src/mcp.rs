use std::path::PathBuf;

use serde_json::{Value, json};

use crate::ipc::{BridgeClientError, LiveBridgeRequest, send_request};
use crate::kernel::{AgentCommand, WorkspaceKernel};

/// Execution mode for `McpServer`:
/// - `AutoLive`: probes the running `seistect-gpui` Unix socket on every command for real-time
///   desktop Co-Presence; transparently falls back to a lazily-loaded headless `WorkspaceKernel`
///   when no desktop window is running.
/// - `HeadlessOnly`: always executes against an in-process `WorkspaceKernel` (e.g., `--headless` or unit tests).
pub enum McpDispatchMode {
    AutoLive {
        socket_path: PathBuf,
        workspace_root: PathBuf,
        headless_fallback: Option<WorkspaceKernel>,
    },
    HeadlessOnly(WorkspaceKernel),
}

/// Standards-compliant JSON-RPC 2.0 Model Context Protocol (MCP) server
/// exposing SeisTect's `WorkspaceKernel` (and live `seistect-gpui` desktop sessions)
/// to autonomous geoscience agents.
pub struct McpServer {
    pub mode: McpDispatchMode,
    next_ipc_id: u64,
}

impl McpServer {
    /// Construct a standalone headless MCP server around an explicit `WorkspaceKernel`.
    pub fn new(kernel: WorkspaceKernel) -> Self {
        Self {
            mode: McpDispatchMode::HeadlessOnly(kernel),
            next_ipc_id: 1,
        }
    }

    /// Construct an auto-attaching MCP server that forwards live to `seistect-gpui` when running
    /// and lazily falls back to a headless `WorkspaceKernel` otherwise.
    pub fn new_auto_live(socket_path: PathBuf, workspace_root: PathBuf) -> Self {
        Self {
            mode: McpDispatchMode::AutoLive {
                socket_path,
                workspace_root,
                headless_fallback: None,
            },
            next_ipc_id: 1,
        }
    }

    /// Access the in-process headless kernel (if initialized).
    pub fn headless_kernel(&self) -> Option<&WorkspaceKernel> {
        match &self.mode {
            McpDispatchMode::HeadlessOnly(k) => Some(k),
            McpDispatchMode::AutoLive {
                headless_fallback, ..
            } => headless_fallback.as_ref(),
        }
    }

    fn execute_command(&mut self, actor: &str, cmd: AgentCommand) -> Result<Value, String> {
        let req_id = self.next_ipc_id;
        self.next_ipc_id += 1;
        match &mut self.mode {
            McpDispatchMode::HeadlessOnly(k) => k.execute(actor, cmd),
            McpDispatchMode::AutoLive {
                socket_path,
                workspace_root,
                headless_fallback,
            } => {
                let req = LiveBridgeRequest {
                    id: req_id,
                    actor: actor.to_string(),
                    command: cmd.clone(),
                };
                match send_request(socket_path, &req) {
                    Ok(resp) => {
                        if resp.ok {
                            Ok(resp.data.unwrap_or_else(|| json!({ "ok": true })))
                        } else {
                            Err(resp
                                .error
                                .unwrap_or_else(|| "Live desktop command failed".to_string()))
                        }
                    }
                    Err(BridgeClientError::Unavailable(_)) => {
                        // Desktop window not running -> transparently fall back to lazy headless kernel
                        let kernel = headless_fallback
                            .get_or_insert_with(|| WorkspaceKernel::load_f3_or_synthetic(workspace_root));
                        kernel.execute(actor, cmd)
                    }
                    Err(BridgeClientError::Protocol(msg)) => Err(msg),
                }
            }
        }
    }

    /// Process a single JSON-RPC 2.0 request line and return an optional JSON-RPC response line
    /// (`None` for notifications that do not expect a response).
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Some(
                    json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("Parse error: {e}") }
                    })
                    .to_string(),
                );
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // Notifications have no `id`
        if id.is_none() && method.starts_with("notifications/") {
            return None;
        }

        let resp_id = id.unwrap_or(Value::Null);
        let result: Result<Value, (i32, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false }
                },
                "serverInfo": {
                    "name": "seistect-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": Self::tool_definitions() })),
            "tools/call" => self.handle_tool_call(&params),
            "resources/list" => Ok(json!({
                "resources": [
                    {
                        "uri": "seistect://workspace/summary",
                        "name": "SeisTect Active Workspace Summary",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "seistect://workspace/provenance",
                        "name": "SeisTect Provenance Log",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "seistect://workspace/ui_state",
                        "name": "SeisTect Live Desktop UI State",
                        "mimeType": "application/json"
                    }
                ]
            })),
            "resources/read" => {
                let uri = params.get("uri").and_then(|u| u.as_str()).unwrap_or("");
                let cmd = match uri {
                    "seistect://workspace/provenance" => AgentCommand::GetProvenanceLog,
                    "seistect://workspace/ui_state" => AgentCommand::GetLiveUiState,
                    _ => AgentCommand::ListWorkspace,
                };
                match self.execute_command("MCP-Resource", cmd) {
                    Ok(v) => Ok(json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": serde_json::to_string_pretty(&v).unwrap_or_default()
                        }]
                    })),
                    Err(e) => Err((-32000, e)),
                }
            }
            other => Err((-32601, format!("Method not found: {other}"))),
        };

        let out = match result {
            Ok(val) => json!({ "jsonrpc": "2.0", "id": resp_id, "result": val }),
            Err((code, msg)) => json!({
                "jsonrpc": "2.0",
                "id": resp_id,
                "error": { "code": code, "message": msg }
            }),
        };
        Some(out.to_string())
    }

    fn handle_tool_call(&mut self, params: &Value) -> Result<Value, (i32, String)> {
        let name = params
            .get("name")
            .and_then(|n| n.as_str())
            .ok_or_else(|| (-32602, "Missing tool 'name'".to_string()))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let cmd = match name {
            "seistect_list_workspace" => AgentCommand::ListWorkspace,
            "seistect_stats_roi" => {
                let il0 = args["il_start"].as_u64().unwrap_or(0) as usize;
                let il1 = args["il_end"].as_u64().unwrap_or(16) as usize;
                let xl0 = args["xl_start"].as_u64().unwrap_or(0) as usize;
                let xl1 = args["xl_end"].as_u64().unwrap_or(16) as usize;
                let z0 = args["z_start"].as_u64().unwrap_or(0) as usize;
                let z1 = args["z_end"].as_u64().unwrap_or(32) as usize;
                AgentCommand::StatsRoi {
                    volume_id: args
                        .get("volume_id")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    il_range: [il0, il1],
                    xl_range: [xl0, xl1],
                    z_range: [z0, z1],
                }
            }
            "seistect_sample_along_well" => AgentCommand::SampleAlongWell {
                well_name: args["well_name"].as_str().unwrap_or("").to_string(),
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
            },
            "seistect_compute_dip_volumes" => AgentCommand::ComputeDipVolumes,
            "seistect_compute_sweetness" => AgentCommand::ComputeSweetnessDag,
            "seistect_track_horizon" => AgentCommand::SeedAndTrackHorizon {
                name: args["name"].as_str().unwrap_or("Agent-Horizon").to_string(),
                seed_il: args["seed_il"].as_u64().unwrap_or(0) as usize,
                seed_xl: args["seed_xl"].as_u64().unwrap_or(0) as usize,
                seed_z: args["seed_z"].as_f64().unwrap_or(32.0) as f32,
                min_correlation: args["min_correlation"].as_f64().unwrap_or(0.68) as f32,
            },
            "seistect_extract_horizon_attribute" => AgentCommand::ExtractHorizonAttribute {
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                mode: args["mode"].as_str().unwrap_or("rms").to_string(),
                half_window: args["half_window"].as_u64().unwrap_or(4) as usize,
            },
            "seistect_extract_geobodies" => AgentCommand::ExtractGeobodies {
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                threshold_sigma: args["threshold_sigma"].as_f64().unwrap_or(2.2) as f32,
                min_voxels: args["min_voxels"].as_u64().unwrap_or(15) as usize,
                max_bodies: args["max_bodies"].as_u64().unwrap_or(8) as usize,
            },
            "seistect_verify_horizon" => AgentCommand::VerifyHorizonOracle {
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
            },
            "seistect_verify_well_tie" => AgentCommand::VerifyWellTieOracle {
                well_name: args["well_name"].as_str().unwrap_or("").to_string(),
                wavelet_hz: args["wavelet_hz"].as_f64().unwrap_or(28.0) as f32,
            },
            "seistect_run_spectrum_qc" => AgentCommand::RunSpectrumQc,
            "seistect_run_gsd_rgb_probe" => AgentCommand::RunGsdRgbProbe {
                freq_r_hz: args["freq_r_hz"].as_f64().unwrap_or(18.0) as f32,
                freq_g_hz: args["freq_g_hz"].as_f64().unwrap_or(32.0) as f32,
                freq_b_hz: args["freq_b_hz"].as_f64().unwrap_or(48.0) as f32,
                cycles: args["cycles"].as_f64().unwrap_or(3.0) as f32,
                phase_deg: args["phase_deg"].as_f64().unwrap_or(0.0) as f32,
                correlation: args["correlation"].as_bool().unwrap_or(true),
                horizon_name: args
                    .get("horizon_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                base_horizon_name: args
                    .get("base_horizon_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                stratal_alpha: args["stratal_alpha"].as_f64().unwrap_or(0.5) as f32,
                half_window: args["half_window"].as_u64().unwrap_or(2) as usize,
            },
            "seistect_run_frequency_forward_model" => AgentCommand::RunFrequencyForwardModel {
                well_name: args["well_name"].as_str().unwrap_or("").to_string(),
                freq_min_hz: args["freq_min_hz"].as_f64().unwrap_or(15.0) as f32,
                freq_max_hz: args["freq_max_hz"].as_f64().unwrap_or(50.0) as f32,
                step_hz: args["step_hz"].as_f64().unwrap_or(5.0) as f32,
            },
            "seistect_check_attribute_qc_gate" => AgentCommand::CheckAttributeQcGate {
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                corr_threshold: args["corr_threshold"].as_f64().unwrap_or(0.90) as f32,
                gsd_freq_hz: args["gsd_freq_hz"].as_f64().unwrap_or(30.0) as f32,
            },
            "seistect_render_visual_probe" => AgentCommand::RenderVisualProbe {
                kind: args["kind"].as_str().unwrap_or("inline").to_string(),
                index: args["index"].as_u64().unwrap_or(0) as usize,
                output_path: args["output_path"]
                    .as_str()
                    .unwrap_or("/tmp/seistect_probe.png")
                    .to_string(),
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                horizon_name: args
                    .get("horizon_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                x_curve: args
                    .get("x_curve")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                y_curve: args
                    .get("y_curve")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
            },
            "seistect_run_discovery_scan" => AgentCommand::RunDiscoveryScan,
            "seistect_list_hypotheses" => AgentCommand::ListHypotheses,
            "seistect_review_hypothesis" => AgentCommand::ReviewHypothesis {
                hypothesis_id: args["hypothesis_id"].as_u64().unwrap_or(1) as usize,
                accept: args["accept"].as_bool().unwrap_or(true),
            },
            "seistect_provenance_log" => AgentCommand::GetProvenanceLog,
            // Live Desktop Co-Presence UI Tools
            "seistect_focus_grid" => AgentCommand::FocusGrid {
                il_idx: args["il_idx"].as_u64().unwrap_or(0) as usize,
                xl_idx: args["xl_idx"].as_u64().unwrap_or(0) as usize,
                z_idx: args["z_idx"].as_u64().unwrap_or(0) as usize,
            },
            "seistect_set_camera" => AgentCommand::SetCamera {
                yaw_deg: args.get("yaw_deg").and_then(|v| v.as_f64()).map(|v| v as f32),
                pitch_deg: args
                    .get("pitch_deg")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                distance: args
                    .get("distance")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                reset: args["reset"].as_bool().unwrap_or(false),
            },
            "seistect_open_window" => AgentCommand::OpenVizWindow {
                kind: args["kind"].as_str().unwrap_or("3d").to_string(),
                tile_2up: args.get("tile_2up").and_then(|v| v.as_bool()),
                axis: args
                    .get("axis")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                map_mode: args
                    .get("map_mode")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
            },
            "seistect_select_volume" => AgentCommand::SelectVolume {
                volume_id: args["volume_id"].as_u64().unwrap_or(0) as usize,
            },
            "seistect_capture_live_viewport" => AgentCommand::CaptureLiveViewport {
                output_path: args["output_path"]
                    .as_str()
                    .unwrap_or("/tmp/seistect_live_viewport.png")
                    .to_string(),
            },
            "seistect_get_ui_state" => AgentCommand::GetLiveUiState,
            other => return Err((-32602, format!("Unknown tool: {other}"))),
        };

        match self.execute_command("MCP-Agent", cmd) {
            Ok(data) => Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&data).unwrap_or_default()
                }],
                "isError": false
            })),
            Err(err) => Ok(json!({
                "content": [{
                    "type": "text",
                    "text": format!("Error: {err}")
                }],
                "isError": true
            })),
        }
    }

    pub fn tool_definitions() -> Vec<Value> {
        vec![
            json!({
                "name": "seistect_list_workspace",
                "description": "List survey geometry, execution_mode (live_desktop vs headless), registered 3D volumes, horizons, wells, geobodies, and hypotheses.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_stats_roi",
                "description": "Compute structured statistical summary (min, max, mean, RMS, p95) over a 3D bounding box ROI.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "il_start": { "type": "integer" }, "il_end": { "type": "integer" },
                        "xl_start": { "type": "integer" }, "xl_end": { "type": "integer" },
                        "z_start": { "type": "integer" }, "z_end": { "type": "integer" }
                    },
                    "required": ["il_start", "il_end", "xl_start", "xl_end", "z_start", "z_end"]
                }
            }),
            json!({
                "name": "seistect_sample_along_well",
                "description": "Sample seismic RMS, peak amplitude, and formation markers along a named wellbore.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "well_name": { "type": "string" },
                        "volume_id": { "type": "integer" }
                    },
                    "required": ["well_name"]
                }
            }),
            json!({
                "name": "seistect_compute_dip_volumes",
                "description": "Compute 3D Gradient Structure Tensor Inline Dip, Crossline Dip, Dip Magnitude, and Coherence cubes.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_compute_sweetness",
                "description": "Run the Sweetness Attribute DAG (Envelope / sqrt|InstFreq|) to highlight gas bright spots & sand channels.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_track_horizon",
                "description": "Seed and 3D MPE auto-track a seismic horizon and immediately return its Horizon Integrity Oracle report.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "seed_il": { "type": "integer" },
                        "seed_xl": { "type": "integer" },
                        "seed_z": { "type": "number" },
                        "min_correlation": { "type": "number" }
                    },
                    "required": ["name", "seed_il", "seed_xl", "seed_z"]
                }
            }),
            json!({
                "name": "seistect_extract_horizon_attribute",
                "description": "Extract amplitude, RMS window, or max-abs attribute along an interpreted 3D horizon.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "mode": { "type": "string", "enum": ["amplitude", "rms", "max_abs", "mean_pos"] },
                        "half_window": { "type": "integer" }
                    },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_extract_geobodies",
                "description": "Extract ranked 3D connected-component geobodies above threshold_sigma * RMS with Gross Rock Volume (m^3) & SNR.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "threshold_sigma": { "type": "number" },
                        "min_voxels": { "type": "integer" },
                        "max_bodies": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "seistect_verify_horizon",
                "description": "Run the Horizon Integrity Oracle (waveform correlation, roughness, stratigraphic crossings, well-marker misties).",
                "inputSchema": {
                    "type": "object",
                    "properties": { "horizon_name": { "type": "string" } },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_verify_well_tie",
                "description": "Run the Quantitative Well-to-Seismic Tie Oracle (AI -> RC -> Ricker Synthetic -> Optimal Lag Correlation).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "well_name": { "type": "string" },
                        "wavelet_hz": { "type": "number" }
                    },
                    "required": ["well_name"]
                }
            }),
            json!({
                "name": "seistect_run_spectrum_qc",
                "description": "Compute active seismic volume amplitude spectrum QC: dominant frequency, half-peak octave bandwidth, DC leakage ratio, and recommended non-harmonic RGB frequencies.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_run_gsd_rgb_probe",
                "description": "Run Generalized Spectral Decomposition (GSD) RGB blending on the unstretched active volume with explicit carrier frequencies, cycles, phase, and correlation sharpening; optionally extract a frequency-safe Horizon or Proportional Stratal RGB probe.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "freq_r_hz": { "type": "number" },
                        "freq_g_hz": { "type": "number" },
                        "freq_b_hz": { "type": "number" },
                        "cycles": { "type": "number" },
                        "phase_deg": { "type": "number" },
                        "correlation": { "type": "boolean" },
                        "horizon_name": { "type": "string" },
                        "base_horizon_name": { "type": "string" },
                        "stratal_alpha": { "type": "number" },
                        "half_window": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "seistect_run_frequency_forward_model",
                "description": "Run a 1D frequency-sweep synthetic forward model at a well across [freq_min_hz..freq_max_hz] to determine optimal tie wavelet frequency, peak thin-bed tuning frequency, and Type A/B/C resolvability limits.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "well_name": { "type": "string" },
                        "freq_min_hz": { "type": "number" },
                        "freq_max_hz": { "type": "number" },
                        "step_hz": { "type": "number" }
                    },
                    "required": ["well_name"]
                }
            }),
            json!({
                "name": "seistect_check_attribute_qc_gate",
                "description": "Run the Pre-ML Attribute Quality Control Stop-Gate on a horizon: computes pairwise Pearson correlation matrix across multi-family attributes, prunes redundant pairs, and verifies GSD ±2 Hz parameter stability.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "corr_threshold": { "type": "number" },
                        "gsd_freq_hz": { "type": "number" }
                    },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_render_visual_probe",
                "description": "Render an annotated, coordinate-gridded, colorbar-banded PNG image (inline, crossline, zslice, horizon_rms, well_composite, or crossplot) for multimodal visual inspection.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["inline", "crossline", "zslice", "horizon_rms", "well_composite", "crossplot"] },
                        "index": { "type": "integer" },
                        "output_path": { "type": "string" },
                        "volume_id": { "type": "integer" },
                        "horizon_name": { "type": "string" },
                        "x_curve": { "type": "string" },
                        "y_curve": { "type": "string" }
                    },
                    "required": ["kind", "output_path"]
                }
            }),
            json!({
                "name": "seistect_run_discovery_scan",
                "description": "Run the autonomous multi-domain geological discovery scan (3D bright-spot geobodies + well petrophysics + horizon & well-tie oracles) and stage Proposed hypotheses for review.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_list_hypotheses",
                "description": "List all staged geological hypotheses with Proposed/Accepted/Rejected review status, confidence scores, and evidence.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_review_hypothesis",
                "description": "Accept or Reject a staged Proposed geological hypothesis.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "hypothesis_id": { "type": "integer" },
                        "accept": { "type": "boolean" }
                    },
                    "required": ["hypothesis_id", "accept"]
                }
            }),
            json!({
                "name": "seistect_provenance_log",
                "description": "Return the replayable provenance audit trail of all workspace commands executed.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_focus_grid",
                "description": "Navigate the live desktop 3D/2D crosshair and active Inline/Crossline/Z-Slice indices to a target grid coordinate.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "il_idx": { "type": "integer" },
                        "xl_idx": { "type": "integer" },
                        "z_idx": { "type": "integer" }
                    },
                    "required": ["il_idx", "xl_idx", "z_idx"]
                }
            }),
            json!({
                "name": "seistect_set_camera",
                "description": "Orbit, zoom, or reset the live desktop 3D wgpu camera.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "yaw_deg": { "type": "number" },
                        "pitch_deg": { "type": "number" },
                        "distance": { "type": "number" },
                        "reset": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_open_window",
                "description": "Open or focus a live desktop visualization window (3d, 2d, map, log, wheeler, crossplot) and optionally enable 2-Up tiling.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["3d", "2d", "map", "log", "wheeler", "crossplot"] },
                        "tile_2up": { "type": "boolean" },
                        "axis": { "type": "string", "enum": ["inline", "crossline", "well_composite"] },
                        "map_mode": { "type": "string", "enum": ["zslice", "horizon_rms", "horizon_amp", "isopach", "stratal"] }
                    },
                    "required": ["kind"]
                }
            }),
            json!({
                "name": "seistect_select_volume",
                "description": "Switch the active 3D/2D seismic volume in the live desktop workstation to any registered VolumeId.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "volume_id": { "type": "integer" } },
                    "required": ["volume_id"]
                }
            }),
            json!({
                "name": "seistect_capture_live_viewport",
                "description": "Capture the exact live desktop 3D wgpu framebuffer (or active 2D/Map/Wheeler texture) as a PNG image for multimodal vision inspection.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "output_path": { "type": "string" } },
                    "required": ["output_path"]
                }
            }),
            json!({
                "name": "seistect_get_ui_state",
                "description": "Inspect the live desktop workstation UI state (open tabs, active tab, tile mode, slices, camera, active volume, and read-only lock status).",
                "inputSchema": { "type": "object", "properties": {} }
            }),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc::{LiveBridgeListener, LiveBridgeResponse, serve_connection};
    use seis_io::SyntheticConfig;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn mcp_server_handles_full_autonomous_geology_session() {
        let kernel = WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 48,
            ..Default::default()
        });
        let mut srv = McpServer::new(kernel);

        // 1. Initialize & list tools (now 21 tools including live UI co-presence tools)
        let init = srv
            .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
            .unwrap();
        assert!(init.contains("seistect-mcp"));

        let tools = srv
            .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#)
            .unwrap();
        let tools_v: Value = serde_json::from_str(&tools).unwrap();
        assert!(tools_v["result"]["tools"].as_array().unwrap().len() >= 20);

        // 2. Compute Dip volumes via MCP
        let dip_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"seistect_compute_dip_volumes","arguments":{}}}"#,
            )
            .unwrap();
        assert!(dip_resp.contains("dip_mag_id"));

        // 3. Extract 3D Geobodies via MCP
        let gb_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"seistect_extract_geobodies","arguments":{"threshold_sigma":1.8,"min_voxels":5,"max_bodies":5}}}"#,
            )
            .unwrap();
        assert!(gb_resp.contains("geobodies"));

        // 4. Verify Horizon Integrity Oracle via MCP
        let hor_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"seistect_verify_horizon","arguments":{"horizon_name":"Reservoir Top (MPE)"}}}"#,
            )
            .unwrap();
        assert!(hor_resp.contains("quality_score"));

        // 5. Render a real PNG visual probe & verify PNG header on disk
        let tmp_png = std::env::temp_dir().join("seistect_mcp_test_probe.png");
        let req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "seistect_render_visual_probe",
                "arguments": {
                    "kind": "inline",
                    "index": 12,
                    "output_path": tmp_png.to_string_lossy()
                }
            }
        });
        let probe_resp = srv.handle_line(&req.to_string()).unwrap();
        assert!(probe_resp.contains("width_px"));
        let bytes = std::fs::read(&tmp_png).expect("probe png written");
        assert_eq!(&bytes[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        let _ = std::fs::remove_file(&tmp_png);

        // 6. Run Autonomous Discovery Scan & Accept Hypothesis #1 via MCP
        let scan_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"seistect_run_discovery_scan","arguments":{}}}"#,
            )
            .unwrap();
        assert!(scan_resp.contains("hypotheses"));
        assert!(!srv.headless_kernel().unwrap().hypotheses.is_empty());

        let rev_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"seistect_review_hypothesis","arguments":{"hypothesis_id":1,"accept":true}}}"#,
            )
            .unwrap();
        assert!(rev_resp.contains("ACCEPTED"));

        // 7. Run Spectrum QC, GSD RGB Probe, Frequency Forward Model & Attribute QC Stop-Gate via MCP
        let spec_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"seistect_run_spectrum_qc","arguments":{}}}"#,
            )
            .unwrap();
        assert!(spec_resp.contains("octave_bandwidth"));

        let gsd_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"seistect_run_gsd_rgb_probe","arguments":{"freq_r_hz":18,"freq_g_hz":32,"freq_b_hz":48,"horizon_name":"Reservoir Top (MPE)"}}}"#,
            )
            .unwrap();
        assert!(gsd_resp.contains("tuning_thickness_ms"));

        let well_name = srv.headless_kernel().unwrap().wells[0].name.clone();
        let fwd_req = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "seistect_run_frequency_forward_model",
                "arguments": { "well_name": well_name, "freq_min_hz": 15.0, "freq_max_hz": 40.0, "step_hz": 5.0 }
            }
        });
        let fwd_resp = srv.handle_line(&fwd_req.to_string()).unwrap();
        assert!(fwd_resp.contains("optimal_tie_freq_hz"));

        let qc_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"seistect_check_attribute_qc_gate","arguments":{"horizon_name":"Reservoir Top (MPE)","corr_threshold":0.90,"gsd_freq_hz":30.0}}}"#,
            )
            .unwrap();
        assert!(qc_resp.contains("retained_attributes"));

        // 8. Verify provenance log captured all autonomous steps
        assert!(srv.headless_kernel().unwrap().provenance.len() >= 9);
    }

    #[test]
    fn mcp_auto_live_attaches_to_socket_and_falls_back_when_absent() {
        let sock_path = std::env::temp_dir().join(format!(
            "seistect_mcp_autolive_{}_{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let listener = LiveBridgeListener::bind(&sock_path).expect("bind test socket");
        let live_kernel = Arc::new(Mutex::new(WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 32,
            ..Default::default()
        })));
        let lk_srv = live_kernel.clone();

        let srv_thread = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok(stream) = listener.accept() {
                    let k = lk_srv.clone();
                    serve_connection(stream, move |req| {
                        let mut guard = k.lock().unwrap();
                        let g = &mut *guard;
                        let mut seq = 100u64;
                        let mut view = crate::kernel::DomainViewMut {
                            volumes: &mut g.volumes,
                            engine: &mut g.engine,
                            horizons: &mut g.horizons,
                            faults: &mut g.faults,
                            point_sets: &mut g.point_sets,
                            wells: &mut g.wells,
                            geobodies: &mut g.geobodies,
                            hypotheses: &mut g.hypotheses,
                            provenance: &mut g.provenance,
                            next_seq: &mut seq,
                        };
                        match view.execute(&req.actor, req.command, "live_desktop") {
                            Ok((data, _)) => LiveBridgeResponse::ok(req.id, data),
                            Err(err) => LiveBridgeResponse::err(req.id, err),
                        }
                    });
                }
            }
        });

        let mut mcp = McpServer::new_auto_live(sock_path.clone(), PathBuf::from("."));
        let r_list = mcp
            .handle_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"seistect_list_workspace","arguments":{}}}"#,
            )
            .unwrap();
        assert!(r_list.contains("live_desktop"));

        let r_scan = mcp
            .handle_line(
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"seistect_run_discovery_scan","arguments":{}}}"#,
            )
            .unwrap();
        assert!(r_scan.contains("hypotheses"));
        srv_thread.join().expect("live server thread joined");
        assert!(!live_kernel.lock().unwrap().hypotheses.is_empty());

        // Now verify read-only classification helper
        assert!(!AgentCommand::ListWorkspace.is_mutating());
        assert!(!AgentCommand::GetLiveUiState.is_mutating());
        assert!(AgentCommand::RunDiscoveryScan.is_mutating());
        assert!(AgentCommand::OpenVizWindow {
            kind: "crossplot".into(),
            tile_2up: Some(true),
            axis: None,
            map_mode: None,
        }
        .is_mutating());

        // Fallback test: non-existent socket path falls back to headless seamlessly
        let absent = std::env::temp_dir().join("seistect_definitely_not_running_99999.sock");
        let mut mcp_fb = McpServer::new_auto_live(absent, PathBuf::from("/nonexistent_dir"));
        let r_fb = mcp_fb
            .handle_line(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"seistect_list_workspace","arguments":{}}}"#,
            )
            .unwrap();
        assert!(r_fb.contains("headless"));
    }
}
