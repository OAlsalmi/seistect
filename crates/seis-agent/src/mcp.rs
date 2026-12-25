use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde_json::{Value, json};

use crate::ipc::{BridgeClientError, LiveBridgeRequest, send_request};
use crate::kernel::{AgentCommand, WorkspaceKernel};
use crate::process;

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_file(stem: &str, ext: &str) -> String {
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir()
        .join(format!("{stem}_{pid}_{seq}.{ext}"))
        .to_string_lossy()
        .to_string()
}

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
    embedded: bool,
}

impl McpServer {
    /// Construct a standalone headless MCP server around an explicit `WorkspaceKernel`.
    pub fn new(kernel: WorkspaceKernel) -> Self {
        Self {
            mode: McpDispatchMode::HeadlessOnly(kernel),
            next_ipc_id: 1,
            embedded: false,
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
            embedded: false,
        }
    }

    /// Mark this server as embedded inside a live `seistect-gpui` session (hides `seistect_launch_app`).
    pub fn set_embedded(&mut self, embedded: bool) {
        self.embedded = embedded;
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

        // Per JSON-RPC 2.0, any message without an `id` is a notification and must not be answered.
        if id.is_none() {
            return None;
        }

        let resp_id = id.unwrap_or(Value::Null);
        let result: Result<Value, (i32, String)> = match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": { "listChanged": false },
                    "resources": { "subscribe": false, "listChanged": false },
                    "prompts": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "seistect-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "instructions": crate::chat::SEISTECT_GEOSCIENCE_PLAYBOOK
            })),
            "ping" => Ok(json!({})),
            "prompts/list" => Ok(json!({ "prompts": Self::prompt_definitions() })),
            "prompts/get" => {
                let pname = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
                Self::get_prompt(pname, params.get("arguments"))
                    .ok_or_else(|| (-32602, format!("Unknown prompt '{pname}'")))
            }
            "tools/list" => {
                let mut tools = Self::tool_definitions();
                if self.embedded {
                    tools.retain(|t| t["name"].as_str() != Some("seistect_launch_app"));
                }
                Ok(json!({ "tools": tools }))
            }
            "tools/call" => self.handle_tool_call(&params),
            "resources/list" => Ok(json!({
                "resources": [
                    {
                        "uri": "seistect://workspace/summary",
                        "name": "SeisTect Active Workspace Summary",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "seistect://workspace/story",
                        "name": "SeisTect Interactive Geological Story & Synthesis",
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
                    "seistect://workspace/story" => AgentCommand::ManageStory {
                        action: "get".into(),
                        title: None,
                        executive_summary: None,
                        data_quality_caveats: None,
                        chapter_id: None,
                        chapter_heading: None,
                        chapter_category: None,
                        chapter_narrative: None,
                        beat_id: None,
                        beat_title: None,
                        beat_claim: None,
                        beat_confidence: None,
                        beat_oracle_verified: None,
                        beat_focus_grid: None,
                        beat_slice_axis: None,
                        beat_linked_structures: None,
                        beat_probe_path: None,
                        beat_alternatives: None,
                    },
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

        // Special lifecycle tool: launch the live desktop GUI binary and wait for IPC attachment!
        if name == "seistect_launch_app" {
            if self.embedded {
                return Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&json!({
                            "already_running": true,
                            "launched": false,
                            "embedded": true
                        })).unwrap_or_default()
                    }],
                    "isError": false
                }));
            }
            let timeout_secs = args["timeout_secs"].as_u64().unwrap_or(12).clamp(2, 30);
            return Ok(self.handle_launch_app(timeout_secs));
        }

        let cmd = Self::parse_tool_command(name, &args).map_err(|e| (-32602, e))?;

        match self.execute_command("MCP-Agent", cmd) {
            Ok(data) => {
                let mut content = vec![json!({
                    "type": "text",
                    "text": serde_json::to_string_pretty(&data).unwrap_or_default()
                })];
                // Attach native MCP `image` content blocks for visual probe / live screenshot tools
                // so multimodal MCP clients (OpenCode, Pi, Claude, Cursor) see images directly.
                if name == "seistect_capture_live_viewport"
                    || name == "seistect_render_visual_probe"
                    || name == "seistect_mojo_compile_and_run"
                    || name == "seistect_run_dag"
                    || name == "seistect_manage_scenarios"
                    || name == "seistect_well_tie_studio"
                    || name == "seistect_compute_avo"
                    || name == "seistect_classify_terminations"
                    || name == "seistect_visual_critique"
                {
                    let img_path = data
                        .get("path")
                        .and_then(|v| v.as_str())
                        .or_else(|| {
                            data.get("fallback_probe")
                                .and_then(|fp| fp.get("path"))
                                .and_then(|v| v.as_str())
                        });
                    if let Some(p) = img_path
                        && let Ok(bytes) = std::fs::read(p)
                        && bytes.len() <= 8 * 1024 * 1024
                    {
                        content.push(json!({
                            "type": "image",
                            "data": base64::engine::general_purpose::STANDARD.encode(&bytes),
                            "mimeType": "image/png"
                        }));
                    }
                }
                Ok(json!({
                    "content": content,
                    "isError": false
                }))
            }
            Err(err) => Ok(json!({
                "content": [{
                    "type": "text",
                    "text": format!("Error: {err}")
                }],
                "isError": true
            })),
        }
    }

    /// Parse any SeisTect MCP tool name + JSON arguments into a typed [`AgentCommand`].
    /// Shared by both the standalone MCP server and the in-process embedded agent backend.
    pub fn parse_tool_command(name: &str, args: &Value) -> Result<AgentCommand, String> {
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
            "seistect_verify_rgt" => AgentCommand::VerifyRgtOracle,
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
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| unique_temp_file("seistect_probe", "png")),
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
                preset: args
                    .get("preset")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                view: args
                    .get("view")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                yaw_deg: args.get("yaw_deg").and_then(|v| v.as_f64()).map(|v| v as f32),
                pitch_deg: args
                    .get("pitch_deg")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                distance: args
                    .get("distance")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                show_slices: args.get("show_slices").and_then(|v| v.as_bool()),
                show_horizon_diff: args
                    .get("show_horizon_diff")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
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
                horizon_name: args
                    .get("horizon_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                shaded_relief: args.get("shaded_relief").and_then(|v| v.as_bool()),
                sun_azimuth_deg: args
                    .get("sun_azimuth_deg")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                banded_contours: args.get("banded_contours").and_then(|v| v.as_bool()),
                map_colormap: args
                    .get("map_colormap")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                contour_style: args
                    .get("contour_style")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                show_graticule: args.get("show_graticule").and_then(|v| v.as_bool()),
                show_closures: args.get("show_closures").and_then(|v| v.as_bool()),
            },
            "seistect_open_arbitrary_line" => {
                let waypoints: Vec<[f32; 2]> = args
                    .get("waypoints")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|pt| {
                                let p = pt.as_array()?;
                                if p.len() >= 2 {
                                    Some([p[0].as_f64()? as f32, p[1].as_f64()? as f32])
                                } else {
                                    None
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                AgentCommand::OpenArbitraryLine {
                    waypoints,
                    label: args
                        .get("label")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    tile_2up: args.get("tile_2up").and_then(|v| v.as_bool()),
                    output_path: args
                        .get("output_path")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                }
            }
            "seistect_select_volume" => AgentCommand::SelectVolume {
                volume_id: args["volume_id"].as_u64().unwrap_or(0) as usize,
            },
            "seistect_compute_attribute" => AgentCommand::ComputeAttributeVolume {
                input_volume_id: args.get("input_volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                operator: args["operator"].as_str().unwrap_or("envelope").to_string(),
                output_name: args.get("output_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                activate: args["activate"].as_bool().unwrap_or(true),
                half_window: args.get("half_window").and_then(|v| v.as_u64()).map(|v| v as usize),
                low_hz: args.get("low_hz").and_then(|v| v.as_f64()).map(|v| v as f32),
                high_hz: args.get("high_hz").and_then(|v| v.as_f64()).map(|v| v as f32),
                freq_hz: args.get("freq_hz").and_then(|v| v.as_f64()).map(|v| v as f32),
                cycles: args.get("cycles").and_then(|v| v.as_f64()).map(|v| v as f32),
                phase_deg: args.get("phase_deg").and_then(|v| v.as_f64()).map(|v| v as f32),
                correlation: args.get("correlation").and_then(|v| v.as_bool()),
                max_filter_len: args.get("max_filter_len").and_then(|v| v.as_f64()).map(|v| v as f32),
                il_stepout: args.get("il_stepout").and_then(|v| v.as_u64()).map(|v| v as usize),
                xl_stepout: args.get("xl_stepout").and_then(|v| v.as_u64()).map(|v| v as usize),
                radius_xy: args.get("radius_xy").and_then(|v| v.as_u64()).map(|v| v as usize),
                smooth_xy: args.get("smooth_xy").and_then(|v| v.as_u64()).map(|v| v as usize),
                smooth_z: args.get("smooth_z").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_dip: args.get("max_dip").and_then(|v| v.as_f64()).map(|v| v as f32),
            },
            "seistect_configure_rgb_blend" => {
                let freqs_hz = args.get("freqs_hz").and_then(|v| v.as_array()).and_then(|arr| {
                    if arr.len() == 3 {
                        Some([
                            arr[0].as_f64()? as f32,
                            arr[1].as_f64()? as f32,
                            arr[2].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
                AgentCommand::ConfigureRgbBlend {
                    source_mode: args["source_mode"].as_str().unwrap_or("on_the_fly_gsd").to_string(),
                    input_volume_id: args.get("input_volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    freqs_hz,
                    cycles: args.get("cycles").and_then(|v| v.as_f64()).map(|v| v as f32),
                    phase_deg: args.get("phase_deg").and_then(|v| v.as_f64()).map(|v| v as f32),
                    gsd_mode: args.get("gsd_mode").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    save_gsd_volumes: args.get("save_gsd_volumes").and_then(|v| v.as_bool()),
                    vol_r_id: args.get("vol_r_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    vol_g_id: args.get("vol_g_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    vol_b_id: args.get("vol_b_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    geometry: args["geometry"].as_str().unwrap_or("zslice").to_string(),
                    horizon_name: args.get("horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    top_horizon_name: args.get("top_horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    base_horizon_name: args.get("base_horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    stratal_alpha: args.get("stratal_alpha").and_then(|v| v.as_f64()).map(|v| v as f32),
                    half_window: args.get("half_window").and_then(|v| v.as_u64()).map(|v| v as usize),
                    smooth_horizon: args.get("smooth_horizon").and_then(|v| v.as_bool()),
                    fill_horizon_gaps: args.get("fill_horizon_gaps").and_then(|v| v.as_bool()),
                    scaling_mode: args.get("scaling_mode").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    clip_pct: args.get("clip_pct").and_then(|v| v.as_f64()).map(|v| v as f32),
                    log_scale: args.get("log_scale").and_then(|v| v.as_bool()),
                    open_window: args["open_window"].as_bool().unwrap_or(true),
                }
            }
            "seistect_manage_tabs" => AgentCommand::ManageTabs {
                focus_tab_index: args.get("focus_tab_index").and_then(|v| v.as_u64()).map(|v| v as usize),
                close_tab_index: args.get("close_tab_index").and_then(|v| v.as_u64()).map(|v| v as usize),
                tile_2up: args.get("tile_2up").and_then(|v| v.as_bool()),
                ribbon_tab: args.get("ribbon_tab").and_then(|v| v.as_str()).map(|s| s.to_string()),
                inspector_open: args.get("inspector_open").and_then(|v| v.as_bool()),
                drawer_open: args.get("drawer_open").and_then(|v| v.as_bool()),
            },
            "seistect_set_display" => {
                let parse_pair = |key: &str| -> Option<[f32; 2]> {
                    let arr = args.get(key)?.as_array()?;
                    if arr.len() < 2 {
                        return None;
                    }
                    Some([arr[0].as_f64()? as f32, arr[1].as_f64()? as f32])
                };
                AgentCommand::SetDisplay {
                    colormap: args.get("colormap").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    clip_min: args.get("clip_min").and_then(|v| v.as_f64()).map(|v| v as f32),
                    clip_max: args.get("clip_max").and_then(|v| v.as_f64()).map(|v| v as f32),
                    auto_clip: args.get("auto_clip").and_then(|v| v.as_bool()),
                    symmetric: args.get("symmetric").and_then(|v| v.as_bool()),
                    reverse: args.get("reverse").and_then(|v| v.as_bool()),
                    z_exaggeration: args.get("z_exaggeration").and_then(|v| v.as_f64()).map(|v| v as f32),
                    overlay_enabled: args.get("overlay_enabled").and_then(|v| v.as_bool()),
                    overlay_colormap: args.get("overlay_colormap").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    overlay_opacity: args.get("overlay_opacity").and_then(|v| v.as_f64()).map(|v| v as f32),
                    cloud_enabled: args.get("cloud_enabled").and_then(|v| v.as_bool()),
                    cloud_deadband: args.get("cloud_deadband").and_then(|v| v.as_f64()).map(|v| v as f32),
                    cloud_density: args.get("cloud_density").and_then(|v| v.as_f64()).map(|v| v as f32),
                    cloud_opacity_mode: args.get("cloud_opacity_mode").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    cloud_gradient_weight: args.get("cloud_gradient_weight").and_then(|v| v.as_f64()).map(|v| v as f32),
                    cloud_shadow_strength: args.get("cloud_shadow_strength").and_then(|v| v.as_f64()).map(|v| v as f32),
                    cloud_tricubic: args.get("cloud_tricubic").and_then(|v| v.as_bool()),
                    cloud_crop_il: parse_pair("cloud_crop_il"),
                    cloud_crop_xl: parse_pair("cloud_crop_xl"),
                    cloud_crop_z: parse_pair("cloud_crop_z"),
                    show_contours: args.get("show_contours").and_then(|v| v.as_bool()),
                    contour_interval: args
                        .get("contour_interval")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    shaded_relief: args.get("shaded_relief").and_then(|v| v.as_bool()),
                    sun_azimuth_deg: args
                        .get("sun_azimuth_deg")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    banded_contours: args.get("banded_contours").and_then(|v| v.as_bool()),
                    map_colormap: args
                        .get("map_colormap")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    contour_style: args
                        .get("contour_style")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    show_graticule: args.get("show_graticule").and_then(|v| v.as_bool()),
                    show_closures: args.get("show_closures").and_then(|v| v.as_bool()),
                    swipe_enabled: args.get("swipe_enabled").and_then(|v| v.as_bool()),
                    swipe_split: args
                        .get("swipe_split")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    swipe_blink_b: args.get("swipe_blink_b").and_then(|v| v.as_bool()),
                    swipe_compare_mode: args
                        .get("swipe_compare_mode")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    swipe_compare_volume_id: args
                        .get("swipe_compare_volume_id")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                }
            }
            "seistect_set_object_visibility" => AgentCommand::SetObjectVisibility {
                show_inline: args.get("show_inline").and_then(|v| v.as_bool()),
                show_crossline: args.get("show_crossline").and_then(|v| v.as_bool()),
                show_zslice: args.get("show_zslice").and_then(|v| v.as_bool()),
                show_volume_cloud: args.get("show_volume_cloud").and_then(|v| v.as_bool()),
                horizon_name: args.get("horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                horizon_visible: args.get("horizon_visible").and_then(|v| v.as_bool()),
                fault_name: args.get("fault_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                fault_visible: args.get("fault_visible").and_then(|v| v.as_bool()),
                well_name: args.get("well_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                well_visible: args.get("well_visible").and_then(|v| v.as_bool()),
                geobody_id: args.get("geobody_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                geobody_visible: args.get("geobody_visible").and_then(|v| v.as_bool()),
                pointset_name: args.get("pointset_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                pointset_visible: args.get("pointset_visible").and_then(|v| v.as_bool()),
                polygon_name: args.get("polygon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                polygon_visible: args.get("polygon_visible").and_then(|v| v.as_bool()),
                pin_well_names: args.get("pin_well_names").and_then(|v| v.as_array()).map(|a| {
                    a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
                }),
                pin_log_tracks: args.get("pin_log_tracks").and_then(|v| v.as_array()).map(|a| {
                    a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
                }),
            },
            "seistect_manage_horizon" => AgentCommand::ManageHorizon {
                action: args["action"].as_str().unwrap_or("smooth_fill").to_string(),
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                base_horizon_name: args.get("base_horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                smooth_passes: args.get("smooth_passes").and_then(|v| v.as_u64()).map(|v| v as usize),
                fill_gaps: args.get("fill_gaps").and_then(|v| v.as_bool()),
                create_copy: args.get("create_copy").and_then(|v| v.as_bool()),
            },
            "seistect_grid_horizon" => AgentCommand::GridHorizon {
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                algorithm: args.get("algorithm").and_then(|v| v.as_str()).map(|s| s.to_string()),
                scope: args.get("scope").and_then(|v| v.as_str()).map(|s| s.to_string()),
                max_hole_size: args.get("max_hole_size").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_search_radius: args.get("max_search_radius").and_then(|v| v.as_f64()).map(|v| v as f32),
                tension: args.get("tension").and_then(|v| v.as_f64()).map(|v| v as f32),
                idw_power: args.get("idw_power").and_then(|v| v.as_f64()).map(|v| v as f32),
                respect_faults: args.get("respect_faults").and_then(|v| v.as_bool()),
                max_fault_tear: args.get("max_fault_tear").and_then(|v| v.as_f64()).map(|v| v as f32),
                polygon_name: args.get("polygon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                despike_before: args.get("despike_before").and_then(|v| v.as_bool()),
                smooth_passes: args.get("smooth_passes").and_then(|v| v.as_u64()).map(|v| v as usize),
                follow_seismic_trend: args.get("follow_seismic_trend").and_then(|v| v.as_bool()),
                snap_to_seismic: args.get("snap_to_seismic").and_then(|v| v.as_bool()),
                min_reflector_corr: args.get("min_reflector_corr").and_then(|v| v.as_f64()).map(|v| v as f32),
                event: args.get("event").and_then(|v| v.as_str()).map(|s| s.to_string()),
                create_copy: args.get("create_copy").and_then(|v| v.as_bool()),
            },
            "seistect_fault_horizon_cutoffs" => AgentCommand::ComputeFaultHorizonCutoffs {
                horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                fault_name: args.get("fault_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                save_heave_polygons: args.get("save_heave_polygons").and_then(|v| v.as_bool()),
            },
            "seistect_add_fault_stick" => {
                let pts = args
                    .get("points")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                let pa = p.as_array()?;
                                if pa.len() >= 3 {
                                    Some([
                                        pa[0].as_f64()? as f32,
                                        pa[1].as_f64()? as f32,
                                        pa[2].as_f64()? as f32,
                                    ])
                                } else {
                                    None
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                AgentCommand::AddFaultStick {
                    fault_name: args["fault_name"].as_str().unwrap_or("Fault-1").to_string(),
                    points: pts,
                }
            }
            "seistect_add_point_pick" => AgentCommand::AddPointPick {
                pointset_name: args["pointset_name"].as_str().unwrap_or("Targets").to_string(),
                il: args["il"].as_f64().unwrap_or(0.0) as f32,
                xl: args["xl"].as_f64().unwrap_or(0.0) as f32,
                z: args["z"].as_f64().unwrap_or(0.0) as f32,
                label: args["label"].as_str().unwrap_or("Target").to_string(),
            },
            "seistect_manage_polygon" => {
                let vertices = args.get("vertices").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter()
                        .filter_map(|p| {
                            let pa = p.as_array()?;
                            if pa.len() >= 3 {
                                Some([
                                    pa[0].as_f64()? as f32,
                                    pa[1].as_f64()? as f32,
                                    pa[2].as_f64()? as f32,
                                ])
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                });
                AgentCommand::ManagePolygon {
                    action: args["action"].as_str().unwrap_or("list").to_string(),
                    name: args["name"].as_str().unwrap_or("Polygon-1").to_string(),
                    category: args.get("category").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    color_hex: args.get("color").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    closed: args.get("closed").and_then(|v| v.as_bool()),
                    filled: args.get("filled").and_then(|v| v.as_bool()),
                    visible: args.get("visible").and_then(|v| v.as_bool()),
                    notes: args.get("notes").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    vertices,
                }
            }
            "seistect_stats_polygon" => AgentCommand::StatsPolygon {
                name: args["name"].as_str().unwrap_or("").to_string(),
                volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                z_min: args.get("z_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                z_max: args.get("z_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                horizon_name: args.get("horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                half_window: args.get("half_window").and_then(|v| v.as_u64()).map(|v| v as usize),
            },
            "seistect_interpret_grid" => {
                let seeds = args.get("seeds").and_then(|v| v.as_array()).map(|arr| {
                    arr.iter()
                        .filter_map(|p| {
                            let pa = p.as_array()?;
                            if pa.len() >= 3 {
                                Some([
                                    pa[0].as_f64()? as f32,
                                    pa[1].as_f64()? as f32,
                                    pa[2].as_f64()? as f32,
                                ])
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                });
                AgentCommand::InterpretGrid {
                    horizon_name: args["horizon_name"].as_str().unwrap_or("Grid Horizon").to_string(),
                    mode: args["mode"].as_str().unwrap_or("track").to_string(),
                    volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    il_min: args.get("il_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                    il_max: args.get("il_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                    xl_min: args.get("xl_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                    xl_max: args.get("xl_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                    z_min: args.get("z_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                    z_max: args.get("z_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                    il_step: args.get("il_step").and_then(|v| v.as_u64()).map(|v| v as usize),
                    xl_step: args.get("xl_step").and_then(|v| v.as_u64()).map(|v| v as usize),
                    polygon_name: args.get("polygon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    seeds,
                    event: args.get("event").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    min_correlation: args.get("min_correlation").and_then(|v| v.as_f64()).map(|v| v as f32),
                    max_dip: args.get("max_dip").and_then(|v| v.as_u64()).map(|v| v as usize),
                    dip_guided: args.get("dip_guided").and_then(|v| v.as_bool()),
                    snap_after_interpolate: args.get("snap_after_interpolate").and_then(|v| v.as_bool()),
                    smooth_passes: args.get("smooth_passes").and_then(|v| v.as_u64()).map(|v| v as usize),
                    show_grid_box: args.get("show_grid_box").and_then(|v| v.as_bool()),
                }
            }
            "seistect_set_crossplot" => {
                let brush = args.get("brush").and_then(|v| v.as_array()).and_then(|a| {
                    if a.len() == 4 {
                        Some([
                            a[0].as_f64()? as f32,
                            a[1].as_f64()? as f32,
                            a[2].as_f64()? as f32,
                            a[3].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
                AgentCommand::SetCrossplot {
                    x_curve: args.get("x_curve").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    y_curve: args.get("y_curve").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    brush,
                    clear_brush: args.get("clear_brush").and_then(|v| v.as_bool()),
                    open_window: args.get("open_window").and_then(|v| v.as_bool()),
                }
            }
            "seistect_build_horizon_rgt" => AgentCommand::BuildHorizonRgt {
                horizon_name: args.get("horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                open_wheeler: args.get("open_wheeler").and_then(|v| v.as_bool()),
            },
            "seistect_transform_rgt_domain" => AgentCommand::TransformRgtDomain {
                direction: args.get("direction").and_then(|v| v.as_str()).map(|s| s.to_string()),
                object_types: args.get("object_types").and_then(|v| v.as_str()).map(|s| s.to_string()),
                object_names: args.get("object_names").and_then(|v| v.as_str()).map(|s| s.to_string()),
                volume_name: args.get("volume_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                rgt_volume_name: args.get("rgt_volume_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                rgt_units: args.get("rgt_units").and_then(|v| v.as_str()).map(|s| s.to_string()),
                create_copy: args.get("create_copy").and_then(|v| v.as_bool()),
            },
            "seistect_export_artifact" => AgentCommand::ExportArtifact {
                kind: args["kind"].as_str().unwrap_or("segy").to_string(),
                output_path: args["output_path"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| unique_temp_file("seistect_export", "sgy")),
                volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                horizon_name: args.get("horizon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                pointset_name: args.get("pointset_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                polygon_name: args.get("polygon_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
            },
            "seistect_manage_slices" => AgentCommand::ManageSlices {
                action: args["action"].as_str().unwrap_or("list").to_string(),
                axis: args.get("axis").and_then(|v| v.as_str()).map(|s| s.to_string()),
                index: args.get("index").and_then(|v| v.as_u64()).map(|v| v as usize),
                slice_id: args.get("slice_id").and_then(|v| v.as_u64()),
                volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                attribute: args.get("attribute").and_then(|v| v.as_str()).map(|s| s.to_string()),
                colormap: args.get("colormap").and_then(|v| v.as_str()).map(|s| s.to_string()),
                name: args.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                visible: args.get("visible").and_then(|v| v.as_bool()),
            },
            "seistect_capture_live_viewport" => AgentCommand::CaptureLiveViewport {
                output_path: args["output_path"]
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| unique_temp_file("seistect_live_viewport", "png")),
            },
            "seistect_get_ui_state" => AgentCommand::GetLiveUiState,
            "seistect_save_project" => AgentCommand::SaveProject {
                directory: args
                    .get("directory")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.to_string()),
            },
            "seistect_manage_structures" => {
                let parse_pt = |key: &str| -> Option<[usize; 3]> {
                    let arr = args.get(key)?.as_array()?;
                    if arr.len() < 3 {
                        return None;
                    }
                    Some([
                        arr[0].as_u64()? as usize,
                        arr[1].as_u64()? as usize,
                        arr[2].as_u64()? as usize,
                    ])
                };
                let parse_str_vec = |key: &str| -> Option<Vec<String>> {
                    Some(
                        args.get(key)?
                            .as_array()?
                            .iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect(),
                    )
                };
                AgentCommand::ManageStructures {
                    action: args["action"].as_str().unwrap_or("list").to_string(),
                    id: args.get("id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    name: args.get("name").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    kind: args.get("kind").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    color_hex: args
                        .get("color")
                        .or_else(|| args.get("color_hex"))
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    status: args.get("status").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    visible: args.get("visible").and_then(|v| v.as_bool()),
                    opacity: args.get("opacity").and_then(|v| v.as_f64()).map(|v| v as f32),
                    render_mode: args.get("render_mode").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    confidence: args.get("confidence").and_then(|v| v.as_f64()).map(|v| v as f32),
                    summary: args.get("summary").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    conclusion: args
                        .get("conclusion")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    roi_min: parse_pt("roi_min"),
                    roi_max: parse_pt("roi_max"),
                    focus_grid: parse_pt("focus_grid"),
                    horizon_name: args
                        .get("horizon_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    fault_name: args
                        .get("fault_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    geobody_name: args
                        .get("geobody_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    polygon_name: args
                        .get("polygon_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    pointset_name: args
                        .get("pointset_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    related_structures: parse_str_vec("related_structures"),
                    evidence_summary: args
                        .get("evidence_summary")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    evidence_metric: args
                        .get("evidence_metric")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    evidence_artifact_path: args
                        .get("evidence_artifact_path")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    evidence_passed: args.get("evidence_passed").and_then(|v| v.as_bool()),
                    evidence_source: args
                        .get("evidence_source")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    structural_style: args
                        .get("structural_style")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    fluid_and_dhi_notes: args
                        .get("fluid_and_dhi_notes")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    uncertainties: parse_str_vec("uncertainties"),
                    recommended_next_steps: parse_str_vec("recommended_next_steps"),
                }
            }
            "seistect_manage_story" => {
                let parse_pt = |key: &str| -> Option<[usize; 3]> {
                    let arr = args.get(key)?.as_array()?;
                    if arr.len() < 3 {
                        return None;
                    }
                    Some([
                        arr[0].as_u64()? as usize,
                        arr[1].as_u64()? as usize,
                        arr[2].as_u64()? as usize,
                    ])
                };
                let parse_str_vec = |key: &str| -> Option<Vec<String>> {
                    Some(
                        args.get(key)?
                            .as_array()?
                            .iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect(),
                    )
                };
                AgentCommand::ManageStory {
                    action: args
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("get")
                        .to_string(),
                    title: args.get("title").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    executive_summary: args
                        .get("executive_summary")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    data_quality_caveats: parse_str_vec("data_quality_caveats"),
                    chapter_id: args
                        .get("chapter_id")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    chapter_heading: args
                        .get("chapter_heading")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    chapter_category: args
                        .get("chapter_category")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    chapter_narrative: args
                        .get("chapter_narrative")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    beat_id: args.get("beat_id").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                    beat_title: args
                        .get("beat_title")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    beat_claim: args
                        .get("beat_claim")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    beat_confidence: args
                        .get("beat_confidence")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32),
                    beat_oracle_verified: args
                        .get("beat_oracle_verified")
                        .and_then(|v| v.as_bool()),
                    beat_focus_grid: parse_pt("beat_focus_grid"),
                    beat_slice_axis: args
                        .get("beat_slice_axis")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    beat_linked_structures: parse_str_vec("beat_linked_structures"),
                    beat_probe_path: args
                        .get("beat_probe_path")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    beat_alternatives: parse_str_vec("beat_alternatives"),
                }
            }
            "seistect_verify_framework" => AgentCommand::VerifyFramework,
            "seistect_manage_memory" => AgentCommand::ManageMemory {
                action: args
                    .get("action")
                    .and_then(|v| v.as_str())
                    .unwrap_or("list")
                    .to_string(),
                id: args.get("id").and_then(|v| v.as_u64()),
                category: args
                    .get("category")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                fact: args
                    .get("fact")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                confidence: args
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                source: args
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
            },
            "seistect_highlight_structures" => AgentCommand::HighlightStructures {
                structure_ids: args.get("structure_ids").and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as usize))
                            .collect()
                    })
                }),
                structure_names: args.get("structure_names").and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                }),
                category: args.get("category").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                clear: args.get("clear").and_then(|v| v.as_bool()),
                show_labels: args.get("show_labels").and_then(|v| v.as_bool()),
                focus: args.get("focus").and_then(|v| v.as_bool()),
            },
            "seistect_seismic_structure_scan" => {
                let parse_pt = |key: &str| -> Option<[usize; 3]> {
                    let arr = args.get(key)?.as_array()?;
                    if arr.len() < 3 {
                        return None;
                    }
                    Some([
                        arr[0].as_u64()? as usize,
                        arr[1].as_u64()? as usize,
                        arr[2].as_u64()? as usize,
                    ])
                };
                AgentCommand::SeismicStructureScan {
                    volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                    structure_kind: args["structure_kind"]
                        .as_str()
                        .unwrap_or("Gas Show")
                        .to_string(),
                    name_prefix: args
                        .get("name_prefix")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    mode: args["mode"].as_str().unwrap_or("bright_spot").to_string(),
                    sigma: args.get("sigma").and_then(|v| v.as_f64()).map(|v| v as f32),
                    min_val: args.get("min_val").and_then(|v| v.as_f64()).map(|v| v as f32),
                    max_val: args.get("max_val").and_then(|v| v.as_f64()).map(|v| v as f32),
                    min_voxels: args.get("min_voxels").and_then(|v| v.as_u64()).map(|v| v as usize),
                    max_bodies: args.get("max_bodies").and_then(|v| v.as_u64()).map(|v| v as usize),
                    roi_min: parse_pt("roi_min"),
                    roi_max: parse_pt("roi_max"),
                    polygon_name: args
                        .get("polygon_name")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    replace_existing: args.get("replace_existing").and_then(|v| v.as_bool()),
                }
            }
            "seistect_query_seismic" => AgentCommand::QuerySeismic {
                mode: args["mode"].as_str().unwrap_or("trace").to_string(),
                volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                il_idx: args.get("il_idx").and_then(|v| v.as_u64()).map(|v| v as usize),
                xl_idx: args.get("xl_idx").and_then(|v| v.as_u64()).map(|v| v as usize),
                z_min: args.get("z_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                z_max: args.get("z_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                axis: args.get("axis").and_then(|v| v.as_str()).map(ToOwned::to_owned),
                slice_idx: args.get("slice_idx").and_then(|v| v.as_u64()).map(|v| v as usize),
                u_min: args.get("u_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                u_max: args.get("u_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                v_min: args.get("v_min").and_then(|v| v.as_u64()).map(|v| v as usize),
                v_max: args.get("v_max").and_then(|v| v.as_u64()).map(|v| v as usize),
                stride: args.get("stride").and_then(|v| v.as_u64()).map(|v| v as usize),
                horizon_name: args
                    .get("horizon_name")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                well_name: args
                    .get("well_name")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                curves: args.get("curves").and_then(|v| {
                    v.as_array().map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                }),
            },
            "seistect_undo_turn" => AgentCommand::UndoTurn {
                action: args["action"].as_str().unwrap_or("undo").to_string(),
                turn_id: args.get("turn_id").and_then(|v| v.as_u64()),
            },
            "seistect_extract_faults" => AgentCommand::ExtractFaults {
                volume_id: args.get("volume_id").and_then(|v| v.as_u64()).map(|v| v as usize),
                threshold: args.get("threshold").and_then(|v| v.as_f64()).map(|v| v as f32),
                low_is_fault: args.get("low_is_fault").and_then(|v| v.as_bool()),
                sigma: args.get("sigma").and_then(|v| v.as_f64()).map(|v| v as f32),
                min_voxels: args.get("min_voxels").and_then(|v| v.as_u64()).map(|v| v as usize),
                min_z_span: args.get("min_z_span").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_faults: args.get("max_faults").and_then(|v| v.as_u64()).map(|v| v as usize),
            },
            "seistect_find_closures" => AgentCommand::FindClosures {
                horizon_name: args
                    .get("horizon_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                min_relief_samples: args
                    .get("min_relief_samples")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                min_cells: args.get("min_cells").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_closures: args.get("max_closures").and_then(|v| v.as_u64()).map(|v| v as usize),
            },
            "seistect_detect_salt_and_dhi" => AgentCommand::DetectSaltAndDhi {
                mode: args.get("mode").and_then(|v| v.as_str()).unwrap_or("both").to_string(),
                sigma: args.get("sigma").and_then(|v| v.as_f64()).map(|v| v as f32),
                min_voxels: args.get("min_voxels").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_bodies: args.get("max_bodies").and_then(|v| v.as_u64()).map(|v| v as usize),
            },
            "seistect_detect_channels" => AgentCommand::DetectChannels {
                sigma_threshold: args.get("sigma_threshold").and_then(|v| v.as_f64()).map(|v| v as f32),
                min_voxels: args.get("min_voxels").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_channels: args.get("max_channels").and_then(|v| v.as_u64()).map(|v| v as usize),
                min_aspect_ratio: args.get("min_aspect_ratio").and_then(|v| v.as_f64()).map(|v| v as f32),
                persist_attributes: args.get("persist_attributes").and_then(|v| v.as_bool()),
            },
            "seistect_interpret_full_survey" => AgentCommand::InterpretFullSurvey {
                include_attributes: args.get("include_attributes").and_then(|v| v.as_bool()),
                include_surfaces: args.get("include_surfaces").and_then(|v| v.as_bool()),
                include_faults: args.get("include_faults").and_then(|v| v.as_bool()),
                include_channels: args.get("include_channels").and_then(|v| v.as_bool()),
                include_salt_dhi: args.get("include_salt_dhi").and_then(|v| v.as_bool()),
                include_closures: args.get("include_closures").and_then(|v| v.as_bool()),
                max_faults: args.get("max_faults").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_horizons: args.get("max_horizons").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_channels: args.get("max_channels").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_bodies: args.get("max_bodies").and_then(|v| v.as_u64()).map(|v| v as usize),
                max_closures: args.get("max_closures").and_then(|v| v.as_u64()).map(|v| v as usize),
            },
            "seistect_export_report" => AgentCommand::ExportReport {
                output_dir: args
                    .get("output_dir")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                title: args
                    .get("title")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_list_operators" => AgentCommand::ListOperators {
                category: args
                    .get("category")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                backend: args
                    .get("backend")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_run_operator" => AgentCommand::RunOperator {
                operator_id: args
                    .get("operator_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                inputs: args.get("inputs").cloned(),
                params: args.get("params").cloned(),
                output_name: args
                    .get("output_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                activate: args
                    .get("activate")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                backend_policy: args
                    .get("backend_policy")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_mojo_compile_and_run" => {
                let source = args
                    .get("source")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "Missing required string parameter `source`".to_string())?
                    .to_string();
                let scaffold = match args.get("scaffold") {
                    Some(v) if !v.is_null() => Some(
                        serde_json::from_value::<seis_ops::MojoKernelScaffold>(v.clone())
                            .map_err(|e| format!("Invalid `scaffold` object: {e}"))?,
                    ),
                    _ => None,
                };
                AgentCommand::MojoCompileAndRun {
                    source,
                    scaffold,
                    action: args
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("preview_slice")
                        .to_string(),
                    volume_id: args
                        .get("volume_id")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    horizon_name: args
                        .get("horizon_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    params: args.get("params").cloned(),
                    output_name: args
                        .get("output_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    activate: args
                        .get("activate")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    preview_axis: args
                        .get("preview_axis")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    preview_index: args
                        .get("preview_index")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    preview_output_path: args
                        .get("preview_output_path")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    save_to_project: args
                        .get("save_to_project")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    skip_sandbox: args
                        .get("skip_sandbox")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                }
            }
            "seistect_run_dag" => {
                let nodes = args
                    .get("nodes")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .ok_or_else(|| "Missing required array parameter `nodes`".to_string())?;
                let default_out = nodes.len().saturating_sub(1);
                AgentCommand::RunOperatorDag {
                    name: args
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Agent Fused DAG")
                        .to_string(),
                    nodes,
                    output_node: args
                        .get("output_node")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .unwrap_or(default_out),
                    volume_bindings: args.get("volume_bindings").cloned(),
                    output_name: args
                        .get("output_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    activate: args
                        .get("activate")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    backend_policy: args
                        .get("backend_policy")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    preview_only: args
                        .get("preview_only")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    preview_axis: args
                        .get("preview_axis")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    preview_index: args
                        .get("preview_index")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    preview_output_path: args
                        .get("preview_output_path")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                }
            }
            "seistect_extract_from_volume" => AgentCommand::ExtractFromVolume {
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                mode: args
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("high_sigma")
                    .to_string(),
                threshold: args
                    .get("threshold")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(2.0) as f32,
                min_voxels: args
                    .get("min_voxels")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(25) as usize,
                max_bodies: args
                    .get("max_bodies")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(6) as usize,
                classification: args
                    .get("classification")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Custom Anomaly")
                    .to_string(),
                name_prefix: args
                    .get("name_prefix")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                create_polygons: args
                    .get("create_polygons")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                create_hypothesis: args
                    .get("create_hypothesis")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            },
            "seistect_data_health_scan" => AgentCommand::DataHealthScan {
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                auto_condition: args
                    .get("auto_condition")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                activate: args
                    .get("activate")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            },
            "seistect_retrack_horizon_roi" => {
                let seed = args.get("seed").and_then(|v| v.as_array()).and_then(|a| {
                    if a.len() == 3 {
                        Some([
                            a[0].as_f64()? as f32,
                            a[1].as_f64()? as f32,
                            a[2].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
                AgentCommand::RetrackHorizonRoi {
                    horizon_name: args["horizon_name"].as_str().unwrap_or("").to_string(),
                    volume_id: args
                        .get("volume_id")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    il_min: args.get("il_min").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    il_max: args.get("il_max").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    xl_min: args.get("xl_min").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    xl_max: args.get("xl_max").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                    polygon_name: args
                        .get("polygon_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    seed,
                    event: args
                        .get("event")
                        .and_then(|v| v.as_str())
                        .unwrap_or("peak")
                        .to_string(),
                    min_correlation: args
                        .get("min_correlation")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.55) as f32,
                    max_dip_samples: args
                        .get("max_dip_samples")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(4) as usize,
                    respect_faults: args
                        .get("respect_faults")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    feather_border: args
                        .get("feather_border")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(2) as usize,
                }
            }
            "seistect_refine_geobody" => AgentCommand::RefineGeobodyActiveContour {
                geobody_name: args
                    .get("geobody_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                max_iters: args
                    .get("max_iters")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(10) as usize,
                max_expansion_ratio: args
                    .get("max_expansion_ratio")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(3.2) as f32,
                respect_ceiling: args
                    .get("respect_ceiling")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                max_flank_coherence: args
                    .get("max_flank_coherence")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.42) as f32,
            },
            "seistect_manage_scenarios" => {
                let merge_kinds = args
                    .get("merge_kinds")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                AgentCommand::ManageScenarios {
                    action: args
                        .get("action")
                        .and_then(|v| v.as_str())
                        .unwrap_or("list")
                        .to_string(),
                    name: args
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    description: args
                        .get("description")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned),
                    from_branch: args
                        .get("from_branch")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    compare_with: args
                        .get("compare_with")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    merge_kinds,
                    switch: args.get("switch").and_then(|v| v.as_bool()).unwrap_or(true),
                    compare_mode: args
                        .get("compare_mode")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    slice_index: args
                        .get("slice_index")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize),
                    preset: args
                        .get("preset")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    view: args
                        .get("view")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                    output_path: args
                        .get("output_path")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(ToOwned::to_owned),
                }
            }
            "seistect_export_playbook" => AgentCommand::ExportPlaybook {
                name: args
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                description: args
                    .get("description")
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned),
                output_path: args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| unique_temp_file("seistect_playbook", "json")),
                include_mojo_kernels: args
                    .get("include_mojo_kernels")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            },
            "seistect_run_playbook" => AgentCommand::RunPlaybook {
                playbook_path: args
                    .get("playbook_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                playbook_json: args.get("playbook_json").cloned(),
            },
            "seistect_well_tie_studio" => AgentCommand::WellTieStudio {
                well_name: args
                    .get("well_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                wavelet_mode: args
                    .get("wavelet_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("statistical")
                    .to_string(),
                wavelet_hz: args
                    .get("wavelet_hz")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(28.0) as f32,
                max_bulk_shift_samples: args
                    .get("max_bulk_shift_samples")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(16) as isize,
                optimize_phase: args
                    .get("optimize_phase")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                enable_stretch_squeeze: args
                    .get("enable_stretch_squeeze")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                max_stretch_pct: args
                    .get("max_stretch_pct")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(12.0) as f32,
                apply_calibration: args
                    .get("apply_calibration")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                output_path: args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_compute_avo" => AgentCommand::ComputeAvo {
                near_volume_id: args
                    .get("near_volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                mid_volume_id: args
                    .get("mid_volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                far_volume_id: args
                    .get("far_volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                theta_near_deg: args
                    .get("theta_near_deg")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10.0) as f32,
                theta_mid_deg: args
                    .get("theta_mid_deg")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                theta_far_deg: args
                    .get("theta_far_deg")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(35.0) as f32,
                fluid_factor_sigma: args
                    .get("fluid_factor_sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(2.0) as f32,
                synthesize_if_missing: args
                    .get("synthesize_if_missing")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                name_prefix: args
                    .get("name_prefix")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                activate: args
                    .get("activate")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                output_path: args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_classify_terminations" => AgentCommand::ClassifyTerminations {
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                min_downlap_pct: args
                    .get("min_downlap_pct")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10.0) as f32,
                min_discordance_deg: args
                    .get("min_discordance_deg")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(2.2) as f32,
                promote_sequence_boundaries: args
                    .get("promote_sequence_boundaries")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                emit_volume: args
                    .get("emit_volume")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                slice_axis: args
                    .get("slice_axis")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
                slice_index: args
                    .get("slice_index")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                output_path: args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            "seistect_visual_critique" => AgentCommand::VisualCritique {
                volume_id: args
                    .get("volume_id")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize),
                output_path: args
                    .get("output_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned),
            },
            other => return Err(format!("Unknown tool: {other}")),
        };
        Ok(cmd)
    }

    fn handle_launch_app(&mut self, timeout_secs: u64) -> Value {
        let (socket_path, workspace_root) = match &self.mode {
            McpDispatchMode::AutoLive {
                socket_path,
                workspace_root,
                ..
            } => (socket_path.clone(), workspace_root.clone()),
            McpDispatchMode::HeadlessOnly(_) => {
                return json!({
                    "content": [{ "type": "text", "text": "Server is running in --headless mode; desktop launch is disabled." }],
                    "isError": true
                });
            }
        };

        let probe_req = LiveBridgeRequest {
            id: self.next_ipc_id,
            actor: "MCP-Agent".into(),
            command: AgentCommand::GetLiveUiState,
        };
        self.next_ipc_id += 1;
        if let Ok(resp) = send_request(&socket_path, &probe_req)
            && resp.ok
        {
            return json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&json!({
                        "already_running": true,
                        "launched": false,
                        "socket_path": socket_path.to_string_lossy(),
                        "ui_state": resp.data
                    })).unwrap_or_default()
                }],
                "isError": false
            });
        }

        let Some(bin) = process::find_sibling_binary("seistect-gpui", Some(&workspace_root)) else {
            return json!({
                "content": [{ "type": "text", "text": "Error: seistect-gpui binary not found. Build it with `cargo build --release -p seis-gpui`." }],
                "isError": true
            });
        };

        let mut launch_cmd = Command::new(&bin);
        launch_cmd
            .current_dir(&workspace_root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        process::apply_detached(&mut launch_cmd);

        match launch_cmd.spawn() {
            Ok(mut child) => {
                let pid = child.id();
                // Reap the detached GUI child in the background on exit so long-lived `seistect-mcp`
                // servers never accumulate `<defunct>` zombie processes on Unix.
                let _ = std::thread::Builder::new()
                    .name("seistect-gui-reaper".into())
                    .spawn(move || {
                        let _ = child.wait();
                    });
                let deadline = Instant::now() + Duration::from_secs(timeout_secs);
                while Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(250));
                    let ping = LiveBridgeRequest {
                        id: self.next_ipc_id,
                        actor: "MCP-Agent".into(),
                        command: AgentCommand::GetLiveUiState,
                    };
                    self.next_ipc_id += 1;
                    if let Ok(resp) = send_request(&socket_path, &ping)
                        && resp.ok
                    {
                        return json!({
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&json!({
                                    "launched": true,
                                    "already_running": false,
                                    "pid": pid,
                                    "binary": bin.to_string_lossy(),
                                    "socket_path": socket_path.to_string_lossy(),
                                    "ui_state": resp.data
                                })).unwrap_or_default()
                            }],
                            "isError": false
                        });
                    }
                }
                json!({
                    "content": [{ "type": "text", "text": format!("Spawned {} (pid={pid}) but IPC socket {} did not become ready within {timeout_secs}s.", bin.display(), socket_path.display()) }],
                    "isError": true
                })
            }
            Err(e) => json!({
                "content": [{ "type": "text", "text": format!("Failed to spawn {}: {e}", bin.display()) }],
                "isError": true
            }),
        }
    }

    pub fn tool_definitions() -> Vec<Value> {
        vec![
            json!({
                "name": "seistect_launch_app",
                "description": "Launch the live SeisTect desktop workstation (seistect-gpui) if not already running and wait until its live Co-Presence IPC socket is ready for real-time control.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "timeout_secs": { "type": "integer", "description": "Max seconds to wait for live IPC socket (default 12)" }
                    }
                }
            }),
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
                "description": "Extract amplitude, RMS window, max-abs, max-pos, min-neg, or reflection-intensity attribute along an interpreted 3D horizon.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "mode": { "type": "string", "enum": ["amplitude", "rms", "max_abs", "mean_pos", "max_pos", "min_neg", "reflection_intensity"] },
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
                "description": "Render an annotated PNG image for multimodal visual inspection: 2D seismic sections (inline, crossline, zslice), cartographic surface maps (horizon_structure, horizon_dip, horizon_azimuth, horizon_curvature, horizon_rms, horizon_amp, isopach), 3-panel surface diff maps (horizon_diff showing Before | After | Signed ΔZ), well composites, crossplots, OR full hardware-accelerated 4x MSAA 3D scene renders (`kind: '3d_scene'` with curated presets, Fresnel glass horizons, blueprint draft Proposed overlays, and ΔZ ghost diffs).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["inline", "crossline", "zslice", "3d_scene", "horizon_diff", "horizon_structure", "horizon_dip", "horizon_azimuth", "horizon_curvature", "horizon_rms", "horizon_amp", "isopach", "well_composite", "crossplot"] },
                        "index": { "type": "integer" },
                        "output_path": { "type": "string" },
                        "volume_id": { "type": "integer" },
                        "horizon_name": { "type": "string" },
                        "x_curve": { "type": "string" },
                        "y_curve": { "type": "string" },
                        "preset": { "type": "string", "enum": ["clean", "structural", "stratigraphic", "traps", "all"], "description": "3D scene visibility preset when kind='3d_scene' (default 'clean')" },
                        "view": { "type": "string", "enum": ["iso", "oblique", "top", "front", "interps_only"], "description": "3D camera preset when kind='3d_scene' (default 'iso')" },
                        "yaw_deg": { "type": "number", "description": "Optional explicit 3D camera yaw angle in degrees" },
                        "pitch_deg": { "type": "number", "description": "Optional explicit 3D camera pitch angle in degrees" },
                        "distance": { "type": "number", "description": "Optional explicit 3D camera distance" },
                        "show_slices": { "type": "boolean", "description": "Show IL+XL seismic slices inside 3D scene" },
                        "show_horizon_diff": { "type": "string", "description": "Horizon name (or '*' for any edited horizon) to render in 3D signed ΔZ diff + ghost wireframe mode" }
                    },
                    "required": ["kind"]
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
                "description": "Open or focus a live desktop visualization window (3d, 2d, surface/map, log, wheeler, crossplot) with full 2D Surface Viewer styling (shaded relief, contours, dip/azimuth/curvature, closures, colormap) and optional 2-Up tiling.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["3d", "2d", "map", "surface", "log", "wheeler", "crossplot"] },
                        "tile_2up": { "type": "boolean" },
                        "axis": { "type": "string", "enum": ["inline", "crossline", "well_composite"] },
                        "map_mode": { "type": "string", "enum": ["zslice", "structure", "dip", "azimuth", "curvature", "horizon_rms", "horizon_amp", "isopach", "stratal", "spectral_rgb", "probe_rgb"] },
                        "horizon_name": { "type": "string", "description": "Optional horizon name to pin in the 2D Surface Viewer" },
                        "shaded_relief": { "type": "boolean" },
                        "sun_azimuth_deg": { "type": "number" },
                        "banded_contours": { "type": "boolean" },
                        "map_colormap": { "type": "string", "enum": ["roma", "terrain", "turbo", "viridis", "spectrum", "rwb", "grayscale", "petrel"] },
                        "contour_style": { "type": "string", "enum": ["auto", "light", "dark", "gold"] },
                        "show_graticule": { "type": "boolean" },
                        "show_closures": { "type": "boolean" }
                    },
                    "required": ["kind"]
                }
            }),
            json!({
                "name": "seistect_open_arbitrary_line",
                "description": "Draw an arbitrary A—A' cross-section line across the 2D Surface Map using [il, xl] grid waypoints, open/tile a synchronized 2D Arbitrary Seismic Section with draped horizons, and optionally render an annotated PNG probe.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "waypoints": {
                            "type": "array",
                            "items": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2 },
                            "minItems": 2,
                            "description": "List of [il_index, xl_index] waypoints defining the A—A' traverse"
                        },
                        "label": { "type": "string", "description": "Optional cross-section label (default 'A — A\\'')" },
                        "tile_2up": { "type": "boolean", "description": "Tile side-by-side with the active 2D Map / 3D window (default true)" },
                        "output_path": { "type": "string", "description": "Optional PNG path to also render an annotated arbitrary-line probe for visual inspection" }
                    },
                    "required": ["waypoints"]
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
                    "properties": { "output_path": { "type": "string", "description": "Optional destination PNG path (defaults to a unique file in OS temp dir)" } }
                }
            }),
            json!({
                "name": "seistect_get_ui_state",
                "description": "Inspect the live desktop workstation UI state (open tabs, active tab, tile mode, slices, camera, active volume, and read-only lock status).",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_verify_rgt",
                "description": "Run the RGT / Flattening Verification Oracle (checks dRGT/dz monotonicity and horizon flatness in RGT space).",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_compute_attribute",
                "description": "Compute ANY 3-family seismic attribute volume on a chosen input volume with explicit parameters, creating a named 3D seismic attribute volume in the Input Tree (and optionally activating it).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "input_volume_id": { "type": "integer" },
                        "operator": {
                            "type": "string",
                            "enum": ["envelope", "rms", "sweetness", "rai", "gsd", "bandpass", "inst_freq", "inst_phase", "apparent_polarity", "deriv1", "deriv2", "similarity", "dip_guided_variance", "sobel", "chaos", "curv_pos", "curv_neg", "dip_steered_median", "gst_dip_set"]
                        },
                        "output_name": { "type": "string" },
                        "activate": { "type": "boolean" },
                        "half_window": { "type": "integer" },
                        "low_hz": { "type": "number" },
                        "high_hz": { "type": "number" },
                        "freq_hz": { "type": "number" },
                        "cycles": { "type": "number" },
                        "phase_deg": { "type": "number" },
                        "correlation": { "type": "boolean" },
                        "max_filter_len": { "type": "number" },
                        "il_stepout": { "type": "integer" },
                        "xl_stepout": { "type": "integer" },
                        "radius_xy": { "type": "integer" },
                        "smooth_xy": { "type": "integer" },
                        "smooth_z": { "type": "integer" },
                        "max_dip": { "type": "number" }
                    },
                    "required": ["operator"]
                }
            }),
            json!({
                "name": "seistect_configure_rgb_blend",
                "description": "Explicitly configure the live desktop RGB Blend & Horizon/Stratal Probe (either On-the-Fly GSD Spectral or Blend 3 Existing Volumes, Z-Slice / Single Horizon / Top-Base Stratal geometry, horizon smoothing/gap-fill, and Balanced noise-safe gain) and open/update the 2D Map view.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_mode": { "type": "string", "enum": ["on_the_fly_gsd", "existing_volumes"] },
                        "input_volume_id": { "type": "integer" },
                        "freqs_hz": { "type": "array", "items": { "type": "number" } },
                        "cycles": { "type": "number" },
                        "phase_deg": { "type": "number" },
                        "gsd_mode": { "type": "string", "enum": ["convolution", "correlation"] },
                        "save_gsd_volumes": { "type": "boolean" },
                        "vol_r_id": { "type": "integer" },
                        "vol_g_id": { "type": "integer" },
                        "vol_b_id": { "type": "integer" },
                        "geometry": { "type": "string", "enum": ["zslice", "single_horizon", "stratal"] },
                        "horizon_name": { "type": "string" },
                        "top_horizon_name": { "type": "string" },
                        "base_horizon_name": { "type": "string" },
                        "stratal_alpha": { "type": "number" },
                        "half_window": { "type": "integer" },
                        "smooth_horizon": { "type": "boolean" },
                        "fill_horizon_gaps": { "type": "boolean" },
                        "scaling_mode": { "type": "string", "enum": ["balanced", "independent"] },
                        "clip_pct": { "type": "number" },
                        "log_scale": { "type": "boolean" },
                        "open_window": { "type": "boolean" }
                    },
                    "required": ["geometry"]
                }
            }),
            json!({
                "name": "seistect_manage_tabs",
                "description": "Control desktop window tabs, 2-Up split tiling, active Top Ribbon module (home, interp, attributes, flattening, wells, mojo, agent), right inspector pane, and bottom Trace FFT drawer.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "focus_tab_index": { "type": "integer" },
                        "close_tab_index": { "type": "integer" },
                        "tile_2up": { "type": "boolean" },
                        "ribbon_tab": { "type": "string", "enum": ["home", "interp", "attributes", "flattening", "wells", "mojo", "agent"] },
                        "inspector_open": { "type": "boolean" },
                        "drawer_open": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_set_display",
                "description": "Control primary colormap, amplitude clipping, Z-exaggeration, secondary attribute overlay, and Petrel-grade HDR 3D volume raymarching (opacity mode, deadband, density, gradient boundary sculpting, volumetric self-shadowing, 8-fetch tricubic filtering, and chair-cut crop bounds) in the live desktop app.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "colormap": { "type": "string", "enum": ["petrel", "rwb", "bwr", "grayscale", "spectrum", "viridis", "turbo", "coherence", "terrain", "roma"] },
                        "clip_min": { "type": "number" },
                        "clip_max": { "type": "number" },
                        "auto_clip": { "type": "boolean" },
                        "symmetric": { "type": "boolean" },
                        "reverse": { "type": "boolean" },
                        "z_exaggeration": { "type": "number" },
                        "overlay_enabled": { "type": "boolean" },
                        "overlay_colormap": { "type": "string" },
                        "overlay_opacity": { "type": "number" },
                        "cloud_enabled": { "type": "boolean" },
                        "cloud_deadband": { "type": "number", "description": "Transparent center deadband [0.0..0.95]" },
                        "cloud_density": { "type": "number", "description": "Volumetric opacity extinction multiplier [0.1..10.0]" },
                        "cloud_opacity_mode": { "type": "string", "enum": ["v_curve", "peaks", "troughs", "sculpt", "solid"], "description": "Petrel volumetric transfer function mode" },
                        "cloud_gradient_weight": { "type": "number", "description": "3D gradient-magnitude boundary sculpting strength [0.0..1.0]" },
                        "cloud_shadow_strength": { "type": "number", "description": "Volumetric directional self-shadowing strength [0.0..1.0]" },
                        "cloud_tricubic": { "type": "boolean", "description": "Enable 8-fetch zero-ringing C2 tricubic B-spline volume reconstruction" },
                        "cloud_crop_il": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Normalized inline subvolume crop [min, max] in 0..1" },
                        "cloud_crop_xl": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Normalized crossline subvolume crop [min, max] in 0..1" },
                        "cloud_crop_z": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 2, "description": "Normalized depth/time subvolume crop [min, max] in 0..1" },
                        "show_contours": { "type": "boolean", "description": "Toggle horizon elevation contours on 3D & 2D Maps" },
                        "contour_interval": { "type": "number", "description": "Physical Z contour interval (<= 0 resets to Auto)" },
                        "shaded_relief": { "type": "boolean", "description": "Toggle directional shaded relief (hillshade) on active 2D Map tab" },
                        "sun_azimuth_deg": { "type": "number", "description": "Hillshade sun azimuth in degrees (315 = NW)" },
                        "banded_contours": { "type": "boolean", "description": "Toggle GMT/QGIS hypsometric color bands on active 2D Map tab" },
                        "map_colormap": { "type": "string", "enum": ["auto", "roma", "terrain", "turbo", "viridis", "spectrum", "rwb", "grayscale", "petrel"] },
                        "contour_style": { "type": "string", "enum": ["auto", "light", "dark", "gold"] },
                        "show_graticule": { "type": "boolean", "description": "Toggle IL/XL graticule, physical scale bar & North arrow on active 2D Map tab" },
                        "show_closures": { "type": "boolean", "description": "Toggle 4-way & fault-bounded structural closure spill contours on active 2D Map tab" },
                        "swipe_enabled": { "type": "boolean", "description": "Enable interactive Before/After Swipe Curtain & Blink comparator on active 2D Map or 2D Section tab" },
                        "swipe_split": { "type": "number", "description": "Swipe curtain split position in [0.05..0.95] (0.5 = center)" },
                        "swipe_blink_b": { "type": "boolean", "description": "Toggle full-frame Blink Layer B mode (same as pressing B)" },
                        "swipe_compare_mode": { "type": "string", "enum": ["auto", "structure", "dip", "azimuth", "curvature", "rms", "amplitude", "isopach", "stratal", "zslice"], "description": "Layer B map attribute to compare against on active 2D Map tab" },
                        "swipe_compare_volume_id": { "type": "integer", "description": "Layer B volume_id to compare against on active 2D Section tab (e.g., Flattened vs Original or Seismic vs Coherence)" }
                    }
                }
            }),
            json!({
                "name": "seistect_set_object_visibility",
                "description": "Toggle Object Tree visibility checkboxes for the active window (slices, 3D cloud, horizons, faults, wells, geobodies, point sets) and pin/unpin wells & log tracks in Well Log views.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "show_inline": { "type": "boolean" },
                        "show_crossline": { "type": "boolean" },
                        "show_zslice": { "type": "boolean" },
                        "show_volume_cloud": { "type": "boolean" },
                        "horizon_name": { "type": "string" },
                        "horizon_visible": { "type": "boolean" },
                        "fault_name": { "type": "string" },
                        "fault_visible": { "type": "boolean" },
                        "well_name": { "type": "string" },
                        "well_visible": { "type": "boolean" },
                        "geobody_id": { "type": "integer" },
                        "geobody_visible": { "type": "boolean" },
                        "pointset_name": { "type": "string" },
                        "pointset_visible": { "type": "boolean" },
                        "polygon_name": { "type": "string" },
                        "polygon_visible": { "type": "boolean" },
                        "pin_well_names": { "type": "array", "items": { "type": "string" } },
                        "pin_log_tracks": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }),
            json!({
                "name": "seistect_manage_horizon",
                "description": "Smooth & grid-fill an interpreted horizon, compute an isopach between two horizons, select active horizon, or delete a horizon.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["smooth_fill", "isopach", "select", "delete"] },
                        "horizon_name": { "type": "string" },
                        "base_horizon_name": { "type": "string" },
                        "smooth_passes": { "type": "integer" },
                        "fill_gaps": { "type": "boolean" },
                        "create_copy": { "type": "boolean" }
                    },
                    "required": ["action", "horizon_name"]
                }
            }),
            json!({
                "name": "seistect_add_fault_stick",
                "description": "Create or append a 3D fault stick (ordered [il, xl, z] grid coordinates) to a named fault surface and render live.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "fault_name": { "type": "string" },
                        "points": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } }
                    },
                    "required": ["fault_name", "points"]
                }
            }),
            json!({
                "name": "seistect_add_point_pick",
                "description": "Drop a labeled 3D target / prospect point pick into a PointSet at [il, xl, z] grid coordinates.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pointset_name": { "type": "string" },
                        "il": { "type": "number" },
                        "xl": { "type": "number" },
                        "z": { "type": "number" },
                        "label": { "type": "string" }
                    },
                    "required": ["il", "xl", "z", "label"]
                }
            }),
            json!({
                "name": "seistect_manage_polygon",
                "description": "Delineate, draw, update, list, or delete general-purpose 3D polygons/polylines (salt domes, channels, bright spots, prospects, fault polygons, ROIs) in exact vertex order [il, xl, z] and render them live in 3D, 2D sections, and 2D maps.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["create", "add_vertices", "set_vertices", "update", "clear", "delete", "list"] },
                        "name": { "type": "string", "description": "Polygon name (required except for action='list')" },
                        "category": { "type": "string", "description": "Freeform tag, e.g. Salt, Channel, Prospect, Anomaly, ROI, FaultPolygon" },
                        "color": { "type": "string", "description": "Optional hex color like '#38bdf8' or '#f59e0b'" },
                        "closed": { "type": "boolean", "description": "True for closed polygon loop, false for open polyline" },
                        "filled": { "type": "boolean", "description": "Render concave-safe translucent interior fill in 3D and 2D" },
                        "visible": { "type": "boolean" },
                        "notes": { "type": "string" },
                        "vertices": { "type": "array", "items": { "type": "array", "items": { "type": "number" } }, "description": "Ordered [[il, xl, z], ...] survey grid coordinates" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_stats_polygon",
                "description": "Compute seismic or attribute amplitude statistics (mean, std, rms, p05/p95, area km², trace/voxel count) strictly inside a delineated Polygon3D footprint over [z_min..z_max] or around a horizon stratal window.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Name of an existing polygon" },
                        "volume_id": { "type": "integer" },
                        "z_min": { "type": "integer" },
                        "z_max": { "type": "integer" },
                        "horizon_name": { "type": "string", "description": "Optional horizon to extract a ±half_window stratal slice inside the polygon" },
                        "half_window": { "type": "integer" }
                    },
                    "required": ["name"]
                }
            }),
            json!({
                "name": "seistect_interpret_grid",
                "description": "Grid-based surface/horizon interpretation: select a 3D sub-grid [il_min..il_max, xl_min..xl_max, z_min..z_max] (and optional coarse il_step/xl_step or polygon_name mask) and run 8-way multi-pass tracking, windowed event snapping, Petrel-style biharmonic Make Surface / minimum-curvature gridding ('make_surface' / 'interpolate'), global dip-guided surface solving ('dip_surface'), localized smoothing, or clearing.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string", "description": "Target horizon name (created automatically if it does not exist)" },
                        "mode": { "type": "string", "enum": ["track", "snap_window", "interpolate", "make_surface", "dip_surface", "smooth", "clear"] },
                        "volume_id": { "type": "integer" },
                        "il_min": { "type": "integer" },
                        "il_max": { "type": "integer" },
                        "xl_min": { "type": "integer" },
                        "xl_max": { "type": "integer" },
                        "z_min": { "type": "integer" },
                        "z_max": { "type": "integer" },
                        "il_step": { "type": "integer", "description": "Inline grid step (default 1; e.g. 10 for coarse interpretation grid)" },
                        "xl_step": { "type": "integer", "description": "Crossline grid step (default 1)" },
                        "polygon_name": { "type": "string", "description": "Optional polygon name to mask interpretation strictly inside the polygon" },
                        "seeds": { "type": "array", "items": { "type": "array", "items": { "type": "number" } }, "description": "Optional control picks [[il, xl, z], ...]" },
                        "event": { "type": "string", "enum": ["peak", "trough", "zero_pos", "zero_neg"] },
                        "min_correlation": { "type": "number" },
                        "max_dip": { "type": "integer" },
                        "dip_guided": { "type": "boolean" },
                        "snap_after_interpolate": { "type": "boolean" },
                        "smooth_passes": { "type": "integer" },
                        "show_grid_box": { "type": "boolean", "description": "Display the selected grid wireframe box in the live 3D/2D GUI" }
                    },
                    "required": ["horizon_name", "mode"]
                }
            }),
            json!({
                "name": "seistect_grid_horizon",
                "description": "OpendTect/Petrel-grade fault-aware horizon gridding & continuous-reflector interpolation. Supports Dip-Guided Seismic-Trend Residual Minimum Curvature (dip_guided_trend: solves a Background SteeringCube dip-trend surface Z_trend, grids pick residuals via fault-blocked ∇⁴r=0, and locks onto continuous reflectors via wavelet-gated sub-sample wavefront refinement), Minimum Curvature, Delaunay TIN, and Fault-Aware IDW. Respects continuous 3D fault planes, hole-size bounds, and returns reflector-lock correlation + fault cutoffs + Horizon Oracle QC.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string", "description": "Existing horizon name to grid/interpolate" },
                        "algorithm": { "type": "string", "enum": ["dip_guided_trend", "minimum_curvature", "delaunay_tin", "idw"], "description": "Gridding algorithm (default: dip_guided_trend)" },
                        "scope": { "type": "string", "enum": ["only_holes", "convex_hull", "bounding_box", "full_survey", "polygon"], "description": "Spatial extent controlling where empty bins may be filled (default: only_holes)" },
                        "max_hole_size": { "type": "integer", "description": "For scope='only_holes': keep interior holes larger than this cell count open (e.g. salt diapirs or wide fault heaves; default 2500)" },
                        "max_search_radius": { "type": "number", "description": "Max TIN edge length / IDW search radius / biharmonic reach in trace bins (default 48)" },
                        "tension": { "type": "number", "description": "Minimum curvature tension 0.05..0.85 (lower preserves curvature, higher approaches membrane; default 0.25)" },
                        "idw_power": { "type": "number", "description": "Inverse distance exponent (default 2.0)" },
                        "respect_faults": { "type": "boolean", "description": "Block interpolation across continuous 3D fault planes and sharp tear cliffs (default true)" },
                        "max_fault_tear": { "type": "number", "description": "Vertical Z jump (samples) treated as a structural tear cliff (default 5.5)" },
                        "polygon_name": { "type": "string", "description": "Optional closed Polygon3D name to mask gridding footprint" },
                        "despike_before": { "type": "boolean", "description": "Run fault-safe 3x3 MAD cycle-skip despiker before gridding (default true)" },
                        "smooth_passes": { "type": "integer", "description": "Optional fault-preserving post-smoothing passes (default 0)" },
                        "follow_seismic_trend": { "type": "boolean", "description": "Follow 3D SteeringCube seismic dip trend via residual gridding (default true)" },
                        "snap_to_seismic": { "type": "boolean", "description": "Wavelet-locked continuous-reflector sub-sample refinement on gridded cells (default true for dip_guided_trend)" },
                        "min_reflector_corr": { "type": "number", "description": "Minimum zero-mean Pearson correlation required to lock onto a continuous reflector (default 0.58)" },
                        "event": { "type": "string", "enum": ["peak", "trough", "zero_pos", "zero_neg"] },
                        "create_copy": { "type": "boolean", "description": "Create '<name> (Gridded)' copy instead of modifying in place (default false)" }
                    },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_fault_horizon_cutoffs",
                "description": "Intersect continuous strike-ordered 3D fault planes with an interpreted horizon to extract exact 3D fault traces, footwall/hanging-wall cutoffs, closed fault heave polygons, throw, heave, dip, strike, and normal/reverse fault style. Optionally saves closed Fault Heave Polygons into the live workspace for 2D Map / 3D display and gridding masks.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string", "description": "Interpreted horizon name" },
                        "fault_name": { "type": "string", "description": "Optional single fault name (omit to analyze all visible 3D faults)" },
                        "save_heave_polygons": { "type": "boolean", "description": "Save closed fault heave polygons into workspace Polygons for 2D/3D display & export (default false)" }
                    },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_set_crossplot",
                "description": "Configure petrophysical well-log crossplot X/Y curves and optional 2D highlight brush [x_min, x_max, y_min, y_max] (and optionally open the Crossplot window).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "x_curve": { "type": "string" },
                        "y_curve": { "type": "string" },
                        "brush": { "type": "array", "items": { "type": "number" } },
                        "clear_brush": { "type": "boolean" },
                        "open_window": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_build_horizon_rgt",
                "description": "Build a horizon-guided monotonic 3D Relative Geologic Time (RGT) cube and flattened seismic cube, verify with the RGT Oracle, and optionally open a Wheeler Diagram.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "open_wheeler": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_transform_rgt_domain",
                "description": "Return interpretation objects (Horizons, Faults, watertight 3D Geobodies, Polygons, PointSets, Structures) and/or a flattened volume back to Original structural space — or warp Original-space objects forward into Flattened (Wheeler) space — using the workspace's RGT / shift volume.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "direction": { "type": "string", "enum": ["flattened_to_original", "original_to_flattened"], "description": "Default: flattened_to_original" },
                        "object_types": { "type": "string", "description": "Default 'all', or comma-separated subset of 'horizons,faults,geobodies,polygons,point_sets,structures', or 'none' if only unflattening a volume" },
                        "object_names": { "type": "string", "description": "Optional comma-separated object names to warp (omit for all matching objects)" },
                        "volume_name": { "type": "string", "description": "Optional flattened-domain volume name to unflatten back to original space" },
                        "rgt_volume_name": { "type": "string", "description": "Optional RGT volume name (defaults to workspace RelativeGeologicTime volume)" },
                        "rgt_units": { "type": "string", "enum": ["auto", "sample_index", "physical_z"] },
                        "create_copy": { "type": "boolean", "description": "Keep originals and create '<name> (Original)' / '<name> (Flattened)' copies (default false)" }
                    }
                }
            }),
            json!({
                "name": "seistect_export_artifact",
                "description": "Export a 3D seismic volume to SEG-Y (.sgy), an interpreted horizon to ASCII XYZ (.txt), a PointSet to ASCII, or a delineated Polygon to ASCII/GeoJSON.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "kind": { "type": "string", "enum": ["segy", "horizon", "pointset", "polygon_ascii", "polygon_geojson"] },
                        "output_path": { "type": "string" },
                        "volume_id": { "type": "integer" },
                        "horizon_name": { "type": "string" },
                        "pointset_name": { "type": "string" },
                        "polygon_name": { "type": "string" }
                    },
                    "required": ["kind", "output_path"]
                }
            }),
            json!({
                "name": "seistect_manage_slices",
                "description": "List, add, move, toggle visibility, or remove independent georeferenced 3D Inline/Crossline/Z-Slice objects (displaying any volume, seismic attribute, or geobody) in the live 3D scene and Object Tree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "add", "move", "set_visible", "remove"] },
                        "axis": { "type": "string", "enum": ["inline", "crossline", "zslice"] },
                        "index": { "type": "integer" },
                        "slice_id": { "type": "integer" },
                        "volume_id": { "type": "integer" },
                        "attribute": { "type": "string", "description": "Optional on-the-fly attribute: raw, envelope, rms, sweetness, similarity, dip_variance, sobel, chaos, gsd, inst_freq, inst_phase, curv_pos" },
                        "colormap": { "type": "string", "enum": ["petrel", "rwb", "bwr", "grayscale", "coherence", "viridis", "spectrum", "turbo"] },
                        "name": { "type": "string" },
                        "visible": { "type": "boolean" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_save_project",
                "description": "Save the active SeisTect project working directory (.seistect bundle: .sbrk volumes, binary horizons, faults, structures, wells, open window/tab layout, Agent Chat history, and provenance). Pass `directory` when saving a scratch session to a new folder.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "directory": { "type": "string", "description": "Optional destination .seistect folder path (required if current session is scratch/unsaved)." }
                    }
                }
            }),
            json!({
                "name": "seistect_manage_structures",
                "description": "Create, update, link geometries (horizon/fault/geobody/polygon/pointset/ROI), review, delete, list, or synthesize ANY geological structure (Fault, Salt Diapir, Gas Show, Horizon, Channel, Closure, Reef, Gas Chimney, or any custom geological tag) on the unified 3D/2D canvas.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "create", "update", "attach_geometry", "review", "delete", "set_synthesis"] },
                        "id": { "type": "integer" },
                        "name": { "type": "string" },
                        "kind": { "type": "string", "description": "Open geological structure tag (e.g. Fault, Salt Diapir, Gas Show, Horizon, Channel, Closure, Gas Chimney, Unconformity, Reef, MTC, or any custom tag)" },
                        "color": { "type": "string", "description": "Optional hex color like '#d946ef'" },
                        "status": { "type": "string", "enum": ["proposed", "confirmed", "archived"] },
                        "visible": { "type": "boolean" },
                        "confidence": { "type": "number" },
                        "summary": { "type": "string" },
                        "conclusion": { "type": "string" },
                        "roi_min": { "type": "array", "items": { "type": "integer" } },
                        "roi_max": { "type": "array", "items": { "type": "integer" } },
                        "focus_grid": { "type": "array", "items": { "type": "integer" } },
                        "horizon_name": { "type": "string" },
                        "fault_name": { "type": "string" },
                        "geobody_name": { "type": "string" },
                        "polygon_name": { "type": "string" },
                        "pointset_name": { "type": "string" },
                        "related_structures": { "type": "array", "items": { "type": "string" } },
                        "evidence_summary": { "type": "string" },
                        "evidence_metric": { "type": "number" },
                        "evidence_artifact_path": { "type": "string", "description": "Optional visual probe or viewport capture PNG path proving this finding" },
                        "evidence_passed": { "type": "boolean", "description": "Explicit pass/fail result from an oracle or visual QC check" },
                        "evidence_source": { "type": "string", "enum": ["oracle", "visual_probe", "detector", "agent", "manual"] },
                        "structural_style": { "type": "string" },
                        "fluid_and_dhi_notes": { "type": "string" },
                        "uncertainties": { "type": "array", "items": { "type": "string" } },
                        "recommended_next_steps": { "type": "array", "items": { "type": "string" } },
                        "opacity": { "type": "number", "description": "Per-structure opacity multiplier in [0.1, 1.0]" },
                        "render_mode": { "type": "string", "enum": ["solid", "glass", "wireframe"], "description": "3D display mode ('glass' makes salt bodies semi-transparent so internal/flanking structures stay visible)" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_highlight_structures",
                "description": "Visually spotlight 1 or more geological structures (or an entire category such as 'Salt Diapir', 'Fault', 'Gas Show', 'Horizon') on the live 3D & 2D canvas by brightening them with callout halos while dimming non-spotlighted structures, and optionally flying slices to focus on them.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "structure_ids": { "type": "array", "items": { "type": "integer" } },
                        "structure_names": { "type": "array", "items": { "type": "string" } },
                        "category": { "type": "string", "description": "Spotlight all structures matching this category (e.g. 'Salt Diapir', 'Fault', 'Gas Show', 'Horizon')" },
                        "clear": { "type": "boolean", "description": "Clear spotlight and return all structures to normal brightness" },
                        "show_labels": { "type": "boolean", "description": "Show or hide on-canvas structure callout badges" },
                        "focus": { "type": "boolean", "description": "Move slices/camera to the spotlighted structure centroid (default true)" }
                    }
                }
            }),
            json!({
                "name": "seistect_seismic_structure_scan",
                "description": "Multi-attribute seismic-only 3D structure scanner that extracts connected 3D bodies and wraps them into GeologicalStructures (bright_spot/negative_bright_spot/positive_bright_spot for gas shows & tuning; low_value on Coherence for salt diapirs, gas chimneys & fault zones; high_value on Sweetness/Chaos/DipVariance; optionally masked by a user-sketched 2D polygon to extend a sketch into 3D).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "structure_kind": { "type": "string", "description": "Open geological tag applied to extracted structures (e.g. 'Salt Diapir', 'Gas Show', 'Gas Chimney', 'Channel', 'Fault Zone')" },
                        "name_prefix": { "type": "string" },
                        "mode": { "type": "string", "enum": ["bright_spot", "negative_bright_spot", "positive_bright_spot", "high_value", "low_value", "range"] },
                        "sigma": { "type": "number", "description": "Threshold multiplier in std/RMS (default 2.2)" },
                        "min_val": { "type": "number" },
                        "max_val": { "type": "number" },
                        "min_voxels": { "type": "integer" },
                        "max_bodies": { "type": "integer" },
                        "roi_min": { "type": "array", "items": { "type": "integer" } },
                        "roi_max": { "type": "array", "items": { "type": "integer" } },
                        "polygon_name": { "type": "string", "description": "Optional polygon footprint constraining 3D extraction (extends a 2D sketch into 3D)" },
                        "replace_existing": { "type": "boolean" }
                    },
                    "required": ["structure_kind", "mode"]
                }
            }),
            json!({
                "name": "seistect_query_seismic",
                "description": "Read quantitative subsurface numbers directly: 'trace' (1D seismic amplitude trace), 'patch' (decimated 2D slice amplitude window), 'horizon_z' (interpreted horizon depth/time grid samples), or 'well_curves' (LAS wireline log values).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["trace", "patch", "horizon_z", "well_curves"] },
                        "volume_id": { "type": "integer" },
                        "il_idx": { "type": "integer" },
                        "xl_idx": { "type": "integer" },
                        "z_min": { "type": "integer" },
                        "z_max": { "type": "integer" },
                        "axis": { "type": "string", "enum": ["inline", "crossline", "zslice"] },
                        "slice_idx": { "type": "integer" },
                        "u_min": { "type": "integer" },
                        "u_max": { "type": "integer" },
                        "v_min": { "type": "integer" },
                        "v_max": { "type": "integer" },
                        "stride": { "type": "integer" },
                        "horizon_name": { "type": "string" },
                        "well_name": { "type": "string" },
                        "curves": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["mode"]
                }
            }),
            json!({
                "name": "seistect_undo_turn",
                "description": "Undo or redo the most recent interpretation/structure mutation (or revert an entire agent turn by turn_id), or query undo stack status.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["undo", "redo", "status"] },
                        "turn_id": { "type": "integer" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_extract_faults",
                "description": "Automatically extract editable 3D FaultSurface sticks & smooth fault planes from a GST Coherence or edge discontinuity cube (computes GST Coherence automatically if missing) and register each fault as a GeologicalStructure.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "threshold": { "type": "number" },
                        "low_is_fault": { "type": "boolean" },
                        "sigma": { "type": "number" },
                        "min_voxels": { "type": "integer" },
                        "min_z_span": { "type": "integer" },
                        "max_faults": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "seistect_find_closures",
                "description": "Automatically detect 4-way and fault-bounded structural closures and exact spill-point contours on interpreted horizons, compute vertical relief, area (km^2), and trap GRV, and register each as a Closure GeologicalStructure.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "min_relief_samples": { "type": "number" },
                        "min_cells": { "type": "integer" },
                        "max_closures": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "seistect_detect_salt_and_dhi",
                "description": "Run specialized multi-attribute seismic-only detectors for Salt Diapirs (low coherence + transparent core + flanking dip pull-up) and/or Gas DHIs (bright spot SNR + soft-kick negative polarity + low-frequency shadow + basal flat spot).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["salt", "gas", "both"] },
                        "sigma": { "type": "number" },
                        "min_voxels": { "type": "integer" },
                        "max_bodies": { "type": "integer" }
                    },
                    "required": ["mode"]
                }
            }),
            json!({
                "name": "seistect_detect_channels",
                "description": "Detect 3D fluvial / submarine channels and incised valleys from per-Z-normalized Sweetness, Most-Negative Curvature, and Coherence bank contrast. Enforces thin elongated morphometric oracles (rejecting flat sheet beds and circular blobs) and emits 3D Geobodies, ordered 3D thalweg centerlines, sinuosity, width, paleoflow azimuth, and GRV.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sigma_threshold": { "type": "number", "description": "Lateral per-Z z-score threshold (default 1.65)" },
                        "min_voxels": { "type": "integer", "description": "Minimum connected 3D voxels (default 24)" },
                        "max_channels": { "type": "integer", "description": "Max channel systems to emit (default 4)" },
                        "min_aspect_ratio": { "type": "number", "description": "Min 2D PCA elongation ratio (default 1.8)" },
                        "persist_attributes": { "type": "boolean", "description": "Save derived Sweetness volume into project (default true)" }
                    }
                }
            }),
            json!({
                "name": "seistect_interpret_full_survey",
                "description": "Run the 1-click whole-volume autonomous seismic interpretation pipeline (reusing existing workspace attributes, wells, horizons, and faults): Spectrum QC -> Attributes (GST Dip/Coherence, Sweetness, Most-Neg Curvature, Fault Likelihood) -> 3D Faults -> Stratigraphic Surfaces & Unconformities -> 3D Channels -> Salt/Gas DHIs -> Closures -> Well-Top Auto-Tie -> Executive Synthesis & 5-Chapter Story. Use boolean `include_*` flags to run all or target specific domains (surfaces, faults, channels, attributes, closures, salt_dhi).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "include_attributes": { "type": "boolean", "description": "Compute & save derived attributes (default true)" },
                        "include_surfaces": { "type": "boolean", "description": "Auto-interpret unconformities & horizons (default true)" },
                        "include_faults": { "type": "boolean", "description": "Extract bedding-separated 3D fault surfaces (default true)" },
                        "include_channels": { "type": "boolean", "description": "Extract 3D fluvial/submarine channels & thalwegs (default true)" },
                        "include_salt_dhi": { "type": "boolean", "description": "Run falsification-gated Salt & Gas DHI checks (default true)" },
                        "include_closures": { "type": "boolean", "description": "Map fault-aware structural closures (default true)" },
                        "max_faults": { "type": "integer" },
                        "max_horizons": { "type": "integer" },
                        "max_channels": { "type": "integer" },
                        "max_bodies": { "type": "integer" },
                        "max_closures": { "type": "integer" }
                    }
                }
            }),
            json!({
                "name": "seistect_export_report",
                "description": "Export a polished Markdown + self-contained HTML Geological Interpretation Report containing the GeologicalSynthesis, all interpreted structures with seismic evidence, subsurface inventory, and auto-captured 3D/2D spotlight PNG screenshots.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "output_dir": { "type": "string" },
                        "title": { "type": "string" }
                    }
                }
            }),
            json!({
                "name": "seistect_list_operators",
                "description": "Discover every registered SeisTect compute operator (Rust CPU, wgpu GPU, and hot-loaded Mojo Plugin ABI v3/v1 kernels — including 3D volume attributes, 2D horizon kernels, and global solvers) along with their typed JSON parameter schemas and available backends.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "category": { "type": "string", "description": "Optional filter: amplitude_energy, frequency_waveform, geometry_continuity, structural, surface, flattening, detection, custom" },
                        "backend": { "type": "string", "description": "Optional filter: rust_cpu, wgpu_compute, mojo_cpu, mojo_gpu" }
                    }
                }
            }),
            json!({
                "name": "seistect_run_operator",
                "description": "Execute ANY registered Rust, wgpu, or hot-loaded Mojo ABI v3/v1 operator by ID or alias with validated JSON parameters, automatic out-of-core .sbrk streaming, live desktop progress bar, cancellation, and atomic Undo-safe commit.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "operator_id": { "type": "string", "description": "Canonical operator ID or alias (e.g. 'seis.attrib.gst_dip_set', 'seis.surface.fault_smooth', 'mojo.custom.bilateral_3d', 'seis.interp.grid_horizon')" },
                        "inputs": { "type": "object", "description": "Optional named input port bindings (e.g. {\"seismic\": 0, \"horizon\": \"TopReservoir\"})" },
                        "params": { "type": "object", "description": "Typed parameter values matching the operator schema from seistect_list_operators" },
                        "output_name": { "type": "string", "description": "Optional base name for derived output volume(s)" },
                        "activate": { "type": "boolean", "description": "Switch active viewport volume to the primary output upon completion" },
                        "backend_policy": { "type": "string", "enum": ["auto_fastest", "prefer_mojo", "prefer_gpu", "rust_cpu", "mojo_cpu", "wgpu_compute"] }
                    },
                    "required": ["operator_id"]
                }
            }),
            json!({
                "name": "seistect_mojo_compile_and_run",
                "description": "Write, compile, crash-sandbox-verify (in an isolated OS subprocess), hot-mount, preview, and optionally run an arbitrary Pure-Mojo 1.1+ ABI v3 seismic conditioning, attribute, or 2D horizon kernel WITHOUT clobbering core built-in Mojo operators. Pass either a full ABI v3 Mojo module OR a concise `compute_brick(inp: CTensorView, out_v: CTensorViewMut, p0..p3: Float32, ctx_addr: Int) -> Int32` / `compute_surface(grid_in, mask, grid_out, p0..p3, ctx_addr) -> Int32` body with `scaffold` (note: `out` is a reserved keyword in Mojo 1.1+, always name the output tensor `out_v`). Emits an inline Before|After|Difference visual comparison PNG on `preview_slice`.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source": { "type": "string", "description": "Pure Mojo 1.1+ code (full ABI v3 module OR `compute_brick`/`compute_surface` function when `scaffold` is supplied)" },
                        "scaffold": {
                            "type": "object",
                            "description": "Optional auto-wrapper generating ABI v3 manifest & C-ABI exports around `compute_brick`/`compute_surface`",
                            "properties": {
                                "operator_id": { "type": "string", "description": "e.g. 'mojo.agent.spectral_whiten'" },
                                "name": { "type": "string" },
                                "description": { "type": "string" },
                                "execution_kind": { "type": "string", "enum": ["pointwise", "stencil3d", "trace_column", "surface2d"] },
                                "halo": { "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3 },
                                "colormap": { "type": "string", "enum": ["SeismicRwb", "ArStandard", "PetrelRwb", "SeismicBwr", "Grayscale", "Spectrum", "Viridis", "Turbo", "Coherence", "Terrain", "Roma", "PetrelStructure", "OpendTect", "Batlow"] },
                                "symmetric": { "type": "boolean" },
                                "helper_code": { "type": "string" },
                                "params": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "key": { "type": "string" },
                                            "label": { "type": "string" },
                                            "param_type": { "type": "string", "enum": ["float", "int", "bool"] },
                                            "default": { "type": "number" },
                                            "min": { "type": "number" },
                                            "max": { "type": "number" }
                                        },
                                        "required": ["key"]
                                    }
                                }
                            },
                            "required": ["operator_id"]
                        },
                        "action": { "type": "string", "enum": ["compile_and_verify", "preview_slice", "run_full"], "description": "Default 'preview_slice' (fast Before|After PNG before full .sbrk bake)" },
                        "volume_id": { "type": "integer" },
                        "horizon_name": { "type": "string", "description": "Target horizon name when running a `surface2d` kernel with action='run_full'" },
                        "params": { "type": "object" },
                        "output_name": { "type": "string" },
                        "activate": { "type": "boolean" },
                        "preview_axis": { "type": "string", "enum": ["inline", "crossline", "zslice"] },
                        "preview_index": { "type": "integer" },
                        "preview_output_path": { "type": "string" },
                        "save_to_project": { "type": "boolean", "description": "Persist verified .mojo + .so inside project kernels/ library (default true)" }
                    },
                    "required": ["source"]
                }
            }),
            json!({
                "name": "seistect_run_dag",
                "description": "Execute a tile-fused multi-kernel OperatorDag chaining any registered Rust, wgpu, built-in Mojo, and freshly mounted agent Mojo BrickKernels in ONE bounded-memory .sbrk streaming pass (automatic halo summation, zero full-cube intermediate RAM). Supports `preview_only: true` for instant Before|After slice PNG verification.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "nodes": {
                            "type": "array",
                            "description": "Topologically ordered DAG nodes: `{ \"kind\": \"input_volume\", \"key\": \"seismic\" }` or `{ \"kind\": \"invoke\", \"operator_id\": \"...\", \"inputs\": [0], \"output_port\": 0, \"params\": {} }`",
                            "items": { "type": "object" }
                        },
                        "output_node": { "type": "integer", "description": "Index of output node (defaults to last node)" },
                        "volume_bindings": { "type": "object", "description": "Optional map from input key (e.g. 'seismic') to volume_id or volume name" },
                        "output_name": { "type": "string" },
                        "activate": { "type": "boolean" },
                        "backend_policy": { "type": "string", "enum": ["auto_fastest", "prefer_mojo", "prefer_gpu", "rust_cpu", "mojo_cpu", "wgpu_compute"] },
                        "preview_only": { "type": "boolean" },
                        "preview_axis": { "type": "string", "enum": ["inline", "crossline", "zslice"] },
                        "preview_index": { "type": "integer" },
                        "preview_output_path": { "type": "string" }
                    },
                    "required": ["nodes"]
                }
            }),
            json!({
                "name": "seistect_extract_from_volume",
                "description": "Kernel-to-Interpretation bridge: extract connected 3D Geobodies, closed 2D/3D perimeter polygons, GeologicalStructures, and a GeologicalHypothesis from ANY computed attribute, fused DAG, or custom Mojo kernel volume (bounded-memory .sbrk streaming).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer", "description": "Target volume ID (defaults to active volume)" },
                        "mode": { "type": "string", "enum": ["high_sigma", "low_sigma", "abs_sigma", "threshold_above", "threshold_below"] },
                        "threshold": { "type": "number", "description": "Sigma multiplier (for *_sigma) or absolute threshold value (default 2.0)" },
                        "min_voxels": { "type": "integer", "description": "Minimum full-grid-equivalent voxels (default 25)" },
                        "max_bodies": { "type": "integer", "description": "Maximum ranked bodies to extract (default 6)" },
                        "classification": { "type": "string", "description": "Geological category label (e.g. 'Channel', 'Carbonate Mound', 'Volcanic Sill', 'Gas Show', 'Custom Anomaly')" },
                        "name_prefix": { "type": "string" },
                        "create_polygons": { "type": "boolean" },
                        "create_hypothesis": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_data_health_scan",
                "description": "Pre-interpretation Seismic Data Health & Conditioning Diagnostic (bounded-memory): measures spectral bandwidth, AGC vs. true-amplitude gain normalization, statistical phase rotation, inline/crossline acquisition footprint striping, trace-to-trace SNR, and top/bottom mute envelope. Set `auto_condition: true` to automatically stream a tile-fused conditioning DAG when footprint or low SNR is detected.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "auto_condition": { "type": "boolean", "description": "Automatically stream footprint_suppress / sof_diffusion conditioning DAG when issues are diagnosed" },
                        "activate": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_retrack_horizon_roi",
                "description": "Localized Surgical Horizon Re-Tracking strictly inside a bounding box `[il_min..il_max, xl_min..xl_max]` or `polygon_name` footprint. Streams ONLY the local ROI sub-brick (<5 MB RAM), respects 3D fault barriers, preserves exterior picks bit-for-bit, and records a signed ΔZ surface diff snapshot (`seistect_render_visual_probe(kind: 'horizon_diff')`).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "horizon_name": { "type": "string" },
                        "volume_id": { "type": "integer" },
                        "il_min": { "type": "integer" },
                        "il_max": { "type": "integer" },
                        "xl_min": { "type": "integer" },
                        "xl_max": { "type": "integer" },
                        "polygon_name": { "type": "string", "description": "Optional polygon whose footprint constrains the re-tracking patch" },
                        "seed": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "Optional explicit [il, xl, z_idx] seed inside ROI (auto-seeded from high-corr picks when omitted)" },
                        "event": { "type": "string", "enum": ["peak", "trough", "zero_pos_neg", "zero_neg_pos"] },
                        "min_correlation": { "type": "number" },
                        "max_dip_samples": { "type": "integer" },
                        "respect_faults": { "type": "boolean" },
                        "feather_border": { "type": "integer" }
                    },
                    "required": ["horizon_name"]
                }
            }),
            json!({
                "name": "seistect_refine_geobody",
                "description": "3D Narrow-Band Core-to-Envelope Active-Contour Geobody Refinement: evolves a verified salt diapir or chaotic geobody core outward to its bright coherent boundary reflector envelope with 3D curvature regularization, upper ceiling locks, and lateral illumination guards.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "geobody_name": { "type": "string", "description": "Target geobody name (defaults to largest geobody)" },
                        "volume_id": { "type": "integer" },
                        "max_iters": { "type": "integer" },
                        "max_expansion_ratio": { "type": "number" },
                        "respect_ceiling": { "type": "boolean" },
                        "max_flank_coherence": { "type": "number" }
                    }
                }
            }),
            json!({
                "name": "seistect_manage_story",
                "description": "Read or author the interactive multi-chapter GeologicalStory (chapters, navigable StoryBeats linked to real workspace structures, focus slices, probe PNGs, oracle badges, and alternative/falsification hypotheses).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["get", "set_story", "upsert_chapter", "upsert_beat", "clear"] },
                        "title": { "type": "string" },
                        "executive_summary": { "type": "string" },
                        "data_quality_caveats": { "type": "array", "items": { "type": "string" } },
                        "chapter_id": { "type": "string" },
                        "chapter_heading": { "type": "string" },
                        "chapter_category": { "type": "string", "enum": ["data_audit", "structure", "stratigraphy", "traps_fluids", "uncertainties"] },
                        "chapter_narrative": { "type": "string" },
                        "beat_id": { "type": "string" },
                        "beat_title": { "type": "string" },
                        "beat_claim": { "type": "string" },
                        "beat_confidence": { "type": "number" },
                        "beat_oracle_verified": { "type": "boolean" },
                        "beat_focus_grid": { "type": "array", "items": { "type": "integer" }, "minItems": 3, "maxItems": 3 },
                        "beat_slice_axis": { "type": "string", "enum": ["inline", "crossline", "zslice"] },
                        "beat_linked_structures": { "type": "array", "items": { "type": "string" } },
                        "beat_probe_path": { "type": "string" },
                        "beat_alternatives": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_verify_framework",
                "description": "Run the global Structural & Stratigraphic Framework Consistency Oracle across all faults (bedding cross-cut angle, 3D sheet planarity, cross-fault waveform break, multi-horizon throw consistency), all horizons (waveform consistency, illegal crossings, terminations), and cross-fault block waveform correlations.",
                "inputSchema": { "type": "object", "properties": {} }
            }),
            json!({
                "name": "seistect_manage_scenarios",
                "description": "Geological Scenario Branching ('Git for Subsurface Models'): fork, switch, quantitatively compare (Framework Oracle + matched horizon ΔZ stats + 2-Up 2D/3D side-by-side comparison PNG), selectively merge, or delete alternative geological interpretations while sharing immutable `.sbrk` volumes in O(1).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "create", "switch", "compare", "merge", "delete"] },
                        "name": { "type": "string", "description": "Branch name (or Branch A for compare, or source branch for merge)" },
                        "description": { "type": "string" },
                        "from_branch": { "type": "string", "description": "Source branch to fork from on `create` (default active)" },
                        "compare_with": { "type": "string", "description": "Branch B name for `compare`" },
                        "merge_kinds": { "type": "array", "items": { "type": "string" }, "description": "Optional selective merge object types: horizons, faults, geobodies, polygons, structures, hypotheses (empty = merge all)" },
                        "switch": { "type": "boolean", "description": "Switch to newly created branch immediately (default true)" },
                        "compare_mode": { "type": "string", "enum": ["2d_inline", "2d_crossline", "2d_zslice", "3d_scene"] },
                        "slice_index": { "type": "integer" },
                        "preset": { "type": "string", "enum": ["all", "clean", "structural", "stratigraphic", "traps"] },
                        "view": { "type": "string", "enum": ["oblique_ne", "oblique_sw", "top", "inline", "crossline"] },
                        "output_path": { "type": "string", "description": "Output PNG path for 2-Up visual scenario comparison" }
                    },
                    "required": ["action"]
                }
            }),
            json!({
                "name": "seistect_export_playbook",
                "description": "Freeze the current session's replayable interpretation workflow (operators, tile-fused DAGs, surgical edits, and saved Pure-Mojo kernels) into a deterministic, survey-portable JSON Playbook runnable in interactive or headless batch mode (`--playbook`).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "description": { "type": "string" },
                        "output_path": { "type": "string" },
                        "include_mojo_kernels": { "type": "boolean" }
                    }
                }
            }),
            json!({
                "name": "seistect_run_playbook",
                "description": "Execute a deterministic Interpretation Playbook JSON file (auto-compiling & crash-sandbox-verifying any bundled Mojo kernels and replaying every workflow step on the active survey).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "playbook_path": { "type": "string" },
                        "playbook_json": { "type": "object" }
                    }
                }
            }),
            json!({
                "name": "seistect_well_tie_studio",
                "description": "Interactive Well-Tie & Synthetic Seismogram Studio: extracts statistical (local seismic spectrum), deterministic (Wiener), or Ricker wavelets, computes acoustic-impedance synthetics, jointly optimizes bulk shift (Δz) and constant phase rotation (Δφ) via Hilbert rotation, runs strain-bounded smooth stretch/squeeze, optionally applies calibrated T-D shifts to the well, and returns an inline 6-track Well-Tie Panel PNG.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "well_name": { "type": "string", "description": "Target wellbore name (defaults to first well)" },
                        "volume_id": { "type": "integer" },
                        "wavelet_mode": { "type": "string", "enum": ["statistical", "deterministic", "ricker"] },
                        "wavelet_hz": { "type": "number" },
                        "max_bulk_shift_samples": { "type": "integer" },
                        "optimize_phase": { "type": "boolean" },
                        "enable_stretch_squeeze": { "type": "boolean" },
                        "max_stretch_pct": { "type": "number" },
                        "apply_calibration": { "type": "boolean", "description": "Apply calibrated T-D shift directly to the well's trajectory & markers (reversible via Undo)" },
                        "output_path": { "type": "string" }
                    }
                }
            }),
            json!({
                "name": "seistect_compute_avo",
                "description": "Multi-Angle Stack Shuey 2-Term AVO & Rock-Physics Inversion: streams 2 or 3 co-registered angle stacks (Near, optional Mid, Far) in bounded memory to compute Intercept (I), Gradient (G), auto-calibrated background wet-trend Fluid Factor (FF = G - k_bg·I), Scaled Poisson (I+G), AVO Class I-IV volumes, and returns an inline I-vs-G Crossplot + Fluid Factor Section PNG.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "near_volume_id": { "type": "integer" },
                        "mid_volume_id": { "type": "integer" },
                        "far_volume_id": { "type": "integer" },
                        "theta_near_deg": { "type": "number" },
                        "theta_mid_deg": { "type": "number" },
                        "theta_far_deg": { "type": "number" },
                        "fluid_factor_sigma": { "type": "number" },
                        "synthesize_if_missing": { "type": "boolean", "description": "If true and no angle stacks exist, synthesize calibrated Near/Mid/Far Shuey angle stacks for testing" },
                        "name_prefix": { "type": "string" },
                        "activate": { "type": "boolean" },
                        "output_path": { "type": "string" }
                    }
                }
            }),
            json!({
                "name": "seistect_classify_terminations",
                "description": "3D Seismic-Stratigraphic Termination & Paraconformity Classifier: computes Onlap, Downlap, Erosional Truncation, and Toplap percentages per horizon from physical bedding-dip convergence, automatically promotes low-angle downlap/onlap paraconformities (such as clinoform downlap sequence boundaries) to unconformities/sequence boundaries, and returns an inline stacked Structural + Chronostratigraphic Wheeler Diagram PNG.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "min_downlap_pct": { "type": "number" },
                        "min_discordance_deg": { "type": "number" },
                        "promote_sequence_boundaries": { "type": "boolean" },
                        "emit_volume": { "type": "boolean" },
                        "slice_axis": { "type": "string", "enum": ["inline", "crossline"] },
                        "slice_index": { "type": "integer" },
                        "output_path": { "type": "string" }
                    }
                }
            }),
            json!({
                "name": "seistect_visual_critique",
                "description": "Automated Visual & Geometric Critique Suite (VLM-in-the-Loop Ready): audits horizons, faults, polygons, and geobodies for staircase roughness, localized cycle-jump spikes away from faults, orphan fault fragments, and unclosed polygons; renders an inline 2x2 Visual Critique Contact Sheet PNG (Inline hotspot, Crossline hotspot, 3D Clean, 3D Structural) and emits executable surgical fix proposals.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "volume_id": { "type": "integer" },
                        "output_path": { "type": "string" }
                    }
                }
            }),
            json!({
                "name": "seistect_manage_memory",
                "description": "Read or persist durable project-scoped geological memory (`agent/geology_memory.json`) that survives restarts and is auto-injected into every agent session (e.g., seismic polarity convention, verified stratigraphic markers, datum/velocity notes, or rejected false-positive anomalies).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "add", "remove", "clear"] },
                        "id": { "type": "integer", "description": "Memory entry id for `remove`" },
                        "category": { "type": "string", "enum": ["polarity", "stratigraphy", "structure", "well", "convention", "rejected", "note"] },
                        "fact": { "type": "string", "description": "Concise durable geological fact to remember" },
                        "confidence": { "type": "number", "description": "Optional confidence [0.0..1.0]" },
                        "source": { "type": "string", "enum": ["agent", "user"] }
                    },
                    "required": ["action"]
                }
            }),
        ]
    }

    /// Reusable expert geoscience MCP prompt templates exposed via `prompts/list`.
    pub fn prompt_definitions() -> Vec<Value> {
        vec![
            json!({
                "name": "full_seismic_interpretation",
                "description": "End-to-end disciplined seismic interpretation: signal audit -> bedding-separated faults -> unconformity-first continuous horizons with classified terminations -> falsification-gated closures/DHIs -> visual probe critique -> interactive 5-chapter GeologicalStory.",
                "arguments": [
                    { "name": "target_goal", "description": "Optional exploration/structural focus (e.g. 'structural traps & fault seal' or 'stratigraphic pinchouts')", "required": false }
                ]
            }),
            json!({
                "name": "qc_and_falsify_interpretation",
                "description": "Adversarial QC audit of existing faults, horizons, closures, and DHI claims: checks bedding cross-cut separation, illegal horizon crossings, unclassified gaps, cross-fault ties, and renders annotated visual probes to verify or archive weak claims.",
                "arguments": []
            }),
            json!({
                "name": "author_geological_story",
                "description": "Synthesize all oracle-verified workspace structures into a chronological 5-chapter GeologicalStory with navigable Story Beats, visual probe citations, and explicit alternative hypotheses.",
                "arguments": []
            }),
        ]
    }

    /// Render a named MCP prompt template for `prompts/get`.
    pub fn get_prompt(name: &str, args: Option<&Value>) -> Option<Value> {
        let goal = args
            .and_then(|a| a.get("target_goal"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("full structural and stratigraphic evaluation");
        let (desc, text) = match name {
            "full_seismic_interpretation" => (
                "Disciplined end-to-end seismic interpretation and geological story synthesis",
                format!(
                    "Perform a rigorous, evidence-gated full seismic interpretation focused on: {goal}.\n\n\
                     Follow these stages strictly without skipping verification:\n\
                     1. Call `seistect_list_workspace` and `seistect_run_spectrum_qc` to audit survey dimensions, Z domain (flag TimeMs velocity caveats!), dominant Hz, and λ/4 tuning thickness.\n\
                     2. Run `seistect_interpret_full_survey` to generate the oracle-gated foundation (bedding-separated 3D faults, unconformities, continuous horizons with classified terminations, cutoffs, fault-aware closures, falsification-gated salt/DHI candidates, and baseline story).\n\
                     3. Run `seistect_verify_framework` and render at least 2–3 annotated section/slice probes (`seistect_render_visual_probe` on key inline, crossline, and Z-slice intersections).\n\
                     4. Critically inspect the probes and oracle diagnostics:\n\
                        - Archive/delete any fault that looks parallel to bedding or noise.\n\
                        - Verify every horizon stays continuous across conformable intervals and stops ONLY at real faults, unconformities, pinchouts, or survey edges.\n\
                        - Challenge any Salt Diapir or Gas DHI claim against alternative lithologies (coal, chalk, carbonate, tuning).\n\
                        - Promote ONLY verified structures to `Confirmed` via `seistect_manage_structures` with grounded `evidence_artifact_path` and `evidence_passed: true`.\n\
                     5. Refine the chronological 5-chapter `GeologicalStory` via `seistect_manage_story` with navigable Story Beats pointing to exact `[il, xl, z]` locations, spotlight the most important finding with `seistect_highlight_structures`, and report a concise geological summary."
                ),
            ),
            "qc_and_falsify_interpretation" => (
                "Adversarial structural and stratigraphic QC audit",
                "Audit the active SeisTect interpretation adversarially:\n\
                 1. Run `seistect_verify_framework` and `seistect_list_workspace`.\n\
                 2. Inspect annotated visual probes (`seistect_render_visual_probe`) across every major fault and horizon intersection.\n\
                 3. Flag and fix: (a) surfaces marked as faults or faults tracked as horizons, (b) horizons crossing unconformities or leaking across faults, (c) unconfirmed salt/DHI claims lacking structural conformance or polarity support.\n\
                 4. Archive weak/contradicted structures via `seistect_manage_structures` and update Chapter 5 (Uncertainties) of the `GeologicalStory` via `seistect_manage_story`.".into(),
            ),
            "author_geological_story" => (
                "Author evidence-grounded 5-chapter GeologicalStory with navigable Story Beats",
                "Synthesize the verified SeisTect workspace into a cohesive, chronological 5-chapter `GeologicalStory` via `seistect_manage_story`:\n\
                 - Chapter 1 (`ch_data_audit`): Data quality, dominant Hz, tuning thickness, and Time/Depth velocity caveats.\n\
                 - Chapter 2 (`ch_structure`): Fault families, strike/dip, throw kinematics, and tectonic style.\n\
                 - Chapter 3 (`ch_stratigraphy`): Unconformities, hiatuses, continuous horizons, and classified terminations (fault cutoffs, truncations, onlaps, pinchouts).\n\
                 - Chapter 4 (`ch_traps_fluids`): Fault-bounded / 4-way closures, seal risks, and falsification-checked fluid vs lithologic anomalies.\n\
                 - Chapter 5 (`ch_uncertainties`): Oracle audit score, alternative hypotheses, and recommended next technical steps.\n\
                 Attach real `[il, xl, z]` `beat_focus_grid`, `beat_linked_structures`, `beat_probe_path`, and `beat_alternatives` to every key beat.".into(),
            ),
            _ => return None,
        };
        Some(json!({
            "description": desc,
            "messages": [{
                "role": "user",
                "content": { "type": "text", "text": text }
            }]
        }))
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

        // 8. Exercise new full-control tools: compute_attribute, manage_horizon, add_fault_stick, add_point_pick, build_horizon_rgt, verify_rgt
        let attr_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"seistect_compute_attribute","arguments":{"operator":"gsd","freq_hz":28.0,"cycles":3.0,"output_name":"Test_GSD_28Hz","activate":false}}}"#,
            )
            .unwrap();
        assert!(attr_resp.contains("Test_GSD_28Hz"));

        let h_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"seistect_manage_horizon","arguments":{"action":"smooth_fill","horizon_name":"Reservoir Top (MPE)","smooth_passes":2,"fill_gaps":true}}}"#,
            )
            .unwrap();
        assert!(h_resp.contains("smooth_fill"));

        let flt_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"seistect_add_fault_stick","arguments":{"fault_name":"MCP-Fault","points":[[10,8,10],[10,12,30]]}}}"#,
            )
            .unwrap();
        assert!(flt_resp.contains("MCP-Fault"));

        let pt_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":16,"method":"tools/call","params":{"name":"seistect_add_point_pick","arguments":{"pointset_name":"MCP-Targets","il":12,"xl":12,"z":20,"label":"Drill-1"}}}"#,
            )
            .unwrap();
        assert!(pt_resp.contains("Drill-1"));

        let rgt_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":17,"method":"tools/call","params":{"name":"seistect_build_horizon_rgt","arguments":{"horizon_name":"Reservoir Top (MPE)"}}}"#,
            )
            .unwrap();
        assert!(rgt_resp.contains("rgt_volume_id"));

        let ver_rgt = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":18,"method":"tools/call","params":{"name":"seistect_verify_rgt","arguments":{}}}"#,
            )
            .unwrap();
        assert!(ver_rgt.contains("monotonicity_violation_pct"));

        // 8b. Exercise Polygon delineation, polygon ROI stats, and Grid Surface Interpretation via MCP
        let poly_resp = srv
            .handle_line(
                r##"{"jsonrpc":"2.0","id":19,"method":"tools/call","params":{"name":"seistect_manage_polygon","arguments":{"action":"create","name":"Salt-Pod","category":"Salt","color":"#38bdf8","closed":true,"filled":true,"vertices":[[4,4,18],[18,4,18],[18,18,18],[4,18,18]]}}}"##,
            )
            .unwrap();
        assert!(poly_resp.contains("Salt-Pod"));
        assert!(poly_resp.contains("area_km2"));

        let poly_stats = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{"name":"seistect_stats_polygon","arguments":{"name":"Salt-Pod","z_min":12,"z_max":24}}}"#,
            )
            .unwrap();
        assert!(poly_stats.contains("trace_count"));

        let grid_snap = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"seistect_interpret_grid","arguments":{"horizon_name":"Grid-Top","mode":"snap_window","il_min":4,"il_max":20,"xl_min":4,"xl_max":20,"z_min":12,"z_max":26,"il_step":4,"xl_step":4,"event":"peak"}}}"#,
            )
            .unwrap();
        assert!(grid_snap.contains("Grid-Top"));
        assert!(grid_snap.contains("picked_in_grid"));

        let grid_interp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"seistect_interpret_grid","arguments":{"horizon_name":"Grid-Top","mode":"interpolate","il_min":4,"il_max":20,"xl_min":4,"xl_max":20,"z_min":12,"z_max":26,"polygon_name":"Salt-Pod","snap_after_interpolate":true,"smooth_passes":1}}}"#,
            )
            .unwrap();
        assert!(grid_interp.contains("Salt-Pod"));
        assert!(grid_interp.contains("coverage_pct"));

        // 8c. Exercise unified GeologicalStructures, Spotlight Highlighting, Multi-Attribute Structure Scan, Quantitative Seismic Query & Undo!
        let st_resp = srv
            .handle_line(
                r##"{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"seistect_manage_structures","arguments":{"action":"create","name":"Salt Diapir Alpha","kind":"Salt Diapir","polygon_name":"Salt-Pod","summary":"Chaotic salt core","conclusion":"Pierces reservoir & traps flanking gas","roi_min":[4,4,12],"roi_max":[18,18,28]}}}"##,
            )
            .unwrap();
        assert!(st_resp.contains("Salt Diapir Alpha"));

        let hl_resp = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":24,"method":"tools/call","params":{"name":"seistect_highlight_structures","arguments":{"category":"Salt Diapir","show_labels":true}}}"#,
            )
            .unwrap();
        assert!(hl_resp.contains("Salt Diapir Alpha"));
        assert!(hl_resp.contains("spotlight_active"));

        let scan_st = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":25,"method":"tools/call","params":{"name":"seistect_seismic_structure_scan","arguments":{"structure_kind":"Gas Show","mode":"bright_spot","sigma":1.8,"min_voxels":4,"max_bodies":3,"polygon_name":"Salt-Pod"}}}"#,
            )
            .unwrap();
        assert!(scan_st.contains("extracted_count"));

        let q_trc = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":26,"method":"tools/call","params":{"name":"seistect_query_seismic","arguments":{"mode":"trace","il_idx":12,"xl_idx":12,"z_min":8,"z_max":32}}}"#,
            )
            .unwrap();
        assert!(q_trc.contains("trace"));
        assert!(q_trc.contains("samples"));

        let undo_r = srv
            .handle_line(
                r#"{"jsonrpc":"2.0","id":27,"method":"tools/call","params":{"name":"seistect_undo_turn","arguments":{"action":"undo"}}}"#,
            )
            .unwrap();
        assert!(undo_r.contains("undo_depth"));

        // 9. Verify provenance log captured all autonomous steps
        assert!(srv.headless_kernel().unwrap().provenance.len() >= 20);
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
                            polygons: &mut g.polygons,
                            wells: &mut g.wells,
                            geobodies: &mut g.geobodies,
                            hypotheses: &mut g.hypotheses,
                            structures: &mut g.structures,
                            synthesis: &mut g.synthesis,
                            highlight: &mut g.highlight,
                            undo: &mut g.undo,
                            provenance: &mut g.provenance,
                            geology_memory: &mut g.geology_memory,
                            scenarios: &mut g.scenarios,
                            saved_mojo_kernels: &mut g.saved_mojo_kernels,
                            next_seq: &mut seq,
                            catalog: g.catalog.as_ref(),
                            output_storage: g.output_storage.clone(),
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

        // Now verify 4-tier safety classification (UiNavigation is safe in Ask/RO mode!)
        assert!(!AgentCommand::ListWorkspace.is_mutating());
        assert!(!AgentCommand::GetLiveUiState.is_mutating());
        assert!(AgentCommand::RunDiscoveryScan.is_mutating());
        assert!(!AgentCommand::OpenVizWindow {
            kind: "crossplot".into(),
            tile_2up: Some(true),
            axis: None,
            map_mode: None,
            horizon_name: None,
            shaded_relief: None,
            sun_azimuth_deg: None,
            banded_contours: None,
            map_colormap: None,
            contour_style: None,
            show_graticule: None,
            show_closures: None,
        }
        .is_mutating());
        assert_eq!(
            AgentCommand::OpenVizWindow {
                kind: "crossplot".into(),
                tile_2up: Some(true),
                axis: None,
                map_mode: None,
                horizon_name: None,
                shaded_relief: None,
                sun_azimuth_deg: None,
                banded_contours: None,
                map_colormap: None,
                contour_style: None,
                show_graticule: None,
                show_closures: None,
            }
            .safety_tier(),
            crate::kernel::SafetyTier::UiNavigation
        );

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

    #[test]
    fn mcp_fault_aware_gridding_and_cutoffs_workflow() {
        let mut mcp = McpServer::new(WorkspaceKernel::new_synthetic(
            &seis_io::SyntheticConfig::default(),
        ));
        // 1. Pick 3 sticks out-of-order to test strike-ordered fault meshing via MCP
        for (id, il) in [(1, 8.0), (2, 56.0), (3, 32.0)] {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": {
                    "name": "seistect_add_fault_stick",
                    "arguments": {
                        "fault_name": "MCP-Fault-A",
                        "points": [[il, 28.0, 20.0], [il, 32.0, 60.0], [il, 36.0, 100.0]]
                    }
                }
            });
            let resp = mcp.handle_line(&req.to_string()).unwrap();
            assert!(resp.contains("\"isError\":false"), "stick {id} failed: {resp}");
        }

        // 2. Track a horizon (fault-constrained!)
        let track_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "seistect_track_horizon",
                "arguments": {
                    "name": "MCP-TopSand",
                    "seed_il": 24,
                    "seed_xl": 16,
                    "seed_z": 48.0,
                    "min_correlation": 0.65
                }
            }
        });
        let r_track = mcp.handle_line(&track_req.to_string()).unwrap();
        assert!(r_track.contains("\"isError\":false"), "track failed: {r_track}");

        // 3. Grid with Minimum Curvature + Only Holes + continuous fault barriers
        let grid_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "seistect_grid_horizon",
                "arguments": {
                    "horizon_name": "MCP-TopSand",
                    "algorithm": "minimum_curvature",
                    "scope": "only_holes",
                    "max_hole_size": 1200,
                    "respect_faults": true,
                    "create_copy": true
                }
            }
        });
        let r_grid = mcp.handle_line(&grid_req.to_string()).unwrap();
        assert!(r_grid.contains("\"isError\":false"), "grid failed: {r_grid}");
        assert!(r_grid.contains("minimum_curvature"), "missing algorithm: {r_grid}");
        assert!(r_grid.contains("active_fault_barriers"), "missing barrier metrics: {r_grid}");

        // 4. Compute quantitative 3D Fault-Horizon Cutoffs & materialize Fault Heave Polygons
        let cut_req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "seistect_fault_horizon_cutoffs",
                "arguments": {
                    "horizon_name": "MCP-TopSand (Gridded)",
                    "save_heave_polygons": true
                }
            }
        });
        let r_cut = mcp.handle_line(&cut_req.to_string()).unwrap();
        assert!(r_cut.contains("\"isError\":false"), "cutoffs failed: {r_cut}");
        assert!(r_cut.contains("MCP-Fault-A"), "missing fault cutoff: {r_cut}");
        assert!(r_cut.contains("Fault Heave:"), "missing saved heave polygon: {r_cut}");
    }

    #[test]
    fn mcp_universal_operator_discovery_and_execution() {
        let kernel = WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 48,
            ..Default::default()
        });
        let mut mcp = McpServer::new(kernel);

        // 1. Discover all registered operators + parameter schemas via seistect_list_operators
        let list_req = json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "seistect_list_operators",
                "arguments": {}
            }
        });
        let r_list = mcp.handle_line(&list_req.to_string()).unwrap();
        assert!(r_list.contains("\"isError\":false"), "list_ops failed: {r_list}");
        assert!(r_list.contains("seis.attrib.gst_dip_set"));
        assert!(r_list.contains("seis.surface.fault_smooth"));
        assert!(r_list.contains("seis.interp.grid_horizon"));
        assert!(r_list.contains("seis.attrib.eigen_coherence_c3"));
        assert!(r_list.contains("seis.ml.seismic_facies"));
        assert!(r_list.contains("seis.rgt.multi_horizon_rgt"));
        let list_rpc: Value = serde_json::from_str(&r_list).expect("valid jsonrpc");
        let list_text = list_rpc["result"]["content"][0]["text"]
            .as_str()
            .expect("mcp text payload");
        let list_payload: Value = serde_json::from_str(list_text).expect("valid operators json");
        let ops_arr = list_payload["operators"].as_array().expect("operators array");
        assert!(ops_arr.len() >= 66, "expected >=66 MCP operators, got {}", ops_arr.len());
        assert!(
            ops_arr.iter().all(|o| {
                o["doc"]["formula"].as_str().is_some_and(|s| !s.is_empty())
                    && o["doc"]["references"]
                        .as_array()
                        .is_some_and(|r| !r.is_empty())
            }),
            "every MCP operator must expose non-empty doc.formula and doc.references"
        );

        // 2. Run a 3D attribute operator via universal seistect_run_operator
        let run_rms = json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "seistect_run_operator",
                "arguments": {
                    "operator_id": "seis.attrib.rms_energy",
                    "params": { "half_window": 4 },
                    "output_name": "MCP_Universal_RMS",
                    "activate": true
                }
            }
        });
        let r_rms = mcp.handle_line(&run_rms.to_string()).unwrap();
        assert!(r_rms.contains("\"isError\":false"), "run_operator rms failed: {r_rms}");
        assert!(r_rms.contains("MCP_Universal_RMS"), "missing output name: {r_rms}");

        // 3. Run a 2D surface kernel via universal seistect_run_operator
        let run_smooth = json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "seistect_run_operator",
                "arguments": {
                    "operator_id": "seis.surface.fault_smooth",
                    "inputs": { "horizon": "Reservoir Top (MPE)" },
                    "params": { "passes": 2, "strength": 0.5 }
                }
            }
        });
        let r_smooth = mcp.handle_line(&run_smooth.to_string()).unwrap();
        assert!(r_smooth.contains("\"isError\":false"), "run_operator smooth failed: {r_smooth}");
        assert!(r_smooth.contains("Reservoir Top (MPE)"), "missing horizon in report: {r_smooth}");
    }

    #[test]
    fn phase3_annotated_probes_evidence_gate_story_and_report_parity() {
        let kernel = WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 48,
            ..Default::default()
        });
        let mut mcp = McpServer::new(kernel);
        let tmp = std::env::temp_dir().join(format!("seistect_p3_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let call = |mcp: &mut McpServer, id: u64, name: &str, args: Value| -> Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            });
            let resp = mcp.handle_line(&req.to_string()).expect("mcp response");
            let rpc: Value = serde_json::from_str(&resp).expect("valid rpc");
            assert_eq!(rpc["result"]["isError"].as_bool(), Some(false), "tool {name} errored: {resp}");
            let txt = rpc["result"]["content"][0]["text"].as_str().expect("text");
            serde_json::from_str(txt).expect("valid json payload")
        };

        // 1. Run oracle-gated full survey interpretation -> produces horizons + GeologicalStory
        let full = call(&mut mcp, 1, "seistect_interpret_full_survey", json!({}));
        assert!(full["horizon_count"].as_u64().unwrap_or(0) >= 1, "full: {full}");
        assert!(full["synthesis"]["story"]["chapters"].as_array().is_some_and(|c| c.len() >= 5));

        // 2. Render annotated visual probe PNG (includes faults, horizons, labels & axes)
        let probe_path = tmp.join("annotated_il.png");
        let probe = call(
            &mut mcp,
            2,
            "seistect_render_visual_probe",
            json!({
                "kind": "inline",
                "index": 12,
                "output_path": probe_path.to_string_lossy()
            }),
        );
        assert!(probe_path.exists(), "probe PNG missing");
        assert!(probe["width_px"].as_u64().unwrap_or(0) >= 320);

        // 3. Anti-hallucination Evidence Gate: trying to confirm an unverified structure with
        //    a non-existent geometry ref MUST be blocked (kept Proposed) with warnings!
        let blocked = call(
            &mut mcp,
            3,
            "seistect_manage_structures",
            json!({
                "action": "create",
                "name": "Speculative Salt Claim",
                "kind": "Salt Diapir",
                "status": "confirmed",
                "fault_name": "NonExistentFault_999",
                "summary": "Unverified claim"
            }),
        );
        assert_eq!(blocked["evidence_gate_blocked"].as_bool(), Some(true), "blocked: {blocked}");
        assert_eq!(blocked["structure"]["status"].as_str(), Some("Proposed"));
        assert!(!blocked["verification_warnings"].as_array().unwrap().is_empty());

        // 4. Attaching grounded visual probe + passing oracle check allows promotion to Confirmed!
        let confirmed = call(
            &mut mcp,
            4,
            "seistect_manage_structures",
            json!({
                "action": "update",
                "name": "Speculative Salt Claim",
                "status": "confirmed",
                "evidence_summary": "Verified visually on annotated inline probe",
                "evidence_artifact_path": probe_path.to_string_lossy(),
                "evidence_passed": true,
                "evidence_source": "visual_probe"
            }),
        );
        assert_eq!(confirmed["evidence_gate_blocked"].as_bool(), Some(false));
        assert_eq!(confirmed["structure"]["status"].as_str(), Some("Confirmed"));

        // 5. Verify Framework Oracle tool + ManageStory tool
        let fw = call(&mut mcp, 5, "seistect_verify_framework", json!({}));
        assert!(fw["framework_score"].is_number(), "fw: {fw}");

        let story_upd = call(
            &mut mcp,
            6,
            "seistect_manage_story",
            json!({
                "action": "upsert_beat",
                "chapter_id": "ch_stratigraphy",
                "beat_id": "beat_agent_qc",
                "beat_title": "Agent Visual QC Check",
                "beat_claim": "Continuous conformable reflectors confirmed on IL 12 probe.",
                "beat_confidence": 0.90,
                "beat_oracle_verified": true,
                "beat_focus_grid": [12, 12, 24],
                "beat_slice_axis": "inline",
                "beat_probe_path": probe_path.to_string_lossy(),
                "beat_alternatives": ["Check crossline ties for subtle sub-seismic faults."]
            }),
        );
        assert!(story_upd["story"]["chapters"].as_array().unwrap().len() >= 5);

        // 6. Export headless report -> must auto-render 3 annotated PNGs & write full parity MD + HTML!
        let rep_dir = tmp.join("report");
        let rep = call(
            &mut mcp,
            7,
            "seistect_export_report",
            json!({ "output_dir": rep_dir.to_string_lossy(), "title": "Phase 3 Story Report" }),
        );
        assert_eq!(rep["image_count"].as_u64(), Some(3), "rep: {rep}");
        let md_txt = std::fs::read_to_string(rep["markdown_path"].as_str().unwrap()).unwrap();
        let html_txt = std::fs::read_to_string(rep["html_path"].as_str().unwrap()).unwrap();
        assert!(md_txt.contains("Geological Story"));
        assert!(md_txt.contains("Agent Visual QC Check"));
        assert!(md_txt.contains("Confirmed Structures"));
        assert!(html_txt.contains("Geological Story"));
        assert!(html_txt.contains("Agent Visual QC Check"));
        assert!(html_txt.contains("Subsurface Inventory"));
        assert!(html_txt.contains("Key Uncertainties"));
        assert!(html_txt.contains("data:image/png;base64,"));

        // 7. Phase 4 MCP protocol check: initialize.instructions, prompts/list, prompts/get, story resource
        let init_s = mcp
            .handle_line(r#"{"jsonrpc":"2.0","id":8,"method":"initialize","params":{}}"#)
            .unwrap();
        let init_v: Value = serde_json::from_str(&init_s).unwrap();
        assert!(
            init_v["result"]["instructions"]
                .as_str()
                .is_some_and(|s| s.contains("Evidence Gate")),
            "initialize must advertise geophysical playbook instructions"
        );
        let plist_s = mcp
            .handle_line(r#"{"jsonrpc":"2.0","id":9,"method":"prompts/list","params":{}}"#)
            .unwrap();
        let plist_v: Value = serde_json::from_str(&plist_s).unwrap();
        assert_eq!(plist_v["result"]["prompts"].as_array().unwrap().len(), 3);
        let pget_s = mcp
            .handle_line(r#"{"jsonrpc":"2.0","id":10,"method":"prompts/get","params":{"name":"full_seismic_interpretation","arguments":{"target_goal":"stratigraphic pinchouts"}}}"#)
            .unwrap();
        assert!(pget_s.contains("stratigraphic pinchouts"));
        let rstory_s = mcp
            .handle_line(r#"{"jsonrpc":"2.0","id":11,"method":"resources/read","params":{"uri":"seistect://workspace/story"}}"#)
            .unwrap();
        assert!(rstory_s.contains("Agent Visual QC Check"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore = "reads real local F3 (49 MB) and Poseidon (6.1 GB) seismic volumes"]
    fn phase5_real_f3_and_poseidon_end_to_end_validation() {
        use seis_io::{BrickedVolume, SegyHeaderMapping, VolumeStore, import_segy_to_bricked};
        use std::path::{Path, PathBuf};

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let scratch = std::env::temp_dir().join("seistect_phase5");
        std::fs::create_dir_all(&scratch).unwrap();

        let run_case = |label: &str, store: Arc<dyn VolumeStore>, out_dir: &Path| {
            let survey = store.survey().clone();
            println!(
                "\n================ PHASE 5 VALIDATION: {label} ({}x{}x{}, domain={:?}) ================",
                survey.n_il(),
                survey.n_xl(),
                survey.n_z(),
                survey.z_domain
            );
            let kernel = WorkspaceKernel::from_blank_volume(label, ".sbrk mmap", store);
            let mut mcp = McpServer::new(kernel);

            let call = |mcp: &mut McpServer, id: u64, name: &str, args: Value| -> Value {
                let req = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "tools/call",
                    "params": { "name": name, "arguments": args }
                });
                let resp = mcp.handle_line(&req.to_string()).expect("mcp response");
                let rpc: Value = serde_json::from_str(&resp).expect("valid rpc");
                assert_eq!(
                    rpc["result"]["isError"].as_bool(),
                    Some(false),
                    "{label} tool {name} errored: {resp}"
                );
                let txt = rpc["result"]["content"][0]["text"].as_str().expect("text");
                serde_json::from_str(txt).expect("valid json")
            };

            let t0 = std::time::Instant::now();
            let full = call(&mut mcp, 1, "seistect_interpret_full_survey", json!({}));
            println!(
                "[{label}] Full survey finished in {:.2}s | strides={:?} | Q={:.1} ({} passes) | dom_hz={:.1} | faults={} (rejected={}) | horizons={} (unconf={}) | channels={} (margin_polys={}) | vols_saved={} | cutoffs={} | closures={} | salt={} | gas_dhi={} | healed_dropouts={}",
                t0.elapsed().as_secs_f64(),
                full["recon_strides"],
                full["composite_score_q"].as_f64().unwrap_or(0.0),
                full["passes_executed"],
                full["dominant_hz"].as_f64().unwrap_or(0.0),
                full["fault_count"],
                full["rejected_fault_candidates"],
                full["horizon_count"],
                full["unconformity_count"],
                full["channel_count"],
                full["channel_margin_polygons"],
                full["attributes_saved_count"],
                full["cutoff_count"],
                full["closure_count"],
                full["salt_count"],
                full["gas_dhi_count"],
                full["healed_dropout_cells"]
            );
            println!("[{label}] Rejected faults: {}", full["rejected_fault_diagnostics"]);
            println!("[{label}] Self-tune history: {}", full["self_tune_history"]);
            println!("[{label}] Footprint audit: {}", full["footprint_audit"]);
            println!("[{label}] Unfaulting oracle: {}", full["unfaulting_oracle"]);
            println!("[{label}] RGT oracle: {}", full["rgt_oracle"]);
            println!("[{label}] Terminations: {}", full["terminations"]);
            println!("[{label}] Framework Oracle: {}", full["framework_oracle"]);
            println!("[{label}] Synthesis: {}", full["synthesis"]["summary"]);
            println!("[{label}] Structural Style: {}", full["synthesis"]["structural_style"]);
            println!("[{label}] Fluids/DHI: {}", full["synthesis"]["fluid_and_dhi_notes"]);

            // Verify standalone Framework Oracle + print per-fault & per-horizon reports
            let fw = call(&mut mcp, 2, "seistect_verify_framework", json!({}));
            println!(
                "[{label}] Standalone Framework Oracle: score={:.2}, passed={}, faults={}/{}, horizons={}/{}",
                fw["framework_score"].as_f64().unwrap_or(0.0),
                fw["passed"],
                fw["faults_passed"],
                fw["faults_total"],
                fw["horizons_passed"],
                fw["horizons_total"]
            );
            if let Some(fr) = fw["fault_reports"].as_array() {
                for r in fr {
                    println!(
                        "  Fault '{}': dip={:.1}°, strike={:.0}°, cross_bed={:.1}° (min_side={:.1}°), planarity={:.2}, across_r={:.2} vs along_r={:.2}, est_throw={:.1}, passed={}",
                        r["fault_name"].as_str().unwrap_or("?"),
                        r["fault_dip_deg"].as_f64().unwrap_or(0.0),
                        r["fault_strike_deg"].as_f64().unwrap_or(0.0),
                        r["bedding_cross_angle_deg"].as_f64().unwrap_or(0.0),
                        r["min_side_bedding_angle_deg"].as_f64().unwrap_or(0.0),
                        r["thickness_to_width_ratio"].as_f64().unwrap_or(0.0),
                        r["across_fault_corr"].as_f64().unwrap_or(0.0),
                        r["along_block_corr"].as_f64().unwrap_or(0.0),
                        r["estimated_throw_samples"].as_f64().unwrap_or(0.0),
                        r["passed"]
                    );
                }
            }
            if let Some(hr) = fw["horizon_reports"].as_array() {
                for r in hr {
                    println!(
                        "  Horizon '{}' [{}]: cov={:.1}%, mean_r={:.2}, p95_dz={:.1}, crossings={}, passed={}, terms={}",
                        r["horizon_name"].as_str().unwrap_or("?"),
                        r["surface_kind"].as_str().unwrap_or("?"),
                        r["coverage_pct"].as_f64().unwrap_or(0.0),
                        r["mean_neighbor_corr"].as_f64().unwrap_or(0.0),
                        r["p95_step_dz_samples"].as_f64().unwrap_or(0.0),
                        r["stratigraphic_crossings"].as_array().map(|a| a.len()).unwrap_or(0),
                        r["passed"],
                        r["termination_summary"]
                    );
                }
            }

            // Export report with 3 auto-rendered annotated visual probes!
            let rep = call(
                &mut mcp,
                3,
                "seistect_export_report",
                json!({
                    "output_dir": out_dir.to_string_lossy(),
                    "title": format!("Phase 5 Real-Volume Validation — {label}")
                }),
            );
            println!(
                "[{label}] Report exported: {} ({} probe PNGs)",
                rep["html_path"].as_str().unwrap_or("?"),
                rep["image_count"]
            );

            assert!(
                full["horizon_count"].as_u64().unwrap_or(0) >= 2,
                "{label}: expected >= 2 auto-interpreted horizons"
            );
            assert_eq!(rep["image_count"].as_u64(), Some(3));
        };

        // 1. Real Netherlands Offshore F3 Block (49 MB .sbrk)
        let f3_path = root.join("data/f3/f3_netherlands_3d.sbrk");
        assert!(f3_path.exists(), "F3 volume missing at {}", f3_path.display());
        let f3_vol = Arc::new(BrickedVolume::open(&f3_path).expect("open F3 .sbrk"));
        run_case("F3 Netherlands 3D", f3_vol, &scratch.join("f3_report"));

        // 2. Real 6.1 GB Poseidon 3D (stream-import to cached .sbrk once, then run out-of-core recon!)
        let pos_segy = root.join("segy_data/poseidon_3d/poseidon_full_stack_agc_1024x1024.segy");
        if pos_segy.exists() && std::env::var("SEISTECT_F3_ONLY").is_err() {
            let pos_sbrk = scratch.join("poseidon_cached.sbrk");
            if !pos_sbrk.exists() {
                println!("Streaming 6.1 GB Poseidon SEG-Y -> {} ...", pos_sbrk.display());
                let t_imp = std::time::Instant::now();
                let res = import_segy_to_bricked(
                    &pos_segy,
                    &pos_sbrk,
                    SegyHeaderMapping::default(),
                    64,
                )
                .expect("import Poseidon SEG-Y");
                let ps = res.volume.survey();
                println!(
                    "Poseidon SEG-Y imported in {:.1}s ({}x{}x{})",
                    t_imp.elapsed().as_secs_f64(),
                    ps.n_il(),
                    ps.n_xl(),
                    ps.n_z()
                );
            }
            let pos_vol = Arc::new(BrickedVolume::open(&pos_sbrk).expect("open Poseidon .sbrk"));
            run_case("Poseidon 3D (6.1 GB)", pos_vol, &scratch.join("poseidon_report"));
        }
    }

    #[test]
    fn mcp_manage_memory_add_list_remove_clear_roundtrip() {
        let mut mcp = McpServer::new(WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 32,
            ..Default::default()
        }));
        let call = |mcp: &mut McpServer, id: u64, name: &str, args: Value| -> Value {
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            });
            let line = mcp.handle_line(&req.to_string()).expect("mcp response");
            let resp: Value = serde_json::from_str(&line).expect("valid rpc");
            assert_eq!(resp["result"]["isError"], json!(false), "tool {name}: {resp}");
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
        };

        let added = call(
            &mut mcp,
            1,
            "seistect_manage_memory",
            json!({
                "action": "add",
                "category": "polarity",
                "fact": "SEG reverse polarity: hard chalk top is a trough",
                "confidence": 0.95,
                "source": "user"
            }),
        );
        let eid = added["entry"]["id"].as_u64().expect("entry id");
        assert_eq!(added["total_entries"].as_u64(), Some(1));

        let listed = call(&mut mcp, 2, "seistect_manage_memory", json!({ "action": "list" }));
        assert_eq!(listed["count"].as_u64(), Some(1));
        assert!(
            listed["prompt_summary"]
                .as_str()
                .unwrap_or("")
                .contains("SEG reverse polarity")
        );

        let removed = call(
            &mut mcp,
            3,
            "seistect_manage_memory",
            json!({ "action": "remove", "id": eid }),
        );
        assert_eq!(removed["removed"].as_bool(), Some(true));
        assert_eq!(removed["total_entries"].as_u64(), Some(0));
    }
}
