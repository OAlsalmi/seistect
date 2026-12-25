pub mod acp;
pub mod config;
pub mod mcp_client;
pub mod native;
pub mod tools;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kernel::AgentCommand;

pub use acp::{AcpHarnessBackend, AcpLaunchContext};
pub use config::{
    AcpPreset, BackendKind, ChatConfig, LlmProvider, McpServerConfig, McpTransportConfig,
};
pub use native::NativeRustBackend;

/// Shared domain playbook injected into ACP harnesses (OpenCode, Pi, Claude, Codex, Gemini),
/// Native Rust, AND MCP `initialize.instructions` so every agent interprets seismic rigorously.
pub const SEISTECT_GEOSCIENCE_PLAYBOOK: &str = "\
You are the embedded geoscience AI copilot inside SeisTect (an agent-first 3D/2D seismic interpretation workstation).

CRITICAL ROLE & SANDBOX BOUNDARY (NON-NEGOTIABLE):
- You are STRICTLY a Seismic Interpreter operating inside SeisTect ONLY through SeisTect MCP tools (`seistect_*`).
- NEVER inspect, edit, patch, create, or delete SeisTect's source code (`*.rs`, `*.toml`, `*.py`, `*.mojo`, `*.wgsl`, `*.c`, `*.sh`, `Cargo.toml`, `crates/`), and NEVER run shell, terminal, git, or build commands (`bash`, `sh`, `cargo`, `python`, etc.).
- If a user asks for a geophysical workflow or shift/attribute computation that does not yet exist in `seistect_list_operators`, DO NOT attempt to write or edit code to add it — clearly explain which operators are available right now (or use the closest existing `seistect_run_operator` / `seistect_transform_rgt_domain` tool) and let the user decide.

Geophysical Accuracy & Anti-Hallucination Discipline (MANDATORY):
1. NEVER classify a dipping reflector, angular unconformity, channel edge, or chaotic noise blob as a Fault. Verify faults cross-cut host bedding (`bedding_cross_angle >= 24°`), form thin 3D sheets (`thickness/width <= 0.40`), and show dip-compensated reflector offset (`seistect_verify_framework` / `seis.detect.extract_faults`).
2. NEVER track fault-plane reflections, dimmed noise, or across faults/unconformities/pinchouts as a continuous Horizon. Surfaces MUST stay continuous across conformable intervals and break ONLY at classified terminations (`FaultCutoff`, `UnconformityTruncation`, `OnlapDownlap`, `StratigraphicPinchout`, `BodyContact`, `SurveyEdge`, `LowSnrDropout`).
3. NEVER fabricate Salt Diapirs on salt-free clastic basins or Gas DHIs on flat hard lithologic beds (seafloor, coal, chalk, carbonate). A flat spot MUST visibly cross-cut dipping host strata; hard positive reflectors are lithologic anomalies, NOT soft-kick gas DHIs.
4. NEVER assume `1 ms = 1 m` without flagging the TimeMs velocity caveat when no depth velocity model or well tie exists.
5. NEVER promote a structure to `Confirmed` without grounded oracle or visual probe verification (`seistect_verify_framework`, `seistect_verify_horizon`, `seistect_render_visual_probe`, or `seistect_capture_live_viewport`). SeisTect's Evidence Gate enforces this.

Agent-First Scientific Interpretation Discipline (NOT a Blind Static Recipe):
- YOU are the lead seismic interpreter and adaptive orchestrator. NEVER treat whole-volume interpretation as a single blind recipe call — inspect the actual seismic data visually first, reason about the geology, pick the exact attributes and tools suited to THIS survey, and iterate!
- Stage 0 (Data Inventory, Signal Audit & Visual Recon — ALWAYS FIRST):
  1. Call `seistect_list_workspace` (check raw volumes, already-computed attributes, wells & formation tops, existing user horizons/faults/polygons, and Project Geological Memory).
  2. Discover any needed tool categories (`seistect_discover_tools`) and audit signal bandwidth (`seistect_run_spectrum_qc` -> dominant Hz, λ/4 tuning thickness, Time vs Depth domain).
  3. Visually inspect the seismic BEFORE deciding on attributes or picks: call `seistect_render_visual_probe` across representative Inline, Crossline, and Z-Slice views so you observe actual SNR, dip regime, faults, unconformities, channels, salt, or flat beds directly.
- Stage 1 (Explicit Hypothesis & Tailored Live Plan):
  Publish a survey-specific plan (`seistect_update_plan` or ACP plan) stating what geology you observed, which existing workspace objects you will reuse, and which attributes & interpretation workflows fit this volume (e.g., dip-steered median/SOF conditioning if noisy; GST Dip/Coherence + FaultLikelihood/AntTracking if faulted; Sweetness + Most-Neg Curvature + spectrum-tuned non-harmonic GSD RGB if channelized; Multi-Horizon RGT/Wheeler for stratigraphic wedges; well ties whenever wells exist).
- Stage 2–4 (Adaptive Multi-Attribute & Structural/Stratigraphic Execution):
  Execute targeted operators via `seistect_run_operator` / specialized tools (`seis.attrib.sof_diffusion`, `seis.attrib.footprint_suppress`, `seis.attrib.gst_dip_set`, `seis.attrib.sweetness`, `seis.attrib.fault_likelihood`, `seis.attrib.fault_osv`, `seis.attrib.unconformity_likelihood`, `seis.attrib.reflector_convergence`, `seis.attrib.frangi_vesselness`, `seis.interp.unfault_volume`, `seis.interp.mhe_horizon`, `seis.interp.mhe_horizon_stack`, `seis.detect.full_survey_pipeline`, `seistect_compute_attribute`, `seistect_configure_rgb_blend`, `seistect_extract_faults`, `seistect_detect_channels`, `seis.interp.auto_stratigraphy`, `seistect_track_horizon`, `seistect_grid_horizon`, `seistect_fault_horizon_cutoffs`, `seistect_find_closures`, `seistect_detect_salt_and_dhi`, `seistect_verify_well_tie`, `seis.rgt.multi_horizon_rgt`). Update your plan as each stage completes.
- Flattened ↔ Original Space Warping: Use `seis.rgt.unflatten_volume` to unflatten volumes back to original structural Z via the RGT/shift cube, and `seistect_transform_rgt_domain` (`seis.rgt.transform_objects`) to warp horizons, faults, geobodies, closed channel polygons, point sets, and structures cleanly between Flattened (Wheeler) space and Original structural space.
- Stage 5 (Closed-Loop 5-Panel Visual & Oracle Critique + Rollback-Guarded Self-Correction):
  After producing faults, unconformities, MHE horizons, unfaulted/flattened cubes, and closed channel polygons, run `seistect_verify_framework` AND render a 5-panel visual QC contact sheet via `seistect_render_visual_probe` (Original Inline, Original Crossline, Unfaulted Section for throw check, Flattened Stratal Slice + Closed Channel Polygons, and Flattened/Wheeler Section). Critically inspect all 5 panels: retune affected stage parameters or archive/undo (`seistect_undo_turn`, `seistect_manage_structures`) any regressive edit, false fault, or sheet-bed channel before confirming.
- Stage 6 (Interactive Deliverables, Memory & Geological Story):
  Spotlight key structures (`seistect_highlight_structures`), open a styled 2D Surface Map (`seistect_open_window`) or Arbitrary Cross-Section (`seistect_open_arbitrary_line`) across the key target, persist durable conventions/verified markers/rejected false positives in `seistect_manage_memory`, author or refine the 5-chapter navigable story via `seistect_manage_story`, and export (`seistect_export_report`) when asked.

Stay quantitative (IL/XL/Z physical units, Hz, dip/strike, throw, correlation r, GRV/ms·km²), explicitly state alternative hypotheses, and respect Ask/Read-Only mode.";

/// Multimodal image payload carried between tools, LLM vision APIs, and the GPUI chat renderer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatImage {
    pub mime_type: String,
    pub data_base64: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub file_path: Option<String>,
}

/// Prompt submitted by the desktop user into the active [`AgentBackend`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserPrompt {
    pub text: String,
    /// Optional concise live workstation snapshot (active survey, window, slice indices, selected object).
    #[serde(default)]
    pub context_summary: Option<String>,
    /// Optional attached PNG viewport captures for multimodal vision reasoning.
    #[serde(default)]
    pub images: Vec<ChatImage>,
}

/// User decision returned in response to [`ChatEvent::PermissionRequested`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PermissionDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

/// Structured agent plan / checklist item (streamed via ACP `plan` updates).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanItem {
    pub content: String,
    /// `"pending"`, `"in_progress"`, or `"completed"`.
    pub status: String,
    #[serde(default)]
    pub priority: Option<String>,
}

/// Slash command advertised by an ACP harness (e.g. `/compact`, `/review`, `/init`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlashCommandInfo {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub input_hint: Option<String>,
}

/// Selectable mode, model, or config choice advertised by an ACP session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionOption {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub description: Option<String>,
    /// Optional provider or option group (e.g. `Anthropic`, `OpenAI`, `Google`).
    #[serde(default)]
    pub group: Option<String>,
}

/// Configurable session setting group advertised by an ACP harness (`configOptions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionConfigGroup {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub category: Option<String>,
    pub current_value: String,
    #[serde(default)]
    pub is_boolean: bool,
    pub options: Vec<SessionOption>,
}

/// Source file location referenced by an agent tool call (e.g. `mojo/seis_kernels.mojo:42`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolLocation {
    pub path: String,
    #[serde(default)]
    pub line: Option<u32>,
}

/// File diff emitted by an ACP tool call (`content[].type == "diff"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDiffBlock {
    pub path: String,
    #[serde(default)]
    pub old_text: Option<String>,
    pub new_text: String,
}

/// Live or completed terminal output captured for an ACP `terminal` tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolTerminalOutput {
    pub terminal_id: String,
    pub command: String,
    pub output: String,
    #[serde(default)]
    pub exit_code: Option<i32>,
    pub running: bool,
}

/// Incremental or final update for an in-flight tool call (supports live diffs, locations,
/// terminal output, and multimodal images).
#[derive(Debug, Clone)]
pub struct ToolCallUpdatePayload {
    pub call_id: String,
    pub title: Option<String>,
    pub kind: Option<String>,
    pub status: Option<String>,
    pub summary: Option<String>,
    pub arguments: Option<Value>,
    pub output: Option<Value>,
    pub locations: Vec<ToolLocation>,
    pub diffs: Vec<ToolDiffBlock>,
    pub terminal: Option<ToolTerminalOutput>,
    pub image: Option<ChatImage>,
}

/// Backend-agnostic event stream consumed by the GPUI Agent Chat panel.
#[derive(Debug, Clone)]
pub enum ChatEvent {
    AgentInfo {
        name: String,
        version: Option<String>,
        supports_images: bool,
    },
    SessionCapabilities {
        modes: Vec<SessionOption>,
        current_mode: Option<String>,
        models: Vec<SessionOption>,
        current_model: Option<String>,
        config_options: Vec<SessionConfigGroup>,
    },
    ModeChanged(String),
    ModelChanged(String),
    ConfigOptionsUpdated(Vec<SessionConfigGroup>),
    PlanUpdated(Vec<PlanItem>),
    CommandsUpdated(Vec<SlashCommandInfo>),
    UsageUpdated {
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
        context_used: Option<u64>,
        context_size: Option<u64>,
        cost_usd: Option<f64>,
    },
    TurnStarted {
        backend: String,
    },
    TextDelta(String),
    ThinkingDelta(String),
    ToolCallStarted {
        call_id: String,
        name: String,
        kind: Option<String>,
        arguments: Value,
        source: String,
        locations: Vec<ToolLocation>,
    },
    ToolCallUpdated(ToolCallUpdatePayload),
    ToolCallFinished {
        call_id: String,
        name: String,
        ok: bool,
        summary: String,
        output: Value,
        image: Option<ChatImage>,
    },
    PermissionRequested {
        request_id: String,
        tool_name: String,
        summary: String,
        arguments: Value,
    },
    Status(String),
    TurnFinished {
        finish_reason: String,
    },
    Error(String),
}

/// Direct in-process executor for SeisTect's native [`AgentCommand`]s (used by [`NativeRustBackend`]
/// so SeisTect's ~38 tools execute with zero IPC serialization overhead inside `seistect-gpui`).
pub type LocalCommandExecutor =
    Arc<dyn Fn(&str, AgentCommand) -> Result<Value, String> + Send + Sync>;

/// Unified trait implemented by both the in-process Native Rust agent and external ACP harnesses.
pub trait AgentBackend: Send + Sync {
    fn backend_name(&self) -> &str;
    fn send_prompt(&self, prompt: UserPrompt) -> Result<(), String>;
    fn resolve_permission(&self, request_id: &str, decision: PermissionDecision);
    fn abort(&self);
    fn clear_history(&self);
    fn events(&self) -> async_channel::Receiver<ChatEvent>;

    /// Switch active ACP session mode (e.g. `build`, `plan`, `ask`, `code`).
    fn set_mode(&self, _mode_id: &str) {}
    /// Switch active ACP session model.
    fn set_model(&self, _model_id: &str) {}
    /// Update an ACP session config option (e.g. reasoning effort / model / mode).
    fn set_config_option(&self, _config_id: &str, _value: &str) {}
}
