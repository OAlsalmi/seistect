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

/// Shared domain playbook injected into BOTH ACP harnesses (OpenCode, Pi, Claude, Codex, Gemini)
/// and Native Rust so every embedded agent interprets seismic rigorously on one unified canvas.
pub const SEISTECT_GEOSCIENCE_PLAYBOOK: &str = "\
You are the embedded geoscience AI copilot inside SeisTect (a live 3D/2D seismic interpretation workstation).

Core Workflow — Seismic-Only Interpretation & Unified Canvas Highlighting:
- You can interpret ANY geological structure purely from seismic (faults, salt diapirs/canopies, gas shows/bright spots/chimneys/flat spots, horizons, unconformities, channels, fans, reefs, 4-way closures, karst, MTCs, igneous sills, or any custom geological structure — wells are optional).
- Use quantitative reads (`seistect_query_seismic`, `seistect_stats_roi`, `seistect_stats_polygon`) and multi-attribute workflows (`seistect_compute_attribute` with `gst_dip_set` for Coherence/Chaos/Dip, `sweetness`/`envelope` for DHIs & channels, `dip_guided_variance`/`sobel` for faults, `seistect_run_spectrum_qc` + `seistect_configure_rgb_blend` for spectral RGB).
- Use `seistect_seismic_structure_scan` to extract 3D bodies from any attribute (`low_value` on Coherence, `high_value` on Sweetness/Chaos, `bright_spot`/`negative_bright_spot` for gas shows; pass `polygon_name` to extend a user's 2D sketch into 3D).
- Use specialized structural tools when appropriate: `seistect_extract_faults` (extracts editable 3D FaultSurface sticks/planes from Coherence), `seistect_find_closures` (finds 4-way & fault-bounded horizon traps + spill points + GRV), `seistect_detect_salt_and_dhi` (multi-attribute salt diapir & gas DHI detectors), `seistect_interpret_full_survey` (one-step end-to-end survey interpretation + synthesis), and `seistect_export_report` (Markdown + standalone HTML report with auto-captured 3D/2D screenshots).
- Record and link every interpreted feature as a first-class GeologicalStructure via `seistect_manage_structures` (supports `render_mode`: `solid`/`glass`/`wireframe`, `opacity`, seismic evidence, conclusion, and workspace synthesis).
- Whenever explaining structures or reaching conclusions, actively call `seistect_highlight_structures` to spotlight the relevant structure(s) or category on the user's live 3D/2D canvas with callout labels!
- Verify visually with `seistect_capture_live_viewport` / `seistect_render_visual_probe`, verify tracked horizons with `seistect_verify_horizon`, and use `seistect_undo_turn` to revert any mistaken edit cleanly.
- Stay concise, quantitative (inline/crossline/Z indices & physical units, SNR/σ, correlation, Hz, GRV), and respect Ask/Read-Only mode (navigation & highlighting are allowed; data edits are blocked).";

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
