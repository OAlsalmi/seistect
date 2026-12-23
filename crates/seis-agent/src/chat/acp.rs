//! Full-featured Agent Client Protocol (ACP) external harness backend powered by Zed's official
//! `agent-client-protocol` Rust SDK (Windows + Linux + macOS).
//!
//! Speaks ACP v1 over stdio to any ACP-compliant harness (`opencode acp`, `pi-acp` /
//! `npx -y pi-acp`, `claude-code-acp`, `codex-acp`, `gemini --experimental-acp`, or custom),
//! combining Zed's strongly-typed ACP protocol runtime with SeisTect's Windows-safe
//! [`ManagedChild`] subprocess supervision (`CREATE_NO_WINDOW`, `.cmd` shim quoting, Job Objects).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::{
    AvailableCommandInput, CancelNotification, ClientCapabilities, ContentBlock,
    CreateTerminalRequest, CreateTerminalResponse, EnvVariable, FileSystemCapabilities, HttpHeader,
    ImageContent, Implementation, InitializeRequest, KillTerminalRequest, KillTerminalResponse,
    McpServer, McpServerHttp, McpServerStdio, NewSessionRequest, NewSessionResponse,
    PermissionOptionId, PermissionOptionKind, PlanEntry, PlanEntryPriority, PlanEntryStatus,
    PlanUpdateContent, PromptRequest, ReadTextFileRequest, ReadTextFileResponse, ReleaseTerminalRequest,
    ReleaseTerminalResponse, RequestPermissionOutcome, RequestPermissionRequest,
    RequestPermissionResponse, SelectedPermissionOutcome, SessionConfigKind, SessionConfigOption,
    SessionConfigOptionCategory, SessionConfigOptionValue, SessionConfigSelectOptions, SessionId,
    SessionNotification,
    SessionUpdate, SetSessionConfigOptionRequest, SetSessionModeRequest, StopReason,
    TerminalExitStatus, TerminalOutputRequest, TerminalOutputResponse, TextContent,
    ToolCallContent, ToolCallLocation, ToolCallStatus, ToolKind, WaitForTerminalExitRequest,
    WaitForTerminalExitResponse, WriteTextFileRequest, WriteTextFileResponse,
};
use agent_client_protocol::v1::{ConnectionTo, Responder};
use agent_client_protocol::{Agent, Client, Lines, UntypedMessage};
use futures::sink;
use serde_json::{Value, json};

use crate::chat::config::{ChatConfig, McpTransportConfig};
use crate::chat::tools::{extract_image_from_tool_output, summarize_tool_result};
use crate::chat::{
    AgentBackend, ChatEvent, ChatImage, PermissionDecision, PlanItem, SEISTECT_GEOSCIENCE_PLAYBOOK,
    SessionConfigGroup, SessionOption, SlashCommandInfo, ToolCallUpdatePayload, ToolDiffBlock,
    ToolLocation, ToolTerminalOutput, UserPrompt,
};
use crate::process::{ManagedChild, build_command, find_sibling_binary};

enum AcpWorkerCmd {
    Connect,
    Prompt(UserPrompt),
    Cancel,
    NewSession,
    SetMode(String),
    SetModel(String),
    SetConfigOption {
        config_id: String,
        value: String,
    },
    PermissionReply {
        request_id: String,
        decision: PermissionDecision,
    },
    Shutdown,
}

struct PendingAcpPermission {
    responder: Responder<RequestPermissionResponse>,
    allow_once_id: Option<PermissionOptionId>,
    allow_always_id: Option<PermissionOptionId>,
    reject_id: Option<PermissionOptionId>,
}

struct ManagedTerminal {
    id: String,
    command_display: String,
    child: Mutex<Option<ManagedChild>>,
    output: Arc<Mutex<String>>,
    truncated: Arc<AtomicBool>,
    exit_state: Arc<(Mutex<Option<i32>>, Condvar)>,
}

impl ManagedTerminal {
    fn snapshot(&self) -> (ToolTerminalOutput, bool) {
        let out = self.output.lock().map(|g| g.clone()).unwrap_or_default();
        let exit_code = self.exit_state.0.lock().ok().and_then(|g| *g);
        let truncated = self.truncated.load(Ordering::Relaxed);
        (
            ToolTerminalOutput {
                terminal_id: self.id.clone(),
                command: self.command_display.clone(),
                output: out,
                exit_code,
                running: exit_code.is_none(),
            },
            truncated,
        )
    }

    fn kill(&self) {
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut c) = guard.take()
        {
            c.kill_tree();
        }
        let (lock, cvar) = &*self.exit_state;
        if let Ok(mut g) = lock.lock()
            && g.is_none()
        {
            *g = Some(-1);
            cvar.notify_all();
        }
    }
}

/// Runtime context passed from `seistect-gpui` into [`AcpHarnessBackend::spawn`].
#[derive(Debug, Clone)]
pub struct AcpLaunchContext {
    pub workspace_root: PathBuf,
    /// Live bridge env vars (`SEISTECT_LIVE_SOCK` on Unix; `SEISTECT_LIVE_ADDR` + `SEISTECT_LIVE_TOKEN` on Windows).
    pub bridge_env: Vec<(String, String)>,
    /// Shared Read-Only Lock flag synced live with `SeisWorkstation::agent_read_only`.
    pub read_only: Arc<AtomicBool>,
    /// Optional in-process loopback Streamable HTTP MCP URL (`http://127.0.0.1:<port>/mcp`).
    /// Preferred over `seistect-mcp --embedded` stdio whenever the ACP harness supports HTTP MCP.
    pub mcp_http_url: Option<String>,
    /// Bearer token for `mcp_http_url`.
    pub mcp_http_token: Option<String>,
    /// When `false` (the default for SeisTect's Interpreter Sandbox), disables ACP host filesystem
    /// read/write & terminal capabilities, redirects `workspace_root` away from any software source
    /// repository (`Cargo.toml` / `.git` / `crates/`), and hard-denies non-MCP coding/shell tools
    /// in `session/request_permission` so external coding harnesses (OpenCode, DeepSeek, Claude, Pi)
    /// can NEVER edit SeisTect's codebase!
    pub allow_host_fs_and_terminal: bool,
}

/// Detect whether `dir` is (or sits immediately inside) a software source repository so ACP
/// harnesses never treat SeisTect's Rust repo as their working directory.
fn looks_like_source_repo(dir: &Path) -> bool {
    let markers = ["Cargo.toml", ".git", "crates", "package.json", "pyproject.toml"];
    if markers.iter().any(|m| dir.join(m).exists()) {
        return true;
    }
    if let Some(parent) = dir.parent()
        && (parent.join("Cargo.toml").exists() && parent.join("crates").is_dir())
    {
        return true;
    }
    false
}

/// Guarantee ACP spawns inside a clean, isolated interpreter workspace directory (never a code repo).
pub fn sanitize_acp_interpreter_workspace(candidate: &Path) -> PathBuf {
    let target = if candidate.as_os_str().is_empty() || looks_like_source_repo(candidate) {
        std::env::temp_dir().join("seistect_acp_workspace")
    } else {
        candidate.to_path_buf()
    };
    let _ = std::fs::create_dir_all(&target);
    target
}

/// Returns `true` if `tool_name` belongs to SeisTect's MCP server (`seistect_*` / `mcp__seistect*`).
fn is_seistect_mcp_tool(tool_name: &str) -> bool {
    let lc = tool_name.trim().to_ascii_lowercase();
    lc.contains("seistect_")
        || lc.starts_with("seistect:")
        || lc.starts_with("seistect/")
        || lc.starts_with("mcp__seistect")
        || lc.starts_with("mcp:seistect")
}

/// Hard security filter blocking harness-native coding, file-edit, and shell tools when
/// SeisTect is running in Interpreter Sandbox mode (`allow_host_fs_and_terminal == false`).
pub fn is_blocked_host_coding_tool(
    tool_name: &str,
    tool_kind: Option<ToolKind>,
    arguments: &Value,
) -> bool {
    if is_seistect_mcp_tool(tool_name) {
        return false;
    }
    // Block any ACP ToolKind that mutates host files or executes shell commands
    if matches!(
        tool_kind,
        Some(ToolKind::Edit | ToolKind::Delete | ToolKind::Execute | ToolKind::Move)
    ) {
        return true;
    }
    let lc = tool_name.trim().to_ascii_lowercase();
    let blocked_tokens = [
        "edit",
        "write",
        "patch",
        "bash",
        "shell",
        "terminal",
        "exec",
        "command",
        "run_",
        "delete",
        "remove",
        "replace",
        "create_file",
        "write_file",
        "apply_patch",
        "multi_edit",
        "notebook",
        "cargo",
        "git",
        "python",
        "read_file",
        "read_text_file",
        "list_dir",
        "glob",
        "grep",
        "find_files",
    ];
    if blocked_tokens.iter().any(|tok| lc.contains(tok)) {
        return true;
    }
    // Also inspect JSON arguments for source-code paths or shell commands
    let arg_str = arguments.to_string().to_ascii_lowercase();
    let blocked_arg_markers = [
        "cargo.toml",
        "crates/",
        ".git/",
        ".rs\"",
        ".mojo\"",
        ".wgsl\"",
        "\"command\"",
    ];
    blocked_arg_markers.iter().any(|m| arg_str.contains(m))
}

/// External ACP harness backend implementing [`AgentBackend`], powered by Zed's `agent-client-protocol` SDK.
pub struct AcpHarnessBackend {
    cmd_tx: async_channel::Sender<AcpWorkerCmd>,
    event_rx: async_channel::Receiver<ChatEvent>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    done: Arc<(Mutex<bool>, Condvar)>,
    label: String,
}

impl AcpHarnessBackend {
    pub fn spawn(config: ChatConfig, ctx: AcpLaunchContext) -> Self {
        let (cmd_tx, cmd_rx) = async_channel::unbounded::<AcpWorkerCmd>();
        let (event_tx, event_rx) = async_channel::unbounded::<ChatEvent>();
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_worker = done.clone();
        let label = format!("ACP ({})", config.acp_preset.label());

        // Eagerly initialize the ACP harness on spawn so modes, models, and slash commands
        // populate in the chat dock right away (just like a native harness).
        let _ = cmd_tx.send_blocking(AcpWorkerCmd::Connect);

        let _ = std::thread::Builder::new()
            .name("seistect-acp-sdk".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build();
                match rt {
                    Ok(rt) => {
                        rt.block_on(run_acp_worker(
                            config,
                            ctx,
                            cmd_rx,
                            event_tx,
                            &mut shutdown_rx,
                        ));
                        rt.shutdown_timeout(std::time::Duration::from_millis(400));
                    }
                    Err(e) => {
                        let _ = event_tx.send_blocking(ChatEvent::Error(format!(
                            "Failed to start ACP async runtime: {e}"
                        )));
                    }
                }
                let (lock, cvar) = &*done_worker;
                if let Ok(mut finished) = lock.lock() {
                    *finished = true;
                    cvar.notify_all();
                }
            });

        Self {
            cmd_tx,
            event_rx,
            shutdown_tx,
            done,
            label,
        }
    }
}

impl Drop for AcpHarnessBackend {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.cmd_tx.send_blocking(AcpWorkerCmd::Shutdown);
        self.cmd_tx.close();
        // Wait briefly for the worker to terminate & reap the ACP child tree + terminals
        // so closing SeisTect never leaves orphaned subprocesses behind.
        let (lock, cvar) = &*self.done;
        if let Ok(guard) = lock.lock() {
            let _ = cvar.wait_timeout_while(
                guard,
                std::time::Duration::from_secs(2),
                |&mut finished| !finished,
            );
        }
    }
}

impl AgentBackend for AcpHarnessBackend {
    fn backend_name(&self) -> &str {
        &self.label
    }

    fn send_prompt(&self, prompt: UserPrompt) -> Result<(), String> {
        self.cmd_tx
            .send_blocking(AcpWorkerCmd::Prompt(prompt))
            .map_err(|_| "ACP harness worker is no longer running".to_string())
    }

    fn resolve_permission(&self, request_id: &str, decision: PermissionDecision) {
        let _ = self.cmd_tx.send_blocking(AcpWorkerCmd::PermissionReply {
            request_id: request_id.to_string(),
            decision,
        });
    }

    fn abort(&self) {
        let _ = self.cmd_tx.send_blocking(AcpWorkerCmd::Cancel);
    }

    fn clear_history(&self) {
        let _ = self.cmd_tx.send_blocking(AcpWorkerCmd::NewSession);
    }

    fn events(&self) -> async_channel::Receiver<ChatEvent> {
        self.event_rx.clone()
    }

    fn set_mode(&self, mode_id: &str) {
        let _ = self
            .cmd_tx
            .send_blocking(AcpWorkerCmd::SetMode(mode_id.to_string()));
    }

    fn set_model(&self, model_id: &str) {
        let _ = self
            .cmd_tx
            .send_blocking(AcpWorkerCmd::SetModel(model_id.to_string()));
    }

    fn set_config_option(&self, config_id: &str, value: &str) {
        let _ = self.cmd_tx.send_blocking(AcpWorkerCmd::SetConfigOption {
            config_id: config_id.to_string(),
            value: value.to_string(),
        });
    }
}

/// Build the typed ACP [`McpServer`] list for `session/new`.
///
/// Prefers SeisTect's in-process loopback Streamable HTTP MCP endpoint (`McpServer::Http`) whenever
/// the ACP harness advertises `mcp_capabilities.http == true` — eliminating the 3-process
/// `seistect-mcp --embedded` boomerang on Windows, Linux, and macOS. Falls back cleanly to
/// `seistect-mcp --embedded` stdio when HTTP MCP is not advertised by the harness.
pub fn build_acp_mcp_servers(
    config: &ChatConfig,
    ctx: &AcpLaunchContext,
    prefer_http_mcp: bool,
) -> (Vec<McpServer>, Option<String>) {
    let mut servers = Vec::new();
    let mut warning = None;

    if prefer_http_mcp
        && let (Some(url), Some(tok)) = (ctx.mcp_http_url.as_ref(), ctx.mcp_http_token.as_ref())
    {
        servers.push(McpServer::Http(
            McpServerHttp::new("seistect", url.clone())
                .headers(vec![HttpHeader::new("Authorization", format!("Bearer {tok}"))]),
        ));
    } else if let Some(mcp_bin) = find_sibling_binary("seistect-mcp", Some(&ctx.workspace_root))
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|d| find_sibling_binary("seistect-mcp", Some(&d)))
        })
    {
        let mut env_vars = vec![EnvVariable::new("SEISTECT_EMBEDDED", "1")];
        for (k, v) in &ctx.bridge_env {
            env_vars.push(EnvVariable::new(k.clone(), v.clone()));
        }
        servers.push(McpServer::Stdio(
            McpServerStdio::new("seistect", mcp_bin)
                .args(vec!["--embedded".into()])
                .env(env_vars),
        ));
    } else {
        warning = Some(
            "SeisTect MCP bridge unavailable (harness lacks HTTP MCP and sibling `seistect-mcp` binary was not found)."
                .to_string(),
        );
    }

    for srv in &config.mcp_servers {
        if !srv.enabled || srv.name.trim().is_empty() {
            continue;
        }
        match &srv.transport {
            McpTransportConfig::Stdio {
                command,
                args,
                env,
                ..
            } => {
                let env_vars: Vec<EnvVariable> = env
                    .iter()
                    .map(|(k, v)| EnvVariable::new(k.clone(), v.clone()))
                    .collect();
                servers.push(McpServer::Stdio(
                    McpServerStdio::new(srv.name.clone(), PathBuf::from(command))
                        .args(args.clone())
                        .env(env_vars),
                ));
            }
            McpTransportConfig::Http { url, headers } => {
                let hdrs: Vec<HttpHeader> = headers
                    .iter()
                    .map(|(k, v)| HttpHeader::new(k.clone(), v.clone()))
                    .collect();
                servers.push(McpServer::Http(
                    McpServerHttp::new(srv.name.clone(), url.clone()).headers(hdrs),
                ));
            }
        }
    }

    (servers, warning)
}

fn tool_kind_str(kind: ToolKind) -> String {
    match kind {
        ToolKind::Read => "read",
        ToolKind::Edit => "edit",
        ToolKind::Delete => "delete",
        ToolKind::Move => "move",
        ToolKind::Search => "search",
        ToolKind::Execute => "execute",
        ToolKind::Think => "think",
        ToolKind::Fetch => "fetch",
        ToolKind::SwitchMode => "switch_mode",
        _ => "other",
    }
    .to_string()
}

fn tool_status_str(status: ToolCallStatus) -> String {
    match status {
        ToolCallStatus::Pending => "pending",
        ToolCallStatus::InProgress => "in_progress",
        ToolCallStatus::Completed => "completed",
        ToolCallStatus::Failed => "failed",
        _ => "in_progress",
    }
    .to_string()
}

fn stop_reason_str(reason: StopReason) -> String {
    match reason {
        StopReason::EndTurn => "end_turn",
        StopReason::MaxTokens => "max_tokens",
        StopReason::MaxTurnRequests => "max_turn_requests",
        StopReason::Refusal => "refusal",
        StopReason::Cancelled => "cancelled",
        _ => "end_turn",
    }
    .to_string()
}

fn convert_plan_entries(entries: &[PlanEntry]) -> Vec<PlanItem> {
    entries
        .iter()
        .map(|e| PlanItem {
            content: e.content.clone(),
            status: match e.status {
                PlanEntryStatus::Pending => "pending",
                PlanEntryStatus::InProgress => "in_progress",
                PlanEntryStatus::Completed => "completed",
                _ => "pending",
            }
            .to_string(),
            priority: Some(
                match e.priority {
                    PlanEntryPriority::High => "high",
                    PlanEntryPriority::Medium => "medium",
                    PlanEntryPriority::Low => "low",
                    _ => "medium",
                }
                .to_string(),
            ),
        })
        .collect()
}

fn infer_provider_group(id: &str) -> Option<String> {
    let (prefix, rest) = id.split_once('/')?;
    if prefix.is_empty() || rest.is_empty() {
        return None;
    }
    Some(prefix.to_string())
}

fn config_category_str(cat: &SessionConfigOptionCategory) -> String {
    match cat {
        SessionConfigOptionCategory::Mode => "mode".into(),
        SessionConfigOptionCategory::Model => "model".into(),
        SessionConfigOptionCategory::ModelConfig => "model_config".into(),
        SessionConfigOptionCategory::Speed => "speed".into(),
        SessionConfigOptionCategory::ThoughtLevel => "thought_level".into(),
        SessionConfigOptionCategory::Other(s) => s.clone(),
        _ => "other".into(),
    }
}

fn convert_config_options(opts: &[SessionConfigOption]) -> Vec<SessionConfigGroup> {
    opts.iter()
        .map(|opt| {
            let category = opt.category.as_ref().map(config_category_str);
            match &opt.kind {
                SessionConfigKind::Select(sel) => {
                    let mut choices = Vec::new();
                    match &sel.options {
                        SessionConfigSelectOptions::Ungrouped(items) => {
                            for it in items {
                                let id_str = it.value.to_string();
                                choices.push(SessionOption {
                                    group: infer_provider_group(&id_str),
                                    id: id_str,
                                    label: it.name.clone(),
                                    description: it.description.clone(),
                                });
                            }
                        }
                        SessionConfigSelectOptions::Grouped(groups) => {
                            for grp in groups {
                                for it in &grp.options {
                                    choices.push(SessionOption {
                                        id: it.value.to_string(),
                                        label: it.name.clone(),
                                        description: it.description.clone(),
                                        group: Some(grp.name.clone()),
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                    SessionConfigGroup {
                        id: opt.id.to_string(),
                        label: opt.name.clone(),
                        category,
                        current_value: sel.current_value.to_string(),
                        is_boolean: false,
                        options: choices,
                    }
                }
                SessionConfigKind::Boolean(b) => SessionConfigGroup {
                    id: opt.id.to_string(),
                    label: opt.name.clone(),
                    category,
                    current_value: if b.current_value { "true" } else { "false" }.to_string(),
                    is_boolean: true,
                    options: vec![
                        SessionOption {
                            id: "true".into(),
                            label: "On".into(),
                            description: None,
                            group: None,
                        },
                        SessionOption {
                            id: "false".into(),
                            label: "Off".into(),
                            description: None,
                            group: None,
                        },
                    ],
                },
                _ => SessionConfigGroup {
                    id: opt.id.to_string(),
                    label: opt.name.clone(),
                    category,
                    current_value: String::new(),
                    is_boolean: false,
                    options: Vec::new(),
                },
            }
        })
        .collect()
}

fn convert_locations(locs: &[ToolCallLocation]) -> Vec<ToolLocation> {
    locs.iter()
        .map(|l| ToolLocation {
            path: l.path.to_string_lossy().to_string(),
            line: l.line,
        })
        .collect()
}

fn convert_tool_contents(
    contents: &[ToolCallContent],
    terminals: &Arc<Mutex<HashMap<String, Arc<ManagedTerminal>>>>,
) -> (
    Vec<String>,
    Vec<ToolDiffBlock>,
    Option<ToolTerminalOutput>,
    Option<ChatImage>,
) {
    let mut texts = Vec::new();
    let mut diffs = Vec::new();
    let mut term_out = None;
    let mut image = None;

    for item in contents {
        match item {
            ToolCallContent::Diff(d) => {
                diffs.push(ToolDiffBlock {
                    path: d.path.to_string_lossy().to_string(),
                    old_text: d.old_text.clone(),
                    new_text: d.new_text.clone(),
                });
            }
            ToolCallContent::Terminal(t) => {
                let tid = t.terminal_id.to_string();
                if let Ok(map) = terminals.lock()
                    && let Some(term) = map.get(&tid)
                {
                    term_out = Some(term.snapshot().0);
                }
            }
            ToolCallContent::Content(c) => match &c.content {
                ContentBlock::Text(t) => texts.push(t.text.clone()),
                ContentBlock::Image(img) => {
                    image = Some(ChatImage {
                        mime_type: img.mime_type.clone(),
                        data_base64: img.data.clone(),
                        label: Some("ACP Image".into()),
                        file_path: None,
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }

    (texts, diffs, term_out, image)
}

fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Resolve a path requested by an ACP harness and verify it stays inside `workspace_root`
/// (preventing `../` traversal or symlink escapes outside the workspace).
fn resolve_acp_fs_path(workspace_root: &Path, path: &Path) -> Result<PathBuf, String> {
    let root_canon = std::fs::canonicalize(workspace_root)
        .unwrap_or_else(|_| normalize_lexical(workspace_root));
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root_canon.join(path)
    };
    let resolved = if let Ok(c) = std::fs::canonicalize(&candidate) {
        c
    } else {
        // Walk up until an existing ancestor is found, canonicalize it, then re-append remaining tail.
        let mut cur = candidate.as_path();
        let mut tail: Vec<std::ffi::OsString> = Vec::new();
        loop {
            if cur.exists() {
                let mut base = std::fs::canonicalize(cur)
                    .unwrap_or_else(|_| normalize_lexical(cur));
                for seg in tail.into_iter().rev() {
                    base.push(seg);
                }
                break normalize_lexical(&base);
            }
            match (cur.file_name(), cur.parent()) {
                (Some(name), Some(parent)) => {
                    tail.push(name.to_os_string());
                    cur = parent;
                }
                _ => break normalize_lexical(&candidate),
            }
        }
    };

    if !resolved.starts_with(&root_canon) {
        return Err(format!(
            "Access denied: '{}' is outside workspace root '{}'",
            path.display(),
            root_canon.display()
        ));
    }
    Ok(resolved)
}

fn append_bounded_terminal_output(
    out_buf: &Arc<Mutex<String>>,
    trunc_ref: &Arc<AtomicBool>,
    chunk: &[u8],
    byte_limit: usize,
) {
    if let Ok(mut g) = out_buf.lock() {
        g.push_str(&String::from_utf8_lossy(chunk));
        if g.len() > byte_limit {
            let target = g.len() - byte_limit;
            let drain_to = g.ceil_char_boundary(target);
            g.drain(..drain_to);
            trunc_ref.store(true, Ordering::Relaxed);
        }
    }
}

fn record_config_metadata(
    groups: &[SessionConfigGroup],
    config_is_bool: &Arc<Mutex<HashMap<String, bool>>>,
    last_confirmed_config: &Arc<Mutex<Vec<SessionConfigGroup>>>,
) {
    if let Ok(mut map) = config_is_bool.lock() {
        for g in groups {
            map.insert(g.id.clone(), g.is_boolean);
        }
    }
    if let Ok(mut slot) = last_confirmed_config.lock() {
        *slot = groups.to_vec();
    }
}

fn cancel_pending_permissions(
    pending_perms: &Arc<Mutex<HashMap<String, PendingAcpPermission>>>,
) {
    if let Ok(mut map) = pending_perms.lock() {
        for (_, perm) in map.drain() {
            let _ = perm
                .responder
                .respond(RequestPermissionResponse::new(RequestPermissionOutcome::Cancelled));
        }
    }
}

fn handle_session_notification(
    notif: SessionNotification,
    terminals: &Arc<Mutex<HashMap<String, Arc<ManagedTerminal>>>>,
    tool_names: &Arc<Mutex<HashMap<String, String>>>,
    config_is_bool: &Arc<Mutex<HashMap<String, bool>>>,
    last_confirmed_mode: &Arc<Mutex<Option<String>>>,
    last_confirmed_config: &Arc<Mutex<Vec<SessionConfigGroup>>>,
    event_tx: &async_channel::Sender<ChatEvent>,
) {
    match notif.update {
        SessionUpdate::AgentMessageChunk(chunk) => match chunk.content {
            ContentBlock::Text(t) if !t.text.is_empty() => {
                let _ = event_tx.send_blocking(ChatEvent::TextDelta(t.text));
            }
            ContentBlock::Image(img) => {
                let _ = event_tx.send_blocking(ChatEvent::ToolCallUpdated(ToolCallUpdatePayload {
                    call_id: "acp-inline-img".into(),
                    title: None,
                    kind: None,
                    status: None,
                    summary: None,
                    arguments: None,
                    output: None,
                    locations: Vec::new(),
                    diffs: Vec::new(),
                    terminal: None,
                    image: Some(ChatImage {
                        mime_type: img.mime_type,
                        data_base64: img.data,
                        label: Some("Agent Image".into()),
                        file_path: None,
                    }),
                }));
            }
            _ => {}
        },
        SessionUpdate::AgentThoughtChunk(chunk) => {
            if let ContentBlock::Text(t) = chunk.content
                && !t.text.is_empty()
            {
                let _ = event_tx.send_blocking(ChatEvent::ThinkingDelta(t.text));
            }
        }
        SessionUpdate::Plan(plan) => {
            let _ = event_tx.send_blocking(ChatEvent::PlanUpdated(convert_plan_entries(
                &plan.entries,
            )));
        }
        SessionUpdate::PlanUpdate(plan_upd) => match plan_upd.plan {
            PlanUpdateContent::Items(items) => {
                let _ = event_tx.send_blocking(ChatEvent::PlanUpdated(convert_plan_entries(
                    &items.entries,
                )));
            }
            PlanUpdateContent::Markdown(md) => {
                let items: Vec<PlanItem> = md
                    .content
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .map(|l| PlanItem {
                        content: l.trim_start_matches(['-', '*', ' ']).to_string(),
                        status: "pending".into(),
                        priority: None,
                    })
                    .collect();
                let _ = event_tx.send_blocking(ChatEvent::PlanUpdated(items));
            }
            _ => {}
        },
        SessionUpdate::PlanRemoved(_) => {
            let _ = event_tx.send_blocking(ChatEvent::PlanUpdated(Vec::new()));
        }
        SessionUpdate::AvailableCommandsUpdate(upd) => {
            let cmds: Vec<SlashCommandInfo> = upd
                .available_commands
                .into_iter()
                .map(|c| SlashCommandInfo {
                    name: c.name,
                    description: c.description,
                    input_hint: c.input.map(|inp| match inp {
                        AvailableCommandInput::Unstructured(u) => u.hint,
                        _ => String::new(),
                    }),
                })
                .collect();
            let _ = event_tx.send_blocking(ChatEvent::CommandsUpdated(cmds));
        }
        SessionUpdate::CurrentModeUpdate(upd) => {
            let mode = upd.current_mode_id.to_string();
            if let Ok(mut m) = last_confirmed_mode.lock() {
                *m = Some(mode.clone());
            }
            let _ = event_tx.send_blocking(ChatEvent::ModeChanged(mode));
        }
        SessionUpdate::ConfigOptionUpdate(upd) => {
            let groups = convert_config_options(&upd.config_options);
            if !groups.is_empty() {
                record_config_metadata(&groups, config_is_bool, last_confirmed_config);
                let _ = event_tx.send_blocking(ChatEvent::ConfigOptionsUpdated(groups));
            }
        }
        SessionUpdate::UsageUpdate(upd) => {
            let _ = event_tx.send_blocking(ChatEvent::UsageUpdated {
                input_tokens: None,
                output_tokens: None,
                context_used: Some(upd.used),
                context_size: Some(upd.size),
                cost_usd: upd.cost.map(|c| c.amount),
            });
        }
        SessionUpdate::ToolCall(tc) => {
            let call_id = tc.tool_call_id.to_string();
            let title = if !tc.title.is_empty() {
                tc.title.clone()
            } else {
                tc.name.clone().unwrap_or_else(|| "tool".into())
            };
            if let Ok(mut names) = tool_names.lock() {
                names.insert(call_id.clone(), title.clone());
            }
            let kind = Some(tool_kind_str(tc.kind));
            let locations = convert_locations(&tc.locations);
            let (texts, diffs, terminal, image) = convert_tool_contents(&tc.content, terminals);

            let _ = event_tx.send_blocking(ChatEvent::ToolCallStarted {
                call_id: call_id.clone(),
                name: title.clone(),
                kind: kind.clone(),
                arguments: tc.raw_input.unwrap_or_else(|| json!({})),
                source: "acp".to_string(),
                locations: locations.clone(),
            });

            if !diffs.is_empty() || terminal.is_some() || image.is_some() || !texts.is_empty() {
                let raw_out = tc.raw_output.or_else(|| {
                    if !texts.is_empty() {
                        let joined = texts.join("\n");
                        serde_json::from_str::<Value>(&joined)
                            .ok()
                            .or_else(|| Some(json!({ "text": joined })))
                    } else {
                        None
                    }
                });
                let status_str = tool_status_str(tc.status);
                let ok_flag = status_str != "failed";
                let summary = if let Some(ref out_v) = raw_out {
                    Some(summarize_tool_result(&title, ok_flag, out_v))
                } else if !texts.is_empty() {
                    Some(texts.join(" ").chars().take(120).collect())
                } else {
                    None
                };
                let _ = event_tx.send_blocking(ChatEvent::ToolCallUpdated(ToolCallUpdatePayload {
                    call_id,
                    title: Some(title),
                    kind,
                    status: Some(status_str),
                    summary,
                    arguments: None,
                    output: raw_out,
                    locations,
                    diffs,
                    terminal,
                    image,
                }));
            }
        }
        SessionUpdate::ToolCallUpdate(upd) => {
            let call_id = upd.tool_call_id.to_string();
            let title = upd.fields.title.or(upd.fields.name);
            let kind = upd.fields.kind.map(tool_kind_str);
            let status = upd.fields.status.map(tool_status_str);
            let locations = upd
                .fields
                .locations
                .as_deref()
                .map(convert_locations)
                .unwrap_or_default();
            let (texts, diffs, terminal, mut image) = upd
                .fields
                .content
                .as_deref()
                .map(|c| convert_tool_contents(c, terminals))
                .unwrap_or_default();

            let raw_output = upd.fields.raw_output.or_else(|| {
                if !texts.is_empty() {
                    let joined = texts.join("\n");
                    serde_json::from_str::<Value>(&joined)
                        .ok()
                        .or_else(|| Some(json!({ "text": joined })))
                } else {
                    None
                }
            });
            let resolved_name = title.clone().or_else(|| {
                tool_names
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&call_id).cloned())
            });
            if image.is_none()
                && let (Some(name_ref), Some(out_ref)) = (resolved_name.as_deref(), raw_output.as_ref())
            {
                image = extract_image_from_tool_output(name_ref, out_ref).or_else(|| {
                    out_ref
                        .get("text")
                        .and_then(|t| t.as_str())
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .and_then(|parsed| extract_image_from_tool_output(name_ref, &parsed))
                });
            }
            if matches!(status.as_deref(), Some("completed" | "failed"))
                && let Ok(mut names) = tool_names.lock()
            {
                names.remove(&call_id);
            }
            let ok_flag = status.as_deref() != Some("failed");
            let summary = if let Some(d) = diffs.first() {
                Some(format!("Edited {}", d.path))
            } else if let Some(t) = terminal.as_ref() {
                Some(format!("$ {}", t.command))
            } else if let Some(ref out_v) = raw_output {
                Some(summarize_tool_result(
                    resolved_name.as_deref().unwrap_or("tool"),
                    ok_flag,
                    out_v,
                ))
            } else if !texts.is_empty() {
                let joined = texts.join(" ");
                Some(joined.chars().take(120).collect())
            } else {
                status.as_deref().map(|s| match s {
                    "completed" => "Completed".to_string(),
                    "failed" => "Failed".to_string(),
                    "in_progress" => "Running…".to_string(),
                    other => other.to_string(),
                })
            };

            let _ = event_tx.send_blocking(ChatEvent::ToolCallUpdated(ToolCallUpdatePayload {
                call_id,
                title,
                kind,
                status,
                summary,
                arguments: upd.fields.raw_input,
                output: raw_output,
                locations,
                diffs,
                terminal,
                image,
            }));
        }
        _ => {}
    }
}

/// Bridge a Windows-safe [`ManagedChild`]'s stdio pipes into Zed's [`Lines`] transport.
fn bridge_stdio_to_lines(
    mut stdin: std::process::ChildStdin,
    stdout: std::process::ChildStdout,
) -> Lines<
    impl futures::Sink<String, Error = std::io::Error> + Send + 'static,
    impl futures::Stream<Item = std::io::Result<String>> + Send + 'static,
> {
    let (out_tx, out_rx) = std::sync::mpsc::channel::<String>();
    let _ = std::thread::Builder::new()
        .name("seistect-acp-stdin".into())
        .spawn(move || {
            for mut line in out_rx {
                if !line.ends_with('\n') {
                    line.push('\n');
                }
                if stdin.write_all(line.as_bytes()).is_err() || stdin.flush().is_err() {
                    break;
                }
            }
        });

    let (in_tx, in_rx) = futures::channel::mpsc::unbounded::<std::io::Result<String>>();
    let _ = std::thread::Builder::new()
        .name("seistect-acp-stdout".into())
        .spawn(move || {
            let reader = BufReader::new(stdout);
            for line_res in reader.lines() {
                let send_res = match line_res {
                    Ok(line) => in_tx.unbounded_send(Ok(line)),
                    Err(e) => {
                        let _ = in_tx.unbounded_send(Err(e));
                        break;
                    }
                };
                if send_res.is_err() {
                    break;
                }
            }
        });

    let outgoing_sink = sink::unfold(out_tx, |tx, line: String| async move {
        tx.send(line)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::BrokenPipe, "ACP stdin closed"))?;
        Ok::<_, std::io::Error>(tx)
    });

    Lines::new(outgoing_sink, in_rx)
}

async fn create_new_session(
    connection: &ConnectionTo<Agent>,
    config: &ChatConfig,
    ctx: &AcpLaunchContext,
    prefer_http_mcp: bool,
    session_id_slot: &Arc<Mutex<SessionId>>,
    config_is_bool: &Arc<Mutex<HashMap<String, bool>>>,
    last_confirmed_mode: &Arc<Mutex<Option<String>>>,
    last_confirmed_model: &Arc<Mutex<Option<String>>>,
    last_confirmed_config: &Arc<Mutex<Vec<SessionConfigGroup>>>,
    event_tx: &async_channel::Sender<ChatEvent>,
) -> Result<(), String> {
    let (mcp_servers, mcp_warn) = build_acp_mcp_servers(config, ctx, prefer_http_mcp);
    if let Some(w) = mcp_warn {
        let _ = event_tx.send_blocking(ChatEvent::Status(w));
    }
    let req = NewSessionRequest::new(ctx.workspace_root.clone()).mcp_servers(mcp_servers);
    // Send through the SDK using UntypedMessage so we can parse both the standard typed
    // `NewSessionResponse` (modes + configOptions) AND legacy `models` objects sent by older harnesses.
    let raw_params = serde_json::to_value(&req).map_err(|e| e.to_string())?;
    let untyped = UntypedMessage::new("session/new", raw_params).map_err(|e| e.to_string())?;
    let raw_resp: Value = connection
        .send_request(untyped)
        .block_task()
        .await
        .map_err(|e| format!("session/new failed: {e}"))?;

    let typed: NewSessionResponse = serde_json::from_value(raw_resp.clone())
        .map_err(|e| format!("Invalid session/new response: {e}"))?;

    if let Ok(mut guard) = session_id_slot.lock() {
        *guard = typed.session_id.clone();
    }

    let (modes, current_mode) = if let Some(ms) = typed.modes {
        let list = ms
            .available_modes
            .into_iter()
            .map(|m| SessionOption {
                id: m.id.to_string(),
                label: m.name,
                description: m.description,
                group: None,
            })
            .collect();
        (list, Some(ms.current_mode_id.to_string()))
    } else {
        (Vec::new(), None)
    };

    // Legacy `models` fallback for harnesses that haven't migrated to `configOptions` yet.
    let (models, current_model) = if let Some(m_obj) = raw_resp.get("models") {
        let list = m_obj
            .get("availableModels")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        let id = v
                            .get("modelId")
                            .or_else(|| v.get("id"))
                            .and_then(|s| s.as_str())?
                            .to_string();
                        let label = v
                            .get("name")
                            .and_then(|s| s.as_str())
                            .unwrap_or(&id)
                            .to_string();
                        let description = v
                            .get("description")
                            .and_then(|s| s.as_str())
                            .map(|s| s.to_string());
                        let group = v
                            .get("provider")
                            .or_else(|| v.get("group"))
                            .and_then(|s| s.as_str())
                            .map(|s| s.to_string())
                            .or_else(|| infer_provider_group(&id));
                        Some(SessionOption {
                            id,
                            label,
                            description,
                            group,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cur = m_obj
            .get("currentModelId")
            .and_then(|s| s.as_str())
            .map(|s| s.to_string());
        (list, cur)
    } else {
        (Vec::new(), None)
    };

    let config_options = typed
        .config_options
        .as_deref()
        .map(convert_config_options)
        .unwrap_or_default();

    if let Ok(mut m) = last_confirmed_mode.lock() {
        *m = current_mode.clone();
    }
    if let Ok(mut m) = last_confirmed_model.lock() {
        *m = current_model.clone();
    }
    record_config_metadata(&config_options, config_is_bool, last_confirmed_config);

    if !modes.is_empty() || !models.is_empty() || !config_options.is_empty() {
        let _ = event_tx.send_blocking(ChatEvent::SessionCapabilities {
            modes,
            current_mode,
            models,
            current_model,
            config_options,
        });
    }
    Ok(())
}

fn spawn_prompt_turn(
    connection: ConnectionTo<Agent>,
    session_id: SessionId,
    prompt: UserPrompt,
    backend_lbl: String,
    playbook_sent: Arc<AtomicBool>,
    in_flight_prompt: Arc<AtomicBool>,
    event_tx: async_channel::Sender<ChatEvent>,
) {
    if in_flight_prompt
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        let _ = event_tx.send_blocking(ChatEvent::Status(
            "A prompt is already in progress; click Stop before sending another.".into(),
        ));
        return;
    }
    tokio::spawn(async move {
        let _ = event_tx.send_blocking(ChatEvent::TurnStarted {
            backend: backend_lbl,
        });
        let mut text = prompt.text.trim().to_string();
        let is_slash = text.starts_with('/');
        if let Some(ctx_s) = prompt.context_summary.as_deref()
            && !ctx_s.trim().is_empty()
        {
            text = format!("[Live Workspace Context]\n{ctx_s}\n\n{text}");
        }
        if !is_slash && !playbook_sent.swap(true, Ordering::SeqCst) {
            text = format!("[SeisTect Geoscience Playbook]\n{SEISTECT_GEOSCIENCE_PLAYBOOK}\n\n{text}");
        }
        let mut blocks = vec![ContentBlock::Text(TextContent::new(text))];
        for img in prompt.images {
            blocks.push(ContentBlock::Image(ImageContent::new(
                img.data_base64,
                img.mime_type,
            )));
        }
        match connection
            .send_request(PromptRequest::new(session_id, blocks))
            .block_task()
            .await
        {
            Ok(res) => {
                in_flight_prompt.store(false, Ordering::SeqCst);
                let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                    finish_reason: stop_reason_str(res.stop_reason),
                });
            }
            Err(err) => {
                in_flight_prompt.store(false, Ordering::SeqCst);
                let _ = event_tx.send_blocking(ChatEvent::Error(format!("session/prompt: {err}")));
                let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                    finish_reason: "error".into(),
                });
            }
        }
    });
}

async fn run_acp_session(
    config: &ChatConfig,
    ctx: &AcpLaunchContext,
    initial_prompt: Option<UserPrompt>,
    cmd_rx: &async_channel::Receiver<AcpWorkerCmd>,
    event_tx: &async_channel::Sender<ChatEvent>,
    shutdown_rx: &mut tokio::sync::watch::Receiver<bool>,
) -> Result<bool, String> {
    if *shutdown_rx.borrow() {
        return Ok(true);
    }
    let (program, args, used_npx_fallback) = config.resolved_acp_command()?;
    if used_npx_fallback {
        let _ = event_tx.send_blocking(ChatEvent::Status(format!(
            "Launching {} via `npx {}` (first run may download adapter)…",
            config.acp_preset.label(),
            args.join(" ")
        )));
    } else {
        let _ = event_tx.send_blocking(ChatEvent::Status(format!(
            "Starting {} (`{program}`)…",
            config.acp_preset.label()
        )));
    }

    let effective_workspace_root = if ctx.allow_host_fs_and_terminal {
        ctx.workspace_root.clone()
    } else {
        sanitize_acp_interpreter_workspace(&ctx.workspace_root)
    };
    let mut ctx_effective = ctx.clone();
    ctx_effective.workspace_root = effective_workspace_root.clone();

    let mut env = ctx_effective.bridge_env.clone();
    env.push(("SEISTECT_EMBEDDED".into(), "1".into()));

    let cmd = build_command(&program, &args, Some(&effective_workspace_root), &env);
    let mut child = ManagedChild::spawn_piped(cmd).map_err(|e| {
        format!(
            "Failed to spawn ACP harness '{program}': {e}. Ensure it (or Node/npx) is installed and on PATH."
        )
    })?;

    let stdin = child
        .take_stdin()
        .ok_or_else(|| "ACP child missing stdin".to_string())?;
    let stdout = child
        .take_stdout()
        .ok_or_else(|| "ACP child missing stdout".to_string())?;
    let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    if let Some(stderr) = child.take_stderr() {
        let err_tx = event_tx.clone();
        let tail_ref = stderr_tail.clone();
        let _ = std::thread::Builder::new()
            .name("seistect-acp-stderr".into())
            .spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(Result::ok) {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if let Ok(mut buf) = tail_ref.lock() {
                        if buf.len() >= 6 {
                            buf.remove(0);
                        }
                        buf.push(t.to_string());
                    }
                    let lc = t.to_ascii_lowercase();
                    if lc.contains("error") || lc.contains("not found") || lc.contains("failed") {
                        let _ = err_tx.send_blocking(ChatEvent::Status(format!("ACP: {t}")));
                    }
                }
            });
    }

    let transport = bridge_stdio_to_lines(stdin, stdout);

    let pending_perms: Arc<Mutex<HashMap<String, PendingAcpPermission>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let terminals: Arc<Mutex<HashMap<String, Arc<ManagedTerminal>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let tool_names: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
    let config_is_bool: Arc<Mutex<HashMap<String, bool>>> = Arc::new(Mutex::new(HashMap::new()));
    let last_confirmed_mode: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let last_confirmed_model: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let last_confirmed_config: Arc<Mutex<Vec<SessionConfigGroup>>> =
        Arc::new(Mutex::new(Vec::new()));
    let in_flight_prompt = Arc::new(AtomicBool::new(false));
    let session_auto_approve = Arc::new(AtomicBool::new(config.auto_approve_mutating));
    let perm_seq = Arc::new(AtomicU64::new(1));
    let term_seq = Arc::new(AtomicU64::new(1));
    let shutdown_requested = Arc::new(AtomicBool::new(false));

    let notif_terms = terminals.clone();
    let notif_tool_names = tool_names.clone();
    let notif_cfg_bool = config_is_bool.clone();
    let notif_mode = last_confirmed_mode.clone();
    let notif_cfg_last = last_confirmed_config.clone();
    let notif_tx = event_tx.clone();

    let perm_map = pending_perms.clone();
    let perm_auto = session_auto_approve.clone();
    let perm_counter = perm_seq.clone();
    let perm_tx = event_tx.clone();

    let allow_host_fs_term = ctx_effective.allow_host_fs_and_terminal;
    let fs_read_root = effective_workspace_root.clone();
    let fs_write_root = effective_workspace_root.clone();
    let fs_write_ro = ctx_effective.read_only.clone();

    let term_create_root = effective_workspace_root.clone();
    let term_create_ro = ctx_effective.read_only.clone();
    let term_create_map = terminals.clone();
    let term_create_counter = term_seq.clone();
    let term_out_map = terminals.clone();
    let term_wait_map = terminals.clone();
    let term_kill_map = terminals.clone();
    let term_rel_map = terminals.clone();

    let cfg_owned = config.clone();
    let ctx_owned = ctx_effective;
    let cmd_rx_c = cmd_rx.clone();
    let ev_tx_c = event_tx.clone();
    let perms_for_loop = pending_perms.clone();
    let auto_for_loop = session_auto_approve.clone();
    let shutdown_flag = shutdown_requested.clone();
    let in_flight_loop = in_flight_prompt.clone();
    let cfg_bool_loop = config_is_bool.clone();
    let last_mode_loop = last_confirmed_mode.clone();
    let last_model_loop = last_confirmed_model.clone();
    let last_cfg_loop = last_confirmed_config.clone();

    let mut shut_rx = shutdown_rx.clone();
    let sdk_fut = Client
        .v1()
        .name("seistect-gpui")
        .on_receive_notification(
            async move |notification: SessionNotification, _cx| {
                handle_session_notification(
                    notification,
                    &notif_terms,
                    &notif_tool_names,
                    &notif_cfg_bool,
                    &notif_mode,
                    &notif_cfg_last,
                    &notif_tx,
                );
                Ok(())
            },
            agent_client_protocol::on_receive_notification!(),
        )
        .on_receive_request(
            async move |req: RequestPermissionRequest, responder, _cx| {
                let tool_name = req
                    .tool_call
                    .fields
                    .title
                    .or(req.tool_call.fields.name)
                    .unwrap_or_else(|| "ACP Tool".into());
                let tool_kind = req.tool_call.fields.kind;
                let arguments = req
                    .tool_call
                    .fields
                    .raw_input
                    .unwrap_or_else(|| json!({}));

                let mut allow_once_id = None;
                let mut allow_always_id = None;
                let mut reject_id = None;
                for opt in &req.options {
                    match opt.kind {
                        PermissionOptionKind::AllowOnce => {
                            allow_once_id = Some(opt.option_id.clone());
                        }
                        PermissionOptionKind::AllowAlways => {
                            allow_always_id = Some(opt.option_id.clone());
                        }
                        PermissionOptionKind::RejectOnce | PermissionOptionKind::RejectAlways => {
                            if reject_id.is_none() {
                                reject_id = Some(opt.option_id.clone());
                            }
                        }
                        _ => {}
                    }
                }

                // Hard Interpreter Sandbox Guard: ALWAYS reject host coding / file-edit / shell
                // tools when `allow_host_fs_and_terminal` is false — even if auto-approve is on!
                if !allow_host_fs_term
                    && is_blocked_host_coding_tool(&tool_name, tool_kind, &arguments)
                {
                    let _ = perm_tx.send_blocking(ChatEvent::Status(format!(
                        "Blocked host coding/shell tool '{tool_name}' (SeisTect Interpreter Sandbox — use seistect_* MCP tools only)."
                    )));
                    let outcome = match reject_id {
                        Some(id) => RequestPermissionOutcome::Selected(
                            SelectedPermissionOutcome::new(id),
                        ),
                        None => RequestPermissionOutcome::Cancelled,
                    };
                    return responder.respond(RequestPermissionResponse::new(outcome));
                }

                if perm_auto.load(Ordering::SeqCst) {
                    let chosen = allow_once_id.or(allow_always_id);
                    let outcome = match chosen {
                        Some(id) => RequestPermissionOutcome::Selected(
                            SelectedPermissionOutcome::new(id),
                        ),
                        None => RequestPermissionOutcome::Cancelled,
                    };
                    return responder.respond(RequestPermissionResponse::new(outcome));
                }

                let req_id = format!("acp-perm-{}", perm_counter.fetch_add(1, Ordering::Relaxed));
                if let Ok(mut map) = perm_map.lock() {
                    map.insert(
                        req_id.clone(),
                        PendingAcpPermission {
                            responder,
                            allow_once_id,
                            allow_always_id,
                            reject_id,
                        },
                    );
                }
                let _ = perm_tx.send_blocking(ChatEvent::PermissionRequested {
                    request_id: req_id,
                    tool_name: tool_name.clone(),
                    summary: format!("Allow `{tool_name}`?"),
                    arguments,
                });
                Ok(())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: ReadTextFileRequest, responder, _cx| {
                if !allow_host_fs_term {
                    return responder.respond_with_internal_error(
                        "SeisTect Interpreter Sandbox: host fs/read_text_file is disabled. Use seistect_* MCP tools only."
                            .to_string(),
                    );
                }
                let full_path = match resolve_acp_fs_path(&fs_read_root, &req.path) {
                    Ok(p) => p,
                    Err(e) => return responder.respond_with_internal_error(e),
                };
                match std::fs::read_to_string(&full_path) {
                    Ok(content) => {
                        let line = req.line.map(|n| n.saturating_sub(1) as usize);
                        let limit = req.limit.map(|n| n as usize);
                        let sliced = if line.is_some() || limit.is_some() {
                            let start = line.unwrap_or(0);
                            let lines: Vec<&str> = content.lines().collect();
                            let end = limit
                                .map(|l| start.saturating_add(l).min(lines.len()))
                                .unwrap_or(lines.len());
                            if start >= lines.len() {
                                String::new()
                            } else {
                                lines[start..end].join("\n")
                            }
                        } else {
                            content
                        };
                        responder.respond(ReadTextFileResponse::new(sliced))
                    }
                    Err(e) => responder.respond_with_internal_error(format!(
                        "Failed to read {}: {e}",
                        full_path.display()
                    )),
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: WriteTextFileRequest, responder, _cx| {
                if !allow_host_fs_term {
                    return responder.respond_with_internal_error(
                        "SeisTect Interpreter Sandbox: host fs/write_text_file is disabled. Never edit source code — use seistect_* MCP tools only."
                            .to_string(),
                    );
                }
                if fs_write_ro.load(Ordering::SeqCst) {
                    return responder.respond_with_internal_error(
                        "Desktop workspace is in Read-Only Lock — fs/write_text_file is blocked."
                            .to_string(),
                    );
                }
                let full_path = match resolve_acp_fs_path(&fs_write_root, &req.path) {
                    Ok(p) => p,
                    Err(e) => return responder.respond_with_internal_error(e),
                };
                if let Some(parent) = full_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    let _ = std::fs::create_dir_all(parent);
                }
                match std::fs::write(&full_path, &req.content) {
                    Ok(()) => responder.respond(WriteTextFileResponse::new()),
                    Err(e) => responder.respond_with_internal_error(format!(
                        "Failed to write {}: {e}",
                        full_path.display()
                    )),
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: CreateTerminalRequest, responder, _cx| {
                if !allow_host_fs_term {
                    return responder.respond_with_internal_error(
                        "SeisTect Interpreter Sandbox: host terminal/create is disabled. Never run shell/build commands — use seistect_* MCP tools only."
                            .to_string(),
                    );
                }
                if term_create_ro.load(Ordering::SeqCst) {
                    return responder.respond_with_internal_error(
                        "Desktop workspace is in Read-Only Lock — terminal/create is blocked."
                            .to_string(),
                    );
                }
                let cwd = match req.cwd.as_deref() {
                    Some(p) => match resolve_acp_fs_path(&term_create_root, p) {
                        Ok(resolved) => resolved,
                        Err(e) => return responder.respond_with_internal_error(e),
                    },
                    None => term_create_root.clone(),
                };
                let env_pairs: Vec<(String, String)> = req
                    .env
                    .iter()
                    .map(|e| (e.name.clone(), e.value.clone()))
                    .collect();
                let byte_limit = req.output_byte_limit.unwrap_or(65_536) as usize;
                let cmd_display = if req.args.is_empty() {
                    req.command.clone()
                } else {
                    format!("{} {}", req.command, req.args.join(" "))
                };
                let cmd = build_command(&req.command, &req.args, Some(&cwd), &env_pairs);
                match ManagedChild::spawn_piped(cmd) {
                    Ok(mut child) => {
                        let tid = format!(
                            "term-{}",
                            term_create_counter.fetch_add(1, Ordering::Relaxed)
                        );
                        let output = Arc::new(Mutex::new(String::new()));
                        let truncated = Arc::new(AtomicBool::new(false));
                        let exit_state = Arc::new((Mutex::new(None::<i32>), Condvar::new()));

                        let out_handle = child.take_stdout().and_then(|mut stdout| {
                            let out_buf = output.clone();
                            let trunc_ref = truncated.clone();
                            std::thread::Builder::new()
                                .name("seistect-term-out".into())
                                .spawn(move || {
                                    let mut chunk = [0u8; 4096];
                                    while let Ok(n) = stdout.read(&mut chunk) {
                                        if n == 0 {
                                            break;
                                        }
                                        append_bounded_terminal_output(
                                            &out_buf,
                                            &trunc_ref,
                                            &chunk[..n],
                                            byte_limit,
                                        );
                                    }
                                })
                                .ok()
                        });
                        let err_handle = child.take_stderr().and_then(|mut stderr| {
                            let out_buf = output.clone();
                            let trunc_ref = truncated.clone();
                            std::thread::Builder::new()
                                .name("seistect-term-err".into())
                                .spawn(move || {
                                    let mut chunk = [0u8; 4096];
                                    while let Ok(n) = stderr.read(&mut chunk) {
                                        if n == 0 {
                                            break;
                                        }
                                        append_bounded_terminal_output(
                                            &out_buf,
                                            &trunc_ref,
                                            &chunk[..n],
                                            byte_limit,
                                        );
                                    }
                                })
                                .ok()
                        });

                        let term = Arc::new(ManagedTerminal {
                            id: tid.clone(),
                            command_display: cmd_display,
                            child: Mutex::new(Some(child)),
                            output,
                            truncated,
                            exit_state: exit_state.clone(),
                        });

                        let term_wait = term.clone();
                        let _ = std::thread::Builder::new()
                            .name("seistect-term-wait".into())
                            .spawn(move || {
                                let code = loop {
                                    let status = {
                                        let mut g = match term_wait.child.lock() {
                                            Ok(g) => g,
                                            Err(_) => break -1,
                                        };
                                        match g.as_mut() {
                                            Some(c) => match c.try_wait() {
                                                Ok(Some(st)) => Some(st.code().unwrap_or(0)),
                                                Ok(None) => None,
                                                Err(_) => Some(-1),
                                            },
                                            None => Some(-1),
                                        }
                                    };
                                    if let Some(code) = status {
                                        break code;
                                    }
                                    std::thread::sleep(std::time::Duration::from_millis(25));
                                };
                                // Ensure stdout & stderr pipes are fully drained before signaling exit.
                                if let Some(h) = out_handle {
                                    let _ = h.join();
                                }
                                if let Some(h) = err_handle {
                                    let _ = h.join();
                                }
                                let (lock, cvar) = &*term_wait.exit_state;
                                if let Ok(mut eg) = lock.lock() {
                                    if eg.is_none() {
                                        *eg = Some(code);
                                    }
                                    cvar.notify_all();
                                }
                            });

                        if let Ok(mut map) = term_create_map.lock() {
                            map.insert(tid.clone(), term);
                        }
                        responder.respond(CreateTerminalResponse::new(tid))
                    }
                    Err(e) => responder.respond_with_internal_error(format!(
                        "Failed to create terminal '{}': {e}",
                        req.command
                    )),
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: TerminalOutputRequest, responder, _cx| {
                let tid = req.terminal_id.to_string();
                let snap = term_out_map
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&tid).map(|t| t.snapshot()));
                match snap {
                    Some((s, truncated)) => {
                        let mut resp = TerminalOutputResponse::new(s.output, truncated);
                        if let Some(code) = s.exit_code {
                            resp = resp
                                .exit_status(TerminalExitStatus::new().exit_code(code.max(0) as u32));
                        }
                        responder.respond(resp)
                    }
                    None => responder.respond_with_internal_error(format!(
                        "Unknown terminalId '{tid}'"
                    )),
                }
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: WaitForTerminalExitRequest, responder, _cx| {
                let tid = req.terminal_id.to_string();
                let term_opt = term_wait_map.lock().ok().and_then(|m| m.get(&tid).cloned());
                let Some(term) = term_opt else {
                    return responder
                        .respond_with_internal_error(format!("Unknown terminalId '{tid}'"));
                };
                // Never block the JSON-RPC reader loop while waiting for terminal exit.
                tokio::task::spawn_blocking(move || {
                    let (lock, cvar) = &*term.exit_state;
                    let code = match lock.lock() {
                        Ok(mut guard) => loop {
                            if let Some(c) = *guard {
                                break c;
                            }
                            match cvar.wait(guard) {
                                Ok(g) => guard = g,
                                Err(_) => break -1,
                            }
                        },
                        Err(_) => -1,
                    };
                    let exit = TerminalExitStatus::new().exit_code(code.max(0) as u32);
                    let _ = responder.respond(WaitForTerminalExitResponse::new(exit));
                });
                Ok(())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: KillTerminalRequest, responder, _cx| {
                let tid = req.terminal_id.to_string();
                if let Ok(map) = term_kill_map.lock()
                    && let Some(term) = map.get(&tid)
                {
                    term.kill();
                }
                responder.respond(KillTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .on_receive_request(
            async move |req: ReleaseTerminalRequest, responder, _cx| {
                let tid = req.terminal_id.to_string();
                if let Ok(mut map) = term_rel_map.lock()
                    && let Some(term) = map.remove(&tid)
                {
                    term.kill();
                }
                responder.respond(ReleaseTerminalResponse::new())
            },
            agent_client_protocol::on_receive_request!(),
        )
        .connect_with(transport, move |connection: ConnectionTo<Agent>| async move {
            let init_req = InitializeRequest::new(ProtocolVersion::V1)
                .client_capabilities(
                    ClientCapabilities::new()
                        .fs(FileSystemCapabilities::new()
                            .read_text_file(allow_host_fs_term)
                            .write_text_file(allow_host_fs_term))
                        .terminal(allow_host_fs_term),
                )
                .client_info(Implementation::new(
                    "seistect-gpui",
                    env!("CARGO_PKG_VERSION"),
                ));

            let init_resp = connection
                .send_request(init_req)
                .block_task()
                .await?;

            let agent_name = init_resp
                .agent_info
                .as_ref()
                .and_then(|a| a.title.clone().or_else(|| Some(a.name.clone())))
                .unwrap_or_else(|| cfg_owned.acp_preset.label().to_string());
            let agent_version = init_resp.agent_info.as_ref().map(|a| a.version.clone());
            let supports_images = init_resp.agent_capabilities.prompt_capabilities.image;
            let supports_http_mcp = init_resp.agent_capabilities.mcp_capabilities.http;

            let _ = ev_tx_c.send_blocking(ChatEvent::AgentInfo {
                name: agent_name.clone(),
                version: agent_version.clone(),
                supports_images,
            });

            let session_id_slot = Arc::new(Mutex::new(SessionId::new("default")));
            let playbook_sent = Arc::new(AtomicBool::new(false));
            if let Err(e) = create_new_session(
                &connection,
                &cfg_owned,
                &ctx_owned,
                supports_http_mcp,
                &session_id_slot,
                &cfg_bool_loop,
                &last_mode_loop,
                &last_model_loop,
                &last_cfg_loop,
                &ev_tx_c,
            )
            .await
            {
                return Err(agent_client_protocol::Error::internal_error().data(e));
            }

            let ver_suffix = agent_version
                .as_deref()
                .map(|v| format!(" v{v}"))
                .unwrap_or_default();
            let transport_tag = if supports_http_mcp && ctx_owned.mcp_http_url.is_some() {
                " · HTTP MCP"
            } else {
                ""
            };
            let _ = ev_tx_c.send_blocking(ChatEvent::Status(format!(
                "{agent_name}{ver_suffix} ready{transport_tag}"
            )));

            let backend_lbl = format!("ACP · {}", cfg_owned.acp_preset.label());
            if let Some(prompt) = initial_prompt {
                let sid = session_id_slot
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| SessionId::new("default"));
                spawn_prompt_turn(
                    connection.clone(),
                    sid,
                    prompt,
                    backend_lbl.clone(),
                    playbook_sent.clone(),
                    in_flight_loop.clone(),
                    ev_tx_c.clone(),
                );
            }

            while let Ok(cmd) = cmd_rx_c.recv().await {
                match cmd {
                    AcpWorkerCmd::Shutdown => {
                        shutdown_flag.store(true, Ordering::SeqCst);
                        cancel_pending_permissions(&perms_for_loop);
                        break;
                    }
                    AcpWorkerCmd::Connect => {}
                    AcpWorkerCmd::Cancel => {
                        cancel_pending_permissions(&perms_for_loop);
                        let sid = session_id_slot
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| SessionId::new("default"));
                        let _ = connection.send_notification(CancelNotification::new(sid));
                    }
                    AcpWorkerCmd::NewSession => {
                        cancel_pending_permissions(&perms_for_loop);
                        playbook_sent.store(false, Ordering::SeqCst);
                        if let Err(err) = create_new_session(
                            &connection,
                            &cfg_owned,
                            &ctx_owned,
                            supports_http_mcp,
                            &session_id_slot,
                            &cfg_bool_loop,
                            &last_mode_loop,
                            &last_model_loop,
                            &last_cfg_loop,
                            &ev_tx_c,
                        )
                        .await
                        {
                            let _ = ev_tx_c.send_blocking(ChatEvent::Error(err));
                            break;
                        } else {
                            let _ = ev_tx_c
                                .send_blocking(ChatEvent::Status("New ACP session ready".into()));
                        }
                    }
                    AcpWorkerCmd::SetMode(mode_id) => {
                        let conn_c = connection.clone();
                        let sid = session_id_slot
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| SessionId::new("default"));
                        let ev = ev_tx_c.clone();
                        let last_mode_ref = last_mode_loop.clone();
                        tokio::spawn(async move {
                            match conn_c
                                .send_request(SetSessionModeRequest::new(sid, mode_id.clone()))
                                .block_task()
                                .await
                            {
                                Ok(_) => {
                                    if let Ok(mut g) = last_mode_ref.lock() {
                                        *g = Some(mode_id.clone());
                                    }
                                    let _ = ev.send_blocking(ChatEvent::ModeChanged(mode_id));
                                }
                                Err(e) => {
                                    let _ = ev.send_blocking(ChatEvent::Status(format!(
                                        "Mode switch failed: {e}"
                                    )));
                                    if let Ok(g) = last_mode_ref.lock()
                                        && let Some(prev) = g.clone()
                                    {
                                        let _ = ev.send_blocking(ChatEvent::ModeChanged(prev));
                                    }
                                }
                            }
                        });
                    }
                    AcpWorkerCmd::SetModel(model_id) => {
                        let conn_c = connection.clone();
                        let sid = session_id_slot
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| SessionId::new("default"));
                        let ev = ev_tx_c.clone();
                        let last_model_ref = last_model_loop.clone();
                        tokio::spawn(async move {
                            let msg = UntypedMessage::new(
                                "session/set_model",
                                json!({ "sessionId": sid.to_string(), "modelId": model_id }),
                            );
                            match msg {
                                Ok(m) => match conn_c.send_request(m).block_task().await {
                                    Ok(_v) => {
                                        if let Ok(mut g) = last_model_ref.lock() {
                                            *g = Some(model_id.clone());
                                        }
                                        let _ = ev.send_blocking(ChatEvent::ModelChanged(
                                            model_id.clone(),
                                        ));
                                        let _ = ev.send_blocking(ChatEvent::Status(format!(
                                            "Model: {model_id}"
                                        )));
                                    }
                                    Err(e) => {
                                        let _ = ev.send_blocking(ChatEvent::Status(format!(
                                            "Model switch failed: {e}"
                                        )));
                                        if let Ok(g) = last_model_ref.lock()
                                            && let Some(prev) = g.clone()
                                        {
                                            let _ = ev.send_blocking(ChatEvent::ModelChanged(prev));
                                        }
                                    }
                                },
                                Err(e) => {
                                    let _ = ev.send_blocking(ChatEvent::Status(format!(
                                        "Model switch failed: {e}"
                                    )));
                                }
                            }
                        });
                    }
                    AcpWorkerCmd::SetConfigOption { config_id, value } => {
                        let conn_c = connection.clone();
                        let sid = session_id_slot
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| SessionId::new("default"));
                        let ev = ev_tx_c.clone();
                        let is_bool = cfg_bool_loop
                            .lock()
                            .ok()
                            .and_then(|m| m.get(&config_id).copied())
                            .unwrap_or(false);
                        let cfg_bool_ref = cfg_bool_loop.clone();
                        let last_cfg_ref = last_cfg_loop.clone();
                        tokio::spawn(async move {
                            let val = if is_bool {
                                SessionConfigOptionValue::boolean(value == "true")
                            } else {
                                SessionConfigOptionValue::value_id(value)
                            };
                            match conn_c
                                .send_request(SetSessionConfigOptionRequest::new(
                                    sid, config_id, val,
                                ))
                                .block_task()
                                .await
                            {
                                Ok(res) => {
                                    let groups = convert_config_options(&res.config_options);
                                    if !groups.is_empty() {
                                        record_config_metadata(&groups, &cfg_bool_ref, &last_cfg_ref);
                                        let _ = ev.send_blocking(ChatEvent::ConfigOptionsUpdated(
                                            groups,
                                        ));
                                    }
                                }
                                Err(e) => {
                                    let _ = ev.send_blocking(ChatEvent::Status(format!(
                                        "Config option failed: {e}"
                                    )));
                                    if let Ok(g) = last_cfg_ref.lock()
                                        && !g.is_empty()
                                    {
                                        let _ = ev.send_blocking(ChatEvent::ConfigOptionsUpdated(
                                            g.clone(),
                                        ));
                                    }
                                }
                            }
                        });
                    }
                    AcpWorkerCmd::PermissionReply {
                        request_id,
                        decision,
                    } => {
                        if let Ok(mut map) = perms_for_loop.lock()
                            && let Some(perm) = map.remove(&request_id)
                        {
                            let chosen = match decision {
                                PermissionDecision::AllowOnce => {
                                    perm.allow_once_id.or(perm.allow_always_id)
                                }
                                PermissionDecision::AllowSession => {
                                    auto_for_loop.store(true, Ordering::SeqCst);
                                    perm.allow_always_id.or(perm.allow_once_id)
                                }
                                PermissionDecision::Deny => perm.reject_id,
                            };
                            let outcome = match chosen {
                                Some(id) => RequestPermissionOutcome::Selected(
                                    SelectedPermissionOutcome::new(id),
                                ),
                                None => RequestPermissionOutcome::Cancelled,
                            };
                            let _ = perm
                                .responder
                                .respond(RequestPermissionResponse::new(outcome));
                        }
                    }
                    AcpWorkerCmd::Prompt(prompt) => {
                        let sid = session_id_slot
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| SessionId::new("default"));
                        spawn_prompt_turn(
                            connection.clone(),
                            sid,
                            prompt,
                            backend_lbl.clone(),
                            playbook_sent.clone(),
                            in_flight_loop.clone(),
                            ev_tx_c.clone(),
                        );
                    }
                }
            }

            Ok(())
        });

    let sdk_res = tokio::select! {
        res = sdk_fut => res,
        _ = shut_rx.wait_for(|&v| v) => {
            shutdown_requested.store(true, Ordering::SeqCst);
            Ok(())
        }
    };

    // Clean up any pending permissions, spawned terminals, and the ACP child process tree.
    cancel_pending_permissions(&pending_perms);
    if let Ok(mut map) = terminals.lock() {
        for (_, term) in map.drain() {
            term.kill();
        }
    }
    child.kill_tree();

    let was_in_flight = in_flight_prompt.swap(false, Ordering::SeqCst);

    if shutdown_requested.load(Ordering::SeqCst) {
        if was_in_flight {
            let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                finish_reason: "cancelled".into(),
            });
        }
        return Ok(true);
    }

    match sdk_res {
        Ok(()) => {
            if was_in_flight {
                let _ = event_tx.send_blocking(ChatEvent::Error(
                    "ACP harness exited while a prompt was in progress".into(),
                ));
                let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                    finish_reason: "error".into(),
                });
            }
            Ok(false)
        }
        Err(err) => {
            let tail = stderr_tail
                .lock()
                .map(|v| v.join(" | "))
                .unwrap_or_default();
            let msg = if tail.is_empty() {
                format!("ACP session ended: {err}")
            } else {
                format!("ACP session ended: {err} ({tail})")
            };
            if was_in_flight {
                let _ = event_tx.send_blocking(ChatEvent::Error(msg.clone()));
                let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                    finish_reason: "error".into(),
                });
            }
            Err(msg)
        }
    }
}

async fn run_acp_worker(
    config: ChatConfig,
    ctx: AcpLaunchContext,
    cmd_rx: async_channel::Receiver<AcpWorkerCmd>,
    event_tx: async_channel::Sender<ChatEvent>,
    shutdown_rx: &mut tokio::sync::watch::Receiver<bool>,
) {
    while !*shutdown_rx.borrow() {
        let cmd = tokio::select! {
            res = cmd_rx.recv() => match res {
                Ok(c) => c,
                Err(_) => break,
            },
            _ = shutdown_rx.wait_for(|&v| v) => break,
        };
        match cmd {
            AcpWorkerCmd::Shutdown => break,
            AcpWorkerCmd::Connect => {
                match run_acp_session(&config, &ctx, None, &cmd_rx, &event_tx, shutdown_rx).await {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(err) => {
                        if !*shutdown_rx.borrow() {
                            let _ = event_tx.send_blocking(ChatEvent::Status(err));
                        }
                    }
                }
            }
            AcpWorkerCmd::Prompt(prompt) => {
                match run_acp_session(&config, &ctx, Some(prompt), &cmd_rx, &event_tx, shutdown_rx)
                    .await
                {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(err) => {
                        if !*shutdown_rx.borrow() {
                            let _ = event_tx.send_blocking(ChatEvent::Error(err));
                            let _ = event_tx.send_blocking(ChatEvent::TurnFinished {
                                finish_reason: "error".into(),
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::config::AcpPreset;

    #[test]
    fn acp_presets_include_opencode_and_resolve_pi_via_npx_fallback() {
        assert_eq!(
            AcpPreset::OpenCode.default_command_and_args(),
            ("opencode", vec!["acp".into()])
        );
        assert_eq!(
            AcpPreset::PiAcp.npx_fallback_args(),
            Some(vec!["-y".into(), "pi-acp".into()])
        );
        if which::which("npx").is_ok() {
            let (cmd, args, _) = AcpPreset::PiAcp.resolve_launch().expect("PiAcp resolves");
            assert!(cmd == "pi-acp" || (cmd == "npx" && args.contains(&"pi-acp".to_string())));
        }
    }

    #[test]
    fn acp_backend_full_native_protocol_modes_plan_commands_fs_terminal_diff_permission() {
        let python = crate::process::resolve_executable("python3");
        if !python.is_file() {
            return;
        }
        let mock_acp = r#"
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def recv_reply():
    line = sys.stdin.readline()
    return json.loads(line)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    rid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        caps = msg["params"].get("clientCapabilities", {})
        assert caps["fs"]["readTextFile"] is True
        assert caps["terminal"] is True
        send({"jsonrpc":"2.0","id":rid,"result":{
            "protocolVersion":1,
            "agentInfo":{"name":"mock-opencode","title":"Mock OpenCode","version":"1.2.3"},
            "agentCapabilities":{"promptCapabilities":{"image":True}}
        }})
    elif method == "session/new":
        send({"jsonrpc":"2.0","id":rid,"result":{
            "sessionId":"sess-99",
            "modes":{"currentModeId":"build","availableModes":[{"id":"build","name":"Build"},{"id":"plan","name":"Plan"}]},
            "models":{"currentModelId":"claude-sonnet","availableModels":[{"modelId":"claude-sonnet","name":"Claude Sonnet"}]}
        }})
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"sess-99","update":{
            "sessionUpdate":"available_commands_update",
            "availableCommands":[{"name":"compact","description":"Compact session history"}]
        }}})
    elif method == "session/set_mode":
        send({"jsonrpc":"2.0","id":rid,"result":{}})
    elif method == "session/prompt":
        sid = msg["params"]["sessionId"]
        # 1. Emit plan
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":sid,"update":{
            "sessionUpdate":"plan",
            "entries":[{"content":"Read Cargo.toml","priority":"high","status":"in_progress"},{"content":"Run shell check","priority":"medium","status":"pending"}]
        }}})
        # 2. Exercise client fs/read_text_file
        send({"jsonrpc":"2.0","id":"fs-1","method":"fs/read_text_file","params":{"sessionId":sid,"path":"Cargo.toml","line":1,"limit":3}})
        fs_resp = recv_reply()
        assert "workspace" in fs_resp["result"]["content"]
        # 3. Exercise client terminal/create + wait_for_exit + output
        send({"jsonrpc":"2.0","id":"term-1","method":"terminal/create","params":{"sessionId":sid,"command":"echo","args":["hello_from_acp_term"]}})
        tid = recv_reply()["result"]["terminalId"]
        send({"jsonrpc":"2.0","id":"term-2","method":"terminal/wait_for_exit","params":{"sessionId":sid,"terminalId":tid}})
        wait_r = recv_reply()["result"]
        assert wait_r["exitCode"] == 0
        # 4. Emit tool_call + diff + terminal content update
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":sid,"update":{
            "sessionUpdate":"tool_call",
            "toolCallId":"tc-1",
            "title":"Edit kernel",
            "kind":"edit",
            "locations":[{"path":"mojo/seis_kernels.mojo","line":10}],
            "rawInput":{"path":"mojo/seis_kernels.mojo"}
        }}})
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":sid,"update":{
            "sessionUpdate":"tool_call_update",
            "toolCallId":"tc-1",
            "title":"Edit kernel",
            "status":"completed",
            "content":[
                {"type":"diff","path":"mojo/seis_kernels.mojo","oldText":"let a = 1","newText":"let a = 2"},
                {"type":"terminal","terminalId":tid}
            ]
        }}})
        # 5. Request permission bidirectionally
        send({"jsonrpc":"2.0","id":"perm-1","method":"session/request_permission","params":{
            "sessionId":sid,
            "toolCall":{"toolCallId":"tc-2","title":"seistect_track_horizon","rawInput":{"name":"Top"}},
            "options":[{"optionId":"opt_allow","name":"Allow","kind":"allow_once"},{"optionId":"opt_deny","name":"Deny","kind":"reject_once"}]
        }})
        chosen = recv_reply()["result"]["outcome"]["optionId"]
        send({"jsonrpc":"2.0","method":"session/update","params":{"sessionId":sid,"update":{
            "sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"Done via " + chosen}
        }}})
        send({"jsonrpc":"2.0","id":rid,"result":{"stopReason":"end_turn"}})
"#;

        let mut cfg = ChatConfig::default();
        cfg.acp_preset = AcpPreset::Custom;
        cfg.acp_command = "python3".into();
        cfg.acp_args = vec!["-u".into(), "-c".into(), mock_acp.into()];
        cfg.auto_approve_mutating = false;

        let ws = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let ctx = AcpLaunchContext {
            workspace_root: ws,
            bridge_env: vec![("SEISTECT_LIVE_SOCK".into(), "/tmp/test.sock".into())],
            read_only: Arc::new(AtomicBool::new(false)),
            mcp_http_url: None,
            mcp_http_token: None,
            allow_host_fs_and_terminal: true,
        };

        let backend = AcpHarnessBackend::spawn(cfg, ctx);
        let rx = backend.events();

        let mut saw_agent_info = false;
        let mut saw_modes = false;
        let mut saw_commands = false;
        while let Ok(ev) = rx.recv_blocking() {
            match ev {
                ChatEvent::AgentInfo { name, .. } => {
                    assert_eq!(name, "Mock OpenCode");
                    saw_agent_info = true;
                }
                ChatEvent::SessionCapabilities { modes, models, .. } => {
                    assert_eq!(modes.len(), 2);
                    assert_eq!(models.len(), 1);
                    saw_modes = true;
                }
                ChatEvent::CommandsUpdated(cmds) => {
                    assert_eq!(cmds[0].name, "compact");
                    saw_commands = true;
                }
                ChatEvent::Error(e) => panic!("init error: {e}"),
                _ => {}
            }
            if saw_agent_info && saw_modes && saw_commands {
                break;
            }
        }
        assert!(saw_agent_info && saw_modes && saw_commands);

        backend
            .send_prompt(UserPrompt {
                text: "Test full ACP".into(),
                context_summary: Some("F3".into()),
                images: Vec::new(),
            })
            .unwrap();

        let mut saw_plan = false;
        let mut saw_diff = false;
        let mut saw_terminal = false;
        let mut saw_perm = false;
        let mut text = String::new();

        while let Ok(ev) = rx.recv_blocking() {
            match ev {
                ChatEvent::PlanUpdated(entries) => {
                    assert_eq!(entries.len(), 2);
                    saw_plan = true;
                }
                ChatEvent::ToolCallUpdated(upd) => {
                    if !upd.diffs.is_empty() {
                        assert_eq!(upd.diffs[0].path, "mojo/seis_kernels.mojo");
                        saw_diff = true;
                    }
                    if let Some(t) = upd.terminal {
                        assert!(t.output.contains("hello_from_acp_term"));
                        saw_terminal = true;
                    }
                }
                ChatEvent::PermissionRequested { request_id, .. } => {
                    saw_perm = true;
                    backend.resolve_permission(&request_id, PermissionDecision::AllowOnce);
                }
                ChatEvent::TextDelta(t) => text.push_str(&t),
                ChatEvent::TurnFinished { finish_reason } => {
                    assert_eq!(finish_reason, "end_turn");
                    break;
                }
                ChatEvent::Error(e) => panic!("turn error: {e}"),
                _ => {}
            }
        }

        assert!(saw_plan && saw_diff && saw_terminal && saw_perm);
        assert_eq!(text, "Done via opt_allow");
    }

    #[test]
    fn acp_fs_sandbox_rejects_traversal_outside_workspace() {
        let ws = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        assert!(resolve_acp_fs_path(&ws, Path::new("Cargo.toml")).is_ok());
        assert!(resolve_acp_fs_path(&ws, Path::new("../../etc/passwd")).is_err());
        assert!(resolve_acp_fs_path(&ws, Path::new("/etc/passwd")).is_err());
    }

    #[test]
    fn acp_interpreter_sandbox_blocks_code_edits_and_bash_even_with_auto_approve() {
        // 1. Direct unit checks for workspace sanitization and tool filter
        let repo_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let safe_ws = sanitize_acp_interpreter_workspace(&repo_root);
        assert_ne!(
            safe_ws, repo_root,
            "ACP interpreter sandbox must redirect away from Rust source repo"
        );
        assert!(
            !safe_ws.join("Cargo.toml").exists(),
            "sanitized ACP workspace must not expose Cargo.toml"
        );

        assert!(is_blocked_host_coding_tool(
            "Edit",
            Some(ToolKind::Edit),
            &json!({"file_path": "crates/seis-runtime/src/builtin_ops.rs"})
        ));
        assert!(is_blocked_host_coding_tool(
            "Bash",
            Some(ToolKind::Execute),
            &json!({"command": "cargo build"})
        ));
        assert!(is_blocked_host_coding_tool(
            "write_file",
            None,
            &json!({"path": "foo.rs"})
        ));
        assert!(!is_blocked_host_coding_tool(
            "seistect_run_operator",
            Some(ToolKind::Edit),
            &json!({"operator_id": "seis.rgt.unflatten_volume"})
        ));
        assert!(!is_blocked_host_coding_tool(
            "mcp__seistect__seistect_list_workspace",
            None,
            &json!({})
        ));

        // 2. End-to-end mock ACP protocol verification in locked-down Interpreter Sandbox mode
        //    with `auto_approve_mutating = true` (verifies Edit/Bash/fs/terminal are STILL rejected!).
        let mock_sandbox_acp = r#"
import json, os, sys
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
def recv():
    line = sys.stdin.readline()
    return json.loads(line) if line else None

sid = "sandbox-sess-1"
while True:
    msg = recv()
    if msg is None:
        break
    m = msg.get("method")
    rid = msg.get("id")
    if m == "initialize":
        caps = msg["params"].get("clientCapabilities", {})
        fs_caps = caps.get("fs", {})
        assert fs_caps.get("writeTextFile") is False, f"writeTextFile must be False: {caps}"
        assert fs_caps.get("readTextFile") is False, f"readTextFile must be False: {caps}"
        assert caps.get("terminal") is False, f"terminal must be False: {caps}"
        send({"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":1,"agentInfo":{"name":"Mock DeepSeek","version":"1.0"}}})
    elif m == "session/new":
        cwd = msg["params"].get("cwd", "")
        assert not os.path.exists(os.path.join(cwd, "Cargo.toml")), f"session cwd leaked repo: {cwd}"
        send({"jsonrpc":"2.0","id":rid,"result":{"sessionId":sid}})
    elif m == "session/prompt":
        # Attempt fs/write_text_file -> MUST fail with error
        send({"jsonrpc":"2.0","id":"w1","method":"fs/write_text_file","params":{"sessionId":sid,"path":"hack.rs","content":"bad"}})
        rw = recv()
        assert "error" in rw, f"expected fs/write_text_file rejection, got {rw}"

        # Attempt terminal/create -> MUST fail with error
        send({"jsonrpc":"2.0","id":"t1","method":"terminal/create","params":{"sessionId":sid,"command":"echo","args":["hi"]}})
        rt = recv()
        assert "error" in rt, f"expected terminal/create rejection, got {rt}"

        # Attempt permission request for host Edit tool -> MUST be rejected even with auto_approve!
        send({"jsonrpc":"2.0","id":"p1","method":"session/request_permission","params":{
            "sessionId":sid,
            "toolCall":{"toolCallId":"tc-edit","title":"Edit","kind":"edit","rawInput":{"path":"crates/seis-runtime/src/builtin_ops.rs"}},
            "options":[
                {"optionId":"allow-once","name":"Allow","kind":"allow_once"},
                {"optionId":"reject-once","name":"Reject","kind":"reject_once"}
            ]
        }})
        rp1 = recv()
        assert rp1["result"]["outcome"]["optionId"] == "reject-once", f"host Edit must be rejected: {rp1}"

        # Attempt permission request for SeisTect MCP tool -> MUST be allowed with auto_approve!
        send({"jsonrpc":"2.0","id":"p2","method":"session/request_permission","params":{
            "sessionId":sid,
            "toolCall":{"toolCallId":"tc-mcp","title":"seistect_run_operator","kind":"other","rawInput":{"operator_id":"seis.rgt.transform_objects"}},
            "options":[
                {"optionId":"allow-once","name":"Allow","kind":"allow_once"},
                {"optionId":"reject-once","name":"Reject","kind":"reject_once"}
            ]
        }})
        rp2 = recv()
        assert rp2["result"]["outcome"]["optionId"] == "allow-once", f"SeisTect MCP tool must be allowed: {rp2}"

        send({"jsonrpc":"2.0","id":rid,"result":{"stopReason":"end_turn"}})
"#;

        let mut cfg = ChatConfig::default();
        cfg.acp_preset = AcpPreset::Custom;
        cfg.acp_command = "python3".into();
        cfg.acp_args = vec!["-u".into(), "-c".into(), mock_sandbox_acp.into()];
        cfg.auto_approve_mutating = true;

        let ctx = AcpLaunchContext {
            workspace_root: repo_root,
            bridge_env: vec![],
            read_only: Arc::new(AtomicBool::new(false)),
            mcp_http_url: None,
            mcp_http_token: None,
            allow_host_fs_and_terminal: false,
        };

        let backend = AcpHarnessBackend::spawn(cfg, ctx);
        let rx = backend.events();
        while let Ok(ev) = rx.recv_blocking() {
            if matches!(ev, ChatEvent::Status(ref s) if s.contains("ready")) {
                break;
            }
            if let ChatEvent::Error(e) = ev {
                panic!("Sandbox ACP init failed: {e}");
            }
        }
        backend
            .send_prompt(crate::chat::UserPrompt {
                text: "Use shifts calculated from seismic volume".into(),
                context_summary: None,
                images: vec![],
            })
            .expect("send sandbox prompt");
        let mut saw_block_notice = false;
        let mut finished = false;
        while let Ok(ev) = rx.recv_blocking() {
            match ev {
                ChatEvent::Status(s) if s.contains("Blocked host coding/shell tool") => {
                    saw_block_notice = true;
                }
                ChatEvent::TurnFinished { .. } => {
                    finished = true;
                    break;
                }
                ChatEvent::Error(e) => panic!("Sandbox ACP prompt error: {e}"),
                _ => {}
            }
        }
        assert!(finished, "expected clean sandbox turn completion");
        assert!(saw_block_notice, "expected UI status warning for blocked Edit tool");
    }
}
