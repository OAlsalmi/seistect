//! In-process Native Rust streaming LLM agent backend (`reqwest` + `rustls-tls`).
//!
//! Runs on a dedicated worker thread hosting a Tokio runtime so it never interferes with
//! GPUI's foreground executor, works identically on Windows/Linux/macOS with zero OpenSSL or
//! Node.js dependencies, executes SeisTect's ~38 tools directly in-process via
//! [`LocalCommandExecutor`], and attaches external MCP servers via [`ExternalMcpPool`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use futures::StreamExt;
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::chat::config::{ChatConfig, LlmProvider};
use crate::chat::mcp_client::ExternalMcpPool;
use crate::chat::tools::{
    ProgressiveToolRegistry, ToolSpec, extract_image_from_tool_output, summarize_tool_result,
};
use crate::chat::{
    AgentBackend, ChatEvent, ChatImage, LocalCommandExecutor, PermissionDecision, PlanItem,
    SEISTECT_GEOSCIENCE_PLAYBOOK, UserPrompt,
};
use crate::kernel::SafetyTier;
use crate::mcp::McpServer;

const MAX_TOOL_ROUNDS: usize = 40;

const SEISTECT_SYSTEM_PROMPT: &str = SEISTECT_GEOSCIENCE_PLAYBOOK;

#[derive(Debug, Clone)]
struct LlmToolCall {
    id: String,
    name: String,
    arguments: Value,
}

#[derive(Debug, Clone)]
enum StoredMessage {
    User {
        text: String,
        images: Vec<ChatImage>,
    },
    Assistant {
        text: String,
        tool_calls: Vec<LlmToolCall>,
    },
    ToolResult {
        call_id: String,
        tool_name: String,
        content_json: String,
        image: Option<ChatImage>,
    },
}

enum WorkerCommand {
    Prompt(UserPrompt),
    ClearHistory,
    UpdateConfig(ChatConfig),
    Shutdown,
}

/// Zero-dependency Native Rust streaming agent backend implementing [`AgentBackend`].
pub struct NativeRustBackend {
    cmd_tx: async_channel::Sender<WorkerCommand>,
    event_rx: async_channel::Receiver<ChatEvent>,
    abort_flag: Arc<AtomicBool>,
    pending_perms: Arc<Mutex<HashMap<String, oneshot::Sender<PermissionDecision>>>>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    done: Arc<(Mutex<bool>, Condvar)>,
    label: String,
}

impl NativeRustBackend {
    pub fn spawn(config: ChatConfig, local_executor: LocalCommandExecutor) -> Self {
        Self::spawn_with_read_only(config, local_executor, Arc::new(AtomicBool::new(false)))
    }

    pub fn spawn_with_read_only(
        config: ChatConfig,
        local_executor: LocalCommandExecutor,
        read_only: Arc<AtomicBool>,
    ) -> Self {
        let (cmd_tx, cmd_rx) = async_channel::unbounded::<WorkerCommand>();
        let (event_tx, event_rx) = async_channel::unbounded::<ChatEvent>();
        let abort_flag = Arc::new(AtomicBool::new(false));
        let pending_perms: Arc<Mutex<HashMap<String, oneshot::Sender<PermissionDecision>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_worker = done.clone();

        let label = format!("Native Rust ({})", config.model);
        let abort_clone = abort_flag.clone();
        let perms_clone = pending_perms.clone();

        let _ = std::thread::Builder::new()
            .name("seistect-native-agent".into())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = event_tx.send_blocking(ChatEvent::Error(format!(
                            "Failed to start agent Tokio runtime: {e}"
                        )));
                        let (lock, cvar) = &*done_worker;
                        if let Ok(mut finished) = lock.lock() {
                            *finished = true;
                            cvar.notify_all();
                        }
                        return;
                    }
                };
                rt.block_on(async {
                    tokio::select! {
                        _ = run_native_worker(
                            config,
                            local_executor,
                            read_only,
                            cmd_rx,
                            event_tx,
                            abort_clone,
                            perms_clone,
                        ) => {}
                        _ = shutdown_rx.wait_for(|&v| v) => {}
                    }
                });
                rt.shutdown_timeout(std::time::Duration::from_millis(400));
                let (lock, cvar) = &*done_worker;
                if let Ok(mut finished) = lock.lock() {
                    *finished = true;
                    cvar.notify_all();
                }
            });

        Self {
            cmd_tx,
            event_rx,
            abort_flag,
            pending_perms,
            shutdown_tx,
            done,
            label,
        }
    }

    /// Hot-update LLM/MCP config without restarting the GPUI chat session.
    pub fn update_config(&self, config: ChatConfig) {
        let _ = self.cmd_tx.send_blocking(WorkerCommand::UpdateConfig(config));
    }
}

impl Drop for NativeRustBackend {
    fn drop(&mut self) {
        self.abort_flag.store(true, Ordering::SeqCst);
        if let Ok(mut map) = self.pending_perms.lock() {
            for (_, tx) in map.drain() {
                let _ = tx.send(PermissionDecision::Deny);
            }
        }
        let _ = self.shutdown_tx.send(true);
        let _ = self.cmd_tx.send_blocking(WorkerCommand::Shutdown);
        self.cmd_tx.close();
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

impl AgentBackend for NativeRustBackend {
    fn backend_name(&self) -> &str {
        &self.label
    }

    fn send_prompt(&self, prompt: UserPrompt) -> Result<(), String> {
        self.abort_flag.store(false, Ordering::SeqCst);
        self.cmd_tx
            .send_blocking(WorkerCommand::Prompt(prompt))
            .map_err(|_| "Native agent worker is no longer running".to_string())
    }

    fn resolve_permission(&self, request_id: &str, decision: PermissionDecision) {
        if let Ok(mut map) = self.pending_perms.lock()
            && let Some(tx) = map.remove(request_id)
        {
            let _ = tx.send(decision);
        }
    }

    fn abort(&self) {
        self.abort_flag.store(true, Ordering::SeqCst);
        // Unblock any pending permission prompt as Deny.
        if let Ok(mut map) = self.pending_perms.lock() {
            for (_, tx) in map.drain() {
                let _ = tx.send(PermissionDecision::Deny);
            }
        }
    }

    fn clear_history(&self) {
        let _ = self.cmd_tx.send_blocking(WorkerCommand::ClearHistory);
    }

    fn events(&self) -> async_channel::Receiver<ChatEvent> {
        self.event_rx.clone()
    }
}

const MAX_TOOL_OUTPUT_BYTES: usize = 32 * 1024;

/// Byte-buffered SSE line decoder that preserves multi-byte UTF-8 sequences split across
/// TCP chunks and flushes any final non-newline-terminated line on EOF.
struct SseLineDecoder {
    buf: Vec<u8>,
}

impl SseLineDecoder {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut lines = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut raw: Vec<u8> = self.buf.drain(..=pos).collect();
            raw.pop(); // '\n'
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
            lines.push(String::from_utf8_lossy(&raw).trim().to_string());
        }
        lines
    }

    fn flush_remaining(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let raw = std::mem::take(&mut self.buf);
        let s = String::from_utf8_lossy(&raw).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
}

fn cap_tool_output_json(raw: String) -> String {
    if raw.len() <= MAX_TOOL_OUTPUT_BYTES {
        return raw;
    }
    let cut = raw.floor_char_boundary(MAX_TOOL_OUTPUT_BYTES.saturating_sub(128));
    format!(
        "{}\n... [truncated {} bytes]",
        &raw[..cut],
        raw.len().saturating_sub(cut)
    )
}

/// Strip heavy base64 image payloads from history turns older than the most recent 2 user messages
/// AND compact bulky (>1.5 KB) tool-result JSONs older than the last 6 tool results so long
/// 25-40 round whole-volume interpretation runs stay fast and within token budgets.
fn prune_old_history_images(history: &mut [StoredMessage]) {
    const COMPACT_THRESHOLD_BYTES: usize = 1500;
    const KEEP_RECENT_TOOL_RESULTS: usize = 6;
    let mut user_turns_seen = 0usize;
    let mut tool_results_seen = 0usize;
    for msg in history.iter_mut().rev() {
        match msg {
            StoredMessage::User { images, .. } => {
                user_turns_seen += 1;
                if user_turns_seen > 2 && !images.is_empty() {
                    images.clear();
                }
            }
            StoredMessage::ToolResult {
                tool_name,
                content_json,
                image,
                ..
            } => {
                tool_results_seen += 1;
                if user_turns_seen >= 2 && image.is_some() {
                    *image = None;
                }
                if tool_results_seen > KEEP_RECENT_TOOL_RESULTS
                    && content_json.len() > COMPACT_THRESHOLD_BYTES
                {
                    let orig_bytes = content_json.len();
                    let parsed = serde_json::from_str::<Value>(content_json).unwrap_or(Value::Null);
                    let ok = parsed.get("error").is_none();
                    let summary = summarize_tool_result(tool_name, ok, &parsed);
                    *content_json = json!({
                        "compacted": true,
                        "tool": tool_name,
                        "summary": summary,
                        "original_bytes": orig_bytes,
                    })
                    .to_string();
                }
            }
            StoredMessage::Assistant { .. } => {}
        }
    }
}

fn sanitize_gemini_schema(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "$schema" | "additionalProperties" | "default" | "$defs" | "definitions" | "title"
                ) {
                    continue;
                }
                out.insert(k.clone(), sanitize_gemini_schema(v));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sanitize_gemini_schema).collect()),
        other => other.clone(),
    }
}

async fn run_native_worker(
    mut config: ChatConfig,
    local_executor: LocalCommandExecutor,
    read_only: Arc<AtomicBool>,
    cmd_rx: async_channel::Receiver<WorkerCommand>,
    event_tx: async_channel::Sender<ChatEvent>,
    abort_flag: Arc<AtomicBool>,
    pending_perms: Arc<Mutex<HashMap<String, oneshot::Sender<PermissionDecision>>>>,
) {
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(180))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut history: Vec<StoredMessage> = Vec::new();
    let mut registry = ProgressiveToolRegistry::new(config.load_all_tools);
    let mut mcp_pool = ExternalMcpPool::empty();
    let mut mcp_connected = false;
    let mut session_auto_approve = config.auto_approve_mutating;
    let next_perm_id = AtomicU64::new(1);

    while let Ok(cmd) = cmd_rx.recv().await {
        match cmd {
            WorkerCommand::Shutdown => break,
            WorkerCommand::ClearHistory => {
                history.clear();
                registry = ProgressiveToolRegistry::new(config.load_all_tools);
                mcp_pool = ExternalMcpPool::empty();
                mcp_connected = false;
                let _ = event_tx
                    .send(ChatEvent::Status("Conversation cleared".into()))
                    .await;
            }
            WorkerCommand::UpdateConfig(new_cfg) => {
                let mcp_changed = new_cfg.mcp_servers != config.mcp_servers;
                session_auto_approve = new_cfg.auto_approve_mutating;
                config = new_cfg;
                if mcp_changed {
                    mcp_pool = ExternalMcpPool::empty();
                    mcp_connected = false;
                }
            }
            WorkerCommand::Prompt(prompt) => {
                abort_flag.store(false, Ordering::SeqCst);
                let _ = event_tx
                    .send(ChatEvent::TurnStarted {
                        backend: format!("Native Rust · {}", config.model),
                    })
                    .await;

                // Lazily connect configured external MCP servers on first prompt.
                if !mcp_connected && config.mcp_servers.iter().any(|s| s.enabled) {
                    let _ = event_tx
                        .send(ChatEvent::Status("Connecting external MCP servers…".into()))
                        .await;
                    let (pool, ext_specs, warnings) =
                        ExternalMcpPool::connect_all(&config.mcp_servers).await;
                    mcp_pool = pool;
                    let ext_count = ext_specs.len();
                    registry.set_external_tools(ext_specs);
                    mcp_connected = true;
                    for w in warnings {
                        let _ = event_tx.send(ChatEvent::Status(format!("⚠ {w}"))).await;
                    }
                    if ext_count > 0 {
                        let _ = event_tx
                            .send(ChatEvent::Status(format!(
                                "Connected external MCP servers ({ext_count} tools ready)"
                            )))
                            .await;
                    }
                }

                let mut full_user_text = prompt.text.trim().to_string();
                if let Some(ctx) = prompt.context_summary.as_deref()
                    && !ctx.trim().is_empty()
                {
                    full_user_text = format!("[Live Workspace Context: {ctx}]\n\n{full_user_text}");
                }
                history.push(StoredMessage::User {
                    text: full_user_text,
                    images: prompt.images,
                });
                prune_old_history_images(&mut history);

                let mut finish_reason = "stop".to_string();
                for round in 0..MAX_TOOL_ROUNDS {
                    if abort_flag.load(Ordering::SeqCst) {
                        finish_reason = "aborted".to_string();
                        break;
                    }

                    let active_tools = registry.active_tools();
                    let llm_res = stream_llm_turn(
                        &http,
                        &config,
                        &history,
                        &active_tools,
                        &event_tx,
                        &abort_flag,
                    )
                    .await;

                    let (assistant_text, tool_calls) = match llm_res {
                        Ok(pair) => pair,
                        Err(err) => {
                            // Roll back orphaned user turn on round-0 failure so retry stays valid.
                            if round == 0 && matches!(history.last(), Some(StoredMessage::User { .. }))
                            {
                                history.pop();
                            }
                            let _ = event_tx.send(ChatEvent::Error(err)).await;
                            finish_reason = "error".to_string();
                            break;
                        }
                    };

                    if abort_flag.load(Ordering::SeqCst) {
                        if !assistant_text.is_empty() {
                            history.push(StoredMessage::Assistant {
                                text: assistant_text,
                                tool_calls: Vec::new(),
                            });
                        }
                        finish_reason = "aborted".to_string();
                        break;
                    }

                    history.push(StoredMessage::Assistant {
                        text: assistant_text,
                        tool_calls: tool_calls.clone(),
                    });

                    if tool_calls.is_empty() {
                        break;
                    }

                    // Execute tool calls: run consecutive batches of pure ReadOnly SeisTect calls
                    // concurrently via `futures::future::join_all` (2-3x faster visual recon & QC),
                    // while executing any mutating, UI-navigation, meta, or external MCP call in
                    // strict deterministic order.
                    let mut tc_idx = 0usize;
                    while tc_idx < tool_calls.len() {
                        if abort_flag.load(Ordering::SeqCst) {
                            // Emit synthetic cancelled results for every remaining tool call so
                            // provider history remains valid (Assistant(tool_calls) + matching ToolResults).
                            for rem in &tool_calls[tc_idx..] {
                                history.push(StoredMessage::ToolResult {
                                    call_id: rem.id.clone(),
                                    tool_name: rem.name.clone(),
                                    content_json: json!({"error": "Cancelled by user"}).to_string(),
                                    image: None,
                                });
                            }
                            finish_reason = "aborted".to_string();
                            break;
                        }

                        // Detect a run of >=2 consecutive pure ReadOnly SeisTect calls.
                        let mut ro_batch: Vec<(usize, crate::kernel::AgentCommand)> = Vec::new();
                        let mut scan = tc_idx;
                        while scan < tool_calls.len() {
                            let cand = &tool_calls[scan];
                            let is_meta = cand.name == "seistect_discover_tools"
                                || cand.name == "seistect_update_plan";
                            if is_meta || registry.find_external(&cand.name).is_some() {
                                break;
                            }
                            match McpServer::parse_tool_command(&cand.name, &cand.arguments) {
                                Ok(cmd) if cmd.safety_tier() == SafetyTier::ReadOnly => {
                                    ro_batch.push((scan, cmd));
                                    scan += 1;
                                }
                                _ => break,
                            }
                        }

                        if ro_batch.len() >= 2 {
                            for &(idx, _) in &ro_batch {
                                let tc = &tool_calls[idx];
                                let _ = event_tx
                                    .send(ChatEvent::ToolCallStarted {
                                        call_id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        kind: Some("mcp".to_string()),
                                        arguments: tc.arguments.clone(),
                                        source: "seistect".to_string(),
                                        locations: Vec::new(),
                                    })
                                    .await;
                            }

                            let futs = ro_batch.into_iter().map(|(idx, agent_cmd)| {
                                let exec = local_executor.clone();
                                let name = tool_calls[idx].name.clone();
                                async move {
                                    let res = tokio::task::spawn_blocking(move || {
                                        exec("Native-Agent", agent_cmd)
                                    })
                                    .await;
                                    let outcome = match res {
                                        Ok(Ok(val)) => {
                                            let img = extract_image_from_tool_output(&name, &val);
                                            (true, val, img)
                                        }
                                        Ok(Err(err)) => (false, json!({ "error": err }), None),
                                        Err(e) => (
                                            false,
                                            json!({ "error": format!("Tool task join error: {e}") }),
                                            None,
                                        ),
                                    };
                                    (idx, outcome)
                                }
                            });

                            let results = futures::future::join_all(futs).await;
                            for (idx, (ok, output_val, image)) in results {
                                let tc = &tool_calls[idx];
                                let summary = summarize_tool_result(&tc.name, ok, &output_val);
                                let _ = event_tx
                                    .send(ChatEvent::ToolCallFinished {
                                        call_id: tc.id.clone(),
                                        name: tc.name.clone(),
                                        ok,
                                        summary,
                                        output: output_val.clone(),
                                        image: image.clone(),
                                    })
                                    .await;
                                let content_json = cap_tool_output_json(
                                    serde_json::to_string(&output_val)
                                        .unwrap_or_else(|_| "{}".into()),
                                );
                                history.push(StoredMessage::ToolResult {
                                    call_id: tc.id.clone(),
                                    tool_name: tc.name.clone(),
                                    content_json,
                                    image,
                                });
                            }
                            tc_idx = scan;
                            continue;
                        }

                        let tc = &tool_calls[tc_idx];
                        tc_idx += 1;

                        let is_meta_tool = tc.name == "seistect_discover_tools"
                            || tc.name == "seistect_update_plan";
                        let source = if is_meta_tool {
                            "meta".to_string()
                        } else if let Some(ext) = registry.find_external(&tc.name) {
                            ext.source.clone()
                        } else {
                            "seistect".to_string()
                        };

                        let _ = event_tx
                            .send(ChatEvent::ToolCallStarted {
                                call_id: tc.id.clone(),
                                name: tc.name.clone(),
                                kind: Some("mcp".to_string()),
                                arguments: tc.arguments.clone(),
                                source: source.clone(),
                                locations: Vec::new(),
                            })
                            .await;

                        // Enforce desktop Read-Only Lock for external MCP tools too.
                        if read_only.load(Ordering::SeqCst) && source.starts_with("mcp:") {
                            let blocked = json!({
                                "error": "Read-Only Lock is active: external MCP tools are blocked."
                            });
                            let _ = event_tx
                                .send(ChatEvent::ToolCallFinished {
                                    call_id: tc.id.clone(),
                                    name: tc.name.clone(),
                                    ok: false,
                                    summary: "Blocked by Read-Only Lock".into(),
                                    output: blocked.clone(),
                                    image: None,
                                })
                                .await;
                            history.push(StoredMessage::ToolResult {
                                call_id: tc.id.clone(),
                                tool_name: tc.name.clone(),
                                content_json: blocked.to_string(),
                                image: None,
                            });
                            continue;
                        }

                        // Parse once and classify with 4-tier SafetyTier (ReadOnly & UiNavigation
                        // never prompt; DestructiveOrDisk always prompts unless session-approved).
                        let parsed_seistect = if !is_meta_tool && !source.starts_with("mcp:") {
                            Some(McpServer::parse_tool_command(&tc.name, &tc.arguments))
                        } else {
                            None
                        };
                        let needs_perm = if is_meta_tool {
                            false
                        } else if source.starts_with("mcp:") {
                            !session_auto_approve
                        } else if let Some(Ok(ref cmd)) = parsed_seistect {
                            match cmd.safety_tier() {
                                SafetyTier::ReadOnly | SafetyTier::UiNavigation => false,
                                SafetyTier::InterpretationEdit => !session_auto_approve,
                                SafetyTier::DestructiveOrDisk => true,
                            }
                        } else {
                            false
                        };

                        if needs_perm {
                            let req_id = format!(
                                "perm-{}",
                                next_perm_id.fetch_add(1, Ordering::Relaxed)
                            );
                            let (tx, rx) = oneshot::channel();
                            if let Ok(mut map) = pending_perms.lock() {
                                map.insert(req_id.clone(), tx);
                            }
                            let _ = event_tx
                                .send(ChatEvent::PermissionRequested {
                                    request_id: req_id.clone(),
                                    tool_name: tc.name.clone(),
                                    summary: format!("Allow tool `{}`?", tc.name),
                                    arguments: tc.arguments.clone(),
                                })
                                .await;
                            let decision = rx.await.unwrap_or(PermissionDecision::Deny);
                            match decision {
                                PermissionDecision::AllowOnce => {}
                                PermissionDecision::AllowSession => {
                                    session_auto_approve = true;
                                }
                                PermissionDecision::Deny => {
                                    let denied = json!({
                                        "error": "User denied permission to run this tool."
                                    });
                                    let _ = event_tx
                                        .send(ChatEvent::ToolCallFinished {
                                            call_id: tc.id.clone(),
                                            name: tc.name.clone(),
                                            ok: false,
                                            summary: "Denied by user".into(),
                                            output: denied.clone(),
                                            image: None,
                                        })
                                        .await;
                                    history.push(StoredMessage::ToolResult {
                                        call_id: tc.id.clone(),
                                        tool_name: tc.name.clone(),
                                        content_json: denied.to_string(),
                                        image: None,
                                    });
                                    continue;
                                }
                            }
                        }

                        // Dispatch tool call
                        let (ok, output_val, image): (bool, Value, Option<ChatImage>) =
                            if tc.name == "seistect_discover_tools" {
                                (true, registry.execute_discover(&tc.arguments), None)
                            } else if tc.name == "seistect_update_plan" {
                                let items: Vec<PlanItem> = tc
                                    .arguments
                                    .get("steps")
                                    .and_then(|v| v.as_array())
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|it| {
                                                let content = it
                                                    .get("content")
                                                    .and_then(|v| v.as_str())?
                                                    .trim()
                                                    .to_string();
                                                if content.is_empty() {
                                                    return None;
                                                }
                                                let status = it
                                                    .get("status")
                                                    .and_then(|v| v.as_str())
                                                    .unwrap_or("pending")
                                                    .to_string();
                                                let priority = it
                                                    .get("priority")
                                                    .and_then(|v| v.as_str())
                                                    .map(ToOwned::to_owned);
                                                Some(PlanItem {
                                                    content,
                                                    status,
                                                    priority,
                                                })
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                let n_done =
                                    items.iter().filter(|i| i.status == "completed").count();
                                let n_total = items.len();
                                let _ = event_tx.send(ChatEvent::PlanUpdated(items)).await;
                                (
                                    true,
                                    json!({
                                        "updated": true,
                                        "step_count": n_total,
                                        "completed": n_done,
                                        "summary": format!("Plan updated ({n_done}/{n_total} completed)")
                                    }),
                                    None,
                                )
                            } else if let Some(ext) = registry.find_external(&tc.name).cloned() {
                                let remote = ext.remote_name.unwrap_or_else(|| tc.name.clone());
                                match mcp_pool
                                    .call_tool(&ext.source, &remote, tc.arguments.clone())
                                    .await
                                {
                                    Ok(out) => (out.ok, out.value, out.image),
                                    Err(err) => (false, json!({ "error": err }), None),
                                }
                            } else {
                                match parsed_seistect.unwrap_or_else(|| {
                                    McpServer::parse_tool_command(&tc.name, &tc.arguments)
                                }) {
                                    Ok(agent_cmd) => {
                                        let exec = local_executor.clone();
                                        let res = tokio::task::spawn_blocking(move || {
                                            exec("Native-Agent", agent_cmd)
                                        })
                                        .await;
                                        match res {
                                            Ok(Ok(val)) => {
                                                let img =
                                                    extract_image_from_tool_output(&tc.name, &val);
                                                (true, val, img)
                                            }
                                            Ok(Err(err)) => {
                                                (false, json!({ "error": err }), None)
                                            }
                                            Err(e) => (
                                                false,
                                                json!({ "error": format!("Tool task join error: {e}") }),
                                                None,
                                            ),
                                        }
                                    }
                                    Err(err) => (false, json!({ "error": err }), None),
                                }
                            };

                        let summary = summarize_tool_result(&tc.name, ok, &output_val);
                        let _ = event_tx
                            .send(ChatEvent::ToolCallFinished {
                                call_id: tc.id.clone(),
                                name: tc.name.clone(),
                                ok,
                                summary,
                                output: output_val.clone(),
                                image: image.clone(),
                            })
                            .await;

                        let content_json = cap_tool_output_json(
                            serde_json::to_string(&output_val).unwrap_or_else(|_| "{}".into()),
                        );
                        history.push(StoredMessage::ToolResult {
                            call_id: tc.id.clone(),
                            tool_name: tc.name.clone(),
                            content_json,
                            image,
                        });
                    }
                    // Compact stale tool payloads between agent rounds to keep multi-round context lean.
                    prune_old_history_images(&mut history);
                }

                let _ = event_tx
                    .send(ChatEvent::TurnFinished { finish_reason })
                    .await;
            }
        }
    }
}

async fn stream_llm_turn(
    http: &reqwest::Client,
    config: &ChatConfig,
    history: &[StoredMessage],
    tools: &[ToolSpec],
    event_tx: &async_channel::Sender<ChatEvent>,
    abort_flag: &Arc<AtomicBool>,
) -> Result<(String, Vec<LlmToolCall>), String> {
    match config.provider {
        LlmProvider::OpenAiCompatible => {
            stream_openai_compatible(http, config, history, tools, event_tx, abort_flag).await
        }
        LlmProvider::Anthropic => {
            stream_anthropic(http, config, history, tools, event_tx, abort_flag).await
        }
        LlmProvider::Gemini => {
            stream_gemini(http, config, history, tools, event_tx, abort_flag).await
        }
    }
}

// ---------------------------------------------------------------------------
// Provider 1: OpenAI-Compatible Chat Completions SSE
// ---------------------------------------------------------------------------

async fn stream_openai_compatible(
    http: &reqwest::Client,
    config: &ChatConfig,
    history: &[StoredMessage],
    tools: &[ToolSpec],
    event_tx: &async_channel::Sender<ChatEvent>,
    abort_flag: &Arc<AtomicBool>,
) -> Result<(String, Vec<LlmToolCall>), String> {
    let base = config.base_url.trim_end_matches('/');
    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };
    let api_key = config.resolved_api_key();

    let mut messages = vec![json!({
        "role": "system",
        "content": SEISTECT_SYSTEM_PROMPT
    })];

    for msg in history {
        match msg {
            StoredMessage::User { text, images } => {
                if images.is_empty() {
                    messages.push(json!({ "role": "user", "content": text }));
                } else {
                    let mut parts = vec![json!({ "type": "text", "text": text })];
                    for img in images {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:{};base64,{}", img.mime_type, img.data_base64)
                            }
                        }));
                    }
                    messages.push(json!({ "role": "user", "content": parts }));
                }
            }
            StoredMessage::Assistant { text, tool_calls } => {
                let mut obj = json!({ "role": "assistant" });
                if !text.is_empty() {
                    obj["content"] = json!(text);
                } else {
                    obj["content"] = Value::Null;
                }
                if !tool_calls.is_empty() {
                    obj["tool_calls"] = json!(tool_calls.iter().map(|tc| json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into())
                        }
                    })).collect::<Vec<_>>());
                }
                messages.push(obj);
            }
            StoredMessage::ToolResult {
                call_id,
                content_json,
                ..
            } => {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content_json
                }));
            }
        }
    }
    // Defer OpenAI tool-result images so we never interleave a `role: "user"` message between
    // parallel `role: "tool"` messages (which OpenAI rejects with HTTP 400).
    let mut final_messages: Vec<Value> = Vec::with_capacity(messages.len() + 2);
    let mut hist_iter = history.iter().peekable();
    // Copy system prompt first
    if let Some(sys) = messages.first() {
        final_messages.push(sys.clone());
    }
    let mut msg_cursor = 1usize;
    let mut deferred_imgs: Vec<(String, ChatImage)> = Vec::new();
    while let Some(h) = hist_iter.next() {
        if msg_cursor < messages.len() {
            final_messages.push(messages[msg_cursor].clone());
            msg_cursor += 1;
        }
        if let StoredMessage::ToolResult {
            call_id,
            image: Some(img),
            ..
        } = h
        {
            deferred_imgs.push((call_id.clone(), img.clone()));
        }
        let next_is_tool = matches!(hist_iter.peek(), Some(StoredMessage::ToolResult { .. }));
        if !next_is_tool && !deferred_imgs.is_empty() {
            let mut parts = vec![json!({ "type": "text", "text": "Visual tool output:" })];
            for (_, img) in deferred_imgs.drain(..) {
                parts.push(json!({
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:{};base64,{}", img.mime_type, img.data_base64)
                    }
                }));
            }
            final_messages.push(json!({ "role": "user", "content": parts }));
        }
    }
    let messages = final_messages;

    let tool_defs: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema
                }
            })
        })
        .collect();

    let mut body = json!({
        "model": config.model,
        "messages": messages,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "stream": true
    });
    if !tool_defs.is_empty() {
        body["tools"] = json!(tool_defs);
    }

    let mut req = http
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .json(&body);
    if !api_key.is_empty() {
        req = req.bearer_auth(&api_key);
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("LLM request to {url} failed: {e}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("LLM API {st}: {err_body}"));
    }

    let mut text_acc = String::new();
    // Indexed partial tool calls accumulated across SSE chunks: idx -> (id, name, args_str)
    let mut partial_calls: HashMap<usize, (String, String, String)> = HashMap::new();
    let mut decoder = SseLineDecoder::new();
    let mut stream = resp.bytes_stream();

    let mut process_openai_line = |line: String| -> Vec<ChatEvent> {
        let mut evs = Vec::new();
        let Some(data) = line.strip_prefix("data:") else {
            return evs;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return evs;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return evs;
        };
        // Emit live token/cache usage telemetry when OpenAI-compatible servers include `usage`.
        if let Some(u) = v.get("usage").and_then(|x| x.as_object()) {
            let prompt_tok = u.get("prompt_tokens").and_then(|x| x.as_u64());
            let comp_tok = u.get("completion_tokens").and_then(|x| x.as_u64());
            let total_tok = u
                .get("total_tokens")
                .and_then(|x| x.as_u64())
                .or_else(|| Some(prompt_tok.unwrap_or(0) + comp_tok.unwrap_or(0)));
            if prompt_tok.is_some() || comp_tok.is_some() {
                evs.push(ChatEvent::UsageUpdated {
                    input_tokens: prompt_tok,
                    output_tokens: comp_tok,
                    context_used: total_tok,
                    context_size: None,
                    cost_usd: None,
                });
            }
        }
        let Some(delta) = v
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("delta"))
        else {
            return evs;
        };
        if let Some(reason) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(|r| r.as_str())
            && !reason.is_empty()
        {
            evs.push(ChatEvent::ThinkingDelta(reason.to_string()));
        }
        if let Some(content) = delta.get("content").and_then(|c| c.as_str())
            && !content.is_empty()
        {
            text_acc.push_str(content);
            evs.push(ChatEvent::TextDelta(content.to_string()));
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in tcs {
                let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                let entry = partial_calls
                    .entry(idx)
                    .or_insert_with(|| (String::new(), String::new(), String::new()));
                if let Some(id) = tc.get("id").and_then(|s| s.as_str())
                    && !id.is_empty()
                {
                    entry.0 = id.to_string();
                }
                if let Some(f) = tc.get("function") {
                    if let Some(name) = f.get("name").and_then(|s| s.as_str())
                        && !name.is_empty()
                        && entry.1 != name
                    {
                        entry.1.push_str(name);
                    }
                    if let Some(args_piece) = f.get("arguments").and_then(|s| s.as_str()) {
                        entry.2.push_str(args_piece);
                    }
                }
            }
        }
        evs
    };

    while let Some(chunk_res) = stream.next().await {
        if abort_flag.load(Ordering::SeqCst) {
            break;
        }
        let chunk = chunk_res.map_err(|e| format!("SSE stream read error: {e}"))?;
        for line in decoder.push_bytes(&chunk) {
            for ev in process_openai_line(line) {
                let _ = event_tx.send(ev).await;
            }
        }
    }
    if !abort_flag.load(Ordering::SeqCst)
        && let Some(line) = decoder.flush_remaining()
    {
        for ev in process_openai_line(line) {
            let _ = event_tx.send(ev).await;
        }
    }

    let mut indices: Vec<usize> = partial_calls.keys().copied().collect();
    indices.sort_unstable();
    let mut final_calls = Vec::new();
    for idx in indices {
        if let Some((id, name, args_str)) = partial_calls.remove(&idx)
            && !name.is_empty()
        {
            let args: Value = serde_json::from_str(&args_str).unwrap_or_else(|_| json!({}));
            final_calls.push(LlmToolCall {
                id: if id.is_empty() {
                    format!("call_{idx}")
                } else {
                    id
                },
                name,
                arguments: args,
            });
        }
    }

    Ok((text_acc, final_calls))
}

// ---------------------------------------------------------------------------
// Provider 2: Anthropic Messages API SSE
// ---------------------------------------------------------------------------

/// Build the Anthropic Messages API request body with up to 3 ephemeral prompt-caching
/// breakpoints (system prompt, last tool definition, and trailing conversation message) so
/// 20-40 round agentic workflows cut input token cost by ~70-90% and reduce TTFT 2-4x.
fn build_anthropic_request_body(
    config: &ChatConfig,
    history: &[StoredMessage],
    tools: &[ToolSpec],
) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    for msg in history {
        match msg {
            StoredMessage::User { text, images } => {
                let mut blocks = vec![json!({ "type": "text", "text": text })];
                for img in images {
                    blocks.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img.mime_type,
                            "data": img.data_base64
                        }
                    }));
                }
                messages.push(json!({ "role": "user", "content": blocks }));
            }
            StoredMessage::Assistant { text, tool_calls } => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for tc in tool_calls {
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments
                    }));
                }
                if !blocks.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": blocks }));
                }
            }
            StoredMessage::ToolResult {
                call_id,
                content_json,
                image,
                ..
            } => {
                let mut content_blocks = vec![json!({ "type": "text", "text": content_json })];
                if let Some(img) = image {
                    content_blocks.push(json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img.mime_type,
                            "data": img.data_base64
                        }
                    }));
                }
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": content_blocks
                });
                // Merge consecutive tool_result blocks into one user message per Anthropic rules.
                if let Some(last) = messages.last_mut()
                    && last["role"] == "user"
                    && last["content"]
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|b| b.get("type"))
                        .and_then(|t| t.as_str())
                        == Some("tool_result")
                {
                    if let Some(arr) = last["content"].as_array_mut() {
                        arr.push(block);
                    }
                } else {
                    messages.push(json!({ "role": "user", "content": [block] }));
                }
            }
        }
    }

    // Breakpoint 3: mark the last content block of the latest message for prefix caching across
    // multi-round tool loops.
    if let Some(last_msg) = messages.last_mut()
        && let Some(arr) = last_msg.get_mut("content").and_then(|c| c.as_array_mut())
        && let Some(last_block) = arr.last_mut()
        && let Some(obj) = last_block.as_object_mut()
    {
        obj.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
    }

    let mut tool_defs: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema
            })
        })
        .collect();
    // Breakpoint 2: cache the entire static tool schema block.
    if let Some(last_tool) = tool_defs.last_mut()
        && let Some(obj) = last_tool.as_object_mut()
    {
        obj.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
    }

    // Breakpoint 1: cache the geoscience system prompt.
    let system_blocks = json!([{
        "type": "text",
        "text": SEISTECT_SYSTEM_PROMPT,
        "cache_control": { "type": "ephemeral" }
    }]);

    json!({
        "model": config.model,
        "system": system_blocks,
        "messages": messages,
        "tools": tool_defs,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "stream": true
    })
}

async fn stream_anthropic(
    http: &reqwest::Client,
    config: &ChatConfig,
    history: &[StoredMessage],
    tools: &[ToolSpec],
    event_tx: &async_channel::Sender<ChatEvent>,
    abort_flag: &Arc<AtomicBool>,
) -> Result<(String, Vec<LlmToolCall>), String> {
    let base = config.base_url.trim_end_matches('/');
    let url = if base.ends_with("/v1/messages") {
        base.to_string()
    } else {
        format!("{base}/v1/messages")
    };
    let api_key = config.resolved_api_key();
    if api_key.is_empty() {
        return Err("Anthropic API key not set (set ANTHROPIC_API_KEY or configure in Chat Settings)".into());
    }

    let body = build_anthropic_request_body(config, history, tools);

    let resp = http
        .post(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Anthropic request failed: {e}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Anthropic API {st}: {err_body}"));
    }

    let mut text_acc = String::new();
    let mut partial_calls: HashMap<usize, (String, String, String)> = HashMap::new();
    let mut decoder = SseLineDecoder::new();
    let mut stream = resp.bytes_stream();
    let mut anth_in_tokens: u64 = 0;

    let mut process_anthropic_line = |line: String| -> Result<Vec<ChatEvent>, String> {
        let mut evs = Vec::new();
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(evs);
        };
        let Ok(v) = serde_json::from_str::<Value>(data.trim()) else {
            return Ok(evs);
        };
        match v.get("type").and_then(|t| t.as_str()) {
            Some("error") => {
                let msg = v
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(|m| m.as_str())
                    .unwrap_or("Anthropic streaming error");
                return Err(format!("Anthropic API error: {msg}"));
            }
            Some("message_start") => {
                if let Some(u) = v.get("message").and_then(|m| m.get("usage")) {
                    let base_in = u.get("input_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
                    let cache_read = u
                        .get("cache_read_input_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0);
                    let cache_write = u
                        .get("cache_creation_input_tokens")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0);
                    anth_in_tokens = base_in + cache_read + cache_write;
                    if anth_in_tokens > 0 {
                        evs.push(ChatEvent::UsageUpdated {
                            input_tokens: Some(anth_in_tokens),
                            output_tokens: None,
                            context_used: Some(anth_in_tokens),
                            context_size: None,
                            cost_usd: None,
                        });
                    }
                }
            }
            Some("message_delta") => {
                if let Some(out_tok) = v
                    .get("usage")
                    .and_then(|u| u.get("output_tokens"))
                    .and_then(|x| x.as_u64())
                {
                    evs.push(ChatEvent::UsageUpdated {
                        input_tokens: (anth_in_tokens > 0).then_some(anth_in_tokens),
                        output_tokens: Some(out_tok),
                        context_used: Some(anth_in_tokens + out_tok),
                        context_size: None,
                        cost_usd: None,
                    });
                }
            }
            Some("content_block_start") => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some(cb) = v.get("content_block")
                    && cb.get("type").and_then(|t| t.as_str()) == Some("tool_use")
                {
                    let id = cb["id"].as_str().unwrap_or("").to_string();
                    let name = cb["name"].as_str().unwrap_or("").to_string();
                    let initial_args = cb
                        .get("input")
                        .and_then(|inp| inp.as_object())
                        .filter(|obj| !obj.is_empty())
                        .and_then(|_| serde_json::to_string(&cb["input"]).ok())
                        .unwrap_or_default();
                    partial_calls.insert(idx, (id, name, initial_args));
                }
            }
            Some("content_block_delta") => {
                let idx = v.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                if let Some(delta) = v.get("delta") {
                    match delta.get("type").and_then(|t| t.as_str()) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(|s| s.as_str()) {
                                text_acc.push_str(t);
                                evs.push(ChatEvent::TextDelta(t.to_string()));
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(t) = delta.get("thinking").and_then(|s| s.as_str()) {
                                evs.push(ChatEvent::ThinkingDelta(t.to_string()));
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(part) = delta.get("partial_json").and_then(|s| s.as_str())
                                && let Some(entry) = partial_calls.get_mut(&idx)
                            {
                                entry.2.push_str(part);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        Ok(evs)
    };

    while let Some(chunk_res) = stream.next().await {
        if abort_flag.load(Ordering::SeqCst) {
            break;
        }
        let chunk = chunk_res.map_err(|e| format!("Anthropic SSE read error: {e}"))?;
        for line in decoder.push_bytes(&chunk) {
            for ev in process_anthropic_line(line)? {
                let _ = event_tx.send(ev).await;
            }
        }
    }
    if !abort_flag.load(Ordering::SeqCst)
        && let Some(line) = decoder.flush_remaining()
    {
        for ev in process_anthropic_line(line)? {
            let _ = event_tx.send(ev).await;
        }
    }

    let mut indices: Vec<usize> = partial_calls.keys().copied().collect();
    indices.sort_unstable();
    let mut final_calls = Vec::new();
    for idx in indices {
        if let Some((id, name, args_str)) = partial_calls.remove(&idx)
            && !name.is_empty()
        {
            let args = serde_json::from_str(&args_str).unwrap_or_else(|_| json!({}));
            final_calls.push(LlmToolCall {
                id: if id.is_empty() {
                    format!("toolu_{idx}")
                } else {
                    id
                },
                name,
                arguments: args,
            });
        }
    }
    Ok((text_acc, final_calls))
}

// ---------------------------------------------------------------------------
// Provider 3: Google Gemini REST SSE (`streamGenerateContent?alt=sse`)
// ---------------------------------------------------------------------------

async fn stream_gemini(
    http: &reqwest::Client,
    config: &ChatConfig,
    history: &[StoredMessage],
    tools: &[ToolSpec],
    event_tx: &async_channel::Sender<ChatEvent>,
    abort_flag: &Arc<AtomicBool>,
) -> Result<(String, Vec<LlmToolCall>), String> {
    let api_key = config.resolved_api_key();
    if api_key.is_empty() {
        return Err("Gemini API key not set (set GEMINI_API_KEY or configure in Chat Settings)".into());
    }
    let base = config.base_url.trim_end_matches('/');
    let url = format!("{base}/models/{}:streamGenerateContent?alt=sse", config.model);

    let mut contents: Vec<Value> = Vec::new();
    let mut hist_iter = history.iter().peekable();
    while let Some(msg) = hist_iter.next() {
        match msg {
            StoredMessage::User { text, images } => {
                let mut parts = vec![json!({ "text": text })];
                for img in images {
                    parts.push(json!({
                        "inlineData": {
                            "mimeType": img.mime_type,
                            "data": img.data_base64
                        }
                    }));
                }
                contents.push(json!({ "role": "user", "parts": parts }));
            }
            StoredMessage::Assistant { text, tool_calls } => {
                let mut parts = Vec::new();
                if !text.is_empty() {
                    parts.push(json!({ "text": text }));
                }
                for tc in tool_calls {
                    parts.push(json!({
                        "functionCall": {
                            "name": tc.name,
                            "args": tc.arguments
                        }
                    }));
                }
                if !parts.is_empty() {
                    contents.push(json!({ "role": "model", "parts": parts }));
                }
            }
            StoredMessage::ToolResult {
                tool_name,
                content_json,
                image,
                ..
            } => {
                // Merge consecutive ToolResults into one `user` turn as required by Gemini API.
                let mut parts = Vec::new();
                let mut push_tr = |name: &str, json_str: &str, img: &Option<ChatImage>| {
                    let parsed: Value = serde_json::from_str(json_str)
                        .unwrap_or_else(|_| json!({ "result": json_str }));
                    parts.push(json!({
                        "functionResponse": {
                            "name": name,
                            "response": { "output": parsed }
                        }
                    }));
                    if let Some(im) = img {
                        parts.push(json!({
                            "inlineData": {
                                "mimeType": im.mime_type,
                                "data": im.data_base64
                            }
                        }));
                    }
                };
                push_tr(tool_name, content_json, image);
                while let Some(StoredMessage::ToolResult {
                    tool_name: n2,
                    content_json: c2,
                    image: i2,
                    ..
                }) = hist_iter.peek()
                {
                    push_tr(n2, c2, i2);
                    hist_iter.next();
                }
                contents.push(json!({ "role": "user", "parts": parts }));
            }
        }
    }

    let decls: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": sanitize_gemini_schema(&t.input_schema)
            })
        })
        .collect();

    let mut body = json!({
        "systemInstruction": { "parts": [{ "text": SEISTECT_SYSTEM_PROMPT }] },
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": config.max_tokens,
            "temperature": config.temperature
        }
    });
    if !decls.is_empty() {
        body["tools"] = json!([{ "functionDeclarations": decls }]);
    }

    let resp = http
        .post(&url)
        .header("x-goog-api-key", &api_key)
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Gemini request failed: {e}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        return Err(format!("Gemini API {st}: {err_body}"));
    }

    let mut text_acc = String::new();
    let mut final_calls = Vec::new();
    let mut decoder = SseLineDecoder::new();
    let mut stream = resp.bytes_stream();
    let mut call_seq = 0usize;

    let mut process_gemini_line = |line: String| -> Vec<ChatEvent> {
        let mut evs = Vec::new();
        let Some(data) = line.strip_prefix("data:") else {
            return evs;
        };
        let Ok(v) = serde_json::from_str::<Value>(data.trim()) else {
            return evs;
        };
        if let Some(u) = v.get("usageMetadata") {
            let prompt_tok = u.get("promptTokenCount").and_then(|x| x.as_u64());
            let cand_tok = u.get("candidatesTokenCount").and_then(|x| x.as_u64());
            let total_tok = u.get("totalTokenCount").and_then(|x| x.as_u64());
            if total_tok.is_some() || prompt_tok.is_some() {
                evs.push(ChatEvent::UsageUpdated {
                    input_tokens: prompt_tok,
                    output_tokens: cand_tok,
                    context_used: total_tok.or(prompt_tok),
                    context_size: None,
                    cost_usd: None,
                });
            }
        }
        if let Some(parts) = v
            .get("candidates")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
        {
            for part in parts {
                let is_thought = part
                    .get("thought")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if let Some(t) = part.get("text").and_then(|s| s.as_str())
                    && !t.is_empty()
                {
                    if is_thought {
                        evs.push(ChatEvent::ThinkingDelta(t.to_string()));
                    } else {
                        text_acc.push_str(t);
                        evs.push(ChatEvent::TextDelta(t.to_string()));
                    }
                }
                if let Some(fc) = part.get("functionCall")
                    && let Some(name) = fc.get("name").and_then(|s| s.as_str())
                {
                    call_seq += 1;
                    final_calls.push(LlmToolCall {
                        id: format!("gem_call_{call_seq}"),
                        name: name.to_string(),
                        arguments: fc.get("args").cloned().unwrap_or_else(|| json!({})),
                    });
                }
            }
        }
        evs
    };

    while let Some(chunk_res) = stream.next().await {
        if abort_flag.load(Ordering::SeqCst) {
            break;
        }
        let chunk = chunk_res.map_err(|e| format!("Gemini SSE read error: {e}"))?;
        for line in decoder.push_bytes(&chunk) {
            for ev in process_gemini_line(line) {
                let _ = event_tx.send(ev).await;
            }
        }
    }
    if !abort_flag.load(Ordering::SeqCst)
        && let Some(line) = decoder.flush_remaining()
    {
        for ev in process_gemini_line(line) {
            let _ = event_tx.send(ev).await;
        }
    }

    Ok((text_acc, final_calls))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::WorkspaceKernel;
    use seis_io::SyntheticConfig;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn native_backend_streams_tool_call_and_executes_in_process_kernel() {
        // Start a minimal mock OpenAI SSE server on localhost:
        // Request 1 -> returns a streamed tool_call to `seistect_list_workspace`
        // Request 2 -> receives the real WorkspaceKernel tool output & streams a final reply
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            for round in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let n = sock.read(&mut buf).await.unwrap();
                let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                if round == 1 {
                    // Verify real WorkspaceKernel output was sent back to the LLM!
                    assert!(
                        req_str.contains("Synthetic") || req_str.contains("volumes"),
                        "expected tool output in second LLM request, got: {req_str}"
                    );
                }

                let sse_body = if round == 0 {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"seistect_list_workspace\",\"arguments\":\"{}\"}}]}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Survey inspected: \"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"ready for interpretation.\"}}]}\n\n",
                        "data: [DONE]\n\n"
                    )
                };

                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    sse_body.len(),
                    sse_body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let kernel = Arc::new(Mutex::new(WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 32,
            ..Default::default()
        })));
        let exec: LocalCommandExecutor = Arc::new(move |actor, cmd| {
            let mut g = kernel.lock().unwrap();
            g.execute(actor, cmd)
        });

        let mut cfg = ChatConfig::default();
        cfg.provider = LlmProvider::OpenAiCompatible;
        cfg.base_url = format!("http://{addr}/v1");
        cfg.api_key = "test-key".into();
        cfg.model = "mock-model".into();

        let backend = NativeRustBackend::spawn(cfg, exec);
        backend
            .send_prompt(UserPrompt {
                text: "What is in this workspace?".into(),
                context_summary: Some("Synthetic Basin 3D".into()),
                images: Vec::new(),
            })
            .unwrap();

        let rx = backend.events();
        let mut streamed_text = String::new();
        let mut saw_tool_ok = false;
        while let Ok(ev) = rx.recv().await {
            match ev {
                ChatEvent::TextDelta(t) => streamed_text.push_str(&t),
                ChatEvent::ToolCallFinished { name, ok, .. } => {
                    if name == "seistect_list_workspace" && ok {
                        saw_tool_ok = true;
                    }
                }
                ChatEvent::TurnFinished { finish_reason } => {
                    assert_eq!(finish_reason, "stop");
                    break;
                }
                ChatEvent::Error(e) => panic!("unexpected agent error: {e}"),
                _ => {}
            }
        }

        assert!(saw_tool_ok, "expected in-process seistect_list_workspace tool call");
        assert_eq!(streamed_text, "Survey inspected: ready for interpretation.");
        server_task.await.unwrap();
    }

    #[test]
    fn sse_line_decoder_handles_split_utf8_and_eof_without_newline() {
        let mut dec = SseLineDecoder::new();
        // Multi-byte UTF-8 "λ—✓" split across chunks, plus final line without trailing '\n'
        let raw = "data: {\"t\":\"λ—✓\"}\r\ndata: {\"t\":\"tail\"}".as_bytes();
        let mut out = Vec::new();
        for chunk in raw.chunks(3) {
            out.extend(dec.push_bytes(chunk));
        }
        if let Some(last) = dec.flush_remaining() {
            out.push(last);
        }
        assert_eq!(
            out,
            vec!["data: {\"t\":\"λ—✓\"}", "data: {\"t\":\"tail\"}"]
        );
    }

    #[test]
    fn anthropic_request_body_includes_ephemeral_prompt_cache_breakpoints() {
        let cfg = ChatConfig {
            provider: LlmProvider::Anthropic,
            model: "claude-sonnet-4-20250514".into(),
            ..Default::default()
        };
        let reg = ProgressiveToolRegistry::new(false);
        let tools = reg.active_tools();
        let history = vec![StoredMessage::User {
            text: "Interpret this seismic survey".into(),
            images: Vec::new(),
        }];
        let body = build_anthropic_request_body(&cfg, &history, &tools);
        assert_eq!(
            body["system"][0]["cache_control"]["type"],
            json!("ephemeral")
        );
        let t_arr = body["tools"].as_array().unwrap();
        assert_eq!(
            t_arr.last().unwrap()["cache_control"]["type"],
            json!("ephemeral")
        );
        let m_arr = body["messages"].as_array().unwrap();
        assert_eq!(
            m_arr.last().unwrap()["content"]
                .as_array()
                .unwrap()
                .last()
                .unwrap()["cache_control"]["type"],
            json!("ephemeral")
        );
    }

    #[test]
    fn prune_old_history_compacts_stale_bulky_tool_results_and_keeps_recent() {
        let big = json!({
            "summary": "Computed 3D GST Dip & Coherence",
            "volumes": vec!["x".repeat(400); 8],
        })
        .to_string();
        assert!(big.len() > 2000);
        let mut history: Vec<StoredMessage> = (0..8)
            .map(|i| StoredMessage::ToolResult {
                call_id: format!("c{i}"),
                tool_name: "seistect_list_workspace".into(),
                content_json: big.clone(),
                image: None,
            })
            .collect();
        prune_old_history_images(&mut history);
        // Oldest 2 tool results (indices 0, 1) must be compacted; latest 6 (2..8) preserved verbatim
        for idx in 0..2 {
            if let StoredMessage::ToolResult { content_json, .. } = &history[idx] {
                assert!(content_json.contains("\"compacted\":true"));
                assert!(content_json.len() < 400);
            }
        }
        for idx in 2..8 {
            if let StoredMessage::ToolResult { content_json, .. } = &history[idx] {
                assert_eq!(content_json.len(), big.len());
            }
        }
    }

    #[test]
    fn compact_vision_image_bytes_compresses_large_png_to_smaller_jpeg() {
        let mut img = image::RgbaImage::new(1600, 1000);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let v = (((x * 13 + y * 29) ^ (x * y)) & 0xFF) as u8;
            *px = image::Rgba([v, v.wrapping_mul(3), 255 - v, 255]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(png.len() > 120 * 1024);
        let (mime, compact) = crate::chat::tools::compact_vision_image_bytes(&png);
        assert_eq!(mime, "image/jpeg");
        assert!(
            compact.len() * 3 < png.len(),
            "expected >3x compression: jpeg={} vs png={}",
            compact.len(),
            png.len()
        );
    }
}
