//! Cross-platform external MCP client (Windows + Linux + macOS).
//!
//! Supports:
//! - **Stdio MCP servers** launched via [`crate::process::build_command`] + [`crate::process::ManagedChild`]
//!   with a dedicated stdout dispatcher thread and strict request timeouts so a hung server never
//!   deadlocks the chat worker.
//! - **Streamable HTTP JSON-RPC 2.0 MCP servers** over `reqwest` (`rustls-tls`, zero OpenSSL on
//!   Windows) with timeouts, `Mcp-Session-Id` tracking, `notifications/initialized`, SSE `id`
//!   matching, and `nextCursor` pagination.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use serde_json::{Value, json};

use crate::chat::ChatImage;
use crate::chat::config::{McpServerConfig, McpTransportConfig};
use crate::chat::tools::ToolSpec;
use crate::process::{ManagedChild, build_command};

const MCP_INIT_TIMEOUT: Duration = Duration::from_secs(20);
const MCP_CALL_TIMEOUT: Duration = Duration::from_secs(60);

/// Result returned from an external MCP `tools/call`.
#[derive(Debug, Clone)]
pub struct McpCallOutput {
    pub ok: bool,
    pub value: Value,
    pub image: Option<ChatImage>,
}

struct StdioMcpConnection {
    _child: ManagedChild,
    stdin: std::process::ChildStdin,
    pending: Arc<Mutex<HashMap<u64, mpsc::SyncSender<Value>>>>,
    next_id: u64,
}

impl StdioMcpConnection {
    fn connect(
        command: &str,
        args: &[String],
        env: &HashMap<String, String>,
        cwd: Option<&str>,
    ) -> Result<Self, String> {
        let extra_env: Vec<(String, String)> =
            env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let cmd = build_command(command, args, cwd.map(Path::new), &extra_env);
        let mut child = ManagedChild::spawn_piped(cmd)
            .map_err(|e| format!("Failed to spawn MCP server '{command}': {e}"))?;
        let stdin = child
            .take_stdin()
            .ok_or_else(|| "MCP child missing stdin pipe".to_string())?;
        let stdout = child
            .take_stdout()
            .ok_or_else(|| "MCP child missing stdout pipe".to_string())?;

        // Drain stderr on a daemon thread so verbose MCP logs never fill the OS pipe buffer.
        if let Some(stderr) = child.take_stderr() {
            std::thread::Builder::new()
                .name("seistect-mcp-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for _ in reader.lines() {}
                })
                .ok();
        }

        let pending: Arc<Mutex<HashMap<u64, mpsc::SyncSender<Value>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let pending_reader = pending.clone();
        std::thread::Builder::new()
            .name("seistect-mcp-stdout".into())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line_res in reader.lines() {
                    let Ok(line) = line_res else {
                        break;
                    };
                    let trimmed = line.trim_end_matches(['\r', '\n']).trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    if let Some(id) = v.get("id").and_then(|x| x.as_u64())
                        && let Ok(mut map) = pending_reader.lock()
                        && let Some(tx) = map.remove(&id)
                    {
                        let _ = tx.send(v);
                    }
                }
                if let Ok(mut map) = pending_reader.lock() {
                    map.clear();
                }
            })
            .map_err(|e| format!("Failed to spawn MCP stdout reader: {e}"))?;

        let mut conn = Self {
            _child: child,
            stdin,
            pending,
            next_id: 1,
        };
        conn.initialize()?;
        Ok(conn)
    }

    fn send_raw(&mut self, msg: &Value) -> Result<(), String> {
        let mut line = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .map_err(|e| format!("MCP stdin write failed: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("MCP stdin flush failed: {e}"))
    }

    fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let (tx, rx) = mpsc::sync_channel::<Value>(1);
        if let Ok(mut map) = self.pending.lock() {
            map.insert(id, tx);
        }
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        if let Err(e) = self.send_raw(&payload) {
            if let Ok(mut map) = self.pending.lock() {
                map.remove(&id);
            }
            return Err(e);
        }

        let v = match rx.recv_timeout(timeout) {
            Ok(v) => v,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if let Ok(mut map) = self.pending.lock() {
                    map.remove(&id);
                }
                return Err(format!(
                    "MCP server timed out after {}s on '{method}'",
                    timeout.as_secs()
                ));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(format!("MCP server closed stdout during '{method}'"));
            }
        };

        if let Some(err) = v.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("MCP JSON-RPC error");
            return Err(msg.to_string());
        }
        Ok(v.get("result").cloned().unwrap_or_else(|| json!({})))
    }

    fn initialize(&mut self) -> Result<(), String> {
        let _ = self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "seistect-gpui",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }),
            MCP_INIT_TIMEOUT,
        )?;
        let _ = self.send_raw(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }));
        Ok(())
    }

    fn list_tools(&mut self) -> Result<Vec<Value>, String> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..16 {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("tools/list", params, MCP_INIT_TIMEOUT)?;
            if let Some(arr) = res.get("tools").and_then(|t| t.as_array()) {
                all.extend(arr.iter().cloned());
            }
            cursor = res
                .get("nextCursor")
                .and_then(|c| c.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            if cursor.is_none() {
                break;
            }
        }
        Ok(all)
    }

    fn call_tool(&mut self, name: &str, arguments: Value) -> Result<McpCallOutput, String> {
        let res = self.request(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments
            }),
            MCP_CALL_TIMEOUT,
        )?;
        Ok(parse_mcp_tool_result(&res))
    }
}

struct HttpMcpConnection {
    url: String,
    headers: HashMap<String, String>,
    client: reqwest::Client,
    session_id: Option<String>,
    next_id: u64,
    initialized: bool,
}

impl HttpMcpConnection {
    fn new(url: String, headers: HashMap<String, String>) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(MCP_CALL_TIMEOUT)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            url,
            headers,
            client,
            session_id: None,
            next_id: 1,
            initialized: false,
        }
    }

    async fn send_notification(&mut self, method: &str) {
        let body = json!({
            "jsonrpc": "2.0",
            "method": method
        });
        let mut req = self
            .client
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .json(&body);
        if let Some(ref sid) = self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let _ = req.send().await;
    }

    async fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let body = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        let mut req = self
            .client
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .json(&body);
        if let Some(ref sid) = self.session_id {
            req = req.header("Mcp-Session-Id", sid);
        }
        for (k, v) in &self.headers {
            req = req.header(k, v);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("MCP HTTP request failed: {e}"))?;
        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|h| h.to_str().ok())
            .filter(|s| !s.is_empty())
        {
            self.session_id = Some(sid.to_string());
        }
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("MCP HTTP {status}: {text}"));
        }
        let text = resp
            .text()
            .await
            .map_err(|e| format!("MCP HTTP read failed: {e}"))?;

        // Handle either direct application/json or SSE-wrapped JSON-RPC (`data: {...}`),
        // matching our request `id` so server notifications don't overwrite the tool result.
        let parsed: Value = if let Ok(v) = serde_json::from_str::<Value>(text.trim()) {
            v
        } else {
            let mut matched_by_id = None;
            let mut fallback = None;
            for line in text.lines() {
                let t = line.trim();
                if let Some(rest) = t.strip_prefix("data:")
                    && let Ok(v) = serde_json::from_str::<Value>(rest.trim())
                {
                    if v.get("id").and_then(|x| x.as_u64()) == Some(id) {
                        matched_by_id = Some(v);
                        break;
                    }
                    if v.get("result").is_some() || v.get("error").is_some() {
                        fallback = Some(v);
                    }
                }
            }
            matched_by_id
                .or(fallback)
                .ok_or_else(|| format!("Unparseable MCP HTTP response: {text}"))?
        };

        if let Some(err) = parsed.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("MCP HTTP JSON-RPC error");
            return Err(msg.to_string());
        }
        Ok(parsed.get("result").cloned().unwrap_or_else(|| json!({})))
    }

    async fn ensure_initialized(&mut self) -> Result<(), String> {
        if self.initialized {
            return Ok(());
        }
        let _ = self
            .request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "seistect-gpui",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            )
            .await?;
        self.send_notification("notifications/initialized").await;
        self.initialized = true;
        Ok(())
    }

    async fn list_tools(&mut self) -> Result<Vec<Value>, String> {
        self.ensure_initialized().await?;
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..16 {
            let params = match &cursor {
                Some(c) => json!({ "cursor": c }),
                None => json!({}),
            };
            let res = self.request("tools/list", params).await?;
            if let Some(arr) = res.get("tools").and_then(|t| t.as_array()) {
                all.extend(arr.iter().cloned());
            }
            cursor = res
                .get("nextCursor")
                .and_then(|c| c.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string());
            if cursor.is_none() {
                break;
            }
        }
        Ok(all)
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<McpCallOutput, String> {
        self.ensure_initialized().await?;
        let res = self
            .request(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": arguments
                }),
            )
            .await?;
        Ok(parse_mcp_tool_result(&res))
    }
}

fn parse_mcp_tool_result(res: &Value) -> McpCallOutput {
    let is_error = res
        .get("isError")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut texts = Vec::new();
    let mut image = None;

    if let Some(content) = res.get("content").and_then(|c| c.as_array()) {
        for item in content {
            match item.get("type").and_then(|t| t.as_str()) {
                Some("text") => {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        texts.push(t.to_string());
                    }
                }
                Some("image") => {
                    if let (Some(data), Some(mime)) = (
                        item.get("data").and_then(|v| v.as_str()),
                        item.get("mimeType").and_then(|v| v.as_str()),
                    ) {
                        image = Some(ChatImage {
                            mime_type: mime.to_string(),
                            data_base64: data.to_string(),
                            label: Some("MCP Image".to_string()),
                            file_path: None,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let joined = texts.join("\n");
    let value = if joined.is_empty() {
        res.clone()
    } else if let Ok(v) = serde_json::from_str::<Value>(&joined) {
        v
    } else {
        json!({ "text": joined })
    };

    McpCallOutput {
        ok: !is_error,
        value,
        image,
    }
}

enum ConnectedMcp {
    Stdio(Arc<Mutex<StdioMcpConnection>>),
    Http(HttpMcpConnection),
}

/// Pool of user-configured external MCP servers connected lazily for a chat session.
pub struct ExternalMcpPool {
    servers: HashMap<String, ConnectedMcp>,
}

impl ExternalMcpPool {
    pub fn empty() -> Self {
        Self {
            servers: HashMap::new(),
        }
    }

    /// Connect to all enabled MCP servers in `configs` and collect their namespaced [`ToolSpec`]s.
    /// Individual server failures are reported in `warnings` without blocking the rest of the chat.
    pub async fn connect_all(configs: &[McpServerConfig]) -> (Self, Vec<ToolSpec>, Vec<String>) {
        let mut pool = Self::empty();
        let mut specs = Vec::new();
        let mut warnings = Vec::new();

        for cfg in configs {
            if !cfg.enabled || cfg.name.trim().is_empty() {
                continue;
            }
            let server_name = cfg.name.trim().to_string();
            let safe_prefix = sanitize_tool_segment(&server_name);

            match &cfg.transport {
                McpTransportConfig::Stdio {
                    command,
                    args,
                    env,
                    cwd,
                } => {
                    let cmd = command.clone();
                    let args = args.clone();
                    let env = env.clone();
                    let cwd = cwd.clone();
                    let connect_res = tokio::task::spawn_blocking(move || {
                        let mut conn =
                            StdioMcpConnection::connect(&cmd, &args, &env, cwd.as_deref())?;
                        let tools = conn.list_tools()?;
                        Ok::<_, String>((conn, tools))
                    })
                    .await;

                    match connect_res {
                        Ok(Ok((conn, tools))) => {
                            for t in tools {
                                if let Some(spec) =
                                    make_external_tool_spec(&server_name, &safe_prefix, &t)
                                {
                                    specs.push(spec);
                                }
                            }
                            pool.servers
                                .insert(server_name, ConnectedMcp::Stdio(Arc::new(Mutex::new(conn))));
                        }
                        Ok(Err(e)) => warnings.push(format!("MCP '{server_name}': {e}")),
                        Err(e) => warnings.push(format!("MCP '{server_name}' task failed: {e}")),
                    }
                }
                McpTransportConfig::Http { url, headers } => {
                    let mut conn = HttpMcpConnection::new(url.clone(), headers.clone());
                    match conn.list_tools().await {
                        Ok(tools) => {
                            for t in tools {
                                if let Some(spec) =
                                    make_external_tool_spec(&server_name, &safe_prefix, &t)
                                {
                                    specs.push(spec);
                                }
                            }
                            pool.servers.insert(server_name, ConnectedMcp::Http(conn));
                        }
                        Err(e) => warnings.push(format!("MCP '{server_name}': {e}")),
                    }
                }
            }
        }

        (pool, specs, warnings)
    }

    /// Invoke a tool on a connected external MCP server (`source` is `"mcp:<server_name>"`).
    pub async fn call_tool(
        &mut self,
        source: &str,
        remote_tool_name: &str,
        arguments: Value,
    ) -> Result<McpCallOutput, String> {
        let server_name = source.strip_prefix("mcp:").unwrap_or(source);
        let conn = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| format!("External MCP server '{server_name}' is not connected"))?;
        match conn {
            ConnectedMcp::Stdio(arc) => {
                let arc = arc.clone();
                let tname = remote_tool_name.to_string();
                tokio::task::spawn_blocking(move || {
                    let mut guard = arc
                        .lock()
                        .map_err(|_| "MCP stdio lock poisoned".to_string())?;
                    guard.call_tool(&tname, arguments)
                })
                .await
                .map_err(|e| format!("MCP stdio join error: {e}"))?
            }
            ConnectedMcp::Http(http) => http.call_tool(remote_tool_name, arguments).await,
        }
    }
}

fn sanitize_tool_segment(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        "tool".to_string()
    } else {
        out
    }
}

fn make_external_tool_spec(server_name: &str, safe_prefix: &str, raw: &Value) -> Option<ToolSpec> {
    let remote = raw.get("name")?.as_str()?.to_string();
    let safe_remote = sanitize_tool_segment(&remote);
    let mut name = format!("mcp_{safe_prefix}__{safe_remote}");
    // OpenAI / Anthropic / Gemini enforce a 64-character max on tool names (`^[a-zA-Z0-9_-]{1,64}$`).
    if name.len() > 64 {
        name.truncate(64);
    }
    let description = raw
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let input_schema = raw
        .get("inputSchema")
        .cloned()
        .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
    Some(ToolSpec {
        name,
        description: format!("[MCP:{server_name}] {description}"),
        input_schema,
        source: format!("mcp:{server_name}"),
        remote_name: Some(remote),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stdio_mcp_client_connects_to_seistect_mcp_or_mock_script() {
        let python = crate::process::resolve_executable("python3");
        if !python.is_file() {
            return;
        }
        let script = r#"
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    req = json.loads(line)
    rid = req.get("id")
    m = req.get("method")
    if m == "initialize":
        resp = {"jsonrpc":"2.0","id":rid,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"mock","version":"0.1"}}}
    elif m == "tools/list":
        resp = {"jsonrpc":"2.0","id":rid,"result":{"tools":[{"name":"echo_geo","description":"Echo test","inputSchema":{"type":"object","properties":{"msg":{"type":"string"}}}}]}}
    elif m == "tools/call":
        arg = req["params"]["arguments"].get("msg", "")
        resp = {"jsonrpc":"2.0","id":rid,"result":{"content":[{"type":"text","text":json.dumps({"echoed": arg})}],"isError":False}}
    else:
        continue
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        let cfg = McpServerConfig {
            name: "mock-geo".into(),
            enabled: true,
            transport: McpTransportConfig::Stdio {
                command: "python3".into(),
                args: vec!["-u".into(), "-c".into(), script.into()],
                env: HashMap::new(),
                cwd: None,
            },
        };
        let (mut pool, specs, warnings) = ExternalMcpPool::connect_all(&[cfg]).await;
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "mcp_mock-geo__echo_geo");

        let out = pool
            .call_tool("mcp:mock-geo", "echo_geo", json!({ "msg": "F3 North Sea" }))
            .await
            .expect("call echo_geo");
        assert!(out.ok);
        assert_eq!(out.value["echoed"], "F3 North Sea");
    }
}
