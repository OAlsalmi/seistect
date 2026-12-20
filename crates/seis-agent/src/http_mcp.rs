//! Cross-platform in-process loopback Streamable HTTP MCP server (`127.0.0.1:0` + Bearer token).
//!
//! Allows embedded ACP harnesses (`opencode`, `pi-acp`, `claude-code-acp`, `codex-acp`, `gemini`)
//! that support `McpServer::Http` to call SeisTect's live workstation tools directly over loopback
//! HTTP with **zero** child `seistect-mcp --embedded` boomerang process and identical behavior across
//! Windows, Linux, and macOS.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine;
use serde_json::{Value, json};

use crate::kernel::AgentCommand;
use crate::mcp::McpServer;

/// Callback invoked on an HTTP worker thread to execute an [`AgentCommand`] on the live desktop app.
pub type HttpMcpExecutor =
    Arc<dyn Fn(&str, AgentCommand) -> Result<Value, String> + Send + Sync>;

/// Running loopback Streamable HTTP MCP server bound to `127.0.0.1:<ephemeral>`.
/// Automatically shuts down and joins its acceptor thread on [`Drop`].
pub struct LoopbackHttpMcpServer {
    addr: SocketAddr,
    token: String,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl LoopbackHttpMcpServer {
    pub fn spawn(executor: HttpMcpExecutor) -> Result<Self, String> {
        let listener =
            TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind loopback HTTP MCP: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("local_addr loopback HTTP MCP: {e}"))?;
        let token = generate_bearer_token();
        let shutdown = Arc::new(AtomicBool::new(false));

        let shutdown_bg = shutdown.clone();
        let token_bg = token.clone();
        let join_handle = thread::Builder::new()
            .name("seistect-http-mcp".into())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if shutdown_bg.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(stream) = incoming else {
                        continue;
                    };
                    if shutdown_bg.load(Ordering::SeqCst) {
                        break;
                    }
                    let exec = executor.clone();
                    let tok = token_bg.clone();
                    let _ = thread::Builder::new()
                        .name("seistect-http-mcp-req".into())
                        .spawn(move || {
                            handle_http_connection(stream, &tok, &exec);
                        });
                }
            })
            .map_err(|e| format!("spawn HTTP MCP thread: {e}"))?;

        Ok(Self {
            addr,
            token,
            shutdown,
            join_handle: Some(join_handle),
        })
    }

    pub fn url(&self) -> String {
        format!("http://{}/mcp", self.addr)
    }

    pub fn bearer_token(&self) -> &str {
        &self.token
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for LoopbackHttpMcpServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(120));
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn generate_bearer_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let mut state = nanos ^ (pid.wrapping_mul(0x9e37_79b9_7f4a_7c15)) ^ 0x517c_c1b7_2722_0a95;
    let mut bytes = [0u8; 24];
    for chunk in bytes.chunks_exact_mut(8) {
        // SplitMix64 mixing
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15_9e37_79b9_7f4a_7c15);
        let mut z = state as u64;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

fn handle_http_connection(mut stream: TcpStream, expected_token: &str, executor: &HttpMcpExecutor) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let mut reader = match stream.try_clone() {
        Ok(clone) => BufReader::new(clone),
        Err(_) => return,
    };

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_http_response(&mut stream, "400 Bad Request", "application/json", b"{\"error\":\"bad request\"}");
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or("/");

    let mut content_length: usize = 0;
    let mut auth_header = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            if kl == "content-length" {
                content_length = val.parse().unwrap_or(0).min(16 * 1024 * 1024);
            } else if kl == "authorization" {
                auth_header = val.to_string();
            }
        }
    }

    if method.eq_ignore_ascii_case("OPTIONS") {
        write_http_response(&mut stream, "204 No Content", "text/plain", b"");
        return;
    }

    // Verify Bearer token authentication
    let expected_hdr = format!("Bearer {expected_token}");
    if auth_header != expected_hdr {
        write_http_response(
            &mut stream,
            "401 Unauthorized",
            "application/json",
            b"{\"error\":\"unauthorized\"}",
        );
        return;
    }

    if method.eq_ignore_ascii_case("GET") && (path == "/health" || path == "/mcp") {
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            b"{\"status\":\"ok\",\"server\":\"seistect-http-mcp\"}",
        );
        return;
    }

    if !method.eq_ignore_ascii_case("POST") || (path != "/mcp" && path != "/") {
        write_http_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            b"{\"error\":\"not found\"}",
        );
        return;
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        write_http_response(
            &mut stream,
            "400 Bad Request",
            "application/json",
            b"{\"error\":\"incomplete body\"}",
        );
        return;
    }

    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            let err = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            });
            let bytes = serde_json::to_vec(&err).unwrap_or_default();
            write_http_response(&mut stream, "200 OK", "application/json", &bytes);
            return;
        }
    };

    let Some(resp) = dispatch_jsonrpc_over_http(&req, executor) else {
        write_http_response(&mut stream, "202 Accepted", "application/json", b"");
        return;
    };

    let bytes = serde_json::to_vec(&resp).unwrap_or_default();
    write_http_response(&mut stream, "200 OK", "application/json", &bytes);
}

fn dispatch_jsonrpc_over_http(req: &Value, executor: &HttpMcpExecutor) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    if method.starts_with("notifications/") {
        return None;
    }
    let id = id?;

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
        "prompts/list" => Ok(json!({ "prompts": McpServer::prompt_definitions() })),
        "prompts/get" => {
            let pname = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
            McpServer::get_prompt(pname, params.get("arguments"))
                .ok_or_else(|| (-32602, format!("Unknown prompt '{pname}'")))
        }
        "tools/list" => {
            let tools: Vec<Value> = McpServer::tool_definitions()
                .into_iter()
                .filter(|t| t["name"].as_str() != Some("seistect_launch_app"))
                .collect();
            Ok(json!({ "tools": tools }))
        }
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "seistect://workspace/summary",
                    "name": "SeisTect Workspace Summary",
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
                    "name": "SeisTect Live UI State",
                    "mimeType": "application/json"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            let cmd = match uri {
                "seistect://workspace/summary" => Some(AgentCommand::ListWorkspace),
                "seistect://workspace/story" => Some(AgentCommand::ManageStory {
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
                }),
                "seistect://workspace/provenance" => Some(AgentCommand::GetProvenanceLog),
                "seistect://workspace/ui_state" => Some(AgentCommand::GetLiveUiState),
                _ => None,
            };
            match cmd {
                Some(c) => executor("MCP-HTTP", c)
                    .map(|val| {
                        json!({
                            "contents": [{
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                            }]
                        })
                    })
                    .map_err(|e| (-32000, e)),
                None => Err((-32602, format!("Unknown resource URI: {uri}"))),
            }
        }
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(|n| n.as_str())
                .ok_or_else(|| (-32602, "Missing tool 'name'".to_string()));
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            name.and_then(|tool_name| {
                if tool_name == "seistect_launch_app" {
                    return Ok(json!({
                        "content": [{
                            "type": "text",
                            "text": "{\"already_running\":true,\"embedded\":true}"
                        }],
                        "isError": false
                    }));
                }
                let cmd = McpServer::parse_tool_command(tool_name, &args)
                    .map_err(|e| (-32602, e))?;
                match executor("MCP-Agent", cmd) {
                    Ok(data) => {
                        let mut content = vec![json!({
                            "type": "text",
                            "text": serde_json::to_string_pretty(&data).unwrap_or_default()
                        })];
                        if tool_name == "seistect_capture_live_viewport"
                            || tool_name == "seistect_render_visual_probe"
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
            })
        }
        other => Err((-32601, format!("Method not found: {other}"))),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, message)) => {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
        }
    })
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    if !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::WorkspaceKernel;
    use seis_io::SyntheticConfig;
    use std::sync::Mutex;

    fn post_json(addr: SocketAddr, token: Option<&str>, body: &str) -> (String, String) {
        let mut s = TcpStream::connect(addr).expect("connect loopback http mcp");
        let auth = token
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (head, b) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        (head.to_string(), b.to_string())
    }

    #[test]
    fn loopback_http_mcp_authenticates_lists_and_executes_tools() {
        let kernel = Arc::new(Mutex::new(WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 24,
            ..Default::default()
        })));
        let k_exec = kernel.clone();
        let srv = LoopbackHttpMcpServer::spawn(Arc::new(move |actor, cmd| {
            k_exec.lock().unwrap().execute(actor, cmd)
        }))
        .expect("spawn http mcp");

        // Reject missing/bad bearer token
        let (head_unauth, _) = post_json(
            srv.addr(),
            Some("wrong-token"),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert!(head_unauth.contains("401"));

        // Authorized initialize -> tools/list -> tools/call
        let tok = srv.bearer_token().to_string();
        let (h1, b1) = post_json(
            srv.addr(),
            Some(&tok),
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        );
        assert!(h1.contains("200"));
        assert!(b1.contains("seistect-mcp"));

        let (_, b2) = post_json(
            srv.addr(),
            Some(&tok),
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
        );
        assert!(b2.contains("seistect_manage_structures"));
        assert!(b2.contains("seistect_highlight_structures"));
        assert!(!b2.contains("seistect_launch_app"));

        let (_, b3) = post_json(
            srv.addr(),
            Some(&tok),
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"seistect_list_workspace","arguments":{}}}"#,
        );
        assert!(b3.contains("structures"));
        assert!(b3.contains("faults"));
    }
}
