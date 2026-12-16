use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::kernel::AgentCommand;

/// NDJSON request sent from `seistect-mcp` (or any local agent client) to a live `seistect-gpui` session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveBridgeRequest {
    pub id: u64,
    pub actor: String,
    pub command: AgentCommand,
}

/// NDJSON response sent back from `seistect-gpui` to the requesting agent client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveBridgeResponse {
    pub id: u64,
    pub ok: bool,
    pub data: Option<Value>,
    pub error: Option<String>,
}

impl LiveBridgeResponse {
    pub fn ok(id: u64, data: Value) -> Self {
        Self {
            id,
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    pub fn err(id: u64, error: impl Into<String>) -> Self {
        Self {
            id,
            ok: false,
            data: None,
            error: Some(error.into()),
        }
    }
}

/// Resolve the per-user live IPC endpoint path.
///
/// Priority:
/// 1. `SEISTECT_LIVE_SOCK` environment variable
/// 2. On Unix: `$XDG_RUNTIME_DIR/seistect-live.sock` (when writable)
/// 3. On Windows: `%LOCALAPPDATA%\SeisTect\seistect-live-<user>.json`
/// 4. Fallback: `<temp_dir>/seistect-live-<user>.<sock|json>`
pub fn default_socket_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("SEISTECT_LIVE_SOCK") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(unix)]
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let dir = PathBuf::from(xdg.trim());
        if dir.is_dir() {
            return dir.join("seistect-live.sock");
        }
    }
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_else(|_| "local".to_string());
    let safe_user: String = user
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let safe_user = if safe_user.is_empty() {
        "local".to_string()
    } else {
        safe_user
    };

    #[cfg(not(unix))]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("SeisTect")
                    .join(format!("seistect-live-{safe_user}.json"));
            }
        }
        return std::env::temp_dir().join(format!("seistect-live-{safe_user}.json"));
    }

    #[cfg(unix)]
    std::env::temp_dir().join(format!("seistect-live-{safe_user}.sock"))
}

/// Client error differentiating "desktop app is not running" (`Unavailable`) from real protocol/command errors.
#[derive(Debug)]
pub enum BridgeClientError {
    Unavailable(std::io::Error),
    Protocol(String),
}

/// Constant-time byte comparison for IPC auth tokens.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Upper bound on a single NDJSON IPC frame (16 MiB) to prevent unbounded memory growth.
const MAX_IPC_FRAME_BYTES: u64 = 16 * 1024 * 1024;
/// Client read timeout for long-running full-cube compute commands (5 minutes).
const IPC_CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(300);

fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: u64) -> std::io::Result<Option<String>> {
    let mut line = String::new();
    let n = reader.take(max_bytes + 1).read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    if (line.len() as u64) > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("IPC frame exceeded maximum size of {max_bytes} bytes"),
        ));
    }
    Ok(Some(line))
}

/// Generate a 256-bit pseudo-random hex token using OS-seeded `RandomState` + process/time entropy.
fn generate_session_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut out = String::with_capacity(64);
    let now_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    for i in 0..4u64 {
        let s = RandomState::new();
        let mut h = s.build_hasher();
        h.write_u128(now_nanos);
        h.write_u32(pid);
        h.write_u64(i);
        let word = h.finish();
        out.push_str(&format!("{word:016x}"));
    }
    out
}

/// Authenticated ephemeral-port loopback TCP transport.
///
/// Compiled on all platforms so its auth/multi-window/stale-file behavior is tested under `cargo test`
/// everywhere, and used as the default live IPC transport on Windows (`#[cfg(not(unix))]`).
pub mod tcp_endpoint {
    use std::net::{SocketAddr, TcpListener, TcpStream};

    use super::*;

    /// Endpoint discovery file written next to `socket_path` on Windows/TCP hosts.
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct TcpEndpointInfo {
        pub addr: String,
        pub token: String,
        pub pid: u32,
    }

    #[derive(Debug, Serialize, Deserialize)]
    struct TcpWireEnvelope {
        token: String,
        #[serde(flatten)]
        request: LiveBridgeRequest,
    }

    /// Accepted TCP client stream paired with the server's expected per-session auth token.
    pub struct TcpBridgeStream {
        stream: TcpStream,
        expected_token: String,
    }

    /// Handle that cleanly wakes a blocking `TcpBridgeListener::accept()` loop and removes the
    /// discovery file on shutdown.
    #[derive(Clone)]
    pub struct TcpBridgeShutdown {
        addr: SocketAddr,
        path: PathBuf,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl TcpBridgeShutdown {
        pub fn is_shutdown(&self) -> bool {
            self.flag.load(std::sync::atomic::Ordering::SeqCst)
        }

        pub fn trigger(&self) {
            self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
            // Poke the loopback listener so a blocking `accept()` returns immediately.
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(120));
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Ephemeral loopback listener (`127.0.0.1:0`) with per-session auth token and endpoint file cleanup.
    pub struct TcpBridgeListener {
        listener: TcpListener,
        addr: SocketAddr,
        token: String,
        path: PathBuf,
        shutdown_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl TcpBridgeListener {
        pub fn bind(path: &Path) -> Result<Self, std::io::Error> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if path.exists() {
                // Probe whether another live SeisTect instance is actually answering with the
                // recorded auth token (guards against OS ephemeral port reuse by unrelated apps).
                if let Ok(raw) = std::fs::read_to_string(path)
                    && let Ok(info) = serde_json::from_str::<TcpEndpointInfo>(&raw)
                    && let Ok(addr) = info.addr.parse::<SocketAddr>()
                    && probe_live_seistect(addr, &info.token)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AddrInUse,
                        format!(
                            "Another live SeisTect instance (pid {}) is already listening at {}",
                            info.pid, info.addr
                        ),
                    ));
                }
                let _ = std::fs::remove_file(path);
            }

            let listener = TcpListener::bind("127.0.0.1:0")?;
            let addr = listener.local_addr()?;
            let token = generate_session_token();
            let info = TcpEndpointInfo {
                addr: addr.to_string(),
                token: token.clone(),
                pid: std::process::id(),
            };
            let json_bytes = serde_json::to_string_pretty(&info)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
            // Write atomically via a sibling temp file so concurrent readers never observe partial JSON.
            let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
            std::fs::write(&tmp_path, json_bytes)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ =
                    std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
            }
            if let Err(e) = std::fs::rename(&tmp_path, path) {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(e);
            }

            Ok(Self {
                listener,
                addr,
                token,
                path: path.to_path_buf(),
                shutdown_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            })
        }

        pub fn shutdown_handle(&self) -> TcpBridgeShutdown {
            TcpBridgeShutdown {
                addr: self.addr,
                path: self.path.clone(),
                flag: self.shutdown_flag.clone(),
            }
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn addr(&self) -> SocketAddr {
            self.addr
        }

        pub fn token(&self) -> &str {
            &self.token
        }

        pub fn display_endpoint(&self) -> String {
            format!("tcp://{} ({})", self.addr, self.path.display())
        }

        pub fn child_env_vars(&self) -> Vec<(String, String)> {
            vec![
                (
                    "SEISTECT_LIVE_SOCK".into(),
                    self.path.to_string_lossy().to_string(),
                ),
                ("SEISTECT_LIVE_ADDR".into(), self.addr.to_string()),
                ("SEISTECT_LIVE_TOKEN".into(), self.token.clone()),
            ]
        }

        pub fn accept(&self) -> std::io::Result<TcpBridgeStream> {
            let (stream, _) = self.listener.accept()?;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            Ok(TcpBridgeStream {
                stream,
                expected_token: self.token.clone(),
            })
        }
    }

    impl Drop for TcpBridgeListener {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Quick authenticated liveness probe so ephemeral port reuse by unrelated local services
    /// does not falsely block a fresh SeisTect launch.
    fn probe_live_seistect(addr: SocketAddr, token: &str) -> bool {
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(300)));
        let env = TcpWireEnvelope {
            token: token.to_string(),
            request: LiveBridgeRequest {
                id: 0,
                actor: "Probe".into(),
                command: AgentCommand::GetLiveUiState,
            },
        };
        let Ok(mut payload) = serde_json::to_string(&env) else {
            return false;
        };
        payload.push('\n');
        if stream.write_all(payload.as_bytes()).is_err() || stream.flush().is_err() {
            return false;
        }
        let mut reader = BufReader::new(stream);
        matches!(
            read_bounded_line(&mut reader, 64 * 1024),
            Ok(Some(line)) if serde_json::from_str::<LiveBridgeResponse>(line.trim()).is_ok()
        )
    }

    /// Resolve endpoint address + token from the JSON discovery file at `path`.
    fn resolve_from_file(path: &Path) -> Result<(SocketAddr, String), BridgeClientError> {
        let raw = std::fs::read_to_string(path).map_err(BridgeClientError::Unavailable)?;
        let info: TcpEndpointInfo = serde_json::from_str(&raw).map_err(|e| {
            BridgeClientError::Protocol(format!("Invalid live endpoint file {}: {e}", path.display()))
        })?;
        let addr = info.addr.parse::<SocketAddr>().map_err(|e| {
            BridgeClientError::Protocol(format!("Invalid address in endpoint file: {e}"))
        })?;
        Ok((addr, info.token))
    }

    /// Send an authenticated `LiveBridgeRequest` to an explicit `(addr, token)` pair.
    pub fn send_request_direct(
        addr: SocketAddr,
        token: &str,
        req: &LiveBridgeRequest,
    ) -> Result<LiveBridgeResponse, BridgeClientError> {
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
            .map_err(BridgeClientError::Unavailable)?;
        let _ = stream.set_read_timeout(Some(IPC_CLIENT_READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

        let env = TcpWireEnvelope {
            token: token.to_string(),
            request: req.clone(),
        };
        let mut payload =
            serde_json::to_string(&env).map_err(|e| BridgeClientError::Protocol(e.to_string()))?;
        payload.push('\n');
        stream
            .write_all(payload.as_bytes())
            .map_err(|e| BridgeClientError::Protocol(format!("IPC write failed: {e}")))?;
        stream
            .flush()
            .map_err(|e| BridgeClientError::Protocol(format!("IPC flush failed: {e}")))?;

        let mut reader = BufReader::new(stream);
        let Some(line) = read_bounded_line(&mut reader, MAX_IPC_FRAME_BYTES)
            .map_err(|e| BridgeClientError::Protocol(format!("IPC read failed: {e}")))?
        else {
            return Err(BridgeClientError::Protocol(
                "Live desktop closed connection before replying".into(),
            ));
        };
        serde_json::from_str::<LiveBridgeResponse>(line.trim())
            .map_err(|e| BridgeClientError::Protocol(format!("Invalid IPC response JSON: {e}")))
    }

    /// Send an authenticated `LiveBridgeRequest` by trying `SEISTECT_LIVE_ADDR`/`TOKEN` first
    /// and falling back to the JSON discovery file at `endpoint_path` if the env target is stale.
    pub fn send_request(
        endpoint_path: &Path,
        req: &LiveBridgeRequest,
    ) -> Result<LiveBridgeResponse, BridgeClientError> {
        if let (Ok(addr_s), Ok(tok)) = (
            std::env::var("SEISTECT_LIVE_ADDR"),
            std::env::var("SEISTECT_LIVE_TOKEN"),
        ) {
            let addr_s = addr_s.trim();
            let tok = tok.trim();
            if !addr_s.is_empty() && !tok.is_empty() {
                if let Ok(addr) = addr_s.parse::<SocketAddr>() {
                    match send_request_direct(addr, tok, req) {
                        Ok(resp) => return Ok(resp),
                        Err(BridgeClientError::Unavailable(_)) => {
                            // Env var may point to a restarted/closed desktop; try discovery file.
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        let (addr, token) = resolve_from_file(endpoint_path)?;
        send_request_direct(addr, &token, req)
    }

    /// Serve a single accepted TCP connection, validating `token` on every NDJSON request.
    pub fn serve_connection<F>(bridge: TcpBridgeStream, mut handler: F)
    where
        F: FnMut(LiveBridgeRequest) -> LiveBridgeResponse,
    {
        let Ok(mut writer) = bridge.stream.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(bridge.stream);
        while let Ok(Some(line)) = read_bounded_line(&mut reader, MAX_IPC_FRAME_BYTES) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let resp = match serde_json::from_str::<TcpWireEnvelope>(trimmed) {
                Ok(env) => {
                    if ct_eq(env.token.as_bytes(), bridge.expected_token.as_bytes()) {
                        handler(env.request)
                    } else {
                        LiveBridgeResponse::err(
                            env.request.id,
                            "Unauthorized: invalid SeisTect live bridge token",
                        )
                    }
                }
                Err(e) => LiveBridgeResponse::err(0, format!("Malformed LiveBridgeRequest: {e}")),
            };
            if let Ok(mut out) = serde_json::to_string(&resp) {
                out.push('\n');
                if writer.write_all(out.as_bytes()).is_err() || writer.flush().is_err() {
                    break;
                }
            }
        }
    }
}

#[cfg(unix)]
mod unix_impl {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};

    use super::*;

    /// Handle that cleanly wakes a blocking `LiveBridgeListener::accept()` loop and unlinks the
    /// Unix socket file on shutdown.
    #[derive(Clone)]
    pub struct LiveBridgeShutdown {
        path: PathBuf,
        flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl LiveBridgeShutdown {
        pub fn is_shutdown(&self) -> bool {
            self.flag.load(std::sync::atomic::Ordering::SeqCst)
        }

        pub fn trigger(&self) {
            self.flag.store(true, std::sync::atomic::Ordering::SeqCst);
            // Poke the Unix domain socket so a blocking `accept()` returns immediately.
            let _ = UnixStream::connect(&self.path);
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Per-user Unix domain socket listener with automatic stale-socket cleanup and `0600` permissions.
    pub struct LiveBridgeListener {
        listener: UnixListener,
        path: PathBuf,
        shutdown_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl LiveBridgeListener {
        pub fn bind(path: &Path) -> Result<Self, std::io::Error> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if path.exists() {
                // Probe whether another live SeisTect desktop instance is actively listening.
                match UnixStream::connect(path) {
                    Ok(_) => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::AddrInUse,
                            format!(
                                "Another live SeisTect instance is already listening on {}",
                                path.display()
                            ),
                        ));
                    }
                    Err(_) => {
                        // Stale socket file from a previous crash/kill -> safe to unlink.
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
            let listener = UnixListener::bind(path)?;
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
            Ok(Self {
                listener,
                path: path.to_path_buf(),
                shutdown_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            })
        }

        pub fn shutdown_handle(&self) -> LiveBridgeShutdown {
            LiveBridgeShutdown {
                path: self.path.clone(),
                flag: self.shutdown_flag.clone(),
            }
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn display_endpoint(&self) -> String {
            self.path.display().to_string()
        }

        pub fn child_env_vars(&self) -> Vec<(String, String)> {
            vec![(
                "SEISTECT_LIVE_SOCK".into(),
                self.path.to_string_lossy().to_string(),
            )]
        }

        pub fn accept(&self) -> std::io::Result<UnixStream> {
            let (stream, _) = self.listener.accept()?;
            let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
            Ok(stream)
        }
    }

    impl Drop for LiveBridgeListener {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Send a single `LiveBridgeRequest` over the Unix socket and wait for its `LiveBridgeResponse`.
    pub fn send_request(
        socket_path: &Path,
        req: &LiveBridgeRequest,
    ) -> Result<LiveBridgeResponse, BridgeClientError> {
        let mut stream =
            UnixStream::connect(socket_path).map_err(BridgeClientError::Unavailable)?;
        let _ = stream.set_read_timeout(Some(IPC_CLIENT_READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

        let mut payload =
            serde_json::to_string(req).map_err(|e| BridgeClientError::Protocol(e.to_string()))?;
        payload.push('\n');
        stream
            .write_all(payload.as_bytes())
            .map_err(|e| BridgeClientError::Protocol(format!("IPC write failed: {e}")))?;
        stream
            .flush()
            .map_err(|e| BridgeClientError::Protocol(format!("IPC flush failed: {e}")))?;

        let mut reader = BufReader::new(stream);
        let Some(line) = read_bounded_line(&mut reader, MAX_IPC_FRAME_BYTES)
            .map_err(|e| BridgeClientError::Protocol(format!("IPC read failed: {e}")))?
        else {
            return Err(BridgeClientError::Protocol(
                "Live desktop closed connection before replying".into(),
            ));
        };
        serde_json::from_str::<LiveBridgeResponse>(line.trim())
            .map_err(|e| BridgeClientError::Protocol(format!("Invalid IPC response JSON: {e}")))
    }

    /// Serve a single accepted UnixStream (supports multiple sequential NDJSON requests on one connection).
    pub fn serve_connection<F>(stream: UnixStream, mut handler: F)
    where
        F: FnMut(LiveBridgeRequest) -> LiveBridgeResponse,
    {
        let Ok(mut writer) = stream.try_clone() else {
            return;
        };
        let mut reader = BufReader::new(stream);
        while let Ok(Some(line)) = read_bounded_line(&mut reader, MAX_IPC_FRAME_BYTES) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let resp = match serde_json::from_str::<LiveBridgeRequest>(trimmed) {
                Ok(req) => handler(req),
                Err(e) => LiveBridgeResponse::err(0, format!("Malformed LiveBridgeRequest: {e}")),
            };
            if let Ok(mut out) = serde_json::to_string(&resp) {
                out.push('\n');
                if writer.write_all(out.as_bytes()).is_err() || writer.flush().is_err() {
                    break;
                }
            }
        }
    }
}

#[cfg(unix)]
pub use unix_impl::{LiveBridgeListener, LiveBridgeShutdown, send_request, serve_connection};

#[cfg(not(unix))]
pub use tcp_endpoint::{
    TcpBridgeListener as LiveBridgeListener, TcpBridgeShutdown as LiveBridgeShutdown, send_request,
    serve_connection,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::WorkspaceKernel;
    use seis_io::SyntheticConfig;
    use std::sync::{Arc, Mutex};
    use std::thread;

    #[test]
    fn live_ipc_socket_roundtrip_mutates_server_workspace() {
        let sock_path = std::env::temp_dir().join(format!(
            "seistect_ipc_test_{}_{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let listener = LiveBridgeListener::bind(&sock_path).expect("bind live socket");
        assert!(!listener.child_env_vars().is_empty());
        let kernel = Arc::new(Mutex::new(WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 32,
            ..Default::default()
        })));
        let k_srv = kernel.clone();

        // Accept two client requests then exit thread cleanly
        let handle = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok(stream) = listener.accept() {
                    let k = k_srv.clone();
                    serve_connection(stream, move |req| {
                        let mut guard = k.lock().unwrap();
                        match guard.execute(&req.actor, req.command) {
                            Ok(data) => LiveBridgeResponse::ok(req.id, data),
                            Err(err) => LiveBridgeResponse::err(req.id, err),
                        }
                    });
                }
            }
        });

        let r1 = send_request(
            &sock_path,
            &LiveBridgeRequest {
                id: 1,
                actor: "TestAgent".into(),
                command: AgentCommand::RunDiscoveryScan,
            },
        )
        .expect("ipc call 1");
        assert!(r1.ok);
        assert!(r1.data.unwrap()["hypotheses"].as_array().is_some());

        let r2 = send_request(
            &sock_path,
            &LiveBridgeRequest {
                id: 2,
                actor: "TestAgent".into(),
                command: AgentCommand::ListWorkspace,
            },
        )
        .expect("ipc call 2");
        assert!(r2.ok);
        assert!(r2.data.unwrap()["provenance_count"].as_u64().unwrap() >= 1);

        handle.join().expect("server thread joined");
        assert!(!kernel.lock().unwrap().hypotheses.is_empty());
    }

    #[test]
    fn windows_tcp_endpoint_authenticates_and_cleans_up_stale_files() {
        let ep_path = std::env::temp_dir().join(format!(
            "seistect_tcp_ep_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        // Seed a stale endpoint file pointing to a dead port -> bind must clean it up
        std::fs::write(
            &ep_path,
            r#"{"addr":"127.0.0.1:1","token":"stale","pid":999999}"#,
        )
        .unwrap();

        let listener = tcp_endpoint::TcpBridgeListener::bind(&ep_path).expect("bind tcp endpoint");
        let addr = listener.addr();
        let envs = listener.child_env_vars();
        assert!(envs.iter().any(|(k, _)| k == "SEISTECT_LIVE_ADDR"));
        assert!(envs.iter().any(|(k, _)| k == "SEISTECT_LIVE_TOKEN"));

        let srv = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok(stream) = listener.accept() {
                    tcp_endpoint::serve_connection(stream, |req| {
                        LiveBridgeResponse::ok(req.id, serde_json::json!({ "actor": req.actor }))
                    });
                }
            }
        });

        // 1. Valid token via discovery file succeeds
        let ok_resp = tcp_endpoint::send_request(
            &ep_path,
            &LiveBridgeRequest {
                id: 10,
                actor: "WinAgent".into(),
                command: AgentCommand::ListWorkspace,
            },
        )
        .expect("valid token request");
        assert!(ok_resp.ok);
        assert_eq!(ok_resp.data.unwrap()["actor"], "WinAgent");

        // 2. Wrong token is rejected
        let bad_resp = tcp_endpoint::send_request_direct(
            addr,
            "wrong-token",
            &LiveBridgeRequest {
                id: 11,
                actor: "Intruder".into(),
                command: AgentCommand::ListWorkspace,
            },
        )
        .expect("server replies with auth error");
        assert!(!bad_resp.ok);
        assert!(bad_resp.error.unwrap().contains("Unauthorized"));

        srv.join().expect("tcp server joined");
        assert!(!ep_path.exists(), "endpoint file removed on Drop");
    }

    #[test]
    fn live_bridge_shutdown_wakes_accept_and_removes_endpoint_file() {
        let ep_path = std::env::temp_dir().join(format!(
            "seistect_ipc_shutdown_test_{}_{}.ep",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let listener = LiveBridgeListener::bind(&ep_path).expect("bind live bridge");
        assert!(ep_path.exists(), "endpoint file created on bind");
        let shutdown = listener.shutdown_handle();
        let shutdown_loop = shutdown.clone();

        let srv = thread::spawn(move || {
            loop {
                let Ok(_stream) = listener.accept() else {
                    break;
                };
                if shutdown_loop.is_shutdown() {
                    break;
                }
            }
        });

        thread::sleep(Duration::from_millis(25));
        shutdown.trigger();
        srv.join().expect("acceptor exited cleanly on shutdown");
        assert!(!ep_path.exists(), "endpoint file removed on shutdown");
    }

    #[test]
    fn tcp_bridge_shutdown_wakes_accept_and_removes_discovery_file() {
        let ep_path = std::env::temp_dir().join(format!(
            "seistect_tcp_shutdown_test_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let listener = tcp_endpoint::TcpBridgeListener::bind(&ep_path).expect("bind tcp bridge");
        assert!(ep_path.exists(), "discovery file created on bind");
        let shutdown = listener.shutdown_handle();
        let shutdown_loop = shutdown.clone();

        let srv = thread::spawn(move || {
            loop {
                let Ok(_stream) = listener.accept() else {
                    break;
                };
                if shutdown_loop.is_shutdown() {
                    break;
                }
            }
        });

        thread::sleep(Duration::from_millis(25));
        shutdown.trigger();
        srv.join().expect("tcp acceptor exited cleanly on shutdown");
        assert!(!ep_path.exists(), "discovery file removed on shutdown");
    }
}
