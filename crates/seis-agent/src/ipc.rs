use std::io::{BufRead, BufReader, Write};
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

/// Resolve the per-user live IPC socket path.
///
/// Priority:
/// 1. `SEISTECT_LIVE_SOCK` environment variable
/// 2. `$XDG_RUNTIME_DIR/seistect-live.sock` (when writable)
/// 3. `<temp_dir>/seistect-live-<user>.sock`
pub fn default_socket_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("SEISTECT_LIVE_SOCK") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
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
    std::env::temp_dir().join(format!("seistect-live-{safe_user}.sock"))
}

/// Client error differentiating "desktop app is not running" (`Unavailable`) from real protocol/command errors.
#[derive(Debug)]
pub enum BridgeClientError {
    Unavailable(std::io::Error),
    Protocol(String),
}

#[cfg(unix)]
mod unix_impl {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};

    use super::*;

    /// Per-user Unix domain socket listener with automatic stale-socket cleanup and `0600` permissions.
    pub struct LiveBridgeListener {
        listener: UnixListener,
        path: PathBuf,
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
            })
        }

        pub fn path(&self) -> &Path {
            &self.path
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
        let _ = stream.set_read_timeout(Some(Duration::from_secs(90)));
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
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| BridgeClientError::Protocol(format!("IPC read failed: {e}")))?;
        if n == 0 {
            return Err(BridgeClientError::Protocol(
                "Live desktop closed connection before replying".into(),
            ));
        }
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
        let reader = BufReader::new(stream);
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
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

#[cfg(not(unix))]
mod tcp_fallback_impl {
    use std::net::{TcpListener, TcpStream};

    use super::*;

    pub struct LiveBridgeListener {
        listener: TcpListener,
        path: PathBuf,
    }

    impl LiveBridgeListener {
        pub fn bind(path: &Path) -> Result<Self, std::io::Error> {
            let listener = TcpListener::bind("127.0.0.1:17432")?;
            Ok(Self {
                listener,
                path: path.to_path_buf(),
            })
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn accept(&self) -> std::io::Result<TcpStream> {
            let (stream, _) = self.listener.accept()?;
            Ok(stream)
        }
    }

    pub fn send_request(
        _socket_path: &Path,
        req: &LiveBridgeRequest,
    ) -> Result<LiveBridgeResponse, BridgeClientError> {
        let mut stream =
            TcpStream::connect("127.0.0.1:17432").map_err(BridgeClientError::Unavailable)?;
        let mut payload =
            serde_json::to_string(req).map_err(|e| BridgeClientError::Protocol(e.to_string()))?;
        payload.push('\n');
        stream
            .write_all(payload.as_bytes())
            .map_err(|e| BridgeClientError::Protocol(e.to_string()))?;
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| BridgeClientError::Protocol(e.to_string()))?;
        serde_json::from_str(line.trim()).map_err(|e| BridgeClientError::Protocol(e.to_string()))
    }

    pub fn serve_connection<F>(stream: TcpStream, mut handler: F)
    where
        F: FnMut(LiveBridgeRequest) -> LiveBridgeResponse,
    {
        let Ok(mut writer) = stream.try_clone() else {
            return;
        };
        let reader = BufReader::new(stream);
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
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
pub use unix_impl::{LiveBridgeListener, send_request, serve_connection};

#[cfg(not(unix))]
pub use tcp_fallback_impl::{LiveBridgeListener, send_request, serve_connection};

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
        let listener = LiveBridgeListener::bind(&sock_path).expect("bind unix socket");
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
}
