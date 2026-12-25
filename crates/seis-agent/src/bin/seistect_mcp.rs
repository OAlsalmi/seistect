use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use seis_agent::{McpServer, WorkspaceKernel, default_socket_path};

fn main() {
    let mut headless = false;
    let mut embedded = std::env::var("SEISTECT_EMBEDDED")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut root: Option<PathBuf> = None;
    let mut socket_override: Option<PathBuf> = None;
    let mut volume_spec: Option<String> = None;
    let mut storage_dir: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--headless" => headless = true,
            "--embedded" => embedded = true,
            "--socket" => {
                if let Some(p) = args.next() {
                    socket_override = Some(PathBuf::from(p));
                }
            }
            "--volume" => {
                if let Some(v) = args.next() {
                    volume_spec = Some(v);
                    headless = true;
                }
            }
            "--storage-dir" => {
                if let Some(d) = args.next() {
                    storage_dir = Some(PathBuf::from(d));
                }
            }
            other if !other.starts_with('-') && root.is_none() => {
                root = Some(PathBuf::from(other));
            }
            _ => {}
        }
    }

    let workspace_root = root
        .or_else(|| std::env::var_os("SEISTECT_WORKSPACE").map(PathBuf::from))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let mut server = if headless {
        let kernel = if let Some(ref spec) = volume_spec {
            WorkspaceKernel::load_from_volume_spec(spec, &workspace_root, storage_dir.as_deref())
                .unwrap_or_else(|err| {
                    eprintln!("[seistect-mcp] Failed to load --volume '{spec}': {err}");
                    std::process::exit(1);
                })
        } else {
            WorkspaceKernel::load_f3_or_synthetic(&workspace_root)
        };
        McpServer::new(kernel)
    } else {
        let sock = socket_override.unwrap_or_else(default_socket_path);
        McpServer::new_auto_live(sock, workspace_root)
    };
    server.set_embedded(embedded);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        if let Some(resp) = server.handle_line(&line) {
            let _ = writeln!(out, "{resp}");
            let _ = out.flush();
        }
    }
}
