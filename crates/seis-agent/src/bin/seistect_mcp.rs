use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use seis_agent::{McpServer, WorkspaceKernel};

fn main() {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let kernel = WorkspaceKernel::load_f3_or_synthetic(&root);
    let mut server = McpServer::new(kernel);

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
