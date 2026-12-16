//! Cross-platform subprocess launching & lifecycle helpers (Windows + Linux + macOS).
//!
//! Handles the Windows-specific pitfalls of spawning CLI harnesses (ACP / `pi` / Node / Python)
//! and stdio MCP servers from a native GPUI desktop application:
//! - Resolves `.exe`, `.cmd`, and `.bat` shims via `PATHEXT` (`which`).
//! - Suppresses flashing console windows via `CREATE_NO_WINDOW`.
//! - Attaches spawned child trees to a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
//!   on Windows or a dedicated process group on Unix so closing or crashing `seistect-gpui`
//!   never leaves orphaned grandchild processes.
//! - Forces UTF-8 stdio pipes (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`).

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

/// Win32 `CREATE_NO_WINDOW` creation flag: prevents console apps from popping up a terminal window.
#[cfg(windows)]
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Win32 `CREATE_NEW_PROCESS_GROUP` creation flag.
#[cfg(windows)]
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// Win32 `DETACHED_PROCESS` creation flag.
#[cfg(windows)]
pub const DETACHED_PROCESS: u32 = 0x0000_0008;

/// Append the platform executable suffix (`".exe"` on Windows, `""` on Unix) if not already present.
pub fn exe_name(base_name: &str) -> String {
    let suffix = std::env::consts::EXE_SUFFIX;
    if suffix.is_empty() || base_name.ends_with(suffix) {
        base_name.to_string()
    } else {
        format!("{base_name}{suffix}")
    }
}

/// Locate a sibling SeisTect binary (e.g. `"seistect-mcp"` or `"seistect-gpui"`) next to the
/// current executable, or in `<workspace_root>/target/{release,debug}/`.
pub fn find_sibling_binary(base_name: &str, workspace_root: Option<&Path>) -> Option<PathBuf> {
    let bin_name = exe_name(base_name);
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join(&bin_name));
        // If running from target/debug/deps (e.g. integration tests), check parent target dir too.
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join(&bin_name));
        }
    }
    if let Some(root) = workspace_root {
        candidates.push(root.join("target").join("release").join(&bin_name));
        candidates.push(root.join("target").join("debug").join(&bin_name));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("target").join("release").join(&bin_name));
        candidates.push(cwd.join("target").join("debug").join(&bin_name));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Resolve a program name or path using `PATH` + `PATHEXT` (handles `.exe`, `.cmd`, `.bat` on Windows).
pub fn resolve_executable(program: &str) -> PathBuf {
    let direct = PathBuf::from(program);
    if direct.is_file() {
        return direct;
    }
    which::which(program).unwrap_or(direct)
}

/// Return true if a path looks like a Windows batch/cmd shim (`.cmd` or `.bat`, case-insensitive).
pub fn is_windows_cmd_shim(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cmd") || ext.eq_ignore_ascii_case("bat"))
}

/// Quote a single argument safely for `cmd.exe /d /s /c "..."` on Windows.
///
/// Strips NUL/CR/LF control characters that could split batch commands, escapes `%` so
/// `cmd.exe` cannot expand environment variables, and avoids MSVC `\"` escaping (which
/// `cmd.exe` does not treat as an escaped quote).
pub fn quote_cmd_arg(arg: &str) -> String {
    let clean: String = arg
        .chars()
        .filter(|&c| c != '\r' && c != '\n' && c != '\0')
        .collect();
    if clean.is_empty() {
        return "\"\"".to_string();
    }
    let needs_quotes = clean.chars().any(|c| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '&' | '|' | '<' | '>' | '^' | '%' | '(' | ')' | ';' | ',' | '=' | '!'
            )
    });
    if !needs_quotes {
        return clean;
    }
    let mut out = String::with_capacity(clean.len() + 4);
    out.push('"');
    for ch in clean.chars() {
        match ch {
            // Inside `cmd.exe /s /c`, doubled quotes pass a literal `"` without prematurely closing.
            '"' => out.push_str("\"\""),
            // Break `%VAR%` expansion safely inside quotes by exiting/re-entering quotes around `^%`.
            '%' => out.push_str("\"^%\""),
            '!' => out.push_str("\"^!\""),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Build the full `cmd.exe /d /s /c` command string for a `.cmd`/`.bat` executable + arguments.
pub fn format_cmd_shim_line(exe: &Path, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(quote_cmd_arg(&exe.to_string_lossy()));
    for arg in args {
        parts.push(quote_cmd_arg(arg));
    }
    format!("\"{}\"", parts.join(" "))
}

/// Configure a `std::process::Command` so it never flashes a console window on Windows.
pub fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Configure a `std::process::Command` to run detached from the parent process group / console
/// (used when launching the GUI app independently from `seistect-mcp`).
pub fn apply_detached(cmd: &mut Command) {
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS);
    }
}

/// Apply UTF-8 and non-colorized environment defaults for clean JSON-RPC stdio pipes.
pub fn apply_utf8_stdio_env(cmd: &mut Command) {
    cmd.env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("NO_COLOR", "1");
}

/// Build a cross-platform `std::process::Command` with `.cmd`/`.bat` shim handling,
/// `CREATE_NO_WINDOW`, UTF-8 stdio env, and process-group isolation ready for `ManagedChild::spawn`.
pub fn build_command(
    program: &str,
    args: &[String],
    cwd: Option<&Path>,
    extra_env: &[(String, String)],
) -> Command {
    let resolved = resolve_executable(program);
    let mut cmd = if cfg!(windows) && is_windows_cmd_shim(&resolved) {
        let mut c = Command::new("cmd.exe");
        #[cfg(windows)]
        {
            c.raw_arg("/d /s /c");
            c.raw_arg(format_cmd_shim_line(&resolved, args));
        }
        #[cfg(not(windows))]
        {
            c.args(["/d", "/s", "/c", &format_cmd_shim_line(&resolved, args)]);
        }
        c
    } else {
        let mut c = Command::new(&resolved);
        c.args(args);
        c
    };

    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    apply_utf8_stdio_env(&mut cmd);
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    apply_no_window(&mut cmd);
    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    cmd
}

/// Platform handle that keeps a child process tree tied to the lifetime of `ManagedChild`.
#[cfg(windows)]
struct JobObjectGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for JobObjectGuard {}
#[cfg(windows)]
unsafe impl Sync for JobObjectGuard {}

#[cfg(windows)]
impl JobObjectGuard {
    fn attach(child: &Child) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            let proc_handle = child.as_raw_handle();
            if AssignProcessToJobObject(job, proc_handle) == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self { handle: job })
        }
    }
}

#[cfg(windows)]
impl Drop for JobObjectGuard {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

/// Managed subprocess whose entire child process tree is terminated automatically when dropped
/// or explicitly killed via [`ManagedChild::kill_tree`].
pub struct ManagedChild {
    child: Child,
    exited: bool,
    #[cfg(windows)]
    _job: Option<JobObjectGuard>,
}

impl ManagedChild {
    /// Spawn a configured `Command` (typically constructed via [`build_command`]) with piped
    /// stdin/stdout/stderr and attach process-tree cleanup guards.
    pub fn spawn_piped(mut cmd: Command) -> io::Result<Self> {
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = cmd.spawn()?;
        #[cfg(windows)]
        let _job = JobObjectGuard::attach(&child);
        Ok(Self {
            child,
            exited: false,
            #[cfg(windows)]
            _job,
        })
    }

    /// Return the OS process ID.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Borrow the underlying `std::process::Child`.
    pub fn child_mut(&mut self) -> &mut Child {
        &mut self.child
    }

    /// Take piped stdin handle.
    pub fn take_stdin(&mut self) -> Option<std::process::ChildStdin> {
        self.child.stdin.take()
    }

    /// Take piped stdout handle.
    pub fn take_stdout(&mut self) -> Option<std::process::ChildStdout> {
        self.child.stdout.take()
    }

    /// Take piped stderr handle.
    pub fn take_stderr(&mut self) -> Option<std::process::ChildStderr> {
        self.child.stderr.take()
    }

    /// Non-blocking check for whether the child has exited.
    pub fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        let res = self.child.try_wait()?;
        if res.is_some() {
            self.exited = true;
        }
        Ok(res)
    }

    /// Terminate the child and its entire process tree cleanly.
    pub fn kill_tree(&mut self) {
        if self.exited {
            return;
        }
        #[cfg(unix)]
        {
            let pgid = self.child.id() as libc::pid_t;
            if pgid > 0 {
                unsafe {
                    libc::kill(-pgid, libc::SIGTERM);
                }
            }
            // Give the process group a short grace period, checking whether ANY member of the
            // process group is still alive (not just the direct wrapper leader).
            for _ in 0..5 {
                let leader_done = matches!(self.child.try_wait(), Ok(Some(_)));
                if leader_done {
                    self.exited = true;
                }
                let pgroup_alive = pgid > 0 && unsafe { libc::kill(-pgid, 0) == 0 };
                if self.exited && !pgroup_alive {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            if pgid > 0 {
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
            if !self.exited {
                let _ = self.child.kill();
                let _ = self.child.wait();
                self.exited = true;
            }
        }

        #[cfg(windows)]
        {
            let pid = self.child.id();
            let had_job = self._job.is_some();
            let _ = self.child.kill();
            // Dropping the Job Object handle immediately kills every remaining process in the job.
            self._job = None;
            if !had_job && pid > 0 {
                let mut tk = Command::new("taskkill");
                tk.args(["/F", "/T", "/PID", &pid.to_string()])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                apply_no_window(&mut tk);
                let _ = tk.status();
            }
            let _ = self.child.wait();
            self.exited = true;
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.kill_tree();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cmd_shim_detection_and_quoting() {
        assert!(is_windows_cmd_shim(Path::new("C:\\Users\\me\\pi.CMD")));
        assert!(is_windows_cmd_shim(Path::new("npx.bat")));
        assert!(!is_windows_cmd_shim(Path::new("seistect-mcp.exe")));
        assert!(!is_windows_cmd_shim(Path::new("/usr/bin/pi")));

        assert_eq!(quote_cmd_arg("simple"), "simple");
        assert_eq!(quote_cmd_arg("hello world"), "\"hello world\"");
        assert_eq!(quote_cmd_arg(""), "\"\"");
        let line = format_cmd_shim_line(
            Path::new("C:\\Program Files\\nodejs\\pi.cmd"),
            &["--mode".into(), "rpc".into(), "a & b".into()],
        );
        assert_eq!(
            line,
            "\"\"C:\\Program Files\\nodejs\\pi.cmd\" --mode rpc \"a & b\"\""
        );
    }

    #[test]
    fn exe_name_appends_platform_suffix_once() {
        let name = exe_name("seistect-mcp");
        assert_eq!(name, format!("seistect-mcp{}", std::env::consts::EXE_SUFFIX));
        assert_eq!(exe_name(&name), name);
    }

    #[test]
    fn managed_child_spawns_and_cleans_up() {
        #[cfg(unix)]
        let cmd = build_command("sh", &["-c".into(), "echo hello_seistect".into()], None, &[]);
        #[cfg(windows)]
        let cmd = build_command(
            "cmd.exe",
            &["/c".into(), "echo hello_seistect".into()],
            None,
            &[],
        );

        let mut child = ManagedChild::spawn_piped(cmd).expect("spawn echo child");
        let mut out = String::new();
        if let Some(mut stdout) = child.take_stdout() {
            use std::io::Read;
            let _ = stdout.read_to_string(&mut out);
        }
        assert!(out.contains("hello_seistect"));
    }
}
