use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

pub const PROJECT_DIR_EXT: &str = "seistect";
pub const PROJECT_MANIFEST_NAME: &str = "project.json";
pub const DEFAULT_AUTO_SPILL_VOLUME_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB
pub const DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB

static NEXT_ATOMIC_SEQ: AtomicU64 = AtomicU64::new(1);

/// Disk-usage breakdown for a SeisTect project working directory.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProjectStorageStats {
    pub volumes_bytes: u64,
    pub interp_bytes: u64,
    pub agent_bytes: u64,
    pub cache_bytes: u64,
    pub exports_bytes: u64,
    pub state_bytes: u64,
    pub total_bytes: u64,
    pub volume_file_count: usize,
}

/// Advisory lock warning returned when opening a project that already has a `.lock` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectLockInfo {
    pub pid: u32,
    pub started_unix: u64,
    pub host: String,
}

/// Recent project entry persisted in the user's OS config directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentProjectEntry {
    pub name: String,
    pub path: PathBuf,
    pub survey_name: String,
    pub survey_dims: [usize; 3],
    pub volume_count: usize,
    pub last_opened_unix: u64,
}

/// Manages a SeisTect `.seistect` project working directory on disk.
///
/// Layout:
/// - `project.json` — manifest (survey, volume catalog, display/compute settings)
/// - `state/layout.json` — open tabs, 2-Up split, per-tab cameras & visibility, pane widths
/// - `state/autosave.json` — periodic crash-recovery snapshot
/// - `volumes/*.sbrk` — immutable versioned `64^3` `mmap`-backed seismic & attribute cubes
/// - `interp/` — horizons (metadata + binary `.f32` grids), faults, pointsets, wells, geobodies, hypotheses
/// - `agent/` — `provenance.jsonl`, `chat_history.json`, `probes/`
/// - `exports/` — default output folder for PNG/SEG-Y/ASCII/LAS deliverables
/// - `cache/` — disposable caches (flattener scratch, spectral RGB, thumbnails)
/// - `.lock` — advisory PID/host lock
pub struct ProjectWorkspace {
    root: PathBuf,
    name: String,
    is_scratch: bool,
    auto_spill_volume_bytes: u64,
    auto_spill_total_ram_bytes: u64,
    pending_gc: Vec<PathBuf>,
    owns_lock: bool,
}

impl ProjectWorkspace {
    /// Create an unassigned in-memory workspace placeholder without touching the filesystem.
    ///
    /// Used on initial application launch so SeisTect opens onto a clean blank canvas without
    /// creating any temporary/scratch folders on disk until the user explicitly opens or creates
    /// a real `.seistect` project.
    pub fn unassigned() -> Self {
        Self {
            root: PathBuf::new(),
            name: "No Project".to_string(),
            is_scratch: true,
            auto_spill_volume_bytes: DEFAULT_AUTO_SPILL_VOLUME_BYTES,
            auto_spill_total_ram_bytes: DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES,
            pending_gc: Vec::new(),
            owns_lock: false,
        }
    }

    /// Returns `true` if no project directory has been selected or created yet.
    pub fn is_unassigned(&self) -> bool {
        self.root.as_os_str().is_empty()
    }

    /// Create a temporary scratch project working directory under the OS cache directory so
    /// out-of-core `.sbrk` computation works immediately even before the user names a project.
    pub fn create_scratch(name: impl Into<String>) -> io::Result<Self> {
        let base = dirs::cache_dir()
            .unwrap_or_else(std::env::temp_dir)
            .join("seistect")
            .join("scratch");
        let seq = NEXT_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir_name = format!(
            "untitled_{}_{}_{}.{PROJECT_DIR_EXT}",
            std::process::id(),
            unix_now(),
            seq
        );
        let root = base.join(dir_name);
        let mut ws = Self {
            root,
            name: name.into(),
            is_scratch: true,
            auto_spill_volume_bytes: DEFAULT_AUTO_SPILL_VOLUME_BYTES,
            auto_spill_total_ram_bytes: DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES,
            pending_gc: Vec::new(),
            owns_lock: false,
        };
        ws.ensure_dirs()?;
        ws.write_lock();
        Ok(ws)
    }

    /// Create (or initialize) a named project working directory at `dir`.
    pub fn create_at(dir: impl AsRef<Path>, name: Option<String>) -> io::Result<Self> {
        let root = normalize_project_root(dir.as_ref());
        let proj_name = name.unwrap_or_else(|| infer_project_name(&root));
        let mut ws = Self {
            root,
            name: proj_name,
            is_scratch: false,
            auto_spill_volume_bytes: DEFAULT_AUTO_SPILL_VOLUME_BYTES,
            auto_spill_total_ram_bytes: DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES,
            pending_gc: Vec::new(),
            owns_lock: false,
        };
        ws.ensure_dirs()?;
        ws.write_lock();
        Ok(ws)
    }

    /// Open an existing `.seistect` project directory (accepts either the folder or `project.json`).
    /// Returns `(workspace, optional_existing_lock_info)`.
    pub fn open(dir_or_manifest: impl AsRef<Path>) -> Result<(Self, Option<ProjectLockInfo>), String> {
        let input = dir_or_manifest.as_ref();
        let root = if input
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case(PROJECT_MANIFEST_NAME))
        {
            input
                .parent()
                .ok_or_else(|| "Invalid project manifest path".to_string())?
                .to_path_buf()
        } else {
            input.to_path_buf()
        };
        if !root.is_dir() {
            return Err(format!(
                "Project directory does not exist: {}",
                root.display()
            ));
        }
        let manifest = root.join(PROJECT_MANIFEST_NAME);
        if !manifest.is_file() {
            return Err(format!(
                "Not a SeisTect project folder (missing {PROJECT_MANIFEST_NAME}): {}",
                root.display()
            ));
        }

        let existing_lock = read_lock_info(&root.join(".lock")).filter(|l| l.pid != std::process::id());
        let name = infer_project_name(&root);
        let mut ws = Self {
            root,
            name,
            is_scratch: false,
            auto_spill_volume_bytes: DEFAULT_AUTO_SPILL_VOLUME_BYTES,
            auto_spill_total_ram_bytes: DEFAULT_AUTO_SPILL_TOTAL_RAM_BYTES,
            pending_gc: Vec::new(),
            owns_lock: false,
        };
        ws.ensure_dirs().map_err(|e| e.to_string())?;
        ws.write_lock();
        Ok((ws, existing_lock))
    }

    /// Promote this workspace (typically a scratch session or Save-As) to a new destination folder.
    /// Copies any owned subdirectories (`volumes`, `interp`, `agent`, `exports`) into `dest_dir`
    /// while leaving source `.sbrk` files intact until callers re-open `Mmap` handles at the new root
    /// (critical for Windows `mmap` handle safety).
    pub fn copy_assets_to(&self, dest_dir: &Path) -> io::Result<PathBuf> {
        let dest_root = normalize_project_root(dest_dir);
        fs::create_dir_all(&dest_root)?;
        for sub in [
            "state",
            "volumes",
            "interp",
            "interp/horizons",
            "interp/wells",
            "agent",
            "agent/probes",
            "kernels",
            "exports",
            "cache",
        ] {
            fs::create_dir_all(dest_root.join(sub))?;
        }
        if !self.is_unassigned() && canonical_or_raw(&self.root) != canonical_or_raw(&dest_root) {
            for sub in ["volumes", "interp", "agent", "kernels", "exports"] {
                let src = self.root.join(sub);
                let dst = dest_root.join(sub);
                if src.is_dir() {
                    copy_dir_recursive(&src, &dst)?;
                }
            }
        }
        Ok(dest_root)
    }

    /// Switch this workspace's root after assets have been copied and callers have re-opened handles.
    pub fn switch_root(&mut self, new_root: PathBuf, new_name: Option<String>) -> io::Result<()> {
        let old_root = self.root.clone();
        let was_scratch = self.is_scratch;
        self.remove_lock();
        self.root = normalize_project_root(&new_root);
        self.name = new_name.unwrap_or_else(|| infer_project_name(&self.root));
        self.is_scratch = false;
        self.ensure_dirs()?;
        self.write_lock();
        if was_scratch
            && !old_root.as_os_str().is_empty()
            && canonical_or_raw(&old_root) != canonical_or_raw(&self.root)
        {
            let _ = fs::remove_dir_all(&old_root);
        }
        Ok(())
    }

    pub fn ensure_dirs(&self) -> io::Result<()> {
        if self.is_unassigned() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "No project workspace selected",
            ));
        }
        for dir in [
            self.root.clone(),
            self.state_dir(),
            self.volumes_dir(),
            self.interp_dir(),
            self.horizons_dir(),
            self.geobodies_dir(),
            self.wells_dir(),
            self.agent_dir(),
            self.probes_dir(),
            self.kernels_dir(),
            self.exports_dir(),
            self.cache_dir(),
        ] {
            fs::create_dir_all(dir)?;
        }
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    pub fn is_scratch(&self) -> bool {
        self.is_scratch
    }

    pub fn auto_spill_volume_bytes(&self) -> u64 {
        self.auto_spill_volume_bytes
    }

    pub fn auto_spill_total_ram_bytes(&self) -> u64 {
        self.auto_spill_total_ram_bytes
    }

    pub fn set_auto_spill_thresholds(&mut self, volume_bytes: u64, total_ram_bytes: u64) {
        self.auto_spill_volume_bytes = volume_bytes;
        self.auto_spill_total_ram_bytes = total_ram_bytes;
    }

    /// Decide whether a newly computed cube of `cube_bytes` should stream directly to `.sbrk`
    /// on disk instead of allocating an `InMemoryVolume` in RAM.
    pub fn should_auto_spill(&self, cube_bytes: u64, current_derived_ram_bytes: u64) -> bool {
        cube_bytes >= self.auto_spill_volume_bytes
            || current_derived_ram_bytes.saturating_add(cube_bytes) > self.auto_spill_total_ram_bytes
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.root.join(PROJECT_MANIFEST_NAME)
    }

    pub fn state_dir(&self) -> PathBuf {
        self.root.join("state")
    }

    pub fn layout_path(&self) -> PathBuf {
        self.state_dir().join("layout.json")
    }

    pub fn autosave_path(&self) -> PathBuf {
        self.state_dir().join("autosave.json")
    }

    pub fn volumes_dir(&self) -> PathBuf {
        self.root.join("volumes")
    }

    pub fn interp_dir(&self) -> PathBuf {
        self.root.join("interp")
    }

    pub fn horizons_dir(&self) -> PathBuf {
        self.interp_dir().join("horizons")
    }

    pub fn geobodies_dir(&self) -> PathBuf {
        self.interp_dir().join("geobodies")
    }

    pub fn wells_dir(&self) -> PathBuf {
        self.interp_dir().join("wells")
    }

    pub fn agent_dir(&self) -> PathBuf {
        self.root.join("agent")
    }

    pub fn provenance_path(&self) -> PathBuf {
        self.agent_dir().join("provenance.jsonl")
    }

    pub fn chat_history_path(&self) -> PathBuf {
        self.agent_dir().join("chat_history.json")
    }

    pub fn geology_memory_path(&self) -> PathBuf {
        self.agent_dir().join("geology_memory.json")
    }

    pub fn probes_dir(&self) -> PathBuf {
        self.agent_dir().join("probes")
    }

    pub fn kernels_dir(&self) -> PathBuf {
        self.root.join("kernels")
    }

    pub fn exports_dir(&self) -> PathBuf {
        self.root.join("exports")
    }

    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    pub fn lock_path(&self) -> PathBuf {
        self.root.join(".lock")
    }

    /// Allocate a fresh, immutable, versioned forward-slash relative path inside `volumes/`,
    /// e.g. `"volumes/003_sweetness_v1.sbrk"`, guaranteeing we never overwrite an open Windows `mmap`.
    pub fn allocate_volume_rel_path(&self, id: usize, label: &str) -> String {
        let slug = sanitize_slug(label);
        for version in 1u32..10_000 {
            let rel = format!("volumes/{id:03}_{slug}_v{version}.sbrk");
            if !self.root.join(&rel).exists() {
                return rel;
            }
        }
        let seq = NEXT_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("volumes/{id:03}_{slug}_{seq}.sbrk")
    }

    /// Resolve a portable forward-slash relative path safely inside this project root.
    pub fn resolve_rel_path(&self, rel: &str) -> Result<PathBuf, String> {
        if self.is_unassigned() {
            return Err("No project directory selected".to_string());
        }
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() {
            return Err(format!("Expected relative project path, got '{rel}'"));
        }
        let mut out = self.root.clone();
        for comp in rel_path.components() {
            match comp {
                Component::Normal(seg) => out.push(seg),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(format!("Disallowed path traversal in project path '{rel}'"));
                }
            }
        }
        Ok(out)
    }

    /// Queue an obsolete `.sbrk` file for deletion (immediately if unlocked, otherwise deferred
    /// for Windows `Mmap` handle release).
    pub fn schedule_gc(&mut self, path: PathBuf) {
        if fs::remove_file(&path).is_err() && path.exists() {
            if !self.pending_gc.contains(&path) {
                self.pending_gc.push(path);
            }
        }
    }

    /// Attempt to delete all deferred files in `pending_gc`. Returns count removed.
    pub fn sweep_gc(&mut self) -> usize {
        let mut removed = 0usize;
        self.pending_gc.retain(|p| {
            if !p.exists() {
                false
            } else if fs::remove_file(p).is_ok() {
                removed += 1;
                false
            } else {
                true
            }
        });
        removed
    }

    /// Remove any `.sbrk` / `.tmp` files in `volumes/` that are not in `active_rel_paths`.
    /// Returns `(files_removed, bytes_freed)`.
    pub fn compact_unused_volumes(&mut self, active_rel_paths: &HashSet<String>) -> (usize, u64) {
        self.sweep_gc();
        let mut removed = 0usize;
        let mut freed = 0u64;
        let Ok(entries) = fs::read_dir(self.volumes_dir()) else {
            return (0, 0);
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let rel = format!("volumes/{fname}");
            if active_rel_paths.contains(&rel) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            if fs::remove_file(&path).is_ok() {
                removed += 1;
                freed = freed.saturating_add(size);
            } else {
                self.schedule_gc(path);
            }
        }
        (removed, freed)
    }

    /// Delete all files inside `cache/` while keeping the directory intact.
    pub fn purge_cache(&self) -> (usize, u64) {
        let cache = self.cache_dir();
        let (files, bytes) = dir_usage(&cache);
        if cache.is_dir() {
            let _ = fs::remove_dir_all(&cache);
        }
        let _ = fs::create_dir_all(&cache);
        (files, bytes)
    }

    /// Compute disk usage across all project subdirectories.
    pub fn storage_summary(&self) -> ProjectStorageStats {
        if self.is_unassigned() {
            return ProjectStorageStats::default();
        }
        let (vol_cnt, volumes_bytes) = dir_usage(&self.volumes_dir());
        let (_, interp_bytes) = dir_usage(&self.interp_dir());
        let (_, agent_bytes) = dir_usage(&self.agent_dir());
        let (_, cache_bytes) = dir_usage(&self.cache_dir());
        let (_, exports_bytes) = dir_usage(&self.exports_dir());
        let (_, state_bytes) = dir_usage(&self.state_dir());
        let manifest_bytes = fs::metadata(self.manifest_path())
            .map(|m| m.len())
            .unwrap_or(0);
        let total_bytes = volumes_bytes
            + interp_bytes
            + agent_bytes
            + cache_bytes
            + exports_bytes
            + state_bytes
            + manifest_bytes;
        ProjectStorageStats {
            volumes_bytes,
            interp_bytes,
            agent_bytes,
            cache_bytes,
            exports_bytes,
            state_bytes: state_bytes + manifest_bytes,
            total_bytes,
            volume_file_count: vol_cnt,
        }
    }

    fn write_lock(&mut self) {
        let host = std::env::var("HOSTNAME")
            .or_else(|_| std::env::var("COMPUTERNAME"))
            .unwrap_or_else(|_| "local".into());
        let info = ProjectLockInfo {
            pid: std::process::id(),
            started_unix: unix_now(),
            host,
        };
        if write_json_atomic(&self.lock_path(), &info).is_ok() {
            self.owns_lock = true;
        }
    }

    fn remove_lock(&mut self) {
        if !self.owns_lock {
            return;
        }
        let lock = self.lock_path();
        if read_lock_info(&lock).is_none_or(|l| l.pid == std::process::id()) {
            let _ = fs::remove_file(&lock);
        }
        self.owns_lock = false;
    }
}

impl Drop for ProjectWorkspace {
    fn drop(&mut self) {
        self.remove_lock();
        self.sweep_gc();
        if self.is_scratch && !self.root.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

/// Atomically serialize JSON to a temp file and rename into `path` (Windows-safe).
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    write_bytes_atomic(path, &bytes)
}

/// Atomically write raw bytes to a temp file and replace `path` (Windows-safe).
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let seq = NEXT_ATOMIC_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp = path.with_file_name(format!(".{fname}.{}.{seq}.tmp", std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        let _ = f.sync_data();
    }
    if let Err(err) = fs::rename(&tmp, path) {
        #[cfg(windows)]
        {
            let _ = fs::remove_file(path);
            if let Err(e2) = fs::rename(&tmp, path) {
                let _ = fs::remove_file(&tmp);
                return Err(e2);
            }
            let _ = err;
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
    }
    Ok(())
}

/// Write a slice of `f32` values in portable little-endian binary format atomically.
pub fn write_f32_slice_atomic(path: &Path, values: &[f32]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(values.len() * 4);
    for &v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes_atomic(path, &buf)
}

/// Read a little-endian binary `f32` array from disk.
pub fn read_f32_vec(path: &Path) -> io::Result<Vec<f32>> {
    let mut f = File::open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "binary f32 file length is not a multiple of 4",
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Global path for the user's recent projects list.
pub fn recent_projects_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("seistect")
        .join("recent_projects.json")
}

/// Load the user's recent projects list (filtering out deleted directories).
pub fn load_recent_projects() -> Vec<RecentProjectEntry> {
    let path = recent_projects_path();
    let Ok(txt) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut list: Vec<RecentProjectEntry> = serde_json::from_str(&txt).unwrap_or_default();
    list.retain(|e| e.path.join(PROJECT_MANIFEST_NAME).is_file());
    list.sort_by(|a, b| b.last_opened_unix.cmp(&a.last_opened_unix));
    list
}

/// Record (or bump to top) a project in the user's recent projects list.
pub fn record_recent_project(mut entry: RecentProjectEntry) {
    if entry.last_opened_unix == 0 {
        entry.last_opened_unix = unix_now();
    }
    let key = canonical_or_raw(&entry.path);
    let mut list = load_recent_projects();
    list.retain(|e| canonical_or_raw(&e.path) != key);
    list.insert(0, entry);
    list.truncate(12);
    let _ = write_json_atomic(&recent_projects_path(), &list);
}

/// Remove a path from the recent projects list.
pub fn remove_recent_project(path: &Path) {
    let key = canonical_or_raw(path);
    let mut list = load_recent_projects();
    list.retain(|e| canonical_or_raw(&e.path) != key);
    let _ = write_json_atomic(&recent_projects_path(), &list);
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
        if out.len() >= 36 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "volume".to_string()
    } else {
        trimmed
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn normalize_project_root(path: &Path) -> PathBuf {
    let has_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(PROJECT_DIR_EXT));
    if has_ext {
        path.to_path_buf()
    } else {
        let mut s = path.as_os_str().to_os_string();
        s.push(".");
        s.push(PROJECT_DIR_EXT);
        PathBuf::from(s)
    }
}

fn infer_project_name(root: &Path) -> String {
    root.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled")
        .to_string()
}

fn read_lock_info(path: &Path) -> Option<ProjectLockInfo> {
    let txt = fs::read_to_string(path).ok()?;
    serde_json::from_str(&txt).ok()
}

fn canonical_or_raw(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn dir_usage(dir: &Path) -> (usize, u64) {
    let mut files = 0usize;
    let mut bytes = 0u64;
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            let (cf, cb) = dir_usage(&p);
            files += cf;
            bytes = bytes.saturating_add(cb);
        } else if let Ok(meta) = entry.metadata() {
            files += 1;
            bytes = bytes.saturating_add(meta.len());
        }
    }
    (files, bytes)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_workspace_lifecycle_relative_paths_and_compact() {
        let tmp_base = std::env::temp_dir().join(format!(
            "seistect_proj_test_{}_{}",
            std::process::id(),
            unix_now()
        ));
        let proj_dir = tmp_base.join("F3_Demo");
        let mut ws = ProjectWorkspace::create_at(&proj_dir, Some("F3 Demo".into())).unwrap();
        assert!(ws.root().ends_with("F3_Demo.seistect"));
        assert!(!ws.is_scratch());
        assert!(ws.volumes_dir().is_dir());
        assert!(ws.interp_dir().is_dir());
        assert!(ws.agent_dir().is_dir());
        assert!(ws.lock_path().is_file());

        // Versioned immutable volume filenames
        let rel1 = ws.allocate_volume_rel_path(1, "Sweetness (GSD)");
        assert_eq!(rel1, "volumes/001_sweetness_gsd_v1.sbrk");
        let abs1 = ws.resolve_rel_path(&rel1).unwrap();
        write_bytes_atomic(&abs1, &[1, 2, 3, 4]).unwrap();

        let rel2 = ws.allocate_volume_rel_path(1, "Sweetness (GSD)");
        assert_eq!(rel2, "volumes/001_sweetness_gsd_v2.sbrk");
        let abs2 = ws.resolve_rel_path(&rel2).unwrap();
        write_bytes_atomic(&abs2, &[5, 6, 7, 8, 9, 10]).unwrap();

        // Reject path traversal
        assert!(ws.resolve_rel_path("../outside.sbrk").is_err());

        // Binary f32 grid roundtrip
        let grid_path = ws.horizons_dir().join("h_0.f32");
        let vals = vec![1.5f32, f32::NAN, -42.25, 0.0];
        write_f32_slice_atomic(&grid_path, &vals).unwrap();
        let read_back = read_f32_vec(&grid_path).unwrap();
        assert_eq!(read_back.len(), 4);
        assert_eq!(read_back[0], 1.5);
        assert!(read_back[1].is_nan());
        assert_eq!(read_back[2], -42.25);

        // Compact removes unreferenced rel1 while keeping active rel2
        let mut active = HashSet::new();
        active.insert(rel2.clone());
        let (removed, freed) = ws.compact_unused_volumes(&active);
        assert_eq!(removed, 1);
        assert_eq!(freed, 4);
        assert!(!abs1.exists());
        assert!(abs2.exists());

        // Auto-spill threshold check
        assert!(!ws.should_auto_spill(16 * 1024 * 1024, 0));
        assert!(ws.should_auto_spill(64 * 1024 * 1024, 0));
        assert!(ws.should_auto_spill(16 * 1024 * 1024, 505 * 1024 * 1024));

        // Write manifest so open() succeeds
        write_json_atomic(&ws.manifest_path(), &serde_json::json!({"version": 3})).unwrap();
        let root_clone = ws.root().to_path_buf();
        drop(ws);
        assert!(!root_clone.join(".lock").exists());

        let (reopened, lock_warn) = ProjectWorkspace::open(&root_clone).unwrap();
        assert!(lock_warn.is_none());
        assert_eq!(reopened.root(), root_clone);
        drop(reopened);

        let _ = fs::remove_dir_all(&tmp_base);
    }

    #[test]
    fn scratch_workspace_cleans_up_on_drop() {
        let ws = ProjectWorkspace::create_scratch("Scratch").unwrap();
        let root = ws.root().to_path_buf();
        assert!(root.is_dir());
        drop(ws);
        assert!(!root.exists());
    }

    #[test]
    fn unassigned_workspace_creates_nothing_on_disk() {
        let ws = ProjectWorkspace::unassigned();
        assert!(ws.is_unassigned());
        assert!(ws.is_scratch());
        assert_eq!(ws.name(), "No Project");
        assert!(ws.root().as_os_str().is_empty());
        assert!(ws.ensure_dirs().is_err());
        assert!(ws.resolve_rel_path("volumes/test.sbrk").is_err());
        assert_eq!(ws.storage_summary().total_bytes, 0);
        drop(ws);
    }
}
