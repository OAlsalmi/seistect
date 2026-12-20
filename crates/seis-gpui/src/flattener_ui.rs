use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_core::{SurvInfo, VolumeBrick};
use seis_interp::Horizon3D;
use seis_io::InMemoryVolume;
use serde::{Deserialize, Serialize};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_CONTROL, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    c,
};
use crate::widgets::{card, icon_action_button, sleek_slider, toggle_switch};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlattenMethod {
    HaleSlope,
    Wu2022Iterative,
}

impl FlattenMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HaleSlope => "hale",
            Self::Wu2022Iterative => "wu2022",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HaleSlope => "Hale (Slope · Fast)",
            Self::Wu2022Iterative => "Wu 2022 (Slope + DTW)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlattenBackend {
    Mojo,
    Gpu,
    Numpy,
}

impl FlattenBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mojo => "mojo",
            Self::Gpu => "gpu",
            Self::Numpy => "numpy",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mojo => "Mojo CPU",
            Self::Gpu => "GPU (HIP)",
            Self::Numpy => "NumPy",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlattenDisplayMode {
    Original,
    Flattened,
    Rgt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlattenerParams {
    pub method: FlattenMethod,
    pub backend: FlattenBackend,
    pub sigma1: f32,
    pub sigma2: f32,
    pub wu_niter: usize,
    pub lam: f32,
    pub use_active_horizon_barrier: bool,
}

impl Default for FlattenerParams {
    fn default() -> Self {
        Self {
            method: FlattenMethod::HaleSlope,
            backend: FlattenBackend::Mojo,
            sigma1: 6.0,
            sigma2: 6.0,
            wu_niter: 2,
            lam: 0.01,
            use_active_horizon_barrier: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlattenerMetrics {
    pub method: String,
    pub backend: String,
    pub elapsed_ms: f32,
    pub voxels: usize,
    pub cg_iters: usize,
    pub passes: usize,
    pub mean_stretch: f32,
    pub p99_shift_samples: f32,
    pub used_barrier: bool,
}

#[derive(Clone)]
pub struct FlattenerArtifacts {
    pub survey: SurvInfo,
    pub flattened_brick: VolumeBrick,
    pub rgt_brick: VolumeBrick,
    pub x1_brick: VolumeBrick,
    pub metrics: FlattenerMetrics,
}

#[derive(Serialize)]
struct BridgeConfig {
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    input_f32: String,
    output_dir: String,
    flattener_src: String,
    method: String,
    backend: String,
    sigma1: f32,
    sigma2: f32,
    niter: usize,
    lam: f32,
    barrier_horizon_f32: Option<String>,
}

/// Locate the user's `flattener` project Python executable (Pixi env with Mojo + NumPy + SciPy).
pub fn detect_flattener_python() -> Option<(PathBuf, PathBuf)> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("FLATTENER_DIR") {
        dirs.push(PathBuf::from(env_dir));
    }
    if let Ok(cwd) = std::env::current_dir()
        && let Some(parent) = cwd.parent()
    {
        dirs.push(parent.join("flattener"));
    }
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(PathBuf::from(format!("{home}/Projects/flattener")));
    }
    for dir in dirs {
        let py = dir.join(".pixi/envs/default/bin/python");
        let src = dir.join("src");
        if py.exists() && src.join("flattener").exists() {
            return Some((py, src));
        }
    }
    None
}

fn locate_bridge_script() -> PathBuf {
    let direct = PathBuf::from("scripts/run_flattener.py");
    if direct.exists() {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join("scripts/run_flattener.py");
            if cand.exists() {
                return cand;
            }
        }
    }
    direct
}

fn read_f32_brick(path: &Path, n_il: usize, n_xl: usize, n_z: usize) -> Result<VolumeBrick, String> {
    let expected = n_il * n_xl * n_z * 4;
    let mut raw = Vec::with_capacity(expected);
    File::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if raw.len() != expected {
        return Err(format!(
            "unexpected size for {}: got {} bytes, expected {}",
            path.display(),
            raw.len(),
            expected
        ));
    }
    let mut vals = Vec::with_capacity(n_il * n_xl * n_z);
    for chunk in raw.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(VolumeBrick::from_vec(n_il, n_xl, n_z, vals))
}

fn write_f32_slice(path: &Path, data: &[f32]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&bytes)
        .map_err(|e| format!("write {}: {e}", path.display()))
}

impl SeisWorkstation {
    /// Launch 3D Flattening & RGT — preferring a mounted native Mojo/C Plugin ABI v3 flattener
    /// (`mojo.rgt.native_flatten` / `seis.rgt.hale_flatten`, zero Python overhead, zero temp `.f32`
    /// files, live cancel & progress) and falling back cleanly to the Python/Pixi bridge otherwise.
    pub fn run_3d_flattening(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // 1. Native ABI v3 zero-copy plugin path (runs through multi-lane JobManager!).
        for native_id in ["seis.rgt.hale_flatten", "mojo.rgt.native_flatten"] {
            if self
                .op_catalog
                .resolve_operator(native_id, self.op_backend_policy)
                .is_ok()
            {
                let mut p = seis_ops::ParamMap::new();
                p.insert(
                    "sigma",
                    seis_ops::ParamValue::Float(self.flattener_params.sigma1),
                );
                p.insert(
                    "use_active_horizon_barrier",
                    seis_ops::ParamValue::Bool(self.flattener_params.use_active_horizon_barrier),
                );
                let req = seis_runtime::OperatorRequest::new(native_id)
                    .with_params(p)
                    .activate(true)
                    .with_backend_policy(self.op_backend_policy);
                match self.submit_operator_job(
                    req,
                    seis_runtime::JobOrigin::UserUi,
                    None,
                    Some("3D Flattening (Native ABI v3)".into()),
                    cx,
                ) {
                    Ok(_) => {
                        self.flattener_log = format!(
                            "Dispatched native Plugin ABI v3 flattener '{native_id}' via JobManager (zero temp files)."
                        );
                        return;
                    }
                    Err(err) => {
                        self.flattener_log = format!("Native ABI v3 flattener error: {err}");
                        self.push_toast(crate::state::ToastLevel::Error, format!("{err}"));
                        return;
                    }
                }
            }
        }

        if self.flattener_running {
            return;
        }
        let Some((py_bin, flattener_src)) =
            self.flattener_env.clone().or_else(detect_flattener_python)
        else {
            self.flattener_log = "Flattener environment not found.\nExpected ~/Projects/flattener/.pixi/envs/default/bin/python (or set FLATTENER_DIR).".into();
            self.status_msg = "Flattener Python/Mojo env not found".into();
            return;
        };
        let bridge_script = locate_bridge_script();
        if !bridge_script.exists() {
            self.flattener_log = format!("Missing bridge script: {}", bridge_script.display());
            return;
        }

        // Always flatten the original un-flattened seismic volume if we're currently viewing RGT/Flattened!
        let source_store = self.volumes.primary_raw().store.clone();
        let survey = source_store.survey().clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());

        let barrier_grid = if self.flattener_params.use_active_horizon_barrier {
            self.horizons.get(self.active_horizon).and_then(|h| {
                if h.n_il == n_il && h.n_xl == n_xl && h.pick_count() > 0 {
                    Some(h.z_grid.clone())
                } else {
                    None
                }
            })
        } else {
            None
        };

        let params = self.flattener_params.clone();
        let job_label = format!("3D Flattening ({})", params.backend.label());
        let (job_id, cancel) = self.begin_bg_job(job_label, window, cx);
        let progress = self.active_job_progress(job_id);
        self.flattener_running = true;
        self.flattener_log = format!(
            "Running {} ({}) on {}×{}×{} ({:.2}M voxels)...",
            params.method.label(),
            params.backend.label(),
            n_il,
            n_xl,
            n_z,
            (n_il * n_xl * n_z) as f32 / 1_000_000.0
        );
        self.status_msg = self.flattener_log.clone();

        let (tx, rx) = async_channel::bounded::<Result<FlattenerArtifacts, String>>(1);
        let cancel_bg = cancel.clone();
        let cache_root = self.project.cache_dir();

        thread::spawn(move || {
            let set_pct = |v: u32| {
                if let Some(ref p) = progress {
                    p.store(v.min(100), Ordering::Relaxed);
                }
            };
            set_pct(4);
            let job_dir = cache_root.join(format!(
                "flatten_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0)
            ));
            let res: Result<FlattenerArtifacts, String> = (|| {
                let input_brick = source_store.read_brick(survey.full_sampling());
                if cancel_bg.load(Ordering::Relaxed) {
                    return Err("Cancelled by user".into());
                }
                set_pct(14);
                std::fs::create_dir_all(&job_dir).map_err(|e| e.to_string())?;
                let in_path = job_dir.join("input.f32");
                let out_dir = job_dir.join("out");
                write_f32_slice(&in_path, &input_brick.data)?;
                set_pct(22);

                let barrier_path = if let Some(grid) = barrier_grid {
                    let bp = job_dir.join("barrier.f32");
                    write_f32_slice(&bp, &grid)?;
                    Some(bp.to_string_lossy().to_string())
                } else {
                    None
                };

                let cfg = BridgeConfig {
                    n_il,
                    n_xl,
                    n_z,
                    input_f32: in_path.to_string_lossy().to_string(),
                    output_dir: out_dir.to_string_lossy().to_string(),
                    flattener_src: flattener_src.to_string_lossy().to_string(),
                    method: params.method.as_str().to_string(),
                    backend: params.backend.as_str().to_string(),
                    sigma1: params.sigma1,
                    sigma2: params.sigma2,
                    niter: params.wu_niter,
                    lam: params.lam,
                    barrier_horizon_f32: barrier_path,
                };
                let cfg_path = job_dir.join("config.json");
                let cfg_json = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
                std::fs::write(&cfg_path, cfg_json).map_err(|e| e.to_string())?;

                let mut py_cmd = Command::new(&py_bin);
                py_cmd
                    .arg(&bridge_script)
                    .arg(&cfg_path)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                seis_agent::process::apply_no_window(&mut py_cmd);
                let mut child = py_cmd
                    .spawn()
                    .map_err(|e| format!("Failed to invoke flattener python: {e}"))?;

                let solve_started = std::time::Instant::now();
                let est_secs = ((n_il * n_xl * n_z) as f32 / 1_500_000.0).clamp(2.5, 90.0);
                set_pct(25);
                loop {
                    if cancel_bg.load(Ordering::Relaxed) {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("Cancelled by user".into());
                    }
                    match child.try_wait() {
                        Ok(Some(_)) => break,
                        Ok(None) => {
                            let elapsed = solve_started.elapsed().as_secs_f32();
                            let frac = 1.0 - (-elapsed / est_secs).exp();
                            set_pct(25 + (frac * 58.0) as u32);
                            thread::sleep(Duration::from_millis(80));
                        }
                        Err(e) => return Err(format!("Failed waiting for flattener: {e}")),
                    }
                }
                let output = child
                    .wait_with_output()
                    .map_err(|e| format!("Failed reading flattener output: {e}"))?;

                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    return Err(format!(
                        "Flattener failed (exit {:?}):\n{}{}",
                        output.status.code(),
                        stderr.trim(),
                        if stdout.trim().is_empty() {
                            String::new()
                        } else {
                            format!("\n{}", stdout.trim())
                        }
                    ));
                }

                set_pct(86);
                let flattened_brick = read_f32_brick(&out_dir.join("flattened.f32"), n_il, n_xl, n_z)?;
                set_pct(92);
                let mut rgt_brick = read_f32_brick(&out_dir.join("rgt.f32"), n_il, n_xl, n_z)?;
                // Convert RGT sample index into physical depth/time units for readable inspection
                let z0 = survey.z.start;
                let dz = survey.z.step;
                for v in &mut rgt_brick.data {
                    *v = z0 + (*v) * dz;
                }
                set_pct(96);
                let x1_brick = read_f32_brick(&out_dir.join("x1.f32"), n_il, n_xl, n_z)?;
                let m_txt = std::fs::read_to_string(out_dir.join("metrics.json"))
                    .map_err(|e| e.to_string())?;
                let metrics: FlattenerMetrics =
                    serde_json::from_str(&m_txt).map_err(|e| e.to_string())?;
                set_pct(100);

                Ok(FlattenerArtifacts {
                    survey,
                    flattened_brick,
                    rgt_brick,
                    x1_brick,
                    metrics,
                })
            })();

            let _ = std::fs::remove_dir_all(&job_dir);
            let _ = tx.send_blocking(res);
        });

        self.flattener_task = Some(cx.spawn_in(window, async move |this, cx| {
            if let Ok(result) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.flattener_running = false;
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        this.flattener_log = "3D Flattening cancelled.".into();
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok(art) => {
                            let m = art.metrics.clone();
                            this.flattener_log = format!(
                                "Done in {:.2}s ({}, backend={})\nCG iters: {} · passes: {} · stretch: {:.3} · p99 shift: {:.1} samp",
                                m.elapsed_ms / 1000.0,
                                m.method,
                                m.backend,
                                m.cg_iters,
                                m.passes,
                                m.mean_stretch,
                                m.p99_shift_samples
                            );
                            this.flattener_artifacts = Some(art.clone());
                            // Register Flattened & RGT volumes into the Multi-Volume Registry,
                            // spilling to project `.sbrk` on disk automatically when above RAM budget!
                            let flat_mem = InMemoryVolume::new(
                                art.survey.clone(),
                                art.flattened_brick.clone(),
                            );
                            let rgt_mem = InMemoryVolume::new(
                                art.survey.clone(),
                                art.rgt_brick.clone(),
                            );
                            this.register_or_spill_volume(
                                "Flattened Seismic (Wheeler)",
                                seis_io::VolumeRole::Flattened,
                                format!("RAM ({})", art.metrics.backend),
                                format!(
                                    "Flattener {} ({:.2}s)",
                                    art.metrics.method,
                                    art.metrics.elapsed_ms / 1000.0
                                ),
                                flat_mem,
                            );
                            this.register_or_spill_volume(
                                "Relative Geologic Time (RGT)",
                                seis_io::VolumeRole::RelativeGeologicTime,
                                format!("RAM ({})", art.metrics.backend),
                                format!("Flattener {} u1", art.metrics.method),
                                rgt_mem,
                            );
                            this.has_unsaved_changes = true;
                            // Automatically switch into Flattened (Wheeler/Stratal) view so user immediately sees the flattened cube!
                            this.set_flatten_display_mode(FlattenDisplayMode::Flattened);
                            this.push_toast(
                                crate::state::ToastLevel::Success,
                                format!(
                                    "3D Flattening complete in {:.2}s ({})",
                                    m.elapsed_ms / 1000.0,
                                    m.backend
                                ),
                            );
                        }
                        Err(err) => {
                            this.flattener_log = err.clone();
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                "3D Flattening failed — see Flattening log",
                            );
                        }
                    }
                    cx.notify();
                });
            }
        }));
    }

    /// Instantly switch the active 3D/2D seismic cube between Original, Flattened (Wheeler), and RGT (u1),
    /// keeping `self.volumes` registry and `self.volume` completely synchronized.
    pub fn set_flatten_display_mode(&mut self, mode: FlattenDisplayMode) {
        if mode == self.flatten_display_mode && mode == FlattenDisplayMode::Original {
            return;
        }
        match mode {
            FlattenDisplayMode::Original => {
                let raw_id = self.volumes.primary_raw().meta.id;
                self.flatten_original_backup = None;
                self.select_volume(raw_id);
                self.flatten_display_mode = FlattenDisplayMode::Original;
                self.status_msg = "Viewing Original Structural Seismic Volume".into();
            }
            FlattenDisplayMode::Flattened => {
                if let Some(existing) = self.volumes.get_by_role(seis_io::VolumeRole::Flattened) {
                    let flat_id = existing.meta.id;
                    self.select_volume(flat_id);
                    self.flatten_display_mode = FlattenDisplayMode::Flattened;
                } else if let Some(art) = self.flattener_artifacts.clone() {
                    let flat_id = self.volumes.upsert(
                        "Flattened Seismic (Wheeler)",
                        seis_io::VolumeRole::Flattened,
                        format!("Flattened ({})", art.metrics.backend),
                        format!("3D Flattener ({:.2}s)", art.metrics.elapsed_ms / 1000.0),
                        std::sync::Arc::new(InMemoryVolume::new(
                            art.survey.clone(),
                            art.flattened_brick.clone(),
                        )),
                    );
                    self.select_volume(flat_id);
                    self.flatten_display_mode = FlattenDisplayMode::Flattened;
                } else {
                    return;
                }
                self.status_msg =
                    "Viewing Flattened Wheeler/Stratal Volume — scrub Z-slice for paleogeographic stratal slices!"
                        .into();
            }
            FlattenDisplayMode::Rgt => {
                if let Some(existing) = self
                    .volumes
                    .get_by_role(seis_io::VolumeRole::RelativeGeologicTime)
                {
                    let rgt_id = existing.meta.id;
                    self.select_volume(rgt_id);
                    self.flatten_display_mode = FlattenDisplayMode::Rgt;
                } else if let Some(art) = self.flattener_artifacts.clone() {
                    let rgt_id = self.volumes.upsert(
                        "Relative Geologic Time (RGT u1)",
                        seis_io::VolumeRole::RelativeGeologicTime,
                        format!("RGT u1 ({})", art.metrics.backend),
                        format!("3D Flattener RGT ({:.2}s)", art.metrics.elapsed_ms / 1000.0),
                        std::sync::Arc::new(InMemoryVolume::new(
                            art.survey.clone(),
                            art.rgt_brick.clone(),
                        )),
                    );
                    self.select_volume(rgt_id);
                    self.flatten_display_mode = FlattenDisplayMode::Rgt;
                } else {
                    return;
                }
                let s = self.volume.survey();
                self.status_msg = format!(
                    "Viewing 3D Relative Geologic Time (RGT u1) — {:.0}..{:.0} {}",
                    s.z.start,
                    s.z.stop(),
                    s.z_domain.unit_label()
                );
            }
        }
    }

    /// Extract one whole-survey 3D Horizon surface directly from the flattening `x1(u)` RGT mapping
    /// at flattened slice index `u_idx` and switch back to Original view so you see it draped in 3D!
    pub fn extract_rgt_horizon_at(&mut self, u_idx: usize, switch_to_original: bool) {
        let Some(art) = &self.flattener_artifacts else {
            return;
        };
        let n_il = art.x1_brick.layout.n_il;
        let n_xl = art.x1_brick.layout.n_xl;
        let n_z = art.x1_brick.layout.n_z;
        let u = u_idx.min(n_z.saturating_sub(1));
        let z_val = art.survey.z.value_at(u);
        let unit = art.survey.z_domain.unit_label();

        let palette: [[f32; 4]; 6] = [
            [1.0, 0.78, 0.22, 0.94],
            [0.25, 0.92, 0.78, 0.92],
            [0.45, 0.72, 1.0, 0.92],
            [0.98, 0.45, 0.72, 0.92],
            [0.65, 0.95, 0.35, 0.92],
            [0.98, 0.56, 0.25, 0.92],
        ];
        let col = palette[self.horizons.len() % palette.len()];
        let mut hor = Horizon3D::new(
            format!("RGT Horizon ({z_val:.0}{unit})"),
            n_il,
            n_xl,
            col,
        );
        hor.color_by_depth = true;
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z_f = art.x1_brick.get(il, xl, u);
                if z_f.is_finite() && z_f >= 0.0 && z_f <= (n_z - 1) as f32 {
                    hor.z_grid[il * n_xl + xl] = z_f;
                }
            }
        }
        let picks = hor.pick_count();
        self.horizons.push(hor);
        self.active_horizon = self.horizons.len() - 1;
        self.normalize_all_window_vis();
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.horizons.last_mut()
        {
            *slot = true;
        }
        if switch_to_original && self.flatten_display_mode != FlattenDisplayMode::Original {
            self.set_flatten_display_mode(FlattenDisplayMode::Original);
        }
        self.dirty_interp = true;
        self.dirty_frame = true;
        self.status_msg = format!(
            "Extracted RGT Horizon ({z_val:.0}{unit}) across {picks} traces into Object Tree!"
        );
    }

    /// Extract 5 evenly spaced whole-survey 3D stratigraphic horizons directly from the RGT field.
    pub fn extract_rgt_horizon_stack(&mut self) {
        let Some(n_z) = self.flattener_artifacts.as_ref().map(|a| a.x1_brick.layout.n_z) else {
            return;
        };
        for k in 1..=5 {
            let u = ((n_z as f32) * (k as f32 / 6.0)).round() as usize;
            self.extract_rgt_horizon_at(u, false);
        }
        if self.flatten_display_mode != FlattenDisplayMode::Original {
            self.set_flatten_display_mode(FlattenDisplayMode::Original);
        }
        self.status_msg = "Extracted 5 whole-survey stratigraphic 3D horizons from RGT volume!".into();
    }

    /// Render the **3D Seismic Flattening & RGT (Hale / Wu 2022 + Mojo)** studio UI.
    pub fn render_flattener_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let env_ready = self.flattener_env.is_some();
        let has_result = self.flattener_artifacts.is_some();

        let method_pill = |id: &'static str, m: FlattenMethod, cx: &mut Context<Self>| {
            let active = self.flattener_params.method == m;
            div()
                .id(id)
                .flex_1()
                .py(px(5.))
                .px(px(6.))
                .rounded(px(6.))
                .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                .hover(move |s| {
                    if active {
                        s.bg(c(ACCENT_BLUE))
                    } else {
                        s.bg(c(BG_HOVER))
                    }
                })
                .cursor_pointer()
                .flex()
                .justify_center()
                .text_size(px(10.5))
                .font_weight(if active {
                    gpui::FontWeight::MEDIUM
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.flattener_params.method = m;
                        cx.notify();
                    }),
                )
                .child(m.label())
        };

        let backend_pill = |id: &'static str, b: FlattenBackend, cx: &mut Context<Self>| {
            let active = self.flattener_params.backend == b;
            div()
                .id(id)
                .flex_1()
                .py(px(4.))
                .rounded(px(5.))
                .bg(if active { c(ACCENT_WELL) } else { c(BG_CONTROL) })
                .hover(move |s| {
                    if active {
                        s.bg(c(ACCENT_WELL))
                    } else {
                        s.bg(c(BG_HOVER))
                    }
                })
                .cursor_pointer()
                .flex()
                .justify_center()
                .text_size(px(10.5))
                .font_weight(if active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.flattener_params.backend = b;
                        cx.notify();
                    }),
                )
                .child(b.label())
        };

        let mut cfg_card = card("3D SEISMIC FLATTENING & RGT")
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(if env_ready {
                        ACCENT_WELL
                    } else {
                        ACCENT_FAULT
                    })))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(if env_ready {
                                "Projects/flattener (Mojo + Pixi ready)"
                            } else {
                                "flattener env not found in ~/Projects/flattener"
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(method_pill("fl-m-hale", FlattenMethod::HaleSlope, cx))
                    .child(method_pill("fl-m-wu", FlattenMethod::Wu2022Iterative, cx)),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(backend_pill("fl-b-mojo", FlattenBackend::Mojo, cx))
                    .child(backend_pill("fl-b-gpu", FlattenBackend::Gpu, cx))
                    .child(backend_pill("fl-b-np", FlattenBackend::Numpy, cx)),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_size(px(11.))
                            .child(div().text_color(c(TEXT_SECONDARY)).child("Vertical Smooth σ₁"))
                            .child(
                                div()
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(format!("{:.1}", self.flattener_params.sigma1)),
                            ),
                    )
                    .child(sleek_slider(
                        "fl-s1",
                        ((self.flattener_params.sigma1 - 1.0) / 13.0).clamp(0.0, 1.0),
                        ACCENT_ZSLICE,
                        cx.listener(|this, t: &f32, _, cx| {
                            this.flattener_params.sigma1 = 1.0 + t.clamp(0.0, 1.0) * 13.0;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_size(px(11.))
                            .child(div().text_color(c(TEXT_SECONDARY)).child("Lateral Smooth σ₂"))
                            .child(
                                div()
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(format!("{:.1}", self.flattener_params.sigma2)),
                            ),
                    )
                    .child(sleek_slider(
                        "fl-s2",
                        ((self.flattener_params.sigma2 - 1.0) / 13.0).clamp(0.0, 1.0),
                        ACCENT_CROSSLINE,
                        cx.listener(|this, t: &f32, _, cx| {
                            this.flattener_params.sigma2 = 1.0 + t.clamp(0.0, 1.0) * 13.0;
                            cx.notify();
                        }),
                    )),
            );

        if self.flattener_params.method == FlattenMethod::Wu2022Iterative {
            cfg_card = cfg_card
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_size(px(11.))
                                .child(div().text_color(c(TEXT_SECONDARY)).child("Wu 2022 DTW Passes"))
                                .child(
                                    div()
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{}", self.flattener_params.wu_niter)),
                                ),
                        )
                        .child(sleek_slider(
                            "fl-wu-it",
                            ((self.flattener_params.wu_niter as f32 - 1.0) / 4.0).clamp(0.0, 1.0),
                            ACCENT_HORIZON,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.wu_niter =
                                    (1.0 + t.clamp(0.0, 1.0) * 4.0).round() as usize;
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_size(px(11.))
                                .child(div().text_color(c(TEXT_SECONDARY)).child("Correlation λ"))
                                .child(
                                    div()
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{:.3}", self.flattener_params.lam)),
                                ),
                        )
                        .child(sleek_slider(
                            "fl-lam",
                            ((self.flattener_params.lam - 0.002) / 0.048).clamp(0.0, 1.0),
                            ACCENT_INLINE,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.lam = 0.002 + t.clamp(0.0, 1.0) * 0.048;
                                cx.notify();
                            }),
                        )),
                );
        }

        cfg_card = cfg_card
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(2.))
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .child("Unconformity Barrier (Active Hor)"),
                    )
                    .child(toggle_switch(
                        "sw-fl-barrier",
                        self.flattener_params.use_active_horizon_barrier,
                        ACCENT_HORIZON,
                        cx.listener(|this, _, _, cx| {
                            this.flattener_params.use_active_horizon_barrier =
                                !this.flattener_params.use_active_horizon_barrier;
                            cx.notify();
                        }),
                    )),
            )
            .child({
                let mut run_row = div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().flex_1().child(icon_action_button(
                        "btn-run-flatten",
                        if self.flattener_running {
                            Icon::Refresh
                        } else {
                            Icon::Play
                        },
                        0xffffff,
                        if self.flattener_running {
                            "Flattening 3D Volume...".to_string()
                        } else {
                            format!(
                                "Run 3D Flattening ({})",
                                self.flattener_params.backend.label()
                            )
                        },
                        true,
                        cx.listener(|this, _, window, cx| {
                            this.run_3d_flattening(window, cx);
                            cx.notify();
                        }),
                    )));
                if self.flattener_running {
                    run_row = run_row.child(
                        div()
                            .id("btn-cancel-flatten")
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .bg(c(0x7f1d1d))
                            .hover(|s| s.bg(c(0x991b1b)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.cancel_active_bg_job();
                                    cx.notify();
                                }),
                            )
                            .child("Cancel"),
                    );
                }
                run_row
            });

        if !self.flattener_log.is_empty() {
            cfg_card = cfg_card.child(
                div()
                    .id("flattener-log-scroll")
                    .max_h(px(140.))
                    .overflow_y_scroll()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0a0d12))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child(self.flattener_log.clone()),
            );
        }

        let mut root = div().flex().flex_col().gap(px(10.)).child(cfg_card);

        if has_result {
            let mode_btn = |id: &'static str, m: FlattenDisplayMode, lbl: &'static str, ic: Icon| {
                let active = self.flatten_display_mode == m;
                div()
                    .id(id)
                    .flex_1()
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                    .hover(move |s| {
                        if active {
                            s.bg(c(ACCENT_BLUE))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(px(4.))
                    .text_size(px(10.5))
                    .font_weight(if active {
                        gpui::FontWeight::MEDIUM
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.set_flatten_display_mode(m);
                            cx.notify();
                        }),
                    )
                    .child(icon(ic, 12.0, if active { 0xffffff } else { TEXT_SECONDARY }))
                    .child(lbl)
            };

            let results_card = card("WHEELER / RGT VIEW & HORIZONS")
                .child(
                    div()
                        .flex()
                        .gap(px(4.))
                        .child(mode_btn("fl-v-orig", FlattenDisplayMode::Original, "Original", Icon::Cube3D))
                        .child(mode_btn("fl-v-flat", FlattenDisplayMode::Flattened, "Flattened", Icon::Layers))
                        .child(mode_btn("fl-v-rgt", FlattenDisplayMode::Rgt, "RGT u1", Icon::Palette)),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_MUTED))
                        .child("Tip: In Flattened view, scrub the Z-Slice to inspect paleogeographic stratal slices!"),
                )
                .child(icon_action_button(
                    "btn-open-wheeler-res",
                    Icon::Layers,
                    0xffffff,
                    "Open Wheeler Diagram",
                    true,
                    cx.listener(|this, _, _, cx| {
                        this.add_wheeler_tab();
                        cx.notify();
                    }),
                ))
                .child(icon_action_button(
                    "btn-ext-hor-z",
                    Icon::Horizon,
                    ACCENT_HORIZON,
                    "Extract 3D Horizon at Current Z",
                    false,
                    cx.listener(|this, _, _, cx| {
                        let z = this.z_idx;
                        this.extract_rgt_horizon_at(z, true);
                        cx.notify();
                    }),
                ))
                .child(icon_action_button(
                    "btn-ext-hor-5",
                    Icon::Layers,
                    ACCENT_WELL,
                    "Extract 5 Regional RGT Horizons",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.extract_rgt_horizon_stack();
                        cx.notify();
                    }),
                ))
                .child(icon_action_button(
                    "btn-exp-flat-sgy",
                    Icon::Export,
                    ACCENT_ZSLICE,
                    "Export Active Volume (SEG-Y)...",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.export_segy_dialog();
                        cx.notify();
                    }),
                ));

            root = root.child(results_card);
        }

        // Bidirectional Flattened ↔ Original Space Warp card (available whenever ANY RGT cube exists:
        // Hale/Wu 2022 Flattener, Single-Horizon RGT, or Multi-Horizon Global RGT!)
        if self
            .volumes
            .get_by_role(seis_io::VolumeRole::RelativeGeologicTime)
            .is_some()
        {
            let warp_card = card("FLATTENED ↔ ORIGINAL SPACE WARP")
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_MUTED))
                        .child("Interpret horizons, faults, channels, or geobodies on Flattened stratal slices, then return them cleanly to Original structural Z (or warp any volume via RGT)."),
                )
                .child(icon_action_button(
                    "btn-unflatten-interps",
                    Icon::Cube3D,
                    0xffffff,
                    "Return All Interps → Original Space",
                    true,
                    cx.listener(|this, _, _, cx| {
                        let req = seis_runtime::OperatorRequest::new("seis.rgt.transform_objects")
                            .with_params(
                                seis_ops::ParamMap::new()
                                    .with(
                                        "direction",
                                        seis_ops::ParamValue::Enum("flattened_to_original".into()),
                                    )
                                    .with("object_types", seis_ops::ParamValue::String("all".into()))
                                    .with("create_copy", seis_ops::ParamValue::Bool(false)),
                            )
                            .with_backend_policy(this.op_backend_policy);
                        if let Err(err) = this.submit_operator_job(
                            req,
                            seis_runtime::JobOrigin::UserUi,
                            None,
                            Some("Returning interps → Original Space".into()),
                            cx,
                        ) {
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                format!("Unflatten interps failed: {err}"),
                            );
                        }
                        if this.flatten_display_mode == FlattenDisplayMode::Flattened {
                            this.set_flatten_display_mode(FlattenDisplayMode::Original);
                        }
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .gap(px(5.))
                        .child(icon_action_button(
                            "btn-flatten-interps",
                            Icon::Layers,
                            ACCENT_HORIZON,
                            "Warp Interps → Flattened",
                            false,
                            cx.listener(|this, _, _, cx| {
                                let req =
                                    seis_runtime::OperatorRequest::new("seis.rgt.transform_objects")
                                        .with_params(
                                            seis_ops::ParamMap::new()
                                                .with(
                                                    "direction",
                                                    seis_ops::ParamValue::Enum(
                                                        "original_to_flattened".into(),
                                                    ),
                                                )
                                                .with(
                                                    "object_types",
                                                    seis_ops::ParamValue::String("all".into()),
                                                )
                                                .with("create_copy", seis_ops::ParamValue::Bool(false)),
                                        )
                                        .with_backend_policy(this.op_backend_policy);
                                if let Err(err) = this.submit_operator_job(
                                    req,
                                    seis_runtime::JobOrigin::UserUi,
                                    None,
                                    Some("Warping interps → Flattened Space".into()),
                                    cx,
                                ) {
                                    this.push_toast(
                                        crate::state::ToastLevel::Error,
                                        format!("Flatten interps failed: {err}"),
                                    );
                                }
                                cx.notify();
                            }),
                        ))
                        .child(icon_action_button(
                            "btn-unflatten-vol",
                            Icon::Cube3D,
                            ACCENT_ZSLICE,
                            "Unflatten Active Volume",
                            false,
                            cx.listener(|this, _, _, cx| {
                                let req =
                                    seis_runtime::OperatorRequest::new("seis.rgt.unflatten_volume")
                                        .activate(true)
                                        .with_backend_policy(this.op_backend_policy);
                                if let Err(err) = this.submit_operator_job(
                                    req,
                                    seis_runtime::JobOrigin::UserUi,
                                    None,
                                    Some("Unflattening active volume via RGT".into()),
                                    cx,
                                ) {
                                    this.push_toast(
                                        crate::state::ToastLevel::Error,
                                        format!("Unflatten volume failed: {err}"),
                                    );
                                }
                                cx.notify();
                            }),
                        )),
                );
            root = root.child(warp_card);
        }

        // Suppress unused rgba warning cleanly if not needed
        let _ = rgba(0x00000000);
        root.into_any_element()
    }
}
