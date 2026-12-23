use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_attrib::{AttributeKind, ComputeBackend, MojoBackend};
use seis_core::TrcKeyZSampling;
use seis_io::InMemoryVolume;

use crate::icons::Icon;
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE,
    BG_ACTIVE_TINT, BG_CONTROL, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
    c,
};
use crate::widgets::{card, icon_action_button, sleek_slider, toggle_switch};

/// Configure `CONDA_PREFIX` and `MODULAR_HOME` on `cmd` when `mojo_bin` lives inside a
/// Pixi/Conda environment (`<env>/bin/mojo` with `<env>/share/max`). Without `MODULAR_HOME`,
/// Mojo 1.1+ cannot locate `std.mojoc` or CompilerRT when launched outside an activated shell.
pub fn configure_mojo_env(cmd: &mut Command, mojo_bin: &Path) {
    if let Some(bin_dir) = mojo_bin.parent()
        && let Some(env_root) = bin_dir.parent()
    {
        let share_max = env_root.join("share/max");
        if share_max.is_dir() {
            cmd.env("CONDA_PREFIX", env_root);
            cmd.env("MODULAR_HOME", share_max);
        }
    }
}

/// Locate a prebuilt Pure-Mojo Plugin ABI v3 shared library (`mojo/libseis_mojo_v3.so`)
/// for automatic zero-click mounting at workstation startup.
pub fn detect_prebuilt_mojo_v3_plugin() -> Option<PathBuf> {
    if let Ok(env_so) = std::env::var("SEISTECT_MOJO_PLUGIN") {
        let p = PathBuf::from(env_so.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let asset = resolve_mojo_asset("mojo/libseis_mojo_v3.so");
    if asset.is_file() {
        return Some(asset);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("libseis_mojo_v3.so");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    None
}

/// Locate the `mojo` CLI on PATH, in standard Modular / Pixi / Magic directories,
/// or in the sibling `../flattener/.pixi/envs/default/bin/mojo` workspace environment.
pub fn detect_mojo_cli() -> Option<PathBuf> {
    if Command::new("mojo")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return Some(PathBuf::from("mojo"));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_cli) = std::env::var("MOJO_CLI") {
        candidates.push(PathBuf::from(env_cli));
    }
    if let Ok(cwd) = std::env::current_dir()
        && let Some(parent) = cwd.parent()
    {
        candidates.push(parent.join("flattener/.pixi/envs/default/bin/mojo"));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(format!("{home}/Projects/flattener/.pixi/envs/default/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.pixi/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.modular/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.magic/bin/mojo")));
        candidates.push(PathBuf::from(format!("{home}/.local/bin/mojo")));
    }
    for p in candidates {
        if p.exists() {
            let mut cmd = Command::new(&p);
            configure_mojo_env(&mut cmd, &p);
            if cmd.arg("--version").output().is_ok_and(|o| o.status.success()) {
                return Some(p);
            }
        }
    }
    None
}

/// Locate a native C compiler (`clang` / `gcc`) for building the ABI-identical C reference plugin.
pub fn detect_native_cc() -> Option<String> {
    for cc in ["clang", "gcc"] {
        if Command::new(cc)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return Some(cc.to_string());
        }
    }
    None
}

/// Resolve a path inside `mojo/` relative to the current directory or workspace root.
pub fn resolve_mojo_asset(rel: &str) -> PathBuf {
    let direct = PathBuf::from(rel);
    if direct.exists() {
        return direct;
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let cand = ancestor.join(rel);
            if cand.exists() {
                return cand;
            }
        }
    }
    direct
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

impl SeisWorkstation {
    /// Mount or hot-replace a compiled ABI v3 (or legacy v1/v2 shimmed) native plugin `.so`
    /// inside `self.op_catalog.ops` without unloading any in-flight jobs.
    pub fn mount_plugin_into_catalog(&mut self, so_path: &Path) -> Result<(u32, usize), String> {
        let bundle = seis_ops::LoadedPlugin::load(so_path).map_err(|e| e.to_string())?;
        let abi = bundle.plugin.abi_version;
        let total =
            bundle.brick_kernels.len() + bundle.grid_kernels.len() + bundle.global_ops.len();
        if let Some(pid) = self.mojo_plugin_id {
            self.op_catalog.ops.replace_plugin(pid, bundle);
        } else {
            let pid = self.op_catalog.ops.mount_plugin(bundle);
            self.mojo_plugin_id = Some(pid);
        }
        Ok((abi, total))
    }

    /// Apply a freshly loaded `MojoBackend`, preserving matching custom kernel params and
    /// immediately hot-swapping any active custom kernel on screen.
    pub fn apply_loaded_mojo_backend(&mut self, backend: MojoBackend, source_label: String) {
        if let Some(p) = backend.library_path() {
            let _ = self.mount_plugin_into_catalog(p);
        }
        let old_kernels = self.engine.custom_kernels().to_vec();
        let new_kernels = backend.custom_kernels().to_vec();

        // Preserve parameter values for kernels whose names match across hot-reloads.
        let mut next_params = Vec::with_capacity(new_kernels.len());
        for nk in &new_kernels {
            let mut vals = nk.default_params();
            if let Some(old_idx) = old_kernels.iter().position(|ok| ok.name == nk.name)
                && let Some(old_vals) = self.custom_kernel_params.get(old_idx)
            {
                for (pi, p) in nk.params.iter().take(4).enumerate() {
                    vals[pi] = old_vals[pi].clamp(p.min, p.max);
                }
            }
            next_params.push(vals);
        }

        self.custom_kernel_params = next_params;
        if self.selected_custom_kernel >= new_kernels.len() {
            self.selected_custom_kernel = 0;
        }

        self.engine.set_backend(Box::new(backend));

        // If the user is already viewing a Custom kernel, update its spec & re-run immediately!
        if let AttributeKind::Custom { kernel_index, .. } = &self.primary_attrib {
            let idx = *kernel_index;
            if let Some(info) = self.engine.custom_kernels().get(idx).cloned() {
                let p = self
                    .custom_kernel_params
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| info.default_params());
                self.primary_attrib = info.to_attribute_kind(Some(p));
            } else {
                self.primary_attrib = AttributeKind::RawAmplitude;
            }
        }
        if let AttributeKind::Custom { kernel_index, .. } = &self.overlay_attrib {
            let idx = *kernel_index;
            if let Some(info) = self.engine.custom_kernels().get(idx).cloned() {
                let p = self
                    .custom_kernel_params
                    .get(idx)
                    .copied()
                    .unwrap_or_else(|| info.default_params());
                self.overlay_attrib = info.to_attribute_kind(Some(p));
            } else {
                self.overlay_enabled = false;
            }
        }

        self.refresh_all_slices();
        self.auto_clip_primary();
        if self.overlay_enabled {
            self.auto_clip_overlay();
        }
        self.dirty_luts = true;
        self.dirty_frame = true;
        self.dirty_section_2d = true;
        self.last_benchmark = None;

        let n_custom = self.engine.custom_kernels().len();
        self.status_msg = format!(
            "Hot-loaded {source_label} ({n_custom} custom kernel{})",
            if n_custom == 1 { "" } else { "s" }
        );
    }

    /// Pick a `.mojo` source file from disk to compile and watch.
    pub fn pick_mojo_source_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Mojo Kernel Source", &["mojo", "🔥"])
            .pick_file()
        {
            self.mojo_source_path = path.clone();
            self.mojo_last_mtime = file_mtime(&path);
            self.status_msg = format!("Selected Mojo source: {}", path.display());
        }
    }

    /// Create a user-editable custom Mojo ABI v3 kernel from `mojo/seis_kernels_v3.mojo`
    /// (falling back to `mojo/custom_kernel_template.mojo`).
    pub fn create_custom_mojo_template(&mut self) {
        let v3_tpl = resolve_mojo_asset("mojo/seis_kernels_v3.mojo");
        let tpl = if v3_tpl.exists() {
            v3_tpl
        } else {
            resolve_mojo_asset("mojo/custom_kernel_template.mojo")
        };
        let dst = tpl
            .parent()
            .unwrap_or_else(|| Path::new("mojo"))
            .join("my_custom_kernel_v3.mojo");
        if !dst.exists() {
            match std::fs::copy(&tpl, &dst) {
                Ok(_) => {
                    self.mojo_build_log = format!(
                        "Created custom Mojo ABI v3 plugin:\n{}\nEdit and click Compile & Hot-Reload!",
                        dst.display()
                    );
                }
                Err(e) => {
                    self.mojo_build_log = format!("Failed to create template {}: {e}", dst.display());
                    return;
                }
            }
        } else {
            self.mojo_build_log = format!(
                "Selected existing custom Mojo ABI v3 file:\n{}\nEdit and click Compile & Hot-Reload!",
                dst.display()
            );
        }
        self.mojo_source_path = dst.clone();
        self.mojo_last_mtime = file_mtime(&dst);
        self.status_msg = format!("Ready to edit: {}", dst.display());
    }

    /// Compile `self.mojo_source_path` asynchronously with `mojo build --emit shared-lib`
    /// into a unique versioned `.so` path and hot-reload it live without freezing the UI.
    pub fn compile_and_hot_reload_mojo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.mojo_cli_path = detect_mojo_cli();
        let Some(mojo_bin) = self.mojo_cli_path.clone() else {
            self.mojo_build_log = "mojo CLI not found on PATH.\nInstall Modular Mojo (pixi/modular) or click 'Build Native ABI Demo (.so)' to test all 5 custom kernels immediately.".into();
            self.push_toast(
                crate::state::ToastLevel::Warning,
                "mojo CLI not found — use Native ABI Demo or install Mojo",
            );
            return;
        };

        let src = self.mojo_source_path.clone();
        if !src.exists() {
            self.mojo_build_log = format!("Source file not found: {}", src.display());
            self.push_toast(
                crate::state::ToastLevel::Error,
                format!("Missing Mojo source: {}", src.display()),
            );
            return;
        }

        self.mojo_build_seq = self.mojo_build_seq.wrapping_add(1);
        let out_so = std::env::temp_dir().join(format!(
            "seistect_mojo_hot_{}_{}.so",
            std::process::id(),
            self.mojo_build_seq
        ));

        let fname = src
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("seis_kernels_v3.mojo")
            .to_string();
        let (job_id, cancel) = self.begin_bg_job(format!("Compiling {fname}"), window, cx);
        self.mojo_build_log = format!("Compiling {fname} -> {}...", out_so.display());
        let (tx, rx) = async_channel::bounded::<Result<std::path::PathBuf, String>>(1);
        let src_bg = src.clone();
        let out_bg = out_so.clone();
        std::thread::spawn(move || {
            let mut cmd = Command::new(&mojo_bin);
            configure_mojo_env(&mut cmd, &mojo_bin);
            cmd.args(["build", "--emit", "shared-lib"]);
            if let Some(inc_dir) = src_bg.parent().filter(|p| !p.as_os_str().is_empty()) {
                cmd.arg("-I").arg(inc_dir);
            }
            cmd.arg(&src_bg).arg("-o").arg(&out_bg);
            let res = match cmd.output() {
                Ok(out) if out.status.success() => {
                    // Persist default plugin build into `mojo/libseis_mojo_v3.so` for future auto-mount
                    if src_bg
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n == "seis_kernels_v3.mojo")
                        && let Some(dir) = src_bg.parent()
                    {
                        let _ = std::fs::copy(&out_bg, dir.join("libseis_mojo_v3.so"));
                    }
                    Ok(out_bg)
                }
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    Err(format!(
                        "mojo build failed (exit {:?}):\n{}{}",
                        out.status.code(),
                        stderr.trim(),
                        if stdout.trim().is_empty() {
                            String::new()
                        } else {
                            format!("\n{}", stdout.trim())
                        }
                    ))
                }
                Err(e) => Err(format!("Failed to invoke mojo CLI: {e}")),
            };
            let _ = tx.send_blocking(res);
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(result) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok(so_path) => {
                            this.mojo_last_mtime = file_mtime(&src);
                            // Prefer native Plugin ABI v3 (mounted directly into OperatorRegistry),
                            // while preserving transparent support for legacy ABI v1/v2 libraries.
                            let v3_mount = this.mount_plugin_into_catalog(&so_path);
                            if let Ok((abi, count)) = &v3_mount
                                && *abi >= seis_ops::SEIS_PLUGIN_ABI_V3
                            {
                                this.op_backend_policy = seis_ops::BackendPolicy::PreferMojo;
                                this.refresh_all_slices();
                                this.mojo_build_log = format!(
                                    "Compiled & mounted Plugin ABI v{abi} ({fname}) -> {}\n{count} operators registered in OperatorRegistry.",
                                    so_path.display()
                                );
                                this.status_msg = format!(
                                    "Hot-reloaded Mojo ABI v{abi} ({fname} · {count} ops)"
                                );
                                this.push_toast(
                                    crate::state::ToastLevel::Success,
                                    format!("Hot-reloaded Mojo ABI v{abi} ({count} ops)"),
                                );
                            } else {
                                match MojoBackend::load(&so_path) {
                                    Ok(backend) => {
                                        this.mojo_build_log = format!(
                                            "Compiled & loaded {fname} -> {}\nAll {} custom kernels ready.",
                                            so_path.display(),
                                            backend.custom_kernels().len()
                                        );
                                        this.apply_loaded_mojo_backend(
                                            backend,
                                            format!("Mojo ({fname})"),
                                        );
                                        this.push_toast(
                                            crate::state::ToastLevel::Success,
                                            format!("Hot-reloaded Mojo ({fname})"),
                                        );
                                    }
                                    Err(e) => match v3_mount {
                                        Ok((abi, count)) => {
                                            this.op_backend_policy =
                                                seis_ops::BackendPolicy::PreferMojo;
                                            this.refresh_all_slices();
                                            this.mojo_build_log = format!(
                                                "Compiled & mounted Plugin ABI v{abi} ({fname}) -> {}\n{count} operators registered in OperatorRegistry.",
                                                so_path.display()
                                            );
                                            this.push_toast(
                                                crate::state::ToastLevel::Success,
                                                format!("Hot-reloaded Mojo ABI v{abi} ({count} ops)"),
                                            );
                                        }
                                        Err(_) => {
                                            this.mojo_build_log =
                                                format!("Compiled .so but load failed:\n{e}");
                                            this.push_toast(
                                                crate::state::ToastLevel::Error,
                                                format!("Mojo load error: {e}"),
                                            );
                                        }
                                    },
                                }
                            }
                        }
                        Err(err) => {
                            this.mojo_build_log = err;
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                "Mojo build failed — see build log in Mojo Studio",
                            );
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Build and hot-load the exact ABI-v1 native C companion (`mojo/reference_c_kernels.c`)
    /// asynchronously with `clang -O3 -march=native -shared` so users can immediately run all 5
    /// custom kernels without freezing the UI.
    pub fn build_and_load_native_abi_demo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(cc) = self.native_cc_path.clone().or_else(detect_native_cc) else {
            self.mojo_build_log = "No C compiler (clang/gcc) found on PATH.".into();
            self.push_toast(crate::state::ToastLevel::Error, "No C compiler available");
            return;
        };

        let src_c = resolve_mojo_asset("mojo/reference_c_kernels.c");
        if !src_c.exists() {
            self.mojo_build_log = format!("Missing ABI reference source: {}", src_c.display());
            return;
        }

        self.mojo_build_seq = self.mojo_build_seq.wrapping_add(1);
        let out_so = std::env::temp_dir().join(format!(
            "seistect_native_abi_{}_{}.so",
            std::process::id(),
            self.mojo_build_seq
        ));

        let (job_id, cancel) = self.begin_bg_job(format!("Building Native ABI Demo ({cc})"), window, cx);
        self.mojo_build_log = format!("Building {} with {cc} -O3...", src_c.display());
        let (tx, rx) = async_channel::bounded::<Result<std::path::PathBuf, String>>(1);
        let cc_bg = cc.clone();
        let out_bg = out_so.clone();
        std::thread::spawn(move || {
            let res = match Command::new(&cc_bg)
                .args(["-O3", "-march=native", "-ffast-math", "-fPIC", "-shared"])
                .arg(&src_c)
                .args(["-lm", "-o"])
                .arg(&out_bg)
                .output()
            {
                Ok(out) if out.status.success() => Ok(out_bg),
                Ok(out) => Err(format!(
                    "{cc_bg} build failed:\n{}",
                    String::from_utf8_lossy(&out.stderr).trim()
                )),
                Err(e) => Err(format!("Failed to launch {cc_bg}: {e}")),
            };
            let _ = tx.send_blocking(res);
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(result) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok(so_path) => match MojoBackend::load(&so_path) {
                            Ok(backend) => {
                                this.mojo_build_log = format!(
                                    "Built & loaded ABI v1 Native Demo ({cc} -O3 -march=native)\n5 custom kernels + 2 accelerated built-ins active.\nSwap in your own .mojo file anytime via Compile & Hot-Reload!"
                                );
                                this.apply_loaded_mojo_backend(
                                    backend,
                                    "Mojo ABI v1 Demo (.so)".into(),
                                );
                                this.push_toast(
                                    crate::state::ToastLevel::Success,
                                    "Built & loaded Native ABI v1 Demo (.so)",
                                );
                            }
                            Err(e) => {
                                this.mojo_build_log = format!("Failed to load built .so:\n{e}");
                                this.push_toast(
                                    crate::state::ToastLevel::Error,
                                    format!("Failed to load built .so: {e}"),
                                );
                            }
                        },
                        Err(err) => {
                            this.mojo_build_log = err;
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                "Native ABI build failed — see build log",
                            );
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Build and mount the Plugin ABI v3 Native Reference Demo (`mojo/reference_c_v3_plugin.c`)
    /// through the unified [`seis_runtime::JobManager`] — registering accelerated RMS, custom
    /// 3D AGC & Bilateral kernels, 2D fault-masked Surface Smooth, AND the zero-copy Global 3D
    /// Flattener (`mojo.rgt.native_flatten`) directly in `self.op_catalog`!
    pub fn build_and_load_native_abi_v3_demo(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(cc) = self.native_cc_path.clone().or_else(detect_native_cc) else {
            self.mojo_build_log = "No C compiler (clang/gcc) found on PATH.".into();
            self.push_toast(crate::state::ToastLevel::Error, "No C compiler available");
            return;
        };
        let src_c = resolve_mojo_asset("mojo/reference_c_v3_plugin.c");
        if !src_c.exists() {
            self.mojo_build_log = format!("Missing ABI v3 source: {}", src_c.display());
            return;
        }
        self.mojo_build_seq = self.mojo_build_seq.wrapping_add(1);
        let out_so = std::env::temp_dir().join(format!(
            "seistect_abi_v3_demo_{}_{}.so",
            std::process::id(),
            self.mojo_build_seq
        ));
        let catalog_ops = self.op_catalog.ops.clone();
        let existing_pid = self.mojo_plugin_id;
        let cc_bg = cc.clone();
        self.mojo_build_log = format!("Compiling Plugin ABI v3 demo with {cc}...");

        self.submit_closure_job(
            seis_ops::OperatorId::new("seis.plugin.compile_abi_v3"),
            format!("Building Plugin ABI v3 Demo ({cc})"),
            seis_ops::JobClass::InteractiveFast,
            seis_runtime::JobOrigin::UserUi,
            None,
            move |ctx| {
                let scope = ctx.scope(0.0, 0.7, format!("Compiling with {cc_bg}"));
                let out = Command::new(&cc_bg)
                    .args(["-O3", "-march=native", "-fPIC", "-shared"])
                    .arg(&src_c)
                    .args(["-lm", "-o"])
                    .arg(&out_so)
                    .output()
                    .map_err(|e| seis_ops::OpError::Io(format!("Failed invoking {cc_bg}: {e}")))?;
                if !out.status.success() {
                    return Err(seis_ops::OpError::Validation(format!(
                        "{cc_bg} failed:\n{}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    )));
                }
                ctx.check_cancelled()?;
                scope.finish();

                let load_scope = ctx.scope(0.7, 1.0, "Mounting Plugin ABI v3");
                let bundle = seis_ops::LoadedPlugin::load(&out_so)?;
                let n_ops = bundle.brick_kernels.len()
                    + bundle.grid_kernels.len()
                    + bundle.global_ops.len();
                if let Some(pid) = existing_pid {
                    catalog_ops.replace_plugin(pid, bundle);
                } else {
                    let _ = catalog_ops.mount_plugin(bundle);
                }
                load_scope.finish();

                let mut delta = seis_runtime::WorkspaceDelta::empty(
                    seis_ops::OperatorId::new("seis.plugin.compile_abi_v3"),
                    "Build Plugin ABI v3 Demo",
                    seis_ops::SafetyTier::UiNavigation,
                );
                delta.provenance_summary =
                    format!("Mounted Plugin ABI v3 Demo ({n_ops} operators: 3D, 2D & Native Flattener)");
                delta.ui_hints.toast_message = Some(delta.provenance_summary.clone());
                Ok(delta)
            },
            cx,
        );
    }

    /// Toggle automatic 1-second file watcher that recompiles & hot-reloads on save.
    pub fn toggle_mojo_auto_watch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.mojo_auto_watch = !self.mojo_auto_watch;
        if !self.mojo_auto_watch {
            self.mojo_watch_task = None;
            self.status_msg = "Mojo Auto-Watch disabled".into();
            return;
        }

        self.mojo_last_mtime = file_mtime(&self.mojo_source_path);
        self.status_msg = format!("Watching {} for live hot-reload", self.mojo_source_path.display());

        self.mojo_watch_task = Some(cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(900))
                    .await;
                let keep_going = this.update_in(cx, |this, window, cx| {
                    if !this.mojo_auto_watch {
                        return false;
                    }
                    let cur_mtime = file_mtime(&this.mojo_source_path);
                    if cur_mtime.is_some() && cur_mtime != this.mojo_last_mtime {
                        this.mojo_last_mtime = cur_mtime;
                        this.compile_and_hot_reload_mojo(window, cx);
                        cx.notify();
                    }
                    true
                });
                match keep_going {
                    Ok(true) => {}
                    _ => break,
                }
            }
        }));
    }

    /// Activate custom Mojo kernel `idx` as the primary 3D/2D seismic attribute.
    pub fn activate_custom_kernel_primary(&mut self, idx: usize) {
        let Some(info) = self.engine.custom_kernels().get(idx).cloned() else {
            return;
        };
        self.selected_custom_kernel = idx;
        let params = self
            .custom_kernel_params
            .get(idx)
            .copied()
            .unwrap_or_else(|| info.default_params());
        let kind = info.to_attribute_kind(Some(params));
        self.primary_mapper.preset = kind.default_colormap();
        self.primary_attrib = kind;
        self.refresh_all_slices();
        self.auto_clip_primary();
        self.dirty_luts = true;
        self.status_msg = format!(
            "Active custom kernel: {} ({:.1} ms/slice)",
            info.name,
            self.engine.last_compute_ms()
        );
    }

    /// Activate custom Mojo kernel `idx` as the co-rendered overlay channel.
    pub fn activate_custom_kernel_overlay(&mut self, idx: usize) {
        let Some(info) = self.engine.custom_kernels().get(idx).cloned() else {
            return;
        };
        self.selected_custom_kernel = idx;
        let params = self
            .custom_kernel_params
            .get(idx)
            .copied()
            .unwrap_or_else(|| info.default_params());
        let kind = info.to_attribute_kind(Some(params));
        self.overlay_mapper.preset = kind.default_colormap();
        self.overlay_mapper.opacity = 0.78;
        self.overlay_attrib = kind;
        self.overlay_enabled = true;
        self.refresh_all_slices();
        self.auto_clip_overlay();
        self.dirty_luts = true;
        self.status_msg = format!("Co-rendering '{}' as overlay", info.name);
    }

    /// Update a live slider parameter on custom kernel `kernel_idx` and immediately recompute.
    pub fn update_custom_kernel_param(&mut self, kernel_idx: usize, param_idx: usize, val: f32) {
        if let Some(arr) = self.custom_kernel_params.get_mut(kernel_idx)
            && param_idx < 4
        {
            arr[param_idx] = val;
        }
        let params = self
            .custom_kernel_params
            .get(kernel_idx)
            .copied()
            .unwrap_or([0.0; 4]);

        let mut changed = false;
        if let AttributeKind::Custom {
            kernel_index,
            params: p,
            ..
        } = &mut self.primary_attrib
            && *kernel_index == kernel_idx
        {
            *p = params;
            changed = true;
        }
        if let AttributeKind::Custom {
            kernel_index,
            params: p,
            ..
        } = &mut self.overlay_attrib
            && *kernel_index == kernel_idx
        {
            *p = params;
            changed = true;
        }

        if changed {
            self.refresh_all_slices();
            self.dirty_frame = true;
            self.dirty_section_2d = true;
        }
    }

    /// Run custom Mojo kernel `kernel_idx` across the ENTIRE 3D seismic volume and bake the
    /// transformed cube directly into the app (updating 3D slices, 2D sections, 3D volume
    /// raymarching cloud, Random Line, Well Seismic Tie, and MPE horizon tracking!).
    pub fn bake_custom_kernel_into_volume(&mut self, kernel_idx: usize) {
        let Some(info) = self.engine.custom_kernels().get(kernel_idx).cloned() else {
            return;
        };
        let params = self
            .custom_kernel_params
            .get(kernel_idx)
            .copied()
            .unwrap_or_else(|| info.default_params());
        let kind = info.to_attribute_kind(Some(params));

        let survey = self.volume.survey().clone();
        let voxels = survey.total_samples();
        let t0 = std::time::Instant::now();
        let (new_vol, ms): (std::sync::Arc<dyn seis_io::VolumeStore>, f32) =
            if voxels <= 16_000_000 {
                let full_brick = self.volume.read_brick(survey.full_sampling());
                let (out_brick, ms) =
                    self.engine.compute_full_brick(&full_brick, &kind, survey.z.step);
                (std::sync::Arc::new(InMemoryVolume::new(survey, out_brick)), ms)
            } else {
                // Out-of-core tile-by-tile .sbrk streaming so baking a custom Mojo kernel
                // on a 6+ GB volume never materializes full cubes in RAM!
                let base_dir = if self.project.is_unassigned() {
                    std::env::temp_dir().join("seistect_mojo_bake")
                } else {
                    self.project.volumes_dir()
                };
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0);
                let out_sbrk = base_dir.join(format!("mojo_bake_{stamp}.sbrk"));
                let backend = self.engine.backend_arc();
                match seis_attrib::compute_attribute_to_sbrk(
                    self.volume.as_ref(),
                    &backend,
                    &kind,
                    survey.z.step,
                    &out_sbrk,
                    seis_io::DEFAULT_BRICK_DIM,
                    None,
                    None,
                ) {
                    Ok(sbrk_vol) => (
                        std::sync::Arc::new(sbrk_vol),
                        t0.elapsed().as_secs_f32() * 1000.0,
                    ),
                    Err(e) => {
                        self.push_toast(
                            crate::state::ToastLevel::Error,
                            format!("Mojo bake failed: {e}"),
                        );
                        return;
                    }
                }
            };

        // Preserve original survey once so the user can always revert after single or chained bakes.
        if self.original_volume_backup.is_none() {
            let orig_entry = self.volumes.active().clone();
            self.original_volume_backup = Some((
                Box::new(seis_io::SharedVolume(orig_entry.store.clone())),
                orig_entry.meta.storage_label.clone(),
            ));
        }

        let baked_name = format!("{} (Mojo)", info.name);
        let baked_id = self.volumes.upsert(
            baked_name,
            seis_io::VolumeRole::Custom,
            format!("Mojo Baked ({})", info.name),
            format!("Mojo kernel '{}' ({ms:.1} ms)", info.name),
            new_vol,
        );
        self.select_volume(baked_id);
        self.primary_mapper.preset = info.colormap;
        self.primary_mapper.symmetric = info.symmetric;
        self.baked_kernel_label = Some(format!("{} ({:.1} ms)", info.name, ms));
        self.dirty_luts = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.dirty_frame = true;

        self.status_msg = format!(
            "Baked '{}' across {:.2}M voxels in {:.1} ms — registered in Input Tree!",
            info.name,
            voxels as f32 / 1_000_000.0,
            ms
        );
    }

    /// Restore the original pre-bake seismic volume.
    pub fn restore_original_volume(&mut self) {
        let Some((_orig_vol, _orig_label)) = self.original_volume_backup.take() else {
            return;
        };
        let raw_id = self.volumes.primary_raw().meta.id;
        self.baked_kernel_label = None;
        self.select_volume(raw_id);
        self.status_msg = "Restored original pre-bake 3D seismic volume".into();
    }

    /// Benchmark the active backend (Mojo C-ABI vs Rust CPU) on a 32x32x128 sub-volume.
    pub fn run_mojo_benchmark(&mut self) {
        let s = self.volume.survey();
        let samp = TrcKeyZSampling {
            il_start: 0,
            il_end: s.n_il().min(32),
            xl_start: 0,
            xl_end: s.n_xl().min(32),
            z_start: 0,
            z_end: s.n_z().min(128),
        };
        let brick = self.volume.read_brick(samp);
        let kind = if matches!(self.primary_attrib, AttributeKind::RawAmplitude) {
            if let Some(info) = self.engine.custom_kernels().get(self.selected_custom_kernel) {
                let p = self
                    .custom_kernel_params
                    .get(self.selected_custom_kernel)
                    .copied();
                info.to_attribute_kind(p)
            } else {
                AttributeKind::Similarity {
                    il_stepout: 1,
                    xl_stepout: 1,
                    z_half_window: 6,
                }
            }
        } else {
            self.primary_attrib.clone()
        };

        let res = self.engine.benchmark_brick(&brick, &kind, s.z.step);
        self.status_msg = format!(
            "Bench '{}': {:.2} ms ({:.1} Mvox/s · {:.2}x vs Rust ref)",
            res.attribute_name, res.active_ms, res.mega_voxels_per_sec, res.speedup
        );
        self.last_benchmark = Some(res);
    }

    /// Render the dedicated **Mojo Kernel Studio** process inspector (Flattening is its own Ribbon module!).
    pub fn render_tab_mojo(&self, cx: &mut Context<Self>) -> AnyElement {
        let (has_rms, has_sim) = self.engine.backend_accel_flags();
        let kernels = self.engine.custom_kernels().to_vec();
        let plugin_ops_count = self
            .op_catalog
            .catalog(None, None)
            .iter()
            .filter(|e| e.is_plugin)
            .count();
        let mojo_installed = self.mojo_cli_path.is_some();
        let src_name = self
            .mojo_source_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("seis_kernels_v3.mojo")
            .to_string();

        // 1. Runtime & Toolchain Card
        let status_dot = if plugin_ops_count > 0 || !kernels.is_empty() || has_rms || has_sim {
            ACCENT_WELL
        } else if mojo_installed {
            ACCENT_ZSLICE
        } else {
            ACCENT_HORIZON
        };

        let mut runtime_card = card("MOJO KERNEL ENGINE (PLUGIN ABI v3)")
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(status_dot)))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(c(TEXT_PRIMARY))
                            .child(if plugin_ops_count > 0 {
                                format!(
                                    "{} · ABI v3 ({plugin_ops_count} ops)",
                                    self.engine.backend_name()
                                )
                            } else {
                                self.engine.backend_name().to_string()
                            }),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!(
                        "SDK: {}  ·  Policy: {:?}  ·  Legacy Accel: RMS={} Sim={}",
                        if mojo_installed {
                            "mojo CLI ready"
                        } else {
                            "mojo CLI not installed"
                        },
                        self.op_backend_policy,
                        if has_rms { "ON" } else { "Rust" },
                        if has_sim { "ON" } else { "Rust" }
                    )),
            )
            .child(
                div()
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(c(0x0b0e14))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!("Source: {src_name}")),
                    )
                    .child(
                        div()
                            .id("mojo-pick-src")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_ZSLICE))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.pick_mojo_source_dialog();
                                    cx.notify();
                                }),
                            )
                            .child("Browse"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "mojo-compile-hot",
                        Icon::Play,
                        ACCENT_WELL,
                        "Compile & Hot-Reload .mojo",
                        mojo_installed,
                        cx.listener(|this, _, window, cx| {
                            this.compile_and_hot_reload_mojo(window, cx);
                            cx.notify();
                        }),
                    )),
            );

        runtime_card = runtime_card.child(icon_action_button(
            "mojo-build-v3-demo",
            Icon::Bolt,
            ACCENT_HORIZON,
            "Build & Mount Plugin ABI v3 Demo (3D + 2D + Flattener)",
            plugin_ops_count == 0,
            cx.listener(|this, _, window, cx| {
                this.op_backend_policy = seis_ops::BackendPolicy::PreferMojo;
                this.build_and_load_native_abi_v3_demo(window, cx);
                cx.notify();
            }),
        ));

        if !mojo_installed {
            runtime_card = runtime_card.child(icon_action_button(
                "mojo-native-demo",
                Icon::Play,
                TEXT_SECONDARY,
                "Build Legacy ABI v1 Demo (.so)",
                false,
                cx.listener(|this, _, window, cx| {
                    this.build_and_load_native_abi_demo(window, cx);
                    cx.notify();
                }),
            ));
        }

        runtime_card = runtime_card
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "mojo-load-so",
                        Icon::FolderOpen,
                        ACCENT_ZSLICE,
                        ".so...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.load_mojo_backend_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "mojo-new-tpl",
                        Icon::Plus,
                        ACCENT_WELL,
                        "New v3 .mojo",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.create_custom_mojo_template();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "mojo-rust-reset",
                        Icon::Refresh,
                        TEXT_SECONDARY,
                        "Rust",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.reset_rust_backend();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(2.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child("Auto-Watch .mojo on Save"),
                    )
                    .child(toggle_switch(
                        "sw-mojo-watch",
                        self.mojo_auto_watch,
                        ACCENT_WELL,
                        cx.listener(|this, _, window, cx| {
                            this.toggle_mojo_auto_watch(window, cx);
                            cx.notify();
                        }),
                    )),
            );

        if !self.mojo_build_log.is_empty() {
            runtime_card = runtime_card.child(
                div()
                    .id("mojo-build-log-scroll")
                    .max_h(px(140.))
                    .overflow_y_scroll()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0a0d12))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child(self.mojo_build_log.clone()),
            );
        }

        // 2. Discovered Custom Kernels Card
        let mut kernels_card = card(format!("CUSTOM KERNELS ({})", kernels.len()));
        if kernels.is_empty() {
            kernels_card = kernels_card.child(
                div()
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child(
                        "Load a compiled Mojo .so (or click 'Build & Load ABI v1 Demo') to discover custom SIMD kernels, live parameter sliders, and 3D volume transforms.",
                    ),
            );
        } else {
            for (idx, k) in kernels.iter().enumerate() {
                let is_primary = matches!(
                    &self.primary_attrib,
                    AttributeKind::Custom { kernel_index, .. } if *kernel_index == idx
                );
                let is_overlay = self.overlay_enabled
                    && matches!(
                        &self.overlay_attrib,
                        AttributeKind::Custom { kernel_index, .. } if *kernel_index == idx
                    );
                let is_selected = self.selected_custom_kernel == idx;
                let kname = k.name.clone();
                let kdesc = k.description.clone();

                kernels_card = kernels_card.child(
                    div()
                        .id(("mk-row", idx))
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(if is_primary || is_selected {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(BG_CONTROL)
                        })
                        .border_1()
                        .border_color(if is_primary {
                            c(ACCENT_BLUE)
                        } else if is_overlay {
                            c(ACCENT_FAULT)
                        } else {
                            c(BORDER_SUBTLE)
                        })
                        .cursor_pointer()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.activate_custom_kernel_primary(idx);
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(kname),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.))
                                        .child(
                                            div()
                                                .id(("mk-ovl", idx))
                                                .px(px(5.))
                                                .py(px(1.))
                                                .rounded(px(4.))
                                                .bg(if is_overlay {
                                                    c(ACCENT_FAULT)
                                                } else {
                                                    rgba(0x1f2733ff)
                                                })
                                                .text_size(px(9.5))
                                                .text_color(if is_overlay {
                                                    rgb(0xffffff)
                                                } else {
                                                    c(TEXT_SECONDARY)
                                                })
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        cx.stop_propagation();
                                                        if is_overlay {
                                                            this.overlay_enabled = false;
                                                            this.refresh_all_slices();
                                                            this.dirty_frame = true;
                                                            this.dirty_section_2d = true;
                                                            this.status_msg = "Disabled custom Mojo overlay".into();
                                                        } else {
                                                            this.activate_custom_kernel_overlay(idx);
                                                        }
                                                        cx.notify();
                                                    }),
                                                )
                                                .child("Ovl"),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .text_color(if is_primary {
                                                    c(ACCENT_ZSLICE)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child(if is_primary { "ACTIVE" } else { "Run" }),
                                        ),
                                ),
                        )
                        .child(div().text_size(px(10.)).text_color(c(TEXT_MUTED)).child(kdesc)),
                );
            }
        }

        // 3. Selected Kernel Live Parameters & 3D Volume Bake Card
        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(runtime_card)
            .child(kernels_card);

        if let Some(k) = kernels.get(self.selected_custom_kernel) {
            let k_idx = self.selected_custom_kernel;
            let params = self
                .custom_kernel_params
                .get(k_idx)
                .copied()
                .unwrap_or_else(|| k.default_params());
            let mut param_card = card(format!("PARAMETERS · {}", k.name.to_uppercase()));

            for (p_idx, p) in k.params.iter().take(4).enumerate() {
                let val = params[p_idx];
                let span = (p.max - p.min).max(1e-5);
                let frac = ((val - p.min) / span).clamp(0.0, 1.0);
                let min_v = p.min;
                let max_v = p.max;
                let pname = p.name.clone();
                param_card = param_card.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_size(px(11.))
                                .child(div().text_color(c(TEXT_SECONDARY)).child(pname))
                                .child(
                                    div()
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{val:.2}")),
                                ),
                        )
                        .child(sleek_slider(
                            ("mk-param", p_idx),
                            frac,
                            ACCENT_INLINE,
                            cx.listener(move |this, t: &f32, _, cx| {
                                let new_val = min_v + t.clamp(0.0, 1.0) * (max_v - min_v);
                                this.update_custom_kernel_param(k_idx, p_idx, new_val);
                                cx.notify();
                            }),
                        )),
                );
            }

            param_card = param_card.child(
                div()
                    .flex()
                    .gap(px(6.))
                    .pt(px(4.))
                    .child(icon_action_button(
                        "mojo-bake-vol",
                        Icon::Layers,
                        0xffffff,
                        "Bake into 3D Volume",
                        true,
                        cx.listener(move |this, _, _, cx| {
                            this.bake_custom_kernel_into_volume(k_idx);
                            cx.notify();
                        }),
                    )),
            );

            if let Some(baked) = &self.baked_kernel_label {
                param_card = param_card
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("Active Volume Transform: {baked}")),
                    )
                    .child(icon_action_button(
                        "mojo-restore-vol",
                        Icon::Undo,
                        ACCENT_HORIZON,
                        "Restore Original Survey Volume",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.restore_original_volume();
                            cx.notify();
                        }),
                    ));
            }

            root = root.child(param_card);
        }

        // 4. Performance Benchmark Card
        let mut bench_card = card("KERNEL BENCHMARK").child(icon_action_button(
            "mojo-run-bench",
            Icon::Gauge,
            ACCENT_ZSLICE,
            "Benchmark Active Kernel (32×32×128)",
            false,
            cx.listener(|this, _, _, cx| {
                this.run_mojo_benchmark();
                cx.notify();
            }),
        ));

        if let Some(b) = &self.last_benchmark {
            bench_card = bench_card.child(
                div()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0b0e14))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .text_size(px(10.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!(
                        "Kernel: {}\nActive ({}): {:.2} ms\nRust CPU ref: {:.2} ms\nThroughput: {:.1} M voxels/sec ({:.2}x)",
                        b.attribute_name,
                        b.active_backend,
                        b.active_ms,
                        b.rust_ms,
                        b.mega_voxels_per_sec,
                        b.speedup
                    )),
            );
        }

        root.child(self.render_operator_runner_card(cx))
            .child(bench_card)
            .into_any_element()
    }
}
