use std::path::PathBuf;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_core::{SurvInfo, VolumeBrick};
use seis_interp::{Horizon3D, RgtTransformMapper, RgtUnitsMode, TransformDirection};
use seis_io::{InMemoryVolume, VolumeEntry, VolumeId, VolumeRole};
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
    /// Hale (2010) / Wu & Hale (2015) global dip-integrated PCG RGT solver (Pure Mojo ABI v3).
    HaleSlope,
    /// Wu et al. (2022) multi-pass iterative global RGT solver (Pure Mojo ABI v3).
    Wu2022Iterative,
    /// Regular single-horizon out-of-core surface flattening (`seis.rgt.build_horizon_rgt`).
    HorizonSurface,
}

impl FlattenMethod {
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HaleSlope => "hale_wu2015",
            Self::Wu2022Iterative => "wu2022_iterative",
            Self::HorizonSurface => "horizon_surface",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HaleSlope => "Wu & Hale (PCG)",
            Self::Wu2022Iterative => "Wu 2022 (Iter)",
            Self::HorizonSurface => "Surface (1-Hor)",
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
    #[allow(dead_code)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mojo => "mojo",
            Self::Gpu => "auto",
            Self::Numpy => "rust",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mojo => "Pure Mojo ABI v3",
            Self::Gpu => "Auto Fastest",
            Self::Numpy => "Rust Streaming",
        }
    }

    pub fn to_policy(self) -> seis_ops::BackendPolicy {
        match self {
            Self::Mojo => seis_ops::BackendPolicy::PreferMojo,
            Self::Gpu => seis_ops::BackendPolicy::AutoFastest,
            Self::Numpy => seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlattenDisplayMode {
    Original,
    Flattened,
    Rgt,
}

fn default_solver_ram_mb() -> usize {
    1024
}

fn default_cg_iters() -> usize {
    60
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
    #[serde(default = "default_solver_ram_mb")]
    pub max_solver_ram_mb: usize,
    #[serde(default = "default_cg_iters")]
    pub cg_iters: usize,
}

impl Default for FlattenerParams {
    fn default() -> Self {
        Self {
            method: FlattenMethod::HaleSlope,
            backend: FlattenBackend::Mojo,
            sigma1: 6.0,
            sigma2: 6.0,
            wu_niter: 2,
            lam: 0.85,
            use_active_horizon_barrier: false,
            max_solver_ram_mb: default_solver_ram_mb(),
            cg_iters: default_cg_iters(),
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

/// Kept for backward-compatible workspace initialization; the native Pure-Mojo ABI v3 pipeline
/// runs directly in-process with zero Python dependency.
pub fn detect_flattener_python() -> Option<(PathBuf, PathBuf)> {
    None
}

impl SeisWorkstation {
    /// Returns true when our Pure-Mojo ABI v3 Wu & Hale RGT solver (`mojo.rgt.wu_hale_solve`)
    /// is mounted in `self.op_catalog.ops`.
    pub fn is_mojo_flattener_mounted(&self) -> bool {
        self.op_catalog
            .ops
            .resolve_global_plugin("mojo.rgt.wu_hale_solve", seis_ops::BackendPolicy::PreferMojo)
            .is_ok()
    }

    /// Launch 3D Flattening & RGT directly through the unified `JobManager` (ZERO Python,
    /// ZERO temp `.f32` files, strictly RAM-budgeted `.sbrk` streaming, live progress & cancel):
    /// - `FlattenMethod::HorizonSurface` -> `seis.rgt.build_horizon_rgt` (single-horizon surface)
    /// - `FlattenMethod::HaleSlope` / `Wu2022Iterative` -> `seis.rgt.multi_horizon_rgt`
    ///   (Pure-Mojo ABI v3 accelerated streaming Wu & Hale PCG + 8-tap sinc resampler)
    pub fn run_3d_flattening(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let params = self.flattener_params.clone();
        let policy = params.backend.to_policy();

        if params.method == FlattenMethod::HorizonSurface {
            let Some(hor) = self.horizons.get(self.active_horizon) else {
                self.flattener_log =
                    "Single-horizon surface flattening requires at least 1 interpreted horizon."
                        .into();
                self.push_toast(
                    crate::state::ToastLevel::Warning,
                    "Pick or select a reference horizon first",
                );
                return;
            };
            let h_name = hor.name.clone();
            let req = seis_runtime::OperatorRequest::new("seis.rgt.build_horizon_rgt")
                .with_params(
                    seis_ops::ParamMap::new()
                        .with("horizon_name", seis_ops::ParamValue::String(h_name.clone()))
                        .with("open_wheeler", seis_ops::ParamValue::Bool(false)),
                )
                .activate(true)
                .with_backend_policy(policy);
            match self.submit_operator_job(
                req,
                seis_runtime::JobOrigin::UserUi,
                None,
                Some(format!("Surface Flattening ({h_name})")),
                cx,
            ) {
                Ok(_) => {
                    self.flattener_log = format!(
                        "Dispatched out-of-core Single-Horizon Surface Flattening on '{h_name}' (.sbrk streaming)."
                    );
                    self.status_msg = self.flattener_log.clone();
                }
                Err(err) => {
                    self.flattener_log = format!("Surface flattening error: {err}");
                    self.push_toast(crate::state::ToastLevel::Error, format!("{err}"));
                }
            }
            return;
        }

        // Wu & Hale (2015) PCG or Wu (2022) Iterative — Pure Mojo ABI v3 accelerated, strictly RAM-bounded!
        let mut p = seis_ops::ParamMap::new();
        p.insert(
            "method",
            seis_ops::ParamValue::Enum(params.method.as_str().to_string()),
        );
        p.insert("sigma1", seis_ops::ParamValue::Float(params.sigma1));
        p.insert("sigma2", seis_ops::ParamValue::Float(params.sigma2));
        p.insert(
            "smooth_iterations",
            seis_ops::ParamValue::Int(params.cg_iters.clamp(5, 300) as i64),
        );
        p.insert(
            "wu_passes",
            seis_ops::ParamValue::Int(params.wu_niter.clamp(1, 5) as i64),
        );
        p.insert(
            "horizon_weight",
            seis_ops::ParamValue::Float(params.lam.clamp(0.0, 2.0)),
        );
        p.insert(
            "use_active_horizon_barrier",
            seis_ops::ParamValue::Bool(params.use_active_horizon_barrier),
        );
        p.insert(
            "max_solver_ram_mb",
            seis_ops::ParamValue::Int(params.max_solver_ram_mb.clamp(128, 4096) as i64),
        );
        p.insert("open_wheeler", seis_ops::ParamValue::Bool(false));

        let survey = self.volumes.primary_raw().store.survey().clone();
        let (strides, g, est_bytes) = seis_runtime::compute_solver_grid_strides(
            survey.n_il(),
            survey.n_xl(),
            survey.n_z(),
            params.max_solver_ram_mb,
        );
        let mojo_active = self.is_mojo_flattener_mounted()
            && params.backend != FlattenBackend::Numpy;
        let engine_lbl = if mojo_active {
            "Pure Mojo ABI v3"
        } else {
            "Rust Streaming"
        };

        let req = seis_runtime::OperatorRequest::new("seis.rgt.multi_horizon_rgt")
            .with_params(p)
            .activate(true)
            .with_backend_policy(policy);
        match self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(format!("{} ({engine_lbl})", params.method.label())),
            cx,
        ) {
            Ok(_) => {
                self.flattener_log = format!(
                    "Running {} [{engine_lbl}] (zero Python)\nSurvey {}×{}×{} -> solver grid {}×{}×{} (stride {}×{}×{}, est {:.0} MB / {} MB cap)\nStreaming full-res Flattened + RGT directly to .sbrk...",
                    params.method.label(),
                    survey.n_il(),
                    survey.n_xl(),
                    survey.n_z(),
                    g[0],
                    g[1],
                    g[2],
                    strides[0],
                    strides[1],
                    strides[2],
                    (est_bytes as f64) / (1024.0 * 1024.0),
                    params.max_solver_ram_mb,
                );
                self.status_msg = format!("Running {} ({engine_lbl})...", params.method.label());
            }
            Err(err) => {
                self.flattener_log = format!("Wu & Hale Flattening rejected: {err}");
                self.push_toast(crate::state::ToastLevel::Error, format!("{err}"));
            }
        }
    }

    /// Currently active Flattened volume (honors the selected/newest flattening set such as
    /// Wu & Hale vs Single-Horizon Surface, never stuck on the oldest volume in the registry).
    pub fn active_flattened_entry(&self) -> Option<&VolumeEntry> {
        if let Some(fid) = self.active_flattened_volume_id
            && let Some(e) = self.volumes.get(fid)
            && e.meta.role == VolumeRole::Flattened
        {
            return Some(e);
        }
        if let Some(rid) = self.active_rgt_volume_id
            && let Some(e) = self.volumes.paired_flattened_for(rid)
        {
            return Some(e);
        }
        let active = self.volumes.active();
        if active.meta.role == VolumeRole::Flattened {
            return Some(active);
        }
        if active.meta.role == VolumeRole::RelativeGeologicTime
            && let Some(e) = self.volumes.paired_flattened_for(active.meta.id)
        {
            return Some(e);
        }
        self.volumes.get_latest_by_role(VolumeRole::Flattened)
    }

    /// Currently active RGT volume paired with the active flattening methodology.
    pub fn active_rgt_entry(&self) -> Option<&VolumeEntry> {
        if let Some(rid) = self.active_rgt_volume_id
            && let Some(e) = self.volumes.get(rid)
            && e.meta.role == VolumeRole::RelativeGeologicTime
        {
            return Some(e);
        }
        if let Some(fid) = self.active_flattened_volume_id
            && let Some(e) = self.volumes.paired_rgt_for(fid)
        {
            return Some(e);
        }
        let active = self.volumes.active();
        if active.meta.role == VolumeRole::RelativeGeologicTime {
            return Some(active);
        }
        if active.meta.role == VolumeRole::Flattened
            && let Some(e) = self.volumes.paired_rgt_for(active.meta.id)
        {
            return Some(e);
        }
        self.volumes
            .get_latest_by_role(VolumeRole::RelativeGeologicTime)
    }

    /// Concise badge label for the active flattening methodology set (e.g. `"Wu & Hale (Mojo)"`
    /// or `"Surface · Top Reservoir"`).
    pub fn active_flatten_set_short_label(&self) -> String {
        if let Some(f) = self.active_flattened_entry() {
            seis_io::flattening_set_short_label(&f.meta.name)
        } else if let Some(r) = self.active_rgt_entry() {
            seis_io::flattening_set_short_label(&r.meta.name)
        } else {
            "Flattening".into()
        }
    }

    /// Select a specific Flattened/RGT methodology pair and optionally display its Flattened or RGT cube.
    pub fn activate_flatten_set(
        &mut self,
        flat_id: Option<VolumeId>,
        rgt_id: Option<VolumeId>,
        mode: FlattenDisplayMode,
    ) {
        self.active_flattened_volume_id = flat_id;
        self.active_rgt_volume_id = rgt_id;
        self.wheeler_cache_key = None;
        for cache in self.tab_caches.values_mut() {
            cache.wheeler_cache_key = None;
        }
        self.map_attr_cache_key = None;
        self.set_flatten_display_mode(mode);
    }

    /// Inverse-warp a flattened-domain volume (or derived flattened attribute) back into Original
    /// structural Z space using its EXACT paired RGT cube (Wu & Hale ↔ Wu & Hale, Surface ↔ Surface).
    pub fn unflatten_volume_via_paired_rgt(
        &mut self,
        target_vol_id: Option<VolumeId>,
        cx: &mut Context<Self>,
    ) {
        let target_entry = if let Some(vid) = target_vol_id {
            self.volumes.get(vid).cloned()
        } else {
            let active = self.volumes.active();
            if matches!(
                active.meta.role,
                VolumeRole::SeismicRaw | VolumeRole::RelativeGeologicTime
            ) {
                self.active_flattened_entry().cloned()
            } else {
                Some(active.clone())
            }
        };
        let Some(vol) = target_entry else {
            self.push_toast(
                crate::state::ToastLevel::Warning,
                "No flattened volume or flattened-domain attribute available to inverse-warp.",
            );
            return;
        };
        let paired_rgt = if vol.meta.role == VolumeRole::Flattened {
            self.volumes
                .paired_rgt_for(vol.meta.id)
                .or_else(|| self.active_rgt_entry())
                .cloned()
        } else {
            self.active_rgt_entry()
                .or_else(|| self.volumes.paired_rgt_for(vol.meta.id))
                .cloned()
        };
        let Some(rgt) = paired_rgt else {
            self.push_toast(
                crate::state::ToastLevel::Warning,
                "No paired RGT volume found for inverse warp.",
            );
            return;
        };
        let req = seis_runtime::OperatorRequest::new("seis.rgt.unflatten_volume")
            .with_input("volume", seis_runtime::InputBinding::Volume { id: vol.meta.id.0 })
            .with_input("rgt", seis_runtime::InputBinding::Volume { id: rgt.meta.id.0 })
            .activate(true)
            .with_backend_policy(self.op_backend_policy);
        let label = format!("Inverse-warping '{}' via '{}'", vol.meta.name, rgt.meta.name);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(label),
            cx,
        ) {
            self.push_toast(
                crate::state::ToastLevel::Error,
                format!("Unflatten volume failed: {err}"),
            );
        }
    }

    /// Warp all interpretation objects between Flattened and Original structural space using
    /// the specified (or currently active paired) RGT volume.
    pub fn transform_interps_via_active_rgt(
        &mut self,
        rgt_id: Option<VolumeId>,
        to_original: bool,
        switch_to_original_view: bool,
        cx: &mut Context<Self>,
    ) {
        let rgt = rgt_id
            .and_then(|id| self.volumes.get(id))
            .or_else(|| self.active_rgt_entry())
            .cloned();
        let Some(rgt) = rgt else {
            self.push_toast(
                crate::state::ToastLevel::Warning,
                "No RGT volume available for interpretation warp.",
            );
            return;
        };
        let dir_str = if to_original {
            "flattened_to_original"
        } else {
            "original_to_flattened"
        };
        let req = seis_runtime::OperatorRequest::new("seis.rgt.transform_objects")
            .with_input("rgt", seis_runtime::InputBinding::Volume { id: rgt.meta.id.0 })
            .with_params(
                seis_ops::ParamMap::new()
                    .with("direction", seis_ops::ParamValue::Enum(dir_str.into()))
                    .with("object_types", seis_ops::ParamValue::String("all".into()))
                    .with("create_copy", seis_ops::ParamValue::Bool(false)),
            )
            .with_backend_policy(self.op_backend_policy);
        let label = if to_original {
            format!("Returning interps → Original ({})", rgt.meta.name)
        } else {
            format!("Warping interps → Flattened ({})", rgt.meta.name)
        };
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(label),
            cx,
        ) {
            self.push_toast(
                crate::state::ToastLevel::Error,
                format!("Warp interps failed: {err}"),
            );
        }
        if to_original
            && switch_to_original_view
            && self.flatten_display_mode != FlattenDisplayMode::Original
        {
            self.set_flatten_display_mode(FlattenDisplayMode::Original);
        }
    }

    /// 1-click toggle between Flattened and Unflattened (Original) views.
    /// If no flattened/RGT volume exists yet, opens the Flattening & RGT panel directly.
    pub fn toggle_flattened_view(&mut self) {
        if self.active_flattened_entry().is_some() {
            let next = if self.flatten_display_mode == FlattenDisplayMode::Flattened {
                FlattenDisplayMode::Original
            } else {
                FlattenDisplayMode::Flattened
            };
            self.set_flatten_display_mode(next);
        } else if self.active_rgt_entry().is_some() {
            let next = if self.flatten_display_mode == FlattenDisplayMode::Rgt {
                FlattenDisplayMode::Original
            } else {
                FlattenDisplayMode::Rgt
            };
            self.set_flatten_display_mode(next);
        } else {
            self.inspector_open = true;
            self.inspector_view = crate::state::InspectorView::Advanced;
            self.ribbon_tab = crate::state::RibbonTab::Flattening;
            self.push_toast(
                crate::state::ToastLevel::Info,
                "No flattened cube yet — choose Wu & Hale or Surface in Flattening & RGT",
            );
        }
    }

    /// Instantly switch the active 3D/2D seismic cube between Original (unflattened standard volume),
    /// Flattened (Wheeler), and RGT (u1), keeping `self.volumes` registry and `self.volume`
    /// completely synchronized for ALL methodologies (Surface RGT, Wu & Hale Pure Mojo ABI v3,
    /// and reloaded `.seistect` projects) without creating duplicate copies.
    pub fn set_flatten_display_mode(&mut self, mode: FlattenDisplayMode) {
        if mode == self.flatten_display_mode && mode == FlattenDisplayMode::Original {
            let raw_id = self.volumes.primary_raw().meta.id;
            if self.volumes.active_id() == raw_id {
                return;
            }
        }
        match mode {
            FlattenDisplayMode::Original => {
                let raw_id = self.volumes.primary_raw().meta.id;
                self.flatten_original_backup = None;
                self.select_volume(raw_id);
                self.flatten_display_mode = FlattenDisplayMode::Original;
                self.status_msg = "Viewing Original (Unflattened) Standard Seismic Volume".into();
            }
            FlattenDisplayMode::Flattened => {
                if let Some(existing) = self.active_flattened_entry().cloned() {
                    let flat_id = existing.meta.id;
                    let name = existing.meta.name.clone();
                    self.select_volume(flat_id);
                    self.flatten_display_mode = FlattenDisplayMode::Flattened;
                    self.status_msg = format!(
                        "Viewing {name} — click 'Original' in header or tree anytime to unflatten view"
                    );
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
                    self.status_msg =
                        "Viewing Flattened Wheeler/Stratal Volume — scrub Z-slice for paleogeographic stratal slices!"
                            .into();
                } else {
                    return;
                }
            }
            FlattenDisplayMode::Rgt => {
                if let Some(existing) = self.active_rgt_entry().cloned() {
                    let rgt_id = existing.meta.id;
                    let rname = existing.meta.name.clone();
                    self.select_volume(rgt_id);
                    self.flatten_display_mode = FlattenDisplayMode::Rgt;
                    let st = self.volume.stats();
                    self.status_msg = format!(
                        "Viewing {rname} — {:.1}..{:.1}",
                        st.min, st.max
                    );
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
                    let st = self.volume.stats();
                    self.status_msg = format!(
                        "Viewing 3D Relative Geologic Time (RGT) — {:.1}..{:.1}",
                        st.min, st.max
                    );
                } else {
                    return;
                }
            }
        }
    }

    /// Extract one whole-survey 3D Horizon surface directly from the active RGT volume
    /// (Single-Horizon Surface RGT, Wu & Hale Mojo ABI v3 `.sbrk`, or legacy `flattener_artifacts`)
    /// at flattened slice index `u_idx` and switch back to Original view so you see it draped in 3D!
    pub fn extract_rgt_horizon_at(&mut self, u_idx: usize, switch_to_original: bool) {
        let Some(rgt_entry) = self.active_rgt_entry().cloned() else {
            return;
        };
        let survey = rgt_entry.store.survey().clone();
        let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
        let u = u_idx.min(n_z.saturating_sub(1));
        let z_val = survey.z.value_at(u);
        let unit = survey.z_domain.unit_label();

        let palette: [[f32; 4]; 6] = [
            [1.0, 0.78, 0.22, 0.94],
            [0.25, 0.92, 0.78, 0.92],
            [0.45, 0.72, 1.0, 0.92],
            [0.98, 0.45, 0.72, 0.92],
            [0.65, 0.95, 0.35, 0.92],
            [0.98, 0.56, 0.25, 0.92],
        ];
        let col = palette[self.horizons.len() % palette.len()];
        let mut hor = Horizon3D::new(format!("RGT Horizon ({z_val:.0}{unit})"), n_il, n_xl, col);
        hor.color_by_depth = true;

        if let Some(art) = &self.flattener_artifacts
            && art.x1_brick.layout.n_il == n_il
            && art.x1_brick.layout.n_xl == n_xl
            && art.x1_brick.layout.n_z == n_z
        {
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let z_f = art.x1_brick.get(il, xl, u);
                    if z_f.is_finite() && z_f >= 0.0 && z_f <= (n_z - 1) as f32 {
                        hor.z_grid[il * n_xl + xl] = z_f;
                    }
                }
            }
        } else {
            // Stream out-of-core from `.sbrk` RGT via RgtTransformMapper (bounded RAM!)
            let mut mapper =
                RgtTransformMapper::new(rgt_entry.store.as_ref(), None, RgtUnitsMode::Auto);
            let u_f = u as f32;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    if let Some(z_f) = mapper.map_z(
                        il as f32,
                        xl as f32,
                        u_f,
                        TransformDirection::FlattenedToOriginal,
                    ) {
                        hor.z_grid[il * n_xl + xl] = z_f;
                    }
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

    /// Extract 5 evenly spaced whole-survey 3D stratigraphic horizons directly from the active RGT volume.
    pub fn extract_rgt_horizon_stack(&mut self) {
        let Some(n_z) = self
            .active_rgt_entry()
            .map(|e| e.store.survey().n_z())
        else {
            return;
        };
        for k in 1..=5 {
            let u = ((n_z as f32) * (k as f32 / 6.0)).round() as usize;
            self.extract_rgt_horizon_at(u, false);
        }
        if self.flatten_display_mode != FlattenDisplayMode::Original {
            self.set_flatten_display_mode(FlattenDisplayMode::Original);
        }
        self.status_msg =
            "Extracted 5 whole-survey stratigraphic 3D horizons from RGT volume!".into();
    }

    /// Render the **3D Seismic Flattening & RGT (Pure Mojo ABI v3 + Surface RGT)** studio UI.
    pub fn render_flattener_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let mojo_ready = self.is_mojo_flattener_mounted();
        let active_flat = self.active_flattened_entry();
        let active_rgt = self.active_rgt_entry();
        let has_flat = active_flat.is_some();
        let has_rgt = active_rgt.is_some();
        let has_result = self.flattener_artifacts.is_some() || has_flat || has_rgt;
        let flatten_sets = self.volumes.flattening_sets();
        let active_flat_id = active_flat.map(|e| e.meta.id);
        let active_rgt_id = active_rgt.map(|e| e.meta.id);
        let active_rgt_name = active_rgt
            .map(|e| e.meta.name.clone())
            .unwrap_or_default();
        let active_set_lbl = self.active_flatten_set_short_label();
        let is_surface_method = self.flattener_params.method == FlattenMethod::HorizonSurface;
        let mojo_cli_ready = self.mojo_cli_path.is_some();

        let method_pill = |id: &'static str, m: FlattenMethod, cx: &mut Context<Self>| {
            let active = self.flattener_params.method == m;
            div()
                .id(id)
                .flex_1()
                .py(px(5.))
                .px(px(4.))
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
                .text_size(px(9.5))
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
                .text_size(px(9.5))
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

        let survey = self.volumes.primary_raw().store.survey();
        let (plan_strides, plan_grid, plan_bytes) = seis_runtime::compute_solver_grid_strides(
            survey.n_il(),
            survey.n_xl(),
            survey.n_z(),
            self.flattener_params.max_solver_ram_mb,
        );

        let mut cfg_card = card("3D SEISMIC FLATTENING & RGT (ZERO PYTHON)")
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(if mojo_ready {
                        ACCENT_WELL
                    } else {
                        ACCENT_HORIZON
                    })))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(if mojo_ready {
                                "Pure Mojo ABI v3 mounted (zero Python · .sbrk streaming)"
                            } else if mojo_cli_ready {
                                "Mojo ABI v3 not compiled yet (Rust streaming fallback active)"
                            } else {
                                "Rust out-of-core streaming ready (build mojo/seis_kernels_v3.mojo for Mojo)"
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(method_pill("fl-m-hale", FlattenMethod::HaleSlope, cx))
                    .child(method_pill("fl-m-wu", FlattenMethod::Wu2022Iterative, cx))
                    .child(method_pill("fl-m-surf", FlattenMethod::HorizonSurface, cx)),
            );

        if !mojo_ready && mojo_cli_ready {
            cfg_card = cfg_card.child(icon_action_button(
                "fl-build-mojo-v3",
                Icon::Bolt,
                ACCENT_WELL,
                "Compile & Mount Pure Mojo ABI v3 Plugin",
                false,
                cx.listener(|this, _, window, cx| {
                    this.mojo_source_path =
                        crate::mojo_studio::resolve_mojo_asset("mojo/seis_kernels_v3.mojo");
                    this.compile_and_hot_reload_mojo(window, cx);
                    cx.notify();
                }),
            ));
        }

        if is_surface_method {
            let active_h = self
                .horizons
                .get(self.active_horizon)
                .map(|h| format!("{} ({} picks)", h.name, h.pick_count()))
                .unwrap_or_else(|| "None — pick a horizon first".into());
            cfg_card = cfg_card.child(
                div()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0a0d12))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .text_size(px(10.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!(
                        "Reference Horizon: {active_h}\nStreams single-horizon flattened + monotonic RGT directly to .sbrk with bounded ~3-slab RAM."
                    )),
            );
        } else {
            cfg_card = cfg_card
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
                            ((self.flattener_params.sigma1 - 1.0) / 19.0).clamp(0.0, 1.0),
                            ACCENT_ZSLICE,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.sigma1 = 1.0 + t.clamp(0.0, 1.0) * 19.0;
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
                            ((self.flattener_params.sigma2 - 1.0) / 19.0).clamp(0.0, 1.0),
                            ACCENT_CROSSLINE,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.sigma2 = 1.0 + t.clamp(0.0, 1.0) * 19.0;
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
                                .child(div().text_color(c(TEXT_SECONDARY)).child("Solver RAM Cap"))
                                .child(div().text_color(c(TEXT_PRIMARY)).child(format!(
                                    "{} MB ({}×{}×{}, est {:.0} MB)",
                                    self.flattener_params.max_solver_ram_mb,
                                    plan_grid[0],
                                    plan_grid[1],
                                    plan_grid[2],
                                    (plan_bytes as f64) / (1024.0 * 1024.0)
                                ))),
                        )
                        .child(sleek_slider(
                            "fl-ram-cap",
                            ((self.flattener_params.max_solver_ram_mb as f32 - 256.0) / 3840.0)
                                .clamp(0.0, 1.0),
                            ACCENT_WELL,
                            cx.listener(|this, t: &f32, _, cx| {
                                let mb = 256.0 + t.clamp(0.0, 1.0) * 3840.0;
                                this.flattener_params.max_solver_ram_mb =
                                    ((mb / 128.0).round() as usize * 128).clamp(256, 4096);
                                cx.notify();
                            }),
                        ))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!(
                                    "Adaptive solver stride: {}×{}×{} -> full-res {}×{}×{} .sbrk output",
                                    plan_strides[0],
                                    plan_strides[1],
                                    plan_strides[2],
                                    survey.n_il(),
                                    survey.n_xl(),
                                    survey.n_z()
                                )),
                        ),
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
                                .child(div().text_color(c(TEXT_SECONDARY)).child("PCG Iterations"))
                                .child(
                                    div()
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{}", self.flattener_params.cg_iters)),
                                ),
                        )
                        .child(sleek_slider(
                            "fl-cg-it",
                            ((self.flattener_params.cg_iters as f32 - 10.0) / 190.0)
                                .clamp(0.0, 1.0),
                            ACCENT_INLINE,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.cg_iters =
                                    (10.0 + t.clamp(0.0, 1.0) * 190.0).round() as usize;
                                cx.notify();
                            }),
                        )),
                );

            if self.flattener_params.method == FlattenMethod::Wu2022Iterative {
                cfg_card = cfg_card.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_size(px(11.))
                                .child(div().text_color(c(TEXT_SECONDARY)).child("Wu 2022 Passes"))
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
                );
            }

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
                                .child(
                                    div()
                                        .text_color(c(TEXT_SECONDARY))
                                        .child("Horizon Constraint Weight"),
                                )
                                .child(
                                    div()
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{:.2}", self.flattener_params.lam)),
                                ),
                        )
                        .child(sleek_slider(
                            "fl-lam",
                            (self.flattener_params.lam / 2.0).clamp(0.0, 1.0),
                            ACCENT_HORIZON,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.flattener_params.lam = t.clamp(0.0, 1.0) * 2.0;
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
                );
        }

        cfg_card = cfg_card.child(icon_action_button(
            "btn-run-flatten",
            Icon::Play,
            0xffffff,
            if is_surface_method {
                "Run Surface Flattening (.sbrk)".to_string()
            } else {
                format!(
                    "Run {} ({})",
                    self.flattener_params.method.label(),
                    if mojo_ready && self.flattener_params.backend != FlattenBackend::Numpy {
                        "Mojo"
                    } else {
                        "Rust"
                    }
                )
            },
            true,
            cx.listener(|this, _, window, cx| {
                this.run_3d_flattening(window, cx);
                cx.notify();
            }),
        ));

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

        // Quick Original <-> Flattened <-> RGT switcher (works for ALL methodologies & reloaded projects!)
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

            let mut results_card = card("WHEELER / RGT VIEW & HORIZONS");
            if !flatten_sets.is_empty() {
                let mut set_bar = div().flex().flex_wrap().gap(px(4.));
                for (si, set) in flatten_sets.iter().enumerate() {
                    let is_sel = (set.flattened_id.is_some() && set.flattened_id == active_flat_id)
                        || (set.rgt_id.is_some() && set.rgt_id == active_rgt_id);
                    let fid = set.flattened_id;
                    let rid = set.rgt_id;
                    let target_mode = match self.flatten_display_mode {
                        FlattenDisplayMode::Rgt if rid.is_some() => FlattenDisplayMode::Rgt,
                        _ if fid.is_some() => FlattenDisplayMode::Flattened,
                        _ => FlattenDisplayMode::Rgt,
                    };
                    set_bar = set_bar.child(
                        div()
                            .id(("fl-set-pill", si))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if is_sel { c(ACCENT_WELL) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if is_sel {
                                    s.bg(c(ACCENT_WELL))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .border_1()
                            .border_color(if is_sel {
                                c(ACCENT_WELL)
                            } else {
                                c(BORDER_SUBTLE)
                            })
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(if is_sel {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if is_sel {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.activate_flatten_set(fid, rid, target_mode);
                                    cx.notify();
                                }),
                            )
                            .child(set.label.clone()),
                    );
                }
                results_card = results_card.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!("Active Flattening Set · {active_set_lbl}")),
                        )
                        .child(set_bar),
                );
            }

            results_card = results_card
                .child(
                    div()
                        .flex()
                        .gap(px(4.))
                        .child(mode_btn(
                            "fl-v-orig",
                            FlattenDisplayMode::Original,
                            "Original",
                            Icon::Cube3D,
                        ))
                        .child(mode_btn(
                            "fl-v-flat",
                            FlattenDisplayMode::Flattened,
                            "Flattened",
                            Icon::Layers,
                        ))
                        .child(mode_btn(
                            "fl-v-rgt",
                            FlattenDisplayMode::Rgt,
                            "RGT u1",
                            Icon::Palette,
                        )),
                )
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child("Original returns instantly to the standard unflattened cube (zero copy). Flattened & RGT always follow the active methodology set above."),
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

        // Bidirectional Flattened <-> Original Space Warp card (bound explicitly to the active paired RGT!)
        if has_rgt {
            let active_role = self.volumes.active().meta.role;
            let unflat_btn_label = if matches!(
                active_role,
                VolumeRole::SeismicRaw | VolumeRole::RelativeGeologicTime
            ) {
                "Inverse-Warp Flattened → Z"
            } else if active_role == VolumeRole::Flattened {
                "Inverse-Warp Cube → Original Z"
            } else {
                "Unflatten Active Attr → Z"
            };
            let warp_card = card("FLATTENED ↔ ORIGINAL SPACE WARP")
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(c(ACCENT_WELL))
                        .child(format!("Paired RGT: {active_rgt_name}")),
                )
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child("Interpret horizons, faults, channels, or geobodies on Flattened slices, then return them to Original structural Z — or inverse-warp a flattened-domain attribute/cube via its paired RGT."),
                )
                .child(icon_action_button(
                    "btn-unflatten-interps",
                    Icon::Cube3D,
                    0xffffff,
                    "Return All Interps → Original Space",
                    true,
                    cx.listener(|this, _, _, cx| {
                        this.transform_interps_via_active_rgt(None, true, true, cx);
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
                                this.transform_interps_via_active_rgt(None, false, false, cx);
                                cx.notify();
                            }),
                        ))
                        .child(icon_action_button(
                            "btn-unflatten-vol",
                            Icon::Cube3D,
                            ACCENT_ZSLICE,
                            unflat_btn_label,
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.unflatten_volume_via_paired_rgt(None, cx);
                                cx.notify();
                            }),
                        )),
                );
            root = root.child(warp_card);
        }

        let _ = (ACCENT_FAULT, rgba(0x00000000));
        root.into_any_element()
    }
}
