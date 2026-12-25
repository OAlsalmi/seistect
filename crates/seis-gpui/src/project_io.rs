use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use glam::Vec3;
use gpui::{Context, Window};
use seis_attrib::{AttributeKind, GsdMode};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SurvInfo};
use seis_interp::{
    FaultSurface, Geobody3D, GeologicalHypothesis, GeologicalStructure, GeologicalSynthesis,
    Horizon3D, InterpGridRegion, PointSet3D, Polygon3D, SeedPoint, TrackerConfig, WellBore,
};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, ProjectWorkspace, RecentProjectEntry,
    SegyBrickedImportResult, SegyError, SharedVolume, VolumeBacking, VolumeId, VolumeRegistry,
    VolumeRole, VolumeStore, format_bytes, import_segy_to_bricked,
    import_segy_to_bricked_with_progress, load_recent_projects, read_f32_vec,
    record_recent_project, sanitize_slug, unix_now, write_f32_slice_atomic, write_json_atomic,
};
use seis_render::VolumeOpacityMode;
use serde::{Deserialize, Serialize};

use crate::agent_chat::{UiChatImage, UiChatMessage, UiToolCall};
use crate::flattener_ui::{FlattenDisplayMode, FlattenerMetrics, FlattenerParams};
use crate::rgb_blend_dialog::{
    RgbBlendDialogState, RgbProbeGeometry, RgbScalingMode, RgbSourceMode,
};
use crate::slice_dialog::{SceneSliceObject, SliceSource};
use crate::state::{DrawerTab, RibbonTab, SeisWorkstation, ToastLevel};
use crate::viz_tabs::VizWindow;

pub const PROJECT_MANIFEST_VERSION: u32 = 3;

/// Serializable volume catalog entry stored in `project.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedVolumeEntry {
    pub id: usize,
    pub name: String,
    pub role: VolumeRole,
    pub storage_label: String,
    pub provenance: String,
    pub backing: VolumeBacking,
}

fn default_grad_weight() -> f32 {
    0.0
}

fn default_shadow_strength() -> f32 {
    0.22
}

fn default_true() -> bool {
    true
}

/// Serializable 3D volume raymarching parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedVolumeRenderParams {
    pub enabled: bool,
    pub deadband: f32,
    pub density: f32,
    pub steps: u32,
    pub crop_il: [f32; 2],
    pub crop_xl: [f32; 2],
    pub crop_z: [f32; 2],
    #[serde(default)]
    pub opacity_mode: VolumeOpacityMode,
    #[serde(default = "default_grad_weight")]
    pub gradient_weight: f32,
    #[serde(default = "default_shadow_strength")]
    pub shadow_strength: f32,
    #[serde(default = "default_true")]
    pub tricubic: bool,
    #[serde(default = "default_true")]
    pub empty_space_skipping: bool,
}

/// Serializable user-added 3D extra slice object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedExtraSlice {
    pub id: u64,
    pub name: String,
    pub axis: SliceAxis,
    pub index: usize,
    pub source: SliceSource,
    pub mapper: ColorMapper,
    pub visible: bool,
    pub border_color: [f32; 4],
}

/// Serializable RGB Spectral Blend / Horizon Probe configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedRgbConfig {
    pub configured: bool,
    pub source_mode: RgbSourceMode,
    pub geometry: RgbProbeGeometry,
    pub input_volume_id: usize,
    pub freqs_hz: [f32; 3],
    pub cycles: f32,
    pub phase_deg: f32,
    pub gsd_mode: GsdMode,
    pub max_filter_len: f32,
    pub save_gsd_volumes: bool,
    pub vol_r_id: usize,
    pub vol_g_id: usize,
    pub vol_b_id: usize,
    pub horizon_idx: usize,
    pub top_horizon_idx: usize,
    pub base_horizon_idx: usize,
    pub stratal_alpha: f32,
    pub probe_half_window: usize,
    pub smooth_horizon: bool,
    pub fill_horizon_gaps: bool,
    pub scaling_mode: RgbScalingMode,
    pub clip_pct: f32,
    pub log_scale: bool,
}

impl SavedRgbConfig {
    pub fn from_dialog(d: &RgbBlendDialogState) -> Self {
        Self {
            configured: d.configured,
            source_mode: d.source_mode,
            geometry: d.geometry,
            input_volume_id: d.input_volume_id.0,
            freqs_hz: d.freqs_hz,
            cycles: d.cycles,
            phase_deg: d.phase_deg,
            gsd_mode: d.gsd_mode,
            max_filter_len: d.max_filter_len,
            save_gsd_volumes: d.save_gsd_volumes,
            vol_r_id: d.vol_r_id.0,
            vol_g_id: d.vol_g_id.0,
            vol_b_id: d.vol_b_id.0,
            horizon_idx: d.horizon_idx,
            top_horizon_idx: d.top_horizon_idx,
            base_horizon_idx: d.base_horizon_idx,
            stratal_alpha: d.stratal_alpha,
            probe_half_window: d.probe_half_window,
            smooth_horizon: d.smooth_horizon,
            fill_horizon_gaps: d.fill_horizon_gaps,
            scaling_mode: d.scaling_mode,
            clip_pct: d.clip_pct,
            log_scale: d.log_scale,
        }
    }

    pub fn apply_to_dialog(&self, d: &mut RgbBlendDialogState) {
        d.open = false;
        d.configured = self.configured;
        d.source_mode = self.source_mode;
        d.geometry = self.geometry;
        d.input_volume_id = VolumeId(self.input_volume_id);
        d.freqs_hz = self.freqs_hz;
        d.cycles = self.cycles;
        d.phase_deg = self.phase_deg;
        d.gsd_mode = self.gsd_mode;
        d.max_filter_len = self.max_filter_len;
        d.save_gsd_volumes = self.save_gsd_volumes;
        d.vol_r_id = VolumeId(self.vol_r_id);
        d.vol_g_id = VolumeId(self.vol_g_id);
        d.vol_b_id = VolumeId(self.vol_b_id);
        d.horizon_idx = self.horizon_idx;
        d.top_horizon_idx = self.top_horizon_idx;
        d.base_horizon_idx = self.base_horizon_idx;
        d.stratal_alpha = self.stratal_alpha;
        d.probe_half_window = self.probe_half_window;
        d.smooth_horizon = self.smooth_horizon;
        d.fill_horizon_gaps = self.fill_horizon_gaps;
        d.scaling_mode = self.scaling_mode;
        d.clip_pct = self.clip_pct;
        d.log_scale = self.log_scale;
        d.spectrum_vol_id = None;
        d.spectrum = None;
        d.spectrum_loading = false;
    }
}

/// Top-level `project.json` manifest (schema v3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub version: u32,
    pub name: String,
    pub created_unix: u64,
    pub modified_unix: u64,
    pub survey: SurvInfo,
    pub header_text: String,
    pub volumes: Vec<SavedVolumeEntry>,
    pub active_volume_id: usize,
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub z_exaggeration: f32,
    pub show_bbox: bool,
    pub smooth_interp: bool,
    pub primary_attrib: AttributeKind,
    pub overlay_attrib: AttributeKind,
    pub overlay_enabled: bool,
    pub primary_mapper: ColorMapper,
    pub overlay_mapper: ColorMapper,
    pub vol_render: SavedVolumeRenderParams,
    #[serde(default)]
    pub extra_slices: Vec<SavedExtraSlice>,
    pub rgb_config: SavedRgbConfig,
    pub tracker_cfg: TrackerConfig,
    pub dip_guided_tracking: bool,
    #[serde(default)]
    pub random_waypoints: Vec<[f32; 2]>,
    pub flattener_params: FlattenerParams,
    #[serde(default)]
    pub flattener_metrics: Option<FlattenerMetrics>,
    pub flatten_display_mode: FlattenDisplayMode,
    pub active_horizon: usize,
    pub active_fault: usize,
    pub active_pointset: usize,
    #[serde(default)]
    pub active_polygon: usize,
    pub active_well: usize,
    pub xplot_x_curve: String,
    pub xplot_y_curve: String,
    pub log_fixed_scale: bool,
    pub log_wavelet_hz: f32,
    pub wheeler_cmap: ColormapPreset,
    #[serde(default)]
    pub pinned_log_wells: Vec<usize>,
    #[serde(default)]
    pub pinned_log_tracks: Vec<String>,
}

/// Complete UI window, tab, split, camera, and pane layout persisted in `state/layout.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceLayoutState {
    pub camera_target: [f32; 3],
    pub camera_yaw: f32,
    pub camera_pitch: f32,
    pub camera_distance: f32,
    pub viz_tabs: Vec<VizWindow>,
    pub active_viz_tab: usize,
    #[serde(default)]
    pub secondary_viz_tab: Option<usize>,
    #[serde(default)]
    pub split_left_tab: Option<usize>,
    #[serde(default)]
    pub split_right_tab: Option<usize>,
    pub tile_split_mode: bool,
    pub split_ratio: f32,
    pub ribbon_tab: RibbonTab,
    pub ribbon_collapsed: bool,
    pub sidebar_open: bool,
    pub sidebar_width: f32,
    pub inspector_open: bool,
    pub inspector_width: f32,
    pub drawer_open: bool,
    pub drawer_height: f32,
    pub drawer_tab: DrawerTab,
    pub agent_chat_open: bool,
    pub agent_chat_width: f32,
    pub tree_open_surveys: bool,
    pub tree_open_surfaces: bool,
    pub tree_open_faults: bool,
    pub tree_open_points: bool,
    #[serde(default)]
    pub tree_open_polygons: bool,
    pub tree_open_wells: bool,
    pub tree_open_geobodies: bool,
    pub tree_open_hypotheses: bool,
    pub tree_filter_compatible: bool,
    #[serde(default)]
    pub expanded_wells: Vec<bool>,
    #[serde(default)]
    pub interp_grid: Option<InterpGridRegion>,
    #[serde(default)]
    pub show_interp_grid_box: bool,
}

/// Compact horizon metadata written to `interp/horizons.json`; dense `z_grid` lives in a binary `.f32` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedHorizonMeta {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    #[serde(default)]
    pub color_by_depth: bool,
    pub n_il: usize,
    pub n_xl: usize,
    pub seeds: Vec<SeedPoint>,
    pub z_grid_rel_path: String,
    #[serde(default)]
    pub surface_kind: seis_interp::SurfaceKind,
    #[serde(default)]
    pub age_rank: Option<i32>,
    #[serde(default)]
    pub pick_count: Option<usize>,
}

/// Compact geobody metadata written to `interp/geobodies.json`; RLE voxels live in binary `interp/geobodies/*.rle`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedGeobodyMeta {
    pub id: usize,
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    pub voxels_rle_rel_path: String,
    pub bbox_min: [usize; 3],
    pub bbox_max: [usize; 3],
    pub centroid_grid: [f32; 3],
    pub peak_value: f32,
    pub mean_value: f32,
    pub snr: f32,
    pub gross_rock_volume_m3: f64,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedChatToolCall {
    pub call_id: String,
    pub name: String,
    #[serde(default)]
    pub kind: Option<String>,
    pub source: String,
    pub arguments_preview: String,
    #[serde(default)]
    pub ok: Option<bool>,
    pub summary: String,
    pub output_pretty: String,
    #[serde(default)]
    pub focus_grid: Option<[usize; 3]>,
    #[serde(default)]
    pub locations: Vec<seis_agent::chat::ToolLocation>,
    #[serde(default)]
    pub diffs: Vec<seis_agent::chat::ToolDiffBlock>,
    #[serde(default)]
    pub terminal: Option<seis_agent::chat::ToolTerminalOutput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum SavedChatMessage {
    User {
        text: String,
        #[serde(default)]
        images: Vec<seis_agent::chat::ChatImage>,
    },
    Assistant {
        backend: String,
        text: String,
        #[serde(default)]
        thinking: String,
        #[serde(default)]
        plan: Vec<seis_agent::chat::PlanItem>,
        #[serde(default)]
        tool_calls: Vec<SavedChatToolCall>,
        #[serde(default)]
        images: Vec<seis_agent::chat::ChatImage>,
        #[serde(default)]
        error: Option<String>,
        #[serde(default)]
        turn_id: Option<u64>,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SavedChatHistory {
    pub saved_unix: u64,
    pub messages: Vec<SavedChatMessage>,
}

/// Lightweight periodic crash-recovery snapshot (`state/autosave.json`, never rewrites `.sbrk`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutosaveSnapshot {
    pub saved_unix: u64,
    pub layout: WorkspaceLayoutState,
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    #[serde(default)]
    pub polygons: Vec<Polygon3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    #[serde(default)]
    pub structures: Vec<GeologicalStructure>,
    #[serde(default)]
    pub synthesis: GeologicalSynthesis,
}

/// Minimum horizon cell count (64K cells = 256 KB) before a hidden horizon is lazy-loaded / paged to disk.
pub const HORIZON_LAZY_PAGE_MIN_CELLS: usize = 65_536;

/// Save horizons with binary little-endian `.f32` grids inside `interp/horizons/`.
pub fn save_horizons_binary(ws: &ProjectWorkspace, horizons: &[Horizon3D]) -> Result<(), String> {
    let mut metas = Vec::with_capacity(horizons.len());
    for (idx, h) in horizons.iter().enumerate() {
        let rel = format!("interp/horizons/h_{idx:03}_{}.f32", sanitize_slug(&h.name));
        let abs = ws.resolve_rel_path(&rel)?;
        if h.is_paged_out() {
            if let Some(ref backing) = h.backing_z_path
                && backing != &abs
                && backing.is_file()
            {
                let bytes = fs::read(backing).map_err(|e| e.to_string())?;
                seis_io::write_bytes_atomic(&abs, &bytes).map_err(|e| e.to_string())?;
            }
        } else {
            write_f32_slice_atomic(&abs, &h.z_grid).map_err(|e| e.to_string())?;
        }
        metas.push(SavedHorizonMeta {
            name: h.name.clone(),
            color: h.color,
            visible: h.visible,
            color_by_depth: h.color_by_depth,
            n_il: h.n_il,
            n_xl: h.n_xl,
            seeds: h.seeds.clone(),
            z_grid_rel_path: rel,
            surface_kind: h.surface_kind,
            age_rank: h.age_rank,
            pick_count: Some(h.pick_count()),
        });
    }
    write_json_atomic(&ws.interp_dir().join("horizons.json"), &metas).map_err(|e| e.to_string())
}

/// Load horizons and their binary `.f32` grids from `interp/horizons.json`.
/// Large hidden horizons (`!visible` and `>= HORIZON_LAZY_PAGE_MIN_CELLS`) stay paged on disk
/// until toggled visible or needed by an operator, cutting startup RAM dramatically.
pub fn load_horizons_binary(ws: &ProjectWorkspace) -> Result<Vec<Horizon3D>, String> {
    let meta_path = ws.interp_dir().join("horizons.json");
    if !meta_path.is_file() {
        return Ok(Vec::new());
    }
    let txt = fs::read_to_string(&meta_path).map_err(|e| e.to_string())?;
    let metas: Vec<SavedHorizonMeta> = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(metas.len());
    for (idx, m) in metas.into_iter().enumerate() {
        let abs = ws.resolve_rel_path(&m.z_grid_rel_path)?;
        let expected = m.n_il.saturating_mul(m.n_xl);
        let lazy_page = !m.visible
            && idx > 0
            && expected >= HORIZON_LAZY_PAGE_MIN_CELLS
            && abs.is_file();
        let (z_grid, cached_pick_count) = if lazy_page {
            (seis_core::CowVec::new(), m.pick_count)
        } else {
            let mut z = read_f32_vec(&abs).unwrap_or_else(|_| vec![f32::NAN; expected]);
            if z.len() != expected {
                z.resize(expected, f32::NAN);
            }
            (z.into(), None)
        };
        out.push(Horizon3D {
            name: m.name,
            color: m.color,
            visible: m.visible,
            color_by_depth: m.color_by_depth,
            color_mode: if m.color_by_depth {
                seis_interp::HorizonColorMode::DepthSpectrum
            } else {
                seis_interp::HorizonColorMode::SolidColor
            },
            draped_attr: seis_core::CowVec::new(),
            n_il: m.n_il,
            n_xl: m.n_xl,
            z_grid,
            seeds: m.seeds,
            surface_kind: m.surface_kind,
            age_rank: m.age_rank,
            confidence_grid: seis_core::CowVec::new(),
            provenance_grid: seis_core::CowVec::new(),
            termination_grid: seis_core::CowVec::new(),
            termination_labels: Vec::new(),
            termination_ref_ids: seis_core::CowVec::new(),
            backing_z_path: abs.is_file().then_some(abs),
            cached_pick_count,
            prev_z_grid: None,
        });
    }
    Ok(out)
}

/// Save geobodies with compact binary RLE voxel files inside `interp/geobodies/*.rle`.
pub fn save_geobodies_binary(ws: &ProjectWorkspace, geobodies: &[Geobody3D]) -> Result<(), String> {
    let mut metas = Vec::with_capacity(geobodies.len());
    for (idx, gb) in geobodies.iter().enumerate() {
        let rel = format!("interp/geobodies/gb_{idx:03}_{}.rle", sanitize_slug(&gb.name));
        let abs = ws.resolve_rel_path(&rel)?;
        let bytes = gb.voxels.to_le_bytes();
        seis_io::write_bytes_atomic(&abs, &bytes).map_err(|e| e.to_string())?;
        metas.push(SavedGeobodyMeta {
            id: gb.id,
            name: gb.name.clone(),
            color: gb.color,
            visible: gb.visible,
            voxels_rle_rel_path: rel,
            bbox_min: gb.bbox_min,
            bbox_max: gb.bbox_max,
            centroid_grid: gb.centroid_grid,
            peak_value: gb.peak_value,
            mean_value: gb.mean_value,
            snr: gb.snr,
            gross_rock_volume_m3: gb.gross_rock_volume_m3,
            provenance: gb.provenance.clone(),
        });
    }
    write_json_atomic(&ws.interp_dir().join("geobodies.json"), &metas).map_err(|e| e.to_string())
}

/// Load geobodies from `interp/geobodies.json` (binary `.rle` v2 format with automatic fallback to legacy JSON).
pub fn load_geobodies_binary(ws: &ProjectWorkspace) -> Vec<Geobody3D> {
    let path = ws.interp_dir().join("geobodies.json");
    let Ok(txt) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    if let Ok(metas) = serde_json::from_str::<Vec<SavedGeobodyMeta>>(&txt) {
        return metas
            .into_iter()
            .map(|m| {
                let voxels = ws
                    .resolve_rel_path(&m.voxels_rle_rel_path)
                    .ok()
                    .and_then(|abs| fs::read(abs).ok())
                    .and_then(|bytes| seis_core::VoxelRuns::from_le_bytes(&bytes).ok())
                    .unwrap_or_default();
                Geobody3D {
                    id: m.id,
                    name: m.name,
                    color: m.color,
                    visible: m.visible,
                    voxels,
                    bbox_min: m.bbox_min,
                    bbox_max: m.bbox_max,
                    centroid_grid: m.centroid_grid,
                    peak_value: m.peak_value,
                    mean_value: m.mean_value,
                    snr: m.snr,
                    gross_rock_volume_m3: m.gross_rock_volume_m3,
                    provenance: m.provenance,
                }
            })
            .collect();
    }
    serde_json::from_str::<Vec<Geobody3D>>(&txt).unwrap_or_default()
}

pub fn save_geology_memory(
    ws: &ProjectWorkspace,
    memory: &seis_agent::ProjectGeologicalMemory,
) -> Result<(), String> {
    write_json_atomic(&ws.geology_memory_path(), memory).map_err(|e| e.to_string())
}

pub fn load_geology_memory(ws: &ProjectWorkspace) -> seis_agent::ProjectGeologicalMemory {
    read_json_or_default(&ws.geology_memory_path())
}

pub fn save_chat_history(ws: &ProjectWorkspace, messages: &[UiChatMessage]) -> Result<(), String> {
    let saved_msgs: Vec<SavedChatMessage> = messages
        .iter()
        .map(|m| match m {
            UiChatMessage::User { text, images } => SavedChatMessage::User {
                text: text.clone(),
                images: images.iter().map(|i| i.raw.clone()).collect(),
            },
            UiChatMessage::Assistant {
                backend,
                text,
                thinking,
                plan,
                tool_calls,
                images,
                error,
                turn_id,
                ..
            } => SavedChatMessage::Assistant {
                backend: backend.clone(),
                text: text.clone(),
                thinking: thinking.clone(),
                plan: plan.clone(),
                tool_calls: tool_calls
                    .iter()
                    .map(|tc| SavedChatToolCall {
                        call_id: tc.call_id.clone(),
                        name: tc.name.clone(),
                        kind: tc.kind.clone(),
                        source: tc.source.clone(),
                        arguments_preview: tc.arguments_preview.clone(),
                        ok: tc.ok,
                        summary: tc.summary.clone(),
                        output_pretty: tc.output_pretty.clone(),
                        focus_grid: tc.focus_grid,
                        locations: tc.locations.clone(),
                        diffs: tc.diffs.clone(),
                        terminal: tc.terminal.clone(),
                    })
                    .collect(),
                images: images.iter().map(|i| i.raw.clone()).collect(),
                error: error.clone(),
                turn_id: *turn_id,
            },
        })
        .collect();
    let payload = SavedChatHistory {
        saved_unix: unix_now(),
        messages: saved_msgs,
    };
    write_json_atomic(&ws.chat_history_path(), &payload).map_err(|e| e.to_string())
}

pub fn load_chat_history(ws: &ProjectWorkspace) -> Vec<UiChatMessage> {
    let path = ws.chat_history_path();
    let Ok(txt) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(payload) = serde_json::from_str::<SavedChatHistory>(&txt) else {
        return Vec::new();
    };
    payload
        .messages
        .into_iter()
        .map(|m| match m {
            SavedChatMessage::User { text, images } => UiChatMessage::User {
                text,
                images: images
                    .into_iter()
                    .map(UiChatImage::from_chat_image)
                    .collect(),
            },
            SavedChatMessage::Assistant {
                backend,
                text,
                thinking,
                plan,
                tool_calls,
                images,
                error,
                turn_id,
            } => UiChatMessage::Assistant {
                backend,
                text,
                thinking,
                show_thinking: false,
                show_tool_calls: false,
                plan,
                tool_calls: tool_calls
                    .into_iter()
                    .map(|tc| UiToolCall {
                        call_id: tc.call_id,
                        name: tc.name,
                        kind: tc.kind,
                        source: tc.source,
                        arguments_preview: tc.arguments_preview,
                        ok: tc.ok,
                        summary: tc.summary,
                        output_pretty: tc.output_pretty,
                        expanded: false,
                        show_raw_json: false,
                        focus_grid: tc.focus_grid,
                        locations: tc.locations,
                        diffs: tc.diffs,
                        terminal: tc.terminal,
                    })
                    .collect(),
                images: images
                    .into_iter()
                    .map(UiChatImage::from_chat_image)
                    .collect(),
                error,
                turn_id,
            },
        })
        .collect()
}

pub fn save_provenance_jsonl(
    ws: &ProjectWorkspace,
    entries: &[seis_agent::ProvenanceEntry],
) -> Result<(), String> {
    let mut out = String::new();
    for entry in entries {
        if let Ok(line) = serde_json::to_string(entry) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    seis_io::write_bytes_atomic(&ws.provenance_path(), out.as_bytes()).map_err(|e| e.to_string())
}

pub fn load_provenance_jsonl(ws: &ProjectWorkspace) -> Vec<seis_agent::ProvenanceEntry> {
    let Ok(txt) = fs::read_to_string(ws.provenance_path()) else {
        return Vec::new();
    };
    txt.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<seis_agent::ProvenanceEntry>(l).ok())
        .collect()
}

impl SeisWorkstation {
    /// Register a newly computed `InMemoryVolume`, automatically spilling it to `<project>/volumes/*.sbrk`
    /// (`BrickedVolume` mmap) if the cube size or total derived RAM exceeds the project's auto-spill budget.
    #[allow(dead_code)]
    pub fn register_or_spill_volume(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        ram_storage_label: impl Into<String>,
        provenance: impl Into<String>,
        mem_vol: InMemoryVolume,
    ) -> VolumeId {
        let name_str = name.into();
        let ram_label = ram_storage_label.into();
        let prov_str = provenance.into();
        let s = mem_vol.survey();
        let cube_bytes = (s.n_il() as u64)
            .saturating_mul(s.n_xl() as u64)
            .saturating_mul(s.n_z() as u64)
            .saturating_mul(4);

        if self
            .project
            .should_auto_spill(cube_bytes, self.volumes.derived_ram_bytes())
        {
            let next_id = self
                .volumes
                .entries()
                .iter()
                .find(|e| e.meta.role == role && e.meta.name == name_str)
                .map(|e| e.meta.id.0)
                .unwrap_or_else(|| self.volumes.next_volume_id());
            let rel_path = self.project.allocate_volume_rel_path(next_id, &name_str);
            if let Ok(abs_path) = self.project.resolve_rel_path(&rel_path)
                && let Ok(bricked) =
                    BrickedVolume::write_from_store_atomic(&abs_path, &mem_vol, DEFAULT_BRICK_DIM)
            {
                let old_rel = self
                    .volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.role == role && e.meta.name == name_str)
                    .and_then(|e| e.meta.backing.project_rel_path().map(str::to_string));
                let lbl = bricked.storage_badge_label();
                let id = self.volumes.upsert_with_backing(
                    name_str,
                    role,
                    lbl,
                    prov_str,
                    VolumeBacking::ProjectBricked { rel_path },
                    Arc::new(bricked),
                );
                if let Some(old_r) = old_rel
                    && let Ok(old_abs) = self.project.resolve_rel_path(&old_r)
                {
                    self.project.schedule_gc(old_abs);
                }
                return id;
            }
        }

        self.volumes.upsert_with_backing(
            name_str,
            role,
            ram_label,
            prov_str,
            VolumeBacking::Memory,
            Arc::new(mem_vol),
        )
    }

    /// Move a RAM-backed volume onto `<project>/volumes/*.sbrk` and mount it via `Mmap`, freeing RAM immediately.
    pub fn move_volume_to_disk(&mut self, id: VolumeId) -> Result<String, String> {
        let Some(entry) = self.volumes.get(id).cloned() else {
            return Err(format!("Volume #{:?} not found", id));
        };
        if matches!(entry.meta.backing, VolumeBacking::ProjectBricked { .. }) {
            return Ok(format!("'{}' is already stored in project disk (.sbrk)", entry.meta.name));
        }
        let rel_path = self.project.allocate_volume_rel_path(id.0, &entry.meta.name);
        let abs_path = self.project.resolve_rel_path(&rel_path)?;
        let bricked =
            BrickedVolume::write_from_store_atomic(&abs_path, entry.store.as_ref(), DEFAULT_BRICK_DIM)
                .map_err(|e| format!("Failed writing .sbrk: {e}"))?;
        let label = bricked.storage_badge_label();
        let arc_store: Arc<dyn VolumeStore> = Arc::new(bricked);
        self.volumes.replace_store_with_backing(
            id,
            label.clone(),
            VolumeBacking::ProjectBricked {
                rel_path: rel_path.clone(),
            },
            arc_store.clone(),
        );
        if self.volumes.active_id() == id {
            self.volume = Box::new(SharedVolume(arc_store));
            self.storage_label = label;
            self.engine.invalidate();
            self.trace_fft_cache = None;
        }
        self.has_unsaved_changes = true;
        Ok(format!(
            "Moved '{}' to project disk ({rel_path})",
            entry.meta.name
        ))
    }

    /// Pin a disk-backed `.sbrk` volume into RAM (`InMemoryVolume`) for maximum random-access speed.
    pub fn pin_volume_in_ram(&mut self, id: VolumeId) -> Result<String, String> {
        let Some(entry) = self.volumes.get(id).cloned() else {
            return Err(format!("Volume #{:?} not found", id));
        };
        if matches!(entry.meta.backing, VolumeBacking::Memory) {
            return Ok(format!("'{}' is already in RAM", entry.meta.name));
        }
        const MAX_PIN_RAM_BYTES: u64 = 1024 * 1024 * 1024; // 1 GiB safety cap
        if entry.cube_bytes() > MAX_PIN_RAM_BYTES {
            return Err(format!(
                "'{}' is {} — too large to pin safely in RAM (limit 1 GiB); keeping disk-backed .sbrk streaming",
                entry.meta.name,
                format_bytes(entry.cube_bytes())
            ));
        }
        let s = entry.store.survey().clone();
        let brick = entry.store.read_brick(s.full_sampling());
        let mem = Arc::new(InMemoryVolume::new(s, brick));
        self.volumes.replace_store_with_backing(
            id,
            "RAM Cube",
            VolumeBacking::Memory,
            mem.clone(),
        );
        if self.volumes.active_id() == id {
            self.volume = Box::new(SharedVolume(mem));
            self.storage_label = "RAM Cube".into();
            self.engine.invalidate();
            self.trace_fft_cache = None;
        }
        Ok(format!(
            "Pinned '{}' into RAM ({})",
            entry.meta.name,
            format_bytes(entry.cube_bytes())
        ))
    }

    /// Import a SEG-Y file asynchronously on a background worker thread, streaming it out-of-core
    /// into `<project>/volumes/*.sbrk` with live footer progress bar and Cancel support so the UI
    /// stays completely responsive during multi-GB imports.
    pub fn import_segy_auto_bricked_async(
        &mut self,
        path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.project_selected || self.project.is_unassigned() {
            self.push_toast(
                ToastLevel::Error,
                "Select or create a .seistect project before importing SEG-Y",
            );
            return;
        }
        let vol_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("SEG-Y Volume")
            .to_string();
        let rel_path = self.project.allocate_volume_rel_path(0, &vol_name);
        let abs_path = match self.project.resolve_rel_path(&rel_path) {
            Ok(p) => p,
            Err(e) => {
                self.push_toast(ToastLevel::Error, format!("SEG-Y load failed: {e}"));
                return;
            }
        };

        let (job_id, cancel) = self.begin_bg_job(
            format!("Importing SEG-Y {vol_name}"),
            window,
            cx,
        );
        let progress = self.active_job_progress(job_id);
        let mapping = self.segy_mapping;
        let cancel_bg = cancel.clone();
        let (tx, rx) =
            async_channel::bounded::<(Result<SegyBrickedImportResult, SegyError>, f32)>(1);

        std::thread::spawn(move || {
            let t0 = Instant::now();
            let res = import_segy_to_bricked_with_progress(
                &path,
                &abs_path,
                mapping,
                DEFAULT_BRICK_DIM,
                Some(cancel_bg.as_ref()),
                progress.as_deref(),
            );
            let _ = tx.send_blocking((res, t0.elapsed().as_secs_f32()));
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok((res, elapsed_s)) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) || matches!(res, Err(SegyError::Cancelled)) {
                        this.push_toast(
                            ToastLevel::Warning,
                            format!("SEG-Y import cancelled: {vol_name}"),
                        );
                        cx.notify();
                        return;
                    }
                    match res {
                        Ok(res) => {
                            let s = res.volume.survey().clone();
                            let mapping_note = if res.effective_mapping != mapping {
                                format!(
                                    " [auto IL={}, XL={}]",
                                    res.effective_mapping.inline_byte,
                                    res.effective_mapping.crossline_byte
                                )
                            } else {
                                String::new()
                            };
                            let dims_msg = format!(
                                "{} ({}×{}×{}, {} traces){mapping_note}",
                                s.name,
                                s.n_il(),
                                s.n_xl(),
                                s.n_z(),
                                res.trace_count
                            );
                            let label = res.volume.storage_badge_label();
                            let msg = format!(
                                "Imported & bricked SEG-Y {dims_msg} ({label}) in {elapsed_s:.1}s -> {rel_path}"
                            );
                            this.load_volume_with_backing(
                                Box::new(res.volume),
                                label,
                                VolumeBacking::ProjectBricked { rel_path },
                                res.textual_header,
                                msg.clone(),
                            );
                            if !this.project.is_scratch() {
                                let _ = this.save_project_to_workspace();
                            } else {
                                this.has_unsaved_changes = true;
                            }
                            this.push_toast(ToastLevel::Success, msg);
                        }
                        Err(e) => {
                            this.push_toast(
                                ToastLevel::Error,
                                format!("SEG-Y load failed: {e}"),
                            );
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Synchronous helper retained for direct/non-UI callers.
    #[allow(dead_code)]
    pub fn import_segy_auto_bricked(&mut self, path: &Path) -> Result<String, String> {
        let vol_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("SEG-Y Volume")
            .to_string();
        let rel_path = self.project.allocate_volume_rel_path(0, &vol_name);
        let abs_path = self.project.resolve_rel_path(&rel_path)?;

        let res = import_segy_to_bricked(path, &abs_path, self.segy_mapping, DEFAULT_BRICK_DIM)
            .map_err(|e| e.to_string())?;
        let s = res.volume.survey().clone();
        let mapping_note = if res.effective_mapping != self.segy_mapping {
            format!(
                " [auto IL={}, XL={}]",
                res.effective_mapping.inline_byte, res.effective_mapping.crossline_byte
            )
        } else {
            String::new()
        };
        let dims_msg = format!(
            "{} ({}×{}×{}, {} traces){mapping_note}",
            s.name,
            s.n_il(),
            s.n_xl(),
            s.n_z(),
            res.trace_count
        );
        let label = res.volume.storage_badge_label();
        let msg = format!("Imported & bricked SEG-Y {dims_msg} ({label}) -> {rel_path}");
        self.load_volume_with_backing(
            Box::new(res.volume),
            label,
            VolumeBacking::ProjectBricked { rel_path },
            res.textual_header,
            msg.clone(),
        );
        self.has_unsaved_changes = true;
        Ok(msg)
    }

    /// Flush all RAM-backed volumes in `self.volumes` to `<project>/volumes/*.sbrk` so every volume
    /// is persistently saved on disk before writing `project.json`.
    fn flush_memory_volumes_to_project(&mut self) -> Result<usize, String> {
        let mem_ids: Vec<VolumeId> = self
            .volumes
            .entries()
            .iter()
            .filter(|e| matches!(e.meta.backing, VolumeBacking::Memory))
            .map(|e| e.meta.id)
            .collect();
        let mut flushed = 0usize;
        for id in mem_ids {
            self.move_volume_to_disk(id)?;
            flushed += 1;
        }
        Ok(flushed)
    }

    pub fn build_layout_state(&self) -> WorkspaceLayoutState {
        WorkspaceLayoutState {
            camera_target: self.camera.target.to_array(),
            camera_yaw: self.camera.yaw,
            camera_pitch: self.camera.pitch,
            camera_distance: self.camera.distance,
            viz_tabs: self.viz_tabs.clone(),
            active_viz_tab: self.active_viz_tab,
            secondary_viz_tab: self.secondary_viz_tab,
            split_left_tab: self.split_left_tab,
            split_right_tab: self.split_right_tab,
            tile_split_mode: self.tile_split_mode,
            split_ratio: self.split_ratio,
            ribbon_tab: self.ribbon_tab,
            ribbon_collapsed: self.ribbon_collapsed,
            sidebar_open: self.sidebar_open,
            sidebar_width: self.sidebar_width,
            inspector_open: self.inspector_open,
            inspector_width: self.inspector_width,
            drawer_open: self.drawer_open,
            drawer_height: self.drawer_height,
            drawer_tab: self.drawer_tab,
            agent_chat_open: self.agent_chat.open,
            agent_chat_width: self.agent_chat.width,
            tree_open_surveys: self.tree_open_surveys,
            tree_open_surfaces: self.tree_open_surfaces,
            tree_open_faults: self.tree_open_faults,
            tree_open_points: self.tree_open_points,
            tree_open_polygons: self.tree_open_polygons,
            tree_open_wells: self.tree_open_wells,
            tree_open_geobodies: self.tree_open_geobodies,
            tree_open_hypotheses: self.tree_open_hypotheses,
            tree_filter_compatible: self.tree_filter_compatible,
            expanded_wells: self.expanded_wells.clone(),
            interp_grid: Some(self.interp_grid),
            show_interp_grid_box: self.show_interp_grid_box,
        }
    }

    pub fn build_project_manifest(&self) -> ProjectManifest {
        let now = unix_now();
        let volumes: Vec<SavedVolumeEntry> = if self.has_loaded_volume {
            self.volumes
                .entries()
                .iter()
                .map(|e| SavedVolumeEntry {
                    id: e.meta.id.0,
                    name: e.meta.name.clone(),
                    role: e.meta.role,
                    storage_label: e.meta.storage_label.clone(),
                    provenance: e.meta.provenance.clone(),
                    backing: e.meta.backing.clone(),
                })
                .collect()
        } else {
            Vec::new()
        };
        let extra_slices: Vec<SavedExtraSlice> = self
            .extra_slices
            .iter()
            .map(|sl| SavedExtraSlice {
                id: sl.id,
                name: sl.name.clone(),
                axis: sl.axis,
                index: sl.index,
                source: sl.source.clone(),
                mapper: sl.mapper.clone(),
                visible: sl.visible,
                border_color: sl.border_color,
            })
            .collect();

        ProjectManifest {
            version: PROJECT_MANIFEST_VERSION,
            name: self.project.name().to_string(),
            created_unix: self.project_created_unix.unwrap_or(now),
            modified_unix: now,
            survey: self.volume.survey().clone(),
            header_text: self.header_text.clone(),
            volumes,
            active_volume_id: self.volumes.active_id().0,
            il_idx: self.il_idx,
            xl_idx: self.xl_idx,
            z_idx: self.z_idx,
            z_exaggeration: self.z_exaggeration,
            show_bbox: self.show_bbox,
            smooth_interp: self.smooth_interp,
            primary_attrib: self.primary_attrib.clone(),
            overlay_attrib: self.overlay_attrib.clone(),
            overlay_enabled: self.overlay_enabled,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            vol_render: SavedVolumeRenderParams {
                enabled: self.vol_render.enabled,
                deadband: self.vol_render.deadband,
                density: self.vol_render.density,
                steps: self.vol_render.steps,
                crop_il: self.vol_render.crop_il,
                crop_xl: self.vol_render.crop_xl,
                crop_z: self.vol_render.crop_z,
                opacity_mode: self.vol_render.opacity_mode,
                gradient_weight: self.vol_render.gradient_weight,
                shadow_strength: self.vol_render.shadow_strength,
                tricubic: self.vol_render.tricubic,
                empty_space_skipping: self.vol_render.empty_space_skipping,
            },
            extra_slices,
            rgb_config: SavedRgbConfig::from_dialog(&self.rgb_dialog),
            tracker_cfg: self.tracker_cfg.clone(),
            dip_guided_tracking: self.dip_guided_tracking,
            random_waypoints: self.random_waypoints.clone(),
            flattener_params: self.flattener_params.clone(),
            flattener_metrics: self
                .flattener_artifacts
                .as_ref()
                .map(|a| a.metrics.clone()),
            flatten_display_mode: self.flatten_display_mode,
            active_horizon: self.active_horizon,
            active_fault: self.active_fault,
            active_pointset: self.active_pointset,
            active_polygon: self.active_polygon,
            active_well: self.active_well,
            xplot_x_curve: self.xplot_x_curve.clone(),
            xplot_y_curve: self.xplot_y_curve.clone(),
            log_fixed_scale: self.log_fixed_scale,
            log_wavelet_hz: self.log_wavelet_hz,
            wheeler_cmap: self.wheeler_cmap,
            pinned_log_wells: self.pinned_log_wells.clone(),
            pinned_log_tracks: self.pinned_log_tracks.clone(),
        }
    }

    /// Save the entire project (volumes as `.sbrk`, binary horizons, interp JSON, full window layout,
    /// Agent Chat history, and provenance) into the active `self.project` working directory.
    pub fn save_project_to_workspace(&mut self) -> Result<String, String> {
        if self.project.is_unassigned() {
            return Err("No project selected".to_string());
        }
        self.sync_runtime_into_active_tab();
        self.project.ensure_dirs().map_err(|e| e.to_string())?;

        // 1. Ensure every RAM-backed volume is persisted as an immutable `.sbrk` inside `volumes/`
        let flushed = if self.has_loaded_volume {
            self.flush_memory_volumes_to_project()?
        } else {
            0
        };

        // 2. Write binary horizons + interpretation JSON files
        save_horizons_binary(&self.project, &self.horizons)?;
        write_json_atomic(&self.project.interp_dir().join("faults.json"), &self.faults)
            .map_err(|e| e.to_string())?;
        write_json_atomic(
            &self.project.interp_dir().join("pointsets.json"),
            &self.point_sets,
        )
        .map_err(|e| e.to_string())?;
        write_json_atomic(
            &self.project.interp_dir().join("polygons.json"),
            &self.polygons,
        )
        .map_err(|e| e.to_string())?;
        write_json_atomic(&self.project.interp_dir().join("wells.json"), &self.wells)
            .map_err(|e| e.to_string())?;
        save_geobodies_binary(&self.project, &self.geobodies)?;
        write_json_atomic(
            &self.project.interp_dir().join("hypotheses.json"),
            &self.hypotheses,
        )
        .map_err(|e| e.to_string())?;
        write_json_atomic(
            &self.project.interp_dir().join("structures.json"),
            &self.structures,
        )
        .map_err(|e| e.to_string())?;
        write_json_atomic(
            &self.project.interp_dir().join("synthesis.json"),
            &self.synthesis,
        )
        .map_err(|e| e.to_string())?;
        if let Some(ref story) = self.synthesis.story {
            write_json_atomic(&self.project.interp_dir().join("story.json"), story)
                .map_err(|e| e.to_string())?;
        }

        // 3. Write Agent Chat history + geological memory + provenance log + scenarios + Mojo kernel library
        save_chat_history(&self.project, &self.agent_chat.messages)?;
        save_geology_memory(&self.project, &self.geology_memory)?;
        save_provenance_jsonl(&self.project, &self.agent_provenance)?;
        if !self.scenarios.is_default_single_branch() {
            let live_snap = self.snapshot_workspace();
            self.scenarios.sync_active(&live_snap);
            write_json_atomic(
                &self.project.interp_dir().join("scenarios.json"),
                &self.scenarios,
            )
            .map_err(|e| e.to_string())?;
        }
        if !self.saved_mojo_kernels.is_empty() {
            seis_agent::save_project_mojo_kernels(
                &self.project.kernels_dir(),
                &self.saved_mojo_kernels,
            )?;
        }

        // 4. Write UI/window layout + project manifest atomically
        let layout = self.build_layout_state();
        write_json_atomic(&self.project.layout_path(), &layout).map_err(|e| e.to_string())?;

        let manifest = self.build_project_manifest();
        self.project_created_unix = Some(manifest.created_unix);
        write_json_atomic(&self.project.manifest_path(), &manifest).map_err(|e| e.to_string())?;

        // 5. Clear stale autosave & sweep deferred GC
        let _ = fs::remove_file(self.project.autosave_path());
        self.project.sweep_gc();
        self.has_unsaved_changes = false;
        self.current_project_path = Some(self.project.root().to_path_buf());
        self.last_autosave_at = Some(std::time::Instant::now());

        if !self.project.is_scratch() {
            let (survey_name, survey_dims, volume_count) = if self.has_loaded_volume {
                let s = self.volume.survey();
                (
                    s.name.clone(),
                    [s.n_il(), s.n_xl(), s.n_z()],
                    self.volumes.len(),
                )
            } else {
                ("Empty Project".to_string(), [0, 0, 0], 0)
            };
            record_recent_project(RecentProjectEntry {
                name: self.project.name().to_string(),
                path: self.project.root().to_path_buf(),
                survey_name,
                survey_dims,
                volume_count,
                last_opened_unix: unix_now(),
            });
            self.recent_projects = load_recent_projects();
        }

        let extra = if flushed > 0 {
            format!(" (saved {flushed} RAM volume(s) to .sbrk)")
        } else {
            String::new()
        };
        Ok(format!(
            "Saved project '{}' -> {}{extra}",
            self.project.name(),
            self.project.root().display()
        ))
    }

    /// Save (or promote scratch session) to a new `.seistect` directory, safely re-opening all
    /// `ProjectBricked` `Mmap` handles at the new directory before releasing the old scratch folder.
    pub fn save_project_as_dir(&mut self, dest_dir: PathBuf) -> Result<String, String> {
        let dest_root = self
            .project
            .copy_assets_to(&dest_dir)
            .map_err(|e| format!("Failed preparing project folder: {e}"))?;

        // Re-open all ProjectBricked handles against `dest_root` so old scratch files can be removed on Windows
        let proj_vols: Vec<(VolumeId, String)> = self
            .volumes
            .entries()
            .iter()
            .filter_map(|e| {
                e.meta
                    .backing
                    .project_rel_path()
                    .map(|rel| (e.meta.id, rel.to_string()))
            })
            .collect();
        for (vid, rel) in proj_vols {
            let new_abs = dest_root.join(&rel);
            if new_abs.is_file()
                && let Ok(bv) = BrickedVolume::open(&new_abs)
            {
                let label = bv.storage_badge_label();
                let arc: Arc<dyn VolumeStore> = Arc::new(bv);
                self.volumes.replace_store_with_backing(
                    vid,
                    label,
                    VolumeBacking::ProjectBricked { rel_path: rel },
                    arc.clone(),
                );
                if self.volumes.active_id() == vid {
                    self.volume = Box::new(SharedVolume(arc));
                }
            }
        }

        self.project
            .switch_root(dest_root, None)
            .map_err(|e| format!("Failed switching project root: {e}"))?;
        self.save_project_to_workspace()
    }

    /// Open a `.seistect` project directory (or its `project.json`) and restore volumes,
    /// interpretation, all windows/tabs/splits/cameras, and Agent Chat history.
    pub fn open_project_from_dir(&mut self, dir_or_manifest: &Path) -> Result<String, String> {
        let (ws, lock_warn) = ProjectWorkspace::open(dir_or_manifest)?;
        let manifest_txt = fs::read_to_string(ws.manifest_path())
            .map_err(|e| format!("Failed reading project.json: {e}"))?;
        let manifest: ProjectManifest = serde_json::from_str(&manifest_txt)
            .map_err(|e| format!("Invalid project.json: {e}"))?;

        // 1. Mount all volumes from `volumes/*.sbrk` or linked external `.sbrk`
        let mut loaded_vols: Vec<(SavedVolumeEntry, Arc<dyn VolumeStore>)> = Vec::new();
        let mut missing_vols: Vec<String> = Vec::new();
        for ve in &manifest.volumes {
            let store_res: Result<Arc<dyn VolumeStore>, String> = match &ve.backing {
                VolumeBacking::ProjectBricked { rel_path } => ws
                    .resolve_rel_path(rel_path)
                    .and_then(|p| BrickedVolume::open(&p).map_err(|e| e.to_string()))
                    .map(|bv| Arc::new(bv) as Arc<dyn VolumeStore>),
                VolumeBacking::LinkedBricked { path } => BrickedVolume::open(path)
                    .map(|bv| Arc::new(bv) as Arc<dyn VolumeStore>)
                    .map_err(|e| e.to_string()),
                VolumeBacking::Memory => {
                    Err("Volume was saved without disk backing".to_string())
                }
            };
            match store_res {
                Ok(store) => loaded_vols.push((ve.clone(), store)),
                Err(err) => missing_vols.push(format!("{} ({err})", ve.name)),
            }
        }

        let is_blank_project = manifest.volumes.is_empty();
        if !is_blank_project && loaded_vols.is_empty() {
            return Err(format!(
                "Could not open any volume in project '{}': {}",
                manifest.name,
                missing_vols.join("; ")
            ));
        }

        let reg = if is_blank_project {
            let placeholder: Arc<dyn VolumeStore> =
                Arc::from(crate::state::make_placeholder_volume());
            VolumeRegistry::new_with_backing(
                "Empty Project",
                VolumeRole::SeismicRaw,
                "No Volume",
                "No seismic volume loaded",
                VolumeBacking::Memory,
                placeholder,
            )
        } else {
            let (first_meta, first_store) = loaded_vols.remove(0);
            let mut reg = VolumeRegistry::new_with_backing(
                first_meta.name,
                first_meta.role,
                first_meta.storage_label,
                first_meta.provenance,
                first_meta.backing,
                first_store,
            );
            // Preserve exact VolumeId if first entry wasn't 0
            if first_meta.id != 0 {
                let e0 = reg.entries()[0].clone();
                reg.insert_restored(
                    VolumeId(first_meta.id),
                    e0.meta.name,
                    e0.meta.role,
                    e0.meta.storage_label,
                    e0.meta.provenance,
                    e0.meta.backing,
                    e0.store,
                );
            }
            for (ve, store) in loaded_vols {
                reg.insert_restored(
                    VolumeId(ve.id),
                    ve.name,
                    ve.role,
                    ve.storage_label,
                    ve.provenance,
                    ve.backing,
                    store,
                );
            }
            let target_active = VolumeId(manifest.active_volume_id);
            if !reg.set_active(target_active) {
                let first_id = reg.entries()[0].meta.id;
                reg.set_active(first_id);
            }
            reg
        };

        // 2. Load binary horizons + interpretation JSON
        let horizons = load_horizons_binary(&ws)?;
        let faults: Vec<FaultSurface> = read_json_or_default(&ws.interp_dir().join("faults.json"));
        let point_sets: Vec<PointSet3D> =
            read_json_or_default(&ws.interp_dir().join("pointsets.json"));
        let polygons: Vec<Polygon3D> =
            read_json_or_default(&ws.interp_dir().join("polygons.json"));
        let wells: Vec<WellBore> = read_json_or_default(&ws.interp_dir().join("wells.json"));
        let geobodies: Vec<Geobody3D> = load_geobodies_binary(&ws);
        let hypotheses: Vec<GeologicalHypothesis> =
            read_json_or_default(&ws.interp_dir().join("hypotheses.json"));
        let structures: Vec<GeologicalStructure> =
            read_json_or_default(&ws.interp_dir().join("structures.json"));
        let synthesis: GeologicalSynthesis =
            read_json_or_default(&ws.interp_dir().join("synthesis.json"));

        // 3. Load layout state
        let layout: Option<WorkspaceLayoutState> = fs::read_to_string(ws.layout_path())
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok());

        // 4. Load Agent Chat history, durable geological memory, provenance, scenarios & Mojo kernels
        let chat_messages = load_chat_history(&ws);
        let geology_memory = load_geology_memory(&ws);
        let provenance = load_provenance_jsonl(&ws);
        let scenarios: seis_agent::ScenarioStore =
            read_json_or_default(&ws.interp_dir().join("scenarios.json"));
        let (saved_mojo_kernels, kernel_mount_logs) =
            seis_agent::load_and_mount_project_mojo_kernels(&ws.kernels_dir(), self.op_catalog.as_ref());
        for line in kernel_mount_logs {
            eprintln!("[project-kernels] {line}");
        }
        let has_autosave = ws.autosave_path().is_file();

        // 5. Swap live workstation state cleanly
        let active_entry = reg.active().clone();
        self.volumes = reg;
        self.volume = Box::new(SharedVolume(active_entry.store.clone()));
        self.storage_label = active_entry.meta.storage_label.clone();
        self.header_text = manifest.header_text;
        self.project_created_unix = Some(manifest.created_unix);
        self.engine.invalidate();
        self.trace_fft_cache = None;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.spectral_rgb_cache = None;
        self.well_section_cache_key = None;
        self.flattener_artifacts = None;
        self.flatten_original_backup = None;
        self.original_volume_backup = None;
        self.baked_kernel_label = None;
        self.tab_caches.clear();

        let s = self.volume.survey().clone();
        self.il_idx = manifest.il_idx.min(s.n_il().saturating_sub(1));
        self.xl_idx = manifest.xl_idx.min(s.n_xl().saturating_sub(1));
        self.z_idx = manifest.z_idx.min(s.n_z().saturating_sub(1));
        self.z_exaggeration = manifest.z_exaggeration.clamp(0.25, 3.0);
        self.show_bbox = manifest.show_bbox;
        self.smooth_interp = manifest.smooth_interp;
        self.primary_attrib = manifest.primary_attrib;
        self.overlay_attrib = manifest.overlay_attrib;
        self.overlay_enabled = manifest.overlay_enabled;
        self.primary_mapper = manifest.primary_mapper;
        self.overlay_mapper = manifest.overlay_mapper;
        self.vol_render.enabled = manifest.vol_render.enabled;
        self.vol_render.deadband = manifest.vol_render.deadband.clamp(0.0, 0.95);
        self.vol_render.density = manifest.vol_render.density.clamp(0.1, 10.0);
        self.vol_render.steps = manifest.vol_render.steps.clamp(64, 2048);
        self.vol_render.crop_il = manifest.vol_render.crop_il;
        self.vol_render.crop_xl = manifest.vol_render.crop_xl;
        self.vol_render.crop_z = manifest.vol_render.crop_z;
        self.vol_render.opacity_mode = manifest.vol_render.opacity_mode;
        self.vol_render.gradient_weight = manifest.vol_render.gradient_weight.clamp(0.0, 1.0);
        self.vol_render.shadow_strength = manifest.vol_render.shadow_strength.clamp(0.0, 1.0);
        self.vol_render.tricubic = manifest.vol_render.tricubic;
        self.vol_render.empty_space_skipping = manifest.vol_render.empty_space_skipping;
        self.vol_uploaded_crop = None;
        manifest.rgb_config.apply_to_dialog(&mut self.rgb_dialog);
        self.tracker_cfg = manifest.tracker_cfg;
        self.dip_guided_tracking = manifest.dip_guided_tracking;
        self.flattener_params = manifest.flattener_params;
        let active_role = self.volumes.active().meta.role;
        let active_vid = self.volumes.active_id();
        self.active_flattened_volume_id = if active_role == VolumeRole::Flattened {
            Some(active_vid)
        } else if active_role == VolumeRole::RelativeGeologicTime {
            self.volumes
                .paired_flattened_for(active_vid)
                .map(|e| e.meta.id)
        } else {
            self.volumes
                .get_latest_by_role(VolumeRole::Flattened)
                .map(|e| e.meta.id)
        };
        self.active_rgt_volume_id = if active_role == VolumeRole::RelativeGeologicTime {
            Some(active_vid)
        } else if let Some(fid) = self.active_flattened_volume_id {
            self.volumes.paired_rgt_for(fid).map(|e| e.meta.id)
        } else {
            self.volumes
                .get_latest_by_role(VolumeRole::RelativeGeologicTime)
                .map(|e| e.meta.id)
        };
        self.flatten_display_mode = match active_role {
            VolumeRole::Flattened => FlattenDisplayMode::Flattened,
            VolumeRole::RelativeGeologicTime => FlattenDisplayMode::Rgt,
            _ => manifest.flatten_display_mode,
        };
        self.xplot_x_curve = manifest.xplot_x_curve;
        self.xplot_y_curve = manifest.xplot_y_curve;
        self.log_fixed_scale = manifest.log_fixed_scale;
        self.log_wavelet_hz = manifest.log_wavelet_hz.clamp(8.0, 80.0);
        self.wheeler_cmap = manifest.wheeler_cmap;
        self.pinned_log_wells = manifest.pinned_log_wells;
        self.pinned_log_tracks = manifest.pinned_log_tracks;

        self.horizons = if is_blank_project {
            horizons
        } else if horizons.is_empty() {
            vec![Horizon3D::new(
                "Horizon-1",
                s.n_il(),
                s.n_xl(),
                [1.0, 0.78, 0.22, 0.96],
            )]
        } else {
            horizons
        };
        self.faults = if is_blank_project {
            faults
        } else if faults.is_empty() {
            vec![FaultSurface::new("Fault-1", [0.95, 0.28, 0.72, 0.85])]
        } else {
            faults
        };
        self.point_sets = if is_blank_project {
            point_sets
        } else if point_sets.is_empty() {
            vec![PointSet3D::new("Picked Points", [0.22, 0.95, 0.88, 1.0])]
        } else {
            point_sets
        };
        self.polygons = polygons;
        self.wells = wells;
        self.geobodies = geobodies;
        self.hypotheses = hypotheses;
        self.structures = structures;
        self.synthesis = synthesis;
        self.geology_memory = geology_memory;
        self.scenarios = scenarios;
        self.saved_mojo_kernels = saved_mojo_kernels;
        self.highlight.clear();
        self.highlight.show_labels = false;
        self.scene_3d_preset = crate::viz_tabs::Scene3dPreset::Clean;
        self.polygon_style_3d = seis_interp::PolygonStyle3D::SubtleTint;
        let vis_hor_cnt = self.horizons.iter().filter(|h| h.visible).count();
        self.horizon_opacity_3d = if vis_hor_cnt >= 3 { 0.58 } else { 1.0 };
        self.undo_stack.clear();
        self.active_horizon = manifest
            .active_horizon
            .min(self.horizons.len().saturating_sub(1));
        self.active_fault = manifest
            .active_fault
            .min(self.faults.len().saturating_sub(1));
        self.active_pointset = manifest
            .active_pointset
            .min(self.point_sets.len().saturating_sub(1));
        self.active_polygon = manifest
            .active_polygon
            .min(self.polygons.len().saturating_sub(1));
        self.active_well = manifest
            .active_well
            .min(self.wells.len().saturating_sub(1));

        // Restore extra slices by re-sampling their data from the restored volumes/geobodies
        self.extra_slices.clear();
        let mut max_esl_id = 0u64;
        for sl in manifest.extra_slices {
            max_esl_id = max_esl_id.max(sl.id);
            let data = self.compute_slice_data_for_source(&sl.source, sl.axis, sl.index);
            self.extra_slices.push(SceneSliceObject {
                id: sl.id,
                name: sl.name,
                axis: sl.axis,
                index: sl.index,
                source: sl.source,
                mapper: sl.mapper,
                visible: sl.visible,
                data: Arc::new(data),
                border_color: sl.border_color,
            });
        }
        self.next_extra_slice_id = max_esl_id + 1;
        self.dirty_extra_slices = true;

        self.random_waypoints = if manifest.random_waypoints.len() >= 2 {
            manifest.random_waypoints
        } else {
            crate::state::default_random_waypoints(&s)
        };
        self.dirty_random_section = true;
        self.dirty_random_img = true;

        // Restore full layout, windows, tabs, cameras, split & pane sizes
        if let Some(lay) = layout {
            self.camera.target = Vec3::from_array(lay.camera_target);
            self.camera.yaw = lay.camera_yaw;
            self.camera.pitch = lay.camera_pitch;
            self.camera.distance = lay.camera_distance;
            if !lay.viz_tabs.is_empty() {
                self.viz_tabs = lay.viz_tabs;
                self.active_viz_tab = lay
                    .active_viz_tab
                    .min(self.viz_tabs.len().saturating_sub(1));
                self.secondary_viz_tab = lay
                    .secondary_viz_tab
                    .filter(|&i| i < self.viz_tabs.len());
                self.split_left_tab = lay.split_left_tab.filter(|&i| i < self.viz_tabs.len());
                self.split_right_tab = lay.split_right_tab.filter(|&i| i < self.viz_tabs.len());
                self.tile_split_mode = lay.tile_split_mode && self.viz_tabs.len() >= 2;
                self.split_ratio = lay.split_ratio.clamp(0.25, 0.75);
                self.next_viz_tab_id = self
                    .viz_tabs
                    .iter()
                    .map(|t| t.id)
                    .max()
                    .unwrap_or(0)
                    + 1;
            }
            self.ribbon_tab = lay.ribbon_tab;
            self.ribbon_collapsed = lay.ribbon_collapsed;
            self.sidebar_open = lay.sidebar_open;
            self.sidebar_width = lay.sidebar_width.clamp(180.0, 480.0);
            self.inspector_open = lay.inspector_open;
            self.inspector_width = lay.inspector_width.clamp(200.0, 500.0);
            self.drawer_open = lay.drawer_open;
            self.drawer_height = lay.drawer_height.clamp(140.0, 460.0);
            self.drawer_tab = lay.drawer_tab;
            self.agent_chat.open = lay.agent_chat_open;
            self.agent_chat.width = lay.agent_chat_width.clamp(260.0, 680.0);
            self.tree_open_surveys = lay.tree_open_surveys;
            self.tree_open_surfaces = lay.tree_open_surfaces;
            self.tree_open_faults = lay.tree_open_faults;
            self.tree_open_points = lay.tree_open_points;
            self.tree_open_polygons = lay.tree_open_polygons;
            self.tree_open_wells = lay.tree_open_wells;
            self.tree_open_geobodies = lay.tree_open_geobodies;
            self.tree_open_hypotheses = lay.tree_open_hypotheses;
            self.tree_filter_compatible = lay.tree_filter_compatible;
            self.expanded_wells = if lay.expanded_wells.len() == self.wells.len() {
                lay.expanded_wells
            } else {
                vec![true; self.wells.len()]
            };
            self.interp_grid = lay
                .interp_grid
                .unwrap_or_else(|| InterpGridRegion::full_survey(&s))
                .clamped(s.n_il(), s.n_xl(), s.n_z());
            self.show_interp_grid_box = lay.show_interp_grid_box;
        } else {
            self.sidebar_open = true;
            self.expanded_wells = vec![true; self.wells.len()];
            self.interp_grid = InterpGridRegion::full_survey(&s);
            self.show_interp_grid_box = false;
        }

        // Restore Agent Chat history & provenance
        self.agent_chat.messages = chat_messages;
        self.agent_chat.session_gen = self.agent_chat.session_gen.wrapping_add(1);
        self.agent_chat.pending_permission = None;
        self.agent_chat.is_streaming = false;
        self.agent_chat.stopping = false;
        self.agent_provenance = provenance;
        self.agent_next_seq = self
            .agent_provenance
            .iter()
            .map(|p| p.seq)
            .max()
            .unwrap_or(0)
            + 1;
        self.agent_ops_count = self.agent_provenance.len();

        let proj_root = ws.root().to_path_buf();
        let proj_name = ws.name().to_string();
        self.project = ws;
        self.project_selected = true;
        self.has_loaded_volume = !is_blank_project;
        self.current_project_path = Some(proj_root.clone());
        self.pick_undo_stack.clear();
        self.pick_redo_stack.clear();
        self.has_unsaved_changes = false;
        self.pending_autosave_recovery = has_autosave;

        if is_blank_project {
            self.show_inline = false;
            self.show_crossline = false;
            self.show_zslice = false;
            self.show_bbox = false;
            self.frame_image = None;
            self.section_2d_images = [None, None, None];
        }

        self.normalize_all_window_vis();
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.sync_horizon_residency();
        self.dirty_geom = true;
        self.dirty_interp = true;
        self.dirty_luts = true;
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.mark_frame_dirty();
        if !is_blank_project {
            self.refresh_all_slices();
        }

        let (recent_survey, recent_dims, recent_vols) = if is_blank_project {
            ("Empty Project".to_string(), [0, 0, 0], 0)
        } else {
            (s.name.clone(), [s.n_il(), s.n_xl(), s.n_z()], self.volumes.len())
        };
        record_recent_project(RecentProjectEntry {
            name: proj_name.clone(),
            path: proj_root,
            survey_name: recent_survey,
            survey_dims: recent_dims,
            volume_count: recent_vols,
            last_opened_unix: unix_now(),
        });
        self.recent_projects = load_recent_projects();

        let mut summary = if is_blank_project {
            format!("Opened blank project '{proj_name}' — import a 3D SEG-Y or load a survey to start")
        } else {
            format!(
                "Opened project '{proj_name}' ({} vol(s), {} tab(s), {} horizon(s), {} chat msg(s))",
                self.volumes.len(),
                self.viz_tabs.len(),
                self.horizons.len(),
                self.agent_chat.messages.len(),
            )
        };
        if let Some(lock) = lock_warn {
            summary.push_str(&format!(" · Warning: locked by PID {} on {}", lock.pid, lock.host));
        }
        if !missing_vols.is_empty() {
            summary.push_str(&format!(" · Missing: {}", missing_vols.join(", ")));
        }
        Ok(summary)
    }

    /// Lightweight metadata/layout/interp autosave (`state/autosave.json`) when dirty.
    pub fn write_autosave_snapshot(&mut self) {
        if !self.project_selected || !self.has_unsaved_changes || self.project.is_scratch() {
            return;
        }
        self.sync_runtime_into_active_tab();
        let snap = AutosaveSnapshot {
            saved_unix: unix_now(),
            layout: self.build_layout_state(),
            il_idx: self.il_idx,
            xl_idx: self.xl_idx,
            z_idx: self.z_idx,
            faults: self.faults.clone(),
            point_sets: self.point_sets.clone(),
            polygons: self.polygons.clone(),
            hypotheses: self.hypotheses.clone(),
            structures: self.structures.clone(),
            synthesis: self.synthesis.clone(),
        };
        let _ = write_json_atomic(&self.project.autosave_path(), &snap);
        let _ = save_chat_history(&self.project, &self.agent_chat.messages);
        let _ = save_geology_memory(&self.project, &self.geology_memory);
        let _ = save_provenance_jsonl(&self.project, &self.agent_provenance);
        self.last_autosave_at = Some(std::time::Instant::now());
    }

    /// Restore crash-recovery snapshot (`state/autosave.json`) if present.
    pub fn restore_autosave_snapshot(&mut self) {
        let path = self.project.autosave_path();
        if let Ok(txt) = fs::read_to_string(&path)
            && let Ok(snap) = serde_json::from_str::<AutosaveSnapshot>(&txt)
        {
            let s = self.volume.survey().clone();
            self.il_idx = snap.il_idx.min(s.n_il().saturating_sub(1));
            self.xl_idx = snap.xl_idx.min(s.n_xl().saturating_sub(1));
            self.z_idx = snap.z_idx.min(s.n_z().saturating_sub(1));
            if !snap.faults.is_empty() {
                self.faults = snap.faults;
            }
            if !snap.point_sets.is_empty() {
                self.point_sets = snap.point_sets;
            }
            if !snap.polygons.is_empty() {
                self.polygons = snap.polygons;
            }
            if let Some(ig) = snap.layout.interp_grid {
                self.interp_grid = ig.clamped(s.n_il(), s.n_xl(), s.n_z());
            }
            self.show_interp_grid_box = snap.layout.show_interp_grid_box;
            self.hypotheses = snap.hypotheses;
            if !snap.structures.is_empty() {
                self.structures = snap.structures;
            }
            if !snap.synthesis.summary.is_empty() {
                self.synthesis = snap.synthesis;
            }
            if !snap.layout.viz_tabs.is_empty() {
                self.viz_tabs = snap.layout.viz_tabs;
                self.active_viz_tab = snap
                    .layout
                    .active_viz_tab
                    .min(self.viz_tabs.len().saturating_sub(1));
                self.tile_split_mode = snap.layout.tile_split_mode && self.viz_tabs.len() >= 2;
            }
            self.camera.target = Vec3::from_array(snap.layout.camera_target);
            self.camera.yaw = snap.layout.camera_yaw;
            self.camera.pitch = snap.layout.camera_pitch;
            self.camera.distance = snap.layout.camera_distance;
            self.sync_camera_to_active_3d_tab();
            self.has_unsaved_changes = true;
            self.normalize_all_window_vis();
            self.apply_tab_to_runtime(self.active_viz_tab);
            self.dirty_geom = true;
            self.dirty_interp = true;
            self.mark_frame_dirty();
            self.refresh_all_slices();
            self.push_toast(
                ToastLevel::Success,
                "Restored unsaved session from crash-recovery autosave",
            );
        }
        let _ = fs::remove_file(&path);
        self.pending_autosave_recovery = false;
    }

    pub fn discard_autosave_snapshot(&mut self) {
        let _ = fs::remove_file(self.project.autosave_path());
        self.pending_autosave_recovery = false;
    }

    /// Compact unreferenced `.sbrk` files inside `<project>/volumes/`.
    pub fn compact_project_volumes(&mut self) -> (usize, u64) {
        let active_rels: HashSet<String> = self
            .volumes
            .entries()
            .iter()
            .filter_map(|e| e.meta.backing.project_rel_path().map(str::to_string))
            .collect();
        self.project.compact_unused_volumes(&active_rels)
    }

    /// Reset the in-memory workstation to a completely empty blank canvas (no loaded volume,
    /// no interpretations, single blank 3D tab). When `clear_project` is `true`, also releases the
    /// active project workspace and re-locks the mandatory Project Selection launcher.
    pub fn reset_to_blank_state(&mut self, clear_project: bool) {
        let placeholder: Arc<dyn VolumeStore> = Arc::from(crate::state::make_placeholder_volume());
        let survey = placeholder.survey().clone();
        self.volumes = VolumeRegistry::new_with_backing(
            "Empty Project",
            VolumeRole::SeismicRaw,
            "No Volume",
            "No seismic volume loaded",
            VolumeBacking::Memory,
            placeholder.clone(),
        );
        self.volume = Box::new(SharedVolume(placeholder));
        self.storage_label = "No Volume".to_string();
        self.has_loaded_volume = false;
        self.header_text.clear();
        self.original_volume_backup = None;
        self.baked_kernel_label = None;
        self.flattener_artifacts = None;
        self.flatten_original_backup = None;
        self.flatten_display_mode = FlattenDisplayMode::Original;
        self.active_flattened_volume_id = None;
        self.active_rgt_volume_id = None;
        self.engine.invalidate();
        self.il_idx = 0;
        self.xl_idx = 0;
        self.z_idx = 0;
        self.show_inline = false;
        self.show_crossline = false;
        self.show_zslice = false;
        self.show_bbox = false;
        self.vol_render.enabled = false;
        self.extra_slices.clear();
        self.dirty_extra_slices = false;
        self.horizons.clear();
        self.active_horizon = 0;
        self.faults.clear();
        self.active_fault = 0;
        self.point_sets.clear();
        self.active_pointset = 0;
        self.polygons.clear();
        self.active_polygon = 0;
        self.wells.clear();
        self.expanded_wells.clear();
        self.active_well = 0;
        self.geobodies.clear();
        self.hypotheses.clear();
        self.structures.clear();
        self.synthesis = GeologicalSynthesis::default();
        self.geology_memory = seis_agent::ProjectGeologicalMemory::default();
        self.scenarios = seis_agent::ScenarioStore::new();
        self.saved_mojo_kernels.clear();
        self.highlight.clear();
        self.highlight.show_labels = false;
        self.scene_3d_preset = crate::viz_tabs::Scene3dPreset::Clean;
        self.polygon_style_3d = seis_interp::PolygonStyle3D::SubtleTint;
        let vis_hor_cnt = self.horizons.iter().filter(|h| h.visible).count();
        self.horizon_opacity_3d = if vis_hor_cnt >= 3 { 0.58 } else { 1.0 };
        self.undo_stack.clear();
        self.pick_undo_stack.clear();
        self.pick_redo_stack.clear();
        self.recent_canvas_pins.clear();
        self.interp_grid = InterpGridRegion::full_survey(&survey);
        self.show_interp_grid_box = false;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.trace_fft_cache = None;
        self.spectral_rgb_cache = None;
        self.well_section_cache_key = None;
        self.wheeler_cache_key = None;
        self.wheeler_values = None;
        self.horizon_contours_cache.clear();
        self.frame_image = None;
        self.section_2d_images = [None, None, None];
        self.tab_caches.clear();
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.random_waypoints = crate::state::default_random_waypoints(&survey);
        self.agent_chat.messages.clear();
        self.agent_chat.session_gen = self.agent_chat.session_gen.wrapping_add(1);
        self.agent_chat.pending_permission = None;
        self.agent_chat.is_streaming = false;
        self.agent_chat.stopping = false;
        self.agent_provenance.clear();
        self.agent_next_seq = 1;
        self.agent_ops_count = 0;
        self.viz_tabs = vec![VizWindow::new_3d(
            1,
            1,
            crate::viz_tabs::WindowVisibility::new_empty_3d(0, 0, 0, &[]),
        )];
        self.active_viz_tab = 0;
        self.secondary_viz_tab = None;
        self.split_left_tab = None;
        self.split_right_tab = None;
        self.tile_split_mode = false;
        self.next_viz_tab_id = 2;
        self.camera.reset_isometric();
        self.sync_camera_to_3d_tabs();
        self.vol_pool_inflight = false;
        self.has_unsaved_changes = false;
        self.pending_autosave_recovery = false;
        self.project_created_unix = None;

        if clear_project {
            self.project = ProjectWorkspace::unassigned();
            self.project_selected = false;
            self.current_project_path = None;
            self.sidebar_open = false;
            self.inspector_open = false;
            self.drawer_open = false;
            self.agent_chat.open = false;
            self.project_menu_open = false;
            self.display_menu_open = false;
            self.auto_interp_menu_open = false;
            self.new_window_menu_open = false;
            self.palette_menu_open = false;
            self.cmd_palette_open = false;
            self.export_modal_open = false;
            self.guide_modal_open = false;
            self.agent_modal_open = false;
            self.tree_context_menu = None;
            self.recent_projects = load_recent_projects();
            self.status_msg = "Select or create a SeisTect project to begin.".to_string();
        }
    }

    /// Close the active project cleanly and return to the mandatory Project Selection screen.
    pub fn close_project_to_launcher(&mut self) {
        if !self.project.is_scratch() && !self.has_unsaved_changes {
            let _ = fs::remove_file(self.project.autosave_path());
        }
        self.reset_to_blank_state(true);
    }

    /// Create a brand-new blank named `.seistect` project at `dir`, initialize its manifest on
    /// disk immediately, unlock the workspace, and open the blank canvas ready for data import.
    pub fn create_blank_project_at(&mut self, dir: PathBuf) -> Result<String, String> {
        let ws = ProjectWorkspace::create_at(&dir, None)
            .map_err(|e| format!("Failed creating project folder: {e}"))?;
        self.reset_to_blank_state(false);
        self.project = ws;
        self.project_selected = true;
        self.sidebar_open = true;
        self.current_project_path = Some(self.project.root().to_path_buf());
        self.save_project_to_workspace()?;
        let msg = format!(
            "Created blank project '{}' -> {}",
            self.project.name(),
            self.project.root().display()
        );
        self.status_msg = format!(
            "Project '{}' ready — import a 3D SEG-Y or load a survey to begin.",
            self.project.name()
        );
        Ok(msg)
    }

    /// Prompt the user for a destination `.seistect` directory and create a new blank project.
    pub fn create_blank_project_dialog(&mut self) -> bool {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Create New SeisTect Project Folder")
            .set_file_name("my_survey.seistect")
            .save_file()
        {
            match self.create_blank_project_at(path) {
                Ok(msg) => {
                    self.push_toast(ToastLevel::Success, msg);
                    return true;
                }
                Err(err) => {
                    self.push_toast(ToastLevel::Error, format!("New project failed: {err}"));
                }
            }
        }
        false
    }

    /// Pick a 3D SEG-Y file first, then prompt for a dedicated `.seistect` project folder (pre-named
    /// from the SEG-Y file), create the project on disk, and kick off async bricked import into it.
    pub fn create_project_from_segy_dialog(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(segy_path) = rfd::FileDialog::new()
            .set_title("Select 3D SEG-Y Volume to Import")
            .add_filter("SEG-Y Seismic", &["sgy", "segy", "SGY", "SEGY"])
            .pick_file()
        else {
            return;
        };
        let stem = segy_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("segy_survey");
        let suggested = format!("{}.seistect", sanitize_slug(stem));
        let Some(proj_path) = rfd::FileDialog::new()
            .set_title("Create SeisTect Project Folder for SEG-Y")
            .set_file_name(&suggested)
            .save_file()
        else {
            return;
        };
        match self.create_blank_project_at(proj_path) {
            Ok(_) => {
                self.import_segy_auto_bricked_async(segy_path, window, cx);
            }
            Err(err) => {
                self.push_toast(ToastLevel::Error, format!("New project failed: {err}"));
            }
        }
    }

    /// Create a real `.seistect` project folder on disk and initialize it with Netherlands F3 3D.
    pub fn create_project_with_f3_dialog(&mut self) -> bool {
        let Some(proj_path) = rfd::FileDialog::new()
            .set_title("Create SeisTect Project Folder (F3 Netherlands 3D)")
            .set_file_name("f3_netherlands_3d.seistect")
            .save_file()
        else {
            return false;
        };
        if let Err(err) = self.create_blank_project_at(proj_path) {
            self.push_toast(ToastLevel::Error, format!("New project failed: {err}"));
            return false;
        }
        self.load_f3_real_dataset();
        if self.has_loaded_volume {
            if let Err(err) = self.save_project_to_workspace() {
                self.push_toast(ToastLevel::Warning, format!("Loaded F3 (save pending): {err}"));
            } else {
                self.push_toast(
                    ToastLevel::Success,
                    format!("Created project '{}' with F3 Netherlands 3D", self.project.name()),
                );
            }
            true
        } else {
            self.push_toast(ToastLevel::Warning, self.status_msg.clone());
            false
        }
    }

    /// Create a real `.seistect` project folder on disk and initialize it with Synthetic Basin 3D.
    pub fn create_project_with_synthetic_dialog(&mut self) -> bool {
        let Some(proj_path) = rfd::FileDialog::new()
            .set_title("Create SeisTect Project Folder (Synthetic Basin 3D)")
            .set_file_name("synthetic_basin_3d.seistect")
            .save_file()
        else {
            return false;
        };
        if let Err(err) = self.create_blank_project_at(proj_path) {
            self.push_toast(ToastLevel::Error, format!("New project failed: {err}"));
            return false;
        }
        self.reset_synthetic();
        if let Err(err) = self.save_project_to_workspace() {
            self.push_toast(
                ToastLevel::Warning,
                format!("Loaded Synthetic Basin (save pending): {err}"),
            );
        } else {
            self.push_toast(
                ToastLevel::Success,
                format!(
                    "Created project '{}' with Synthetic Basin 3D",
                    self.project.name()
                ),
            );
        }
        true
    }

    /// Open a specific `.seistect` project path (used by Recent Projects in the Project Launcher).
    pub fn open_project_by_path(&mut self, dir: PathBuf) -> bool {
        match self.open_project_from_dir(&dir) {
            Ok(msg) => {
                self.push_toast(ToastLevel::Success, msg);
                true
            }
            Err(err) => {
                self.recent_projects = load_recent_projects();
                self.push_toast(ToastLevel::Error, format!("Open failed: {err}"));
                false
            }
        }
    }

    /// Save project to its existing working directory, or open Save Project As dialog if scratch.
    pub fn save_project_dialog(&mut self) {
        if !self.project.is_scratch() {
            match self.save_project_to_workspace() {
                Ok(msg) => self.push_toast(ToastLevel::Success, msg),
                Err(err) => self.push_toast(ToastLevel::Error, format!("Save failed: {err}")),
            }
            return;
        }
        self.save_project_as_dialog();
    }

    /// Create / save the current workspace as a named `.seistect` project folder.
    pub fn save_project_as_dialog(&mut self) {
        let base_name = if self.has_loaded_volume {
            self.volume.survey().name.as_str()
        } else if !self.project.is_unassigned() {
            self.project.name()
        } else {
            "my_survey"
        };
        let suggested = format!("{}.seistect", sanitize_slug(base_name));
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Save SeisTect Project Folder")
            .set_file_name(&suggested)
            .save_file()
        {
            match self.save_project_as_dir(path) {
                Ok(msg) => {
                    self.project_selected = true;
                    self.push_toast(ToastLevel::Success, msg);
                }
                Err(err) => self.push_toast(ToastLevel::Error, format!("Save As failed: {err}")),
            }
        }
    }

    /// Create a brand-new empty named `.seistect` project working directory on disk.
    pub fn new_project_dialog(&mut self) {
        self.create_blank_project_dialog();
    }

    /// Open an existing `.seistect` project folder (user can pick the folder directly).
    pub fn open_project_dialog(&mut self) {
        if let Some(dir) = rfd::FileDialog::new()
            .set_title("Open SeisTect Project Folder (.seistect)")
            .pick_folder()
        {
            match self.open_project_from_dir(&dir) {
                Ok(msg) => self.push_toast(ToastLevel::Success, msg),
                Err(err) => self.push_toast(ToastLevel::Error, format!("Open failed: {err}")),
            }
        }
    }

    /// Reveal the active project working directory in the OS file manager (Linux/macOS/Windows).
    pub fn reveal_project_folder(&mut self) {
        let dir = self.project.root().to_path_buf();
        #[cfg(target_os = "windows")]
        let res = std::process::Command::new("explorer").arg(&dir).spawn();
        #[cfg(target_os = "macos")]
        let res = std::process::Command::new("open").arg(&dir).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let res = std::process::Command::new("xdg-open").arg(&dir).spawn();
        match res {
            Ok(_) => self.status_msg = format!("Opened {}", dir.display()),
            Err(e) => self.push_toast(ToastLevel::Warning, format!("Could not open folder: {e}")),
        }
    }
}

/// Persist a headless [`seis_agent::WorkspaceKernel`] as a complete, desktop-openable schema-v3
/// `.seistect` project folder (`project.json`, disk-backed `volumes/*.sbrk`, binary horizons & RLE
/// geobodies, faults, polygons, structures, synthesis, provenance, and pre-configured 3D/2D tabs).
///
/// Volumes whose `.sbrk` already lives inside `<dest_dir>/volumes/` are referenced directly as
/// `VolumeBacking::ProjectBricked` with **zero multi-GB file copies**.
pub fn save_headless_kernel_as_project(
    kernel: &seis_agent::WorkspaceKernel,
    dest_dir: &Path,
    project_name: Option<&str>,
) -> Result<String, String> {
    let ws = ProjectWorkspace::create_at(dest_dir, project_name.map(str::to_string))
        .map_err(|e| format!("Failed creating project folder {}: {e}", dest_dir.display()))?;
    ws.ensure_dirs()
        .map_err(|e| format!("Failed creating project subdirectories: {e}"))?;

    let ws_root_canon = ws
        .root()
        .canonicalize()
        .unwrap_or_else(|_| ws.root().to_path_buf());
    let now = unix_now();
    let survey = kernel.volumes.primary_raw().store.survey().clone();

    let mut saved_volumes = Vec::with_capacity(kernel.volumes.entries().len());
    for entry in kernel.volumes.entries() {
        let mut storage_label = entry.meta.storage_label.clone();
        let backing = match &entry.meta.backing {
            VolumeBacking::ProjectBricked { rel_path } => {
                let abs = ws.resolve_rel_path(rel_path)?;
                if abs.is_file() {
                    VolumeBacking::ProjectBricked {
                        rel_path: rel_path.clone(),
                    }
                } else {
                    let alloc = ws.allocate_volume_rel_path(entry.meta.id.0, &entry.meta.name);
                    let dst = ws.resolve_rel_path(&alloc)?;
                    let bv = BrickedVolume::write_from_store_atomic(
                        &dst,
                        entry.store.as_ref(),
                        DEFAULT_BRICK_DIM,
                    )
                    .map_err(|e| format!("Failed writing .sbrk for '{}': {e}", entry.meta.name))?;
                    storage_label = bv.storage_badge_label();
                    VolumeBacking::ProjectBricked { rel_path: alloc }
                }
            }
            VolumeBacking::LinkedBricked { path } => {
                let p_canon = path.canonicalize().unwrap_or_else(|_| path.clone());
                if let Ok(rel) = p_canon.strip_prefix(&ws_root_canon) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    VolumeBacking::ProjectBricked { rel_path: rel_str }
                } else if path.is_file() {
                    let alloc = ws.allocate_volume_rel_path(entry.meta.id.0, &entry.meta.name);
                    let dst = ws.resolve_rel_path(&alloc)?;
                    fs::copy(path, &dst).map_err(|e| {
                        format!(
                            "Failed copying .sbrk '{}' -> '{}': {e}",
                            path.display(),
                            dst.display()
                        )
                    })?;
                    VolumeBacking::ProjectBricked { rel_path: alloc }
                } else {
                    let alloc = ws.allocate_volume_rel_path(entry.meta.id.0, &entry.meta.name);
                    let dst = ws.resolve_rel_path(&alloc)?;
                    let bv = BrickedVolume::write_from_store_atomic(
                        &dst,
                        entry.store.as_ref(),
                        DEFAULT_BRICK_DIM,
                    )
                    .map_err(|e| format!("Failed writing .sbrk for '{}': {e}", entry.meta.name))?;
                    storage_label = bv.storage_badge_label();
                    VolumeBacking::ProjectBricked { rel_path: alloc }
                }
            }
            VolumeBacking::Memory => {
                let alloc = ws.allocate_volume_rel_path(entry.meta.id.0, &entry.meta.name);
                let dst = ws.resolve_rel_path(&alloc)?;
                let bv = BrickedVolume::write_from_store_atomic(
                    &dst,
                    entry.store.as_ref(),
                    DEFAULT_BRICK_DIM,
                )
                .map_err(|e| format!("Failed writing .sbrk for '{}': {e}", entry.meta.name))?;
                storage_label = bv.storage_badge_label();
                VolumeBacking::ProjectBricked { rel_path: alloc }
            }
        };
        saved_volumes.push(SavedVolumeEntry {
            id: entry.meta.id.0,
            name: entry.meta.name.clone(),
            role: entry.meta.role,
            storage_label,
            provenance: entry.meta.provenance.clone(),
            backing,
        });
    }

    // Write binary horizons, RLE geobodies, and all interpretation JSON artifacts
    save_horizons_binary(&ws, &kernel.horizons)?;
    write_json_atomic(&ws.interp_dir().join("faults.json"), &kernel.faults)
        .map_err(|e| e.to_string())?;
    write_json_atomic(&ws.interp_dir().join("pointsets.json"), &kernel.point_sets)
        .map_err(|e| e.to_string())?;
    write_json_atomic(&ws.interp_dir().join("polygons.json"), &kernel.polygons)
        .map_err(|e| e.to_string())?;
    write_json_atomic(&ws.interp_dir().join("wells.json"), &kernel.wells)
        .map_err(|e| e.to_string())?;
    save_geobodies_binary(&ws, &kernel.geobodies)?;
    write_json_atomic(&ws.interp_dir().join("hypotheses.json"), &kernel.hypotheses)
        .map_err(|e| e.to_string())?;
    write_json_atomic(&ws.interp_dir().join("structures.json"), &kernel.structures)
        .map_err(|e| e.to_string())?;
    write_json_atomic(&ws.interp_dir().join("synthesis.json"), &kernel.synthesis)
        .map_err(|e| e.to_string())?;
    if let Some(ref story) = kernel.synthesis.story {
        write_json_atomic(&ws.interp_dir().join("story.json"), story).map_err(|e| e.to_string())?;
    }

    // Write durable geological memory, provenance log, scenarios & Mojo kernel library
    save_geology_memory(&ws, &kernel.geology_memory)?;
    save_provenance_jsonl(&ws, &kernel.provenance)?;
    if !kernel.scenarios.is_default_single_branch() {
        write_json_atomic(&ws.interp_dir().join("scenarios.json"), &kernel.scenarios)
            .map_err(|e| e.to_string())?;
    }
    if !kernel.saved_mojo_kernels.is_empty() {
        seis_agent::save_project_mojo_kernels(&ws.kernels_dir(), &kernel.saved_mojo_kernels)?;
    }

    // Build ready-to-inspect 3D (curated Clean preset) + 2D Inline + 2D Z-Slice layout
    let well_curves: Vec<usize> = kernel.wells.iter().map(|w| w.logs.len()).collect();
    let mut vis_all = crate::viz_tabs::WindowVisibility::new(
        kernel.horizons.len(),
        kernel.faults.len(),
        kernel.point_sets.len(),
        &well_curves,
    );
    vis_all.horizons = kernel.horizons.iter().map(|h| h.visible).collect();
    vis_all.faults = kernel.faults.iter().map(|f| f.visible).collect();
    vis_all.polygons = kernel.polygons.iter().map(|p| p.visible).collect();
    vis_all.geobodies = kernel.geobodies.iter().map(|g| g.visible).collect();

    let mut vis_3d = vis_all.clone();
    if kernel.horizons.len() > 4 || kernel.polygons.len() > 6 || kernel.geobodies.len() > 6 {
        let curated = crate::viz_tabs::compute_curated_3d_visibility(
            &kernel.horizons,
            &kernel.faults,
            &kernel.geobodies,
            &kernel.polygons,
            &kernel.structures,
            crate::viz_tabs::Scene3dPreset::Clean,
        );
        vis_3d.horizons = curated.horizons;
        vis_3d.faults = curated.faults;
        vis_3d.geobodies = curated.geobodies;
        vis_3d.polygons = curated.polygons;
    }

    let tab_3d = VizWindow::new_3d(1, 1, vis_3d);
    let tab_il = VizWindow::new_2d(2, 1, SliceAxis::Inline, vis_all.clone());
    let tab_map = VizWindow::new_map(3, 1, vis_all);

    let layout = WorkspaceLayoutState {
        camera_target: [0.0, 0.0, 0.0],
        camera_yaw: 0.72,
        camera_pitch: 0.48,
        camera_distance: 2.35,
        viz_tabs: vec![tab_3d, tab_il, tab_map],
        active_viz_tab: 0,
        secondary_viz_tab: Some(1),
        split_left_tab: Some(0),
        split_right_tab: Some(1),
        tile_split_mode: true,
        split_ratio: 0.5,
        ribbon_tab: RibbonTab::SeismicInterp,
        ribbon_collapsed: false,
        sidebar_open: true,
        sidebar_width: 270.0,
        inspector_open: true,
        inspector_width: 280.0,
        drawer_open: false,
        drawer_height: 220.0,
        drawer_tab: DrawerTab::SurveyInfo,
        agent_chat_open: false,
        agent_chat_width: 360.0,
        tree_open_surveys: true,
        tree_open_surfaces: true,
        tree_open_faults: true,
        tree_open_points: false,
        tree_open_polygons: true,
        tree_open_wells: !kernel.wells.is_empty(),
        tree_open_geobodies: !kernel.geobodies.is_empty(),
        tree_open_hypotheses: false,
        tree_filter_compatible: false,
        expanded_wells: vec![true; kernel.wells.len()],
        interp_grid: Some(InterpGridRegion::full_survey(&survey)),
        show_interp_grid_box: false,
    };
    write_json_atomic(&ws.layout_path(), &layout).map_err(|e| e.to_string())?;

    let raw_stats = kernel.volumes.primary_raw().store.stats();
    let clip = if raw_stats.p98_abs.is_finite() && raw_stats.p98_abs > 1e-6 {
        raw_stats.p98_abs
    } else {
        1.0
    };
    let primary_mapper = ColorMapper {
        preset: ColormapPreset::SeismicRwb,
        clip_min: -clip,
        clip_max: clip,
        symmetric: true,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.25,
    };
    let mut overlay_mapper = ColorMapper::default();
    overlay_mapper.preset = ColormapPreset::Turbo;
    overlay_mapper.clip_min = 0.0;
    overlay_mapper.clip_max = 1.0;
    overlay_mapper.symmetric = false;
    overlay_mapper.opacity = 0.55;

    let manifest = ProjectManifest {
        version: PROJECT_MANIFEST_VERSION,
        name: ws.name().to_string(),
        created_unix: now,
        modified_unix: now,
        survey: survey.clone(),
        header_text: kernel.header_text.clone(),
        volumes: saved_volumes,
        active_volume_id: kernel.volumes.primary_raw().meta.id.0,
        il_idx: survey.n_il() / 2,
        xl_idx: survey.n_xl() / 2,
        z_idx: survey.n_z() / 2,
        z_exaggeration: 1.0,
        show_bbox: true,
        smooth_interp: true,
        primary_attrib: AttributeKind::RawAmplitude,
        overlay_attrib: AttributeKind::Similarity {
            il_stepout: 1,
            xl_stepout: 1,
            z_half_window: 6,
        },
        overlay_enabled: false,
        primary_mapper,
        overlay_mapper,
        vol_render: SavedVolumeRenderParams {
            enabled: false,
            deadband: 0.25,
            density: 1.4,
            steps: 256,
            crop_il: [0.0, 1.0],
            crop_xl: [0.0, 1.0],
            crop_z: [0.0, 1.0],
            opacity_mode: VolumeOpacityMode::default(),
            gradient_weight: 0.0,
            shadow_strength: 0.22,
            tricubic: true,
            empty_space_skipping: true,
        },
        extra_slices: Vec::new(),
        rgb_config: SavedRgbConfig::from_dialog(&RgbBlendDialogState::default()),
        tracker_cfg: TrackerConfig::default(),
        dip_guided_tracking: true,
        random_waypoints: crate::state::default_random_waypoints(&survey),
        flattener_params: FlattenerParams::default(),
        flattener_metrics: None,
        flatten_display_mode: FlattenDisplayMode::Original,
        active_horizon: 0,
        active_fault: 0,
        active_pointset: 0,
        active_polygon: 0,
        active_well: 0,
        xplot_x_curve: "GR".into(),
        xplot_y_curve: "RHOB".into(),
        log_fixed_scale: true,
        log_wavelet_hz: 28.0,
        wheeler_cmap: ColormapPreset::SeismicRwb,
        pinned_log_wells: Vec::new(),
        pinned_log_tracks: Vec::new(),
    };
    write_json_atomic(&ws.manifest_path(), &manifest).map_err(|e| e.to_string())?;

    record_recent_project(RecentProjectEntry {
        name: ws.name().to_string(),
        path: ws.root().to_path_buf(),
        survey_name: survey.name.clone(),
        survey_dims: [survey.n_il(), survey.n_xl(), survey.n_z()],
        volume_count: manifest.volumes.len(),
        last_opened_unix: now,
    });

    Ok(format!(
        "Saved project '{}' ({} vol(s), {} horizon(s), {} fault(s), {} polygon(s), {} geobody(ies)) -> {}",
        ws.name(),
        manifest.volumes.len(),
        kernel.horizons.len(),
        kernel.faults.len(),
        kernel.polygons.len(),
        kernel.geobodies.len(),
        ws.root().display()
    ))
}

/// Load saved interpretation objects (horizons, faults, polygons, wells, geobodies, structures,
/// synthesis) from an existing `.seistect` project workspace into a headless [`WorkspaceKernel`].
pub fn load_project_interp_into_kernel(
    project_dir: &Path,
    kernel: &mut seis_agent::WorkspaceKernel,
) -> Result<String, String> {
    let (ws, _) = ProjectWorkspace::open(project_dir)?;
    let horizons = load_horizons_binary(&ws)?;
    let faults: Vec<FaultSurface> = read_json_or_default(&ws.interp_dir().join("faults.json"));
    let point_sets: Vec<PointSet3D> =
        read_json_or_default(&ws.interp_dir().join("pointsets.json"));
    let polygons: Vec<Polygon3D> = read_json_or_default(&ws.interp_dir().join("polygons.json"));
    let wells: Vec<WellBore> = read_json_or_default(&ws.interp_dir().join("wells.json"));
    let geobodies: Vec<Geobody3D> = load_geobodies_binary(&ws);
    let hypotheses: Vec<GeologicalHypothesis> =
        read_json_or_default(&ws.interp_dir().join("hypotheses.json"));
    let structures: Vec<GeologicalStructure> =
        read_json_or_default(&ws.interp_dir().join("structures.json"));
    let synthesis: GeologicalSynthesis =
        read_json_or_default(&ws.interp_dir().join("synthesis.json"));

    let msg = format!(
        "Loaded project interp from '{}': {} hor(s), {} flt(s), {} poly(s), {} gb(s), {} struct(s), {} well(s)",
        ws.name(),
        horizons.len(),
        faults.len(),
        polygons.len(),
        geobodies.len(),
        structures.len(),
        wells.len(),
    );
    kernel.horizons = horizons;
    kernel.faults = faults;
    kernel.point_sets = point_sets;
    kernel.polygons = polygons;
    kernel.wells = wells;
    kernel.geobodies = geobodies;
    kernel.hypotheses = hypotheses;
    kernel.structures = structures;
    kernel.synthesis = synthesis;
    Ok(msg)
}

fn read_json_or_default<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    fs::read_to_string(path)
        .ok()
        .and_then(|txt| serde_json::from_str(&txt).ok())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_io::{SyntheticConfig, generate_synthetic_volume};

    #[test]
    fn binary_horizons_and_chat_history_roundtrip_inside_project_workspace() {
        let tmp = std::env::temp_dir().join(format!(
            "seistect_proj_io_test_{}_{}",
            std::process::id(),
            unix_now()
        ));
        let ws = ProjectWorkspace::create_at(tmp.join("Basin_Test"), Some("Basin Test".into()))
            .expect("create project");

        // 1. Multi-volume .sbrk persistence
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 24,
            n_xl: 20,
            n_z: 40,
            ..Default::default()
        });
        let rel = ws.allocate_volume_rel_path(0, "Raw Basin");
        let abs = ws.resolve_rel_path(&rel).unwrap();
        let bv = BrickedVolume::write_from_store_atomic(&abs, &vol, 16).unwrap();
        assert_eq!(bv.survey().n_il(), 24);
        drop(bv);

        // 2. Binary horizon grids (including NaN gaps)
        let mut h = Horizon3D::new("Top Reservoir", 24, 20, [1.0, 0.8, 0.2, 1.0]);
        h.z_grid[0] = 12.5;
        h.z_grid[1] = f32::NAN;
        h.z_grid[25] = 18.75;
        h.seeds.push(SeedPoint {
            il_idx: 1,
            xl_idx: 5,
            z_idx: 18.75,
        });
        save_horizons_binary(&ws, &[h.clone()]).unwrap();
        let reloaded_h = load_horizons_binary(&ws).unwrap();
        assert_eq!(reloaded_h.len(), 1);
        assert_eq!(reloaded_h[0].name, "Top Reservoir");
        assert_eq!(reloaded_h[0].z_grid[0], 12.5);
        assert!(reloaded_h[0].z_grid[1].is_nan());
        assert_eq!(reloaded_h[0].z_grid[25], 18.75);
        assert_eq!(reloaded_h[0].seeds.len(), 1);

        // 3. Agent Chat transcript roundtrip
        let msgs = vec![
            UiChatMessage::User {
                text: "Summarize the bright spot".into(),
                images: Vec::new(),
            },
            UiChatMessage::Assistant {
                backend: "Native".into(),
                text: "Found a gas anomaly near IL 12.".into(),
                thinking: "Checking amplitude envelope".into(),
                show_thinking: false,
                show_tool_calls: false,
                plan: Vec::new(),
                tool_calls: Vec::new(),
                images: Vec::new(),
                error: None,
                turn_id: Some(1),
            },
        ];
        save_chat_history(&ws, &msgs).unwrap();
        let reloaded_msgs = load_chat_history(&ws);
        assert_eq!(reloaded_msgs.len(), 2);

        let mut mem = seis_agent::ProjectGeologicalMemory::default();
        mem.add(
            "polarity",
            "SEG normal polarity: soft gas top = trough",
            "user",
            Some(1.0),
        );
        save_geology_memory(&ws, &mem).unwrap();
        let reloaded_mem = load_geology_memory(&ws);
        assert_eq!(reloaded_mem, mem);
        match &reloaded_msgs[0] {
            UiChatMessage::User { text, .. } => assert_eq!(text, "Summarize the bright spot"),
            _ => panic!("expected user message"),
        }
        match &reloaded_msgs[1] {
            UiChatMessage::Assistant { text, thinking, .. } => {
                assert_eq!(text, "Found a gas anomaly near IL 12.");
                assert_eq!(thinking, "Checking amplitude envelope");
            }
            _ => panic!("expected assistant message"),
        }

        // 3b. Polygons JSON roundtrip
        let mut poly = Polygon3D::new("Salt Dome Outline", "Salt", [0.22, 0.74, 0.97, 0.95]);
        poly.add_vertex(4.0, 4.0, 20.0);
        poly.add_vertex(16.0, 4.0, 20.0);
        poly.add_vertex(16.0, 14.0, 20.0);
        poly.add_vertex(4.0, 14.0, 20.0);
        write_json_atomic(&ws.interp_dir().join("polygons.json"), &vec![poly.clone()]).unwrap();
        let reloaded_polys: Vec<Polygon3D> =
            read_json_or_default(&ws.interp_dir().join("polygons.json"));
        assert_eq!(reloaded_polys.len(), 1);
        assert_eq!(reloaded_polys[0].name, "Salt Dome Outline");
        assert_eq!(reloaded_polys[0].category, "Salt");
        assert_eq!(reloaded_polys[0].vertices.len(), 4);

        // 3c. GeologicalStructures & Synthesis JSON roundtrip
        let mut st = GeologicalStructure::new(1, "NE Salt Diapir", "Salt Diapir", [10, 10, 20]);
        st.summary = "Chaotic core with flanking pull-up".into();
        st.conclusion = "Forms updip trap for shallow gas shows".into();
        write_json_atomic(&ws.interp_dir().join("structures.json"), &vec![st.clone()]).unwrap();
        let reloaded_st: Vec<GeologicalStructure> =
            read_json_or_default(&ws.interp_dir().join("structures.json"));
        assert_eq!(reloaded_st.len(), 1);
        assert_eq!(reloaded_st[0].kind, "Salt Diapir");

        drop(ws);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn blank_project_manifest_roundtrip_with_zero_volumes() {
        let tmp = std::env::temp_dir().join(format!(
            "seistect_blank_proj_test_{}_{}",
            std::process::id(),
            unix_now()
        ));
        let ws = ProjectWorkspace::create_at(tmp.join("Blank_Study"), None).expect("create blank");
        let placeholder = crate::state::make_placeholder_volume();
        let manifest = ProjectManifest {
            version: PROJECT_MANIFEST_VERSION,
            name: ws.name().to_string(),
            created_unix: unix_now(),
            modified_unix: unix_now(),
            survey: placeholder.survey().clone(),
            header_text: String::new(),
            volumes: Vec::new(),
            active_volume_id: 0,
            il_idx: 0,
            xl_idx: 0,
            z_idx: 0,
            z_exaggeration: 1.0,
            show_bbox: false,
            smooth_interp: true,
            primary_attrib: AttributeKind::RawAmplitude,
            overlay_attrib: AttributeKind::Envelope,
            overlay_enabled: false,
            primary_mapper: ColorMapper::default(),
            overlay_mapper: ColorMapper::default(),
            vol_render: SavedVolumeRenderParams {
                enabled: false,
                deadband: 0.25,
                density: 1.4,
                steps: 256,
                crop_il: [0.0, 1.0],
                crop_xl: [0.0, 1.0],
                crop_z: [0.0, 1.0],
                opacity_mode: VolumeOpacityMode::default(),
                gradient_weight: 0.0,
                shadow_strength: 0.22,
                tricubic: true,
                empty_space_skipping: true,
            },
            extra_slices: Vec::new(),
            rgb_config: SavedRgbConfig::from_dialog(&RgbBlendDialogState::default()),
            tracker_cfg: TrackerConfig::default(),
            dip_guided_tracking: false,
            random_waypoints: Vec::new(),
            flattener_params: FlattenerParams::default(),
            flattener_metrics: None,
            flatten_display_mode: FlattenDisplayMode::Original,
            active_horizon: 0,
            active_fault: 0,
            active_pointset: 0,
            active_polygon: 0,
            active_well: 0,
            xplot_x_curve: "GR".into(),
            xplot_y_curve: "RHOB".into(),
            log_fixed_scale: true,
            log_wavelet_hz: 28.0,
            wheeler_cmap: ColormapPreset::SeismicRwb,
            pinned_log_wells: Vec::new(),
            pinned_log_tracks: Vec::new(),
        };
        write_json_atomic(&ws.manifest_path(), &manifest).expect("write blank manifest");
        let root = ws.root().to_path_buf();
        drop(ws);

        let (reopened, lock_warn) = ProjectWorkspace::open(&root).expect("reopen blank project");
        assert!(lock_warn.is_none());
        let txt = fs::read_to_string(reopened.manifest_path()).unwrap();
        let parsed: ProjectManifest = serde_json::from_str(&txt).unwrap();
        assert_eq!(parsed.name, "Blank_Study");
        assert!(parsed.volumes.is_empty());

        drop(reopened);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn binary_rle_geobody_and_lazy_hidden_horizon_paging_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "seistect_rle_paging_test_{}_{}",
            std::process::id(),
            unix_now()
        ));
        let ws = ProjectWorkspace::create_at(tmp.join("MemOpt_Study"), None).expect("create");

        // 1. Binary RLE geobody persistence (10x+ smaller than raw voxels, zero voxels in JSON)
        let mut raw_vox = Vec::new();
        for il in 5..15u32 {
            for xl in 10..20u32 {
                for z in 20..80u32 {
                    raw_vox.push([il, xl, z]);
                }
            }
        }
        let gb = Geobody3D {
            id: 1,
            name: "Salt Dome".into(),
            color: [0.2, 0.8, 0.95, 0.9],
            visible: true,
            voxels: raw_vox.into(),
            bbox_min: [5, 10, 20],
            bbox_max: [14, 19, 79],
            centroid_grid: [9.5, 14.5, 49.5],
            peak_value: 4.5,
            mean_value: 2.8,
            snr: 6.2,
            gross_rock_volume_m3: 5_000_000.0,
            provenance: "test".into(),
        };
        assert_eq!(gb.voxels.len(), 6_000);
        assert_eq!(gb.voxels.run_count(), 100);
        save_geobodies_binary(&ws, &[gb.clone()]).unwrap();
        let reloaded_gb = load_geobodies_binary(&ws);
        assert_eq!(reloaded_gb.len(), 1);
        assert_eq!(reloaded_gb[0].voxels.len(), 6_000);
        assert_eq!(reloaded_gb[0].voxels.run_count(), 100);
        assert_eq!(reloaded_gb[0].voxels, gb.voxels);

        // 2. Large hidden horizon stays paged on disk on open, then reloads cleanly on demand
        let mut h_vis = Horizon3D::new("Top Vis", 256, 256, [1.0, 0.7, 0.2, 1.0]);
        h_vis.visible = true;
        h_vis.set(10, 20, 42.5);
        h_vis.draped_attr = vec![1.0_f32; 256 * 256].into();
        assert!(h_vis.drop_unused_draped_attr() > 0);
        assert!(h_vis.draped_attr.is_empty());

        let mut h_hid = Horizon3D::new("Deep Hidden", 256, 256, [0.3, 0.6, 1.0, 1.0]);
        h_hid.visible = false;
        h_hid.set(12, 34, 88.25);
        h_hid.set(12, 35, 88.50);
        h_hid.set(13, 34, 88.75);
        h_hid.set(13, 35, 89.00);

        save_horizons_binary(&ws, &[h_vis, h_hid]).unwrap();
        let mut loaded = load_horizons_binary(&ws).unwrap();
        assert_eq!(loaded.len(), 2);
        assert!(!loaded[0].is_paged_out());
        assert_eq!(loaded[0].get(10, 20), Some(42.5));

        // Hidden large horizon is paged out at load time (0 bytes of z_grid in RAM!)
        assert!(loaded[1].is_paged_out());
        assert!(loaded[1].z_grid.is_empty());
        assert_eq!(loaded[1].pick_count(), 4);
        assert!(loaded[1].is_gridded_surface());

        // Demand reload brings back exact values
        assert!(loaded[1].ensure_resident().unwrap());
        assert!(!loaded[1].is_paged_out());
        assert_eq!(loaded[1].get(12, 34), Some(88.25));
        assert_eq!(loaded[1].get(13, 35), Some(89.00));

        // Evicting back to disk frees z_grid and preserves pick_count
        let page_path = ws.horizons_dir().join("page_test.f32");
        let freed = loaded[1].evict_to_disk(page_path).unwrap();
        assert!(freed >= 256 * 256 * 4);
        assert!(loaded[1].is_paged_out());
        assert_eq!(loaded[1].pick_count(), 4);

        drop(ws);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn headless_kernel_project_save_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "seistect_headless_proj_test_{}_{}",
            std::process::id(),
            unix_now()
        ));
        let dest = tmp.join("qc_project.seistect");
        let kernel = seis_agent::WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il: 24,
            n_xl: 20,
            n_z: 40,
            ..Default::default()
        });
        let msg = save_headless_kernel_as_project(&kernel, &dest, Some("qc project"))
            .expect("save headless project");
        assert!(msg.contains("qc project"));
        let (ws, lock_warn) = ProjectWorkspace::open(&dest).expect("reopen saved project");
        assert!(lock_warn.is_none());
        let manifest: ProjectManifest =
            serde_json::from_str(&fs::read_to_string(ws.manifest_path()).unwrap()).unwrap();
        assert_eq!(manifest.version, PROJECT_MANIFEST_VERSION);
        assert_eq!(manifest.name, "qc project");
        assert_eq!(manifest.volumes.len(), 1);
        assert!(matches!(
            manifest.volumes[0].backing,
            VolumeBacking::ProjectBricked { .. }
        ));
        if let VolumeBacking::ProjectBricked { ref rel_path } = manifest.volumes[0].backing {
            let bv = BrickedVolume::open(&ws.resolve_rel_path(rel_path).unwrap()).unwrap();
            assert_eq!(bv.survey().n_il(), 24);
        }
        let layout: WorkspaceLayoutState =
            serde_json::from_str(&fs::read_to_string(ws.layout_path()).unwrap()).unwrap();
        assert_eq!(layout.viz_tabs.len(), 3);
        let hors = load_horizons_binary(&ws).unwrap();
        assert_eq!(hors.len(), kernel.horizons.len());
        drop(ws);
        let _ = fs::remove_dir_all(&tmp);
    }
}
