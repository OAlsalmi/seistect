use std::cell::Cell;
use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime};

use gpui::{Bounds, Context, Pixels, Point, RenderImage, Task, Window};
use image::{Frame, RgbaImage};
use seis_attrib::{
    AttributeEngine, AttributeKind, BackendBenchmark, ComputeBackend, DipConfig, MojoBackend,
    RustCpuBackend, SpectralRgbResult, WgpuComputeBackend, compute_gsd_rgb,
    compute_structure_tensor_dip,
};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling};
use seis_agent::{WorkspaceSnapshot, WorkspaceUndoStack};
use seis_interp::{
    FaultExtractParams, FaultSurface, FindingStatus, Geobody3D, GeologicalHypothesis,
    GeologicalStructure, GeologicalSynthesis, GeometryRef, GridInterpMode, HighlightState,
    Horizon3D, HorizonOracleReport, HorizonTracker, InterpGridRegion, MeshBuildOptions,
    PointSet3D, Polygon3D, RgtOracleReport, SeedPoint, StructureStatus, TrackerConfig, WellBore,
    WellTieReport, build_interp_geometry_studio, canonical_kind_label, compute_polygon_roi_stats,
    default_color_for_structure_kind, detect_gas_dhi_anomalies, detect_horizon_closures,
    detect_salt_diapirs, extract_fault_surfaces, generate_synthetic_pointsets,
    generate_synthetic_wells, parse_las_2_0, run_autonomous_discovery_scan,
};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, ProjectWorkspace, RandomLineSection,
    RecentProjectEntry, SegyHeaderMapping, SharedVolume, SyntheticConfig, VolumeBacking, VolumeId,
    VolumeRegistry, VolumeRole, VolumeStore, extract_random_line, generate_synthetic_volume,
    load_recent_projects, write_segy_file,
};
use serde::{Deserialize, Serialize};
use seis_render::{
    DEFAULT_POOL_SLOT_GRID, ExtraSliceUpload, LineVertex, MeshVertex, OrbitCamera,
    RenderFrameParams, SlicePickHit, SliceRef, VolumeOpacityMode, VolumeRenderParams,
    select_visible_bricks_by_priority,
};
use smallvec::SmallVec;

use crate::agent_bridge::LiveBridgeHandle;
use crate::agent_chat::AgentChatState;
use crate::export_hub::PickUndoEntry;
use crate::rgb_blend_dialog::RgbBlendDialogState;
use crate::flattener_ui::{
    FlattenDisplayMode, FlattenerArtifacts, FlattenerParams, detect_flattener_python,
};
use crate::render_worker::{
    BrickPoolStreamRequest, ExtraSlicesUpload, GeometryUpload, GpuSyncDelta, InterpUpload,
    RenderJob, RenderWorker, Volume3dRequest,
};
use crate::slice_dialog::SceneSliceObject;
use crate::viz_tabs::{VizWindow, VizWindowKind, WindowVisibility};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionMode {
    /// Default mode: Left-drag directly on any 3D slice picks & slides it in 3D space;
    /// Left-drag on empty space (or Alt+Left-drag anywhere) orbits the camera.
    Navigate,
    /// Camera-only orbit mode: Left-drag anywhere orbits the 3D camera without grabbing slices.
    SlideSlice,
    PickHorizonSeed,
    PickFaultStick,
    PickPoint,
    PickPolygon,
    SelectInterpGrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeSelection {
    Survey,
    Slice(SliceAxis),
    ExtraSlice(u64),
    VolumeCloud,
    Horizon(usize),
    Fault(usize),
    PointSet(usize),
    Polygon(usize),
    Well(usize),
    WellLog(usize, usize),
    Geobody(usize),
    Structure(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastLevel {
    Info,
    Success,
    Warning,
    Error,
}

#[derive(Debug, Clone)]
pub struct ToastMessage {
    pub level: ToastLevel,
    pub text: String,
    pub created_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingConfirm {
    LoadF3,
    LoadSynthetic,
    OpenSegy,
    OpenProject,
    ClearHorizon(usize),
    ClearFault(usize),
    ClearPolygon(usize),
    QuitApp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeContextTarget {
    Volume(VolumeId),
    ExtraSlice(u64),
    Horizon(usize),
    Fault(usize),
    PointSet(usize),
    Polygon(usize),
    Well(usize),
    Geobody(usize),
    Structure(usize),
}

/// Compact object-centric Inspector sub-views (replaces the 7 legacy ribbon modules).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorView {
    Object,
    Interp,
    Display,
    Project,
    Advanced,
}

/// Top-level functional modules hosted in the Top Module Ribbon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RibbonTab {
    Home,
    SeismicInterp,
    Attributes,
    Flattening,
    WellsLogs,
    MojoKernels,
    AgentDiscovery,
}

impl RibbonTab {
    pub fn label(self) -> &'static str {
        match self {
            Self::Home => "Home",
            Self::SeismicInterp => "Seismic Interpretation",
            Self::Attributes => "Attributes",
            Self::Flattening => "Flattening & RGT",
            Self::WellsLogs => "Wells & Logs",
            Self::MojoKernels => "Mojo & Kernels",
            Self::AgentDiscovery => "Agent & Discovery",
        }
    }

    pub fn inspector_title(self) -> &'static str {
        match self {
            Self::Home => "PROJECT & DATA",
            Self::SeismicInterp => "SEISMIC INTERPRETATION",
            Self::Attributes => "ATTRIBUTES & COLORMAP",
            Self::Flattening => "3D FLATTENING & RGT",
            Self::WellsLogs => "WELLS & LOGS",
            Self::MojoKernels => "MOJO KERNEL STUDIO",
            Self::AgentDiscovery => "AGENT & DISCOVERY",
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarTab {
    ObjectTree,
    Attributes,
    Interpret,
    Mojo,
    Agent,
    Data,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawerTab {
    TraceFft,
    RandomLine,
    WellLogs,
    SurveyInfo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneResizeHandle {
    Sidebar,
    Inspector,
    AgentChat,
    Drawer,
    Split2Up,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragAction {
    Orbit,
    Pan,
    SlideSlice {
        target: SliceRef,
        axis: SliceAxis,
    },
}

/// Per-tab runtime render/image caches keyed by `VizWindow::id`, preventing collisions when
/// two 3D, two 2D Map, or two Wheeler windows are tiled side-by-side in 2-Up mode.
pub struct TabRenderCache {
    pub viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub frame_image: Option<Arc<RenderImage>>,
    pub last_logical_px: (u32, u32),
    pub resize_gen: u64,
    pub dirty_frame: bool,
    pub map_attr_image: Option<Arc<RenderImage>>,
    pub map_attr_cache_key: Option<(usize, usize, usize, u8, u64)>,
    pub map_attr_summary: String,
    pub map_attr_values: Option<(usize, usize, Vec<f32>, ColorMapper, String)>,
    pub wheeler_image: Option<Arc<RenderImage>>,
    pub wheeler_cache_key: Option<(SliceAxis, usize, usize, usize, u8)>,
    pub wheeler_values: Option<(usize, usize, Vec<f32>, f32, f32)>,
    pub wheeler_last_hiatus: f32,
    pub wheeler_last_rgt_span: String,
}

impl Default for TabRenderCache {
    fn default() -> Self {
        Self {
            viewport_bounds: Rc::new(Cell::new(Bounds::default())),
            frame_image: None,
            last_logical_px: (0, 0),
            resize_gen: 0,
            dirty_frame: true,
            map_attr_image: None,
            map_attr_cache_key: None,
            map_attr_summary: String::new(),
            map_attr_values: None,
            wheeler_image: None,
            wheeler_cache_key: None,
            wheeler_values: None,
            wheeler_last_hiatus: 0.0,
            wheeler_last_rgt_span: String::new(),
        }
    }
}

/// Live visual activity indicator shown on the 3D/2D canvas whenever the AI Agent is
/// inspecting, computing, picking, or scanning a spatial ROI.
#[derive(Debug, Clone)]
pub struct AgentCanvasActivity {
    pub label: String,
    pub tool_name: String,
    pub focus_grid: Option<[usize; 3]>,
    pub roi: Option<([usize; 3], [usize; 3])>,
    pub updated_at: Instant,
    pub active: bool,
}

/// Unified state for a long-running background compute/I/O job (flattening, full-cube attributes,
/// GSD spectral decomposition, GST dip, discovery scan, Mojo/C compile, SEG-Y export).
pub struct ActiveBgJob {
    pub id: u64,
    pub label: String,
    pub started_at: Instant,
    pub cancel: Arc<AtomicBool>,
    /// Optional completion percentage (`0..=100`, or `u32::MAX` when indeterminate).
    pub progress_pct: Arc<AtomicU32>,
    pub task: Option<Task<()>>,
}

pub struct SeisWorkstation {
    pub volumes: VolumeRegistry,
    pub volume: Box<dyn VolumeStore>,
    pub storage_label: String,
    pub engine: AttributeEngine,
    pub worker: RenderWorker,
    pub renderer_err: Option<String>,
    pub header_text: String,
    pub status_msg: String,

    // Active slices
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub z_exaggeration: f32,

    // Visibility & render flags
    pub show_inline: bool,
    pub show_crossline: bool,
    pub show_zslice: bool,
    pub show_bbox: bool,
    pub smooth_interp: bool,
    pub show_horizon_contours: bool,
    pub contour_opacity: f32,
    pub show_slice_intersections: bool,
    pub show_well_log_ribbons: bool,
    pub vol_render: VolumeRenderParams,
    /// Last crop box `[crop_il, crop_xl, crop_z]` uploaded to the GPU 3D texture (for automatic
    /// native LOD-0 crop streaming whenever the user narrows the 3D chair-cut/subvolume box).
    pub vol_uploaded_crop: Option<([f32; 2], [f32; 2], [f32; 2])>,
    /// Virtual `64³` brick coordinates `[bx, bz, bi]` currently streamed into the GPU brick pool
    /// for multi-GB surveys exceeding the single-texture `512³` / `64M`-voxel budget.
    pub vol_pool_resident: HashSet<[u32; 3]>,
    pub vol_pool_needs_reset: bool,

    // Attributes & colormaps
    pub primary_attrib: AttributeKind,
    pub overlay_attrib: AttributeKind,
    pub overlay_enabled: bool,
    pub primary_mapper: ColorMapper,
    pub overlay_mapper: ColorMapper,

    // Active slices cache
    pub inline_prim: Arc<SliceData>,
    pub crossline_prim: Arc<SliceData>,
    pub zslice_prim: Arc<SliceData>,
    pub inline_ovl: Option<Arc<SliceData>>,
    pub crossline_ovl: Option<Arc<SliceData>>,
    pub zslice_ovl: Option<Arc<SliceData>>,
    /// Tracks which primary slice axes currently hold a fast 2x `SEISBRK2` LOD-1 preview
    /// during interactive scrubbing so they auto-refine to full LOD-0 once motion pauses.
    pub slice_preview_lod_axes: [bool; 3],

    // User-added georeferenced 3D slice objects (multi-IL / multi-XL / multi-Z / attributes / geobodies)
    pub extra_slices: Vec<SceneSliceObject>,
    pub next_extra_slice_id: u64,
    pub dirty_extra_slices: bool,

    // GPU sync dirty flags
    pub dirty_luts: bool,
    pub dirty_geom: bool,
    pub dirty_inline: bool,
    pub dirty_crossline: bool,
    pub dirty_zslice: bool,
    pub dirty_volume_3d: bool,
    pub dirty_interp: bool,
    pub dirty_frame: bool,

    // Interpretation
    pub interaction_mode: InteractionMode,
    pub tracker_cfg: TrackerConfig,
    pub dip_guided_tracking: bool,
    pub horizons: Vec<Horizon3D>,
    pub active_horizon: usize,
    pub faults: Vec<FaultSurface>,
    pub active_fault: usize,
    pub point_sets: Vec<PointSet3D>,
    pub active_pointset: usize,
    pub polygons: Vec<Polygon3D>,
    pub active_polygon: usize,
    pub interp_grid: InterpGridRegion,
    pub show_interp_grid_box: bool,
    pub interp_grid_use_polygon_mask: bool,
    pub interp_grid_snap_after_interp: bool,
    pub interp_grid_smooth_passes: usize,
    pub grid_algo: seis_interp::GridAlgorithm,
    pub grid_scope: seis_interp::GridScope,
    pub grid_max_hole_size: usize,
    pub grid_search_radius: f32,
    pub grid_respect_faults: bool,
    pub grid_drag_start: Option<(SliceAxis, f32, f32, f32)>,
    pub wells: Vec<WellBore>,
    pub active_well: usize,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    /// Unified first-class geological structures (faults, salt diapirs, gas shows, horizons,
    /// channels, closures, or any custom geological tag) rendered & spotlighted on one canvas.
    pub structures: Vec<GeologicalStructure>,
    pub synthesis: GeologicalSynthesis,
    pub highlight: HighlightState,
    /// Unified transaction undo/redo stack covering both manual canvas edits and AI agent turns.
    pub undo_stack: WorkspaceUndoStack,
    /// Recent user canvas clicks / pinned spatial references auto-shared with the Agent Co-Pilot.
    pub recent_canvas_pins: Vec<String>,
    /// Live Agent activity overlay (HUD pill + optional 3D/2D scan ROI box).
    pub agent_activity: Option<AgentCanvasActivity>,
    pub last_horizon_oracle: Option<HorizonOracleReport>,
    pub last_well_tie_oracle: Option<WellTieReport>,
    pub last_rgt_oracle: Option<RgtOracleReport>,
    pub xplot_x_curve: String,
    pub xplot_y_curve: String,
    pub xplot_brush: Option<(f32, f32, f32, f32)>,
    pub xplot_dragging: bool,
    pub xplot_hover: Option<(String, f32, f32, f32)>,
    pub xplot_picker_axis: Option<u8>,
    pub xplot_brushed_z_range: Option<(f32, f32)>,

    // 2D Seismic Section Window state (Inline / Crossline / Z-Slice / Well Composite / Map Attr)
    pub section_2d_axis: SliceAxis,
    pub section_2d_show_wiggles: bool,
    pub section_2d_show_overlays: bool,
    pub section_2d_images: [Option<Arc<RenderImage>>; 3],
    pub section_2d_dirty_axes: [bool; 3],
    pub dirty_section_2d: bool,
    pub section_2d_hover: Option<(f32, f32, f32, f32)>,
    pub map_attr_image: Option<Arc<RenderImage>>,
    pub map_attr_cache_key: Option<(usize, usize, usize, u8, u64)>,
    pub map_attr_summary: String,
    pub map_attr_values: Option<(usize, usize, Vec<f32>, ColorMapper, String)>,
    pub rgb_dialog: RgbBlendDialogState,
    pub spectral_rgb_cache: Option<(usize, u64, SpectralRgbResult)>,
    pub well_section_image: Option<Arc<RenderImage>>,
    pub well_section_cache_key: Option<(usize, Vec<usize>)>,
    pub well_section_trace_coords: Vec<[f32; 2]>,
    pub well_section_markers: Vec<(String, f32, [f32; 4], Vec<(String, f32)>)>,
    pub scroll_2d_accum: f32,
    pub pan_2d_last_pos: Option<(usize, f32, f32)>,
    pub wheeler_image: Option<Arc<RenderImage>>,
    pub wheeler_cache_key: Option<(SliceAxis, usize, usize, usize, u8)>,
    pub wheeler_values: Option<(usize, usize, Vec<f32>, f32, f32)>,
    pub wheeler_cmap: ColormapPreset,
    pub wheeler_hover: Option<(usize, f32, f32)>,
    pub wheeler_last_hiatus: f32,
    pub wheeler_last_rgt_span: String,

    // Explicit Multi-Well Log View & Pinning state (zero presets — explicit unless pinned!)
    pub log_fixed_scale: bool,
    pub log_wavelet_hz: f32,
    pub log_hover_z: Option<f32>,
    pub log_scrubbing: bool,
    pub log_tie_cache: std::collections::HashMap<(usize, usize), Vec<f32>>,
    pub log_synth_cache: std::collections::HashMap<(usize, u32), Vec<f32>>,
    pub highlighted_log_curve: Option<(usize, usize)>,
    pub pinned_log_wells: Vec<usize>,
    pub pinned_log_tracks: Vec<String>,

    // Object Tree expand/selection state
    pub tree_open_structures: bool,
    pub tree_open_surveys: bool,
    pub tree_open_surfaces: bool,
    pub tree_open_faults: bool,
    pub tree_open_points: bool,
    pub tree_open_polygons: bool,
    pub tree_open_wells: bool,
    pub tree_open_geobodies: bool,
    pub tree_open_hypotheses: bool,
    pub tree_filter_compatible: bool,
    pub tree_search_query: String,
    pub tree_search_focused: bool,
    pub tree_expanded_pointsets: Vec<bool>,
    pub tree_context_menu: Option<(f32, f32, TreeContextTarget)>,
    pub tree_rename_target: Option<(TreeContextTarget, String)>,
    pub expanded_wells: Vec<bool>,
    pub selected_node: TreeSelection,

    // 2D Random line (lazily extracted on demand when Random Line view or export is opened)
    pub random_waypoints: Vec<[f32; 2]>,
    pub random_section: RandomLineSection,
    pub dirty_random_section: bool,
    pub random_image: Option<Arc<RenderImage>>,
    pub dirty_random_img: bool,

    // Layout & UI state (Agent-First Top Bar + Left Layers Rail + Object-Centric Inspector + Agent Co-Pilot)
    pub ribbon_tab: RibbonTab,
    pub inspector_view: InspectorView,
    pub ribbon_collapsed: bool,
    pub sidebar_open: bool,
    pub inspector_open: bool,
    #[allow(dead_code)]
    pub sidebar_tab: SidebarTab,
    pub drawer_open: bool,
    pub drawer_tab: DrawerTab,
    pub segy_mapping: SegyHeaderMapping,

    // 3D viewport & mouse interaction state
    pub camera: OrbitCamera,
    pub viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub frame_image: Option<Arc<RenderImage>>,
    pub last_logical_px: (u32, u32),
    pub resize_gen: u64,
    pub last_render_px: (u32, u32),
    pub last_render_ms: f32,
    pub last_compute_info: Option<(String, f32)>,
    pub viewport_cursor_xy: Option<(f32, f32)>,
    pub scroll_3d_accum: f32,
    pub pending_pick_down: Option<(gpui::Point<Pixels>, seis_render::SlicePickHit, bool)>,
    pub last_scale_pct: u8,
    pub last_was_preview: bool,
    pub last_interact_at: Option<Instant>,
    pub refine_task: Option<Task<()>>,
    pub hovered_hit: Option<SlicePickHit>,
    pub hovered_slice: Option<SliceRef>,
    pub hovered_voxel: Option<(SliceRef, usize, usize, usize)>,
    pub hovered_amp: Option<f32>,
    pub drag_action: Option<DragAction>,
    pub drag_accum_f: f32,
    pub last_mouse_pos: Option<Point<Pixels>>,
    pub rmb_down_pos: Option<Point<Pixels>>,
    pub context_menu_pos: Option<Point<Pixels>>,
    pub context_menu_hit: Option<SlicePickHit>,
    pub context_menu_slice: Option<SliceRef>,
    pub colorbar_dragging: bool,
    pub colorbar_last_y: f32,

    // Mojo Custom Kernel Studio & Hot-Reload state
    pub mojo_source_path: PathBuf,
    pub mojo_cli_path: Option<PathBuf>,
    pub native_cc_path: Option<String>,
    pub mojo_build_log: String,
    pub mojo_build_seq: u64,
    pub mojo_auto_watch: bool,
    pub mojo_last_mtime: Option<SystemTime>,
    pub mojo_watch_task: Option<Task<()>>,
    pub custom_kernel_params: Vec<[f32; 4]>,
    pub selected_custom_kernel: usize,
    pub last_benchmark: Option<BackendBenchmark>,
    pub original_volume_backup: Option<(Box<dyn VolumeStore>, String)>,
    pub baked_kernel_label: Option<String>,

    // Export Center, Quick-Start Guide, Command Palette & Undo Stack
    pub export_modal_open: bool,
    pub guide_modal_open: bool,
    pub cmd_palette_open: bool,
    pub cmd_palette_query: String,
    pub cmd_palette_selected: usize,
    pub project_menu_open: bool,
    pub display_menu_open: bool,
    pub new_window_menu_open: bool,
    pub palette_menu_open: bool,
    pub pick_undo_stack: Vec<PickUndoEntry>,
    pub pick_redo_stack: Vec<crate::export_hub::PickRedoEntry>,
    pub focus_handle: gpui::FocusHandle,
    pub project: ProjectWorkspace,
    pub project_created_unix: Option<u64>,
    pub recent_projects: Vec<RecentProjectEntry>,
    pub last_autosave_at: Option<Instant>,
    pub pending_autosave_recovery: bool,
    pub last_window_title: String,
    pub has_unsaved_changes: bool,
    pub allow_close_without_prompt: bool,
    pub is_shutting_down: bool,
    pub current_project_path: Option<PathBuf>,
    pub toast: Option<ToastMessage>,
    pub toast_dismiss_task: Option<Task<()>>,
    pub toast_timer_scheduled_at: Option<Instant>,
    pub pending_confirm: Option<PendingConfirm>,
    pub active_job: Option<ActiveBgJob>,
    pub next_job_id: u64,
    pub job_ticker_task: Option<Task<()>>,
    /// Unified operator catalog & multi-lane background job scheduler (`seis-ops` + `seis-runtime`).
    pub op_catalog: Arc<seis_runtime::RuntimeCatalog>,
    pub job_manager: seis_runtime::JobManager,
    pub pending_agent_replies: std::collections::HashMap<
        seis_runtime::JobId,
        (u64, std::sync::mpsc::SyncSender<seis_agent::LiveBridgeResponse>),
    >,
    pub jobs_popover_open: bool,
    pub op_backend_policy: seis_ops::BackendPolicy,
    pub mojo_plugin_id: Option<seis_ops::PluginId>,
    pub active_op_inspector_id: Option<seis_ops::OperatorId>,
    pub active_op_params: seis_ops::ParamMap,
    pub trace_fft_cache: Option<((usize, usize, usize), Vec<f32>, Vec<f32>)>,
    pub retrack_debounce_task: Option<Task<()>>,

    // 3D Seismic Flattening & RGT (Projects/flattener Hale / Wu 2022 + Mojo)
    pub flattener_env: Option<(PathBuf, PathBuf)>,
    pub flattener_params: FlattenerParams,
    pub flattener_running: bool,
    pub flattener_log: String,
    pub flattener_task: Option<Task<()>>,
    pub flattener_artifacts: Option<FlattenerArtifacts>,
    pub flatten_display_mode: FlattenDisplayMode,
    pub flatten_original_backup: Option<(Box<dyn VolumeStore>, String)>,

    // Closable multi-window visualization tabs + 2-Up tiling + resizable pane layout
    pub viz_tabs: Vec<VizWindow>,
    pub tab_caches: std::collections::HashMap<u64, TabRenderCache>,
    pub active_viz_tab: usize,
    pub secondary_viz_tab: Option<usize>,
    pub split_left_tab: Option<usize>,
    pub split_right_tab: Option<usize>,
    pub tile_split_mode: bool,
    pub next_viz_tab_id: u64,
    pub sidebar_width: f32,
    pub inspector_width: f32,
    pub drawer_height: f32,
    pub split_ratio: f32,
    pub active_resize: Option<PaneResizeHandle>,
    pub resize_start_px: f32,
    pub resize_start_val: f32,
    pub stage_width_px: Rc<Cell<f32>>,

    // Live Agent <-> GPUI Co-Presence IPC Bridge
    pub agent_bridge: Option<LiveBridgeHandle>,
    pub agent_socket_path: PathBuf,
    pub agent_read_only: bool,
    pub agent_read_only_flag: Arc<AtomicBool>,
    pub agent_modal_open: bool,
    pub agent_provenance: Vec<seis_agent::ProvenanceEntry>,
    pub agent_next_seq: u64,
    pub agent_ops_count: usize,
    pub expanded_hypotheses: HashSet<usize>,
    pub agent_chat: AgentChatState,
}

impl SeisWorkstation {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (worker, wake_rx) = RenderWorker::spawn();
        let renderer_err = worker.init_error.clone();

        // Cancel any in-progress mouse drags when the OS window loses or regains focus
        // (critical on Wayland/Hyprland, Windows, and macOS when switching windows mid-drag).
        cx.observe_window_activation(window, |this, window, cx| {
            let cleared = this.cancel_active_drags();
            if cleared || window.is_window_active() {
                this.mark_frame_dirty();
                cx.notify();
            }
        })
        .detach();

        // Spawn a zero-polling foreground task that wakes GPUI whenever the GPU thread finishes a frame.
        cx.spawn_in(window, async move |this, cx| {
            while wake_rx.recv().await.is_ok() {
                let updated = this.update_in(cx, |this, window, cx| {
                    this.consume_completed_frame(window, cx);
                });
                if updated.is_err() {
                    break;
                }
            }
        })
        .detach();

        // Spawn the unified multi-lane JobManager + default Operator Catalog (19 attributes + 2D surface + Tier-2 ops)
        let op_catalog = seis_runtime::build_default_catalog(None);
        let (job_manager, job_rx) = seis_runtime::JobManager::new();
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(ev) = job_rx.recv().await {
                let updated = this.update_in(cx, |this, window, cx| {
                    this.handle_job_event(ev, window, cx);
                });
                if updated.is_err() {
                    break;
                }
            }
        })
        .detach();

        // Spawn the zero-polling Live Agent <-> GPUI IPC Bridge on a per-user Unix socket
        let (bridge_handle, ipc_rx) = LiveBridgeHandle::spawn();
        let agent_socket_path = bridge_handle.socket_path.clone();
        cx.spawn_in(window, async move |this, cx| {
            while let Ok(call) = ipc_rx.recv().await {
                let updated = this.update_in(cx, |this, window, cx| {
                    this.handle_live_ipc_call(call, window, cx);
                });
                if updated.is_err() {
                    break;
                }
            }
        })
        .detach();

        let mut engine = AttributeEngine::default();
        let primary_attrib = AttributeKind::RawAmplitude;
        let overlay_attrib = AttributeKind::Similarity {
            il_stepout: 1,
            xl_stepout: 1,
            z_half_window: 6,
        };
        let tracker_cfg = TrackerConfig::default();

        // Automatically launch with the real open-source Netherlands Offshore F3 Block 3D survey
        // + 4 real LAS 2.0 wells when `data/f3/f3_netherlands_3d.sbrk` is present, falling back
        // gracefully to Synthetic Basin 3D otherwise.
        let (
            volume,
            primary_backing,
            storage_label,
            header_text,
            status_msg,
            il_idx,
            xl_idx,
            z_idx,
            horizons,
            faults,
            point_sets,
            wells,
            structures,
            synthesis,
        ): (
            Box<dyn VolumeStore>,
            VolumeBacking,
            String,
            String,
            String,
            usize,
            usize,
            usize,
            Vec<Horizon3D>,
            Vec<FaultSurface>,
            Vec<PointSet3D>,
            Vec<WellBore>,
            Vec<GeologicalStructure>,
            GeologicalSynthesis,
        ) = if let Some(f3) = crate::f3_dataset::try_load_f3_dataset() {
            (
                f3.volume,
                VolumeBacking::LinkedBricked { path: f3.sbrk_path },
                f3.storage_label,
                f3.header_text,
                f3.status_msg,
                f3.il_idx,
                f3.xl_idx,
                f3.z_idx,
                f3.horizons,
                f3.faults,
                f3.point_sets,
                f3.wells,
                f3.structures,
                f3.synthesis,
            )
        } else {
            let volume = generate_synthetic_volume(&SyntheticConfig::default());
            let survey = volume.survey().clone();
            let il_idx = survey.n_il() / 2;
            let xl_idx = survey.n_xl() / 2;
            let z_idx = (survey.n_z() as f32 * 0.53) as usize;

            let mut hor = Horizon3D::new(
                "Reservoir Top (MPE)",
                survey.n_il(),
                survey.n_xl(),
                [1.0, 0.78, 0.22, 0.96],
            );
            let brick_ref = volume.brick();
            let seed_il = (survey.n_il() as f32 * 0.38) as usize;
            let seed_xl = (survey.n_xl() as f32 * 0.45) as usize;
            let approx_z = survey.n_z() as f32 * 0.355;
            let snapped_z =
                HorizonTracker::snap_seed(brick_ref, seed_il, seed_xl, approx_z, &tracker_cfg);
            hor.seeds.push(SeedPoint {
                il_idx: seed_il,
                xl_idx: seed_xl,
                z_idx: snapped_z,
            });
            let initial_picks = HorizonTracker::track_from_seeds(brick_ref, &mut hor, &tracker_cfg);

            let mut hor2 = Horizon3D::new(
                "Deep Carbonate",
                survey.n_il(),
                survey.n_xl(),
                [0.35, 0.78, 1.0, 0.92],
            );
            let s2_z = HorizonTracker::snap_seed(
                brick_ref,
                seed_il,
                seed_xl,
                survey.n_z() as f32 * 0.73,
                &tracker_cfg,
            );
            hor2.seeds.push(SeedPoint {
                il_idx: seed_il,
                xl_idx: seed_xl,
                z_idx: s2_z,
            });
            let _ = HorizonTracker::track_from_seeds(brick_ref, &mut hor2, &tracker_cfg);
            hor2.visible = false;

            let wells = generate_synthetic_wells(&survey);
            let faults = vec![FaultSurface::new("Normal Fault-1", [0.95, 0.28, 0.72, 0.85])];
            let point_sets = generate_synthetic_pointsets(&survey);
            let mut st_hor = GeologicalStructure::new(
                1,
                "Reservoir Top (MPE)",
                "Horizon",
                [seed_il, seed_xl, snapped_z.round() as usize],
            );
            st_hor.color = hor.color;
            st_hor.roi_min = [0, 0, (snapped_z.round() as usize).saturating_sub(10)];
            st_hor.roi_max = [
                survey.n_il().saturating_sub(1),
                survey.n_xl().saturating_sub(1),
                ((snapped_z.round() as usize) + 10).min(survey.n_z().saturating_sub(1)),
            ];
            st_hor.summary = format!("Anticline reservoir reflector ({initial_picks} MPE traces).");
            st_hor.attach_member(GeometryRef::Horizon(hor.name.clone()));

            let status = format!(
                "Synthetic Basin 3D · MPE tracked {initial_picks} traces · {} wells · 3D/2D/Log views ready",
                wells.len()
            );
            (
                Box::new(volume),
                VolumeBacking::Memory,
                "RAM Cube".into(),
                default_synthetic_notes().into(),
                status,
                il_idx,
                xl_idx,
                z_idx,
                vec![hor, hor2],
                faults,
                point_sets,
                wells,
                vec![st_hor],
                GeologicalSynthesis::default(),
            )
        };

        let survey = volume.survey().clone();
        let project = ProjectWorkspace::create_scratch(format!("{} (Scratch)", survey.name))
            .unwrap_or_else(|_| {
                ProjectWorkspace::create_at(
                    std::env::temp_dir().join(format!("seistect_scratch_{}", std::process::id())),
                    Some("Untitled".into()),
                )
                .expect("create fallback scratch project")
            });
        let recent_projects = load_recent_projects();
        let primary_arc: Arc<dyn VolumeStore> = Arc::from(volume);
        let volumes = VolumeRegistry::new_with_backing(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            storage_label.clone(),
            "Survey Primary Seismic",
            primary_backing,
            primary_arc.clone(),
        );
        let volume: Box<dyn VolumeStore> = Box::new(SharedVolume(primary_arc));
        let st = volume.stats();
        let clip_b = ColorMapper::recommended_symmetric_clip(st.rms, st.p98_abs);
        let primary_mapper = ColorMapper {
            preset: ColormapPreset::PetrelRwb,
            clip_min: -clip_b,
            clip_max: clip_b,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
            gain_softness: 0.32,
        };
        let overlay_mapper = ColorMapper {
            preset: ColormapPreset::Coherence,
            clip_min: 0.25,
            clip_max: 0.98,
            symmetric: false,
            reverse: false,
            opacity: 0.85,
            gain_softness: 0.0,
        };

        let inline_prim =
            Arc::new(engine.get_slice(volume.as_ref(), &primary_attrib, SliceAxis::Inline, il_idx));
        let crossline_prim = Arc::new(engine.get_slice(
            volume.as_ref(),
            &primary_attrib,
            SliceAxis::Crossline,
            xl_idx,
        ));
        let zslice_prim =
            Arc::new(engine.get_slice(volume.as_ref(), &primary_attrib, SliceAxis::ZSlice, z_idx));

        let expanded_wells = vec![true; wells.len()];
        let random_waypoints = default_random_waypoints(&survey);
        let random_section = RandomLineSection::empty();

        // Open cleanly with live seismic slices + primary horizon visible immediately (never a blank black box!).
        let mut horizons = horizons;
        let mut faults = faults;
        let mut point_sets = point_sets;
        let mut wells = wells;
        for (i, h) in horizons.iter_mut().enumerate() {
            h.visible = i == 0;
        }
        for f in &mut faults {
            f.visible = true;
        }
        for p in &mut point_sets {
            p.visible = false;
        }
        for w in &mut wells {
            w.visible = false;
        }

        // Seed 3 default closable visualization tabs (live 3D Window 1, 2D Inline #1, explicit Well Logs)
        let well_curve_counts: Vec<usize> = wells.iter().map(|w| w.logs.len()).collect();
        let mut init_3d_vis = WindowVisibility::new_empty_3d(
            horizons.len(),
            faults.len(),
            point_sets.len(),
            &well_curve_counts,
        );
        init_3d_vis.show_inline = true;
        init_3d_vis.show_crossline = true;
        if let Some(first_h) = init_3d_vis.horizons.first_mut() {
            *first_h = true;
        }
        for fv in &mut init_3d_vis.faults {
            *fv = true;
        }
        let mut init_2d_vis = init_3d_vis.clone();
        init_2d_vis.show_crossline = false;
        let log_vis = WindowVisibility::new_explicit_logs(
            horizons.len(),
            faults.len(),
            point_sets.len(),
            &well_curve_counts,
        );
        let viz_tabs = vec![
            VizWindow::new_3d(1, 1, init_3d_vis),
            VizWindow::new_2d(2, 1, SliceAxis::Inline, init_2d_vis),
            VizWindow::new_logs(3, 1, "Well Logs", log_vis),
        ];

        let focus_handle = cx.focus_handle();
        window.focus(&focus_handle);

        let mut ws = Self {
            volumes,
            volume,
            storage_label,
            engine,
            worker,
            renderer_err,
            header_text,
            status_msg,
            il_idx,
            xl_idx,
            z_idx,
            z_exaggeration: 1.0,
            show_inline: true,
            show_crossline: true,
            show_zslice: false,
            show_bbox: true,
            smooth_interp: true,
            show_horizon_contours: true,
            contour_opacity: 0.30,
            show_slice_intersections: true,
            show_well_log_ribbons: true,
            vol_render: VolumeRenderParams::default(),
            vol_uploaded_crop: None,
            vol_pool_resident: HashSet::new(),
            vol_pool_needs_reset: false,
            primary_attrib,
            overlay_attrib,
            overlay_enabled: false,
            primary_mapper,
            overlay_mapper,
            inline_prim,
            crossline_prim,
            zslice_prim,
            inline_ovl: None,
            crossline_ovl: None,
            zslice_ovl: None,
            slice_preview_lod_axes: [false; 3],
            extra_slices: Vec::new(),
            next_extra_slice_id: 1,
            dirty_extra_slices: false,
            dirty_luts: true,
            dirty_geom: true,
            dirty_inline: true,
            dirty_crossline: true,
            dirty_zslice: true,
            dirty_volume_3d: true,
            dirty_interp: true,
            dirty_frame: true,
            interaction_mode: InteractionMode::Navigate,
            tracker_cfg,
            dip_guided_tracking: false,
            horizons,
            active_horizon: 0,
            faults,
            active_fault: 0,
            point_sets,
            active_pointset: 0,
            polygons: Vec::new(),
            active_polygon: 0,
            interp_grid: InterpGridRegion::full_survey(&survey),
            show_interp_grid_box: false,
            interp_grid_use_polygon_mask: false,
            interp_grid_snap_after_interp: true,
            interp_grid_smooth_passes: 1,
            grid_algo: seis_interp::GridAlgorithm::MinimumCurvature,
            grid_scope: seis_interp::GridScope::OnlyHoles,
            grid_max_hole_size: 2500,
            grid_search_radius: 48.0,
            grid_respect_faults: true,
            grid_drag_start: None,
            wells,
            active_well: 0,
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures,
            synthesis,
            highlight: HighlightState::default(),
            undo_stack: WorkspaceUndoStack::new(32),
            recent_canvas_pins: Vec::new(),
            agent_activity: None,
            last_horizon_oracle: None,
            last_well_tie_oracle: None,
            last_rgt_oracle: None,
            xplot_x_curve: "GR".into(),
            xplot_y_curve: "RHOB".into(),
            xplot_brush: None,
            xplot_dragging: false,
            xplot_hover: None,
            xplot_picker_axis: None,
            xplot_brushed_z_range: None,
            section_2d_axis: SliceAxis::Inline,
            section_2d_show_wiggles: false,
            section_2d_show_overlays: true,
            section_2d_images: [None, None, None],
            section_2d_dirty_axes: [true, true, true],
            dirty_section_2d: true,
            section_2d_hover: None,
            map_attr_image: None,
            map_attr_cache_key: None,
            map_attr_summary: String::new(),
            map_attr_values: None,
            rgb_dialog: RgbBlendDialogState::default(),
            spectral_rgb_cache: None,
            well_section_image: None,
            well_section_cache_key: None,
            well_section_trace_coords: Vec::new(),
            well_section_markers: Vec::new(),
            scroll_2d_accum: 0.0,
            pan_2d_last_pos: None,
            wheeler_image: None,
            wheeler_cache_key: None,
            wheeler_values: None,
            wheeler_cmap: ColormapPreset::SeismicRwb,
            wheeler_hover: None,
            wheeler_last_hiatus: 0.0,
            wheeler_last_rgt_span: String::new(),
            log_fixed_scale: true,
            log_wavelet_hz: 28.0,
            log_hover_z: None,
            log_scrubbing: false,
            log_tie_cache: std::collections::HashMap::new(),
            log_synth_cache: std::collections::HashMap::new(),
            highlighted_log_curve: None,
            pinned_log_wells: Vec::new(),
            pinned_log_tracks: Vec::new(),
            tree_open_structures: true,
            tree_open_surveys: true,
            tree_open_surfaces: true,
            tree_open_faults: true,
            tree_open_points: true,
            tree_open_polygons: true,
            tree_open_wells: true,
            tree_open_geobodies: true,
            tree_open_hypotheses: true,
            tree_filter_compatible: false,
            tree_search_query: String::new(),
            tree_search_focused: false,
            tree_expanded_pointsets: Vec::new(),
            tree_context_menu: None,
            tree_rename_target: None,
            expanded_wells,
            selected_node: TreeSelection::Survey,
            random_waypoints,
            random_section,
            dirty_random_section: true,
            random_image: None,
            dirty_random_img: true,
            ribbon_tab: RibbonTab::Home,
            inspector_view: InspectorView::Object,
            ribbon_collapsed: false,
            sidebar_open: true,
            inspector_open: false,
            sidebar_tab: SidebarTab::ObjectTree,
            drawer_open: false,
            drawer_tab: DrawerTab::TraceFft,
            segy_mapping: SegyHeaderMapping::default(),
            camera: OrbitCamera::default(),
            viewport_bounds: Rc::new(Cell::new(Bounds::default())),
            frame_image: None,
            last_logical_px: (0, 0),
            resize_gen: 0,
            last_render_px: (0, 0),
            last_render_ms: 0.0,
            last_compute_info: None,
            viewport_cursor_xy: None,
            scroll_3d_accum: 0.0,
            pending_pick_down: None,
            last_scale_pct: 100,
            last_was_preview: false,
            last_interact_at: None,
            refine_task: None,
            hovered_hit: None,
            hovered_slice: None,
            hovered_voxel: None,
            hovered_amp: None,
            drag_action: None,
            drag_accum_f: 0.0,
            last_mouse_pos: None,
            rmb_down_pos: None,
            context_menu_pos: None,
            context_menu_hit: None,
            context_menu_slice: None,
            colorbar_dragging: false,
            colorbar_last_y: 0.0,
            mojo_source_path: crate::mojo_studio::resolve_mojo_asset("mojo/seis_kernels.mojo"),
            mojo_cli_path: crate::mojo_studio::detect_mojo_cli(),
            native_cc_path: crate::mojo_studio::detect_native_cc(),
            mojo_build_log: String::new(),
            mojo_build_seq: 0,
            mojo_auto_watch: false,
            mojo_last_mtime: None,
            mojo_watch_task: None,
            custom_kernel_params: Vec::new(),
            selected_custom_kernel: 0,
            last_benchmark: None,
            original_volume_backup: None,
            baked_kernel_label: None,
            export_modal_open: false,
            guide_modal_open: false,
            cmd_palette_open: false,
            cmd_palette_query: String::new(),
            cmd_palette_selected: 0,
            project_menu_open: false,
            display_menu_open: false,
            new_window_menu_open: false,
            palette_menu_open: false,
            pick_undo_stack: Vec::new(),
            pick_redo_stack: Vec::new(),
            focus_handle,
            project,
            project_created_unix: None,
            recent_projects,
            last_autosave_at: None,
            pending_autosave_recovery: false,
            last_window_title: String::new(),
            has_unsaved_changes: false,
            allow_close_without_prompt: false,
            is_shutting_down: false,
            current_project_path: None,
            toast: None,
            toast_dismiss_task: None,
            toast_timer_scheduled_at: None,
            pending_confirm: None,
            active_job: None,
            next_job_id: 1,
            job_ticker_task: None,
            op_catalog,
            job_manager,
            pending_agent_replies: std::collections::HashMap::new(),
            jobs_popover_open: false,
            op_backend_policy: seis_ops::BackendPolicy::AutoFastest,
            mojo_plugin_id: None,
            active_op_inspector_id: None,
            active_op_params: seis_ops::ParamMap::new(),
            trace_fft_cache: None,
            retrack_debounce_task: None,
            flattener_env: detect_flattener_python(),
            flattener_params: FlattenerParams::default(),
            flattener_running: false,
            flattener_log: String::new(),
            flattener_task: None,
            flattener_artifacts: None,
            flatten_display_mode: FlattenDisplayMode::Original,
            flatten_original_backup: None,
            viz_tabs,
            tab_caches: std::collections::HashMap::new(),
            active_viz_tab: 0,
            secondary_viz_tab: Some(1),
            split_left_tab: Some(0),
            split_right_tab: Some(1),
            tile_split_mode: false,
            next_viz_tab_id: 4,
            sidebar_width: 248.0,
            inspector_width: 292.0,
            drawer_height: 230.0,
            split_ratio: 0.5,
            active_resize: None,
            resize_start_px: 0.0,
            resize_start_val: 0.0,
            stage_width_px: Rc::new(Cell::new(1000.0)),
            agent_bridge: Some(bridge_handle),
            agent_socket_path,
            agent_read_only: false,
            agent_read_only_flag: Arc::new(AtomicBool::new(false)),
            agent_modal_open: false,
            agent_provenance: Vec::new(),
            agent_next_seq: 1,
            agent_ops_count: 0,
            expanded_hypotheses: HashSet::new(),
            agent_chat: AgentChatState::new(window, cx),
        };
        if ws.agent_chat.open {
            ws.restart_agent_chat_backend(window, cx);
        }
        ws
    }

    pub fn set_agent_read_only(&mut self, read_only: bool) {
        self.agent_read_only = read_only;
        self.agent_read_only_flag
            .store(read_only, Ordering::SeqCst);
    }

    pub fn push_toast(&mut self, level: ToastLevel, msg: impl Into<String>) {
        let text = msg.into();
        self.status_msg = text.clone();
        self.toast = Some(ToastMessage {
            level,
            text,
            created_at: Instant::now(),
        });
    }

    pub fn request_confirm_or_run(
        &mut self,
        action: PendingConfirm,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let needs_confirm = match action {
            PendingConfirm::ClearHorizon(hi) => {
                self.horizons.get(hi).is_some_and(|h| h.pick_count() > 0 || !h.seeds.is_empty())
            }
            PendingConfirm::ClearFault(fi) => {
                self.faults.get(fi).is_some_and(|f| f.total_points() > 0)
            }
            PendingConfirm::ClearPolygon(pi) => {
                self.polygons.get(pi).is_some_and(|p| !p.vertices.is_empty())
            }
            PendingConfirm::LoadF3
            | PendingConfirm::LoadSynthetic
            | PendingConfirm::OpenSegy
            | PendingConfirm::OpenProject
            | PendingConfirm::QuitApp => self.has_unsaved_changes,
        };
        if needs_confirm {
            self.pending_confirm = Some(action);
        } else {
            self.execute_confirmed_action(action, window, cx);
        }
    }

    pub fn execute_confirmed_action(
        &mut self,
        action: PendingConfirm,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.pending_confirm = None;
        match action {
            PendingConfirm::LoadF3 => self.load_f3_real_dataset(),
            PendingConfirm::LoadSynthetic => self.reset_synthetic(),
            PendingConfirm::OpenSegy => self.open_segy_dialog(window, cx),
            PendingConfirm::OpenProject => self.open_project_dialog(),
            PendingConfirm::ClearHorizon(hi) => {
                if let Some(h) = self.horizons.get_mut(hi) {
                    let name = h.name.clone();
                    h.clear();
                    self.has_unsaved_changes = true;
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.push_toast(ToastLevel::Warning, format!("Cleared all picks on '{name}'"));
                }
            }
            PendingConfirm::ClearFault(fi) => {
                if let Some(f) = self.faults.get_mut(fi) {
                    let name = f.name.clone();
                    f.clear();
                    self.has_unsaved_changes = true;
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.push_toast(ToastLevel::Warning, format!("Cleared all sticks on '{name}'"));
                }
            }
            PendingConfirm::ClearPolygon(pi) => {
                if let Some(p) = self.polygons.get_mut(pi) {
                    let name = p.name.clone();
                    p.clear();
                    self.has_unsaved_changes = true;
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.push_toast(ToastLevel::Warning, format!("Cleared all vertices on '{name}'"));
                }
            }
            PendingConfirm::QuitApp => {
                self.allow_close_without_prompt = true;
                self.prepare_for_shutdown();
            }
        }
    }

    /// Deterministically tear down all background tasks, embedded agent subprocesses (ACP/MCP),
    /// live IPC sockets/discovery files, stale autosaves, and extra mmap handles prior to exit.
    ///
    /// Safe to call multiple times (idempotent) from `on_window_should_close`, `QuitApp`, and `Drop`.
    pub fn prepare_for_shutdown(&mut self) {
        if self.is_shutting_down {
            return;
        }
        self.is_shutting_down = true;

        // 1. Cancel any running background compute/flattener job & drop UI async tasks.
        self.job_manager.cancel_all();
        for (_, (req_id, reply_tx)) in self.pending_agent_replies.drain() {
            let _ = reply_tx.send(seis_agent::LiveBridgeResponse::err(
                req_id,
                "SeisTect desktop window is shutting down",
            ));
        }
        if let Some(job) = self.active_job.take() {
            job.cancel.store(true, Ordering::SeqCst);
        }
        self.flattener_task = None;
        self.flattener_running = false;
        self.mojo_watch_task = None;
        self.job_ticker_task = None;
        self.toast_dismiss_task = None;
        self.retrack_debounce_task = None;
        self.refine_task = None;
        self.agent_chat.event_task = None;

        // 2. Synchronously stop embedded ACP/Native agent backends and reap all child trees.
        self.agent_chat.backend = None;

        // 3. Close live IPC channel, wake the acceptor loop, and unlink the socket / endpoint file.
        self.agent_bridge = None;

        // 4. Clean up stale crash-recovery autosave on a clean exit with no unsaved edits.
        if !self.project.is_scratch() && !self.has_unsaved_changes {
            let _ = std::fs::remove_file(self.project.autosave_path());
        }

        // 5. Drop any backup volume handles declared after `self.project` so Windows `mmap`
        //    handles never block `ProjectWorkspace::drop()` from removing scratch directories.
        self.original_volume_backup = None;
        self.flatten_original_backup = None;
    }

    /// Request a clean application quit (prompts if there are unsaved changes).
    pub fn request_quit_app(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_unsaved_changes && !self.allow_close_without_prompt {
            self.pending_confirm = Some(PendingConfirm::QuitApp);
            cx.notify();
        } else {
            self.allow_close_without_prompt = true;
            self.prepare_for_shutdown();
            window.remove_window();
            cx.quit();
        }
    }

    pub fn tab_cache_mut(&mut self, tab_id: u64) -> &mut TabRenderCache {
        self.tab_caches.entry(tab_id).or_default()
    }

    pub fn invalidate_all_tab_2d_caches(&mut self) {
        self.map_attr_cache_key = None;
        self.wheeler_cache_key = None;
        for c in self.tab_caches.values_mut() {
            c.map_attr_cache_key = None;
            c.wheeler_cache_key = None;
        }
    }

    /// Cancel all in-progress interactive mouse drags/scrubs cleanly (used on window blur,
    /// tab switches, mouse-up-out, and MCP camera overrides).
    pub fn cancel_active_drags(&mut self) -> bool {
        let was_active = self.drag_action.is_some()
            || self.colorbar_dragging
            || self.pending_pick_down.is_some()
            || self.rmb_down_pos.is_some()
            || self.active_resize.is_some()
            || self.pan_2d_last_pos.is_some()
            || self.xplot_dragging
            || self.log_scrubbing
            || self.grid_drag_start.is_some();
        self.drag_action = None;
        self.colorbar_dragging = false;
        self.pending_pick_down = None;
        self.rmb_down_pos = None;
        self.last_mouse_pos = None;
        self.active_resize = None;
        self.pan_2d_last_pos = None;
        self.xplot_dragging = false;
        self.log_scrubbing = false;
        self.grid_drag_start = None;
        self.last_interact_at = None;
        was_active
    }

    /// Persist `self.camera` into the currently active tab if it is a `Scene3D` window.
    pub fn sync_camera_to_active_3d_tab(&mut self) {
        if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
            && tab.kind == VizWindowKind::Scene3D
        {
            tab.camera = Some(self.camera.clone());
        }
    }

    /// Persist `self.camera` into the active 3D tab (or all open 3D tabs when a non-3D tab is
    /// currently focused, e.g. during MCP 2-Up orchestration).
    pub fn sync_camera_to_3d_tabs(&mut self) {
        if self.active_viz_kind() == Some(VizWindowKind::Scene3D) {
            self.sync_camera_to_active_3d_tab();
        } else {
            let cam = self.camera.clone();
            for tab in &mut self.viz_tabs {
                if tab.kind == VizWindowKind::Scene3D {
                    tab.camera = Some(cam.clone());
                }
            }
        }
    }

    pub fn mark_frame_dirty(&mut self) {
        self.dirty_frame = true;
        for tab in &self.viz_tabs {
            self.tab_caches.entry(tab.id).or_default().dirty_frame = true;
        }
        for c in self.tab_caches.values_mut() {
            c.dirty_frame = true;
        }
    }

    pub fn record_compute_duration(&mut self, label: impl Into<String>, elapsed_ms: f32) {
        self.last_compute_info = Some((label.into(), elapsed_ms.max(0.0)));
    }

    pub fn note_interactive_motion(&mut self) {
        self.last_interact_at = Some(Instant::now());
        self.mark_frame_dirty();
    }

    pub fn consume_completed_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let frames = self.worker.take_completed_all();
        if frames.is_empty() {
            return;
        }
        let active_tab_id = self.active_viz_window().map(|t| t.id);
        let mut any_applied = false;
        for done in frames {
            let cache = self.tab_caches.entry(done.tab_id).or_default();
            if done.resize_gen < cache.resize_gen {
                cx.drop_image(done.image, Some(window));
                continue;
            }
            if let Some(old_img) = cache.frame_image.replace(done.image.clone()) {
                cx.drop_image(old_img, Some(window));
            }
            if active_tab_id == Some(done.tab_id) || active_tab_id.is_none() {
                self.frame_image = Some(done.image);
                self.last_render_px = (done.width, done.height);
                self.last_render_ms = done.render_ms;
                self.last_scale_pct = done.scale_pct;
                self.last_was_preview = done.is_preview;
            }
            any_applied = true;
        }
        if any_applied {
            cx.notify();
        }
    }

    pub fn is_actively_interacting(&self) -> bool {
        if self.drag_action.is_some() || self.colorbar_dragging {
            return true;
        }
        self.last_interact_at
            .is_some_and(|t| t.elapsed() < Duration::from_millis(120))
    }

    /// Dispatch dirty GPU uploads and a per-tab render job to the background GPU thread without blocking UI!
    /// Uses fast 65% adaptive resolution scaling during drags/scrolls, then auto-refines to 100% HiDPI.
    pub fn ensure_rendered_frame_for_tab(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.renderer_err.is_some() {
            return;
        }
        let Some(tab) = self.viz_tabs.get(tab_idx).cloned() else {
            return;
        };
        let tab_id = tab.id;
        let is_active_tab = tab_idx == self.active_viz_tab;

        let (bounds, prev_logical, has_img, tab_dirty) = {
            let cache = self.tab_caches.entry(tab_id).or_default();
            (
                cache.viewport_bounds.get(),
                cache.last_logical_px,
                cache.frame_image.is_some(),
                cache.dirty_frame,
            )
        };
        if is_active_tab {
            self.viewport_bounds.set(bounds);
        }

        let scale = window.scale_factor();
        let full_w = ((f32::from(bounds.size.width) * scale).round() as u32).clamp(64, 3840);
        let full_h = ((f32::from(bounds.size.height) * scale).round() as u32).clamp(64, 2160);

        if full_w <= 64 && full_h <= 64 && has_img {
            return;
        }
        let size_changed = prev_logical != (full_w, full_h);
        let global_dirty = self.dirty_frame
            || self.dirty_luts
            || self.dirty_inline
            || self.dirty_crossline
            || self.dirty_zslice
            || self.dirty_extra_slices
            || self.dirty_interp
            || self.dirty_geom;
        if !tab_dirty && !global_dirty && !size_changed && has_img {
            return;
        }

        let resize_gen = {
            let cache = self.tab_caches.entry(tab_id).or_default();
            if size_changed {
                cache.resize_gen = cache.resize_gen.wrapping_add(1);
            }
            cache.last_logical_px = (full_w, full_h);
            cache.dirty_frame = false;
            cache.resize_gen
        };
        if is_active_tab {
            self.last_logical_px = (full_w, full_h);
            self.resize_gen = resize_gen;
            self.dirty_frame = false;
        }

        let mut delta = GpuSyncDelta::default();

        if self.dirty_luts {
            delta.luts = Some((self.primary_mapper.clone(), self.overlay_mapper.clone()));
            self.dirty_luts = false;
            self.dirty_random_img = true;
            self.dirty_section_2d = true;
        }
        if self.dirty_inline {
            delta.inline = Some((self.inline_prim.clone(), self.inline_ovl.clone()));
            self.dirty_inline = false;
        }
        if self.dirty_crossline {
            delta.crossline = Some((self.crossline_prim.clone(), self.crossline_ovl.clone()));
            self.dirty_crossline = false;
        }
        if self.dirty_zslice {
            delta.zslice = Some((self.zslice_prim.clone(), self.zslice_ovl.clone()));
            self.dirty_zslice = false;
        }
        if self.dirty_extra_slices {
            let uploads = self
                .extra_slices
                .iter()
                .map(|sl| ExtraSliceUpload {
                    id: sl.id,
                    axis: sl.axis,
                    index: sl.index,
                    data: sl.data.clone(),
                    mapper: sl.mapper.clone(),
                    border_color: sl.border_color,
                    visible: sl.visible,
                })
                .collect();
            delta.extra_slices = Some(ExtraSlicesUpload {
                survey: self.volume.survey().clone(),
                z_exaggeration: self.z_exaggeration,
                slices: uploads,
            });
            self.dirty_extra_slices = false;
        }
        let tab_show_cloud = if is_active_tab {
            self.vol_render.enabled
        } else {
            tab.vis.show_cloud
        };
        let is_preview = is_active_tab && self.is_actively_interacting();
        let cur_crop = (
            self.vol_render.crop_il,
            self.vol_render.crop_xl,
            self.vol_render.crop_z,
        );
        let crop_changed = self.vol_uploaded_crop.is_none_or(|prev| {
            (prev.0[0] - cur_crop.0[0]).abs() > 0.008
                || (prev.0[1] - cur_crop.0[1]).abs() > 0.008
                || (prev.1[0] - cur_crop.1[0]).abs() > 0.008
                || (prev.1[1] - cur_crop.1[1]).abs() > 0.008
                || (prev.2[0] - cur_crop.2[0]).abs() > 0.008
                || (prev.2[1] - cur_crop.2[1]).abs() > 0.008
        });
        if tab_show_cloud && (self.dirty_volume_3d || (!is_preview && crop_changed)) {
            delta.volume_3d = Some(self.build_volume_3d_request());
            self.vol_uploaded_crop = Some(cur_crop);
            self.vol_pool_resident.clear();
            self.vol_pool_needs_reset = true;
            self.dirty_volume_3d = false;
        }
        let (show_il, show_xl, show_zs) = if is_active_tab {
            (self.show_inline, self.show_crossline, self.show_zslice)
        } else {
            (tab.vis.show_inline, tab.vis.show_crossline, tab.vis.show_zslice)
        };
        if self.dirty_geom && self.show_slice_intersections {
            self.dirty_interp = true;
        }
        if self.dirty_interp {
            let active_agent_roi = self.active_agent_scan_roi();
            let geom = build_interp_geometry_studio(
                self.volume.survey(),
                self.z_exaggeration,
                &self.horizons,
                self.tracker_cfg.max_fault_tear_samples,
                &self.faults,
                &self.wells,
                &self.point_sets,
                &self.geobodies,
                &self.polygons,
                self.show_interp_grid_box.then_some(self.interp_grid),
                &self.structures,
                &self.highlight,
                MeshBuildOptions {
                    active_slices: Some(([self.il_idx, self.xl_idx, self.z_idx], [show_il, show_xl, show_zs])),
                    show_slice_intersections: self.show_slice_intersections,
                    show_well_log_ribbons: self.show_well_log_ribbons,
                    agent_scan_roi: active_agent_roi,
                },
            );
            let mesh_verts = geom
                .mesh_vertices
                .into_iter()
                .map(|v| MeshVertex {
                    pos: v.pos,
                    normal: v.normal,
                    color: v.color,
                })
                .collect();
            let line_verts = geom
                .line_vertices
                .into_iter()
                .map(|v| LineVertex {
                    pos: v.pos,
                    color: v.color,
                })
                .collect();
            delta.interp = Some(InterpUpload {
                mesh_verts,
                mesh_indices: geom.mesh_indices,
                line_verts,
            });
            self.dirty_interp = false;
        }
        if self.dirty_geom {
            delta.geometry = Some(GeometryUpload {
                survey: self.volume.survey().clone(),
                il_idx: self.il_idx,
                xl_idx: self.xl_idx,
                z_idx: self.z_idx,
                z_exaggeration: self.z_exaggeration,
            });
            self.dirty_geom = false;
        }

        let active_slice_ref = if is_active_tab {
            match self.drag_action {
                Some(DragAction::SlideSlice { target, .. }) => Some(target),
                _ => self.hovered_slice,
            }
        } else {
            None
        };
        let highlighted_slice = match active_slice_ref {
            Some(SliceRef::Primary(axis)) => Some(axis),
            _ => None,
        };
        let highlighted_extra_slice = match active_slice_ref {
            Some(SliceRef::Extra(id)) => Some(id),
            _ => None,
        };

        let (target_w, target_h, scale_pct) = if is_preview {
            let pw = ((full_w as f32 * 0.65).round() as u32).max(128);
            let ph = ((full_h as f32 * 0.65).round() as u32).max(128);
            (pw, ph, 65u8)
        } else {
            (full_w, full_h, 100u8)
        };

        let mut vol_params = self.vol_render.clone();
        vol_params.enabled = tab_show_cloud;
        vol_params.survey_half = self.volume.survey().scene_half_extents(self.z_exaggeration);
        if is_preview && vol_params.enabled {
            vol_params.steps = vol_params.steps.min(140);
            vol_params.tricubic = false;
        }

        let tab_camera = if is_active_tab {
            self.camera.clone()
        } else {
            tab.camera.clone().unwrap_or_else(|| self.camera.clone())
        };

        let mut vol_pool_has_more = false;
        if tab_show_cloud && !is_preview {
            if self.needs_virtual_brick_pool() {
                if let Some((req, has_more)) =
                    self.build_virtual_brick_pool_request(&tab_camera, 6)
                {
                    delta.brick_pool = Some(req);
                    vol_pool_has_more = has_more;
                }
            } else if self.vol_pool_needs_reset || !self.vol_pool_resident.is_empty() {
                delta.clear_brick_pool = true;
                self.vol_pool_resident.clear();
                self.vol_pool_needs_reset = false;
            }
        }

        let params = RenderFrameParams {
            camera: tab_camera,
            show_inline: show_il,
            show_crossline: show_xl,
            show_zslice: show_zs,
            show_bbox: self.show_bbox,
            smooth_interp: self.smooth_interp,
            highlighted_slice,
            highlighted_extra_slice,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            overlay_enabled: self.overlay_enabled,
            volume: vol_params,
            show_horizon_contours: self.show_horizon_contours,
            contour_opacity: self.contour_opacity,
            background: [0.04, 0.05, 0.07],
        };

        self.worker.submit(
            delta,
            RenderJob {
                tab_id,
                width: target_w,
                height: target_h,
                scale_pct,
                is_preview,
                resize_gen,
                params,
            },
        );

        // Schedule automatic crisp 100% HiDPI + LOD-0 slice & virtual brick refinement pass!
        let has_preview_lod = self.slice_preview_lod_axes.iter().any(|&v| v);
        if is_preview || has_preview_lod || vol_pool_has_more {
            self.refine_task = Some(cx.spawn_in(window, async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(145))
                    .await;
                let _ = this.update_in(cx, |this, _window, cx| {
                    if !this.is_actively_interacting() {
                        for (i, ax) in [SliceAxis::Inline, SliceAxis::Crossline, SliceAxis::ZSlice]
                            .into_iter()
                            .enumerate()
                        {
                            if this.slice_preview_lod_axes[i] {
                                this.refresh_slice(ax);
                            }
                        }
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                });
            }));
        } else if is_active_tab {
            self.refine_task = None;
        }
    }

    pub fn ensure_section_2d_image_for(
        &mut self,
        axis: SliceAxis,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Arc<RenderImage>> {
        if self.dirty_section_2d {
            self.section_2d_dirty_axes = [true, true, true];
            self.dirty_section_2d = false;
        }
        let slot = match axis {
            SliceAxis::Inline => 0,
            SliceAxis::Crossline => 1,
            SliceAxis::ZSlice => 2,
        };
        if !self.section_2d_dirty_axes[slot] && self.section_2d_images[slot].is_some() {
            return self.section_2d_images[slot].clone();
        }
        let (prim, ovl) = match axis {
            SliceAxis::Inline => (&self.inline_prim, self.inline_ovl.as_ref()),
            SliceAxis::Crossline => (&self.crossline_prim, self.crossline_ovl.as_ref()),
            SliceAxis::ZSlice => (&self.zslice_prim, self.zslice_ovl.as_ref()),
        };

        let sw = prim.width.max(1);
        let sh = prim.height.max(1);
        // Petrel-grade separable Bicubic Catmull-Rom upsampling for crisp, smooth 2D seismic sections
        let (w_usize, h_usize, prim_vals, ovl_vals) = if self.smooth_interp && sw >= 4 && sh >= 4 {
            let dw = if sw < 420 { (sw * 2).min(960) } else { sw.min(1400) };
            let dh = if sh < 420 { (sh * 2).min(960) } else { sh.min(1200) };
            let p_up = if dw != sw || dh != sh {
                resample_slice_bicubic(&prim.values, sw, sh, dw, dh)
            } else {
                prim.values.clone()
            };
            let o_up = if self.overlay_enabled {
                ovl.map(|ov| {
                    if dw != ov.width || dh != ov.height {
                        resample_slice_bicubic(&ov.values, ov.width.max(1), ov.height.max(1), dw, dh)
                    } else {
                        ov.values.clone()
                    }
                })
            } else {
                None
            };
            (dw, dh, p_up, o_up)
        } else {
            (
                sw,
                sh,
                prim.values.clone(),
                if self.overlay_enabled {
                    ovl.map(|ov| ov.values.clone())
                } else {
                    None
                },
            )
        };

        let w = w_usize as u32;
        let h = h_usize as u32;
        let p_lut = self.primary_mapper.build_lut_256();
        let o_lut = self.overlay_mapper.build_lut_256();
        let o_op = self.overlay_mapper.opacity;

        let mut bgra = vec![0u8; (w * h * 4) as usize];
        let mapper = &self.primary_mapper;
        let ovl_enabled = self.overlay_enabled;
        let o_mapper = &self.overlay_mapper;
        rayon::prelude::ParallelIterator::for_each(
            rayon::prelude::IndexedParallelIterator::enumerate(
                rayon::prelude::ParallelSliceMut::par_chunks_exact_mut(bgra.as_mut_slice(), 4),
            ),
            |(idx, px)| {
                let v = prim_vals[idx];
                let t = mapper.normalize_value(v);
                let mut rgb = p_lut[((t * 255.0).round() as usize).min(255)];

                if ovl_enabled
                    && let Some(ref ov) = ovl_vals
                    && let Some(&ov_val) = ov.get(idx)
                {
                    let ot = o_mapper.normalize_value(ov_val);
                    let ocol = o_lut[((ot * 255.0).round() as usize).min(255)];
                    let a = (ocol[3] as f32 / 255.0) * o_op;
                    for ch in 0..3 {
                        rgb[ch] = ((rgb[ch] as f32) * (1.0 - a) + (ocol[ch] as f32) * a)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
                px[0] = rgb[2];
                px[1] = rgb[1];
                px[2] = rgb[0];
                px[3] = 255;
            },
        );

        if let Some(buf) = RgbaImage::from_raw(w, h, bgra) {
            let new_img = Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
            if let Some(old) = self.section_2d_images[slot].replace(new_img) {
                cx.drop_image(old, Some(window));
            }
            self.section_2d_dirty_axes[slot] = false;
        }
        self.section_2d_images[slot].clone()
    }

    pub fn open_2d_window_for(&mut self, axis: SliceAxis) {
        self.selected_node = TreeSelection::Slice(axis);
        if axis == SliceAxis::ZSlice {
            if let Some(pos) = self
                .viz_tabs
                .iter()
                .position(|t| t.kind == VizWindowKind::Map2D)
            {
                self.focus_viz_tab(pos);
            } else {
                self.add_map_tab();
            }
            self.dirty_section_2d = true;
            self.status_msg = "Focused 2D Map (Z-Slice) tab".into();
        } else {
            if let Some(pos) = self
                .viz_tabs
                .iter()
                .position(|t| t.kind == VizWindowKind::Section2D && t.section_axis == axis)
            {
                self.focus_viz_tab(pos);
            } else {
                self.add_2d_tab(axis);
            }
            self.dirty_section_2d = true;
            self.status_msg = format!("Focused 2D {} tab", axis.label());
        }
    }

    pub fn open_log_view_for(&mut self, well_idx: usize, curve_idx: Option<usize>) {
        if well_idx < self.wells.len() {
            self.active_well = well_idx;
            self.highlighted_log_curve = curve_idx.map(|ci| (well_idx, ci));
            self.selected_node = match curve_idx {
                Some(ci) => TreeSelection::WellLog(well_idx, ci),
                None => TreeSelection::Well(well_idx),
            };
            // Focus an existing Well Log tab (or open a fresh explicit one)
            if let Some(pos) = self
                .viz_tabs
                .iter()
                .position(|t| t.kind == VizWindowKind::WellLogs)
            {
                self.focus_viz_tab(pos);
            } else {
                self.add_log_tab();
            }
            let tab_idx = self.active_viz_tab;
            // Explicitly turn ON the requested well (applying pinned tracks if any)
            self.set_well_in_log_tab(tab_idx, well_idx, true);
            // If user clicked a specific curve, explicitly enable that exact curve too!
            if let Some(ci) = curve_idx
                && let Some(tab) = self.viz_tabs.get_mut(tab_idx)
                && let Some(curves) = tab.vis.well_log_curves.get_mut(well_idx)
                && let Some(slot) = curves.get_mut(ci)
            {
                *slot = true;
            }
            self.status_msg = format!("Explicitly added {} to Well Log window", self.wells[well_idx].name);
        }
    }

    pub fn add_new_horizon(&mut self) {
        let s = self.volume.survey();
        let n = self.horizons.len() + 1;
        let palette = [
            [1.0, 0.78, 0.22, 0.96],
            [0.35, 0.78, 1.0, 0.94],
            [0.32, 0.92, 0.56, 0.94],
            [0.98, 0.45, 0.62, 0.94],
            [0.74, 0.54, 1.0, 0.94],
        ];
        let col = palette[(n - 1) % palette.len()];
        self.horizons
            .push(Horizon3D::new(format!("Horizon-{n}"), s.n_il(), s.n_xl(), col));
        self.active_horizon = self.horizons.len() - 1;
        self.normalize_all_window_vis();
        self.selected_node = TreeSelection::Horizon(self.active_horizon);
        self.status_msg = format!(
            "Created Horizon-{n} — enable 'Seed' mode in toolbar when ready to pick seeds"
        );
        self.dirty_interp = true;
        self.dirty_frame = true;
    }

    pub fn pick_point_at(&mut self, il_f: f32, xl_f: f32, z_f: f32) {
        let s = self.volume.survey().clone();
        let il = (il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let z = (z_f.round() as usize).min(s.n_z().saturating_sub(1));
        let amp = self.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0);

        if self.point_sets.is_empty() {
            self.point_sets
                .push(PointSet3D::new("Picked Points", [0.22, 0.95, 0.88, 1.0]));
            self.active_pointset = 0;
            self.normalize_all_window_vis();
        }
        let ps_idx = self.active_pointset;
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.point_sets.get_mut(ps_idx)
        {
            *slot = true;
        }
        if let Some(ps) = self.point_sets.get_mut(ps_idx) {
            ps.visible = true;
            let idx = ps.points.len() + 1;
            ps.add_point(il_f, xl_f, z_f, format!("Pick-{idx}"), amp);
            self.pick_undo_stack
                .push(PickUndoEntry::PointPick(self.active_pointset));
            self.pick_redo_stack.clear();
            self.has_unsaved_changes = true;
            self.status_msg = format!(
                "Added Pick-{idx} to '{}' (IL {}, XL {}, Z {:.0}{}, Amp {:+.3})",
                ps.name,
                s.inline.value_at(il),
                s.crossline.value_at(xl),
                s.z.value_at(z),
                s.z_domain.unit_label(),
                amp
            );
            self.dirty_interp = true;
            self.dirty_frame = true;
        }
    }

    pub fn export_active_pointset_dialog(&mut self) {
        let Some(ps) = self.point_sets.get(self.active_pointset) else {
            return;
        };
        let suggested = format!("{}.txt", ps.name.replace(' ', "_"));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("ASCII Points", &["txt", "csv", "xyz"])
            .save_file()
        {
            let content = ps.export_ascii(self.volume.survey());
            match std::fs::write(&path, content) {
                Ok(()) => self.status_msg = format!("Exported '{}' to {}", ps.name, path.display()),
                Err(e) => self.status_msg = format!("PointSet export failed: {e}"),
            }
        }
    }

    /// Extract the seismic trace sampled along a wellbore's 3D trajectory for well-to-seismic tie!
    pub fn extract_well_seismic_trace(&self, well_idx: usize) -> Vec<f32> {
        let Some(well) = self.wells.get(well_idx) else {
            return Vec::new();
        };
        let s = self.volume.survey();
        let max_il = s.n_il().saturating_sub(1);
        let max_xl = s.n_xl().saturating_sub(1);
        let max_z = s.n_z().saturating_sub(1);

        let mut out = Vec::with_capacity(well.trajectory.len());
        for pt in &well.trajectory {
            let il = (pt[0].round().max(0.0) as usize).min(max_il);
            let xl = (pt[1].round().max(0.0) as usize).min(max_xl);
            let z = (pt[2].round().max(0.0) as usize).min(max_z);
            let v = self.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0);
            out.push(v);
        }
        out
    }

    pub fn ensure_random_section(&mut self) {
        if self.dirty_random_section || self.random_section.trace_coords.is_empty() {
            self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
            self.dirty_random_section = false;
            self.dirty_random_img = true;
        }
    }

    pub fn ensure_random_line_image(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.ensure_random_section();
        if !self.dirty_random_img && self.random_image.is_some() {
            return;
        }
        let s = &self.random_section.slice;
        let sw = s.width.max(1);
        let sh = s.height.max(1);
        let (dw, dh, vals) = if self.smooth_interp && sw >= 4 && sh >= 4 {
            let dw = if sw < 420 { (sw * 2).min(900) } else { sw.min(1200) };
            let dh = if sh < 420 { (sh * 2).min(760) } else { sh.min(1000) };
            if dw != sw || dh != sh {
                (dw, dh, resample_slice_bicubic(&s.values, sw, sh, dw, dh))
            } else {
                (sw, sh, s.values.clone())
            }
        } else {
            (sw, sh, s.values.clone())
        };
        let w = dw as u32;
        let h = dh as u32;
        let lut = self.primary_mapper.build_lut_256();

        // Build BGRA bytes in parallel directly for GPUI RenderImage
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        let mapper = &self.primary_mapper;
        rayon::prelude::ParallelIterator::for_each(
            rayon::prelude::IndexedParallelIterator::enumerate(
                rayon::prelude::ParallelSliceMut::par_chunks_exact_mut(bgra.as_mut_slice(), 4),
            ),
            |(idx, px)| {
                let t = mapper.normalize_value(vals[idx]);
                let c = lut[((t * 255.0).round() as usize).min(255)];
                px[0] = c[2];
                px[1] = c[1];
                px[2] = c[0];
                px[3] = 255;
            },
        );
        if let Some(buf) = RgbaImage::from_raw(w, h, bgra) {
            let new_img = Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
            if let Some(old) = self.random_image.replace(new_img) {
                cx.drop_image(old, Some(window));
            }
            self.dirty_random_img = false;
        }
    }

    pub fn slice_index(&self, axis: SliceAxis) -> usize {
        match axis {
            SliceAxis::Inline => self.il_idx,
            SliceAxis::Crossline => self.xl_idx,
            SliceAxis::ZSlice => self.z_idx,
        }
    }

    pub fn slice_max_index(&self, axis: SliceAxis) -> usize {
        let s = self.volume.survey();
        match axis {
            SliceAxis::Inline => s.n_il().saturating_sub(1),
            SliceAxis::Crossline => s.n_xl().saturating_sub(1),
            SliceAxis::ZSlice => s.n_z().saturating_sub(1),
        }
    }

    pub fn set_slice_index(&mut self, axis: SliceAxis, idx: usize) {
        let clamped = idx.min(self.slice_max_index(axis));
        let changed = match axis {
            SliceAxis::Inline => {
                let c = self.il_idx != clamped;
                self.il_idx = clamped;
                c
            }
            SliceAxis::Crossline => {
                let c = self.xl_idx != clamped;
                self.xl_idx = clamped;
                c
            }
            SliceAxis::ZSlice => {
                let c = self.z_idx != clamped;
                self.z_idx = clamped;
                c
            }
        };
        if changed {
            self.refresh_slice(axis);
            self.dirty_geom = true;
            self.dirty_frame = true;
        }
    }

    pub fn nudge_slice(&mut self, axis: SliceAxis, delta: isize) {
        let cur = self.slice_index(axis) as isize;
        let max = self.slice_max_index(axis) as isize;
        let next = (cur + delta).clamp(0, max) as usize;
        self.set_slice_index(axis, next);
    }

    pub fn refresh_slice(&mut self, axis: SliceAxis) {
        self.refresh_slice_inner(axis, false);
    }

    fn refresh_slice_inner(&mut self, axis: SliceAxis, force_lod_preview: bool) {
        let s = self.volume.survey();
        let total_voxels = s.n_il().saturating_mul(s.n_xl()).saturating_mul(s.n_z());
        let use_lod_preview = (force_lod_preview || self.is_actively_interacting())
            && !self.overlay_enabled
            && matches!(self.primary_attrib, AttributeKind::RawAmplitude)
            && self.volume.lod_count() > 1
            && total_voxels >= 8_000_000;
        let idx = self.slice_index(axis);
        let prim = if use_lod_preview {
            Arc::new(self.volume.read_slice_lod(axis, idx, 1))
        } else {
            Arc::new(
                self.engine
                    .get_slice(self.volume.as_ref(), &self.primary_attrib, axis, idx),
            )
        };
        let ovl = self.overlay_enabled.then(|| {
            Arc::new(
                self.engine
                    .get_slice(self.volume.as_ref(), &self.overlay_attrib, axis, idx),
            )
        });
        self.slice_preview_lod_axes[axis as usize] = use_lod_preview;
        match axis {
            SliceAxis::Inline => {
                self.inline_prim = prim;
                self.inline_ovl = ovl;
                self.dirty_inline = true;
            }
            SliceAxis::Crossline => {
                self.crossline_prim = prim;
                self.crossline_ovl = ovl;
                self.dirty_crossline = true;
            }
            SliceAxis::ZSlice => {
                self.zslice_prim = prim;
                self.zslice_ovl = ovl;
                self.dirty_zslice = true;
            }
        }
        self.dirty_frame = true;
        self.section_2d_dirty_axes[axis as usize] = true;
    }

    pub fn refresh_all_slices(&mut self) {
        self.refresh_slice(SliceAxis::Inline);
        self.refresh_slice(SliceAxis::Crossline);
        self.refresh_slice(SliceAxis::ZSlice);
        if !self.extra_slices.is_empty() {
            self.refresh_all_extra_slices();
        }
    }

    /// Instant LOD-1 initial slice load for large multi-GB bricked cubes (auto-refined to native
    /// LOD-0 on the next `refine_task` tick so the UI renders immediately without hitching).
    pub fn refresh_all_slices_fast(&mut self) {
        let s = self.volume.survey();
        let total_voxels = s.n_il().saturating_mul(s.n_xl()).saturating_mul(s.n_z());
        let fast_lod = self.volume.lod_count() > 1 && total_voxels >= 32_000_000;
        self.refresh_slice_inner(SliceAxis::Inline, fast_lod);
        self.refresh_slice_inner(SliceAxis::Crossline, fast_lod);
        self.refresh_slice_inner(SliceAxis::ZSlice, fast_lod);
        if !self.extra_slices.is_empty() {
            self.refresh_all_extra_slices();
        }
    }

    pub fn auto_clip_primary(&mut self) {
        let s = &self.inline_prim;
        if self.primary_attrib.is_symmetric() {
            let b = ColorMapper::recommended_symmetric_clip(s.rms, s.p98_abs);
            self.primary_mapper.symmetric = true;
            self.primary_mapper.clip_min = -b;
            self.primary_mapper.clip_max = b;
        } else {
            self.primary_mapper.symmetric = false;
            self.primary_mapper.clip_min = s.min;
            self.primary_mapper.clip_max = s.max.max(s.min + 1e-5);
        }
        self.dirty_frame = true;
        self.dirty_random_img = true;
        self.dirty_section_2d = true;
    }

    pub fn set_primary_colormap(&mut self, preset: ColormapPreset) {
        self.primary_mapper.preset = preset;
        self.dirty_luts = true;
        self.dirty_section_2d = true;
        self.dirty_random_img = true;
        self.well_section_cache_key = None;
        self.dirty_frame = true;
        self.status_msg = format!("Color palette -> {}", preset.name());
    }

    pub fn auto_clip_overlay(&mut self) {
        if let Some(s) = &self.inline_ovl {
            if matches!(self.overlay_attrib, AttributeKind::Similarity { .. }) {
                self.overlay_mapper.symmetric = false;
                self.overlay_mapper.clip_min = 0.25;
                self.overlay_mapper.clip_max = 0.98;
            } else if self.overlay_attrib.is_symmetric() {
                let b = s.p98_abs.max(1e-5);
                self.overlay_mapper.symmetric = true;
                self.overlay_mapper.clip_min = -b;
                self.overlay_mapper.clip_max = b;
            } else {
                self.overlay_mapper.symmetric = false;
                self.overlay_mapper.clip_min = s.min;
                self.overlay_mapper.clip_max = s.max.max(s.min + 1e-5);
            }
            self.dirty_frame = true;
        }
    }

    pub fn load_volume(
        &mut self,
        volume: Box<dyn VolumeStore>,
        storage_label: impl Into<String>,
        header_text: String,
        status: String,
    ) {
        self.load_volume_with_backing(
            volume,
            storage_label,
            VolumeBacking::Memory,
            header_text,
            status,
        );
    }

    pub fn load_volume_with_backing(
        &mut self,
        volume: Box<dyn VolumeStore>,
        storage_label: impl Into<String>,
        backing: VolumeBacking,
        header_text: String,
        status: String,
    ) {
        let label = storage_label.into();
        let survey = volume.survey().clone();
        let arc_vol: Arc<dyn VolumeStore> = Arc::from(volume);
        self.volumes.reset_primary_with_backing(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            label.clone(),
            "Loaded Survey",
            backing,
            arc_vol.clone(),
        );
        self.volume = Box::new(SharedVolume(arc_vol));
        self.storage_label = label;
        self.original_volume_backup = None;
        self.baked_kernel_label = None;
        self.flattener_artifacts = None;
        self.flatten_original_backup = None;
        self.flatten_display_mode = FlattenDisplayMode::Original;
        self.engine.invalidate();
        let survey = self.volume.survey().clone();
        self.il_idx = survey.n_il() / 2;
        self.xl_idx = survey.n_xl() / 2;
        self.z_idx = survey.n_z() / 2;
        self.header_text = header_text;
        self.status_msg = status;
        self.horizons = vec![Horizon3D::new(
            "Horizon-1",
            survey.n_il(),
            survey.n_xl(),
            [1.0, 0.78, 0.22, 0.96],
        )];
        self.active_horizon = 0;
        self.faults = vec![FaultSurface::new("Fault-1", [0.95, 0.28, 0.72, 0.85])];
        self.active_fault = 0;
        self.point_sets = vec![PointSet3D::new("Picked Points", [0.22, 0.95, 0.88, 1.0])];
        self.active_pointset = 0;
        self.polygons.clear();
        self.active_polygon = 0;
        self.interp_grid = InterpGridRegion::full_survey(&survey);
        self.show_interp_grid_box = false;
        self.extra_slices.clear();
        self.dirty_extra_slices = true;
        self.pick_undo_stack.clear();
        self.pick_redo_stack.clear();
        self.has_unsaved_changes = false;
        self.current_project_path = None;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.trace_fft_cache = None;
        self.wheeler_cache_key = None;
        self.wheeler_values = None;
        self.invalidate_all_tab_2d_caches();
        self.tab_caches.clear();
        self.normalize_all_window_vis();
        self.random_waypoints = default_random_waypoints(&survey);
        self.dirty_random_section = true;
        self.dirty_random_img = true;
        self.dirty_section_2d = true;
        self.refresh_all_slices_fast();
        self.auto_clip_primary();
        self.dirty_luts = true;
        self.dirty_geom = true;
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.dirty_interp = true;
        self.dirty_frame = true;
    }

    /// Build a zero-I/O request for the GPU worker thread to load and upload the 3D volume cloud
    /// (LOD-2 whole survey or native LOD-0 ROI crop) completely off the UI thread.
    pub fn build_volume_3d_request(&self) -> Volume3dRequest {
        Volume3dRequest {
            store: self.volumes.active().store.clone(),
            crop_il: self.vol_render.crop_il,
            crop_xl: self.vol_render.crop_xl,
            crop_z: self.vol_render.crop_z,
        }
    }

    /// Returns `true` when the currently visible 3D volume crop exceeds the single-texture
    /// native LOD-0 budget (`512` per axis / `64M` voxels) and should stream native `64³`
    /// padded bricks via the GPU `VirtualBrickPool` + 3D page table.
    pub fn needs_virtual_brick_pool(&self) -> bool {
        const MAX_CLOUD_VOXELS: usize = 67_108_864;
        const MAX_SINGLE_AXIS: usize = 512;
        let s = self.volume.survey();
        let n_il = s.n_il().max(1);
        let n_xl = s.n_xl().max(1);
        let n_z = s.n_z().max(1);

        let cil = self.vol_render.crop_il;
        let cxl = self.vol_render.crop_xl;
        let cz = self.vol_render.crop_z;
        let roi_il = (((cil[1] - cil[0]).clamp(0.02, 1.0) * n_il as f32).ceil() as usize).max(1);
        let roi_xl = (((cxl[1] - cxl[0]).clamp(0.02, 1.0) * n_xl as f32).ceil() as usize).max(1);
        let roi_z = (((cz[1] - cz[0]).clamp(0.02, 1.0) * n_z as f32).ceil() as usize).max(1);
        let roi_vox = roi_il.saturating_mul(roi_xl).saturating_mul(roi_z);
        roi_vox > MAX_CLOUD_VOXELS
            || roi_il > MAX_SINGLE_AXIS
            || roi_xl > MAX_SINGLE_AXIS
            || roi_z > MAX_SINGLE_AXIS
    }

    /// Select up to `max_bricks` closest-to-camera native LOD-0 `68³` brick coordinates on the UI
    /// thread (pure math, zero disk I/O) and dispatch the actual brick reads to `RenderWorker`.
    pub fn build_virtual_brick_pool_request(
        &mut self,
        camera: &OrbitCamera,
        max_bricks: usize,
    ) -> Option<(BrickPoolStreamRequest, bool)> {
        let s = self.volume.survey();
        let dims = [s.n_xl().max(1), s.n_z().max(1), s.n_il().max(1)];
        let pool_cap = (DEFAULT_POOL_SLOT_GRID[0] as usize)
            * (DEFAULT_POOL_SLOT_GRID[1] as usize)
            * (DEFAULT_POOL_SLOT_GRID[2] as usize);
        if self.vol_pool_resident.len() >= pool_cap {
            return None;
        }

        let sh = s.scene_half_extents(self.z_exaggeration);
        let eye = camera.eye();
        let camera_uvw = [
            ((eye.x / sh.x.max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0),
            (0.5 - (eye.y / sh.y.max(1e-4)) * 0.5).clamp(0.0, 1.0),
            ((eye.z / sh.z.max(1e-4)) * 0.5 + 0.5).clamp(0.0, 1.0),
        ];
        let crop_min_uvw = [
            self.vol_render.crop_xl[0].clamp(0.0, 0.99),
            self.vol_render.crop_z[0].clamp(0.0, 0.99),
            self.vol_render.crop_il[0].clamp(0.0, 0.99),
        ];
        let crop_max_uvw = [
            self.vol_render.crop_xl[1].clamp(0.01, 1.0),
            self.vol_render.crop_z[1].clamp(0.01, 1.0),
            self.vol_render.crop_il[1].clamp(0.01, 1.0),
        ];

        let remaining_cap = pool_cap.saturating_sub(self.vol_pool_resident.len());
        let want = max_bricks.min(remaining_cap);
        let candidates = select_visible_bricks_by_priority(
            dims,
            crop_min_uvw,
            crop_max_uvw,
            camera_uvw,
            &self.vol_pool_resident,
            want + 1,
        );
        if candidates.is_empty() {
            return None;
        }
        let has_more = candidates.len() > want && remaining_cap > want;
        let coords: Vec<[u32; 3]> = candidates[..candidates.len().min(want)].to_vec();
        for &coord in &coords {
            self.vol_pool_resident.insert(coord);
        }

        let reset = std::mem::take(&mut self.vol_pool_needs_reset);
        Some((
            BrickPoolStreamRequest {
                store: self.volumes.active().store.clone(),
                survey_dims: dims,
                reset,
                coords,
            },
            has_more,
        ))
    }

    pub fn set_volume_opacity_mode(&mut self, mode: VolumeOpacityMode) {
        self.vol_render.opacity_mode = mode;
        if !self.vol_render.enabled {
            self.vol_render.enabled = true;
            self.sync_runtime_into_active_tab();
        }
        self.status_msg = format!("3D Volume Mode: {}", mode.label());
        self.mark_frame_dirty();
    }

    pub fn cycle_volume_opacity_mode(&mut self) {
        let next = self.vol_render.opacity_mode.cycle_next();
        self.set_volume_opacity_mode(next);
    }

    pub fn toggle_volume_tricubic(&mut self) {
        self.vol_render.tricubic = !self.vol_render.tricubic;
        self.status_msg = format!(
            "3D Volume Filtering: {}",
            if self.vol_render.tricubic {
                "8-Fetch Tricubic B-Spline (C²)"
            } else {
                "Hardware Trilinear"
            }
        );
        self.mark_frame_dirty();
    }

    pub fn reset_volume_crop(&mut self) {
        self.vol_render.crop_il = [0.0, 1.0];
        self.vol_render.crop_xl = [0.0, 1.0];
        self.vol_render.crop_z = [0.0, 1.0];
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.status_msg = "Reset 3D volume crop bounds to full survey".into();
        self.mark_frame_dirty();
    }

    pub fn retrack_active_horizon(&mut self) {
        if self.active_horizon >= self.horizons.len() {
            return;
        }
        if self.horizons[self.active_horizon].seeds.is_empty() {
            self.horizons[self.active_horizon].z_grid.fill(f32::NAN);
            self.dirty_interp = true;
            self.dirty_frame = true;
            return;
        }
        let use_dip = self.dip_guided_tracking;
        if use_dip && self.volumes.get_by_role(VolumeRole::DipInline).is_none() {
            // Auto-compute GST dip volumes silently without switching away from the active seismic volume
            let active_before = self.volumes.active_id();
            self.compute_and_register_dip_volumes();
            self.select_volume(active_before);
        }
        let survey = self.volume.survey().clone();
        let brick = self.volume.read_brick(survey.full_sampling());
        let dip_pair = if use_dip {
            match (
                self.volumes.get_by_role(VolumeRole::DipInline),
                self.volumes.get_by_role(VolumeRole::DipCrossline),
            ) {
                (Some(dil), Some(dxl)) => Some((
                    dil.store.read_brick(survey.full_sampling()),
                    dxl.store.read_brick(survey.full_sampling()),
                )),
                _ => None,
            }
        } else {
            None
        };

        let t0 = Instant::now();
        let hor = &mut self.horizons[self.active_horizon];
        let count = if let Some((dil, dxl)) = &dip_pair {
            HorizonTracker::track_from_seeds_dip_guided_with_faults(
                &brick,
                dil,
                dxl,
                hor,
                &self.faults,
                &self.tracker_cfg,
            )
        } else {
            HorizonTracker::track_from_seeds_with_faults(
                &brick,
                hor,
                &self.faults,
                &self.tracker_cfg,
            )
        };
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mode_lbl = if dip_pair.is_some() {
            "Dip-Guided MPE"
        } else {
            "MPE"
        };
        self.status_msg = format!(
            "{mode_lbl} Horizon '{}' tracked {} traces from {} seed(s) in {elapsed_ms:.1} ms",
            hor.name,
            count,
            hor.seeds.len()
        );
        self.record_compute_duration(format!("{mode_lbl} Track"), elapsed_ms);
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.dirty_frame = true;
    }

    /// Petrel-style **"Make Surface"** on the active horizon: despikes cycle-skips and runs
    /// fault-aware Convergent Minimum Curvature / Tensioned Biharmonic Gridding (`∇⁴z = 0`)
    /// so tracking holes disappear cleanly while preserving dome curvature & fault scarps!
    pub fn make_active_horizon_surface(&mut self) {
        if self.active_horizon >= self.horizons.len() {
            return;
        }
        self.push_undo_checkpoint("Make Surface (Biharmonic)", None);
        let survey = self.volume.survey().clone();
        let brick = self.volume.read_brick(survey.full_sampling());
        let before = self.horizons[self.active_horizon].pick_count();
        let max_radius = (survey.n_il().max(survey.n_xl()) / 3).clamp(16, 48);
        let t0 = Instant::now();
        let after = HorizonTracker::make_surface(
            &brick,
            &mut self.horizons[self.active_horizon],
            &self.faults,
            &self.tracker_cfg,
            max_radius,
            false,
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let hname = self.horizons[self.active_horizon].name.clone();
        let filled = after.saturating_sub(before);
        self.has_unsaved_changes = true;
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.mark_frame_dirty();
        self.record_compute_duration("Make Surface", ms);
        self.push_toast(
            ToastLevel::Success,
            format!("Make Surface '{hname}': sealed {filled} holes -> {after} traces in {ms:.0} ms"),
        );
    }

    /// Run OpendTect/Petrel-grade fault-aware horizon gridding asynchronously on a background
    /// worker with live `0–100%` footer progress bar and cooperative Cancel support.
    pub fn run_grid_horizon_async(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.active_horizon >= self.horizons.len() {
            self.push_toast(ToastLevel::Warning, "No active horizon to grid");
            return;
        }
        let hi = self.active_horizon;
        let mut hor = self.horizons[hi].clone();
        if hor.pick_count() == 0 {
            self.push_toast(ToastLevel::Warning, "Active horizon has no picks to grid");
            return;
        }
        let cfg = seis_interp::HorizonGridConfig {
            algorithm: self.grid_algo,
            scope: self.grid_scope,
            max_hole_size: Some(self.grid_max_hole_size),
            max_search_radius: self.grid_search_radius,
            tension: 0.25,
            idw_power: 2.0,
            respect_faults: self.grid_respect_faults,
            max_fault_tear: self.tracker_cfg.max_fault_tear_samples,
            despike_before: true,
            smooth_passes: 0,
            snap_to_seismic: false,
            snap_event: self.tracker_cfg.event,
        };
        let survey = self.volume.survey().clone();
        let faults = self.faults.clone();
        let poly_mask = if self.interp_grid_use_polygon_mask {
            self.polygons.get(self.active_polygon).cloned()
        } else {
            None
        };
        let label = format!("Gridding '{}' ({})", hor.name, cfg.algorithm.label());
        let (job_id, cancel) = self.begin_bg_job(label, window, cx);
        let progress = self.active_job_progress(job_id);
        let (tx, rx) = async_channel::bounded::<
            Result<(Horizon3D, seis_interp::HorizonGridReport), String>,
        >(1);
        let cancel_bg = cancel.clone();
        std::thread::spawn(move || {
            let res = seis_interp::grid_horizon(
                &mut hor,
                &survey,
                &faults,
                poly_mask.as_ref(),
                None,
                &cfg,
                Some(cancel_bg.as_ref()),
                progress.as_deref(),
            )
            .map(|rep| (hor, rep));
            let _ = tx.send_blocking(res);
        });
        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(res) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    match res {
                        Ok((new_h, rep)) => {
                            this.push_undo_checkpoint(
                                format!("Grid '{}' ({})", rep.horizon_name, rep.algorithm),
                                None,
                            );
                            if hi < this.horizons.len() {
                                this.horizons[hi] = new_h;
                            }
                            this.has_unsaved_changes = true;
                            this.record_compute_duration("Grid Horizon", rep.elapsed_ms);
                            this.map_attr_cache_key = None;
                            this.dirty_interp = true;
                            this.dirty_section_2d = true;
                            this.section_2d_dirty_axes = [true, true, true];
                            this.invalidate_all_tab_2d_caches();
                            this.mark_frame_dirty();
                            this.push_toast(
                                ToastLevel::Success,
                                format!(
                                    "Gridded '{}' ({}): +{} cells -> {:.1}% cov ({} fault barriers, {:.0} ms)",
                                    rep.horizon_name,
                                    rep.algorithm,
                                    rep.cells_filled,
                                    rep.coverage_after_pct,
                                    rep.active_fault_barriers,
                                    rep.elapsed_ms
                                ),
                            );
                        }
                        Err(e) => {
                            this.push_toast(ToastLevel::Error, format!("Horizon gridding failed: {e}"));
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Compute 3D fault-horizon cutoffs across all visible faults for the active horizon and
    /// materialize closed Fault Heave Polygons into `self.polygons`.
    pub fn compute_fault_cutoffs_for_active_horizon(&mut self) {
        let Some(hor) = self.horizons.get(self.active_horizon).cloned() else {
            self.push_toast(ToastLevel::Warning, "No active horizon selected");
            return;
        };
        let survey = self.volume.survey().clone();
        let mut added = 0usize;
        let mut summary_parts = Vec::new();
        for flt in &self.faults {
            if !flt.visible {
                continue;
            }
            if let Some(c) = seis_interp::intersect_fault_with_horizon(flt, &hor, &survey) {
                summary_parts.push(format!(
                    "{} ({}, throw {:.0} {})",
                    c.fault_name,
                    c.fault_style,
                    c.mean_throw_z,
                    survey.z_domain.unit_label()
                ));
                if let Some(poly) = c.to_polygon_3d(flt.color) {
                    let pname = poly.name.clone();
                    if let Some(slot) = self
                        .polygons
                        .iter_mut()
                        .find(|p| p.name.eq_ignore_ascii_case(&pname))
                    {
                        *slot = poly;
                    } else {
                        self.polygons.push(poly);
                    }
                    added += 1;
                }
            }
        }
        if added > 0 {
            self.has_unsaved_changes = true;
            self.normalize_all_window_vis();
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.mark_frame_dirty();
            self.push_toast(
                ToastLevel::Success,
                format!("Extracted {added} fault cutoff(s): {}", summary_parts.join(" · ")),
            );
        } else {
            self.push_toast(
                ToastLevel::Info,
                format!("No visible 3D fault planes intersect '{}'", hor.name),
            );
        }
    }

    /// Global **Dip-Guided Surface Solver** on the active horizon: auto-computes GST dip cubes if needed
    /// and solves the weighted dip-integration PDE from seeds + faults -> 100% hole-free smooth surface!
    pub fn solve_active_horizon_dip_surface(&mut self) {
        if self.active_horizon >= self.horizons.len() {
            return;
        }
        if self.horizons[self.active_horizon].seeds.is_empty() {
            self.push_toast(
                ToastLevel::Warning,
                "Drop at least 1 seed on the active horizon (Shift+Click) first.",
            );
            return;
        }
        self.push_undo_checkpoint("Dip-Guided Surface", None);
        if self.volumes.get_by_role(VolumeRole::DipInline).is_none() {
            let active_before = self.volumes.active_id();
            self.compute_and_register_dip_volumes();
            self.select_volume(active_before);
        }
        let survey = self.volume.survey().clone();
        let brick = self.volume.read_brick(survey.full_sampling());
        let Some((dil, dxl)) = self
            .volumes
            .get_by_role(VolumeRole::DipInline)
            .zip(self.volumes.get_by_role(VolumeRole::DipCrossline))
            .map(|(a, b)| {
                (
                    a.store.read_brick(survey.full_sampling()),
                    b.store.read_brick(survey.full_sampling()),
                )
            })
        else {
            self.make_active_horizon_surface();
            return;
        };
        let t0 = Instant::now();
        let cnt = HorizonTracker::solve_surface_from_dip(
            &brick,
            &dil,
            &dxl,
            &mut self.horizons[self.active_horizon],
            &self.faults,
            &self.tracker_cfg,
            true,
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let hname = self.horizons[self.active_horizon].name.clone();
        self.has_unsaved_changes = true;
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.mark_frame_dirty();
        self.record_compute_duration("Dip Surface", ms);
        self.push_toast(
            ToastLevel::Success,
            format!("Dip Surface '{hname}': {cnt} hole-free traces solved in {ms:.0} ms"),
        );
    }

    /// Cycle Petrel-style 3D surface coloring on horizon `hi` (`Depth -> Amplitude -> Dip -> Azimuth -> Solid`).
    pub fn cycle_horizon_color_mode(&mut self, hi: usize) {
        if hi >= self.horizons.len() {
            return;
        }
        let next = self.horizons[hi].effective_color_mode().cycle_next();
        self.horizons[hi].color_mode = next;
        self.horizons[hi].color_by_depth = next == seis_interp::HorizonColorMode::DepthSpectrum;
        if next == seis_interp::HorizonColorMode::AmplitudeDraped {
            let s = self.volume.survey().clone();
            let brick = self.volume.read_brick(s.full_sampling());
            self.horizons[hi].refresh_draped_amplitude(&brick);
        }
        let hname = self.horizons[hi].name.clone();
        self.dirty_interp = true;
        self.mark_frame_dirty();
        self.status_msg = format!("Horizon '{hname}' shading -> {}", next.label());
    }

    /// Debounced horizon retrack for interactive parameter sliders (e.g., Fault Stop Strictness)
    /// so dragging stays at 60 FPS and full 3D MPE runs once the user pauses for 120 ms.
    pub fn schedule_retrack_active_horizon_debounced(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.retrack_debounce_task = Some(cx.spawn_in(window, async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(120))
                .await;
            let _ = this.update_in(cx, |this, _, cx| {
                this.retrack_active_horizon();
                cx.notify();
            });
        }));
    }

    /// Compute and cache 3-frequency GSD Spectral Decomposition RGB volumes using the user's
    /// explicit `rgb_dialog` configuration (input volume, carrier frequencies, cycles, phase, mode).
    pub fn ensure_spectral_rgb_cache(&mut self) -> Option<&SpectralRgbResult> {
        let vid = self.rgb_dialog.input_volume_id;
        let phash = self.rgb_dialog.gsd_volume_hash();
        let needs = self
            .spectral_rgb_cache
            .as_ref()
            .is_none_or(|(cached_id, cached_hash, _)| *cached_id != vid.0 || *cached_hash != phash);
        if needs {
            let entry = self
                .volumes
                .get(vid)
                .cloned()
                .unwrap_or_else(|| self.volumes.active().clone());
            let s = entry.store.survey().clone();
            let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
            let t0 = Instant::now();
            let res = compute_gsd_rgb(
                &brick,
                s.z.step.max(1.0),
                self.rgb_dialog.freqs_hz,
                self.rgb_dialog.cycles,
                self.rgb_dialog.phase_deg,
                self.rgb_dialog.gsd_mode,
                self.rgb_dialog.max_filter_len,
                &mut self.engine,
            );
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            self.record_compute_duration("GSD 3-Freq RGB", elapsed_ms);
            self.spectral_rgb_cache = Some((vid.0, phash, res));
        }
        self.spectral_rgb_cache.as_ref().map(|(_, _, r)| r)
    }

    pub fn pick_horizon_seed_at_hit(&mut self, hit: SlicePickHit) {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let brick = self.volume.read_brick(s.full_sampling());
        let snapped = HorizonTracker::snap_seed(&brick, il, xl, hit.z_f, &self.tracker_cfg);
        let h_idx = self.active_horizon;
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.horizons.get_mut(h_idx)
        {
            *slot = true;
        }
        if let Some(hor) = self.horizons.get_mut(h_idx) {
            hor.visible = true;
            hor.seeds.push(SeedPoint {
                il_idx: il,
                xl_idx: xl,
                z_idx: snapped,
            });
            self.pick_undo_stack
                .push(PickUndoEntry::HorizonSeed(h_idx));
            self.pick_redo_stack.clear();
            self.has_unsaved_changes = true;
        }
        self.retrack_active_horizon();
    }

    pub fn add_new_fault(&mut self) {
        let idx = self.faults.len() + 1;
        let palette: &[[f32; 4]] = &[
            [0.95, 0.28, 0.72, 0.85],
            [0.98, 0.45, 0.25, 0.85],
            [0.76, 0.45, 0.98, 0.85],
            [0.35, 0.85, 0.95, 0.85],
        ];
        let color = palette[(idx - 1) % palette.len()];
        self.faults.push(FaultSurface::new(format!("Fault-{idx}"), color));
        self.active_fault = self.faults.len() - 1;
        self.normalize_all_window_vis();
        self.dirty_interp = true;
        self.dirty_frame = true;
        self.status_msg = format!("Created Fault-{idx}");
    }

    pub fn pick_fault_at_hit(&mut self, hit: SlicePickHit) {
        let f_idx = self.active_fault.min(self.faults.len().saturating_sub(1));
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.faults.get_mut(f_idx)
        {
            *slot = true;
        }
        if let Some(flt) = self.faults.get_mut(f_idx) {
            flt.visible = true;
            flt.add_pick(hit.il_f, hit.xl_f, hit.z_f);
            self.pick_undo_stack.push(PickUndoEntry::FaultPick(f_idx));
            self.pick_redo_stack.clear();
            self.has_unsaved_changes = true;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.dirty_frame = true;
            self.status_msg = format!(
                "Picked '{}' point on {} ({} total pts)",
                flt.name,
                hit.axis.label(),
                flt.total_points()
            );
        }
    }

    pub fn add_new_polygon(&mut self, category: impl Into<String>) {
        let idx = self.polygons.len() + 1;
        let palette: &[[f32; 4]] = &[
            [0.22, 0.85, 0.96, 0.92],
            [0.98, 0.62, 0.22, 0.92],
            [0.34, 0.90, 0.56, 0.92],
            [0.95, 0.36, 0.68, 0.92],
            [0.76, 0.52, 1.00, 0.92],
            [0.98, 0.84, 0.24, 0.92],
        ];
        let color = palette[(idx - 1) % palette.len()];
        let cat = category.into();
        let name = format!("Polygon-{idx}");
        self.polygons.push(Polygon3D::new(name.clone(), cat, color));
        let active_p = self.polygons.len() - 1;
        self.active_polygon = active_p;
        self.normalize_all_window_vis();
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.polygons.get_mut(active_p)
        {
            *slot = true;
        }
        self.has_unsaved_changes = true;
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.mark_frame_dirty();
        self.status_msg = format!("Created {name} — click on any 3D slice or 2D section/map to place vertices");
    }

    pub fn pick_polygon_vertex_at(&mut self, il_f: f32, xl_f: f32, z_f: f32) {
        if self.polygons.is_empty() {
            self.add_new_polygon("General");
        }
        let p_idx = self.active_polygon.min(self.polygons.len().saturating_sub(1));
        self.active_polygon = p_idx;
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.polygons.get_mut(p_idx)
        {
            *slot = true;
        }
        let survey = self.volume.survey().clone();
        let added = if let Some(poly) = self.polygons.get_mut(p_idx) {
            poly.visible = true;
            poly.add_vertex(il_f, xl_f, z_f);
            let m = poly.metrics(&survey);
            Some((poly.name.clone(), m.vertex_count, m.area_km2))
        } else {
            None
        };
        if let Some((name, vcount, area_km2)) = added {
            self.pick_undo_stack.push(PickUndoEntry::PolygonVertex(p_idx));
            self.pick_redo_stack.clear();
            self.has_unsaved_changes = true;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.mark_frame_dirty();
            self.status_msg = format!(
                "Polygon '{name}' · {vcount} vertices · area {area_km2:.4} km² (Enter to finish & start new)"
            );
        }
    }

    pub fn finish_or_new_polygon(&mut self) {
        let p_idx = self.active_polygon.min(self.polygons.len().saturating_sub(1));
        if let Some(poly) = self.polygons.get_mut(p_idx)
            && !poly.vertices.is_empty()
        {
            poly.closed = true;
            let cat = poly.category.clone();
            let prev_name = poly.name.clone();
            let count = poly.vertices.len();
            self.add_new_polygon(cat);
            self.status_msg = format!("Closed '{prev_name}' ({count} pts) & started new polygon");
        }
    }

    pub fn set_interp_grid_from_active_polygon(&mut self) {
        let survey = self.volume.survey().clone();
        let Some((poly_name, reg_opt)) = self
            .polygons
            .get(self.active_polygon)
            .map(|p| (p.name.clone(), InterpGridRegion::from_polygon(p, &survey, 8)))
        else {
            self.push_toast(ToastLevel::Warning, "No polygon available");
            return;
        };
        let Some(reg) = reg_opt else {
            self.push_toast(ToastLevel::Warning, format!("Polygon '{poly_name}' has no vertices"));
            return;
        };
        self.interp_grid = InterpGridRegion {
            il_step: self.interp_grid.il_step,
            xl_step: self.interp_grid.xl_step,
            ..reg
        };
        self.show_interp_grid_box = true;
        self.interp_grid_use_polygon_mask = true;
        self.dirty_interp = true;
        self.mark_frame_dirty();
        self.push_toast(
            ToastLevel::Info,
            format!(
                "Interp grid set from '{poly_name}': IL[{}..{}] XL[{}..{}] Z[{}..{}]",
                self.interp_grid.il_min,
                self.interp_grid.il_max,
                self.interp_grid.xl_min,
                self.interp_grid.xl_max,
                self.interp_grid.z_min,
                self.interp_grid.z_max
            ),
        );
    }

    pub fn compute_active_polygon_stats(&mut self) {
        let Some(poly) = self.polygons.get(self.active_polygon).cloned() else {
            self.push_toast(ToastLevel::Warning, "No polygon selected");
            return;
        };
        let survey = self.volume.survey().clone();
        let brick = self.volume.read_brick(survey.full_sampling());
        let z_range = if self.show_interp_grid_box {
            Some((self.interp_grid.z_min, self.interp_grid.z_max))
        } else {
            None
        };
        match compute_polygon_roi_stats(&brick, &survey, &poly, z_range, None) {
            Ok(st) => {
                self.push_toast(
                    ToastLevel::Success,
                    format!(
                        "{}: {:.4} km² · {} traces · mean {:+.3} · RMS {:.3} · [p05 {:+.2}, p95 {:+.2}]",
                        st.polygon_name, st.area_km2, st.trace_count, st.mean, st.rms, st.p05, st.p95
                    ),
                );
            }
            Err(e) => self.push_toast(ToastLevel::Warning, e),
        }
    }

    /// Execute grid-constrained surface interpretation (`Track`, `SnapWindow`, `Interpolate`, `Smooth`, `Clear`)
    /// on the active horizon using `self.interp_grid` and optional active polygon mask.
    pub fn run_grid_interpretation(&mut self, mode: GridInterpMode) {
        let survey = self.volume.survey().clone();
        if self.horizons.is_empty() {
            self.horizons.push(Horizon3D::new(
                "Grid Horizon-1",
                survey.n_il(),
                survey.n_xl(),
                [1.0, 0.78, 0.22, 0.96],
            ));
            self.active_horizon = 0;
            self.normalize_all_window_vis();
        }
        let h_idx = self.active_horizon.min(self.horizons.len() - 1);
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.horizons.get_mut(h_idx)
        {
            *slot = true;
        }
        let brick = self.volume.read_brick(survey.full_sampling());
        let poly_mask = if self.interp_grid_use_polygon_mask {
            self.polygons.get(self.active_polygon).cloned()
        } else {
            None
        };
        let dip_pair = if self.dip_guided_tracking && matches!(mode, GridInterpMode::Track) {
            match (
                self.volumes.get_by_role(VolumeRole::DipInline),
                self.volumes.get_by_role(VolumeRole::DipCrossline),
            ) {
                (Some(dil), Some(dxl)) => Some((
                    dil.store.read_brick(survey.full_sampling()),
                    dxl.store.read_brick(survey.full_sampling()),
                )),
                _ => None,
            }
        } else {
            None
        };

        let t0 = Instant::now();
        let hor = &mut self.horizons[h_idx];
        hor.visible = true;
        let rep = HorizonTracker::interpret_grid(
            &brick,
            hor,
            self.interp_grid,
            mode,
            &self.tracker_cfg,
            poly_mask.as_ref(),
            dip_pair.as_ref().map(|(a, b)| (a, b)),
            self.interp_grid_snap_after_interp,
            self.interp_grid_smooth_passes,
        );
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let h_name = hor.name.clone();
        self.has_unsaved_changes = true;
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.map_attr_cache_key = None;
        self.mark_frame_dirty();
        self.record_compute_duration(format!("Grid {}", rep.mode), ms);
        self.push_toast(
            ToastLevel::Success,
            format!(
                "Grid {} '{}': {} / {} cells ({:.1}%) in {ms:.0} ms",
                rep.mode, h_name, rep.picked_in_grid, rep.total_grid_cells, rep.coverage_pct
            ),
        );
    }

    pub fn sample_volume_at_hit(&self, hit: &SlicePickHit) -> f32 {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let z = (hit.z_f.round() as usize).min(s.n_z().saturating_sub(1));
        self.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0)
    }

    pub fn open_segy_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SEG-Y Seismic", &["sgy", "segy", "SGY", "SEGY"])
            .pick_file()
        {
            self.import_segy_auto_bricked_async(path, window, cx);
        }
    }

    pub fn open_bricked_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SeisTect Bricked Volume", &["sbrk"])
            .pick_file()
        {
            match BrickedVolume::open(&path) {
                Ok(bv) => {
                    let s = bv.survey();
                    let label = bv.storage_badge_label();
                    let msg = format!(
                        "Opened mmap {} ({}x{}x{})",
                        s.name,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z()
                    );
                    let hdr = format!("Memory-mapped BrickedVolume: {}", path.display());
                    let abs_path = std::fs::canonicalize(&path).unwrap_or(path);
                    self.load_volume_with_backing(
                        Box::new(bv),
                        label,
                        VolumeBacking::LinkedBricked { path: abs_path },
                        hdr,
                        msg,
                    );
                }
                Err(e) => self.status_msg = format!("Failed to open .sbrk: {e}"),
            }
        }
    }

    pub fn save_bricked_dialog(&mut self) {
        let suggested = format!(
            "{}_{DEFAULT_BRICK_DIM}.sbrk",
            self.volume
                .survey()
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
        );
        if let Some(path) = rfd::FileDialog::new()
            .set_directory(self.project.volumes_dir())
            .set_file_name(&suggested)
            .add_filter("SeisTect Bricked Volume", &["sbrk"])
            .save_file()
        {
            match BrickedVolume::write_from_store_atomic(&path, self.volume.as_ref(), DEFAULT_BRICK_DIM) {
                Ok(bv) => {
                    let label = bv.storage_badge_label();
                    let arc_bv: Arc<dyn VolumeStore> = Arc::new(bv);
                    let active_id = self.volumes.active_id();
                    let abs_path = std::fs::canonicalize(&path).unwrap_or(path.clone());
                    let backing = if let Ok(rel) = abs_path.strip_prefix(self.project.root()) {
                        VolumeBacking::ProjectBricked {
                            rel_path: rel.to_string_lossy().replace('\\', "/"),
                        }
                    } else {
                        VolumeBacking::LinkedBricked { path: abs_path }
                    };
                    self.volumes.replace_store_with_backing(
                        active_id,
                        label.clone(),
                        backing,
                        arc_bv.clone(),
                    );
                    self.volume = Box::new(SharedVolume(arc_bv));
                    self.storage_label = label;
                    self.engine.invalidate();
                    self.trace_fft_cache = None;
                    self.status_msg = format!("Switched to 64³ mmap volume: {}", path.display());
                }
                Err(e) => self.status_msg = format!("Failed to write .sbrk: {e}"),
            }
        }
    }

    pub fn export_segy_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("seistect_export.sgy")
            .add_filter("SEG-Y Seismic", &["sgy", "segy"])
            .save_file()
        {
            match write_segy_file(&path, self.volume.as_ref(), false) {
                Ok(()) => self.status_msg = format!("Exported SEG-Y to {}", path.display()),
                Err(e) => self.status_msg = format!("SEG-Y export failed: {e}"),
            }
        }
    }

    pub fn export_active_horizon_dialog(&mut self) {
        let Some(hor) = self.horizons.get(self.active_horizon) else {
            return;
        };
        let suggested = format!("{}.txt", hor.name.replace(' ', "_"));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("ASCII Horizon", &["txt", "dat", "xyz"])
            .save_file()
        {
            let content = hor.export_ascii(self.volume.survey());
            match std::fs::write(&path, content) {
                Ok(()) => self.status_msg = format!("Exported horizon to {}", path.display()),
                Err(e) => self.status_msg = format!("Horizon export failed: {e}"),
            }
        }
    }

    pub fn import_las_well_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("LAS 2.0 Well Log", &["las", "LAS"])
            .pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Imported Well");
                    match parse_las_2_0(
                        &text,
                        name,
                        self.il_idx as f32,
                        self.xl_idx as f32,
                        self.volume.survey(),
                    ) {
                        Ok(w) => {
                            self.status_msg = format!("Imported LAS well '{}'", w.name);
                            self.wells.push(w);
                            self.expanded_wells.push(true);
                            self.active_well = self.wells.len() - 1;
                            self.normalize_all_window_vis();
                            self.dirty_interp = true;
                            self.dirty_frame = true;
                        }
                        Err(e) => self.status_msg = format!("LAS parse error: {e}"),
                    }
                }
                Err(e) => self.status_msg = format!("Failed to read LAS: {e}"),
            }
        }
    }

    pub fn load_mojo_backend_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Mojo Shared Library", &["so", "dylib", "dll"])
            .pick_file()
        {
            match MojoBackend::load(&path) {
                Ok(backend) => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("libseis_mojo.so")
                        .to_string();
                    self.mojo_build_log = format!(
                        "Loaded {} ({} custom kernels)",
                        path.display(),
                        backend.custom_kernels().len()
                    );
                    self.apply_loaded_mojo_backend(backend, fname);
                }
                Err(e) => {
                    self.mojo_build_log = format!("Load failed:\n{e}");
                    self.status_msg = format!("Mojo load failed: {e}");
                }
            }
        }
    }

    pub fn reset_rust_backend(&mut self) {
        self.engine.set_backend(Box::new(RustCpuBackend));
        self.custom_kernel_params.clear();
        self.selected_custom_kernel = 0;
        self.last_benchmark = None;
        if matches!(self.primary_attrib, AttributeKind::Custom { .. }) {
            self.primary_attrib = AttributeKind::RawAmplitude;
            self.primary_mapper.preset = ColormapPreset::SeismicRwb;
            self.dirty_luts = true;
        }
        if matches!(self.overlay_attrib, AttributeKind::Custom { .. }) {
            self.overlay_enabled = false;
        }
        self.refresh_all_slices();
        self.auto_clip_primary();
        self.status_msg = "Switched to Rust CPU (rayon + rustfft) backend".into();
    }

    /// Toggle hardware-accelerated `wgpu` WGSL Compute Shaders (Vulkan / DX12 / Metal) vs Rayon CPU
    /// for real-time RMS Energy, Hilbert Envelope, 3D Similarity/Coherence, and GSD attributes.
    pub fn toggle_gpu_compute_backend(&mut self) {
        if self.engine.backend_name().starts_with("wgpu GPU Compute") {
            self.reset_rust_backend();
            self.push_toast(
                ToastLevel::Info,
                "Attribute compute backend: Rust CPU (rayon + rustfft)",
            );
            return;
        }
        match WgpuComputeBackend::try_new() {
            Ok(gpu) => {
                let label = gpu.name().to_string();
                self.engine.set_backend(Box::new(gpu));
                self.last_benchmark = None;
                self.refresh_all_slices();
                self.status_msg = format!("Switched compute backend -> {label}");
                self.push_toast(ToastLevel::Success, format!("Enabled {label}"));
            }
            Err(e) => {
                self.push_toast(
                    ToastLevel::Warning,
                    format!("wgpu GPU compute unavailable ({e}); staying on Rust CPU"),
                );
            }
        }
    }

    pub fn apply_quick_look(&mut self, look: usize) {
        match look {
            0 => {
                // Raw Seismic (Petrel Red-White-Black + balanced soft-knee gain)
                self.primary_attrib = AttributeKind::RawAmplitude;
                self.primary_mapper.preset = ColormapPreset::PetrelRwb;
                self.primary_mapper.gain_softness = 0.32;
                self.overlay_enabled = false;
            }
            1 => {
                // Faults & Channels (Grayscale + Coherence Overlay)
                self.primary_attrib = AttributeKind::RawAmplitude;
                self.primary_mapper.preset = ColormapPreset::Grayscale;
                self.overlay_attrib = AttributeKind::Similarity {
                    il_stepout: 1,
                    xl_stepout: 1,
                    z_half_window: 6,
                };
                self.overlay_mapper.preset = ColormapPreset::Coherence;
                self.overlay_mapper.opacity = 0.88;
                self.overlay_enabled = true;
            }
            2 => {
                // Bright Spots (Envelope)
                self.primary_attrib = AttributeKind::Envelope;
                self.primary_mapper.preset = ColormapPreset::Viridis;
                self.overlay_enabled = false;
            }
            _ => {
                // Reflector Phase
                self.primary_attrib = AttributeKind::InstantaneousPhase;
                self.primary_mapper.preset = ColormapPreset::Spectrum;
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
    }

    pub fn load_f3_real_dataset(&mut self) {
        let Some(f3) = crate::f3_dataset::try_load_f3_dataset() else {
            self.status_msg = "data/f3/f3_netherlands_3d.sbrk not found".into();
            return;
        };
        let f3_survey = f3.volume.survey().clone();
        let f3_arc: Arc<dyn VolumeStore> = Arc::from(f3.volume);
        self.volumes.reset_primary_with_backing(
            format!("{} (Raw)", f3_survey.name),
            VolumeRole::SeismicRaw,
            f3.storage_label.clone(),
            "F3 Netherlands Offshore 3D",
            VolumeBacking::LinkedBricked { path: f3.sbrk_path },
            f3_arc.clone(),
        );
        self.volume = Box::new(SharedVolume(f3_arc));
        self.storage_label = f3.storage_label;
        self.original_volume_backup = None;
        self.baked_kernel_label = None;
        self.flattener_artifacts = None;
        self.flatten_original_backup = None;
        self.flatten_display_mode = FlattenDisplayMode::Original;
        self.engine.invalidate();
        let survey = self.volume.survey().clone();
        self.il_idx = f3.il_idx;
        self.xl_idx = f3.xl_idx;
        self.z_idx = f3.z_idx;
        self.header_text = f3.header_text;
        self.status_msg = f3.status_msg;
        self.horizons = f3.horizons;
        self.active_horizon = 0;
        self.faults = f3.faults;
        self.active_fault = 0;
        self.point_sets = f3.point_sets;
        self.active_pointset = 0;
        self.wells = f3.wells;
        self.expanded_wells = vec![true; self.wells.len()];
        self.active_well = 0;
        self.structures = f3.structures;
        self.synthesis = f3.synthesis;
        self.highlight.clear();
        self.undo_stack.clear();
        self.recent_canvas_pins.clear();
        self.extra_slices.clear();
        self.dirty_extra_slices = true;
        self.pick_undo_stack.clear();
        self.pick_redo_stack.clear();
        self.has_unsaved_changes = false;
        self.current_project_path = None;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.trace_fft_cache = None;
        self.wheeler_cache_key = None;
        self.wheeler_values = None;
        self.invalidate_all_tab_2d_caches();
        self.tab_caches.clear();
        self.normalize_all_window_vis();
        self.primary_attrib = AttributeKind::RawAmplitude;
        self.primary_mapper.preset = ColormapPreset::SeismicRwb;
        self.overlay_enabled = false;
        self.random_waypoints = default_random_waypoints(&survey);
        self.dirty_random_section = true;
        self.dirty_random_img = true;
        self.dirty_section_2d = true;
        self.refresh_all_slices_fast();
        self.auto_clip_primary();
        self.dirty_luts = true;
        self.dirty_geom = true;
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.dirty_interp = true;
        self.dirty_frame = true;
    }

    pub fn reset_synthetic(&mut self) {
        let vol = generate_synthetic_volume(&SyntheticConfig::default());
        let survey = vol.survey().clone();
        let wells = generate_synthetic_wells(&survey);
        let pts = generate_synthetic_pointsets(&survey);
        self.load_volume(
            Box::new(vol),
            "RAM Cube",
            default_synthetic_notes().into(),
            "Loaded Synthetic Basin 3D".into(),
        );
        self.wells = wells;
        self.expanded_wells = vec![true; self.wells.len()];
        self.active_well = 0;
        self.point_sets = pts;
        self.active_pointset = 0;
        self.normalize_all_window_vis();
        self.dirty_interp = true;
        self.dirty_frame = true;
    }

    pub fn compute_active_trace_fft(&mut self) -> (Vec<f32>, Vec<f32>) {
        let key = (self.volumes.active_id().0, self.il_idx, self.xl_idx);
        if let Some((cached_key, ref trc, ref spec)) = self.trace_fft_cache
            && cached_key == key
        {
            return (trc.clone(), spec.clone());
        }
        let trc = self.volume.read_trace(self.il_idx, self.xl_idx);
        let fft_len = trc.len().next_power_of_two().max(16);
        let mut planner = rustfft::FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_len);
        let mut buf = vec![rustfft::num_complex::Complex::new(0.0f32, 0.0f32); fft_len];
        for (i, &v) in trc.iter().enumerate() {
            buf[i].re = v;
        }
        fft.process(&mut buf);
        let spec: Vec<f32> = (0..=(fft_len / 2)).map(|k| buf[k].norm()).collect();
        self.trace_fft_cache = Some((key, trc.clone(), spec.clone()));
        (trc, spec)
    }

    /// Switch the active seismic volume to any registered entry in `self.volumes` (zero-copy).
    pub fn select_volume(&mut self, id: VolumeId) {
        if !self.volumes.set_active(id) {
            return;
        }
        let entry = self.volumes.active().clone();
        self.volume = Box::new(SharedVolume(entry.store.clone()));
        self.storage_label = entry.meta.storage_label.clone();
        self.primary_attrib = AttributeKind::RawAmplitude;
        self.primary_mapper.preset = entry.meta.role.default_colormap();
        self.primary_mapper.symmetric = entry.meta.role.is_symmetric();
        self.engine.invalidate();
        self.trace_fft_cache = None;
        self.dirty_random_section = true;
        self.dirty_random_img = true;
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.dirty_luts = true;
        self.refresh_all_slices_fast();
        if entry.meta.role == VolumeRole::RelativeGeologicTime {
            let s = self.volume.survey();
            self.primary_mapper.clip_min = s.z.start;
            self.primary_mapper.clip_max = s.z.stop();
        } else {
            self.auto_clip_primary();
        }
        self.status_msg = format!(
            "Active volume -> {} [{}] ({})",
            entry.meta.name,
            entry.meta.role.short_badge(),
            entry.meta.provenance
        );
    }

    /// Start a tracked background job with a live status-bar progress pill and Cancel handle.
    pub fn begin_bg_job(
        &mut self,
        label: impl Into<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> (u64, Arc<AtomicBool>) {
        if let Some(prev) = self.active_job.take() {
            prev.cancel.store(true, Ordering::Relaxed);
        }
        let id = self.next_job_id;
        self.next_job_id = self.next_job_id.wrapping_add(1).max(1);
        let label = label.into();
        let cancel = Arc::new(AtomicBool::new(false));
        let progress_pct = Arc::new(AtomicU32::new(u32::MAX));
        self.status_msg = format!("{label}...");
        self.active_job = Some(ActiveBgJob {
            id,
            label,
            started_at: Instant::now(),
            cancel: cancel.clone(),
            progress_pct,
            task: None,
        });
        // Lightweight 120 ms ticker to keep the footer progress bar and elapsed counter smooth.
        self.job_ticker_task = Some(cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(120))
                    .await;
                let keep = this.update_in(cx, |this, _, cx| {
                    let active = this.active_job.as_ref().is_some_and(|j| j.id == id);
                    if active {
                        cx.notify();
                    }
                    active
                });
                match keep {
                    Ok(true) => {}
                    _ => break,
                }
            }
        }));
        (id, cancel)
    }

    pub fn set_bg_job_task(&mut self, id: u64, task: Task<()>) {
        if let Some(job) = self.active_job.as_mut()
            && job.id == id
        {
            job.task = Some(task);
        }
    }

    pub fn active_job_progress(&self, id: u64) -> Option<Arc<AtomicU32>> {
        self.active_job
            .as_ref()
            .filter(|j| j.id == id)
            .map(|j| j.progress_pct.clone())
    }

    pub fn finish_bg_job(&mut self, id: u64) {
        if self.active_job.as_ref().is_some_and(|j| j.id == id) {
            self.active_job = None;
            self.job_ticker_task = None;
        }
    }

    pub fn cancel_active_bg_job(&mut self) {
        if let Some(job) = self.active_job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            self.job_ticker_task = None;
            self.flattener_running = false;
            if self.agent_activity.as_ref().is_some_and(|a| a.active) {
                self.agent_activity = None;
                self.dirty_interp = true;
                self.mark_frame_dirty();
            }
            let msg = format!("Cancelled job: {}", job.label);
            self.push_toast(ToastLevel::Warning, msg);
        }
    }

    /// Compute 3D Gradient Structure Tensor Dip/Azimuth/Coherence volumes asynchronously off the UI thread.
    #[allow(dead_code)]
    pub fn compute_and_register_dip_volumes_async(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let raw_entry = self.volumes.primary_raw().clone();
        let store = raw_entry.store.clone();
        let survey = store.survey().clone();
        let (job_id, cancel) = self.begin_bg_job("Computing 3D GST Dip volumes", window, cx);
        let (tx, rx) = async_channel::bounded::<(seis_attrib::DipVolumeSet, f32)>(1);
        let cancel_bg = cancel.clone();
        let survey_bg = survey.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let brick = store.read_brick(TrcKeyZSampling::full(&survey_bg));
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }
            let dip_set = compute_structure_tensor_dip(&brick, &DipConfig::default());
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking((dip_set, ms));
        });
        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok((dip_set, ms)) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    let _il_id = this.volumes.upsert(
                        "Dip Inline (GST)",
                        VolumeRole::DipInline,
                        "RAM GST",
                        "3D Structure Tensor dz/dil",
                        Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_il)),
                    );
                    let _xl_id = this.volumes.upsert(
                        "Dip Crossline (GST)",
                        VolumeRole::DipCrossline,
                        "RAM GST",
                        "3D Structure Tensor dz/dxl",
                        Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_xl)),
                    );
                    let mag_id = this.volumes.upsert(
                        "Dip Magnitude (GST)",
                        VolumeRole::DipMagnitude,
                        "RAM GST",
                        "3D Structure Tensor |dip|",
                        Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_magnitude)),
                    );
                    let _coh_id = this.volumes.upsert(
                        "Structure Coherence (GST)",
                        VolumeRole::StructureCoherence,
                        "RAM GST",
                        "3D Structure Tensor planarity",
                        Arc::new(InMemoryVolume::new(survey, dip_set.coherence)),
                    );
                    this.select_volume(mag_id);
                    this.push_toast(
                        ToastLevel::Success,
                        format!("Computed 4 GST Dip/Coherence volumes in {ms:.0} ms"),
                    );
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Run SeisTect's Autonomous Geological Discovery Scan asynchronously off the UI thread.
    pub fn run_discovery_scan_async(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let raw_entry = self.volumes.primary_raw().clone();
        let store = raw_entry.store.clone();
        let survey = store.survey().clone();
        let horizons = self.horizons.clone();
        let wells = self.wells.clone();
        let (job_id, cancel) = self.begin_bg_job("Running Autonomous Discovery Scan", window, cx);
        let (tx, rx) = async_channel::bounded::<(seis_interp::DiscoveryScanResult, f32)>(1);
        let cancel_bg = cancel.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let brick = store.read_brick(TrcKeyZSampling::full(&survey));
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }
            let scan = run_autonomous_discovery_scan(&brick, &survey, &horizons, &wells);
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking((scan, ms));
        });
        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok((scan, ms)) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    let nh = scan.hypotheses.len();
                    let ng = scan.geobodies.len();
                    this.hypotheses = scan.hypotheses;
                    this.geobodies = scan.geobodies;
                    this.has_unsaved_changes = true;
                    this.normalize_all_window_vis();
                    this.dirty_interp = true;
                    this.dirty_frame = true;
                    this.tree_open_hypotheses = true;
                    this.tree_open_geobodies = true;
                    this.push_toast(
                        ToastLevel::Success,
                        format!(
                            "Discovery Scan ({ms:.0} ms): {nh} hypotheses · {ng} 3D geobodies"
                        ),
                    );
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Compute 3D Gradient Structure Tensor Dip/Azimuth/Coherence volumes from the primary raw cube
    /// and register all of them into the Multi-Volume Registry.
    pub fn compute_and_register_dip_volumes(&mut self) {
        let t0 = Instant::now();
        let raw_entry = self.volumes.primary_raw().clone();
        let survey = raw_entry.store.survey().clone();
        let brick = raw_entry.store.read_brick(TrcKeyZSampling::full(&survey));
        let dip_set = compute_structure_tensor_dip(&brick, &DipConfig::default());

        let _il_id = self.volumes.upsert(
            "Dip Inline (GST)",
            VolumeRole::DipInline,
            "RAM GST",
            "3D Structure Tensor dz/dil",
            Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_il)),
        );
        let _xl_id = self.volumes.upsert(
            "Dip Crossline (GST)",
            VolumeRole::DipCrossline,
            "RAM GST",
            "3D Structure Tensor dz/dxl",
            Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_xl)),
        );
        let mag_id = self.volumes.upsert(
            "Dip Magnitude (GST)",
            VolumeRole::DipMagnitude,
            "RAM GST",
            "3D Structure Tensor |dip|",
            Arc::new(InMemoryVolume::new(survey.clone(), dip_set.dip_magnitude)),
        );
        let _coh_id = self.volumes.upsert(
            "Structure Coherence (GST)",
            VolumeRole::StructureCoherence,
            "RAM GST",
            "3D Structure Tensor planarity",
            Arc::new(InMemoryVolume::new(survey, dip_set.coherence)),
        );

        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.select_volume(mag_id);
        self.status_msg = format!(
            "Computed 4 GST Dip/Coherence volumes in {ms:.0} ms — added to Object Tree"
        );
    }

    /// Run SeisTect's Autonomous Geological Discovery Scan on the primary seismic cube,
    /// populating 3D Geobodies and staged `Proposed` Hypotheses for human review.
    #[allow(dead_code)]
    pub fn run_discovery_scan(&mut self) {
        let t0 = Instant::now();
        let raw_entry = self.volumes.primary_raw().clone();
        let survey = raw_entry.store.survey().clone();
        let brick = raw_entry.store.read_brick(TrcKeyZSampling::full(&survey));
        let scan = run_autonomous_discovery_scan(&brick, &survey, &self.horizons, &self.wells);
        let nh = scan.hypotheses.len();
        let ng = scan.geobodies.len();
        self.hypotheses = scan.hypotheses;
        self.geobodies = scan.geobodies;
        self.normalize_all_window_vis();
        self.dirty_interp = true;
        self.dirty_frame = true;
        self.tree_open_hypotheses = true;
        self.tree_open_geobodies = true;
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.status_msg = format!(
            "Autonomous Discovery Scan ({ms:.0} ms): {nh} Proposed hypotheses · {ng} 3D geobodies ready for review"
        );
    }

    /// Review a staged hypothesis (Accept / Reject) in the human-in-the-loop staging queue.
    pub fn set_hypothesis_status(&mut self, id: usize, status: FindingStatus) {
        if let Some(h) = self.hypotheses.iter_mut().find(|h| h.id == id) {
            h.status = status;
            self.status_msg = format!("Hypothesis #{id} '{}' -> {}", h.title, status.badge());
        }
    }

    /// Jump all 3D/2D slices directly to a grid coordinate `[il, xl, z]` (e.g. a Hypothesis ROI or Geobody centroid).
    pub fn focus_grid_point(&mut self, grid: [usize; 3]) {
        let s = self.volume.survey().clone();
        self.il_idx = grid[0].min(s.n_il().saturating_sub(1));
        self.xl_idx = grid[1].min(s.n_xl().saturating_sub(1));
        self.z_idx = grid[2].min(s.n_z().saturating_sub(1));
        self.dirty_geom = true;
        self.refresh_all_slices();
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.mark_frame_dirty();
        self.status_msg = format!(
            "Focused IL {} · XL {} · Z {:.0} {}",
            s.inline.value_at(self.il_idx),
            s.crossline.value_at(self.xl_idx),
            s.z.value_at(self.z_idx),
            s.z_domain.unit_label()
        );
    }

    /// Capture a lightweight interpretation snapshot for the unified Undo/Redo stack.
    pub fn snapshot_workspace(&self) -> WorkspaceSnapshot {
        WorkspaceSnapshot {
            horizons: self.horizons.clone(),
            faults: self.faults.clone(),
            point_sets: self.point_sets.clone(),
            polygons: self.polygons.clone(),
            geobodies: self.geobodies.clone(),
            hypotheses: self.hypotheses.clone(),
            structures: self.structures.clone(),
            synthesis: self.synthesis.clone(),
        }
    }

    /// Restore a snapshot from the unified Undo/Redo stack and refresh all views.
    pub fn restore_workspace_snapshot(&mut self, snap: WorkspaceSnapshot) {
        self.horizons = snap.horizons;
        self.faults = snap.faults;
        self.point_sets = snap.point_sets;
        self.polygons = snap.polygons;
        self.geobodies = snap.geobodies;
        self.hypotheses = snap.hypotheses;
        self.structures = snap.structures;
        self.synthesis = snap.synthesis;
        self.active_horizon = self.active_horizon.min(self.horizons.len().saturating_sub(1));
        self.active_fault = self.active_fault.min(self.faults.len().saturating_sub(1));
        self.active_pointset = self.active_pointset.min(self.point_sets.len().saturating_sub(1));
        self.active_polygon = self.active_polygon.min(self.polygons.len().saturating_sub(1));
        self.map_attr_cache_key = None;
        self.normalize_all_window_vis();
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.mark_frame_dirty();
    }

    pub fn push_undo_checkpoint(&mut self, label: impl Into<String>, turn_id: Option<u64>) {
        let snap = self.snapshot_workspace();
        if let Some(tid) = turn_id {
            self.undo_stack.push_turn_once(label, tid, snap);
        } else {
            self.undo_stack.push(label, None, snap);
        }
    }

    /// Undo either the unified transaction stack (including agent turns, grid ops, structure edits)
    /// or fall back to the fine-grained pick undo stack.
    pub fn undo_workspace_action(&mut self) -> bool {
        let cur = self.snapshot_workspace();
        if let Some((lbl, restored)) = self.undo_stack.undo(cur) {
            self.restore_workspace_snapshot(restored);
            self.has_unsaved_changes = true;
            self.push_toast(ToastLevel::Info, format!("Undid: {lbl}"));
            return true;
        }
        false
    }

    pub fn redo_workspace_action(&mut self) -> bool {
        let cur = self.snapshot_workspace();
        if let Some((lbl, restored)) = self.undo_stack.redo(cur) {
            self.restore_workspace_snapshot(restored);
            self.has_unsaved_changes = true;
            self.push_toast(ToastLevel::Info, format!("Redid: {lbl}"));
            return true;
        }
        false
    }

    /// Revert an entire AI agent turn by `turn_id` in one click.
    pub fn undo_agent_turn(&mut self, turn_id: u64) -> bool {
        let cur = self.snapshot_workspace();
        if let Some((lbl, restored)) = self.undo_stack.undo_turn(turn_id, cur) {
            self.restore_workspace_snapshot(restored);
            self.has_unsaved_changes = true;
            self.push_toast(ToastLevel::Info, format!("Reverted agent turn: {lbl}"));
            return true;
        }
        false
    }

    /// Record a recent user canvas click/pin so the Agent Co-Pilot automatically sees where the user pointed.
    pub fn record_canvas_pin(&mut self, pin: String) {
        self.recent_canvas_pins.retain(|p| p != &pin);
        self.recent_canvas_pins.push(pin);
        if self.recent_canvas_pins.len() > 5 {
            self.recent_canvas_pins.remove(0);
        }
    }

    /// Toggle canvas spotlight on a specific [`GeologicalStructure`] and optionally jump slices to it.
    pub fn spotlight_structure(&mut self, id: usize, multi: bool, focus: bool) {
        self.highlight.toggle_structure(id, multi);
        if focus
            && let Some(st) = self.structures.iter().find(|s| s.id == id).cloned()
            && self.highlight.is_structure_highlighted(&st)
        {
            self.focus_grid_point(st.focus_grid);
            self.camera.target = seis_interp::grid_to_scene(
                self.volume.survey(),
                st.focus_grid[0] as f32,
                st.focus_grid[1] as f32,
                st.focus_grid[2] as f32,
                self.z_exaggeration,
            );
            self.status_msg = format!("Spotlight: {} [{}]", st.name, st.kind);
        }
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.mark_frame_dirty();
    }

    /// Toggle canvas spotlight on an entire geological category (e.g. `"Salt Diapir"`, `"Fault"`, `"Gas Show"`).
    pub fn spotlight_category(&mut self, category: Option<String>) {
        let same = self
            .highlight
            .category_filter
            .as_deref()
            .zip(category.as_deref())
            .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b));
        if same {
            self.highlight.set_category(None);
            self.status_msg = "Showing all geological structures".into();
        } else {
            let label = category.clone().unwrap_or_default();
            self.highlight.set_category(category);
            if label.is_empty() {
                self.status_msg = "Showing all geological structures".into();
            } else {
                self.status_msg = format!("Spotlight category: {label}");
            }
        }
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.mark_frame_dirty();
    }

    /// Wrap a manually sketched polygon into a first-class [`GeologicalStructure`] ("Sketch & Tag")
    /// so it immediately joins the unified canvas highlight legend & Agent Co-Pilot.
    pub fn promote_polygon_to_structure(&mut self, poly_idx: usize, kind: &str) -> Option<usize> {
        let poly = self.polygons.get_mut(poly_idx)?;
        let kind_clean = canonical_kind_label(kind);
        poly.category = kind_clean.clone();
        poly.color = default_color_for_structure_kind(&kind_clean);
        let m = poly.metrics(self.volume.survey());
        let poly_name = poly.name.clone();
        let poly_color = poly.color;
        let roi_min = [
            m.il_bounds[0].floor().max(0.0) as usize,
            m.xl_bounds[0].floor().max(0.0) as usize,
            m.z_bounds[0].floor().max(0.0) as usize,
        ];
        let roi_max = [
            m.il_bounds[1].ceil().max(0.0) as usize,
            m.xl_bounds[1].ceil().max(0.0) as usize,
            m.z_bounds[1].ceil().max(0.0) as usize,
        ];
        let focus = [
            m.centroid_grid[0].round().max(0.0) as usize,
            m.centroid_grid[1].round().max(0.0) as usize,
            m.centroid_grid[2].round().max(0.0) as usize,
        ];

        self.push_undo_checkpoint(format!("Tag '{poly_name}' as {kind_clean}"), None);
        let next_id = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        let mut st = GeologicalStructure::new(next_id, poly_name.clone(), kind_clean.clone(), focus);
        st.color = poly_color;
        st.status = StructureStatus::Confirmed;
        st.roi_min = roi_min;
        st.roi_max = roi_max;
        st.summary = format!(
            "Manually sketched {kind_clean} ({} vertices, {:.3} km²).",
            m.vertex_count, m.area_km2
        );
        st.attach_member(GeometryRef::Polygon(poly_name));
        st.attach_member(GeometryRef::RoiBox {
            min: roi_min,
            max: roi_max,
        });
        self.structures.push(st);
        self.highlight.toggle_structure(next_id, false);
        self.has_unsaved_changes = true;
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.mark_frame_dirty();
        Some(next_id)
    }

    /// Synchronously flush pending GPU uploads and render a crisp RGBA frame of the active 3D tab
    /// so `seistect_capture_live_viewport` never captures a stale framebuffer.
    pub fn render_active_3d_rgba_sync(&mut self) -> Option<RgbaImage> {
        if self.renderer_err.is_some() {
            return None;
        }
        let tab_idx = self.active_viz_tab;
        let tab = self.viz_tabs.get(tab_idx)?.clone();
        if tab.kind != VizWindowKind::Scene3D {
            return None;
        }
        let tab_id = tab.id;
        let (lw, lh) = self
            .tab_caches
            .get(&tab_id)
            .map(|c| c.last_logical_px)
            .filter(|&(w, h)| w >= 64 && h >= 64)
            .unwrap_or_else(|| {
                if self.last_logical_px.0 >= 64 && self.last_logical_px.1 >= 64 {
                    self.last_logical_px
                } else {
                    (960, 640)
                }
            });

        let mut delta = GpuSyncDelta::default();
        if self.dirty_luts {
            delta.luts = Some((self.primary_mapper.clone(), self.overlay_mapper.clone()));
            self.dirty_luts = false;
        }
        if self.dirty_inline {
            delta.inline = Some((self.inline_prim.clone(), self.inline_ovl.clone()));
            self.dirty_inline = false;
        }
        if self.dirty_crossline {
            delta.crossline = Some((self.crossline_prim.clone(), self.crossline_ovl.clone()));
            self.dirty_crossline = false;
        }
        if self.dirty_zslice {
            delta.zslice = Some((self.zslice_prim.clone(), self.zslice_ovl.clone()));
            self.dirty_zslice = false;
        }
        if self.dirty_extra_slices {
            let uploads = self
                .extra_slices
                .iter()
                .map(|sl| ExtraSliceUpload {
                    id: sl.id,
                    axis: sl.axis,
                    index: sl.index,
                    data: sl.data.clone(),
                    mapper: sl.mapper.clone(),
                    border_color: sl.border_color,
                    visible: sl.visible,
                })
                .collect();
            delta.extra_slices = Some(ExtraSlicesUpload {
                survey: self.volume.survey().clone(),
                z_exaggeration: self.z_exaggeration,
                slices: uploads,
            });
            self.dirty_extra_slices = false;
        }
        let cur_crop = (
            self.vol_render.crop_il,
            self.vol_render.crop_xl,
            self.vol_render.crop_z,
        );
        let crop_changed = self.vol_uploaded_crop != Some(cur_crop);
        if self.vol_render.enabled && (self.dirty_volume_3d || crop_changed) {
            delta.volume_3d = Some(self.build_volume_3d_request());
            self.vol_uploaded_crop = Some(cur_crop);
            self.dirty_volume_3d = false;
        }
        if self.dirty_interp {
            let geom = build_interp_geometry_studio(
                self.volume.survey(),
                self.z_exaggeration,
                &self.horizons,
                self.tracker_cfg.max_fault_tear_samples,
                &self.faults,
                &self.wells,
                &self.point_sets,
                &self.geobodies,
                &self.polygons,
                self.show_interp_grid_box.then_some(self.interp_grid),
                &self.structures,
                &self.highlight,
                MeshBuildOptions {
                    active_slices: Some((
                        [self.il_idx, self.xl_idx, self.z_idx],
                        [self.show_inline, self.show_crossline, self.show_zslice],
                    )),
                    show_slice_intersections: self.show_slice_intersections,
                    show_well_log_ribbons: self.show_well_log_ribbons,
                    agent_scan_roi: self.active_agent_scan_roi(),
                },
            );
            delta.interp = Some(InterpUpload {
                mesh_verts: geom
                    .mesh_vertices
                    .into_iter()
                    .map(|v| MeshVertex {
                        pos: v.pos,
                        normal: v.normal,
                        color: v.color,
                    })
                    .collect(),
                mesh_indices: geom.mesh_indices,
                line_verts: geom
                    .line_vertices
                    .into_iter()
                    .map(|v| LineVertex {
                        pos: v.pos,
                        color: v.color,
                    })
                    .collect(),
            });
            self.dirty_interp = false;
        }
        if self.dirty_geom {
            delta.geometry = Some(GeometryUpload {
                survey: self.volume.survey().clone(),
                il_idx: self.il_idx,
                xl_idx: self.xl_idx,
                z_idx: self.z_idx,
                z_exaggeration: self.z_exaggeration,
            });
            self.dirty_geom = false;
        }

        let mut vol_params = self.vol_render.clone();
        vol_params.survey_half = self.volume.survey().scene_half_extents(self.z_exaggeration);
        let params = RenderFrameParams {
            camera: self.camera.clone(),
            show_inline: self.show_inline,
            show_crossline: self.show_crossline,
            show_zslice: self.show_zslice,
            show_bbox: self.show_bbox,
            smooth_interp: self.smooth_interp,
            highlighted_slice: None,
            highlighted_extra_slice: None,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            overlay_enabled: self.overlay_enabled,
            volume: vol_params,
            show_horizon_contours: self.show_horizon_contours,
            contour_opacity: self.contour_opacity,
            background: [0.04, 0.05, 0.07],
        };
        self.worker.render_rgba_sync(
            delta,
            RenderJob {
                tab_id,
                width: lw.clamp(256, 1600),
                height: lh.clamp(256, 1200),
                scale_pct: 100,
                is_preview: false,
                resize_gen: self.resize_gen,
                params,
            },
            Duration::from_secs(4),
        )
    }

    /// Return the live Agent scan ROI if an agent activity indicator is currently fresh (`< 3.5s`).
    pub fn active_agent_scan_roi(&self) -> Option<([usize; 3], [usize; 3])> {
        let act = self.agent_activity.as_ref()?;
        if act.active || act.updated_at.elapsed().as_secs_f32() <= 3.5 {
            act.roi
        } else {
            None
        }
    }

    /// Update the live Canvas Agent Activity HUD overlay.
    pub fn set_agent_canvas_activity(
        &mut self,
        tool_name: impl Into<String>,
        label: impl Into<String>,
        focus_grid: Option<[usize; 3]>,
        roi: Option<([usize; 3], [usize; 3])>,
        active: bool,
    ) {
        let had_roi = self.active_agent_scan_roi().is_some();
        self.agent_activity = Some(AgentCanvasActivity {
            label: label.into(),
            tool_name: tool_name.into(),
            focus_grid,
            roi,
            updated_at: Instant::now(),
            active,
        });
        if roi.is_some() || had_roi {
            self.dirty_interp = true;
            self.mark_frame_dirty();
        }
    }

    /// Capture fresh 3D overview + 2D section + per-structure spotlight 3D PNG screenshots and
    /// export a complete Markdown + self-contained HTML Geological Interpretation Report!
    pub fn export_geological_report_with_captures(
        &mut self,
        output_dir: Option<PathBuf>,
        title: Option<String>,
    ) -> Result<seis_agent::GeologicalReportOutput, String> {
        use std::io::Cursor;
        let out_dir = output_dir.unwrap_or_else(|| {
            if !self.project.is_scratch() {
                self.project.root().join("reports").join("geological_report")
            } else {
                std::env::temp_dir().join("seistect_geological_report")
            }
        });

        let mut images: Vec<seis_agent::ReportImage> = Vec::new();
        let encode_rgba = |rgba: RgbaImage| -> Option<Vec<u8>> {
            let mut buf = Vec::new();
            image::DynamicImage::ImageRgba8(rgba)
                .write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
                .ok()?;
            Some(buf)
        };

        let saved_highlight = self.highlight.clone();
        let saved_slices = (self.il_idx, self.xl_idx, self.z_idx);

        // 1. Overview 3D capture (all visible structures)
        self.highlight.clear();
        self.dirty_interp = true;
        if let Some(rgba) = self.render_active_3d_rgba_sync()
            && let Some(png_bytes) = encode_rgba(rgba)
        {
            images.push(seis_agent::ReportImage {
                title: "3D Unified Canvas Overview".into(),
                caption: format!(
                    "All interpreted geological structures ({}) on '{}'",
                    self.structures.len(),
                    self.volume.survey().name
                ),
                filename: "01_overview_3d.png".into(),
                png_bytes,
            });
        }

        // 2. Current 2D Section capture (if rendered)
        if let Some(ri) = self
            .section_2d_images
            .iter()
            .flatten()
            .next()
            .cloned()
            && let Some(rgba) = crate::export_hub::render_image_to_rgba(&ri)
            && let Some(png_bytes) = encode_rgba(rgba)
        {
            images.push(seis_agent::ReportImage {
                title: "2D Seismic Section".into(),
                caption: format!("Inline {} / Crossline {} seismic view", self.il_idx, self.xl_idx),
                filename: "02_section_2d.png".into(),
                png_bytes,
            });
        }

        // 3. Per-structure 3D spotlight captures (top 4 visible structures)
        let spot_targets: Vec<(usize, String, String, [usize; 3])> = self
            .structures
            .iter()
            .filter(|s| s.visible)
            .take(4)
            .map(|s| (s.id, s.name.clone(), s.kind.clone(), s.focus_grid))
            .collect();
        for (idx, (sid, sname, skind, fg)) in spot_targets.into_iter().enumerate() {
            self.spotlight_structure(sid, false, true);
            if let Some(rgba) = self.render_active_3d_rgba_sync()
                && let Some(png_bytes) = encode_rgba(rgba)
            {
                images.push(seis_agent::ReportImage {
                    title: format!("Spotlight: {sname} ({skind})"),
                    caption: format!("Focused at grid IL {}, XL {}, Z {}", fg[0], fg[1], fg[2]),
                    filename: format!("{:02}_structure_{sid}.png", idx + 3),
                    png_bytes,
                });
            }
        }

        // Restore original user highlight & slices cleanly
        self.highlight = saved_highlight;
        self.il_idx = saved_slices.0;
        self.xl_idx = saved_slices.1;
        self.z_idx = saved_slices.2;
        self.dirty_interp = true;
        self.dirty_geom = true;
        self.mark_frame_dirty();

        let survey = self.volume.survey().clone();
        let vol_metas: Vec<seis_io::VolumeMeta> =
            self.volumes.entries().iter().map(|e| e.meta.clone()).collect();
        seis_agent::generate_geological_report(
            &out_dir,
            &seis_agent::GeologicalReportInput {
                title: title.unwrap_or_default(),
                project_name: self.project.name(),
                survey: &survey,
                volumes: &vol_metas,
                horizons: &self.horizons,
                faults: &self.faults,
                geobodies: &self.geobodies,
                polygons: &self.polygons,
                wells: &self.wells,
                structures: &self.structures,
                synthesis: &self.synthesis,
                images,
            },
        )
    }

    /// Interactive folder picker + automated HTML/Markdown Geological Report export.
    pub fn export_geological_report_dialog(&mut self) {
        let folder = rfd::FileDialog::new()
            .set_title("Choose Folder for Geological Interpretation Report (HTML + MD)")
            .pick_folder();
        let Some(dir) = folder else {
            return;
        };
        match self.export_geological_report_with_captures(Some(dir), None) {
            Ok(out) => {
                self.push_toast(
                    ToastLevel::Success,
                    format!(
                        "Exported report ({} captures) -> {}",
                        out.image_paths.len(),
                        out.html_path.display()
                    ),
                );
            }
            Err(e) => {
                self.push_toast(ToastLevel::Error, format!("Report export failed: {e}"));
            }
        }
    }

    /// One-click autonomous "Interpret Full Survey" background pipeline (Spectrum QC -> GST Dip &
    /// Coherence -> 3D Faults -> Salt Diapirs -> Gas DHIs -> Horizon Closures -> Geological Synthesis).
    pub fn run_full_survey_interpretation_async(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let raw_store = self.volumes.primary_raw().store.clone();
        let survey = raw_store.survey().clone();
        let existing_coh = self
            .volumes
            .entries()
            .iter()
            .find(|e| e.meta.role == VolumeRole::StructureCoherence)
            .map(|e| e.store.clone());
        let existing_dip = self
            .volumes
            .entries()
            .iter()
            .find(|e| e.meta.role == VolumeRole::DipMagnitude)
            .map(|e| e.store.clone());
        let vis_hors: Vec<Horizon3D> = self
            .horizons
            .iter()
            .filter(|h| h.visible && h.pick_count() >= 25)
            .cloned()
            .collect();
        let start_st_id = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
        let start_gb_id = self.geobodies.len();

        let (job_id, cancel) = self.begin_bg_job(
            "Interpret Full Survey (Faults, Salt, Gas, Closures)",
            window,
            cx,
        );
        let progress = self.active_job_progress(job_id);
        self.set_agent_canvas_activity(
            "interpret_full_survey",
            "Auto-interpreting faults, salt, gas DHIs & closures…",
            None,
            Some((
                [0, 0, 0],
                [
                    survey.n_il().saturating_sub(1),
                    survey.n_xl().saturating_sub(1),
                    survey.n_z().saturating_sub(1),
                ],
            )),
            true,
        );

        struct FullSurveyResult {
            new_dip: Option<seis_attrib::DipVolumeSet>,
            faults: Vec<(FaultSurface, GeologicalStructure)>,
            salts: Vec<(Geobody3D, GeologicalStructure)>,
            gas: Vec<(Geobody3D, GeologicalStructure)>,
            closures: Vec<(Polygon3D, GeologicalStructure)>,
            dominant_hz: f32,
            band_hz: (f32, f32),
            elapsed_ms: f32,
        }

        let (tx, rx) = async_channel::bounded::<FullSurveyResult>(1);
        let s_bg = survey.clone();
        let cancel_bg = cancel.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let set_pct = |p: u32| {
                if let Some(ref pr) = progress {
                    pr.store(p, Ordering::Relaxed);
                }
            };
            set_pct(8);
            let raw_brick = raw_store.read_brick(TrcKeyZSampling::full(&s_bg));
            let spec = seis_attrib::compute_amplitude_spectrum(&raw_brick, s_bg.z.step);
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }

            set_pct(22);
            let (coh_brick, dip_brick, new_dip) = if let (Some(cs), Some(ds)) = (existing_coh, existing_dip) {
                (
                    cs.read_brick(TrcKeyZSampling::full(&s_bg)),
                    ds.read_brick(TrcKeyZSampling::full(&s_bg)),
                    None,
                )
            } else {
                let dip = compute_structure_tensor_dip(&raw_brick, &DipConfig::default());
                let c = dip.coherence.clone();
                let d = dip.dip_magnitude.clone();
                (c, d, Some(dip))
            };
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }

            set_pct(48);
            let faults = extract_fault_surfaces(
                &coh_brick,
                &s_bg,
                &FaultExtractParams {
                    max_faults: 5,
                    start_structure_id: start_st_id,
                    ..Default::default()
                },
            );
            let mut next_st = start_st_id + faults.len();
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }

            set_pct(66);
            let salts = detect_salt_diapirs(
                &raw_brick,
                Some(&coh_brick),
                Some(&dip_brick),
                &s_bg,
                36,
                3,
                start_gb_id,
                next_st,
            );
            let next_gb = start_gb_id + salts.len();
            next_st += salts.len();
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }

            set_pct(82);
            let gas = detect_gas_dhi_anomalies(
                &raw_brick,
                None,
                None,
                &s_bg,
                2.2,
                18,
                4,
                next_gb,
                next_st,
            );
            next_st += gas.len();

            set_pct(92);
            let mut closures = Vec::new();
            for hor in &vis_hors {
                let found = detect_horizon_closures(hor, &s_bg, 1.2, 10, 3, next_st);
                next_st += found.len();
                closures.extend(found);
            }
            set_pct(100);
            let _ = tx.send_blocking(FullSurveyResult {
                new_dip,
                faults,
                salts,
                gas,
                closures,
                dominant_hz: spec.dominant_freq_hz,
                band_hz: (spec.bandwidth_low_hz, spec.bandwidth_high_hz),
                elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
            });
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(res) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        this.agent_activity = None;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                        this.push_toast(ToastLevel::Warning, "Full-survey interpretation cancelled");
                        cx.notify();
                        return;
                    }
                    this.push_undo_checkpoint("Interpret Full Survey (Auto Pipeline)", None);
                    let survey_c = this.volume.survey().clone();
                    if let Some(dip) = res.new_dip {
                        this.register_or_spill_volume(
                            "Dip Inline (GST)",
                            VolumeRole::DipInline,
                            "RAM GST",
                            "Auto Pipeline",
                            InMemoryVolume::new(survey_c.clone(), dip.dip_il),
                        );
                        this.register_or_spill_volume(
                            "Dip Crossline (GST)",
                            VolumeRole::DipCrossline,
                            "RAM GST",
                            "Auto Pipeline",
                            InMemoryVolume::new(survey_c.clone(), dip.dip_xl),
                        );
                        this.register_or_spill_volume(
                            "Dip Magnitude (GST)",
                            VolumeRole::DipMagnitude,
                            "RAM GST",
                            "Auto Pipeline",
                            InMemoryVolume::new(survey_c.clone(), dip.dip_magnitude),
                        );
                        this.register_or_spill_volume(
                            "Structure Coherence (GST)",
                            VolumeRole::StructureCoherence,
                            "RAM GST",
                            "Auto Pipeline",
                            InMemoryVolume::new(survey_c.clone(), dip.coherence),
                        );
                    }
                    let nf = res.faults.len();
                    let ns = res.salts.len();
                    let ng = res.gas.len();
                    let nc = res.closures.len();
                    for (f, st) in res.faults {
                        this.faults.push(f);
                        this.structures.push(st);
                    }
                    for (gb, st) in res.salts {
                        this.geobodies.push(gb);
                        this.structures.push(st);
                    }
                    for (gb, st) in res.gas {
                        this.geobodies.push(gb);
                        this.structures.push(st);
                    }
                    for (poly, st) in res.closures {
                        this.polygons.push(poly);
                        this.structures.push(st);
                    }
                    this.synthesis.summary = format!(
                        "Full-survey interpretation of '{}' ({:.1} Hz dominant, {:.0}–{:.0} Hz usable) mapped {nf} fault surface(s), {ns} salt diapir(s), {ng} gas DHI(s), and {nc} horizon closure(s).",
                        survey_c.name, res.dominant_hz, res.band_hz.0, res.band_hz.1
                    );
                    this.synthesis.structural_style = if ns > 0 && nf > 0 {
                        format!("Salt-influenced faulted basin ({ns} diapiric core(s) + {nf} fault plane(s) + {nc} closure(s)).")
                    } else if nf > 0 {
                        format!("Fault-block regime ({nf} extracted fault plane(s) + {nc} closure(s)).")
                    } else {
                        "Layered / gently folded stratigraphic basin.".into()
                    };
                    this.synthesis.fluid_and_dhi_notes = if ng > 0 {
                        format!("{ng} bright-spot / DHI candidate(s) mapped with polarity & frequency-shadow QC.")
                    } else {
                        "No strong >2.2σ bright-spot DHIs detected.".into()
                    };
                    this.synthesis.updated_by = "SeisTect Auto Pipeline".into();

                    this.normalize_all_window_vis();
                    if let Some(tab) = this.active_viz_window_mut() {
                        for v in &mut tab.vis.geobodies {
                            *v = true;
                        }
                        for v in &mut tab.vis.faults {
                            *v = true;
                        }
                        for v in &mut tab.vis.polygons {
                            *v = true;
                        }
                    }
                    this.has_unsaved_changes = true;
                    this.dirty_interp = true;
                    this.dirty_section_2d = true;
                    this.set_agent_canvas_activity(
                        "interpret_full_survey",
                        format!("Mapped {nf} faults · {ns} salt · {ng} gas · {nc} closures"),
                        None,
                        None,
                        false,
                    );
                    this.mark_frame_dirty();
                    this.push_toast(
                        ToastLevel::Success,
                        format!(
                            "Full survey complete ({:.1}s): {nf} faults, {ns} salt, {ng} gas DHIs, {nc} closures",
                            res.elapsed_ms / 1000.0
                        ),
                    );
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Run structural closure & spill-point detection on all visible horizons immediately.
    pub fn run_horizon_closures_now(&mut self) {
        let survey = self.volume.survey().clone();
        let targets: Vec<Horizon3D> = self
            .horizons
            .iter()
            .filter(|h| h.visible && h.pick_count() >= 25)
            .cloned()
            .collect();
        if targets.is_empty() {
            self.push_toast(
                ToastLevel::Warning,
                "No visible interpreted horizon available for closure detection",
            );
            return;
        }
        self.push_undo_checkpoint("Detect Horizon Closures", None);
        let mut total = 0usize;
        for hor in &targets {
            let next_id = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
            let found = detect_horizon_closures(hor, &survey, 1.2, 10, 4, next_id);
            total += found.len();
            for (poly, st) in found {
                self.polygons.push(poly);
                self.structures.push(st);
            }
        }
        if total > 0 {
            self.normalize_all_window_vis();
            if let Some(tab) = self.active_viz_window_mut() {
                for v in &mut tab.vis.polygons {
                    *v = true;
                }
            }
            self.has_unsaved_changes = true;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.mark_frame_dirty();
            self.push_toast(
                ToastLevel::Success,
                format!("Detected {total} structural closure(s) with spill contours"),
            );
        } else {
            self.push_toast(ToastLevel::Info, "No closures exceeding relief threshold found");
        }
    }
}

impl Drop for SeisWorkstation {
    fn drop(&mut self) {
        self.prepare_for_shutdown();
    }
}

pub fn default_random_waypoints(survey: &SurvInfo) -> Vec<[f32; 2]> {
    let il_max = survey.n_il().saturating_sub(1) as f32;
    let xl_max = survey.n_xl().saturating_sub(1) as f32;
    vec![
        [il_max * 0.12, xl_max * 0.18],
        [il_max * 0.38, xl_max * 0.45],
        [il_max * 0.85, xl_max * 0.82],
    ]
}

pub fn default_synthetic_notes() -> &'static str {
    "SEISTECT SYNTHETIC 3D BASIN (128 IL x 128 XL x 256 Z, dt = 4 ms)\n\
     - Anticline dome + bright-spot gas anomaly (IL 148, XL 258)\n\
     - Dipping normal fault cutting diagonally across cube\n\
     - Meandering fluvial channel visible on Z-slice ~540 ms (idx 135)\n\
     - Deviated exploration well EXP-1 with GR / DT / RHOB logs\n\n\
     3D CONTROLS:\n\
     - Direct Slice Drag: Left-Drag on any visible slice in 3D\n\
     - Orbit: Left-Drag empty space, Alt+Left-Drag (works in pick modes too!), or [M] Orbit Mode\n\
     - Pan: Right/Middle-Drag  |  Zoom-to-Cursor: Scroll\n\
     - Step Hovered Slice: Shift/Alt + Scroll\n\
     - Quick-Pick Horizon Seed: Shift + Left-Click (or select Seed / Fault / Point mode)\n\
     - Right-Click on slice: Context menu  |  Double-Click: Focus camera"
}

#[inline]
fn catmull_rom_w(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Fast parallel 2-pass separable Bicubic Catmull-Rom 2D slice upsampler for razor-sharp 2D seismic sections.
pub fn resample_slice_bicubic(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    use rayon::prelude::*;

    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || src.len() < sw * sh {
        return vec![0.0; dw * dh];
    }
    if sw == dw && sh == dh {
        return src[..sw * sh].to_vec();
    }

    // Pass 1: Horizontal Catmull-Rom (sw x sh -> dw x sh), row-major & parallel across rows
    let sx_scale = if dw > 1 && sw > 1 {
        (sw - 1) as f32 / (dw - 1) as f32
    } else {
        0.0
    };
    let max_x = (sw - 1) as isize;
    let x_taps: Vec<(usize, usize, usize, usize, [f32; 4])> = (0..dw)
        .map(|dx| {
            let fx = dx as f32 * sx_scale;
            let bx = fx.floor() as isize;
            let w = catmull_rom_w(fx - bx as f32);
            (
                (bx - 1).clamp(0, max_x) as usize,
                bx.clamp(0, max_x) as usize,
                (bx + 1).clamp(0, max_x) as usize,
                (bx + 2).clamp(0, max_x) as usize,
                w,
            )
        })
        .collect();

    let mut horiz = vec![0.0f32; dw * sh];
    horiz
        .par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &src[y * sw..(y + 1) * sw];
            for (dx, &(x0, x1, x2, x3, w)) in x_taps.iter().enumerate() {
                dst_row[dx] = src_row[x0] * w[0]
                    + src_row[x1] * w[1]
                    + src_row[x2] * w[2]
                    + src_row[x3] * w[3];
            }
        });

    // Pass 2: Vertical Catmull-Rom (dw x sh -> dw x dh), parallel across output rows
    let mut out = vec![0.0f32; dw * dh];
    let sy_scale = if dh > 1 && sh > 1 {
        (sh - 1) as f32 / (dh - 1) as f32
    } else {
        0.0
    };
    let max_y = (sh - 1) as isize;
    out.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let fy = dy as f32 * sy_scale;
            let by = fy.floor() as isize;
            let w = catmull_rom_w(fy - by as f32);
            let r0 = &horiz[(by - 1).clamp(0, max_y) as usize * dw..][..dw];
            let r1 = &horiz[by.clamp(0, max_y) as usize * dw..][..dw];
            let r2 = &horiz[(by + 1).clamp(0, max_y) as usize * dw..][..dw];
            let r3 = &horiz[(by + 2).clamp(0, max_y) as usize * dw..][..dw];
            for dx in 0..dw {
                dst_row[dx] = r0[dx] * w[0] + r1[dx] * w[1] + r2[dx] * w[2] + r3[dx] * w[3];
            }
        });
    out
}
