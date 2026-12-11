use std::cell::Cell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use gpui::{Bounds, Context, Pixels, Point, RenderImage, Task, Window};
use image::{Frame, RgbaImage};
use rayon::prelude::*;
use seis_attrib::{
    AttributeEngine, AttributeKind, BackendBenchmark, ComputeBackend, DipConfig, MojoBackend,
    RustCpuBackend, SpectralRgbResult, compute_gsd_rgb, compute_structure_tensor_dip,
};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling};
use seis_interp::{
    FaultSurface, FindingStatus, Geobody3D, GeologicalHypothesis, Horizon3D, HorizonOracleReport,
    HorizonTracker, PointSet3D, RgtOracleReport, SeedPoint, TrackerConfig, WellBore, WellTieReport,
    build_interp_geometry_with_geobodies, generate_synthetic_pointsets, generate_synthetic_wells,
    parse_las_2_0, run_autonomous_discovery_scan,
};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, RandomLineSection, SegyHeaderMapping,
    SharedVolume, SyntheticConfig, VolumeId, VolumeRegistry, VolumeRole, VolumeStore,
    extract_random_line, generate_synthetic_volume, load_segy_file, write_segy_file,
};
use seis_render::{
    ExtraSliceUpload, LineVertex, MeshVertex, OrbitCamera, RenderFrameParams, SlicePickHit,
    SliceRef, VolumeRenderParams,
};
use smallvec::SmallVec;

use crate::agent_bridge::LiveBridgeHandle;
use crate::attribute_dialog::AttributeComputeDialogState;
use crate::export_hub::PickUndoEntry;
use crate::rgb_blend_dialog::RgbBlendDialogState;
use crate::flattener_ui::{
    FlattenDisplayMode, FlattenerArtifacts, FlattenerParams, detect_flattener_python,
};
use crate::render_worker::{
    ExtraSlicesUpload, GeometryUpload, GpuSyncDelta, InterpUpload, RenderJob, RenderWorker,
};
use crate::slice_dialog::{AddSliceDialogState, SceneSliceObject};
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
    Well(usize),
    WellLog(usize, usize),
}

/// Top-level functional modules hosted in the Top Module Ribbon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrawerTab {
    TraceFft,
    RandomLine,
    WellLogs,
    SurveyInfo,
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
    pub vol_render: VolumeRenderParams,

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

    // User-added georeferenced 3D slice objects (multi-IL / multi-XL / multi-Z / attributes / geobodies)
    pub extra_slices: Vec<SceneSliceObject>,
    pub next_extra_slice_id: u64,
    pub dirty_extra_slices: bool,
    pub slice_dialog: AddSliceDialogState,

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
    pub point_sets: Vec<PointSet3D>,
    pub active_pointset: usize,
    pub wells: Vec<WellBore>,
    pub active_well: usize,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    pub last_horizon_oracle: Option<HorizonOracleReport>,
    pub last_well_tie_oracle: Option<WellTieReport>,
    pub last_rgt_oracle: Option<RgtOracleReport>,
    pub xplot_x_curve: String,
    pub xplot_y_curve: String,
    pub xplot_brush: Option<(f32, f32, f32, f32)>,
    pub xplot_dragging: bool,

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
    pub rgb_dialog: RgbBlendDialogState,
    pub spectral_rgb_cache: Option<(usize, u64, SpectralRgbResult)>,
    pub well_section_image: Option<Arc<RenderImage>>,
    pub well_section_cache_key: Option<(usize, Vec<usize>)>,
    pub well_section_markers: Vec<(String, f32, [f32; 4], Vec<(String, f32)>)>,
    pub wheeler_image: Option<Arc<RenderImage>>,
    pub wheeler_cache_key: Option<(SliceAxis, usize, usize, usize)>,
    pub wheeler_last_hiatus: f32,
    pub wheeler_last_rgt_span: String,

    // Explicit Multi-Well Log View & Pinning state (zero presets — explicit unless pinned!)
    pub log_fixed_scale: bool,
    pub highlighted_log_curve: Option<(usize, usize)>,
    pub pinned_log_wells: Vec<usize>,
    pub pinned_log_tracks: Vec<String>,

    // Object Tree expand/selection state
    pub tree_open_surveys: bool,
    pub tree_open_surfaces: bool,
    pub tree_open_faults: bool,
    pub tree_open_points: bool,
    pub tree_open_wells: bool,
    pub tree_open_geobodies: bool,
    pub tree_open_hypotheses: bool,
    pub tree_filter_compatible: bool,
    pub expanded_wells: Vec<bool>,
    pub selected_node: TreeSelection,

    // 2D Random line
    pub random_waypoints: Vec<[f32; 2]>,
    pub random_section: RandomLineSection,
    pub random_image: Option<Arc<RenderImage>>,
    pub dirty_random_img: bool,

    // Layout & UI state (Top Module Ribbon + Pure Left Input Tree + Contextual Right Process Inspector)
    pub ribbon_tab: RibbonTab,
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
    pub last_render_px: (u32, u32),
    pub last_render_ms: f32,
    pub last_compute_info: Option<(String, f32)>,
    pub viewport_cursor_xy: Option<(f32, f32)>,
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

    // Export Center, Quick-Start Guide & Undo Stack
    pub export_modal_open: bool,
    pub guide_modal_open: bool,
    pub attr_dialog: AttributeComputeDialogState,
    pub new_window_menu_open: bool,
    pub pick_undo_stack: Vec<PickUndoEntry>,

    // 3D Seismic Flattening & RGT (Projects/flattener Hale / Wu 2022 + Mojo)
    pub flattener_env: Option<(PathBuf, PathBuf)>,
    pub flattener_params: FlattenerParams,
    pub flattener_running: bool,
    pub flattener_log: String,
    pub flattener_task: Option<Task<()>>,
    pub flattener_artifacts: Option<FlattenerArtifacts>,
    pub flatten_display_mode: FlattenDisplayMode,
    pub flatten_original_backup: Option<(Box<dyn VolumeStore>, String)>,

    // Closable multi-window visualization tabs + 2-Up tiling
    pub viz_tabs: Vec<VizWindow>,
    pub active_viz_tab: usize,
    pub secondary_viz_tab: Option<usize>,
    pub tile_split_mode: bool,
    pub next_viz_tab_id: u64,

    // Live Agent <-> GPUI Co-Presence IPC Bridge
    pub agent_bridge: Option<LiveBridgeHandle>,
    pub agent_socket_path: PathBuf,
    pub agent_read_only: bool,
    pub agent_modal_open: bool,
    pub agent_provenance: Vec<seis_agent::ProvenanceEntry>,
    pub agent_next_seq: u64,
    pub agent_ops_count: usize,
}

impl SeisWorkstation {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let (worker, wake_rx) = RenderWorker::spawn();
        let renderer_err = worker.init_error.clone();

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
        ): (
            Box<dyn VolumeStore>,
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
        ) = if let Some(f3) = crate::f3_dataset::try_load_f3_dataset() {
            (
                f3.volume,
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
            let status = format!(
                "Synthetic Basin 3D · MPE tracked {initial_picks} traces · {} wells · 3D/2D/Log views ready",
                wells.len()
            );
            (
                Box::new(volume),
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
            )
        };

        let survey = volume.survey().clone();
        let primary_arc: Arc<dyn VolumeStore> = Arc::from(volume);
        let volumes = VolumeRegistry::new(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            storage_label.clone(),
            "Survey Primary Seismic",
            primary_arc.clone(),
        );
        let volume: Box<dyn VolumeStore> = Box::new(SharedVolume(primary_arc));
        let p98 = volume.stats().p98_abs.max(1e-4);
        let primary_mapper = ColorMapper {
            preset: ColormapPreset::SeismicRwb,
            clip_min: -p98,
            clip_max: p98,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
        };
        let overlay_mapper = ColorMapper {
            preset: ColormapPreset::Coherence,
            clip_min: 0.25,
            clip_max: 0.98,
            symmetric: false,
            reverse: false,
            opacity: 0.85,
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
        let random_section = extract_random_line(volume.as_ref(), &random_waypoints);

        // Start with an empty 3D canvas on application launch (zero surfaces, slices, or overlays ticked
        // until the user explicitly toggles a seismic volume or object ON in the Object Tree).
        let mut horizons = horizons;
        let mut faults = faults;
        let mut point_sets = point_sets;
        let mut wells = wells;
        for h in &mut horizons {
            h.visible = false;
        }
        for f in &mut faults {
            f.visible = false;
        }
        for p in &mut point_sets {
            p.visible = false;
        }
        for w in &mut wells {
            w.visible = false;
        }

        // Seed 3 default closable visualization tabs (blank 3D Window 1, 2D Inline #1, explicit Well Logs)
        // each with independent Object Tree checkbox visibility!
        let well_curve_counts: Vec<usize> = wells.iter().map(|w| w.logs.len()).collect();
        let empty_3d_vis = WindowVisibility::new_empty_3d(
            horizons.len(),
            faults.len(),
            point_sets.len(),
            &well_curve_counts,
        );
        let mut init_2d_vis = empty_3d_vis.clone();
        init_2d_vis.show_inline = true;
        let log_vis = WindowVisibility::new_explicit_logs(
            horizons.len(),
            faults.len(),
            point_sets.len(),
            &well_curve_counts,
        );
        let viz_tabs = vec![
            VizWindow::new_3d(1, 1, empty_3d_vis),
            VizWindow::new_2d(2, 1, SliceAxis::Inline, init_2d_vis),
            VizWindow::new_logs(3, 1, "Well Logs", log_vis),
        ];

        Self {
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
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: true,
            smooth_interp: true,
            vol_render: VolumeRenderParams::default(),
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
            extra_slices: Vec::new(),
            next_extra_slice_id: 1,
            dirty_extra_slices: false,
            slice_dialog: AddSliceDialogState::default(),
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
            point_sets,
            active_pointset: 0,
            wells,
            active_well: 0,
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            last_horizon_oracle: None,
            last_well_tie_oracle: None,
            last_rgt_oracle: None,
            xplot_x_curve: "GR".into(),
            xplot_y_curve: "RHOB".into(),
            xplot_brush: None,
            xplot_dragging: false,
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
            rgb_dialog: RgbBlendDialogState::default(),
            spectral_rgb_cache: None,
            well_section_image: None,
            well_section_cache_key: None,
            well_section_markers: Vec::new(),
            wheeler_image: None,
            wheeler_cache_key: None,
            wheeler_last_hiatus: 0.0,
            wheeler_last_rgt_span: String::new(),
            log_fixed_scale: true,
            highlighted_log_curve: None,
            pinned_log_wells: Vec::new(),
            pinned_log_tracks: Vec::new(),
            tree_open_surveys: true,
            tree_open_surfaces: true,
            tree_open_faults: true,
            tree_open_points: true,
            tree_open_wells: true,
            tree_open_geobodies: true,
            tree_open_hypotheses: true,
            tree_filter_compatible: false,
            expanded_wells,
            selected_node: TreeSelection::Survey,
            random_waypoints,
            random_section,
            random_image: None,
            dirty_random_img: true,
            ribbon_tab: RibbonTab::Home,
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
            last_render_px: (0, 0),
            last_render_ms: 0.0,
            last_compute_info: None,
            viewport_cursor_xy: None,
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
            attr_dialog: AttributeComputeDialogState::default(),
            new_window_menu_open: false,
            pick_undo_stack: Vec::new(),
            flattener_env: detect_flattener_python(),
            flattener_params: FlattenerParams::default(),
            flattener_running: false,
            flattener_log: String::new(),
            flattener_task: None,
            flattener_artifacts: None,
            flatten_display_mode: FlattenDisplayMode::Original,
            flatten_original_backup: None,
            viz_tabs,
            active_viz_tab: 0,
            secondary_viz_tab: Some(1),
            tile_split_mode: false,
            next_viz_tab_id: 4,
            agent_bridge: Some(bridge_handle),
            agent_socket_path,
            agent_read_only: false,
            agent_modal_open: false,
            agent_provenance: Vec::new(),
            agent_next_seq: 1,
            agent_ops_count: 0,
        }
    }

    pub fn mark_frame_dirty(&mut self) {
        self.dirty_frame = true;
    }

    pub fn record_compute_duration(&mut self, label: impl Into<String>, elapsed_ms: f32) {
        self.last_compute_info = Some((label.into(), elapsed_ms.max(0.0)));
    }

    pub fn note_interactive_motion(&mut self) {
        self.last_interact_at = Some(Instant::now());
        self.dirty_frame = true;
    }

    pub fn consume_completed_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(done) = self.worker.take_completed() {
            if let Some(old_img) = self.frame_image.replace(done.image) {
                cx.drop_image(old_img, Some(window));
            }
            self.last_render_px = (done.width, done.height);
            self.last_render_ms = done.render_ms;
            self.last_scale_pct = done.scale_pct;
            self.last_was_preview = done.is_preview;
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

    /// Dispatch dirty GPU uploads and a render job to the background GPU thread without blocking UI!
    /// Uses fast 65% adaptive resolution scaling during drags/scrolls, then auto-refines to 100% HiDPI.
    pub fn ensure_rendered_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.renderer_err.is_some() {
            return;
        }
        let bounds = self.viewport_bounds.get();
        let scale = window.scale_factor();
        let full_w = ((f32::from(bounds.size.width) * scale).round() as u32).clamp(64, 2560);
        let full_h = ((f32::from(bounds.size.height) * scale).round() as u32).clamp(64, 1600);

        if full_w <= 64 && full_h <= 64 && self.frame_image.is_some() {
            return;
        }
        let size_changed = self.last_logical_px != (full_w, full_h);
        if !self.dirty_frame && !size_changed && self.frame_image.is_some() {
            return;
        }
        self.last_logical_px = (full_w, full_h);
        self.dirty_frame = false;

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
        if self.dirty_volume_3d && self.vol_render.enabled {
            let brick = Arc::new(self.volume.read_brick(self.volume.survey().full_sampling()));
            delta.volume_3d = Some(brick);
            self.dirty_volume_3d = false;
        }
        if self.dirty_interp {
            let geom = build_interp_geometry_with_geobodies(
                self.volume.survey(),
                self.z_exaggeration,
                &self.horizons,
                self.tracker_cfg.max_fault_tear_samples,
                &self.faults,
                &self.wells,
                &self.point_sets,
                &self.geobodies,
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

        let active_slice_ref = match self.drag_action {
            Some(DragAction::SlideSlice { target, .. }) => Some(target),
            _ => self.hovered_slice,
        };
        let highlighted_slice = match active_slice_ref {
            Some(SliceRef::Primary(axis)) => Some(axis),
            _ => None,
        };
        let highlighted_extra_slice = match active_slice_ref {
            Some(SliceRef::Extra(id)) => Some(id),
            _ => None,
        };

        let is_preview = self.is_actively_interacting();
        let (target_w, target_h, scale_pct) = if is_preview {
            let pw = ((full_w as f32 * 0.65).round() as u32).max(128);
            let ph = ((full_h as f32 * 0.65).round() as u32).max(128);
            (pw, ph, 65u8)
        } else {
            (full_w, full_h, 100u8)
        };

        let mut vol_params = self.vol_render.clone();
        vol_params.survey_half = self.volume.survey().scene_half_extents(self.z_exaggeration);
        if is_preview && vol_params.enabled {
            // Cut raymarch step count slightly while actively dragging for 120Hz responsiveness!
            vol_params.steps = vol_params.steps.min(84);
        }

        let params = RenderFrameParams {
            camera: self.camera.clone(),
            show_inline: self.show_inline,
            show_crossline: self.show_crossline,
            show_zslice: self.show_zslice,
            show_bbox: self.show_bbox,
            smooth_interp: self.smooth_interp,
            highlighted_slice,
            highlighted_extra_slice,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            overlay_enabled: self.overlay_enabled,
            volume: vol_params,
            background: [0.04, 0.05, 0.07],
        };

        self.worker.submit(
            delta,
            RenderJob {
                width: target_w,
                height: target_h,
                scale_pct,
                is_preview,
                params,
            },
        );

        // Schedule automatic crisp 100% HiDPI refinement pass once interaction pauses!
        if is_preview {
            self.refine_task = Some(cx.spawn_in(window, async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(145))
                    .await;
                let _ = this.update_in(cx, |this, _window, cx| {
                    if !this.is_actively_interacting() {
                        this.dirty_frame = true;
                        cx.notify();
                    }
                });
            }));
        } else {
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

        let ovl_spec = if self.overlay_enabled {
            ovl.map(|ov| (ov.values.as_slice(), ov.width, ov.height, &self.overlay_mapper))
        } else {
            None
        };
        let buf = render_scalar_2d_bgra(
            &prim.values,
            prim.width,
            prim.height,
            ovl_spec,
            &self.primary_mapper,
            self.smooth_interp,
            None,
        );
        let new_img = Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
        if let Some(old) = self.section_2d_images[slot].replace(new_img) {
            cx.drop_image(old, Some(window));
        }
        self.section_2d_dirty_axes[slot] = false;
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

    pub fn ensure_random_line_image(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.dirty_random_img && self.random_image.is_some() {
            return;
        }
        let s = &self.random_section.slice;
        let buf = render_scalar_2d_bgra(
            &s.values,
            s.width,
            s.height,
            None,
            &self.primary_mapper,
            self.smooth_interp,
            None,
        );
        let new_img = Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
        if let Some(old) = self.random_image.replace(new_img) {
            cx.drop_image(old, Some(window));
        }
        self.dirty_random_img = false;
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
        match axis {
            SliceAxis::Inline => {
                self.inline_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::Inline,
                    self.il_idx,
                ));
                self.inline_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::Inline,
                        self.il_idx,
                    ))
                });
                self.dirty_inline = true;
            }
            SliceAxis::Crossline => {
                self.crossline_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::Crossline,
                    self.xl_idx,
                ));
                self.crossline_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::Crossline,
                        self.xl_idx,
                    ))
                });
                self.dirty_crossline = true;
            }
            SliceAxis::ZSlice => {
                self.zslice_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::ZSlice,
                    self.z_idx,
                ));
                self.zslice_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::ZSlice,
                        self.z_idx,
                    ))
                });
                self.dirty_zslice = true;
            }
        }
        self.dirty_frame = true;
        if self.section_2d_axis == axis {
            self.dirty_section_2d = true;
        }
    }

    pub fn refresh_all_slices(&mut self) {
        self.refresh_slice(SliceAxis::Inline);
        self.refresh_slice(SliceAxis::Crossline);
        self.refresh_slice(SliceAxis::ZSlice);
        if !self.extra_slices.is_empty() {
            self.refresh_all_extra_slices();
        }
    }

    pub fn auto_clip_primary(&mut self) {
        let s = &self.inline_prim;
        if self.primary_attrib.is_symmetric() {
            let b = s.p98_abs.max(1e-5);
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
        let label = storage_label.into();
        let survey = volume.survey().clone();
        let arc_vol: Arc<dyn VolumeStore> = Arc::from(volume);
        self.volumes.reset_primary(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            label.clone(),
            "Loaded Survey",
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
        self.point_sets = vec![PointSet3D::new("Picked Points", [0.22, 0.95, 0.88, 1.0])];
        self.active_pointset = 0;
        self.extra_slices.clear();
        self.dirty_extra_slices = true;
        self.normalize_all_window_vis();
        self.random_waypoints = default_random_waypoints(&survey);
        self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
        self.dirty_random_img = true;
        self.dirty_section_2d = true;
        self.refresh_all_slices();
        self.auto_clip_primary();
        self.dirty_luts = true;
        self.dirty_geom = true;
        self.dirty_volume_3d = true;
        self.dirty_interp = true;
        self.dirty_frame = true;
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
            HorizonTracker::track_from_seeds_dip_guided(&brick, dil, dxl, hor, &self.tracker_cfg)
        } else {
            HorizonTracker::track_from_seeds(&brick, hor, &self.tracker_cfg)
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
        self.dirty_frame = true;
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
        }
        self.retrack_active_horizon();
    }

    pub fn pick_fault_at_hit(&mut self, hit: SlicePickHit) {
        if let Some(tab) = self.active_viz_window_mut()
            && let Some(slot) = tab.vis.faults.get_mut(0)
        {
            *slot = true;
        }
        if let Some(flt) = self.faults.first_mut() {
            flt.visible = true;
            flt.add_pick(hit.il_f, hit.xl_f, hit.z_f);
            self.pick_undo_stack.push(PickUndoEntry::FaultPick(0));
            self.dirty_interp = true;
            self.dirty_frame = true;
            self.status_msg = format!(
                "Picked fault stick point on {} ({} total pts)",
                hit.axis.label(),
                flt.total_points()
            );
        }
    }

    pub fn sample_volume_at_hit(&self, hit: &SlicePickHit) -> f32 {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let z = (hit.z_f.round() as usize).min(s.n_z().saturating_sub(1));
        self.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0)
    }

    pub fn open_segy_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SEG-Y Seismic", &["sgy", "segy", "SGY", "SEGY"])
            .pick_file()
        {
            match load_segy_file(&path, self.segy_mapping) {
                Ok(res) => {
                    let s = res.volume.survey();
                    let msg = format!(
                        "Loaded {} ({}x{}x{}, {} traces)",
                        s.name,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z(),
                        res.trace_count
                    );
                    self.load_volume(Box::new(res.volume), "SEG-Y RAM", res.textual_header, msg);
                }
                Err(e) => self.status_msg = format!("SEG-Y load failed: {e}"),
            }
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
                    let label = format!("MMAP {}^3", bv.brick_dim());
                    let msg = format!(
                        "Opened mmap {} ({}x{}x{})",
                        s.name,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z()
                    );
                    let hdr = format!("Memory-mapped BrickedVolume: {}", path.display());
                    self.load_volume(Box::new(bv), label, hdr, msg);
                }
                Err(e) => self.status_msg = format!("Failed to open .sbrk: {e}"),
            }
        }
    }

    pub fn save_bricked_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("survey_64.sbrk")
            .add_filter("SeisTect Bricked Volume", &["sbrk"])
            .save_file()
        {
            match BrickedVolume::write_from_store(&path, self.volume.as_ref(), DEFAULT_BRICK_DIM) {
                Ok(()) => match BrickedVolume::open(&path) {
                    Ok(bv) => {
                        self.volume = Box::new(bv);
                        self.storage_label = format!("MMAP {DEFAULT_BRICK_DIM}^3");
                        self.engine.invalidate();
                        self.status_msg = format!("Switched to 64^3 mmap volume: {}", path.display());
                    }
                    Err(e) => self.status_msg = format!("Saved .sbrk, reopen failed: {e}"),
                },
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

    pub fn apply_quick_look(&mut self, look: usize) {
        match look {
            0 => {
                // Raw Seismic
                self.primary_attrib = AttributeKind::RawAmplitude;
                self.primary_mapper.preset = ColormapPreset::SeismicRwb;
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

    pub fn cycle_primary_colormap(&mut self) {
        let cur = ColormapPreset::ALL
            .iter()
            .position(|&p| p == self.primary_mapper.preset)
            .unwrap_or(0);
        self.primary_mapper.preset = ColormapPreset::ALL[(cur + 1) % ColormapPreset::ALL.len()];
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
        self.volumes.reset_primary(
            format!("{} (Raw)", f3_survey.name),
            VolumeRole::SeismicRaw,
            f3.storage_label.clone(),
            "F3 Netherlands Offshore 3D",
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
        self.point_sets = f3.point_sets;
        self.active_pointset = 0;
        self.wells = f3.wells;
        self.expanded_wells = vec![true; self.wells.len()];
        self.active_well = 0;
        self.normalize_all_window_vis();
        self.primary_attrib = AttributeKind::RawAmplitude;
        self.primary_mapper.preset = ColormapPreset::SeismicRwb;
        self.overlay_enabled = false;
        self.random_waypoints = default_random_waypoints(&survey);
        self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
        self.dirty_random_img = true;
        self.dirty_section_2d = true;
        self.refresh_all_slices();
        self.auto_clip_primary();
        self.dirty_luts = true;
        self.dirty_geom = true;
        self.dirty_volume_3d = true;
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

    pub fn compute_active_trace_fft(&self) -> (Vec<f32>, Vec<f32>) {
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
        self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
        self.dirty_random_img = true;
        self.dirty_volume_3d = true;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.dirty_luts = true;
        self.refresh_all_slices();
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
        self.refresh_all_slices();
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.dirty_frame = true;
        self.status_msg = format!(
            "Focused IL {} · XL {} · Z {:.0} {}",
            s.inline.value_at(self.il_idx),
            s.crossline.value_at(self.xl_idx),
            s.z.value_at(self.z_idx),
            s.z_domain.unit_label()
        );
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
     - Left-Drag on Slice: Pick & drag slice in 3D space\n\
     - Left-Drag Empty / Alt+Left-Drag: Orbit  |  Right/Middle-Drag: Pan  |  Scroll: Zoom\n\
     - Right-Click on slice: Context menu  |  Double-Click: Focus camera"
}

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

/// Sample a 2D `f32` seismic grid at continuous pixel coordinates `(fx, fy)` in amplitude space.
/// Uses Catmull-Rom bicubic interpolation when `smooth == true` (with automatic NaN-safe
/// bilinear/nearest fallback near gaps), or crisp nearest-neighbor when `smooth == false`.
pub fn sample_grid_2d(
    values: &[f32],
    src_w: usize,
    src_h: usize,
    fx: f32,
    fy: f32,
    smooth: bool,
) -> f32 {
    if src_w == 0 || src_h == 0 || values.is_empty() {
        return 0.0;
    }
    let max_x = (src_w - 1) as isize;
    let max_y = (src_h - 1) as isize;
    if !smooth || src_w < 2 || src_h < 2 {
        let ix = (fx.round() as isize).clamp(0, max_x) as usize;
        let iy = (fy.round() as isize).clamp(0, max_y) as usize;
        return values.get(iy * src_w + ix).copied().unwrap_or(f32::NAN);
    }

    let x0 = fx.floor() as isize;
    let y0 = fy.floor() as isize;
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);

    let at = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, max_x) as usize;
        let cy = y.clamp(0, max_y) as usize;
        values[cy * src_w + cx]
    };

    // Check center 2x2 neighborhood first for NaN gaps
    let c00 = at(x0, y0);
    let c10 = at(x0 + 1, y0);
    let c01 = at(x0, y0 + 1);
    let c11 = at(x0 + 1, y0 + 1);
    if !c00.is_finite() || !c10.is_finite() || !c01.is_finite() || !c11.is_finite() {
        let ix = (fx.round() as isize).clamp(0, max_x) as usize;
        let iy = (fy.round() as isize).clamp(0, max_y) as usize;
        return values[iy * src_w + ix];
    }

    // Separable 4x4 Catmull-Rom bicubic in f32 amplitude space
    let mut rows = [0.0f32; 4];
    for (rj, dy) in (-1isize..=2).enumerate() {
        let y = y0 + dy;
        let v0 = at(x0 - 1, y);
        let v1 = at(x0, y);
        let v2 = at(x0 + 1, y);
        let v3 = at(x0 + 2, y);
        if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() || !v3.is_finite() {
            // Clean bilinear fallback near horizon/hiatus gap boundaries
            let top = c00 + (c10 - c00) * tx;
            let bot = c01 + (c11 - c01) * tx;
            return top + (bot - top) * ty;
        }
        rows[rj] = catmull_rom(v0, v1, v2, v3, tx);
    }
    catmull_rom(rows[0], rows[1], rows[2], rows[3], ty)
}

fn target_2d_dims(src_w: usize, src_h: usize) -> (usize, usize) {
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    // Upsample small seismic grids cleanly to crisp ~1100–1440px display resolution so
    // amplitude interpolation happens BEFORE colormap LUT lookup (sharp white zero-crossings!).
    let scale_x = (1280.0 / sw as f32).clamp(1.0, 6.0);
    let scale_y = (1080.0 / sh as f32).clamp(1.0, 5.0);
    let dst_w = ((sw as f32 * scale_x).round() as usize).clamp(sw, 1600);
    let dst_h = ((sh as f32 * scale_y).round() as usize).clamp(sh, 1280);
    (dst_w, dst_h)
}

/// High-resolution parallel 2D seismic rasterizer: resamples `f32` amplitudes via Catmull-Rom
/// bicubic interpolation BEFORE applying the 256-entry colormap LUT, outputting GPUI-native BGRA.
pub fn render_scalar_2d_bgra(
    values: &[f32],
    src_w: usize,
    src_h: usize,
    overlay: Option<(&[f32], usize, usize, &ColorMapper)>,
    primary: &ColorMapper,
    smooth: bool,
    nan_bgra: Option<[u8; 4]>,
) -> RgbaImage {
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    let (dst_w, dst_h) = target_2d_dims(sw, sh);

    let p_lut = primary.build_lut_256();
    let (p_lo, p_hi) = primary.effective_range();
    let p_span = (p_hi - p_lo).max(1e-6);

    let ovl_prep = overlay.map(|(ov, ow, oh, om)| {
        let (o_lo, o_hi) = om.effective_range();
        (
            ov,
            ow.max(1),
            oh.max(1),
            om.build_lut_256(),
            o_lo,
            (o_hi - o_lo).max(1e-6),
            om.opacity,
        )
    });

    let sx_ratio = if dst_w > 1 {
        (sw - 1) as f32 / (dst_w - 1) as f32
    } else {
        0.0
    };
    let sy_ratio = if dst_h > 1 {
        (sh - 1) as f32 / (dst_h - 1) as f32
    } else {
        0.0
    };

    let mut bgra = vec![0u8; dst_w * dst_h * 4];
    bgra.par_chunks_mut(dst_w * 4)
        .enumerate()
        .for_each(|(dy, row)| {
            let fy = dy as f32 * sy_ratio;
            for dx in 0..dst_w {
                let fx = dx as f32 * sx_ratio;
                let v = sample_grid_2d(values, sw, sh, fx, fy, smooth);
                let out_px = if !v.is_finite() {
                    if let Some(bg) = nan_bgra {
                        bg
                    } else {
                        [24, 17, 13, 255]
                    }
                } else {
                    let t = ((v - p_lo) / p_span).clamp(0.0, 1.0);
                    let mut rgb = p_lut[((t * 255.0).round() as usize).min(255)];

                    if let Some((ov, ow, oh, ref o_lut, o_lo, o_span, o_op)) = ovl_prep {
                        let ofx = if dst_w > 1 {
                            (dx as f32 / (dst_w - 1) as f32) * (ow - 1) as f32
                        } else {
                            0.0
                        };
                        let ofy = if dst_h > 1 {
                            (dy as f32 / (dst_h - 1) as f32) * (oh - 1) as f32
                        } else {
                            0.0
                        };
                        let ov_val = sample_grid_2d(ov, ow, oh, ofx, ofy, smooth);
                        if ov_val.is_finite() {
                            let ot = ((ov_val - o_lo) / o_span).clamp(0.0, 1.0);
                            let ocol = o_lut[((ot * 255.0).round() as usize).min(255)];
                            let a = (ocol[3] as f32 / 255.0) * o_op;
                            for ch in 0..3 {
                                rgb[ch] = ((rgb[ch] as f32) * (1.0 - a) + (ocol[ch] as f32) * a)
                                    .round()
                                    .clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                    [rgb[2], rgb[1], rgb[0], 255]
                };
                let off = dx * 4;
                row[off..off + 4].copy_from_slice(&out_px);
            }
        });

    RgbaImage::from_raw(dst_w as u32, dst_h as u32, bgra)
        .unwrap_or_else(|| RgbaImage::new(1, 1))
}

/// High-resolution parallel 2D Spectral / Horizon Probe RGB rasterizer: resamples `R, G, B`
/// float channels in amplitude space BEFORE scaling/clamping and outputs GPUI-native BGRA.
#[allow(clippy::too_many_arguments)]
pub fn render_rgb_2d_bgra(
    src_w: usize,
    src_h: usize,
    r_vals: &[f32],
    g_vals: &[f32],
    b_vals: &[f32],
    sr: f32,
    sg: f32,
    sb: f32,
    log_scale: bool,
    smooth: bool,
) -> RgbaImage {
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    let (dst_w, dst_h) = target_2d_dims(sw, sh);
    let sx_ratio = if dst_w > 1 {
        (sw - 1) as f32 / (dst_w - 1) as f32
    } else {
        0.0
    };
    let sy_ratio = if dst_h > 1 {
        (sh - 1) as f32 / (dst_h - 1) as f32
    } else {
        0.0
    };
    let transform = |v: f32| -> f32 {
        let a = v.abs();
        if log_scale { (1.0 + a * 8.0).ln() } else { a }
    };

    let mut bgra = vec![0u8; dst_w * dst_h * 4];
    bgra.par_chunks_mut(dst_w * 4)
        .enumerate()
        .for_each(|(dy, row)| {
            let fy = dy as f32 * sy_ratio;
            for dx in 0..dst_w {
                let fx = dx as f32 * sx_ratio;
                let rv = sample_grid_2d(r_vals, sw, sh, fx, fy, smooth);
                let gv = sample_grid_2d(g_vals, sw, sh, fx, fy, smooth);
                let bv = sample_grid_2d(b_vals, sw, sh, fx, fy, smooth);
                let px_bgra = if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
                    [24, 17, 13, 255]
                } else {
                    let r = ((transform(rv) / sr).clamp(0.0, 1.0) * 255.0) as u8;
                    let g = ((transform(gv) / sg).clamp(0.0, 1.0) * 255.0) as u8;
                    let b = ((transform(bv) / sb).clamp(0.0, 1.0) * 255.0) as u8;
                    [b, g, r, 255]
                };
                let off = dx * 4;
                row[off..off + 4].copy_from_slice(&px_bgra);
            }
        });

    RgbaImage::from_raw(dst_w as u32, dst_h as u32, bgra)
        .unwrap_or_else(|| RgbaImage::new(1, 1))
}

#[cfg(test)]
mod render_2d_tests {
    use super::*;

    #[test]
    fn high_res_float_resampling_preserves_crisp_white_zero_crossing() {
        // Vertical step from -1.0 (blue) to +1.0 (red) across 4 rows.
        // Float-space interpolation passes through 0.0 -> crisp white (R,G,B > 235),
        // NOT muddy RGB-blended purple!
        let src_w = 4;
        let src_h = 4;
        let mut vals = vec![0.0f32; src_w * src_h];
        for y in 0..src_h {
            for x in 0..src_w {
                vals[y * src_w + x] = if y < 2 { -1.0 } else { 1.0 };
            }
        }
        let mapper = ColorMapper {
            preset: ColormapPreset::SeismicRwb,
            clip_min: -1.0,
            clip_max: 1.0,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
        };
        let img = render_scalar_2d_bgra(&vals, src_w, src_h, None, &mapper, true, None);
        assert!(img.width() >= src_w as u32 && img.height() >= src_h as u32);
        // Exact midpoint in float space must evaluate to 0.0
        let mid_amp = sample_grid_2d(&vals, src_w, src_h, 1.5, 1.5, true);
        assert!(mid_amp.abs() < 1e-4, "expected 0.0 at midpoint, got {mid_amp}");
        // And the rendered column must pass cleanly through near-white (high green channel > 180),
        // never muddy RGB-blended purple (where green stays low ~30)!
        let x = img.width() / 2;
        let has_white_crossing = (0..img.height()).any(|y| {
            let p = img.get_pixel(x, y).0;
            p[0] > 160 && p[1] > 185 && p[2] > 160
        });
        assert!(
            has_white_crossing,
            "expected crisp white zero crossing in float-space upsampling"
        );
    }
}
