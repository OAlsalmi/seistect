use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime};

use gpui::{Bounds, Context, Pixels, Point, RenderImage, SharedString, Task, Window};
use image::{Frame, RgbaImage};
use seis_attrib::{
    AttributeEngine, AttributeKind, BackendBenchmark, ComputeBackend, DipConfig, MojoBackend,
    RustCpuBackend, SpectralRgbResult, WgpuComputeBackend, compute_gsd_rgb_fused_bricks,
    compute_structure_tensor_dip,
};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling};
use seis_agent::{WorkspaceSnapshot, WorkspaceUndoStack};
use seis_interp::{
    FaultSurface, FindingStatus, Geobody3D, GeologicalHypothesis, GeologicalStructure,
    GeologicalSynthesis, GeometryRef, GridInterpMode, HighlightState, Horizon3D,
    HorizonOracleReport, HorizonTracker, InterpGridRegion, PointSet3D,
    Polygon3D, RgtOracleReport, SeedPoint, StructureStatus, TrackerConfig, WellBore,
    WellTieReport, canonical_kind_label, compute_polygon_roi_stats,
    default_color_for_structure_kind, generate_synthetic_pointsets, generate_synthetic_wells,
    parse_las_2_0, run_autonomous_discovery_scan,
};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, InMemoryVolume, ProjectWorkspace, RandomLineSection,
    RecentProjectEntry, SegyHeaderMapping, SharedVolume, SyntheticConfig, VolumeBacking, VolumeId,
    VolumeRegistry, VolumeRole, VolumeStore, extract_random_line, generate_synthetic_volume,
    load_recent_projects, write_segy_file,
};
use serde::{Deserialize, Serialize};
use seis_render::{
    DEFAULT_POOL_SLOT_GRID, ExtraSliceUpload, OrbitCamera,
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
    BrickPoolStreamRequest, ExtraSlicesUpload, GeometryUpload, GpuSyncDelta, InterpBuildRequest,
    RenderJob, RenderWorker, SliceInterpRequest, Volume3dRequest,
};
use crate::slice_dialog::SceneSliceObject;
use crate::viz_tabs::{VizWindow, VizWindowKind, WindowVisibility};

/// Controls which contour lines receive elevation annotations in 3D viewports & 2D horizon maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourLabelMode {
    /// Annotate every contour level (major index contours with units + minor contours wherever clear).
    #[default]
    AllContours,
    /// Annotate only major index contours (every 5th minor interval).
    MajorOnly,
    /// Hide numeric contour annotations while keeping contour lines visible.
    Off,
}

impl ContourLabelMode {
    pub const ALL: [Self; 3] = [Self::AllContours, Self::MajorOnly, Self::Off];

    pub fn label(self) -> &'static str {
        match self {
            Self::AllContours => "All",
            Self::MajorOnly => "Major",
            Self::Off => "Off",
        }
    }
}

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
    /// Click 2+ points on a 2D Map to draw an `A — A'` arbitrary cross-section line.
    DrawArbitraryLine,
    /// Click any feature on a 2D Map/Section to drop a spatial pin & attach its ROI + PNG to Agent Chat.
    PinToChat,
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
    NewProject,
    CloseProject,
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

/// Accordion object group in the left Project Tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TreeGroup {
    Structures,
    Surveys,
    Surfaces,
    Faults,
    Points,
    Polygons,
    Wells,
    Geobodies,
}

impl TreeGroup {
    pub const ALL: [Self; 8] = [
        Self::Structures,
        Self::Surveys,
        Self::Surfaces,
        Self::Faults,
        Self::Points,
        Self::Polygons,
        Self::Wells,
        Self::Geobodies,
    ];

    pub fn search_placeholder(self) -> &'static str {
        match self {
            Self::Structures => "Search structures...",
            Self::Surveys => "Search volumes & slices...",
            Self::Surfaces => "Search horizons...",
            Self::Faults => "Search faults...",
            Self::Points => "Search point sets & picks...",
            Self::Polygons => "Search polygons...",
            Self::Wells => "Search wells & curves...",
            Self::Geobodies => "Search geobodies...",
        }
    }
}

/// Which search box in the Project Tree currently captures keyboard input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeSearchTarget {
    Global,
    Group(TreeGroup),
}

#[derive(Clone, Debug)]
pub struct AutoInterpretConfig {
    pub include_attributes: bool,
    pub include_surfaces: bool,
    pub include_faults: bool,
    pub include_channels: bool,
    pub include_salt_dhi: bool,
    pub include_closures: bool,
    pub include_rgt_flatten: bool,
}

impl Default for AutoInterpretConfig {
    fn default() -> Self {
        Self {
            include_attributes: true,
            include_surfaces: true,
            include_faults: true,
            include_channels: true,
            include_salt_dhi: true,
            include_closures: true,
            include_rgt_flatten: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoInterpretPreset {
    WholeVolumeAll,
    SurfacesOnly,
    FaultsOnly,
    ChannelsOnly,
    AttributesSuiteOnly,
    TrapsAndDhiOnly,
    RgtWheelerOnly,
    Custom,
}

impl AutoInterpretPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::WholeVolumeAll => "Whole-Volume AI Interpretation",
            Self::SurfacesOnly => "AI Surfaces, Unconformities & Well Ties",
            Self::FaultsOnly => "AI 3D Fault Framework",
            Self::ChannelsOnly => "AI 3D Channels & Geomorphology",
            Self::AttributesSuiteOnly => "AI Adaptive Attribute Screening",
            Self::TrapsAndDhiOnly => "AI Closures, Salt & DHI Audit",
            Self::RgtWheelerOnly => "AI Flattening, RGT & Wheeler Stratigraphy",
            Self::Custom => "Custom AI Interpretation Mission",
        }
    }
}

#[derive(Clone, Debug)]
pub enum PostJobAction {
    /// Post a structured run summary into the Agent Co-Pilot feed and optionally trigger
    /// an automated AI visual inspection & critique turn immediately after the pipeline finishes.
    SummarizeInChat {
        preset_label: String,
        chain_ai_review: bool,
    },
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

/// Cached screen-space 3D contour elevation label so GPUI repaints without camera/contour changes
/// skip all 3D projection, sorting, and overlap decluttering.
#[derive(Debug, Clone)]
pub struct ProjectedContourLabel {
    pub sx: f32,
    pub sy: f32,
    pub is_major: bool,
    pub text: SharedString,
    pub hor_col: u32,
    pub opacity: f32,
}

/// Per-tab runtime render/image caches keyed by `VizWindow::id`, preventing collisions when
/// two 3D, two 2D Map, or two Wheeler windows are tiled side-by-side in 2-Up mode.
/// Cached UV-projected 2D horizon map contours & label anchors (`Arc`-shared so hover/pan/swipe
/// hit with zero polyline re-allocations or Marching Squares recomputation).
#[derive(Default)]
pub struct CachedMapContoursUv {
    pub polylines: Vec<(bool, Vec<(f32, f32)>)>,
    pub secondary_polylines: Vec<(u32, Vec<(f32, f32)>)>,
    pub raw_labels: Vec<(f32, f32, bool, String)>,
}

/// Cached 2D fault-plane slice/horizon intersections, heave polygons, stick control nodes & labels
/// (`Arc`-shared so panning, zooming, or hovering never re-runs `intersect_fault_with_horizon` or
/// `build_grid_mesh(8, 24)`).
#[derive(Default)]
pub struct CachedFaultOverlays2D {
    pub fault_lines: Vec<(u32, bool, Vec<(f32, f32)>)>,
    pub fault_heave_polys: Vec<(u32, Vec<(f32, f32)>)>,
    pub fault_nodes: Vec<(u32, bool, f32, f32)>,
    pub fault_labels: Vec<(u32, bool, f32, f32, String)>,
}

/// Isolated lightweight GPUI child entity for the 24px 2D viewport hover coordinate/amplitude readout.
/// Updating this entity on mouse-move repaints ONLY this 1-line label — zero `SeisWorkstation` root
/// re-renders (0% CPU on 2D canvas, 3D viewport, Object Tree, Ribbon, and Agent Chat during hover!).
#[derive(Default)]
pub struct Hover2DReadout {
    pub text: String,
    pub fallback: String,
    pub has_hover: bool,
}

impl gpui::Render for Hover2DReadout {
    fn render(
        &mut self,
        _window: &mut gpui::Window,
        _cx: &mut gpui::Context<Self>,
    ) -> impl gpui::IntoElement {
        use gpui::{ParentElement, Styled, div, px};
        let shown = if self.has_hover && !self.text.is_empty() {
            self.text.clone()
        } else {
            self.fallback.clone()
        };
        div()
            .h(px(24.))
            .px(px(10.))
            .bg(crate::theme::c(crate::theme::BG_HEADER))
            .border_t_1()
            .border_color(crate::theme::c(crate::theme::BORDER_SUBTLE))
            .flex()
            .items_center()
            .text_size(px(11.))
            .text_color(crate::theme::c(crate::theme::TEXT_MUTED))
            .child(shown)
    }
}

#[inline]
pub(crate) fn srgb_u8_to_linear(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb_u8(x: f32) -> u8 {
    static LUT: std::sync::OnceLock<[u8; 8192]> = std::sync::OnceLock::new();
    let c = x.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        return (c * 12.92 * 255.0).round() as u8;
    }
    let lut = LUT.get_or_init(|| {
        let mut arr = [0u8; 8192];
        for (i, slot) in arr.iter_mut().enumerate() {
            let v = i as f32 / 8191.0;
            let s = if v <= 0.0031308 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        arr
    });
    lut[((c * 8191.0).round() as usize).min(8191)]
}

#[inline]
fn sample_slice_bilinear_f32(src: &[f32], sw: usize, sh: usize, fx: f32, fy: f32) -> f32 {
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);
    let fx = fx.clamp(0.0, max_x as f32);
    let fy = fy.clamp(0.0, max_y as f32);
    let x0 = (fx.floor() as usize).min(max_x);
    let y0 = (fy.floor() as usize).min(max_y);
    let x1 = (x0 + 1).min(max_x);
    let y1 = (y0 + 1).min(max_y);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let r0 = y0 * sw;
    let r1 = y1 * sw;
    let v00 = src[r0 + x0];
    let v10 = src[r0 + x1];
    let v01 = src[r1 + x0];
    let v11 = src[r1 + x1];
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

#[inline]
fn sample_slice_bicubic_f32(src: &[f32], sw: usize, sh: usize, fx: f32, fy: f32) -> f32 {
    if sw < 4 || sh < 4 {
        return sample_slice_bilinear_f32(src, sw, sh, fx, fy);
    }
    let max_x = (sw - 1) as isize;
    let max_y = (sh - 1) as isize;
    let fx = fx.clamp(0.0, max_x as f32);
    let fy = fy.clamp(0.0, max_y as f32);
    let bx = fx.floor() as isize;
    let by = fy.floor() as isize;
    let wx = catmull_rom_w(fx - bx as f32);
    let wy = catmull_rom_w(fy - by as f32);
    let xs = [
        (bx - 1).clamp(0, max_x) as usize,
        bx.clamp(0, max_x) as usize,
        (bx + 1).clamp(0, max_x) as usize,
        (bx + 2).clamp(0, max_x) as usize,
    ];
    let ys = [
        (by - 1).clamp(0, max_y) as usize,
        by.clamp(0, max_y) as usize,
        (by + 1).clamp(0, max_y) as usize,
        (by + 2).clamp(0, max_y) as usize,
    ];
    let mut acc = 0.0f32;
    for j in 0..4 {
        let row = &src[ys[j] * sw..(ys[j] + 1) * sw];
        let rv = row[xs[0]] * wx[0] + row[xs[1]] * wx[1] + row[xs[2]] * wx[2] + row[xs[3]] * wx[3];
        acc += rv * wy[j];
    }
    acc
}

/// Fast parallel 2-pass separable Catmull-Rom bicubic resampler for an arbitrary normalized crop
/// `uv_crop = (u0, u1, v0, v1)` directly into exact physical viewport pixels `(dw, dh)`.
/// Only processes source rows intersecting `[v0..v1]` so zoomed-in 2D views are both razor-sharp
/// and up to 16× faster than full-slice resampling.
pub fn resample_slice_crop_bicubic(
    src: &[f32],
    sw: usize,
    sh: usize,
    uv_crop: (f32, f32, f32, f32),
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    use rayon::prelude::*;

    let dw = dw.max(1);
    let dh = dh.max(1);
    if sw == 0 || sh == 0 || src.len() < sw * sh {
        return vec![0.0; dw * dh];
    }
    let u0 = uv_crop.0.clamp(0.0, 1.0);
    let u1 = uv_crop.1.clamp(u0, 1.0);
    let v0 = uv_crop.2.clamp(0.0, 1.0);
    let v1 = uv_crop.3.clamp(v0, 1.0);

    if sw < 4 || sh < 4 {
        let max_x = (sw - 1) as f32;
        let max_y = (sh - 1) as f32;
        let du = if dw > 1 { (u1 - u0) / (dw - 1) as f32 } else { 0.0 };
        let dv = if dh > 1 { (v1 - v0) / (dh - 1) as f32 } else { 0.0 };
        let mut out = vec![0.0f32; dw * dh];
        out.par_chunks_exact_mut(dw).enumerate().for_each(|(dy, row)| {
            let fy = (v0 + dy as f32 * dv) * max_y;
            for (dx, dst) in row.iter_mut().enumerate() {
                let fx = (u0 + dx as f32 * du) * max_x;
                *dst = sample_slice_bilinear_f32(src, sw, sh, fx, fy);
            }
        });
        return out;
    }

    let max_x = (sw - 1) as isize;
    let max_y = (sh - 1) as isize;
    let du = if dw > 1 { (u1 - u0) / (dw - 1) as f32 } else { 0.0 };
    let dv = if dh > 1 { (v1 - v0) / (dh - 1) as f32 } else { 0.0 };

    let x_taps: Vec<(usize, usize, usize, usize, [f32; 4])> = (0..dw)
        .map(|dx| {
            let fx = (u0 + dx as f32 * du) * max_x as f32;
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

    let fy_min = v0 * max_y as f32;
    let fy_max = v1 * max_y as f32;
    let y_lo = ((fy_min.floor() as isize) - 1).clamp(0, max_y) as usize;
    let y_hi = ((fy_max.floor() as isize) + 2).clamp(0, max_y) as usize;
    let strip_h = (y_hi - y_lo + 1).max(1);

    // Pass 1: Horizontal Catmull-Rom only across source rows overlapping [v0..v1]
    let mut horiz = vec![0.0f32; dw * strip_h];
    horiz
        .par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(sy, dst_row)| {
            let src_y = y_lo + sy;
            let src_row = &src[src_y * sw..(src_y + 1) * sw];
            for (dx, &(x0, x1, x2, x3, w)) in x_taps.iter().enumerate() {
                dst_row[dx] = src_row[x0] * w[0]
                    + src_row[x1] * w[1]
                    + src_row[x2] * w[2]
                    + src_row[x3] * w[3];
            }
        });

    // Pass 2: Vertical Catmull-Rom directly into (dw x dh)
    let mut out = vec![0.0f32; dw * dh];
    let max_sy = (strip_h - 1) as isize;
    out.par_chunks_exact_mut(dw)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let fy = (v0 + dy as f32 * dv) * max_y as f32;
            let by = fy.floor() as isize;
            let w = catmull_rom_w(fy - by as f32);
            let i0 = ((by - 1).clamp(0, max_y) - y_lo as isize).clamp(0, max_sy) as usize;
            let i1 = (by.clamp(0, max_y) - y_lo as isize).clamp(0, max_sy) as usize;
            let i2 = ((by + 1).clamp(0, max_y) - y_lo as isize).clamp(0, max_sy) as usize;
            let i3 = ((by + 2).clamp(0, max_y) - y_lo as isize).clamp(0, max_sy) as usize;
            let r0 = &horiz[i0 * dw..][..dw];
            let r1 = &horiz[i1 * dw..][..dw];
            let r2 = &horiz[i2 * dw..][..dw];
            let r3 = &horiz[i3 * dw..][..dw];
            for dx in 0..dw {
                dst_row[dx] = r0[dx] * w[0] + r1[dx] * w[1] + r2[dx] * w[2] + r3[dx] * w[3];
            }
        });
    out
}

/// Exact 3D-`fs_slice`-parity 2D seismic viewport renderer (BGRA8 output for zero-copy GPUI `RenderImage`).
/// - Renders the visible crop `uv_crop = (u0, u1, v0, v1)` directly to exact 1:1 physical HiDPI pixels `(out_w, out_h)`.
/// - Uses separable Catmull-Rom bicubic when magnified / 1:1 (`footprint <= 0.78`), matching `sample_r32_bicubic`.
/// - Uses 4× Rotated-Grid Super-Sampling (RGSS) in linear HDR light when minified (`footprint > 0.78`),
///   matching `shaders.wgsl::fs_slice` to eliminate jagged/dotted moiré on dense seismic reflectors.
/// - Composites primary + overlay in exact linear light with sub-LUT linear interpolation.
#[allow(clippy::too_many_arguments)]
pub fn render_slice_viewport_bgra_par(
    prim_vals: &[f32],
    pw: usize,
    ph: usize,
    ovl: Option<(&[f32], usize, usize)>,
    uv_crop: (f32, f32, f32, f32),
    out_w: usize,
    out_h: usize,
    primary_mapper: &ColorMapper,
    overlay_mapper: Option<&ColorMapper>,
    smooth_interp: bool,
) -> Option<Arc<RenderImage>> {
    use rayon::prelude::*;

    let pw = pw.max(1);
    let ph = ph.max(1);
    let out_w = out_w.clamp(1, 3840);
    let out_h = out_h.clamp(1, 2160);
    if prim_vals.len() < pw * ph {
        return None;
    }
    let u0 = uv_crop.0.clamp(0.0, 1.0);
    let u1 = uv_crop.1.clamp(u0 + 1e-6, 1.0).min(1.0);
    let v0 = uv_crop.2.clamp(0.0, 1.0);
    let v1 = uv_crop.3.clamp(v0 + 1e-6, 1.0).min(1.0);

    let p_lut = primary_mapper.build_lut_256();
    let mut p_lut_lin = [[0.0f32; 3]; 256];
    for i in 0..256 {
        p_lut_lin[i] = [
            srgb_u8_to_linear(p_lut[i][0]),
            srgb_u8_to_linear(p_lut[i][1]),
            srgb_u8_to_linear(p_lut[i][2]),
        ];
    }

    let (has_ovl, o_lut_lin, o_op) = if let (Some((ov, ow, oh)), Some(om)) = (ovl, overlay_mapper)
        && ow > 0
        && oh > 0
        && ov.len() >= ow * oh
        && om.opacity > 0.001
    {
        let o_lut = om.build_lut_256();
        let mut ol = [[0.0f32; 4]; 256];
        for i in 0..256 {
            ol[i] = [
                srgb_u8_to_linear(o_lut[i][0]),
                srgb_u8_to_linear(o_lut[i][1]),
                srgb_u8_to_linear(o_lut[i][2]),
                o_lut[i][3] as f32 / 255.0,
            ];
        }
        (true, ol, om.opacity.clamp(0.0, 1.0))
    } else {
        (false, [[0.0f32; 4]; 256], 0.0)
    };

    #[inline]
    fn sample_lut_lin3(lut: &[[f32; 3]; 256], t: f32) -> [f32; 3] {
        let pos = t.clamp(0.0, 1.0) * 255.0;
        let i0 = (pos.floor() as usize).min(255);
        let i1 = (i0 + 1).min(255);
        let f = pos - i0 as f32;
        let c0 = lut[i0];
        let c1 = lut[i1];
        [
            c0[0] + (c1[0] - c0[0]) * f,
            c0[1] + (c1[1] - c0[1]) * f,
            c0[2] + (c1[2] - c0[2]) * f,
        ]
    }

    #[inline]
    fn sample_lut_lin4(lut: &[[f32; 4]; 256], t: f32) -> [f32; 4] {
        let pos = t.clamp(0.0, 1.0) * 255.0;
        let i0 = (pos.floor() as usize).min(255);
        let i1 = (i0 + 1).min(255);
        let f = pos - i0 as f32;
        let c0 = lut[i0];
        let c1 = lut[i1];
        [
            c0[0] + (c1[0] - c0[0]) * f,
            c0[1] + (c1[1] - c0[1]) * f,
            c0[2] + (c1[2] - c0[2]) * f,
            c0[3] + (c1[3] - c0[3]) * f,
        ]
    }

    let max_px_f = (pw - 1) as f32;
    let max_py_f = (ph - 1) as f32;
    let du = if out_w > 1 { (u1 - u0) / (out_w - 1) as f32 } else { 0.0 };
    let dv = if out_h > 1 { (v1 - v0) / (out_h - 1) as f32 } else { 0.0 };
    let footprint = (du * max_px_f).max(dv * max_py_f);

    let mut bgra = vec![0u8; out_w * out_h * 4];

    if !smooth_interp {
        // Exact nearest-neighbor matching 3D `smooth_flag == 0`
        bgra.par_chunks_exact_mut(out_w * 4)
            .enumerate()
            .for_each(|(py, row_bytes)| {
                let v = v0 + py as f32 * dv;
                let sy = ((v * max_py_f).round() as usize).min(ph - 1);
                let prow = &prim_vals[sy * pw..(sy + 1) * pw];
                let ovl_row = if has_ovl && let Some((ov, ow, oh)) = ovl {
                    let osy = ((v * (oh - 1) as f32).round() as usize).min(oh - 1);
                    Some((&ov[osy * ow..(osy + 1) * ow], ow))
                } else {
                    None
                };
                for px in 0..out_w {
                    let u = u0 + px as f32 * du;
                    let sx = ((u * max_px_f).round() as usize).min(pw - 1);
                    let t = primary_mapper.normalize_value(prow[sx]);
                    let mut lin = sample_lut_lin3(&p_lut_lin, t);
                    if let (Some((orow, ow)), Some(om)) = (ovl_row, overlay_mapper) {
                        let osx = ((u * (ow - 1) as f32).round() as usize).min(ow - 1);
                        let ot = om.normalize_value(orow[osx]);
                        let oc = sample_lut_lin4(&o_lut_lin, ot);
                        let a = (oc[3] * o_op).clamp(0.0, 1.0);
                        if a > 1e-4 {
                            lin[0] = lin[0] * (1.0 - a) + oc[0] * a;
                            lin[1] = lin[1] * (1.0 - a) + oc[1] * a;
                            lin[2] = lin[2] * (1.0 - a) + oc[2] * a;
                        }
                    }
                    let o = px * 4;
                    row_bytes[o] = linear_to_srgb_u8(lin[2]);
                    row_bytes[o + 1] = linear_to_srgb_u8(lin[1]);
                    row_bytes[o + 2] = linear_to_srgb_u8(lin[0]);
                    row_bytes[o + 3] = 255;
                }
            });
    } else if footprint > 0.78 {
        // Exact 3D `fs_slice` 4x Rotated-Grid Super-Sampling (RGSS) in linear HDR light!
        // Anti-aliases dense seismic sections without cancelling peak/trough polarity.
        const RGSS: [(f32, f32); 4] = [
            (-0.375, -0.125),
            (0.125, -0.375),
            (0.375, 0.125),
            (-0.125, 0.375),
        ];
        let use_bicubic_tap = footprint < 1.55 && pw >= 4 && ph >= 4;
        bgra.par_chunks_exact_mut(out_w * 4)
            .enumerate()
            .for_each(|(py, row_bytes)| {
                let vc = v0 + py as f32 * dv;
                for px in 0..out_w {
                    let uc = u0 + px as f32 * du;
                    let mut acc = [0.0f32; 3];
                    for &(ox, oy) in &RGSS {
                        let su = (uc + ox * du).clamp(0.0, 1.0);
                        let sv = (vc + oy * dv).clamp(0.0, 1.0);
                        let fx = su * max_px_f;
                        let fy = sv * max_py_f;
                        let pv = if use_bicubic_tap {
                            sample_slice_bicubic_f32(prim_vals, pw, ph, fx, fy)
                        } else {
                            sample_slice_bilinear_f32(prim_vals, pw, ph, fx, fy)
                        };
                        let mut lin = sample_lut_lin3(&p_lut_lin, primary_mapper.normalize_value(pv));
                        if has_ovl
                            && let (Some((ov, ow, oh)), Some(om)) = (ovl, overlay_mapper)
                        {
                            let ofx = su * (ow - 1) as f32;
                            let ofy = sv * (oh - 1) as f32;
                            let ov_val = if use_bicubic_tap {
                                sample_slice_bicubic_f32(ov, ow, oh, ofx, ofy)
                            } else {
                                sample_slice_bilinear_f32(ov, ow, oh, ofx, ofy)
                            };
                            let oc = sample_lut_lin4(&o_lut_lin, om.normalize_value(ov_val));
                            let a = (oc[3] * o_op).clamp(0.0, 1.0);
                            if a > 1e-4 {
                                lin[0] = lin[0] * (1.0 - a) + oc[0] * a;
                                lin[1] = lin[1] * (1.0 - a) + oc[1] * a;
                                lin[2] = lin[2] * (1.0 - a) + oc[2] * a;
                            }
                        }
                        acc[0] += lin[0];
                        acc[1] += lin[1];
                        acc[2] += lin[2];
                    }
                    let o = px * 4;
                    row_bytes[o] = linear_to_srgb_u8(acc[2] * 0.25);
                    row_bytes[o + 1] = linear_to_srgb_u8(acc[1] * 0.25);
                    row_bytes[o + 2] = linear_to_srgb_u8(acc[0] * 0.25);
                    row_bytes[o + 3] = 255;
                }
            });
    } else {
        // Magnifying or 1:1: fast separable crop-only Catmull-Rom bicubic directly to exact
        // physical HiDPI output pixels (mathematically identical to 3D `sample_r32_bicubic`!).
        let prim_up = resample_slice_crop_bicubic(prim_vals, pw, ph, (u0, u1, v0, v1), out_w, out_h);
        let ovl_up = if has_ovl && let Some((ov, ow, oh)) = ovl {
            Some(resample_slice_crop_bicubic(ov, ow, oh, (u0, u1, v0, v1), out_w, out_h))
        } else {
            None
        };
        bgra.par_chunks_exact_mut(4)
            .enumerate()
            .for_each(|(idx, px)| {
                let mut lin =
                    sample_lut_lin3(&p_lut_lin, primary_mapper.normalize_value(prim_up[idx]));
                if let (Some(ov_v), Some(om)) = (&ovl_up, overlay_mapper) {
                    let oc = sample_lut_lin4(&o_lut_lin, om.normalize_value(ov_v[idx]));
                    let a = (oc[3] * o_op).clamp(0.0, 1.0);
                    if a > 1e-4 {
                        lin[0] = lin[0] * (1.0 - a) + oc[0] * a;
                        lin[1] = lin[1] * (1.0 - a) + oc[1] * a;
                        lin[2] = lin[2] * (1.0 - a) + oc[2] * a;
                    }
                }
                px[0] = linear_to_srgb_u8(lin[2]);
                px[1] = linear_to_srgb_u8(lin[1]);
                px[2] = linear_to_srgb_u8(lin[0]);
                px[3] = 255;
            });
    }

    RgbaImage::from_raw(out_w as u32, out_h as u32, bgra)
        .map(|buf| Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1))))
}

pub struct TabRenderCache {
    pub viewport_bounds: Rc<Cell<Bounds<Pixels>>>,
    pub frame_image: Option<Arc<RenderImage>>,
    /// Exact `OrbitCamera` used by `RenderWorker` to render `frame_image` so 3D world-space
    /// annotations & callouts lock 1:1 to the displayed cube pixels without detaching/rotating ahead.
    pub rendered_camera: Option<OrbitCamera>,
    pub contour_labels_cache: RefCell<Option<(u64, Vec<ProjectedContourLabel>)>>,
    pub map_contours_uv_cache: Option<(u64, Arc<CachedMapContoursUv>)>,
    pub z_horizon_curves_cache: Option<(u64, Arc<Vec<(u32, Vec<(f32, f32)>)>>)>,
    pub fault_overlays_2d_cache: Option<(u64, Arc<CachedFaultOverlays2D>)>,
    pub hover_2d_readout: Option<gpui::Entity<Hover2DReadout>>,
    pub last_logical_px: (u32, u32),
    pub resize_gen: u64,
    pub dirty_frame: bool,
    pub map_attr_image: Option<Arc<RenderImage>>,
    pub map_attr_uv: (f32, f32, f32, f32),
    pub map_attr_cache_key: Option<(usize, usize, usize, u8, u64)>,
    pub map_attr_summary: String,
    pub map_attr_values: Option<(usize, usize, Vec<f32>, ColorMapper, String)>,
    pub section_2d_image: Option<(Arc<RenderImage>, (f32, f32, f32, f32))>,
    pub section_2d_cache_key: Option<u64>,
    pub last_2d_phys_px: (u32, u32),
    pub swipe_compare_image: Option<Arc<RenderImage>>,
    pub swipe_compare_uv: (f32, f32, f32, f32),
    pub swipe_compare_cache_key: Option<(u64, u64)>,
    pub swipe_compare_label: String,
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
            rendered_camera: None,
            contour_labels_cache: RefCell::new(None),
            map_contours_uv_cache: None,
            z_horizon_curves_cache: None,
            fault_overlays_2d_cache: None,
            hover_2d_readout: None,
            last_logical_px: (0, 0),
            resize_gen: 0,
            dirty_frame: true,
            map_attr_image: None,
            map_attr_uv: (0.0, 1.0, 0.0, 1.0),
            map_attr_cache_key: None,
            map_attr_summary: String::new(),
            map_attr_values: None,
            section_2d_image: None,
            section_2d_cache_key: None,
            last_2d_phys_px: (0, 0),
            swipe_compare_image: None,
            swipe_compare_uv: (0.0, 1.0, 0.0, 1.0),
            swipe_compare_cache_key: None,
            swipe_compare_label: String::new(),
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
    /// Active 1-click 3D interpretation scene preset (`Clean`, `Structural`, `Stratigraphic`, `Traps`, `All`).
    pub scene_3d_preset: crate::viz_tabs::Scene3dPreset,
    /// 3D polygon display style (`Outline` rim, `SubtleTint`, or `Filled`).
    pub polygon_style_3d: seis_interp::PolygonStyle3D,
    /// Global 3D horizon surface opacity `[0.18..=1.0]` (`< 0.85` renders Fresnel glass horizons).
    pub horizon_opacity_3d: f32,
    /// Optional explicit contour interval in survey physical Z units (`ms`/`m`/`ft`); `None` = Auto.
    pub contour_interval: Option<f32>,
    /// Controls 3D & 2D contour elevation annotations (`AllContours`, `MajorOnly`, or `Off`).
    pub contour_label_mode: ContourLabelMode,
    /// Per-horizon cached Marching-Squares elevation contours & cartographic labels for 3D + 2D rendering.
    pub horizon_contours_cache: HashMap<
        usize,
        (
            (usize, u32, u32, u32, u32, u64),
            Arc<seis_interp::HorizonContourSet>,
        ),
    >,
    /// Per-horizon cached structural closures (spill-point polygons + crest metadata) for 0 ms 2D Map repaints.
    pub horizon_closures_cache:
        HashMap<usize, (u64, Arc<Vec<(Polygon3D, GeologicalStructure)>>)>,
    /// Monotonic revision bumped whenever `dirty_interp` flushes, invalidating O(1) horizon stats cache.
    pub interp_version: u64,
    /// Per-horizon O(1) cached `(sig, pick_count, z_bounds)` so 60 FPS repaints never rescan `z_grid`.
    pub horizon_stats_cache: RefCell<HashMap<usize, (u64, usize, Option<(f32, f32)>)>>,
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
    pub vol_pool_inflight: bool,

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
    pub dirty_slice_interp: bool,
    pub last_slice_interp_sig: Option<([usize; 3], [bool; 3], bool, u32)>,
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
    pub grid_follow_seismic_trend: bool,
    pub grid_snap_to_seismic: bool,
    pub grid_drag_start: Option<(SliceAxis, f32, f32, f32)>,
    /// Live 2D "Draw-to-Ask" ROI drag `(tab_idx, axis, start[il,xl,z], end[il,xl,z])`.
    pub roi_ask_drag: Option<(usize, SliceAxis, [f32; 3], [f32; 3])>,
    /// Toggle signed ΔZ surface diff + ghost wireframe overlay in 3D for edited horizons.
    pub show_horizon_diff_3d: bool,
    pub wells: Vec<WellBore>,
    pub active_well: usize,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    /// Unified first-class geological structures (faults, salt diapirs, gas shows, horizons,
    /// channels, closures, or any custom geological tag) rendered & spotlighted on one canvas.
    pub structures: Vec<GeologicalStructure>,
    pub synthesis: GeologicalSynthesis,
    /// Persistent project-scoped geological memory (`agent/geology_memory.json`) auto-injected into chat.
    pub geology_memory: seis_agent::ProjectGeologicalMemory,
    /// Geological scenario branches ("Git for Subsurface Models") sharing immutable `.sbrk` volumes in O(1).
    pub scenarios: seis_agent::ScenarioStore,
    /// Project Mojo Kernel Library (`.seistect/kernels/`) persisted & auto-mounted on reload.
    pub saved_mojo_kernels: Vec<seis_agent::SavedMojoKernel>,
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
    pub section_2d_axis_rev: [u64; 3],
    pub dirty_section_2d: bool,
    pub section_2d_hover: Option<(f32, f32, f32, f32)>,
    pub map_attr_image: Option<Arc<RenderImage>>,
    pub map_attr_cache_key: Option<(usize, usize, usize, u8, u64)>,
    pub map_attr_summary: String,
    pub map_attr_values: Option<(usize, usize, Vec<f32>, ColorMapper, String)>,
    pub rgb_dialog: RgbBlendDialogState,
    pub spectral_rgb_cache: Option<(usize, u64, [usize; 3], SpectralRgbResult)>,
    pub well_section_image: Option<Arc<RenderImage>>,
    pub well_section_cache_key: Option<(usize, Vec<usize>)>,
    pub well_section_trace_coords: Vec<[f32; 2]>,
    pub well_section_values: Option<(usize, usize, Vec<f32>)>,
    pub well_section_markers: Vec<(String, f32, [f32; 4], Vec<(String, f32)>)>,
    pub scroll_2d_accum: f32,
    pub pan_2d_last_pos: Option<(usize, f32, f32)>,
    /// Active interactive 2D Stretch drag state: `(tab_idx, start_x, start_y, start_sx, start_sy, anchor_uv, start_pan)`.
    pub stretch_2d_drag: Option<(usize, f32, f32, f32, f32, [f32; 2], [f32; 2])>,
    /// Which 2D tab currently has its inline Colormap Picker popover open (`Some(tab_id)`).
    pub palette_popup_2d_tab: Option<u64>,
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
    pub tree_group_search: HashMap<TreeGroup, String>,
    pub tree_active_search: Option<TreeSearchTarget>,
    pub tree_accordion_solo: bool,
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

    // Interactive Arbitrary A — A' Cross-Section (drawn on 2D Map or created by Agent via MCP)
    pub arbitrary_line_waypoints: Vec<[f32; 2]>,
    pub arbitrary_line_label: String,
    pub arbitrary_section_image: Option<Arc<RenderImage>>,
    pub arbitrary_section_cache_key: Option<(usize, u64)>,
    pub arbitrary_section_trace_coords: Vec<[f32; 2]>,
    pub arbitrary_section_values: Option<(usize, usize, Vec<f32>)>,
    /// Last spatial Pin-to-Chat marker dropped on a 2D Map/Section `(il_f, xl_f, z_f, label)`.
    pub spatial_chat_pin: Option<(f32, f32, f32, String)>,
    /// Active 2D Swipe Curtain divider drag (`Some(tab_id)` while dragging).
    pub swipe_dragging_tab: Option<u64>,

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
    pub auto_interp_menu_open: bool,
    pub auto_interp_cfg: AutoInterpretConfig,
    /// When the user triggers an Agent-First 1-click mission while Read-Only Lock is active or
    /// no LLM/ACP backend is configured, remember the chosen mission for 1-click resume/fallback.
    pub pending_agent_mission: Option<AutoInterpretPreset>,
    pub new_window_menu_open: bool,
    pub palette_menu_open: bool,
    pub pick_undo_stack: Vec<PickUndoEntry>,
    pub pick_redo_stack: Vec<crate::export_hub::PickRedoEntry>,
    pub focus_handle: gpui::FocusHandle,
    pub project: ProjectWorkspace,
    /// `true` once the user has explicitly opened or created a real `.seistect` project.
    /// While `false`, the mandatory Project Selection gate blocks workspace interaction.
    pub project_selected: bool,
    /// `true` once a real seismic volume has been loaded/imported into the active project.
    /// While `false`, the canvas stays blank and no placeholder data is rendered or saved.
    pub has_loaded_volume: bool,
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
    pub pending_post_job_actions: std::collections::HashMap<seis_runtime::JobId, PostJobAction>,
    pub jobs_popover_open: bool,
    /// Optional operator ID currently displayed in the non-intrusive "Learn more (Math & Ref)" popover.
    pub algo_doc_modal_op_id: Option<String>,
    pub op_backend_policy: seis_ops::BackendPolicy,
    pub mojo_plugin_id: Option<seis_ops::PluginId>,
    pub active_op_inspector_id: Option<seis_ops::OperatorId>,
    pub active_op_params: seis_ops::ParamMap,
    pub op_catalog_category_filter: Option<seis_ops::OperatorCategory>,
    pub trace_fft_cache: Option<((usize, usize, usize), Vec<f32>, Vec<f32>)>,
    pub retrack_debounce_task: Option<Task<()>>,

    // 3D Seismic Flattening & RGT (Projects/flattener Hale / Wu 2022 + Mojo)
    #[allow(dead_code)]
    pub flattener_env: Option<(PathBuf, PathBuf)>,
    pub flattener_params: FlattenerParams,
    pub flattener_running: bool,
    pub flattener_log: String,
    pub flattener_task: Option<Task<()>>,
    pub flattener_artifacts: Option<FlattenerArtifacts>,
    pub flatten_display_mode: FlattenDisplayMode,
    pub active_flattened_volume_id: Option<VolumeId>,
    pub active_rgt_volume_id: Option<VolumeId>,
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

        // Spawn the unified multi-lane JobManager + default Operator Catalog + auto-mounted Pure-Mojo ABI v3
        let (op_catalog, startup_mojo_info, startup_mojo_log) =
            seis_runtime::build_default_catalog_with_mojo(None, None);
        let startup_mojo_plugin_id = startup_mojo_info.map(|info| info.plugin_id);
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

        // Launch cleanly onto a blank canvas with NO auto-loaded F3/synthetic data and NO
        // temporary/scratch directory on disk. The user must open or create a real `.seistect`
        // project from the mandatory Project Selection screen before starting work.
        let volume: Box<dyn VolumeStore> = make_placeholder_volume();
        let primary_backing = VolumeBacking::Memory;
        let storage_label = "No Volume".to_string();
        let header_text = String::new();
        let status_msg = "Select or create a SeisTect project to begin.".to_string();
        let il_idx = 0usize;
        let xl_idx = 0usize;
        let z_idx = 0usize;
        let horizons: Vec<Horizon3D> = Vec::new();
        let faults: Vec<FaultSurface> = Vec::new();
        let point_sets: Vec<PointSet3D> = Vec::new();
        let wells: Vec<WellBore> = Vec::new();
        let structures: Vec<GeologicalStructure> = Vec::new();
        let synthesis = GeologicalSynthesis::default();

        let survey = volume.survey().clone();
        let project = ProjectWorkspace::unassigned();
        let recent_projects = load_recent_projects();
        let primary_arc: Arc<dyn VolumeStore> = Arc::from(volume);
        let volumes = VolumeRegistry::new_with_backing(
            "Empty Project",
            VolumeRole::SeismicRaw,
            storage_label.clone(),
            "No seismic volume loaded",
            primary_backing,
            primary_arc.clone(),
        );
        let volume: Box<dyn VolumeStore> = Box::new(SharedVolume(primary_arc));
        let primary_mapper = ColorMapper {
            preset: ColormapPreset::ArStandard,
            clip_min: -1.0,
            clip_max: 1.0,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
            gain_softness: 0.0,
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

        let expanded_wells: Vec<bool> = Vec::new();
        let random_waypoints = default_random_waypoints(&survey);
        let random_section = RandomLineSection::empty();

        // Single clean empty 3D stage behind the mandatory Project Selection gate.
        let init_3d_vis = WindowVisibility::new_empty_3d(0, 0, 0, &[]);
        let viz_tabs = vec![VizWindow::new_3d(1, 1, init_3d_vis)];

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
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_bbox: false,
            smooth_interp: true,
            show_horizon_contours: true,
            contour_opacity: 0.50,
            scene_3d_preset: crate::viz_tabs::Scene3dPreset::Clean,
            polygon_style_3d: seis_interp::PolygonStyle3D::SubtleTint,
            horizon_opacity_3d: 1.0,
            contour_interval: None,
            contour_label_mode: ContourLabelMode::MajorOnly,
            horizon_contours_cache: HashMap::new(),
            horizon_closures_cache: HashMap::new(),
            interp_version: 0,
            horizon_stats_cache: RefCell::new(HashMap::new()),
            show_slice_intersections: true,
            show_well_log_ribbons: true,
            vol_render: VolumeRenderParams::default(),
            vol_uploaded_crop: None,
            vol_pool_resident: HashSet::new(),
            vol_pool_needs_reset: false,
            vol_pool_inflight: false,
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
            dirty_slice_interp: true,
            last_slice_interp_sig: None,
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
            grid_algo: seis_interp::GridAlgorithm::DipGuidedTrend,
            grid_scope: seis_interp::GridScope::OnlyHoles,
            grid_max_hole_size: 2500,
            grid_search_radius: 48.0,
            grid_respect_faults: true,
            grid_follow_seismic_trend: true,
            grid_snap_to_seismic: true,
            grid_drag_start: None,
            roi_ask_drag: None,
            show_horizon_diff_3d: false,
            wells,
            active_well: 0,
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures,
            synthesis,
            geology_memory: seis_agent::ProjectGeologicalMemory::default(),
            scenarios: seis_agent::ScenarioStore::new(),
            saved_mojo_kernels: Vec::new(),
            highlight: HighlightState::default(),
            undo_stack: WorkspaceUndoStack::new(seis_agent::DEFAULT_MAX_UNDO_STEPS),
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
            section_2d_axis_rev: [1, 1, 1],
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
            well_section_values: None,
            well_section_markers: Vec::new(),
            scroll_2d_accum: 0.0,
            pan_2d_last_pos: None,
            stretch_2d_drag: None,
            palette_popup_2d_tab: None,
            wheeler_image: None,
            wheeler_cache_key: None,
            wheeler_values: None,
            wheeler_cmap: ColormapPreset::ArStandard,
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
            tree_group_search: HashMap::new(),
            tree_active_search: None,
            tree_accordion_solo: false,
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
            arbitrary_line_waypoints: Vec::new(),
            arbitrary_line_label: "A — A'".to_string(),
            arbitrary_section_image: None,
            arbitrary_section_cache_key: None,
            arbitrary_section_trace_coords: Vec::new(),
            arbitrary_section_values: None,
            spatial_chat_pin: None,
            swipe_dragging_tab: None,
            ribbon_tab: RibbonTab::Home,
            inspector_view: InspectorView::Object,
            ribbon_collapsed: false,
            sidebar_open: false,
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
            mojo_source_path: crate::mojo_studio::resolve_mojo_asset("mojo/seis_kernels_v3.mojo"),
            mojo_cli_path: crate::mojo_studio::detect_mojo_cli(),
            native_cc_path: crate::mojo_studio::detect_native_cc(),
            mojo_build_log: startup_mojo_log,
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
            auto_interp_menu_open: false,
            auto_interp_cfg: AutoInterpretConfig::default(),
            pending_agent_mission: None,
            new_window_menu_open: false,
            palette_menu_open: false,
            pick_undo_stack: Vec::new(),
            pick_redo_stack: Vec::new(),
            focus_handle,
            project,
            project_selected: false,
            has_loaded_volume: false,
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
            pending_post_job_actions: std::collections::HashMap::new(),
            jobs_popover_open: false,
            algo_doc_modal_op_id: None,
            op_backend_policy: seis_ops::BackendPolicy::AutoFastest,
            mojo_plugin_id: startup_mojo_plugin_id,
            active_op_inspector_id: None,
            active_op_params: seis_ops::ParamMap::new(),
            op_catalog_category_filter: None,
            trace_fft_cache: None,
            retrack_debounce_task: None,
            flattener_env: detect_flattener_python(),
            flattener_params: FlattenerParams::default(),
            flattener_running: false,
            flattener_log: String::new(),
            flattener_task: None,
            flattener_artifacts: None,
            flatten_display_mode: FlattenDisplayMode::Original,
            active_flattened_volume_id: None,
            active_rgt_volume_id: None,
            flatten_original_backup: None,
            viz_tabs,
            tab_caches: std::collections::HashMap::new(),
            active_viz_tab: 0,
            secondary_viz_tab: None,
            split_left_tab: None,
            split_right_tab: None,
            tile_split_mode: false,
            next_viz_tab_id: 2,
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
        if let Ok(dir) = std::env::var("SEISTECT_OPEN_PROJECT")
            && !dir.trim().is_empty()
        {
            let dir = std::path::PathBuf::from(dir.trim());
            if let Err(err) = ws.open_project_from_dir(&dir) {
                eprintln!("SEISTECT_OPEN_PROJECT failed to open {}: {err}", dir.display());
            }
        }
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

    pub fn is_tree_search_focused(&self) -> bool {
        self.tree_search_focused || self.tree_active_search.is_some()
    }

    pub fn focus_tree_search(&mut self, target: TreeSearchTarget) {
        self.tree_active_search = Some(target);
        self.tree_search_focused = true;
        self.tree_context_menu = None;
    }

    pub fn clear_tree_search_focus(&mut self) {
        self.tree_active_search = None;
        self.tree_search_focused = false;
    }

    /// Fast cached `(pick_count, z_bounds)` for horizon `h_idx` so 60 FPS UI repaints (object
    /// tree, inspector, contour spacing, contour warm-up) never re-scan multi-million-cell
    /// `z_grid`s on every mouse move or orbit frame.
    pub fn horizon_is_gridded_surface(&self, h_idx: usize) -> bool {
        let Some(h) = self.horizons.get(h_idx) else {
            return false;
        };
        if self.horizon_cached_stats(h_idx).0 < 4 {
            return false;
        }
        h.is_gridded_surface()
    }

    pub fn horizon_cached_stats(&self, h_idx: usize) -> (usize, Option<(f32, f32)>) {
        let Some(h) = self.horizons.get(h_idx) else {
            return (0, None);
        };
        let len = h.z_grid.len();
        let mut sig = 0xcbf29ce484222325u64;
        #[inline]
        fn mix(hash: &mut u64, v: u64) {
            *hash ^= v;
            *hash = hash.wrapping_mul(0x100000001b3);
        }
        mix(&mut sig, self.interp_version);
        mix(&mut sig, h.n_il as u64);
        mix(&mut sig, h.n_xl as u64);
        mix(&mut sig, len as u64);
        mix(&mut sig, h.seeds.len() as u64);
        let step = (len / 32).max(1);
        for &v in h.z_grid.iter().step_by(step) {
            mix(
                &mut sig,
                if v.is_finite() {
                    v.to_bits() as u64
                } else {
                    0x7fc0_0000
                },
            );
        }

        if !self.dirty_interp
            && let Some(&(cached_sig, cnt, bounds)) = self.horizon_stats_cache.borrow().get(&h_idx)
            && cached_sig == sig
        {
            return (cnt, bounds);
        }

        let mut cnt = 0usize;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &h.z_grid {
            if v.is_finite() {
                cnt += 1;
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        let bounds = if cnt > 0 { Some((lo, hi)) } else { None };
        if !self.dirty_interp {
            self.horizon_stats_cache
                .borrow_mut()
                .insert(h_idx, (sig, cnt, bounds));
        }
        (cnt, bounds)
    }

    /// Resolve effective `(interval_phys, spacing_world_y, origin_world_y)` for 3D shader & 2D map contours.
    ///
    /// When `self.contour_interval` is `None` (Auto), selects a clean cartographic interval based
    /// on the visible/active horizon's vertical relief so every horizon shows ~14–22 crisp minor
    /// contours (3–5 major index contours) snapped to exact physical TWT/Depth multiples.
    pub fn effective_contour_params(&self) -> (f32, f32, f32) {
        let survey = self.volume.survey();
        let z_total_phys = ((survey.n_z().saturating_sub(1)).max(1) as f32) * survey.z.step;
        let interval_phys = if let Some(v) = self.contour_interval.filter(|v| v.is_finite() && *v > 0.0) {
            v
        } else {
            // Measure vertical relief of visible horizons (prefer active horizon if visible & picked)
            let mut relief_phys = 0.0f32;
            if let Some(h) = self.horizons.get(self.active_horizon)
                && h.visible
                && let (_, Some((lo, hi))) = self.horizon_cached_stats(self.active_horizon)
            {
                relief_phys = (hi - lo) * survey.z.step;
            }
            if relief_phys <= 1e-3 {
                for (hi_idx, h) in self.horizons.iter().enumerate() {
                    if h.visible
                        && let (_, Some((lo, hi))) = self.horizon_cached_stats(hi_idx)
                    {
                        relief_phys = relief_phys.max((hi - lo) * survey.z.step);
                    }
                }
            }
            if relief_phys <= 1e-3 {
                relief_phys = z_total_phys * 0.18;
            }
            seis_interp::recommend_contour_interval(relief_phys)
        };

        let hy = survey.scene_half_extents(self.z_exaggeration).y;
        let spacing_world_y = (interval_phys / z_total_phys.max(1e-4)) * (2.0 * hy);
        let origin_world_y = hy * (1.0 + 2.0 * survey.z.start / z_total_phys.max(1e-4));
        (interval_phys, spacing_world_y.clamp(0.001, 2.0), origin_world_y)
    }

    /// Return cached fault-tear-respecting Marching-Squares elevation contours & cartographic
    /// annotations for horizon `h_idx` (recomputed only when picks, interval, or fault tear change).
    pub fn ensure_horizon_contours(
        &mut self,
        h_idx: usize,
    ) -> Option<Arc<seis_interp::HorizonContourSet>> {
        let (interval_phys, _, _) = self.effective_contour_params();
        self.ensure_horizon_contours_with_interval(h_idx, interval_phys)
    }

    fn ensure_horizon_contours_with_interval(
        &mut self,
        h_idx: usize,
        interval_phys: f32,
    ) -> Option<Arc<seis_interp::HorizonContourSet>> {
        let (picks, bounds) = self.horizon_cached_stats(h_idx);
        if picks < 4 {
            return None;
        }
        let (zlo, zhi) = bounds?;
        let h = self.horizons.get(h_idx)?;
        let max_tear = self.tracker_cfg.max_fault_tear_samples;
        // 32-sample fingerprint catches in-place smoothing / reflector-snapping edits too
        let mut fp = 0xcbf29ce484222325u64;
        let len = h.z_grid.len();
        let step = (len / 32).max(1);
        for v in h.z_grid.iter().step_by(step) {
            fp ^= v.to_bits() as u64;
            fp = fp.wrapping_mul(0x100000001b3);
        }
        let key = (
            picks,
            zlo.to_bits(),
            zhi.to_bits(),
            interval_phys.to_bits(),
            max_tear.to_bits(),
            fp,
        );
        if let Some((prev_key, cset)) = self.horizon_contours_cache.get(&h_idx)
            && *prev_key == key
        {
            return Some(cset.clone());
        }
        let survey = self.volume.survey().clone();
        let cset = Arc::new(seis_interp::extract_horizon_contours(
            h,
            &survey,
            Some(interval_phys),
            max_tear,
        ));
        self.horizon_contours_cache
            .insert(h_idx, (key, cset.clone()));
        Some(cset)
    }

    /// Warm cached elevation contours & labels for every visible 3D horizon (0 ms hit on orbit/pan).
    pub fn ensure_visible_horizon_contours(&mut self) {
        if !self.show_horizon_contours || self.contour_label_mode == ContourLabelMode::Off {
            return;
        }
        let n = self.horizons.len();
        self.horizon_contours_cache.retain(|&idx, _| idx < n);
        if n == 0 {
            return;
        }
        let (interval_phys, _, _) = self.effective_contour_params();
        for h_idx in 0..n {
            if self.horizons[h_idx].visible && self.horizon_cached_stats(h_idx).0 >= 4 {
                let _ = self.ensure_horizon_contours_with_interval(h_idx, interval_phys);
            }
        }
    }

    /// Return cached fault-bounded & 4-way dip closures for horizon `h_idx` (recomputed only when
    /// horizon picks or fault geometry change).
    pub fn ensure_horizon_closures_cached(
        &mut self,
        h_idx: usize,
    ) -> Arc<Vec<(Polygon3D, GeologicalStructure)>> {
        let (picks, bounds) = self.horizon_cached_stats(h_idx);
        if picks < 16 {
            return Arc::new(Vec::new());
        }
        let Some(h) = self.horizons.get(h_idx) else {
            return Arc::new(Vec::new());
        };
        let mut sig = 0xcbf29ce484222325u64;
        #[inline]
        fn mix(hash: &mut u64, v: u64) {
            *hash ^= v;
            *hash = hash.wrapping_mul(0x100000001b3);
        }
        mix(&mut sig, picks as u64);
        if let Some((lo, hi)) = bounds {
            mix(&mut sig, lo.to_bits() as u64);
            mix(&mut sig, hi.to_bits() as u64);
        }
        mix(&mut sig, self.faults.len() as u64);
        for f in &self.faults {
            mix(&mut sig, f.visible as u64);
            mix(&mut sig, f.total_points() as u64);
        }
        let step = (h.z_grid.len() / 32).max(1);
        for &v in h.z_grid.iter().step_by(step) {
            mix(&mut sig, if v.is_finite() { v.to_bits() as u64 } else { 0x7fc0_0000 });
        }
        if let Some((prev_sig, cached)) = self.horizon_closures_cache.get(&h_idx)
            && *prev_sig == sig
        {
            return cached.clone();
        }
        let survey = self.volume.survey().clone();
        let vis_faults: Vec<FaultSurface> =
            self.faults.iter().filter(|f| f.visible).cloned().collect();
        let closures = Arc::new(seis_interp::detect_horizon_closures_with_faults(
            h,
            &vis_faults,
            &survey,
            1.5,
            16,
            8,
            1,
        ));
        self.horizon_closures_cache.insert(h_idx, (sig, closures.clone()));
        closures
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
            | PendingConfirm::NewProject
            | PendingConfirm::CloseProject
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
            PendingConfirm::NewProject => {
                self.create_blank_project_dialog();
            }
            PendingConfirm::CloseProject => {
                self.close_project_to_launcher();
            }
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
            || self.grid_drag_start.is_some()
            || self.roi_ask_drag.is_some();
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
        self.roi_ask_drag = None;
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
        if let Some(err) = self.worker.runtime_error() {
            if self.renderer_err.as_deref() != Some(err.as_str()) {
                self.renderer_err = Some(err);
                cx.notify();
            }
        }
        let frames = self.worker.take_completed_all();
        if frames.is_empty() {
            return;
        }
        let active_tab_id = self.active_viz_window().map(|t| t.id);
        let mut any_applied = false;
        for done in frames {
            if done.streamed_bricks {
                self.vol_pool_inflight = false;
            }
            let cache = self.tab_caches.entry(done.tab_id).or_default();
            if done.resize_gen < cache.resize_gen {
                cx.drop_image(done.image, Some(window));
                continue;
            }
            if let Some(old_img) = cache.frame_image.replace(done.image.clone()) {
                cx.drop_image(old_img, Some(window));
            }
            cache.rendered_camera = Some(done.camera);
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

    /// Apply a 1-click curated 3D interpretation presentation preset (`Clean`, `Structural`,
    /// `Stratigraphic`, `Traps`, or `All`) to the active 3D scene without altering underlying objects.
    pub fn apply_3d_scene_preset(&mut self, preset: crate::viz_tabs::Scene3dPreset) {
        let curated = crate::viz_tabs::compute_curated_3d_visibility(
            &self.horizons,
            &self.faults,
            &self.geobodies,
            &self.polygons,
            &self.structures,
            preset,
        );
        self.scene_3d_preset = preset;
        self.polygon_style_3d = curated.polygon_style;
        self.horizon_opacity_3d = curated.horizon_opacity;
        for (h, &v) in self.horizons.iter_mut().zip(curated.horizons.iter()) {
            h.visible = v;
        }
        for (f, &v) in self.faults.iter_mut().zip(curated.faults.iter()) {
            f.visible = v;
        }
        for (g, &v) in self.geobodies.iter_mut().zip(curated.geobodies.iter()) {
            g.visible = v;
        }
        for (p, &v) in self.polygons.iter_mut().zip(curated.polygons.iter()) {
            p.visible = v;
        }
        self.sync_runtime_into_active_tab();
        self.dirty_interp = true;
        self.dirty_slice_interp = true;
        self.dirty_section_2d = true;
        self.mark_frame_dirty();
        self.status_msg = format!(
            "3D View Preset: {} (Horizons {:.0}%, Polygons {})",
            preset.short_label(),
            self.horizon_opacity_3d * 100.0,
            self.polygon_style_3d.label()
        );
    }

    /// Snapshot static 3D interpretation state for off-UI-thread cached mesh building on `RenderWorker`.
    fn build_interp_request(&self) -> InterpBuildRequest {
        let vis_hor_cnt = self.horizons.iter().filter(|h| h.visible).count();
        let effective_hor_op = if vis_hor_cnt <= 1 && self.horizon_opacity_3d >= 0.70 {
            1.0
        } else {
            self.horizon_opacity_3d.clamp(0.22, 1.0)
        };
        InterpBuildRequest {
            survey: self.volume.survey().clone(),
            z_exaggeration: self.z_exaggeration,
            horizons: self.horizons.clone(),
            max_fault_tear: self.tracker_cfg.max_fault_tear_samples,
            faults: self.faults.clone(),
            wells: self.wells.clone(),
            point_sets: self.point_sets.clone(),
            geobodies: self.geobodies.clone(),
            polygons: self.polygons.clone(),
            interp_grid_box: self.show_interp_grid_box.then_some(self.interp_grid),
            structures: self.structures.clone(),
            highlight: self.highlight.clone(),
            show_well_log_ribbons: self.show_well_log_ribbons,
            agent_scan_roi: self.active_agent_scan_roi(),
            polygon_style_3d: self.polygon_style_3d,
            horizon_opacity: effective_hor_op,
            show_horizon_diff: self.show_horizon_diff_3d.then(|| "*".to_string()),
        }
    }

    /// Zero-allocation 40-byte request to refresh ONLY dynamic 3D slice-intersection curves.
    fn build_slice_interp_request(&self, slice_vis: [bool; 3]) -> SliceInterpRequest {
        SliceInterpRequest {
            slice_idx: [self.il_idx, self.xl_idx, self.z_idx],
            slice_vis,
            z_exaggeration: self.z_exaggeration,
            enabled: self.show_slice_intersections,
        }
    }

    /// Dispatch dirty GPU uploads and a per-tab render job to the background GPU thread without blocking UI!
    /// Uses fast 65% adaptive resolution scaling during drags/scrolls, then auto-refines to 100% HiDPI.
    pub fn ensure_rendered_frame_for_tab(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.renderer_err.is_some() || !self.project_selected || !self.has_loaded_volume {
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
        let (show_il, show_xl, show_zs) = if is_active_tab {
            (self.show_inline, self.show_crossline, self.show_zslice)
        } else {
            (tab.vis.show_inline, tab.vis.show_crossline, tab.vis.show_zslice)
        };
        let cur_slice_sig = (
            [self.il_idx, self.xl_idx, self.z_idx],
            [show_il, show_xl, show_zs],
            self.show_slice_intersections,
            self.z_exaggeration.to_bits(),
        );
        let slice_sig_changed = self.last_slice_interp_sig != Some(cur_slice_sig);
        let size_changed = prev_logical != (full_w, full_h);
        let global_dirty = self.dirty_frame
            || self.dirty_luts
            || self.dirty_inline
            || self.dirty_crossline
            || self.dirty_zslice
            || self.dirty_extra_slices
            || self.dirty_interp
            || self.dirty_slice_interp
            || slice_sig_changed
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
            self.vol_pool_inflight = false;
            self.dirty_volume_3d = false;
        }
        if self.dirty_interp {
            delta.interp_build = Some(self.build_interp_request());
            self.dirty_interp = false;
            self.dirty_slice_interp = true;
            self.interp_version = self.interp_version.wrapping_add(1);
            self.horizon_stats_cache.borrow_mut().clear();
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
            self.dirty_slice_interp = true;
        }
        if self.dirty_slice_interp || slice_sig_changed {
            delta.slice_interp_build =
                Some(self.build_slice_interp_request([show_il, show_xl, show_zs]));
            self.last_slice_interp_sig = Some(cur_slice_sig);
            self.dirty_slice_interp = false;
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
                if !self.vol_pool_inflight
                    && let Some((req, has_more)) =
                        self.build_virtual_brick_pool_request(&tab_camera, 6)
                {
                    delta.brick_pool = Some(req);
                    self.vol_pool_inflight = true;
                    vol_pool_has_more = has_more;
                } else if self.vol_pool_inflight {
                    vol_pool_has_more = true;
                }
            } else if self.vol_pool_needs_reset || !self.vol_pool_resident.is_empty() {
                delta.clear_brick_pool = true;
                self.vol_pool_resident.clear();
                self.vol_pool_needs_reset = false;
                self.vol_pool_inflight = false;
            }
        }

        let (_, contour_spacing_world_y, contour_origin_world_y) = self.effective_contour_params();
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
            contour_spacing_world_y,
            contour_origin_world_y,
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

    /// Sync `dirty_section_2d` / `section_2d_dirty_axes` into per-axis monotonic revision counters
    /// so every open 2D tab (including side-by-side tiled views on the same axis) sees invalidations.
    pub fn sync_section_2d_revisions(&mut self) {
        if self.dirty_section_2d {
            self.section_2d_dirty_axes = [true, true, true];
            self.dirty_section_2d = false;
        }
        for slot in 0..3 {
            if self.section_2d_dirty_axes[slot] {
                self.section_2d_axis_rev[slot] = self.section_2d_axis_rev[slot].wrapping_add(1);
                self.section_2d_dirty_axes[slot] = false;
            }
        }
    }

    /// Schedule automatic 2D full-HiDPI & native LOD-0 refinement after interactive scroll/pan/zoom
    /// (fixes the bug where 2D tabs stayed stuck at blurry LOD-1 when the 3D viewport wasn't active!).
    pub fn schedule_2d_refinement(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.refine_task = Some(cx.spawn_in(window, async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(140))
                .await;
            let _ = this.update_in(cx, |this, _window, cx| {
                if !this.is_actively_interacting() {
                    let mut reloaded_any = false;
                    for (i, ax) in [SliceAxis::Inline, SliceAxis::Crossline, SliceAxis::ZSlice]
                        .into_iter()
                        .enumerate()
                    {
                        if this.slice_preview_lod_axes[i] {
                            this.refresh_slice_inner(ax, false);
                            reloaded_any = true;
                        }
                    }
                    if reloaded_any {
                        this.dirty_section_2d = true;
                    }
                    for cache in this.tab_caches.values_mut() {
                        cache.section_2d_cache_key = None;
                        cache.map_attr_cache_key = None;
                        cache.swipe_compare_cache_key = None;
                    }
                    this.mark_frame_dirty();
                    cx.notify();
                }
            });
        }));
    }

    /// Render/cache a 1:1 HiDPI physical-pixel crop of Inline, Crossline, or Z-Slice matching 3D
    /// `fs_slice` fidelity (Catmull-Rom bicubic on magnification, 4× RGSS linear HDR on minification,
    /// automatic native LOD-0 reload so 2D is NEVER stuck pixelated!).
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_section_2d_viewport_image(
        &mut self,
        tab_id: u64,
        axis: SliceAxis,
        uv_crop: (f32, f32, f32, f32),
        out_w: usize,
        out_h: usize,
        is_preview_scale: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<(Arc<RenderImage>, (f32, f32, f32, f32))> {
        let slot = match axis {
            SliceAxis::Inline => 0,
            SliceAxis::Crossline => 1,
            SliceAxis::ZSlice => 2,
        };
        // Critical fix: if the slice was loaded at half-res LOD-1 during a fast project open or
        // earlier scroll and we're no longer actively dragging/scrolling, immediately promote it
        // to full native LOD-0 right now!
        if self.slice_preview_lod_axes[slot] && !self.is_actively_interacting() {
            self.refresh_slice_inner(axis, false);
        }
        self.sync_section_2d_revisions();

        let needs_refine = self.slice_preview_lod_axes[slot] || is_preview_scale;
        if needs_refine {
            self.schedule_2d_refinement(window, cx);
        }

        let (prim, ovl) = match axis {
            SliceAxis::Inline => (self.inline_prim.clone(), self.inline_ovl.clone()),
            SliceAxis::Crossline => (self.crossline_prim.clone(), self.crossline_ovl.clone()),
            SliceAxis::ZSlice => (self.zslice_prim.clone(), self.zslice_ovl.clone()),
        };

        // Quantize UV crop gently to 1e-4 to avoid float noise thrashing while remaining sub-pixel exact
        let qu0 = (uv_crop.0 * 10000.0).round() as u32;
        let qu1 = (uv_crop.1 * 10000.0).round() as u32;
        let qv0 = (uv_crop.2 * 10000.0).round() as u32;
        let qv1 = (uv_crop.3 * 10000.0).round() as u32;

        let mut key = 0xcbf29ce484222325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut key, slot as u64);
        mix(&mut key, self.section_2d_axis_rev[slot]);
        mix(&mut key, self.slice_index(axis) as u64);
        mix(&mut key, self.volumes.active_id().0 as u64);
        mix(&mut key, prim.width as u64);
        mix(&mut key, prim.height as u64);
        mix(&mut key, qu0 as u64);
        mix(&mut key, qu1 as u64);
        mix(&mut key, qv0 as u64);
        mix(&mut key, qv1 as u64);
        mix(&mut key, out_w as u64);
        mix(&mut key, out_h as u64);
        mix(&mut key, self.smooth_interp as u64);
        mix(&mut key, self.overlay_enabled as u64);
        mix(&mut key, self.primary_mapper.preset as u64);
        mix(&mut key, self.primary_mapper.reverse as u64);
        mix(&mut key, self.primary_mapper.symmetric as u64);
        mix(&mut key, self.primary_mapper.clip_min.to_bits() as u64);
        mix(&mut key, self.primary_mapper.clip_max.to_bits() as u64);
        mix(&mut key, self.primary_mapper.gain_softness.to_bits() as u64);
        if self.overlay_enabled {
            mix(&mut key, self.overlay_mapper.preset as u64);
            mix(&mut key, self.overlay_mapper.reverse as u64);
            mix(&mut key, self.overlay_mapper.clip_min.to_bits() as u64);
            mix(&mut key, self.overlay_mapper.clip_max.to_bits() as u64);
            mix(&mut key, self.overlay_mapper.opacity.to_bits() as u64);
        }

        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.section_2d_cache_key == Some(key)
            && let Some(ref cached) = cache.section_2d_image
        {
            return Some(cached.clone());
        }

        let ovl_ref = if self.overlay_enabled {
            ovl.as_ref().map(|o| (o.values.as_slice(), o.width, o.height))
        } else {
            None
        };
        let ovl_mapper = self.overlay_enabled.then_some(&self.overlay_mapper);
        let new_img = render_slice_viewport_bgra_par(
            &prim.values,
            prim.width,
            prim.height,
            ovl_ref,
            uv_crop,
            out_w,
            out_h,
            &self.primary_mapper,
            ovl_mapper,
            self.smooth_interp,
        )?;
        let entry = (new_img.clone(), uv_crop);
        // Keep `section_2d_images[slot]` synced so Agent live viewport captures get the crisp 1:1 HiDPI frame too!
        if let Some(old_shared) = self.section_2d_images[slot].replace(new_img) {
            cx.drop_image(old_shared, Some(window));
        }
        let cache = self.tab_cache_mut(tab_id);
        if let Some((old, _)) = cache.section_2d_image.replace(entry.clone()) {
            cx.drop_image(old, Some(window));
        }
        cache.section_2d_cache_key = Some(key);
        Some(entry)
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
        let max_idx = self.slice_max_index(axis);
        let clamped = idx.min(max_idx);
        let prev = self.slice_index(axis);
        let changed = prev != clamped;
        match axis {
            SliceAxis::Inline => self.il_idx = clamped,
            SliceAxis::Crossline => self.xl_idx = clamped,
            SliceAxis::ZSlice => self.z_idx = clamped,
        }
        if changed {
            self.refresh_slice(axis);
            self.dirty_geom = true;
            self.dirty_frame = true;

            // Predictive directional `.sbrk` brick prefetch: silently warms the next brick sheet
            // ahead in the scrub direction on a background Rayon thread (zero UI-thread cost!).
            if self.volume.lod_count() > 1 {
                let dir: isize = if clamped > prev { 1 } else { -1 };
                let ahead = (clamped as isize + dir * 16).clamp(0, max_idx as isize) as usize;
                if ahead != clamped {
                    let store = Arc::clone(&self.volumes.active().store);
                    rayon::spawn(move || {
                        store.prefetch_slice(axis, ahead);
                    });
                }
            }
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

    /// Evaluate a live 2D slice for any [`AttributeKind`], routing all built-in attributes through
    /// the unified [`seis_ops::OperatorRegistry`] (`BrickKernel`s — Rust CPU, `wgpu` Compute, or
    /// hot-loaded Mojo ABI v3 plugins) and falling back to `AttributeEngine::get_slice` for Raw
    /// Amplitude and legacy ABI v1 Custom kernels.
    pub fn eval_live_attribute_slice(
        &mut self,
        store: &Arc<dyn VolumeStore>,
        kind: &AttributeKind,
        axis: SliceAxis,
        idx: usize,
    ) -> SliceData {
        if let Some((op_id, params)) = seis_attrib::attribute_kind_to_operator_call(kind)
            && let Ok(slice) = self.engine.get_slice_for_operator(
                &self.op_catalog.ops,
                op_id,
                &params,
                self.op_backend_policy,
                std::slice::from_ref(store),
                axis,
                idx,
            )
        {
            return slice;
        }
        self.engine.get_slice(store.as_ref(), kind, axis, idx)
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
        let active_store = self.volumes.active().store.clone();
        let prim_kind = self.primary_attrib.clone();
        let prim = if use_lod_preview {
            Arc::new(self.volume.read_slice_lod(axis, idx, 1))
        } else {
            Arc::new(self.eval_live_attribute_slice(&active_store, &prim_kind, axis, idx))
        };
        let ovl = if self.overlay_enabled {
            let ovl_kind = self.overlay_attrib.clone();
            Some(Arc::new(self.eval_live_attribute_slice(
                &active_store,
                &ovl_kind,
                axis,
                idx,
            )))
        } else {
            None
        };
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
        self.active_flattened_volume_id = None;
        self.active_rgt_volume_id = None;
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
        self.has_loaded_volume = true;
        self.wells.clear();
        self.expanded_wells.clear();
        self.active_well = 0;
        self.geobodies.clear();
        self.hypotheses.clear();
        self.structures.clear();
        self.synthesis = GeologicalSynthesis::default();
        self.highlight.clear();
        self.undo_stack.clear();
        self.recent_canvas_pins.clear();
        if self.project.is_scratch() {
            self.has_unsaved_changes = false;
            self.current_project_path = None;
        } else {
            self.has_unsaved_changes = true;
            self.current_project_path = Some(self.project.root().to_path_buf());
        }
        self.show_inline = true;
        self.show_crossline = true;
        self.show_bbox = true;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.trace_fft_cache = None;
        self.wheeler_cache_key = None;
        self.wheeler_values = None;
        self.invalidate_all_tab_2d_caches();
        self.tab_caches.clear();
        self.normalize_all_window_vis();
        for tab in &mut self.viz_tabs {
            if tab.kind == VizWindowKind::Scene3D
                && !tab.vis.show_inline
                && !tab.vis.show_crossline
                && !tab.vis.show_zslice
                && !tab.vis.show_cloud
            {
                tab.vis.show_inline = true;
                tab.vis.show_crossline = true;
            }
        }
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.camera.reset_isometric();
        self.sync_camera_to_3d_tabs();
        self.vol_pool_inflight = false;
        self.sync_camera_to_active_3d_tab();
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
        self.vol_pool_inflight = false;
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
        let survey = self.volume.survey().clone();
        let use_dip = self.dip_guided_tracking;
        if use_dip
            && survey.total_samples() <= 12_000_000
            && self.volumes.get_by_role(VolumeRole::DipInline).is_none()
        {
            // Auto-compute GST dip volumes silently without switching away from the active seismic volume
            let active_before = self.volumes.active_id();
            self.compute_and_register_dip_volumes();
            self.select_volume(active_before);
        }
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            self.volume.as_ref(),
            &survey,
            12_000_000,
            &ctx_dummy,
        ) else {
            return;
        };
        let strides = recon.strides;
        let reuse_full = strides == [1, 1, 1];
        let dip_pair = if use_dip && reuse_full {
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
        let count = if reuse_full {
            if let Some((dil, dxl)) = &dip_pair {
                HorizonTracker::track_from_seeds_dip_guided_with_faults(
                    &recon.brick,
                    dil,
                    dxl,
                    hor,
                    &self.faults,
                    &self.tracker_cfg,
                )
            } else {
                HorizonTracker::track_from_seeds_with_faults(
                    &recon.brick,
                    hor,
                    &self.faults,
                    &self.tracker_cfg,
                )
            }
        } else {
            let r_il = recon.survey.n_il();
            let r_xl = recon.survey.n_xl();
            let mut eval_h = Horizon3D::new(hor.name.clone(), r_il, r_xl, hor.color);
            for sd in &hor.seeds {
                eval_h.seeds.push(SeedPoint {
                    il_idx: (sd.il_idx / strides[0]).min(r_il.saturating_sub(1)),
                    xl_idx: (sd.xl_idx / strides[1]).min(r_xl.saturating_sub(1)),
                    z_idx: (sd.z_idx / strides[2] as f32)
                        .clamp(0.0, recon.survey.n_z().saturating_sub(1) as f32),
                });
            }
            let eval_faults: Vec<FaultSurface> = self
                .faults
                .iter()
                .map(|f| {
                    let mut fc = f.clone();
                    for st in &mut fc.sticks {
                        for pt in &mut st.points {
                            pt[0] /= strides[0] as f32;
                            pt[1] /= strides[1] as f32;
                            pt[2] /= strides[2] as f32;
                        }
                    }
                    fc
                })
                .collect();
            let _ = HorizonTracker::track_from_seeds_with_faults(
                &recon.brick,
                &mut eval_h,
                &eval_faults,
                &self.tracker_cfg,
            );
            hor.z_grid.fill(f32::NAN);
            let max_z = survey.n_z().saturating_sub(1) as f32;
            let mut filled = 0usize;
            for fi in 0..hor.n_il {
                let ri = (fi / strides[0]).min(r_il.saturating_sub(1));
                for fx in 0..hor.n_xl {
                    let rx = (fx / strides[1]).min(r_xl.saturating_sub(1));
                    if let Some(z) = eval_h.get(ri, rx) {
                        hor.set(fi, fx, (z * strides[2] as f32).clamp(0.0, max_z));
                        filled += 1;
                    }
                }
            }
            filled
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

    /// Petrel-style **"Make Surface"** on the active horizon via `seis.interp.make_surface` on the
    /// unified [`seis_runtime::JobManager`]: despikes cycle-skips and runs fault-aware Convergent
    /// Minimum Curvature / Tensioned Biharmonic Gridding (`∇⁴z = 0`).
    pub fn make_active_horizon_surface(&mut self, cx: &mut Context<Self>) {
        let Some(hor) = self.horizons.get(self.active_horizon) else {
            return;
        };
        let hname = hor.name.clone();
        let params = seis_ops::ParamMap::new()
            .with("horizon_name", seis_ops::ParamValue::String(hname.clone()))
            .with("max_radius", seis_ops::ParamValue::Int(0))
            .with("snap_to_seismic", seis_ops::ParamValue::Bool(false));
        let req = seis_runtime::OperatorRequest::new("seis.interp.make_surface")
            .with_params(params)
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(format!("Make Surface '{hname}'")),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("Make Surface failed: {err}"));
        }
    }

    /// Run OpendTect/Petrel-grade fault-aware horizon gridding asynchronously through
    /// `seis.interp.grid_horizon` on the unified [`seis_runtime::JobManager`].
    pub fn run_grid_horizon_async(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let Some(hor) = self.horizons.get(self.active_horizon) else {
            self.push_toast(ToastLevel::Warning, "No active horizon to grid");
            return;
        };
        if hor.pick_count() == 0 {
            self.push_toast(ToastLevel::Warning, "Active horizon has no picks to grid");
            return;
        }
        let hname = hor.name.clone();
        let algo_str = match self.grid_algo {
            seis_interp::GridAlgorithm::DipGuidedTrend => "dip_guided_trend",
            seis_interp::GridAlgorithm::MinimumCurvature => "minimum_curvature",
            seis_interp::GridAlgorithm::DelaunayTin => "delaunay_tin",
            seis_interp::GridAlgorithm::InverseDistance => "idw",
        };
        let scope_str = match self.grid_scope {
            seis_interp::GridScope::OnlyHoles => "only_holes",
            seis_interp::GridScope::ConvexHull => "convex_hull",
            seis_interp::GridScope::BoundingBox => "bounding_box",
            seis_interp::GridScope::FullSurvey => "full_survey",
            seis_interp::GridScope::InsidePolygon => "inside_polygon",
        };
        let snap_ev_str = match self.tracker_cfg.event {
            seis_interp::TrackEvent::Peak => "peak",
            seis_interp::TrackEvent::Trough => "trough",
            seis_interp::TrackEvent::ZeroCrossingPosNeg => "zero_crossing_pos_neg",
            seis_interp::TrackEvent::ZeroCrossingNegPos => "zero_crossing_neg_pos",
        };
        let params = seis_ops::ParamMap::new()
            .with("horizon_name", seis_ops::ParamValue::String(hname.clone()))
            .with("algorithm", seis_ops::ParamValue::Enum(algo_str.into()))
            .with("scope", seis_ops::ParamValue::Enum(scope_str.into()))
            .with(
                "max_hole_size",
                seis_ops::ParamValue::Int(self.grid_max_hole_size as i64),
            )
            .with(
                "max_search_radius",
                seis_ops::ParamValue::Float(self.grid_search_radius),
            )
            .with("tension", seis_ops::ParamValue::Float(0.25))
            .with("idw_power", seis_ops::ParamValue::Float(2.0))
            .with(
                "respect_faults",
                seis_ops::ParamValue::Bool(self.grid_respect_faults),
            )
            .with(
                "max_fault_tear",
                seis_ops::ParamValue::Float(self.tracker_cfg.max_fault_tear_samples),
            )
            .with("despike_before", seis_ops::ParamValue::Bool(true))
            .with("smooth_passes", seis_ops::ParamValue::Int(0))
            .with(
                "follow_seismic_trend",
                seis_ops::ParamValue::Bool(
                    self.grid_follow_seismic_trend
                        || self.grid_algo == seis_interp::GridAlgorithm::DipGuidedTrend,
                ),
            )
            .with(
                "snap_to_seismic",
                seis_ops::ParamValue::Bool(self.grid_snap_to_seismic),
            )
            .with("min_reflector_corr", seis_ops::ParamValue::Float(0.58))
            .with("snap_event", seis_ops::ParamValue::Enum(snap_ev_str.into()));
        let mut req = seis_runtime::OperatorRequest::new("seis.interp.grid_horizon")
            .with_params(params)
            .with_backend_policy(self.op_backend_policy);
        if self.interp_grid_use_polygon_mask
            && let Some(poly) = self.polygons.get(self.active_polygon)
        {
            req = req.with_input(
                "polygon",
                seis_runtime::InputBinding::Polygon {
                    name: poly.name.clone(),
                },
            );
        }
        let label = format!("Gridding '{}' ({})", hname, self.grid_algo.label());
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(label),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("Horizon gridding failed: {err}"));
        }
    }

    /// Compute 3D fault-horizon cutoffs across all visible faults for the active horizon via
    /// `seis.interp.fault_cutoffs` on the unified [`seis_runtime::JobManager`].
    pub fn compute_fault_cutoffs_for_active_horizon(&mut self, cx: &mut Context<Self>) {
        let Some(hor) = self.horizons.get(self.active_horizon) else {
            self.push_toast(ToastLevel::Warning, "No active horizon selected");
            return;
        };
        let hname = hor.name.clone();
        let params = seis_ops::ParamMap::new()
            .with("horizon_name", seis_ops::ParamValue::String(hname.clone()))
            .with("save_polygons", seis_ops::ParamValue::Bool(true));
        let req = seis_runtime::OperatorRequest::new("seis.interp.fault_cutoffs")
            .with_params(params)
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(format!("Fault Cutoffs '{hname}'")),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("Fault cutoffs failed: {err}"));
        }
    }

    /// Global **Dip-Guided Surface Solver** on the active horizon: auto-computes GST dip cubes if needed
    /// and solves the weighted dip-integration PDE from seeds + faults -> 100% hole-free smooth surface!
    pub fn solve_active_horizon_dip_surface(&mut self, cx: &mut Context<Self>) {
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
        let survey = self.volume.survey().clone();
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            self.volume.as_ref(),
            &survey,
            12_000_000,
            &ctx_dummy,
        ) else {
            self.make_active_horizon_surface(cx);
            return;
        };
        let strides = recon.strides;
        let reuse_full = strides == [1, 1, 1];
        if reuse_full && self.volumes.get_by_role(VolumeRole::DipInline).is_none() {
            let active_before = self.volumes.active_id();
            self.compute_and_register_dip_volumes();
            self.select_volume(active_before);
        }
        let (dil, dxl) = if reuse_full {
            match self
                .volumes
                .get_by_role(VolumeRole::DipInline)
                .zip(self.volumes.get_by_role(VolumeRole::DipCrossline))
            {
                Some((a, b)) => (
                    a.store.read_brick(survey.full_sampling()),
                    b.store.read_brick(survey.full_sampling()),
                ),
                None => {
                    self.make_active_horizon_surface(cx);
                    return;
                }
            }
        } else {
            // Compute local dip directly on the bounded recon cube (~48 MB max) instead of 18 GB full cubes
            let dip_set = compute_structure_tensor_dip(&recon.brick, &DipConfig::default());
            (dip_set.dip_il, dip_set.dip_xl)
        };
        let t0 = Instant::now();
        let cnt = if reuse_full {
            HorizonTracker::solve_surface_from_dip(
                &recon.brick,
                &dil,
                &dxl,
                &mut self.horizons[self.active_horizon],
                &self.faults,
                &self.tracker_cfg,
                true,
            )
        } else {
            let hor = &mut self.horizons[self.active_horizon];
            let r_il = recon.survey.n_il();
            let r_xl = recon.survey.n_xl();
            let mut eval_h = Horizon3D::new(hor.name.clone(), r_il, r_xl, hor.color);
            for sd in &hor.seeds {
                eval_h.seeds.push(SeedPoint {
                    il_idx: (sd.il_idx / strides[0]).min(r_il.saturating_sub(1)),
                    xl_idx: (sd.xl_idx / strides[1]).min(r_xl.saturating_sub(1)),
                    z_idx: (sd.z_idx / strides[2] as f32)
                        .clamp(0.0, recon.survey.n_z().saturating_sub(1) as f32),
                });
            }
            let eval_faults: Vec<FaultSurface> = self
                .faults
                .iter()
                .map(|f| {
                    let mut fc = f.clone();
                    for st in &mut fc.sticks {
                        for pt in &mut st.points {
                            pt[0] /= strides[0] as f32;
                            pt[1] /= strides[1] as f32;
                            pt[2] /= strides[2] as f32;
                        }
                    }
                    fc
                })
                .collect();
            let _ = HorizonTracker::solve_surface_from_dip(
                &recon.brick,
                &dil,
                &dxl,
                &mut eval_h,
                &eval_faults,
                &self.tracker_cfg,
                true,
            );
            hor.z_grid.fill(f32::NAN);
            let max_z = survey.n_z().saturating_sub(1) as f32;
            let mut filled = 0usize;
            for fi in 0..hor.n_il {
                let ri = (fi / strides[0]).min(r_il.saturating_sub(1));
                for fx in 0..hor.n_xl {
                    let rx = (fx / strides[1]).min(r_xl.saturating_sub(1));
                    if let Some(z) = eval_h.get(ri, rx) {
                        hor.set(fi, fx, (z * strides[2] as f32).clamp(0.0, max_z));
                        filled += 1;
                    }
                }
            }
            filled
        };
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
        let _ = self.horizons[hi].ensure_resident();
        let next = self.horizons[hi].effective_color_mode().cycle_next();
        self.horizons[hi].color_mode = next;
        self.horizons[hi].color_by_depth = next == seis_interp::HorizonColorMode::DepthSpectrum;
        if next == seis_interp::HorizonColorMode::AmplitudeDraped {
            let s = self.volume.survey().clone();
            let ctx_dummy = seis_ops::ExecContext::default();
            if let Ok(map) = seis_runtime::extract_horizon_attribute_streaming_store(
                self.volume.as_ref(),
                &s,
                &self.horizons[hi],
                seis_interp::HorizonAttrMode::Amplitude,
                &ctx_dummy,
            ) {
                self.horizons[hi].draped_attr = map.values.into();
            }
        } else {
            self.horizons[hi].drop_unused_draped_attr();
        }
        let hname = self.horizons[hi].name.clone();
        self.dirty_interp = true;
        self.mark_frame_dirty();
        self.status_msg = format!("Horizon '{hname}' shading -> {}", next.label());
    }

    /// Ensure every horizon's `z_grid` is resident in RAM (called before multi-horizon operators,
    /// exports, or agent commands that inspect hidden surfaces).
    pub fn ensure_all_horizons_resident(&mut self) {
        for h in &mut self.horizons {
            let _ = h.ensure_resident();
        }
    }

    /// Keep active/visible horizons resident in RAM, drop unused `draped_attr` buffers, and page
    /// large hidden horizons (`visible == false` across all tabs) out to `interp/horizons/*.f32`.
    pub fn sync_horizon_residency(&mut self) {
        let can_page = !self.project.is_unassigned();
        let n_hor = self.horizons.len();
        let mut needed = vec![false; n_hor];
        if self.active_horizon < n_hor {
            needed[self.active_horizon] = true;
        }
        for (i, h) in self.horizons.iter().enumerate() {
            if h.visible {
                needed[i] = true;
            }
        }
        for tab in &self.viz_tabs {
            for (i, &vis) in tab.vis.horizons.iter().enumerate() {
                if vis && i < n_hor {
                    needed[i] = true;
                }
            }
            if let Some(hi) = tab.map_horizon_idx
                && hi < n_hor
                && matches!(tab.kind, VizWindowKind::Map2D)
            {
                needed[hi] = true;
            }
        }

        for (i, h) in self.horizons.iter_mut().enumerate() {
            h.drop_unused_draped_attr();
            if needed[i] {
                let _ = h.ensure_resident();
            } else if can_page
                && !h.is_paged_out()
                && h.n_il.saturating_mul(h.n_xl)
                    >= crate::project_io::HORIZON_LAZY_PAGE_MIN_CELLS
            {
                let page_path = h.backing_z_path.clone().unwrap_or_else(|| {
                    self.project.horizons_dir().join(format!(
                        "page_h_{i:03}_{}.f32",
                        seis_io::sanitize_slug(&h.name)
                    ))
                });
                let _ = h.evict_to_disk(page_path);
            }
        }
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
    /// Streams with native Z Nyquist (`s_z = 1`) capped at 3M voxels (~36 MB total cache RAM).
    pub fn ensure_spectral_rgb_cache(&mut self) -> Option<([usize; 3], &SpectralRgbResult)> {
        let vid = self.rgb_dialog.input_volume_id;
        let phash = self.rgb_dialog.gsd_volume_hash();
        let needs = self
            .spectral_rgb_cache
            .as_ref()
            .is_none_or(|(cached_id, cached_hash, _, _)| *cached_id != vid.0 || *cached_hash != phash);
        if needs {
            let entry = self
                .volumes
                .get(vid)
                .cloned()
                .unwrap_or_else(|| self.volumes.active().clone());
            let s = entry.store.survey().clone();
            let ctx_dummy = seis_ops::ExecContext::default();
            let recon = seis_runtime::read_recon_volume_full_z(
                entry.store.as_ref(),
                &s,
                3_000_000,
                &ctx_dummy,
            )
            .ok()?;
            let t0 = Instant::now();
            let freqs = self.rgb_dialog.freqs_hz;
            let [low_band, mid_band, high_band] = compute_gsd_rgb_fused_bricks(
                &recon.brick,
                recon.survey.z.step.max(1.0),
                freqs,
                self.rgb_dialog.cycles,
                self.rgb_dialog.phase_deg,
                self.rgb_dialog.gsd_mode,
                self.rgb_dialog.max_filter_len,
            );
            let res = SpectralRgbResult {
                low_band,
                mid_band,
                high_band,
                bands_hz: [
                    (freqs[0], freqs[0]),
                    (freqs[1], freqs[1]),
                    (freqs[2], freqs[2]),
                ],
            };
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
            self.record_compute_duration("GSD 3-Freq RGB", elapsed_ms);
            self.spectral_rgb_cache = Some((vid.0, phash, recon.strides, res));
        }
        self.spectral_rgb_cache
            .as_ref()
            .map(|(_, _, strides, r)| (*strides, r))
    }

    pub fn pick_horizon_seed_at_hit(&mut self, hit: SlicePickHit) {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        // Read ONLY the single 1×1×n_z trace brick at (il, xl) (~4 KB instead of 6+ GB full cube!)
        let trace_brick = self.volume.read_brick(TrcKeyZSampling {
            il_start: il,
            il_end: il + 1,
            xl_start: xl,
            xl_end: xl + 1,
            z_start: 0,
            z_end: s.n_z(),
        });
        let snapped = HorizonTracker::snap_seed(&trace_brick, 0, 0, hit.z_f, &self.tracker_cfg);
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
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            self.volume.as_ref(),
            &survey,
            4_200_000,
            &ctx_dummy,
        ) else {
            self.push_toast(ToastLevel::Warning, "Failed to sample polygon ROI");
            return;
        };
        let strides = recon.strides;
        let eval_poly = if strides == [1, 1, 1] {
            poly
        } else {
            let mut p = poly;
            for pt in &mut p.vertices {
                pt[0] /= strides[0] as f32;
                pt[1] /= strides[1] as f32;
                pt[2] /= strides[2] as f32;
            }
            p
        };
        let z_range = if self.show_interp_grid_box {
            Some((
                self.interp_grid.z_min / strides[2],
                (self.interp_grid.z_max / strides[2])
                    .min(recon.survey.n_z().saturating_sub(1)),
            ))
        } else {
            None
        };
        match compute_polygon_roi_stats(&recon.brick, &recon.survey, &eval_poly, z_range, None) {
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
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            self.volume.as_ref(),
            &survey,
            12_000_000,
            &ctx_dummy,
        ) else {
            return;
        };
        let strides = recon.strides;
        let reuse_full = strides == [1, 1, 1];
        let poly_mask = if self.interp_grid_use_polygon_mask {
            self.polygons.get(self.active_polygon).cloned().map(|mut p| {
                if !reuse_full {
                    for pt in &mut p.vertices {
                        pt[0] /= strides[0] as f32;
                        pt[1] /= strides[1] as f32;
                        pt[2] /= strides[2] as f32;
                    }
                }
                p
            })
        } else {
            None
        };
        let dip_pair = if self.dip_guided_tracking
            && matches!(mode, GridInterpMode::Track)
            && reuse_full
        {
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
        let rep = if reuse_full {
            HorizonTracker::interpret_grid(
                &recon.brick,
                hor,
                self.interp_grid,
                mode,
                &self.tracker_cfg,
                poly_mask.as_ref(),
                dip_pair.as_ref().map(|(a, b)| (a, b)),
                self.interp_grid_snap_after_interp,
                self.interp_grid_smooth_passes,
            )
        } else {
            let r_il = recon.survey.n_il();
            let r_xl = recon.survey.n_xl();
            let mut eval_h = Horizon3D::new(hor.name.clone(), r_il, r_xl, hor.color);
            for ri in 0..r_il {
                let si = (ri * strides[0]).min(hor.n_il.saturating_sub(1));
                for rx in 0..r_xl {
                    let sx = (rx * strides[1]).min(hor.n_xl.saturating_sub(1));
                    if let Some(z) = hor.get(si, sx) {
                        eval_h.set(ri, rx, z / strides[2] as f32);
                    }
                }
            }
            for sd in &hor.seeds {
                eval_h.seeds.push(SeedPoint {
                    il_idx: (sd.il_idx / strides[0]).min(r_il.saturating_sub(1)),
                    xl_idx: (sd.xl_idx / strides[1]).min(r_xl.saturating_sub(1)),
                    z_idx: (sd.z_idx / strides[2] as f32)
                        .clamp(0.0, recon.survey.n_z().saturating_sub(1) as f32),
                });
            }
            let eval_reg = InterpGridRegion {
                il_min: self.interp_grid.il_min / strides[0],
                il_max: (self.interp_grid.il_max / strides[0]).min(r_il.saturating_sub(1)),
                xl_min: self.interp_grid.xl_min / strides[1],
                xl_max: (self.interp_grid.xl_max / strides[1]).min(r_xl.saturating_sub(1)),
                z_min: self.interp_grid.z_min / strides[2],
                z_max: (self.interp_grid.z_max / strides[2])
                    .min(recon.survey.n_z().saturating_sub(1)),
                il_step: (self.interp_grid.il_step / strides[0]).max(1),
                xl_step: (self.interp_grid.xl_step / strides[1]).max(1),
            };
            let rep = HorizonTracker::interpret_grid(
                &recon.brick,
                &mut eval_h,
                eval_reg,
                mode,
                &self.tracker_cfg,
                poly_mask.as_ref(),
                None,
                self.interp_grid_snap_after_interp,
                self.interp_grid_smooth_passes,
            );
            let max_z = survey.n_z().saturating_sub(1) as f32;
            for fi in 0..hor.n_il {
                let ri = (fi / strides[0]).min(r_il.saturating_sub(1));
                for fx in 0..hor.n_xl {
                    let rx = (fx / strides[1]).min(r_xl.saturating_sub(1));
                    if let Some(z) = eval_h.get(ri, rx) {
                        hor.set(fi, fx, (z * strides[2] as f32).clamp(0.0, max_z));
                    } else if matches!(mode, GridInterpMode::Clear) {
                        hor.z_grid[fi * hor.n_xl + fx] = f32::NAN;
                    }
                }
            }
            rep
        };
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
            .add_filter("Mojo / Native Plugin Shared Library", &["so", "dylib", "dll"])
            .pick_file()
        {
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("libseis_mojo.so")
                .to_string();
            let v3_mount = self.mount_plugin_into_catalog(&path);
            match v3_mount {
                Ok((abi, count)) if abi >= seis_ops::SEIS_PLUGIN_ABI_V3 => {
                    self.op_backend_policy = seis_ops::BackendPolicy::PreferMojo;
                    self.refresh_all_slices();
                    self.mojo_build_log = format!(
                        "Mounted Plugin ABI v{abi} ({fname}) -> {}\n{count} operators registered in OperatorRegistry.",
                        path.display()
                    );
                    self.status_msg = format!("Mounted Plugin ABI v{abi}: {fname} ({count} ops)");
                    self.push_toast(
                        ToastLevel::Success,
                        format!("Mounted Plugin ABI v{abi} ({count} ops)"),
                    );
                }
                _ => match MojoBackend::load(&path) {
                    Ok(backend) => {
                        self.mojo_build_log = format!(
                            "Loaded {} ({} custom kernels)",
                            path.display(),
                            backend.custom_kernels().len()
                        );
                        self.apply_loaded_mojo_backend(backend, fname);
                    }
                    Err(e) => match v3_mount {
                        Ok((abi, count)) => {
                            self.op_backend_policy = seis_ops::BackendPolicy::PreferMojo;
                            self.refresh_all_slices();
                            self.mojo_build_log = format!(
                                "Mounted Plugin ABI v{abi} ({fname}) -> {count} operators registered."
                            );
                            self.status_msg =
                                format!("Mounted Plugin ABI v{abi}: {fname} ({count} ops)");
                        }
                        Err(_) => {
                            self.mojo_build_log = format!("Load failed:\n{e}");
                            self.status_msg = format!("Mojo load failed: {e}");
                        }
                    },
                },
            }
        }
    }

    pub fn reset_rust_backend(&mut self) {
        self.op_backend_policy = seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu);
        self.engine.set_backend(Box::new(RustCpuBackend));
        self.custom_kernel_params.clear();
        self.selected_custom_kernel = 0;
        self.last_benchmark = None;
        if matches!(self.primary_attrib, AttributeKind::Custom { .. }) {
            self.primary_attrib = AttributeKind::RawAmplitude;
            self.primary_mapper.preset = ColormapPreset::ArStandard;
            self.primary_mapper.gain_softness = 0.0;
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
    /// for real-time RMS Energy, Hilbert Envelope, 3D Similarity/Coherence, and GSD attributes,
    /// registering the GPU kernels into `self.op_catalog.ops` for both live slicing and background jobs.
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
                let gpu_arc = Arc::new(gpu);
                seis_attrib::register_wgpu_attribute_kernels(&self.op_catalog.ops, gpu_arc.clone());
                self.op_backend_policy = seis_ops::BackendPolicy::PreferGpu;
                self.engine.set_backend_arc(gpu_arc);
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
                // Raw Seismic (AR standard zero-phase, SEG Reverse default)
                self.primary_attrib = AttributeKind::RawAmplitude;
                self.primary_mapper.preset = ColormapPreset::ArStandard;
                self.primary_mapper.gain_softness = 0.0;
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
        self.active_flattened_volume_id = None;
        self.active_rgt_volume_id = None;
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
        self.polygons.clear();
        self.active_polygon = 0;
        self.geobodies.clear();
        self.hypotheses.clear();
        self.interp_grid = InterpGridRegion::full_survey(&survey);
        self.show_interp_grid_box = false;
        self.has_loaded_volume = true;
        if self.project.is_scratch() {
            self.has_unsaved_changes = false;
            self.current_project_path = None;
        } else {
            self.has_unsaved_changes = true;
            self.current_project_path = Some(self.project.root().to_path_buf());
        }
        for (i, h) in self.horizons.iter_mut().enumerate() {
            h.visible = i == 0;
        }
        for f in &mut self.faults {
            f.visible = true;
        }
        self.show_inline = true;
        self.show_crossline = true;
        self.show_bbox = true;
        self.log_tie_cache.clear();
        self.log_synth_cache.clear();
        self.trace_fft_cache = None;
        self.wheeler_cache_key = None;
        self.wheeler_values = None;
        self.invalidate_all_tab_2d_caches();
        self.tab_caches.clear();
        self.normalize_all_window_vis();
        for tab in &mut self.viz_tabs {
            if tab.kind == VizWindowKind::Scene3D {
                tab.vis.show_inline = true;
                tab.vis.show_crossline = true;
                if let Some(first_h) = tab.vis.horizons.first_mut() {
                    *first_h = true;
                }
                for fv in &mut tab.vis.faults {
                    *fv = true;
                }
            }
        }
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.camera.reset_isometric();
        self.sync_camera_to_3d_tabs();
        self.vol_pool_inflight = false;
        self.sync_camera_to_active_3d_tab();
        self.primary_attrib = AttributeKind::RawAmplitude;
        self.primary_mapper.preset = ColormapPreset::ArStandard;
        self.primary_mapper.gain_softness = 0.0;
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
        if self.primary_mapper.preset == ColormapPreset::ArStandard {
            self.primary_mapper.gain_softness = 0.0;
        }
        self.engine.invalidate();
        self.trace_fft_cache = None;
        self.dirty_random_section = true;
        self.dirty_random_img = true;
        self.dirty_volume_3d = true;
        self.vol_uploaded_crop = None;
        self.vol_pool_resident.clear();
        self.vol_pool_needs_reset = true;
        self.vol_pool_inflight = false;
        self.dirty_section_2d = true;
        self.section_2d_dirty_axes = [true, true, true];
        self.invalidate_all_tab_2d_caches();
        self.dirty_luts = true;
        self.refresh_all_slices_fast();
        if entry.meta.role == VolumeRole::RelativeGeologicTime {
            let st = self.volume.stats();
            if st.max > st.min + 1e-6 {
                self.primary_mapper.clip_min = st.min;
                self.primary_mapper.clip_max = st.max;
            } else {
                let s = self.volume.survey();
                self.primary_mapper.clip_min = s.z.start;
                self.primary_mapper.clip_max = s.z.stop();
            }
        } else {
            self.auto_clip_primary();
        }
        // Keep the Flattened / Original / RGT display switcher & active flattening pair synchronized!
        self.flatten_display_mode = match entry.meta.role {
            VolumeRole::Flattened => {
                self.active_flattened_volume_id = Some(entry.meta.id);
                self.active_rgt_volume_id = self
                    .volumes
                    .paired_rgt_for(entry.meta.id)
                    .map(|e| e.meta.id);
                FlattenDisplayMode::Flattened
            }
            VolumeRole::RelativeGeologicTime => {
                self.active_rgt_volume_id = Some(entry.meta.id);
                self.active_flattened_volume_id = self
                    .volumes
                    .paired_flattened_for(entry.meta.id)
                    .map(|e| e.meta.id);
                FlattenDisplayMode::Rgt
            }
            _ => FlattenDisplayMode::Original,
        };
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

    /// Compute 3D Gradient Structure Tensor Dip/Azimuth/Coherence/Chaos volumes asynchronously
    /// through `seis.attrib.gst_dip_set` on the unified [`seis_runtime::JobManager`].
    #[allow(dead_code)]
    pub fn compute_and_register_dip_volumes_async(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let raw_id = self.volumes.primary_raw().meta.id.0;
        let req = seis_runtime::OperatorRequest::new("seis.attrib.gst_dip_set")
            .with_input("seismic", seis_runtime::InputBinding::Volume { id: raw_id })
            .activate(true)
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some("Computing 3D GST Dip volumes".into()),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("GST Dip failed: {err}"));
        }
    }

    /// Run SeisTect's Autonomous Geological Discovery Scan asynchronously through
    /// `seis.detect.discovery_scan` on the unified [`seis_runtime::JobManager`].
    pub fn run_discovery_scan_async(&mut self, _window: &mut Window, cx: &mut Context<Self>) {
        let req = seis_runtime::OperatorRequest::new("seis.detect.discovery_scan")
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some("Running Autonomous Discovery Scan".into()),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("Discovery Scan failed: {err}"));
        }
    }

    /// Compute 3D Gradient Structure Tensor Dip/Azimuth/Coherence volumes from the primary raw cube
    /// and register all of them into the Multi-Volume Registry.
    pub fn compute_and_register_dip_volumes(&mut self) {
        let t0 = Instant::now();
        let raw_entry = self.volumes.primary_raw().clone();
        let survey = raw_entry.store.survey().clone();
        if survey.total_samples() > 16_000_000 {
            self.push_toast(
                ToastLevel::Info,
                "Large volume detected — use 'GST Dip' in Attributes to stream directly to .sbrk on disk.",
            );
            return;
        }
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
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            raw_entry.store.as_ref(),
            &survey,
            4_200_000,
            &ctx_dummy,
        ) else {
            return;
        };
        let strides = recon.strides;
        let mut scan = run_autonomous_discovery_scan(
            &recon.brick,
            &recon.survey,
            &self.horizons,
            &self.wells,
        );
        if strides != [1, 1, 1] {
            let lim = [
                survey.n_il().saturating_sub(1),
                survey.n_xl().saturating_sub(1),
                survey.n_z().saturating_sub(1),
            ];
            for gb in &mut scan.geobodies {
                for k in 0..3 {
                    gb.bbox_min[k] = (gb.bbox_min[k] * strides[k]).min(lim[k]);
                    gb.bbox_max[k] =
                        (gb.bbox_max[k] * strides[k] + strides[k].saturating_sub(1)).min(lim[k]);
                    gb.centroid_grid[k] =
                        (gb.centroid_grid[k] * strides[k] as f32).min(lim[k] as f32);
                }
                gb.voxels
                    .lift_strided(strides, [lim[0] as u32, lim[1] as u32, lim[2] as u32]);
            }
            for h in &mut scan.hypotheses {
                for k in 0..3 {
                    h.focus_grid[k] = (h.focus_grid[k] * strides[k]).min(lim[k]);
                }
            }
        }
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
        self.sync_horizon_residency();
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
            self.sync_camera_to_3d_tabs();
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
            delta.interp_build = Some(self.build_interp_request());
            self.dirty_interp = false;
            self.dirty_slice_interp = true;
            self.interp_version = self.interp_version.wrapping_add(1);
            self.horizon_stats_cache.borrow_mut().clear();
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
            self.dirty_slice_interp = true;
        }
        let slice_vis = [self.show_inline, self.show_crossline, self.show_zslice];
        let cur_slice_sig = (
            [self.il_idx, self.xl_idx, self.z_idx],
            slice_vis,
            self.show_slice_intersections,
            self.z_exaggeration.to_bits(),
        );
        if self.dirty_slice_interp || self.last_slice_interp_sig != Some(cur_slice_sig) {
            delta.slice_interp_build = Some(self.build_slice_interp_request(slice_vis));
            self.last_slice_interp_sig = Some(cur_slice_sig);
            self.dirty_slice_interp = false;
        }

        let mut vol_params = self.vol_render.clone();
        vol_params.survey_half = self.volume.survey().scene_half_extents(self.z_exaggeration);
        let (_, contour_spacing_world_y, contour_origin_world_y) = self.effective_contour_params();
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
            contour_spacing_world_y,
            contour_origin_world_y,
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

    /// Returns `true` when an AI Agent backend (ACP harness, configured API key, or local Ollama)
    /// is ready to orchestrate an Agent-First interpretation mission.
    pub fn agent_backend_is_ready(&self) -> bool {
        self.agent_chat.config.active_backend == seis_agent::chat::BackendKind::AcpHarness
            || !self.agent_chat.config.resolved_api_key().is_empty()
            || self.agent_chat.config.base_url.contains("localhost")
            || self.agent_chat.config.base_url.contains("127.0.0.1")
    }

    /// Build a rich, workspace-grounded **Agent-First Autonomous Mission Brief** so the AI agent
    /// acts as lead interpreter: inspecting the actual seismic data visually first, forming a
    /// survey-specific hypothesis and live plan, choosing tailored attributes and operators (never
    /// blindly firing a fixed recipe), verifying visually + with oracles, and delivering maps/story.
    pub fn build_agent_interpret_mission_prompt(&self, preset: AutoInterpretPreset) -> String {
        let s = self.volume.survey();
        let vol_list: Vec<String> = self
            .volumes
            .entries()
            .iter()
            .map(|e| format!("{} [{}]", e.meta.name, e.meta.role.short_badge()))
            .collect();
        let well_list: Vec<String> = self
            .wells
            .iter()
            .map(|w| {
                let markers: Vec<&str> = w.markers.iter().map(|m| m.name.as_str()).take(6).collect();
                if markers.is_empty() {
                    format!("{} ({} logs)", w.name, w.logs.len())
                } else {
                    format!("{} (tops: {})", w.name, markers.join(", "))
                }
            })
            .collect();
        let hor_list: Vec<&str> = self.horizons.iter().map(|h| h.name.as_str()).take(8).collect();
        let flt_list: Vec<&str> = self.faults.iter().map(|f| f.name.as_str()).take(8).collect();
        let poly_list: Vec<&str> = self.polygons.iter().map(|p| p.name.as_str()).take(6).collect();
        let n_mem = self.geology_memory.entries.len();

        let inventory = format!(
            "Workspace Data Dossier:\n\
            - Survey: '{}' ({} IL × {} XL × {} Z, domain: {}, Z {:.1}..{:.1} {})\n\
            - Volumes ({}): {}\n\
            - Wells ({}): {}\n\
            - Existing Horizons ({}): {}\n\
            - Existing Faults ({}): {}\n\
            - Existing Polygons ({}): {} · Geobodies: {} · Structures: {} · Geological Memory: {} entries",
            s.name,
            s.n_il(),
            s.n_xl(),
            s.n_z(),
            s.z_domain.unit_label(),
            s.z.start,
            s.z.stop(),
            s.z_domain.unit_label(),
            self.volumes.len(),
            vol_list.join(", "),
            self.wells.len(),
            if well_list.is_empty() { "none".to_string() } else { well_list.join("; ") },
            self.horizons.len(),
            if hor_list.is_empty() { "none".to_string() } else { hor_list.join(", ") },
            self.faults.len(),
            if flt_list.is_empty() { "none".to_string() } else { flt_list.join(", ") },
            self.polygons.len(),
            if poly_list.is_empty() { "none".to_string() } else { poly_list.join(", ") },
            self.geobodies.len(),
            self.structures.len(),
            n_mem
        );

        let mission_goal = match preset {
            AutoInterpretPreset::WholeVolumeAll => {
                "MISSION: Full-Volume Autonomous Geological Interpretation (Attributes, Surfaces, 3D Faults, 3D Channels & Geomorphology, Traps/Closures, Salt/DHI Check, and Well Ties).\n\
                Analyze ALL available data in the volume, visually inspect the seismic first, choose the exact attributes that illuminate the geology you observe, and interpret every genuine feature (surfaces/unconformities, cross-cutting faults, sinuous channels, closures, and only falsification-verified salt/DHI anomalies)."
                    .to_string()
            }
            AutoInterpretPreset::SurfacesOnly => {
                "MISSION: Autonomous Stratigraphic Surfaces, Unconformities & Well-Tie Interpretation.\n\
                Inspect reflector continuity, angular discordances, and any loaded wells/markers first. Compute only the steering/dip/coherence attributes needed (reusing existing ones), detect unconformities first, track & fault-aware grid continuous stratigraphic horizons, verify continuity/crossings (`seistect_verify_horizon` / `seistect_verify_framework`), tie every loaded well (`seistect_verify_well_tie`), and open a styled 2D Surface Map on the primary gridded horizon."
                    .to_string()
            }
            AutoInterpretPreset::FaultsOnly => {
                "MISSION: Autonomous 3D Structural & Fault Framework Interpretation.\n\
                Visually inspect seismic dip, noise, and structural offsets first. Decide whether noise conditioning (dip-steered median / SOF) is warranted, compute GST Dip/Coherence and Fault Likelihood (or Ant-Tracking if subtle fractures dominate), extract bedding-separated 3D fault planes (`seistect_extract_faults`), verify every fault cuts bedding (`seistect_verify_framework` + visual probes), compute fault-horizon cutoffs if horizons exist, and archive any false/dipping-bed artifacts."
                    .to_string()
            }
            AutoInterpretPreset::ChannelsOnly => {
                "MISSION: Autonomous 3D Channel & Seismic Geomorphology Interpretation.\n\
                Audit the amplitude spectrum (`seistect_run_spectrum_qc`) and inspect Z-slices / stratal slices visually first to identify depositional intervals. Select and compute geomorphology attributes suited to the measured bandwidth (Sweetness, Most-Negative Curvature, Coherence, and non-harmonic GSD Spectral RGB tuned strictly inside the usable frequency band). Extract 3D channels & thalweg centerlines (`seistect_detect_channels`), verify morphometry & sinuosity visually on Z-slice/stratal probes (rejecting flat sheet beds or acquisition footprint), and open an Arbitrary Cross-Section (`seistect_open_arbitrary_line`) or 2D Map across the strongest channel."
                    .to_string()
            }
            AutoInterpretPreset::AttributesSuiteOnly => {
                "MISSION: Autonomous Adaptive Attribute Strategy & Multi-Attribute Screening.\n\
                Audit signal bandwidth (`seistect_run_spectrum_qc`) and visually inspect Inline/Crossline/Z-slice probes first. Based on what geological features and SNR you actually observe, select a non-redundant suite of attributes (check redundancy/stability via `seistect_check_attribute_qc_gate`), reuse already-computed volumes, compute only high-value complementary attributes (e.g. conditioning if noisy, GST Dip/Coherence, Sweetness, Curvature, Fault Likelihood, or spectrum-tuned GSD Spectral RGB), visually compare them on probes, and explain which attribute best illuminates each geological element."
                    .to_string()
            }
            AutoInterpretPreset::TrapsAndDhiOnly => {
                "MISSION: Autonomous Prospect Screening — Structural Closures, Salt & Adversarial DHI Audit.\n\
                Inspect existing horizons, faults, and amplitudes visually first (auto-interpreting key horizons/faults first ONLY if none exist). Map fault-bounded 3-way/4-way structural closures (`seistect_find_closures`), run falsification-gated Salt & Gas DHI checks (`seistect_detect_salt_and_dhi`), test amplitude conformance to structural contours and flat-spot bedding cross-cutting visually, explicitly state alternative lithologic/tuning hypotheses, and archive any weak/unconfirmed anomalies."
                    .to_string()
            }
            AutoInterpretPreset::RgtWheelerOnly => {
                "MISSION: Autonomous 3D Flattening, Relative Geologic Time (RGT) & Wheeler Chronostratigraphy.\n\
                Inspect stratigraphic dipping structure and existing horizons/faults first. Ensure clean key horizons or dip volumes are ready, build Multi-Horizon RGT / Wu & Hale Flattened volumes (`seis.rgt.multi_horizon_rgt` or `seistect_build_horizon_rgt`), verify RGT monotonicity (`seistect_verify_rgt`), inspect Wheeler stratal slices visually to map stratigraphic wedges, onlaps, truncations, and paleogeographic channels, and summarize the depositional history."
                    .to_string()
            }
            AutoInterpretPreset::Custom => {
                let c = &self.auto_interp_cfg;
                let mut targets = Vec::new();
                if c.include_attributes {
                    targets.push("Adaptive Seismic Attributes & Spectral RGB");
                }
                if c.include_surfaces {
                    targets.push("Stratigraphic Surfaces, Unconformities & Well Ties");
                }
                if c.include_faults {
                    targets.push("Bedding-Separated 3D Faults & Cutoffs");
                }
                if c.include_channels {
                    targets.push("3D Channels, Sweetness/Curvature & Thalwegs");
                }
                if c.include_closures {
                    targets.push("Fault-Aware Structural Closures");
                }
                if c.include_salt_dhi {
                    targets.push("Falsification-Gated Salt & Gas DHI Audit");
                }
                if c.include_rgt_flatten {
                    targets.push("3D Flattening, Multi-Horizon RGT & Wheeler Stratigraphy");
                }
                if targets.is_empty() {
                    targets.push("Workspace Geological Audit & Visual Reconnaissance");
                }
                format!(
                    "MISSION: Custom Agent-First Interpretation focused on: {}.\n\
                    Inspect the seismic data visually first, reuse existing workspace objects, dynamically select the exact attributes and operators for these target domains, and verify every result visually + with oracles.",
                    targets.join(" + ")
                )
            }
        };

        format!(
            "{mission_goal}\n\n\
            {inventory}\n\n\
            TWO-TIER SELF-IMPROVING INTERPRETATION PROTOCOL (MANDATORY):\n\
            1. **Recon & Initial Visual Inspection**: Call `seistect_list_workspace`, `seistect_run_spectrum_qc`, and render initial Inline/Crossline/Z-Slice probes (`seistect_render_visual_probe`) so you SEE actual SNR, dip regime, faults, unconformities, and channels.\n\
            2. **Tier 1 — Execute Stage-Cached 8-Stage Self-Improving Engine**: Run `seistect_interpret_full_survey` (or `seistect_run_operator` on `seis.detect.full_survey_pipeline` with `self_improve_passes=2, enable_conditioning=true, enable_unfaulting=true, enable_rgt_flatten=true, use_mhe_stack=true`) to chain Conditioning (Footprint Notch + Hale SOF Diffusion) -> 360° FaultLikelihood + OSV + Wu & Hale Unconformity Likelihood -> Hale Fault Skins + 3D Unfaulting -> Polarity-Independent Unconformities -> Multi-Horizon MHE Stack -> Constrained RGT Flattening -> Flattened Frangi Vesselness + Closed Bank-to-Bank Channel Polygons -> Exact RGT⁻¹ Unwarp + Quantitative Auto-Tune with Rollback.\n\
            3. **Tier 2 — 5-Panel Visual Diagnostic Contact Sheet**: Render targeted annotated probes (`seistect_render_visual_probe`) covering: (1) Original Inline, (2) Original Crossline, (3) Unfaulted Seismic section (check if fault throws healed cleanly!), (4) Flattened Stratal Slice / GSD RGB with closed channel margin polygons (check bank fit!), and (5) Flattened/Wheeler vertical section (check horizon flatness & unconformity truncations).\n\
            4. **Closed-Loop Visual Self-Correction (Max 2 Rounds + Rollback Guard)**: Critically critique all 5 panels + `seistect_verify_framework`. If you see a missed fault, residual unfaulting step, cycle-skipped horizon, false unconformity, or channel margin mismatch, adjust the specific operator parameter (`seis.attrib.sof_diffusion`, `seis.attrib.footprint_suppress`, `seis.attrib.fault_osv`, `seis.interp.unfault_volume`, `seis.interp.mhe_horizon_stack`, `seis.attrib.frangi_vesselness`, `seistect_manage_structures`) and re-verify. If composite quality regresses, immediately roll back (`seistect_undo_turn`).\n\
            5. **Deliver Interactive Workspace Views, Memory & Story**: Spotlight verified structures (`seistect_highlight_structures`), open a styled 2D Surface Map (`seistect_open_window`) or Arbitrary Cross-Section (`seistect_open_arbitrary_line`), record durable findings via `seistect_manage_memory`, and finalize the 5-chapter navigable `GeologicalStory` (`seistect_manage_story`)."
        )
    }

    /// Primary **Agent-First 1-Click Interpretation Launcher**: dispatches the embedded AI
    /// Geoscience Copilot (Native Rust or ACP Harness) as lead orchestrator with live visual recon,
    /// adaptive attribute selection, closed-loop oracle/visual verification, and interactive plan.
    ///
    /// If Read-Only Lock is active or no LLM/ACP backend is configured, opens an actionable guard
    /// banner inside Agent Chat offering 1-click Unlock / Settings / Offline Deterministic fallback.
    pub fn launch_agent_interpret_mission(
        &mut self,
        preset: AutoInterpretPreset,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.has_loaded_volume {
            self.push_toast(
                ToastLevel::Warning,
                "Import or load a 3D seismic volume before launching AI Interpretation",
            );
            return;
        }
        self.auto_interp_menu_open = false;
        self.agent_chat.open = true;
        self.agent_chat.active_tab = crate::agent_chat::AgentPaneTab::Chat;

        if self.agent_chat.is_streaming {
            self.push_toast(
                ToastLevel::Warning,
                "Agent is already working on a turn — wait for completion or click Stop",
            );
            cx.notify();
            return;
        }

        if self.agent_read_only || !self.agent_backend_is_ready() {
            self.pending_agent_mission = Some(preset);
            if self.agent_read_only {
                self.push_toast(
                    ToastLevel::Warning,
                    "Ask (Read-Only) Lock is active — unlock Live Edit in Agent Chat to launch AI Interpretation",
                );
            } else {
                self.push_toast(
                    ToastLevel::Warning,
                    "No AI backend configured — open Settings or run the Offline Deterministic Engine",
                );
            }
            cx.notify();
            return;
        }

        self.pending_agent_mission = None;
        if self.agent_chat.pending_images.is_empty() {
            self.attach_live_viewport_to_chat();
        }
        let prompt = self.build_agent_interpret_mission_prompt(preset);
        self.submit_agent_chat_prompt(prompt, window, cx);
    }

    /// Secondary **Offline / Deterministic Fast Engine** fallback (zero LLM tokens / works offline):
    /// runs `seis.detect.full_survey_pipeline` directly on the unified [`seis_runtime::JobManager`].
    pub fn run_deterministic_pipeline_preset(
        &mut self,
        preset: AutoInterpretPreset,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.has_loaded_volume {
            self.push_toast(
                ToastLevel::Warning,
                "Import or load a 3D seismic volume before running the Offline Engine",
            );
            return;
        }
        self.auto_interp_menu_open = false;
        self.pending_agent_mission = None;

        let cfg = match preset {
            AutoInterpretPreset::WholeVolumeAll | AutoInterpretPreset::RgtWheelerOnly => {
                AutoInterpretConfig {
                    include_attributes: true,
                    include_surfaces: true,
                    include_faults: true,
                    include_channels: true,
                    include_salt_dhi: true,
                    include_closures: true,
                    include_rgt_flatten: false,
                }
            }
            AutoInterpretPreset::SurfacesOnly => AutoInterpretConfig {
                include_attributes: true,
                include_surfaces: true,
                include_faults: false,
                include_channels: false,
                include_salt_dhi: false,
                include_closures: false,
                include_rgt_flatten: false,
            },
            AutoInterpretPreset::FaultsOnly => AutoInterpretConfig {
                include_attributes: true,
                include_surfaces: false,
                include_faults: true,
                include_channels: false,
                include_salt_dhi: false,
                include_closures: false,
                include_rgt_flatten: false,
            },
            AutoInterpretPreset::ChannelsOnly => AutoInterpretConfig {
                include_attributes: true,
                include_surfaces: false,
                include_faults: false,
                include_channels: true,
                include_salt_dhi: false,
                include_closures: false,
                include_rgt_flatten: false,
            },
            AutoInterpretPreset::AttributesSuiteOnly => AutoInterpretConfig {
                include_attributes: true,
                include_surfaces: false,
                include_faults: false,
                include_channels: false,
                include_salt_dhi: false,
                include_closures: false,
                include_rgt_flatten: false,
            },
            AutoInterpretPreset::TrapsAndDhiOnly => AutoInterpretConfig {
                include_attributes: false,
                include_surfaces: false,
                include_faults: false,
                include_channels: false,
                include_salt_dhi: true,
                include_closures: true,
                include_rgt_flatten: false,
            },
            AutoInterpretPreset::Custom => self.auto_interp_cfg.clone(),
        };

        let survey = self.volumes.primary_raw().store.survey().clone();
        let label = format!("Offline Engine · {}", preset.label());
        self.set_agent_canvas_activity(
            "interpret_full_survey",
            format!("Running {label}…"),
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
        let params = seis_ops::ParamMap::new()
            .with(
                "include_attributes",
                seis_ops::ParamValue::Bool(cfg.include_attributes),
            )
            .with(
                "include_surfaces",
                seis_ops::ParamValue::Bool(cfg.include_surfaces),
            )
            .with(
                "include_faults",
                seis_ops::ParamValue::Bool(cfg.include_faults),
            )
            .with(
                "include_channels",
                seis_ops::ParamValue::Bool(cfg.include_channels),
            )
            .with(
                "include_salt_dhi",
                seis_ops::ParamValue::Bool(cfg.include_salt_dhi),
            )
            .with(
                "include_closures",
                seis_ops::ParamValue::Bool(cfg.include_closures),
            );
        let req = seis_runtime::OperatorRequest::new("seis.detect.full_survey_pipeline")
            .with_params(params)
            .with_backend_policy(self.op_backend_policy);
        match self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(label.clone()),
            cx,
        ) {
            Ok(job_id) => {
                self.pending_post_job_actions.insert(
                    job_id,
                    PostJobAction::SummarizeInChat {
                        preset_label: label.clone(),
                        chain_ai_review: false,
                    },
                );
                if !self.agent_chat.open {
                    self.agent_chat.open = true;
                }
                self.agent_chat.status_line = format!("Running {label}…");
                self.push_toast(
                    ToastLevel::Info,
                    format!("Started {label} in background…"),
                );
            }
            Err(err) => {
                self.agent_activity = None;
                self.push_toast(
                    ToastLevel::Error,
                    format!("Offline engine failed to start: {err}"),
                );
            }
        }
    }

    /// One-click Agent-First whole-volume interpretation launcher.
    pub fn run_full_survey_interpretation_async(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.launch_agent_interpret_mission(AutoInterpretPreset::WholeVolumeAll, window, cx);
    }

    /// Run structural closure & spill-point detection on all visible horizons via
    /// `seis.detect.horizon_closures` on the unified [`seis_runtime::JobManager`].
    pub fn run_horizon_closures_now(&mut self, cx: &mut Context<Self>) {
        let has_target = self
            .horizons
            .iter()
            .any(|h| h.visible && h.pick_count() >= 25);
        if !has_target {
            self.push_toast(
                ToastLevel::Warning,
                "No visible interpreted horizon available for closure detection",
            );
            return;
        }
        let req = seis_runtime::OperatorRequest::new("seis.detect.horizon_closures")
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some("Detect Horizon Closures".into()),
            cx,
        ) {
            self.push_toast(ToastLevel::Error, format!("Closure detection failed: {err}"));
        }
    }
}

impl Drop for SeisWorkstation {
    fn drop(&mut self) {
        self.prepare_for_shutdown();
    }
}

pub fn make_placeholder_volume() -> Box<dyn VolumeStore> {
    let survey = SurvInfo {
        name: "Empty Project".to_string(),
        inline: seis_core::RangeStep::new(1, 2, 1),
        crossline: seis_core::RangeStep::new(1, 2, 1),
        z: seis_core::ZRange::new(0.0, 4.0, 2),
        z_domain: seis_core::ZDomain::TimeMs,
        origin_xy: [0.0, 0.0],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 0.0,
    };
    Box::new(InMemoryVolume::new(
        survey,
        seis_core::VolumeBrick::zeros(2, 2, 2),
    ))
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
