use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, canvas, div, px, relative, rgb, rgba,
};
use seis_core::{ColormapPreset, SliceAxis};
use seis_render::OrbitCamera;
use serde::{Deserialize, Serialize};

use crate::icons::{Icon, icon};
use crate::state::{PaneResizeHandle, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE, BG_CARD, BG_CONTROL,
    BG_HEADER, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::icon_action_button;

/// Canonical track pin key for the extracted 3D Seismic Well-Tie track.
pub const TRACK_KEY_SEISMIC_TIE: &str = "__SEISMIC_TIE__";
/// Canonical track pin key for the 28 Hz Zero-Phase Ricker Synthetic Seismogram track.
pub const TRACK_KEY_SYNTHETIC: &str = "__SYNTHETIC__";

/// Subsurface object categories managed by the Object Tree.
/// Each object kind is explicitly associated with the visualization window types that can render it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeObjectKind {
    SeismicInline,
    SeismicCrossline,
    SeismicZSlice,
    SeismicVolumeCloud,
    HorizonSurface,
    FaultSurface,
    PointSet,
    Polygon,
    WellTrajectory,
    WellLogCurve,
    SeismicWellTie,
    Geobody,
}

/// How a visualization window supports displaying a given `TreeObjectKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplaySupport {
    /// Window displays any number of these objects simultaneously (square checkbox).
    MultiToggle,
    /// Window displays exactly one active instance at a time (circular radio selector).
    ExclusiveSelect,
    /// Window CANNOT display this object kind (no checkbox shown; dimmed with quick-open hint).
    Unsupported,
}

impl DisplaySupport {
    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Unsupported)
    }
}

/// Display mode for a horizontal `Map2D` window (Z-Slice, Horizon Structure, Dip, Azimuth, Curvature,
/// Spectral RGB, Horizon Attribute, Isopach, or Stratal).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Map2DMode {
    ZSlice,
    HorizonStructure,
    HorizonDip,
    HorizonAzimuth,
    HorizonCurvature,
    SpectralRgb,
    HorizonProbeRgb,
    HorizonRms,
    HorizonAmplitude,
    Isopach,
    StratalRgt,
}

impl Map2DMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::ZSlice => "Z-Slice",
            Self::HorizonStructure => "Structure",
            Self::HorizonDip => "Dip",
            Self::HorizonAzimuth => "Azimuth",
            Self::HorizonCurvature => "Curvature",
            Self::SpectralRgb => "GSD RGB",
            Self::HorizonProbeRgb => "Probe RGB",
            Self::HorizonRms => "Hor RMS",
            Self::HorizonAmplitude => "Hor Amp",
            Self::Isopach => "Isopach",
            Self::StratalRgt => "Stratal",
        }
    }

    pub fn is_surface_mode(self) -> bool {
        matches!(
            self,
            Self::HorizonStructure
                | Self::HorizonDip
                | Self::HorizonAzimuth
                | Self::HorizonCurvature
                | Self::HorizonRms
                | Self::HorizonAmplitude
                | Self::Isopach
                | Self::HorizonProbeRgb
        )
    }
}

/// High-contrast contour ink theme for 2D Surface & Basemap displays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MapContourStyle {
    /// Automatically adapts ink + halo polarity to the active map background/colormap.
    #[default]
    Auto,
    /// Bright crisp white contours with dark charcoal halo (ideal on dark/RGB/seismic maps).
    Light,
    /// Deep charcoal contours with bright white halo (classic QGIS/GMT/Petrel topographic look).
    Dark,
    /// Warm amber-gold contours with dark halo (classic OpendTect Basemap structural highlight).
    Gold,
}

impl MapContourStyle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Light => "Light",
            Self::Dark => "Dark",
            Self::Gold => "Gold",
        }
    }

    pub fn cycle_next(self) -> Self {
        match self {
            Self::Auto => Self::Light,
            Self::Light => Self::Dark,
            Self::Dark => Self::Gold,
            Self::Gold => Self::Auto,
        }
    }
}

/// Type of visualization hosted inside a closable tab / tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VizWindowKind {
    /// Full 3D spatial scene (slices, volumetric cloud, 3D surfaces, faults, points, wellbores).
    Scene3D,
    /// Vertical 2D seismic cross-section along Inline, Crossline, or Arbitrary Well Composite Line.
    Section2D,
    /// Horizontal 2D plan-view map (Z-Slice, Horizon Attribute, Isopach, or RGT Stratal slice).
    Map2D,
    /// Vertical 1D petrophysical multi-track Well Log viewer (active well, curves, seismic tie).
    WellLogs,
    /// Chronostratigraphic Wheeler Diagram (Geologic Time via RGT vs. Space + Hiatus gaps).
    Wheeler,
    /// Interactive Rock-Physics Crossplot (X vs Y curves/attributes + cluster brushing + Oracles QC).
    Crossplot,
}

impl VizWindowKind {
    pub fn icon(self) -> Icon {
        match self {
            Self::Scene3D => Icon::Cube3D,
            Self::Section2D => Icon::Section2D,
            Self::Map2D => Icon::Map2D,
            Self::WellLogs => Icon::LogTracks,
            Self::Wheeler => Icon::Layers,
            Self::Crossplot => Icon::Gauge,
        }
    }

    pub fn accent(self) -> u32 {
        match self {
            Self::Scene3D => ACCENT_ZSLICE,
            Self::Section2D => ACCENT_INLINE,
            Self::Map2D => ACCENT_HORIZON,
            Self::WellLogs => ACCENT_WELL,
            Self::Wheeler => 0x34d399,
            Self::Crossplot => 0xf472b6,
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Scene3D => "3D",
            Self::Section2D => "2D SEC",
            Self::Map2D => "2D MAP",
            Self::WellLogs => "LOG",
            Self::Wheeler => "WHEELER",
            Self::Crossplot => "XPLOT",
        }
    }

    /// Authoritative Window ↔ Object compatibility matrix.
    pub fn supports(self, obj: TreeObjectKind) -> DisplaySupport {
        use DisplaySupport::*;
        use TreeObjectKind::*;
        match (self, obj) {
            // 3D Window: all spatial 3D objects, no 1D multi-track log curves or well-tie tracks
            (
                Self::Scene3D,
                SeismicInline
                | SeismicCrossline
                | SeismicZSlice
                | SeismicVolumeCloud
                | HorizonSurface
                | FaultSurface
                | PointSet
                | Polygon
                | WellTrajectory
                | Geobody,
            ) => MultiToggle,
            (Self::Scene3D, WellLogCurve | SeismicWellTie) => Unsupported,

            // 2D Seismic Section: exclusive Inline / Crossline / Time-Z Slice + projected overlays
            (
                Self::Section2D,
                SeismicInline | SeismicCrossline | SeismicZSlice,
            ) => ExclusiveSelect,
            (
                Self::Section2D,
                HorizonSurface | FaultSurface | PointSet | Polygon | WellTrajectory | Geobody,
            ) => MultiToggle,
            (
                Self::Section2D,
                SeismicVolumeCloud | WellLogCurve | SeismicWellTie,
            ) => Unsupported,

            // 2D Map / Z-Slice (plan view): Z-Slice + horizon Z-contours + fault traces + pierce pts
            (
                Self::Map2D,
                SeismicZSlice
                | HorizonSurface
                | FaultSurface
                | PointSet
                | Polygon
                | WellTrajectory
                | Geobody,
            ) => MultiToggle,
            (
                Self::Map2D,
                SeismicInline
                | SeismicCrossline
                | SeismicVolumeCloud
                | WellLogCurve
                | SeismicWellTie,
            ) => Unsupported,

            // Well Log Window (1D depth/TWT tracks): multi-well selection + explicit curves + seismic tie ONLY
            (Self::WellLogs, WellTrajectory | WellLogCurve | SeismicWellTie) => MultiToggle,
            (
                Self::WellLogs,
                SeismicInline
                | SeismicCrossline
                | SeismicZSlice
                | SeismicVolumeCloud
                | HorizonSurface
                | FaultSurface
                | PointSet
                | Polygon
                | Geobody,
            ) => Unsupported,

            // Chronostratigraphic Wheeler Window: vertical Inline/Crossline in Geologic Time + horizons/wells
            (Self::Wheeler, SeismicInline | SeismicCrossline) => ExclusiveSelect,
            (Self::Wheeler, HorizonSurface | WellTrajectory) => MultiToggle,
            (
                Self::Wheeler,
                SeismicZSlice
                | SeismicVolumeCloud
                | FaultSurface
                | PointSet
                | Polygon
                | WellLogCurve
                | SeismicWellTie
                | Geobody,
            ) => Unsupported,

            // Rock-Physics Crossplot Window: Well Curves, Wells, Horizons & Geobodies ONLY
            (
                Self::Crossplot,
                WellTrajectory | WellLogCurve | HorizonSurface | Geobody,
            ) => MultiToggle,
            (
                Self::Crossplot,
                SeismicInline
                | SeismicCrossline
                | SeismicZSlice
                | SeismicVolumeCloud
                | FaultSurface
                | PointSet
                | Polygon
                | SeismicWellTie,
            ) => Unsupported,
        }
    }

    pub fn can_display(self, obj: TreeObjectKind) -> bool {
        self.supports(obj).is_supported()
    }

    pub fn supported_summary(self) -> &'static str {
        match self {
            Self::Scene3D => "Slices · 3D Cloud · Horizons · Faults · Points · Wells · Geobodies",
            Self::Section2D => {
                "Inline / Crossline / Time-Z Slice / Well-Line · Horizons · Faults · Wells · Geobodies"
            }
            Self::Map2D => "Z-Slice / Horizon Attr / Isopach / Stratal · Contours · Geobodies",
            Self::WellLogs => "Wells (multi) · Log Curves · Seismic Tie / Synthetic",
            Self::Wheeler => "Chronostrat Inline/Crossline (RGT) · Horizons · Wells",
            Self::Crossplot => "Wells · Log Curves · Horizon Attrs · Geobodies + Oracles QC",
        }
    }
}

impl TreeObjectKind {
    pub fn preferred_window(self) -> VizWindowKind {
        match self {
            Self::SeismicInline | Self::SeismicCrossline => VizWindowKind::Section2D,
            Self::SeismicZSlice => VizWindowKind::Map2D,
            Self::SeismicVolumeCloud
            | Self::HorizonSurface
            | Self::FaultSurface
            | Self::PointSet
            | Self::Polygon
            | Self::WellTrajectory
            | Self::Geobody => VizWindowKind::Scene3D,
            Self::WellLogCurve | Self::SeismicWellTie => VizWindowKind::WellLogs,
        }
    }

    /// Short badge displayed on an incompatible tree row showing where it CAN be opened.
    pub fn compatible_hint(self) -> &'static str {
        match self {
            Self::SeismicInline | Self::SeismicCrossline => "3D / 2D Sec",
            Self::SeismicZSlice => "3D / 2D / Map",
            Self::SeismicVolumeCloud => "3D only",
            Self::HorizonSurface | Self::FaultSurface | Self::PointSet | Self::Polygon => "3D / 2D",
            Self::WellTrajectory => "3D / 2D / Log",
            Self::WellLogCurve | Self::SeismicWellTie => "Log / XPlot",
            Self::Geobody => "3D / 2D / XPlot",
        }
    }
}

/// Independent per-window visibility state controlled by the Object Tree checkboxes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowVisibility {
    pub show_inline: bool,
    pub show_crossline: bool,
    pub show_zslice: bool,
    pub show_cloud: bool,
    pub extra_slices: Vec<bool>,
    pub horizons: Vec<bool>,
    pub faults: Vec<bool>,
    pub point_sets: Vec<bool>,
    #[serde(default)]
    pub polygons: Vec<bool>,
    pub geobodies: Vec<bool>,
    /// Per-well visibility: 3D/2D wellbore visibility OR whether a well appears in a Well Log window.
    pub wells: Vec<bool>,
    /// Explicit per-well, per-curve visibility for Well Log windows: `well_log_curves[w_idx][c_idx]`.
    pub well_log_curves: Vec<Vec<bool>>,
    /// Explicit per-well Seismic Well-Tie track visibility for Well Log windows.
    pub well_seismic_tie: Vec<bool>,
    /// Explicit per-well Ricker Synthetic Seismogram track visibility for Well Log windows.
    pub well_synthetic: Vec<bool>,
}

impl WindowVisibility {
    /// Default spatial visibility (for 3D, 2D Section, and 2D Map windows).
    pub fn new(
        n_hor: usize,
        n_flt: usize,
        n_pts: usize,
        well_curve_counts: &[usize],
    ) -> Self {
        let mut horizons = vec![false; n_hor];
        if !horizons.is_empty() {
            horizons[0] = true;
        }
        let n_wells = well_curve_counts.len();
        Self {
            show_inline: true,
            show_crossline: true,
            show_zslice: true,
            show_cloud: false,
            extra_slices: Vec::new(),
            horizons,
            faults: vec![true; n_flt],
            point_sets: vec![true; n_pts],
            polygons: Vec::new(),
            geobodies: Vec::new(),
            wells: vec![true; n_wells],
            well_log_curves: well_curve_counts.iter().map(|&n| vec![false; n]).collect(),
            well_seismic_tie: vec![false; n_wells],
            well_synthetic: vec![false; n_wells],
        }
    }

    /// Clean blank-canvas visibility for 3D windows on application launch:
    /// ZERO surfaces, slices, clouds, faults, points, or wells ticked until explicitly toggled ON.
    pub fn new_empty_3d(
        n_hor: usize,
        n_flt: usize,
        n_pts: usize,
        well_curve_counts: &[usize],
    ) -> Self {
        let n_wells = well_curve_counts.len();
        Self {
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_cloud: false,
            extra_slices: Vec::new(),
            horizons: vec![false; n_hor],
            faults: vec![false; n_flt],
            point_sets: vec![false; n_pts],
            polygons: Vec::new(),
            geobodies: Vec::new(),
            wells: vec![false; n_wells],
            well_log_curves: well_curve_counts.iter().map(|&n| vec![false; n]).collect(),
            well_seismic_tie: vec![false; n_wells],
            well_synthetic: vec![false; n_wells],
        }
    }

    /// Explicit-by-default visibility for Well Log windows: ZERO presets or auto-enabled tracks!
    /// Nothing appears until the user explicitly checks a well/curve or has pinned it.
    pub fn new_explicit_logs(
        n_hor: usize,
        n_flt: usize,
        n_pts: usize,
        well_curve_counts: &[usize],
    ) -> Self {
        let n_wells = well_curve_counts.len();
        Self {
            show_inline: false,
            show_crossline: false,
            show_zslice: false,
            show_cloud: false,
            extra_slices: Vec::new(),
            horizons: vec![false; n_hor],
            faults: vec![false; n_flt],
            point_sets: vec![false; n_pts],
            polygons: Vec::new(),
            geobodies: Vec::new(),
            wells: vec![false; n_wells],
            well_log_curves: well_curve_counts.iter().map(|&n| vec![false; n]).collect(),
            well_seismic_tie: vec![false; n_wells],
            well_synthetic: vec![false; n_wells],
        }
    }

    pub fn sync_lengths(
        &mut self,
        n_hor: usize,
        n_flt: usize,
        n_pts: usize,
        well_curve_counts: &[usize],
        default_new_wells_on: bool,
    ) {
        self.horizons.resize(n_hor, true);
        self.faults.resize(n_flt, true);
        self.point_sets.resize(n_pts, true);
        let n_wells = well_curve_counts.len();
        self.wells.resize(n_wells, default_new_wells_on);
        self.well_seismic_tie.resize(n_wells, false);
        self.well_synthetic.resize(n_wells, false);
        self.well_log_curves.resize_with(n_wells, Vec::new);
        for (w_idx, &n_curves) in well_curve_counts.iter().enumerate() {
            self.well_log_curves[w_idx].resize(n_curves, false);
        }
    }

    pub fn is_curve_checked(&self, well_idx: usize, curve_idx: usize) -> bool {
        self.well_log_curves
            .get(well_idx)
            .and_then(|v| v.get(curve_idx).copied())
            .unwrap_or(false)
    }

    pub fn is_tie_checked(&self, well_idx: usize) -> bool {
        self.well_seismic_tie.get(well_idx).copied().unwrap_or(false)
    }

    pub fn is_synth_checked(&self, well_idx: usize) -> bool {
        self.well_synthetic.get(well_idx).copied().unwrap_or(false)
    }

    pub fn remove_horizon(&mut self, idx: usize) {
        if idx < self.horizons.len() {
            self.horizons.remove(idx);
        }
    }

    pub fn remove_fault(&mut self, idx: usize) {
        if idx < self.faults.len() {
            self.faults.remove(idx);
        }
    }

    pub fn remove_pointset(&mut self, idx: usize) {
        if idx < self.point_sets.len() {
            self.point_sets.remove(idx);
        }
    }

    pub fn remove_polygon(&mut self, idx: usize) {
        if idx < self.polygons.len() {
            self.polygons.remove(idx);
        }
    }

    pub fn remove_well(&mut self, idx: usize) {
        if idx < self.wells.len() {
            self.wells.remove(idx);
        }
        if idx < self.well_log_curves.len() {
            self.well_log_curves.remove(idx);
        }
        if idx < self.well_seismic_tie.len() {
            self.well_seismic_tie.remove(idx);
        }
        if idx < self.well_synthetic.len() {
            self.well_synthetic.remove(idx);
        }
    }

    pub fn remove_geobody(&mut self, idx: usize) {
        if idx < self.geobodies.len() {
            self.geobodies.remove(idx);
        }
    }
}

/// Curated 1-click 3D interpretation presentation presets (100% volume- & survey-agnostic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Scene3dPreset {
    /// Clean studio showcase: IL+XL slices, faults, key horizons (unconformities + evenly spaced
    /// anchors as translucent glass), primary target geobodies (salt/channels/chimneys/mounds),
    /// and sleek channel thalwegs & user polygons without redundant filled closure/outline clutter.
    #[default]
    Clean,
    /// Structural framework focus: fault planes, salt diapirs, key horizons (glass), and fault heave rims.
    Structural,
    /// Stratigraphic architecture focus: all horizons (distinct colors), channels, mounds & MTC glass.
    Stratigraphic,
    /// Traps & Fluids focus: closures (crisp rims + subtle tint), gas DHIs, chimneys, salt & faults.
    Traps,
    /// All interpreted layers visible simultaneously with translucent glass horizons & sleek polygon rims.
    All,
}

impl Scene3dPreset {
    pub const ALL: [Self; 5] = [
        Self::Clean,
        Self::Structural,
        Self::Stratigraphic,
        Self::Traps,
        Self::All,
    ];

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Clean => "Clean",
            Self::Structural => "Struct",
            Self::Stratigraphic => "Strat",
            Self::Traps => "Traps",
            Self::All => "All",
        }
    }
}

/// Result of applying a curated [`Scene3dPreset`] to a survey's interpretation objects.
pub struct Curated3dVis {
    pub horizons: Vec<bool>,
    pub faults: Vec<bool>,
    pub geobodies: Vec<bool>,
    pub polygons: Vec<bool>,
    pub horizon_opacity: f32,
    pub polygon_style: seis_interp::PolygonStyle3D,
}

/// Compute clean, volume-agnostic per-object 3D visibility, horizon glass opacity, and polygon style
/// for any [`Scene3dPreset`].
pub fn compute_curated_3d_visibility(
    horizons: &[seis_interp::Horizon3D],
    faults: &[seis_interp::FaultSurface],
    geobodies: &[seis_interp::Geobody3D],
    polygons: &[seis_interp::Polygon3D],
    structures: &[seis_interp::GeologicalStructure],
    preset: Scene3dPreset,
) -> Curated3dVis {
    use seis_interp::{GeometryRef, PolygonStyle3D};

    // Helper: pick up to `max_count` well-spaced horizons (always keeping ALL unconformities!).
    let pick_key_horizons = |max_count: usize| -> Vec<bool> {
        let n = horizons.len();
        if n <= max_count {
            return vec![true; n];
        }
        let mut vis = vec![false; n];
        let mut selected = 0usize;
        for (i, h) in horizons.iter().enumerate() {
            if h.surface_kind.is_unconformity() {
                vis[i] = true;
                selected += 1;
            }
        }
        let rem = max_count.saturating_sub(selected);
        if rem > 0 {
            let candidates: Vec<usize> = (0..n).filter(|&i| !vis[i]).collect();
            if candidates.len() <= rem {
                for i in candidates {
                    vis[i] = true;
                }
            } else if rem == 1 {
                vis[candidates[candidates.len() / 2]] = true;
            } else {
                for k in 0..rem {
                    let pos = (k * (candidates.len() - 1)) / (rem - 1);
                    vis[candidates[pos]] = true;
                }
            }
        }
        vis
    };

    let gb_kind = |gb: &seis_interp::Geobody3D| -> String {
        let gref = GeometryRef::Geobody(gb.name.clone());
        if let Some(st) = structures.iter().find(|s| s.members.contains(&gref)) {
            return st.kind.to_ascii_lowercase();
        }
        gb.name.to_ascii_lowercase()
    };

    let is_salt = |k: &str| k.contains("salt") || k.contains("diapir");
    let is_channel = |k: &str| k.contains("channel") || k.contains("fan") || k.contains("turbidite");
    let is_chimney = |k: &str| k.contains("chimney");
    let is_mound = |k: &str| k.contains("mound") || k.contains("reef") || k.contains("carbonate");
    let is_mtc = |k: &str| k.contains("mtc") || k.contains("slump") || k.contains("mass");
    let is_dhi = |k: &str| k.contains("dhi") || k.contains("gas show") || k.contains("amplitude anomaly");

    let poly_duplicates_gb = |p: &seis_interp::Polygon3D, gb_vis: &[bool]| -> bool {
        let pref = GeometryRef::Polygon(p.name.clone());
        structures.iter().any(|st| {
            st.members.contains(&pref)
                && st.members.iter().any(|m| match m {
                    GeometryRef::Geobody(gn) => geobodies
                        .iter()
                        .enumerate()
                        .any(|(gi, g)| g.name == *gn && gb_vis.get(gi).copied().unwrap_or(false)),
                    _ => false,
                })
        })
    };

    let is_closure_poly = |p: &seis_interp::Polygon3D| {
        p.category.eq_ignore_ascii_case("Closure") || p.name.to_ascii_lowercase().contains("closure")
    };
    let is_fault_heave_poly = |p: &seis_interp::Polygon3D| {
        p.category.eq_ignore_ascii_case("Fault Polygon")
            || p.name.to_ascii_lowercase().starts_with("fault heave:")
    };
    let is_channel_poly = |p: &seis_interp::Polygon3D| {
        p.category.eq_ignore_ascii_case("Channel") || p.name.to_ascii_lowercase().contains("channel")
    };

    match preset {
        Scene3dPreset::Clean => {
            let hor_vis = pick_key_horizons(4);
            let vis_h_cnt = hor_vis.iter().filter(|&&v| v).count();
            let flt_vis = vec![true; faults.len()];
            let gb_vis: Vec<bool> = geobodies
                .iter()
                .map(|gb| {
                    let k = gb_kind(gb);
                    // Keep primary 3D targets visible; sprawling MTC/DHI background envelopes
                    // stay 1 click away in `Traps` / `All` so the 3D scene stays crisp!
                    !is_mtc(&k) && !is_dhi(&k)
                })
                .collect();
            let poly_vis: Vec<bool> = polygons
                .iter()
                .map(|p| {
                    if is_closure_poly(p) || is_fault_heave_poly(p) {
                        return false;
                    }
                    if p.closed && poly_duplicates_gb(p, &gb_vis) {
                        return false;
                    }
                    // Keep open thalweg spines + manual user polygons visible!
                    true
                })
                .collect();
            Curated3dVis {
                horizons: hor_vis,
                faults: flt_vis,
                geobodies: gb_vis,
                polygons: poly_vis,
                horizon_opacity: if vis_h_cnt >= 3 { 0.58 } else { 0.96 },
                polygon_style: PolygonStyle3D::SubtleTint,
            }
        }
        Scene3dPreset::Structural => {
            let hor_vis = pick_key_horizons(4);
            let flt_vis = vec![true; faults.len()];
            let gb_vis: Vec<bool> = geobodies.iter().map(|gb| is_salt(&gb_kind(gb))).collect();
            let poly_vis: Vec<bool> = polygons.iter().map(is_fault_heave_poly).collect();
            Curated3dVis {
                horizons: hor_vis,
                faults: flt_vis,
                geobodies: gb_vis,
                polygons: poly_vis,
                horizon_opacity: 0.68,
                polygon_style: PolygonStyle3D::Outline,
            }
        }
        Scene3dPreset::Stratigraphic => {
            let hor_vis = vec![true; horizons.len()];
            let flt_vis = vec![false; faults.len()];
            let gb_vis: Vec<bool> = geobodies
                .iter()
                .map(|gb| {
                    let k = gb_kind(gb);
                    is_channel(&k) || is_mound(&k) || is_mtc(&k)
                })
                .collect();
            let poly_vis: Vec<bool> = polygons
                .iter()
                .map(|p| is_channel_poly(p) || p.category.eq_ignore_ascii_case("Carbonate Mound"))
                .collect();
            Curated3dVis {
                horizons: hor_vis,
                faults: flt_vis,
                geobodies: gb_vis,
                polygons: poly_vis,
                horizon_opacity: if horizons.len() >= 4 { 0.74 } else { 0.95 },
                polygon_style: PolygonStyle3D::Outline,
            }
        }
        Scene3dPreset::Traps => {
            let hor_vis = pick_key_horizons(3);
            let flt_vis = vec![true; faults.len()];
            let gb_vis: Vec<bool> = geobodies
                .iter()
                .map(|gb| {
                    let k = gb_kind(gb);
                    is_salt(&k) || is_chimney(&k) || is_dhi(&k) || is_channel(&k) || is_mound(&k)
                })
                .collect();
            let poly_vis: Vec<bool> = polygons
                .iter()
                .map(|p| is_closure_poly(p) || (!p.closed && is_channel_poly(p)))
                .collect();
            Curated3dVis {
                horizons: hor_vis,
                faults: flt_vis,
                geobodies: gb_vis,
                polygons: poly_vis,
                horizon_opacity: 0.56,
                polygon_style: PolygonStyle3D::SubtleTint,
            }
        }
        Scene3dPreset::All => Curated3dVis {
            horizons: vec![true; horizons.len()],
            faults: vec![true; faults.len()],
            geobodies: vec![true; geobodies.len()],
            polygons: vec![true; polygons.len()],
            horizon_opacity: if horizons.len() >= 3 { 0.58 } else { 0.96 },
            polygon_style: PolygonStyle3D::Outline,
        },
    }
}

/// An open visualization window tab (3D Scene, 2D Section, 2D Map, Well Log, or Wheeler Window).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VizWindow {
    pub id: u64,
    pub kind: VizWindowKind,
    pub title: String,
    pub section_axis: SliceAxis,
    pub section_wiggles: bool,
    pub section_overlays: bool,
    /// Show precision nice-interval coordinate gridlines & ticks on 2D seismic sections.
    #[serde(default = "default_true")]
    pub section_show_grid: bool,
    pub section_well_composite: bool,
    /// Show the synchronized `A — A'` arbitrary cross-section traverse inside this `Section2D` tab.
    #[serde(default)]
    pub section_arbitrary_line: bool,
    pub map_mode: Map2DMode,
    /// When `true`, this tab is a dedicated 2D Surface Viewer restricted strictly to gridded
    /// horizon surfaces (no faults, geobodies, 3D structure ROI overlays, wells, points, polygons,
    /// or Z-Slice background).
    #[serde(default)]
    pub surface_only: bool,
    /// Optional pinned horizon index for this 2D Surface / Map window (`None` = follow checked gridded surface).
    #[serde(default)]
    pub map_horizon_idx: Option<usize>,
    /// Enable directional shaded relief (OpendTect / GMT / QGIS hillshade) on 2D surface maps.
    #[serde(default = "default_true")]
    pub map_shaded_relief: bool,
    /// Sun illumination azimuth in degrees (`315°` = classic NW cartographic light).
    #[serde(default = "default_sun_az")]
    pub map_sun_azimuth_deg: f32,
    /// Sun elevation above horizon in degrees (`42°` default).
    #[serde(default = "default_sun_el")]
    pub map_sun_elevation_deg: f32,
    /// Shaded relief strength `[0.0, 1.0]`.
    #[serde(default = "default_relief_strength")]
    pub map_relief_strength: f32,
    /// Quantize structure/isopach color fill into discrete hypsometric contour bands (GMT/QGIS style).
    #[serde(default)]
    pub map_banded_contours: bool,
    /// Optional per-map colormap override (`None` = smart mode default, e.g. `Roma` for Structure).
    #[serde(default)]
    pub map_colormap: Option<ColormapPreset>,
    /// High-contrast contour stroke polarity (`Auto`, `Light`, `Dark`, `Gold`).
    #[serde(default)]
    pub map_contour_style: MapContourStyle,
    /// Show subtle IL/XL coordinate graticule, physical scale bar, and rotated North arrow on 2D Maps.
    #[serde(default = "default_true")]
    pub map_show_graticule: bool,
    /// Show detected 4-way & fault-bounded structural closures (spill-point contour + crest) on 2D Maps.
    #[serde(default)]
    pub map_show_closures: bool,
    /// Enable interactive Before/After Swipe Curtain & Blink (`B`) comparator on this 2D tab.
    #[serde(default)]
    pub swipe_enabled: bool,
    /// Normalized curtain divider position `[0.05..0.95]` (`0.5` = center).
    #[serde(default = "default_half")]
    pub swipe_split: f32,
    /// When `true` (toggled via `B` key or Blink button), show full-frame Layer B instead of split curtain.
    #[serde(default)]
    pub swipe_blink_b: bool,
    /// Optional Layer B `Map2DMode` override for 2D Map swipe comparator (`None` = smart default).
    #[serde(default)]
    pub swipe_compare_map_mode: Option<Map2DMode>,
    /// Optional Layer B volume ID override for 2D Section swipe comparator (`None` = smart default).
    #[serde(default)]
    pub swipe_compare_volume_id: Option<usize>,
    pub active_well: usize,
    pub log_fixed_scale: bool,
    pub zoom_2d: f32,
    #[serde(default = "default_one")]
    pub stretch_x_2d: f32,
    #[serde(default = "default_one")]
    pub stretch_y_2d: f32,
    #[serde(default)]
    pub stretch_mode_2d: bool,
    pub pan_2d: [f32; 2],
    pub fit_aspect_2d: bool,
    #[serde(default = "default_one")]
    pub log_z_zoom: f32,
    #[serde(default)]
    pub log_z_pan: f32,
    #[serde(skip)]
    pub camera: Option<OrbitCamera>,
    pub vis: WindowVisibility,
}

fn default_one() -> f32 {
    1.0
}

fn default_half() -> f32 {
    0.5
}

fn default_true() -> bool {
    true
}

fn default_sun_az() -> f32 {
    315.0
}

fn default_sun_el() -> f32 {
    42.0
}

fn default_relief_strength() -> f32 {
    0.78
}

impl VizWindow {
    fn base(id: u64, kind: VizWindowKind, title: String, vis: WindowVisibility) -> Self {
        Self {
            id,
            kind,
            title,
            section_axis: SliceAxis::Inline,
            section_wiggles: false,
            section_overlays: true,
            section_show_grid: true,
            section_well_composite: false,
            section_arbitrary_line: false,
            map_mode: Map2DMode::ZSlice,
            surface_only: false,
            map_horizon_idx: None,
            map_shaded_relief: true,
            map_sun_azimuth_deg: 315.0,
            map_sun_elevation_deg: 42.0,
            map_relief_strength: 0.78,
            map_banded_contours: false,
            map_colormap: None,
            map_contour_style: MapContourStyle::Auto,
            map_show_graticule: true,
            map_show_closures: false,
            swipe_enabled: false,
            swipe_split: 0.5,
            swipe_blink_b: false,
            swipe_compare_map_mode: None,
            swipe_compare_volume_id: None,
            active_well: 0,
            log_fixed_scale: true,
            zoom_2d: 1.0,
            stretch_x_2d: 1.0,
            stretch_y_2d: 1.0,
            stretch_mode_2d: false,
            pan_2d: [0.0, 0.0],
            fit_aspect_2d: false,
            log_z_zoom: 1.0,
            log_z_pan: 0.0,
            camera: None,
            vis,
        }
    }

    pub fn new_3d(id: u64, seq: usize, vis: WindowVisibility) -> Self {
        Self::base(id, VizWindowKind::Scene3D, format!("3D Window {seq}"), vis)
    }

    pub fn new_2d(id: u64, seq: usize, axis: SliceAxis, vis: WindowVisibility) -> Self {
        let vert_axis = match axis {
            SliceAxis::Crossline => SliceAxis::Crossline,
            _ => SliceAxis::Inline,
        };
        let title = match vert_axis {
            SliceAxis::Crossline => format!("2D Crossline #{seq}"),
            _ => format!("2D Inline #{seq}"),
        };
        let mut w = Self::base(id, VizWindowKind::Section2D, title, vis);
        w.section_axis = vert_axis;
        w
    }

    pub fn new_map(id: u64, seq: usize, vis: WindowVisibility) -> Self {
        let mut w = Self::base(id, VizWindowKind::Map2D, format!("2D Map #{seq}"), vis);
        w.section_axis = SliceAxis::ZSlice;
        w.fit_aspect_2d = true;
        w
    }

    /// Returns `true` when this tab acts as a dedicated 2D Surface Viewer (gridded surfaces only).
    pub fn is_surface_viewer(&self) -> bool {
        self.kind == VizWindowKind::Map2D && (self.surface_only || self.map_mode.is_surface_mode())
    }

    /// Window-instance-aware Object Tree compatibility (a dedicated 2D Surface Viewer ONLY
    /// supports gridded `HorizonSurface` objects and rejects faults, geobodies, wells, points,
    /// polygons, and Z-slices).
    pub fn supports_object(&self, obj: TreeObjectKind) -> DisplaySupport {
        if self.is_surface_viewer() {
            if obj == TreeObjectKind::HorizonSurface {
                DisplaySupport::MultiToggle
            } else {
                DisplaySupport::Unsupported
            }
        } else {
            self.kind.supports(obj)
        }
    }

    pub fn new_surface_map(
        id: u64,
        seq: usize,
        horizon_idx: Option<usize>,
        horizon_name: Option<&str>,
        vis: WindowVisibility,
    ) -> Self {
        let title = match horizon_name {
            Some(name) if !name.trim().is_empty() => format!("2D Surface: {}", name.trim()),
            _ => format!("2D Surface #{seq}"),
        };
        let mut w = Self::base(id, VizWindowKind::Map2D, title, vis);
        w.section_axis = SliceAxis::ZSlice;
        w.map_mode = Map2DMode::HorizonStructure;
        w.surface_only = true;
        w.map_horizon_idx = horizon_idx;
        w.map_show_closures = false;
        w.fit_aspect_2d = true;
        w
    }

    pub fn new_logs(id: u64, seq: usize, title: impl Into<String>, vis: WindowVisibility) -> Self {
        let t = title.into();
        let title = if t.is_empty() {
            format!("Well Logs #{seq}")
        } else {
            t
        };
        Self::base(id, VizWindowKind::WellLogs, title, vis)
    }

    pub fn new_wheeler(id: u64, seq: usize, vis: WindowVisibility) -> Self {
        Self::base(id, VizWindowKind::Wheeler, format!("Wheeler #{seq}"), vis)
    }

    pub fn new_crossplot(id: u64, seq: usize, vis: WindowVisibility) -> Self {
        Self::base(id, VizWindowKind::Crossplot, format!("Crossplot #{seq}"), vis)
    }
}

impl SeisWorkstation {
    pub fn active_viz_window(&self) -> Option<&VizWindow> {
        self.viz_tabs.get(self.active_viz_tab)
    }

    pub fn active_viz_window_mut(&mut self) -> Option<&mut VizWindow> {
        self.viz_tabs.get_mut(self.active_viz_tab)
    }

    pub fn active_viz_kind(&self) -> Option<VizWindowKind> {
        self.active_viz_window().map(|w| w.kind)
    }

    /// Ensure every open tab's per-window visibility arrays match the current survey object counts.
    pub fn normalize_all_window_vis(&mut self) {
        let n_hor = self.horizons.len();
        let n_flt = self.faults.len();
        let n_pts = self.point_sets.len();
        let well_curve_counts: Vec<usize> = self.wells.iter().map(|w| w.logs.len()).collect();
        let n_wells = well_curve_counts.len();
        for tab in &mut self.viz_tabs {
            // Spatial windows default newly imported wells to ON; Log windows stay explicit (OFF)
            let default_new_wells_on = tab.kind != VizWindowKind::WellLogs;
            tab.vis.sync_lengths(
                n_hor,
                n_flt,
                n_pts,
                &well_curve_counts,
                default_new_wells_on,
            );
            tab.vis.geobodies.resize(self.geobodies.len(), tab.kind != VizWindowKind::WellLogs);
            tab.vis.polygons.resize(self.polygons.len(), tab.kind != VizWindowKind::WellLogs);
            tab.vis.extra_slices.resize(self.extra_slices.len(), tab.kind == VizWindowKind::Scene3D);
            if n_wells > 0 && tab.active_well >= n_wells {
                tab.active_well = 0;
            }
        }
        self.pinned_log_wells.retain(|&w| w < n_wells);
    }

    /// Build a fresh spatial `WindowVisibility` mirroring the current interpretation objects.
    pub fn make_default_window_vis(&self) -> WindowVisibility {
        let curve_counts: Vec<usize> = self.wells.iter().map(|w| w.logs.len()).collect();
        let mut vis = WindowVisibility::new(
            self.horizons.len(),
            self.faults.len(),
            self.point_sets.len(),
            &curve_counts,
        );
        for (i, h) in self.horizons.iter().enumerate() {
            vis.horizons[i] = h.visible;
        }
        for (i, f) in self.faults.iter().enumerate() {
            vis.faults[i] = f.visible;
        }
        for (i, p) in self.point_sets.iter().enumerate() {
            vis.point_sets[i] = p.visible;
        }
        for (i, w) in self.wells.iter().enumerate() {
            vis.wells[i] = w.visible;
        }
        vis.polygons = self.polygons.iter().map(|p| p.visible).collect();
        vis.extra_slices = self.extra_slices.iter().map(|s| s.visible).collect();
        vis
    }

    /// Build a fresh explicit `WindowVisibility` for a Well Log window (nothing on unless pinned!).
    pub fn make_explicit_log_vis(&self) -> WindowVisibility {
        let curve_counts: Vec<usize> = self.wells.iter().map(|w| w.logs.len()).collect();
        WindowVisibility::new_explicit_logs(
            self.horizons.len(),
            self.faults.len(),
            self.point_sets.len(),
            &curve_counts,
        )
    }

    /// Push a tab's `WindowVisibility` & view settings into the live workstation state.
    /// Crucially, 3D GPU visibility flags (`show_inline`, `horizons[i].visible`, etc.) are ONLY
    /// updated for `Scene3D` tabs so tiling a 3D window beside a 2D or Well Log window never
    /// overwrites the 3D scene's checked objects or triggers spurious GPU re-renders!
    pub fn apply_tab_to_runtime(&mut self, tab_idx: usize) {
        let Some(tab) = self.viz_tabs.get(tab_idx).cloned() else {
            return;
        };

        match tab.kind {
            VizWindowKind::Scene3D => {
                let mut interp_changed = false;
                let mut frame_changed = false;

                if let Some(cam) = tab.camera.clone() {
                    let cam_diff = (self.camera.yaw - cam.yaw).abs() > 1e-6
                        || (self.camera.pitch - cam.pitch).abs() > 1e-6
                        || (self.camera.distance - cam.distance).abs() > 1e-6
                        || (self.camera.target - cam.target).length_squared() > 1e-10
                        || (self.camera.fov_y_rad - cam.fov_y_rad).abs() > 1e-6;
                    if cam_diff {
                        self.camera = cam;
                        frame_changed = true;
                    }
                }

                if self.show_inline != tab.vis.show_inline {
                    self.show_inline = tab.vis.show_inline;
                    frame_changed = true;
                }
                if self.show_crossline != tab.vis.show_crossline {
                    self.show_crossline = tab.vis.show_crossline;
                    frame_changed = true;
                }
                if self.show_zslice != tab.vis.show_zslice {
                    self.show_zslice = tab.vis.show_zslice;
                    frame_changed = true;
                }
                if self.vol_render.enabled != tab.vis.show_cloud {
                    self.vol_render.enabled = tab.vis.show_cloud;
                    frame_changed = true;
                }
                let mut extra_changed = false;
                for (i, sl) in self.extra_slices.iter_mut().enumerate() {
                    let v = tab.vis.extra_slices.get(i).copied().unwrap_or(sl.visible);
                    if sl.visible != v {
                        sl.visible = v;
                        extra_changed = true;
                    }
                }
                if extra_changed {
                    self.dirty_extra_slices = true;
                    frame_changed = true;
                }
                for (i, h) in self.horizons.iter_mut().enumerate() {
                    let v = tab.vis.horizons.get(i).copied().unwrap_or(h.visible);
                    if h.visible != v {
                        h.visible = v;
                        interp_changed = true;
                    }
                }
                for (i, f) in self.faults.iter_mut().enumerate() {
                    let v = tab.vis.faults.get(i).copied().unwrap_or(f.visible);
                    if f.visible != v {
                        f.visible = v;
                        interp_changed = true;
                    }
                }
                for (i, p) in self.point_sets.iter_mut().enumerate() {
                    let v = tab.vis.point_sets.get(i).copied().unwrap_or(p.visible);
                    if p.visible != v {
                        p.visible = v;
                        interp_changed = true;
                    }
                }
                for (i, w) in self.wells.iter_mut().enumerate() {
                    let v = tab.vis.wells.get(i).copied().unwrap_or(w.visible);
                    if w.visible != v {
                        w.visible = v;
                        interp_changed = true;
                    }
                }
                for (i, gb) in self.geobodies.iter_mut().enumerate() {
                    let v = tab.vis.geobodies.get(i).copied().unwrap_or(gb.visible);
                    if gb.visible != v {
                        gb.visible = v;
                        interp_changed = true;
                    }
                }
                for (i, poly) in self.polygons.iter_mut().enumerate() {
                    let v = tab.vis.polygons.get(i).copied().unwrap_or(poly.visible);
                    if poly.visible != v {
                        poly.visible = v;
                        interp_changed = true;
                    }
                }

                if interp_changed {
                    self.sync_horizon_residency();
                    self.dirty_interp = true;
                    self.dirty_frame = true;
                } else if frame_changed {
                    self.dirty_frame = true;
                }
            }
            VizWindowKind::Section2D => {
                self.section_2d_axis = tab.section_axis;
                self.section_2d_show_wiggles = tab.section_wiggles;
                self.section_2d_show_overlays = tab.section_overlays;
            }
            VizWindowKind::Map2D => {
                self.section_2d_axis = SliceAxis::ZSlice;
                self.section_2d_show_overlays = tab.section_overlays;
            }
            VizWindowKind::WellLogs => {
                if !self.wells.is_empty() {
                    self.active_well = tab.active_well.min(self.wells.len() - 1);
                }
                self.log_fixed_scale = tab.log_fixed_scale;
            }
            VizWindowKind::Wheeler => {
                self.section_2d_axis = tab.section_axis;
            }
            VizWindowKind::Crossplot => {}
        }
    }

    /// Save changes made inside the active 3D/2D/Log view controls back into the active tab record.
    pub fn sync_runtime_into_active_tab(&mut self) {
        let il = self.show_inline;
        let xl = self.show_crossline;
        let z = self.show_zslice;
        let cloud = self.vol_render.enabled;
        let extra_vis: Vec<bool> = self.extra_slices.iter().map(|s| s.visible).collect();
        let hor_vis: Vec<bool> = self.horizons.iter().map(|h| h.visible).collect();
        let flt_vis: Vec<bool> = self.faults.iter().map(|f| f.visible).collect();
        let pts_vis: Vec<bool> = self.point_sets.iter().map(|p| p.visible).collect();
        let well_vis: Vec<bool> = self.wells.iter().map(|w| w.visible).collect();
        let gb_vis: Vec<bool> = self.geobodies.iter().map(|g| g.visible).collect();
        let poly_vis: Vec<bool> = self.polygons.iter().map(|p| p.visible).collect();
        let ax = self.section_2d_axis;
        let wig = self.section_2d_show_wiggles;
        let ovl = self.section_2d_show_overlays;
        let well_idx = self.active_well;
        let fixed = self.log_fixed_scale;
        let cam = self.camera.clone();

        if let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab) {
            match tab.kind {
                VizWindowKind::Scene3D => {
                    tab.camera = Some(cam);
                    tab.vis.show_inline = il;
                    tab.vis.show_crossline = xl;
                    tab.vis.show_zslice = z;
                    tab.vis.show_cloud = cloud;
                    tab.vis.extra_slices = extra_vis;
                    tab.vis.horizons = hor_vis;
                    tab.vis.faults = flt_vis;
                    tab.vis.point_sets = pts_vis;
                    tab.vis.wells = well_vis;
                    tab.vis.geobodies = gb_vis;
                    tab.vis.polygons = poly_vis;
                }
                VizWindowKind::Section2D => {
                    tab.section_axis = ax;
                    tab.section_wiggles = wig;
                    tab.section_overlays = ovl;
                }
                VizWindowKind::Map2D => {
                    tab.section_axis = SliceAxis::ZSlice;
                    tab.section_overlays = ovl;
                }
                VizWindowKind::WellLogs => {
                    tab.active_well = well_idx;
                    tab.log_fixed_scale = fixed;
                }
                VizWindowKind::Wheeler => {
                    tab.section_axis = ax;
                }
                VizWindowKind::Crossplot => {}
            }
        }
        self.sync_horizon_residency();
    }

    /// Focus tab `idx`, keeping 2-Up split left/right slots stable without unexpected pane swapping.
    pub fn focus_viz_tab(&mut self, idx: usize) {
        if idx >= self.viz_tabs.len() {
            return;
        }
        if idx != self.active_viz_tab {
            let prev = self.active_viz_tab;
            self.cancel_active_drags();
            self.sync_runtime_into_active_tab();
            if self.tile_split_mode {
                let (l, r) = self.resolved_split_slots();
                if idx != l && idx != r {
                    // Replace whichever slot was previously active so the companion stays anchored
                    if prev == l {
                        self.split_left_tab = Some(idx);
                        self.split_right_tab = Some(r);
                    } else {
                        self.split_left_tab = Some(l);
                        self.split_right_tab = Some(idx);
                    }
                }
            }
            if prev < self.viz_tabs.len() {
                self.secondary_viz_tab = Some(prev);
            }
            self.active_viz_tab = idx;
            self.apply_tab_to_runtime(idx);
            self.dirty_section_2d = true;
            self.mark_frame_dirty();
        }
    }

    /// Resolve stable `(left_idx, right_idx)` slots for 2-Up tiled mode without index sorting flips.
    pub fn resolved_split_slots(&self) -> (usize, usize) {
        let n = self.viz_tabs.len();
        if n < 2 {
            return (0, 0);
        }
        let valid = |o: Option<usize>| o.filter(|&i| i < n);
        if let (Some(l), Some(r)) = (valid(self.split_left_tab), valid(self.split_right_tab))
            && l != r
            && (l == self.active_viz_tab || r == self.active_viz_tab)
        {
            return (l, r);
        }
        let a = self.active_viz_tab.min(n - 1);
        let b = self
            .companion_viz_tab_index()
            .unwrap_or(if a == 0 { 1 } else { 0 });
        (a, b)
    }

    /// Explicitly swap Left and Right panes in 2-Up tiled mode.
    pub fn swap_split_panes(&mut self) {
        if self.viz_tabs.len() < 2 {
            return;
        }
        let (l, r) = self.resolved_split_slots();
        self.split_left_tab = Some(r);
        self.split_right_tab = Some(l);
        self.mark_frame_dirty();
    }

    /// Manually add a new 3D Window tab and focus it.
    pub fn add_3d_tab(&mut self) {
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let curve_counts: Vec<usize> = self.wells.iter().map(|w| w.logs.len()).collect();
        let vis = WindowVisibility::new_empty_3d(
            self.horizons.len(),
            self.faults.len(),
            self.point_sets.len(),
            &curve_counts,
        );
        let mut tab = VizWindow::new_3d(id, seq, vis);
        tab.camera = Some(self.camera.clone());
        let name = tab.title.clone();
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        self.active_viz_tab = self.viz_tabs.len() - 1;
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.mark_frame_dirty();
        self.status_msg = format!("Opened new {name}");
    }

    /// Manually add a new 2D Section Window tab (vertical Inline or Crossline) and focus it.
    pub fn add_2d_tab(&mut self, axis: SliceAxis) {
        if axis == SliceAxis::ZSlice {
            self.add_map_tab();
            return;
        }
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let vis = self.make_default_window_vis();
        let tab = VizWindow::new_2d(id, seq, axis, vis);
        let name = tab.title.clone();
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        self.active_viz_tab = self.viz_tabs.len() - 1;
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.dirty_section_2d = true;
        self.status_msg = format!("Opened new {name}");
    }

    /// Manually add a new 2D Map / Z-Slice plan-view Window tab and focus it.
    pub fn add_map_tab(&mut self) {
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let vis = self.make_default_window_vis();
        let tab = VizWindow::new_map(id, seq, vis);
        let name = tab.title.clone();
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        self.active_viz_tab = self.viz_tabs.len() - 1;
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.dirty_section_2d = true;
        self.status_msg = format!("Opened new {name}");
    }

    /// Open a dedicated 2D Surface Viewer (gridded surfaces ONLY — no faults, geobodies, wells,
    /// polygons, point sets, or 3D structure overlays).
    /// When `horizon_idx` is `None`, opens cleanly with NO default surface checked until the user
    /// selects a gridded surface in the Project Tree or `Surface ▾` picker.
    pub fn add_surface_map_tab(&mut self, horizon_idx: Option<usize>) {
        self.sync_runtime_into_active_tab();
        let resolved_idx = match horizon_idx {
            Some(i) if i < self.horizons.len() && self.horizon_is_gridded_surface(i) => Some(i),
            Some(i) if i < self.horizons.len() => {
                let hname = self.horizons[i].name.clone();
                self.push_toast(
                    crate::state::ToastLevel::Warning,
                    format!("'{hname}' is not a gridded surface yet — track or grid it first"),
                );
                None
            }
            _ => None,
        };

        if let Some(hi) = resolved_idx {
            self.active_horizon = hi;
        }
        let h_name = resolved_idx
            .and_then(|i| self.horizons.get(i))
            .map(|h| h.name.clone());

        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        // Start with clean blank visibility: ONLY an explicitly requested gridded surface is checked.
        let curve_counts: Vec<usize> = self.wells.iter().map(|w| w.logs.len()).collect();
        let mut vis = WindowVisibility::new_empty_3d(
            self.horizons.len(),
            self.faults.len(),
            self.point_sets.len(),
            &curve_counts,
        );
        vis.polygons = vec![false; self.polygons.len()];
        vis.geobodies = vec![false; self.geobodies.len()];
        if let Some(hi) = resolved_idx {
            if hi >= vis.horizons.len() {
                vis.horizons.resize(hi + 1, false);
            }
            vis.horizons[hi] = true;
        }
        let tab = VizWindow::new_surface_map(id, seq, resolved_idx, h_name.as_deref(), vis);
        let name = tab.title.clone();
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        self.active_viz_tab = self.viz_tabs.len() - 1;
        self.show_horizon_contours = true;
        self.apply_tab_to_runtime(self.active_viz_tab);
        self.map_attr_cache_key = None;
        self.dirty_section_2d = true;
        self.status_msg = if resolved_idx.is_some() {
            format!("Opened {name} (Gridded Surface Viewer)")
        } else {
            format!("Opened {name} — check a gridded surface in Project Tree → Surfaces")
        };
    }

    /// Focus an already-open tab compatible with `obj`, or open the preferred window type for it.
    pub fn open_compatible_window_for(&mut self, obj: TreeObjectKind) {
        if let Some(pos) = self.viz_tabs.iter().position(|t| t.kind.can_display(obj)) {
            self.focus_viz_tab(pos);
            if obj == TreeObjectKind::SeismicInline
                && self.viz_tabs[pos].kind == VizWindowKind::Section2D
            {
                self.viz_tabs[pos].section_axis = SliceAxis::Inline;
                self.viz_tabs[pos].title = "2D Inline".into();
                self.dirty_section_2d = true;
            } else if obj == TreeObjectKind::SeismicCrossline
                && self.viz_tabs[pos].kind == VizWindowKind::Section2D
            {
                self.viz_tabs[pos].section_axis = SliceAxis::Crossline;
                self.viz_tabs[pos].title = "2D Crossline".into();
                self.dirty_section_2d = true;
            }
            return;
        }
        match obj.preferred_window() {
            VizWindowKind::Scene3D => self.add_3d_tab(),
            VizWindowKind::Section2D => {
                let ax = if obj == TreeObjectKind::SeismicCrossline {
                    SliceAxis::Crossline
                } else {
                    SliceAxis::Inline
                };
                self.add_2d_tab(ax);
            }
            VizWindowKind::Map2D => self.add_map_tab(),
            VizWindowKind::WellLogs => {
                self.add_log_tab();
            }
            VizWindowKind::Wheeler => {
                self.add_wheeler_tab();
            }
            VizWindowKind::Crossplot => {
                self.add_crossplot_tab();
            }
        }
    }

    /// Manually add a new Rock-Physics Crossplot + Oracles QC tab and focus it.
    pub fn add_crossplot_tab(&mut self) {
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let vis = self.make_default_window_vis();
        let tab = VizWindow::new_crossplot(id, seq, vis);
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        let new_idx = self.viz_tabs.len() - 1;
        self.active_viz_tab = new_idx;
        self.apply_tab_to_runtime(new_idx);
        self.status_msg = format!("Opened Crossplot #{seq} (Rock-Physics + Oracles QC)");
    }

    /// Manually add a new Chronostratigraphic Wheeler Diagram tab and focus it.
    pub fn add_wheeler_tab(&mut self) {
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let vis = self.make_default_window_vis();
        let tab = VizWindow::new_wheeler(id, seq, vis);
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        let new_idx = self.viz_tabs.len() - 1;
        self.active_viz_tab = new_idx;
        self.apply_tab_to_runtime(new_idx);
        self.wheeler_cache_key = None;
        self.status_msg = format!("Opened Wheeler #{seq} (Chronostratigraphic RGT view)");
    }

    /// Manually add a new Well Log Window tab and focus it.
    /// Completely explicit by default (zero preset templates!) — ONLY wells and tracks that the
    /// user explicitly pinned are pre-checked when opening a new Log tab.
    pub fn add_log_tab(&mut self) {
        self.sync_runtime_into_active_tab();
        let id = self.next_viz_tab_id;
        self.next_viz_tab_id += 1;
        let seq = id as usize;
        let vis = self.make_explicit_log_vis();
        let tab = VizWindow::new_logs(id, seq, format!("Well Logs #{seq}"), vis);
        if !self.viz_tabs.is_empty() {
            self.secondary_viz_tab = Some(self.active_viz_tab);
        }
        self.viz_tabs.push(tab);
        let new_idx = self.viz_tabs.len() - 1;
        self.active_viz_tab = new_idx;

        // Apply any user-pinned wells (and pinned tracks for each pinned well)
        let pinned_wells = self.pinned_log_wells.clone();
        for w_idx in pinned_wells {
            self.set_well_in_log_tab(new_idx, w_idx, true);
        }
        self.refresh_log_tab_title(new_idx);
        self.apply_tab_to_runtime(new_idx);
        let title = self.viz_tabs[new_idx].title.clone();
        self.status_msg = format!("Opened {title}");
    }

    /// Update a Well Log tab's title to reflect the currently checked wells.
    pub fn refresh_log_tab_title(&mut self, tab_idx: usize) {
        let Some(tab) = self.viz_tabs.get(tab_idx) else {
            return;
        };
        if tab.kind != VizWindowKind::WellLogs {
            return;
        }
        let checked_wells: Vec<usize> = tab
            .vis
            .wells
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| (on && i < self.wells.len()).then_some(i))
            .collect();
        let new_title = match checked_wells.len() {
            0 => "Well Logs".to_string(),
            1 => {
                let w = &self.wells[checked_wells[0]];
                let short = w.name.split_whitespace().next().unwrap_or(&w.name);
                format!("Logs · {short}")
            }
            n => format!("Logs · {n} wells"),
        };
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx) {
            tab.title = new_title;
            if let Some(&first_w) = checked_wells.first() {
                tab.active_well = first_w;
            }
        }
    }

    pub fn is_well_pinned(&self, well_idx: usize) -> bool {
        self.pinned_log_wells.contains(&well_idx)
    }

    pub fn is_track_pinned(&self, key: &str) -> bool {
        let upper = key.to_ascii_uppercase();
        self.pinned_log_tracks.iter().any(|k| k == &upper)
    }

    /// Apply any user-pinned track keys (`GR`, `RHOB`, `__SEISMIC_TIE__`, `__SYNTHETIC__`, etc.)
    /// to `well_idx` inside `tab_idx`. If nothing is pinned, this is a no-op (100% explicit!).
    pub fn apply_pinned_tracks_to_well(&mut self, tab_idx: usize, well_idx: usize) {
        if self.pinned_log_tracks.is_empty() || well_idx >= self.wells.len() {
            return;
        }
        self.normalize_all_window_vis();
        let curve_names: Vec<String> = self.wells[well_idx]
            .logs
            .iter()
            .map(|c| c.name.to_ascii_uppercase())
            .collect();
        let pinned = self.pinned_log_tracks.clone();

        if let Some(tab) = self.viz_tabs.get_mut(tab_idx) {
            for key in &pinned {
                if key == TRACK_KEY_SEISMIC_TIE {
                    if let Some(slot) = tab.vis.well_seismic_tie.get_mut(well_idx) {
                        *slot = true;
                    }
                } else if key == TRACK_KEY_SYNTHETIC {
                    if let Some(slot) = tab.vis.well_synthetic.get_mut(well_idx) {
                        *slot = true;
                    }
                } else if let Some(curves_vis) = tab.vis.well_log_curves.get_mut(well_idx) {
                    for (ci, cname) in curve_names.iter().enumerate() {
                        if cname == key
                            && let Some(slot) = curves_vis.get_mut(ci)
                        {
                            *slot = true;
                        }
                    }
                }
            }
        }
    }

    /// Explicitly show or hide `well_idx` inside a Well Log tab.
    /// When turning a well ON, applies only user-pinned tracks (if any); otherwise leaves tracks 100% explicit.
    pub fn set_well_in_log_tab(&mut self, tab_idx: usize, well_idx: usize, on: bool) {
        self.normalize_all_window_vis();
        if well_idx >= self.wells.len() {
            return;
        }
        let was_on = self
            .viz_tabs
            .get(tab_idx)
            .and_then(|t| t.vis.wells.get(well_idx).copied())
            .unwrap_or(false);
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx)
            && tab.kind == VizWindowKind::WellLogs
            && let Some(slot) = tab.vis.wells.get_mut(well_idx)
        {
            *slot = on;
            if on {
                tab.active_well = well_idx;
            }
        }
        if on && !was_on {
            self.active_well = well_idx;
            self.apply_pinned_tracks_to_well(tab_idx, well_idx);
        }
        self.refresh_log_tab_title(tab_idx);
    }

    pub fn toggle_well_in_log_tab(&mut self, tab_idx: usize, well_idx: usize) {
        let cur = self
            .viz_tabs
            .get(tab_idx)
            .and_then(|t| t.vis.wells.get(well_idx).copied())
            .unwrap_or(false);
        self.set_well_in_log_tab(tab_idx, well_idx, !cur);
    }

    /// Explicitly toggle curve `curve_idx` for `well_idx` in a Well Log tab.
    /// Checking a curve ON also ensures its parent well is checked ON in that Log tab.
    pub fn toggle_curve_in_log_tab(&mut self, tab_idx: usize, well_idx: usize, curve_idx: usize) {
        self.normalize_all_window_vis();
        let mut turned_on = false;
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx)
            && tab.kind == VizWindowKind::WellLogs
            && let Some(curves) = tab.vis.well_log_curves.get_mut(well_idx)
            && let Some(slot) = curves.get_mut(curve_idx)
        {
            *slot = !*slot;
            turned_on = *slot;
            if turned_on && let Some(w_slot) = tab.vis.wells.get_mut(well_idx) {
                *w_slot = true;
                tab.active_well = well_idx;
            }
        }
        if turned_on {
            self.active_well = well_idx;
            self.refresh_log_tab_title(tab_idx);
        }
    }

    pub fn toggle_tie_in_log_tab(&mut self, tab_idx: usize, well_idx: usize) {
        self.normalize_all_window_vis();
        let mut turned_on = false;
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx)
            && tab.kind == VizWindowKind::WellLogs
            && let Some(slot) = tab.vis.well_seismic_tie.get_mut(well_idx)
        {
            *slot = !*slot;
            turned_on = *slot;
            if turned_on && let Some(w_slot) = tab.vis.wells.get_mut(well_idx) {
                *w_slot = true;
                tab.active_well = well_idx;
            }
        }
        if turned_on {
            self.active_well = well_idx;
            self.refresh_log_tab_title(tab_idx);
        }
    }

    pub fn toggle_synth_in_log_tab(&mut self, tab_idx: usize, well_idx: usize) {
        self.normalize_all_window_vis();
        let mut turned_on = false;
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx)
            && tab.kind == VizWindowKind::WellLogs
            && let Some(slot) = tab.vis.well_synthetic.get_mut(well_idx)
        {
            *slot = !*slot;
            turned_on = *slot;
            if turned_on && let Some(w_slot) = tab.vis.wells.get_mut(well_idx) {
                *w_slot = true;
                tab.active_well = well_idx;
            }
        }
        if turned_on {
            self.active_well = well_idx;
            self.refresh_log_tab_title(tab_idx);
        }
    }

    /// Pin or unpin a well so future `+ Log` tabs automatically include it.
    pub fn toggle_pin_well(&mut self, well_idx: usize) {
        if well_idx >= self.wells.len() {
            return;
        }
        if let Some(pos) = self.pinned_log_wells.iter().position(|&w| w == well_idx) {
            self.pinned_log_wells.remove(pos);
            self.status_msg = format!("Unpinned well '{}'", self.wells[well_idx].name);
        } else {
            self.pinned_log_wells.push(well_idx);
            // If currently in a Log tab, also ensure this pinned well is visible
            let active_idx = self.active_viz_tab;
            if self.active_viz_kind() == Some(VizWindowKind::WellLogs) {
                self.set_well_in_log_tab(active_idx, well_idx, true);
            }
            self.status_msg = format!(
                "Pinned well '{}' — new Log tabs will include it automatically",
                self.wells[well_idx].name
            );
        }
    }

    /// Pin or unpin a track key (`GR`, `DT`, `RHOB`, `PHIE`, `AI`, `__SEISMIC_TIE__`, `__SYNTHETIC__`).
    /// Pinning enables that track on all currently visible wells in the active Log tab and auto-enables
    /// it whenever you check another well into any Log window!
    pub fn toggle_pin_track(&mut self, key: &str) {
        let upper = key.to_ascii_uppercase();
        let display = match upper.as_str() {
            TRACK_KEY_SEISMIC_TIE => "Seismic Well-Tie".to_string(),
            TRACK_KEY_SYNTHETIC => "Ricker Synthetic".to_string(),
            other => other.to_string(),
        };
        if let Some(pos) = self.pinned_log_tracks.iter().position(|k| k == &upper) {
            self.pinned_log_tracks.remove(pos);
            self.status_msg = format!("Unpinned track '{display}' (back to explicit)");
        } else {
            self.pinned_log_tracks.push(upper);
            let active_idx = self.active_viz_tab;
            if self.active_viz_kind() == Some(VizWindowKind::WellLogs) {
                let vis_wells: Vec<usize> = self
                    .viz_tabs
                    .get(active_idx)
                    .map(|t| {
                        t.vis
                            .wells
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &on)| on.then_some(i))
                            .collect()
                    })
                    .unwrap_or_default();
                for w_idx in vis_wells {
                    self.apply_pinned_tracks_to_well(active_idx, w_idx);
                }
            }
            self.status_msg = format!(
                "Pinned '{display}' — checked wells in Log windows will auto-show it"
            );
        }
    }

    /// Pin the exact wells & curve names currently visible in `tab_idx` as your reusable layout.
    pub fn pin_current_log_tab(&mut self, tab_idx: usize) {
        let Some(tab) = self.viz_tabs.get(tab_idx).cloned() else {
            return;
        };
        if tab.kind != VizWindowKind::WellLogs {
            return;
        }
        let mut wells_pinned = Vec::new();
        let mut tracks_pinned: Vec<String> = Vec::new();
        let mut push_track = |k: String| {
            if !tracks_pinned.contains(&k) {
                tracks_pinned.push(k);
            }
        };

        for (w_idx, &w_on) in tab.vis.wells.iter().enumerate() {
            if !w_on || w_idx >= self.wells.len() {
                continue;
            }
            wells_pinned.push(w_idx);
            if tab.vis.is_tie_checked(w_idx) {
                push_track(TRACK_KEY_SEISMIC_TIE.to_string());
            }
            if tab.vis.is_synth_checked(w_idx) {
                push_track(TRACK_KEY_SYNTHETIC.to_string());
            }
            for (c_idx, curve) in self.wells[w_idx].logs.iter().enumerate() {
                if tab.vis.is_curve_checked(w_idx, c_idx) {
                    push_track(curve.name.to_ascii_uppercase());
                }
            }
        }
        self.pinned_log_wells = wells_pinned;
        self.pinned_log_tracks = tracks_pinned;
        self.status_msg = format!(
            "Pinned {} well(s) and {} track(s) as default for new Log selections",
            self.pinned_log_wells.len(),
            self.pinned_log_tracks.len()
        );
    }

    pub fn clear_log_pins(&mut self) {
        self.pinned_log_wells.clear();
        self.pinned_log_tracks.clear();
        self.status_msg = "Cleared all pinned wells & tracks — Log windows are 100% explicit".into();
    }

    /// Close visualization tab `idx` (`✕` button on tab).
    pub fn close_viz_tab(&mut self, idx: usize) {
        if idx >= self.viz_tabs.len() {
            return;
        }
        let closed = self.viz_tabs.remove(idx);
        self.tab_caches.remove(&closed.id);
        if self.viz_tabs.is_empty() {
            self.active_viz_tab = 0;
            self.secondary_viz_tab = None;
            self.tile_split_mode = false;
            self.status_msg = format!("Closed '{}' — click + New in the tab bar to open a window", closed.title);
            return;
        }

        if self.active_viz_tab >= self.viz_tabs.len() {
            self.active_viz_tab = self.viz_tabs.len() - 1;
        } else if idx < self.active_viz_tab {
            self.active_viz_tab = self.active_viz_tab.saturating_sub(1);
        }

        if let Some(sec) = self.secondary_viz_tab {
            if sec == idx {
                self.secondary_viz_tab = None;
            } else if sec > idx {
                self.secondary_viz_tab = Some(sec - 1);
            }
        }
        if self.secondary_viz_tab == Some(self.active_viz_tab) {
            self.secondary_viz_tab = None;
        }
        for slot in [&mut self.split_left_tab, &mut self.split_right_tab] {
            if let Some(s) = *slot {
                if s == idx {
                    *slot = None;
                } else if s > idx {
                    *slot = Some(s - 1);
                }
            }
        }
        if self.viz_tabs.len() < 2 {
            self.tile_split_mode = false;
        }

        self.apply_tab_to_runtime(self.active_viz_tab);
        self.dirty_section_2d = true;
        self.mark_frame_dirty();
        self.status_msg = format!("Closed '{}'", closed.title);
    }

    /// Pick the companion tab index for 2-Up tiled mode (different from `active_viz_tab`).
    pub fn companion_viz_tab_index(&self) -> Option<usize> {
        if self.viz_tabs.len() < 2 {
            return None;
        }
        if let Some(sec) = self.secondary_viz_tab
            && sec < self.viz_tabs.len()
            && sec != self.active_viz_tab
        {
            return Some(sec);
        }
        (0..self.viz_tabs.len()).find(|&i| i != self.active_viz_tab)
    }

    /// Render the closable visualization tab bar (`[Tab ✕]` + `+ New` + `Tile 2-Up`).
    pub fn render_viz_tab_bar(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut tabs_row = div()
            .id("viz-tabs-scroll")
            .flex()
            .items_center()
            .gap(px(3.))
            .flex_1()
            .overflow_x_scroll();

        for (idx, tab) in self.viz_tabs.iter().enumerate() {
            let active = idx == self.active_viz_tab;
            let tiled_companion = self.tile_split_mode
                && self.companion_viz_tab_index() == Some(idx);
            let accent = tab.kind.accent();
            let title = tab.title.clone();
            let ic = tab.kind.icon();

            tabs_row = tabs_row.child(
                div()
                    .id(("viz-tab", tab.id as usize))
                    .h(px(28.))
                    .pl(px(9.))
                    .pr(px(5.))
                    .rounded_t(px(6.))
                    .bg(if active {
                        c(0x141b27)
                    } else if tiled_companion {
                        c(0x101621)
                    } else {
                        c(0x0c1018)
                    })
                    .hover(move |s| {
                        if active {
                            s.bg(c(0x141b27))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .border_t_2()
                    .border_color(if active {
                        c(accent)
                    } else if tiled_companion {
                        c(BORDER_STRONG)
                    } else {
                        rgba(0x00000000)
                    })
                    .border_l_1()
                    .border_r_1()
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(idx);
                            cx.notify();
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Middle,
                        cx.listener(move |this, _, _, cx| {
                            this.close_viz_tab(idx);
                            cx.notify();
                        }),
                    )
                    .child(icon(ic, 12.5, if active { accent } else { TEXT_MUTED }))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(if active {
                                gpui::FontWeight::MEDIUM
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if active {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .child(title),
                    )
                    .child(
                        div()
                            .id(("viz-tab-x", tab.id as usize))
                            .w(px(16.))
                            .h(px(16.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(rgba(0xef444444)))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.close_viz_tab(idx);
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            );
        }

        // Single clean "+" button that opens the intentional New Window Popover Menu
        let add_bar = div()
            .flex()
            .items_center()
            .pl(px(4.))
            .child(
                div()
                    .id("tab-add-menu-btn")
                    .h(px(24.))
                    .px(px(8.))
                    .rounded(px(5.))
                    .bg(if self.new_window_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(move |s| {
                        if self.new_window_menu_open {
                            s.bg(c(ACCENT_BLUE))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .border_1()
                    .border_color(if self.new_window_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(10.5))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(if self.new_window_menu_open {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = !this.new_window_menu_open;
                            cx.notify();
                        }),
                    )
                    .child(icon(
                        Icon::Plus,
                        11.0,
                        if self.new_window_menu_open {
                            0xffffff
                        } else {
                            TEXT_SECONDARY
                        },
                    ))
                    .child("New"),
            );

        // Tile 2-Up / Single switcher
        let can_tile = self.viz_tabs.len() >= 2;
        let tile_toggle = div()
            .id("tab-tile-2up")
            .h(px(24.))
            .px(px(8.))
            .rounded(px(5.))
            .bg(if self.tile_split_mode {
                c(ACCENT_BLUE)
            } else {
                c(BG_CONTROL)
            })
            .hover(move |s| {
                if self.tile_split_mode {
                    s.bg(c(ACCENT_BLUE))
                } else {
                    s.bg(c(BG_HOVER))
                }
            })
            .border_1()
            .border_color(if self.tile_split_mode {
                c(ACCENT_BLUE)
            } else {
                c(BORDER_SUBTLE)
            })
            .cursor_pointer()
            .flex()
            .items_center()
            .gap(px(4.))
            .text_size(px(10.5))
            .text_color(if self.tile_split_mode {
                rgb(0xffffff)
            } else if can_tile {
                c(TEXT_SECONDARY)
            } else {
                c(TEXT_MUTED)
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    if this.viz_tabs.len() < 2 {
                        // Open a complementary companion tab so we never duplicate an identical pane!
                        let cur_kind = this.active_viz_kind();
                        if cur_kind == Some(VizWindowKind::Section2D) {
                            this.add_3d_tab();
                        } else {
                            this.add_2d_tab(SliceAxis::Inline);
                        }
                        this.tile_split_mode = true;
                        this.split_left_tab = Some(0);
                        this.split_right_tab = Some(1);
                    } else {
                        this.tile_split_mode = !this.tile_split_mode;
                        if this.tile_split_mode {
                            let (l, r) = this.resolved_split_slots();
                            this.split_left_tab = Some(l);
                            this.split_right_tab = Some(r);
                        }
                    }
                    this.dirty_section_2d = true;
                    this.mark_frame_dirty();
                    cx.notify();
                }),
            )
            .child(icon(
                Icon::SplitView,
                12.0,
                if self.tile_split_mode {
                    0xffffff
                } else {
                    TEXT_SECONDARY
                },
            ))
            .child(if self.tile_split_mode {
                "Tiled (2-Up)"
            } else {
                "Tile 2-Up"
            });

        div()
            .w_full()
            .h(px(34.))
            .px(px(8.))
            .pt(px(4.))
            .bg(c(0x0b0e14))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child(tabs_row)
                    .child(add_bar),
            )
            .child({
                let mut right_btns = div().flex().items_center().gap(px(4.));
                if self.tile_split_mode && self.viz_tabs.len() >= 2 {
                    right_btns = right_btns.child(
                        div()
                            .id("tab-swap-2up")
                            .h(px(24.))
                            .px(px(7.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.swap_split_panes();
                                    cx.notify();
                                }),
                            )
                            .child("⇄ Swap"),
                    );
                }
                right_btns.child(tile_toggle)
            })
            .into_any_element()
    }

    /// Render the active visualization stage (Single tab, 2-Up Tiled windows, or Empty Launcher).
    pub fn render_viz_stage(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.viz_tabs.is_empty() {
            return div()
                .flex_1()
                .w_full()
                .bg(c(0x0a0d13))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .p(px(24.))
                        .rounded(px(12.))
                        .bg(c(BG_CARD))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(12.))
                        .child(icon(Icon::Cube3D, 28.0, ACCENT_ZSLICE))
                        .child(
                            div()
                                .text_size(px(14.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child("No Visualization Windows Open"),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_MUTED))
                                .child("Open a 3D, 2D Section, or Well Log window, then check objects in the Object Tree."),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.))
                                .child(icon_action_button(
                                    "empty-add-3d",
                                    Icon::Cube3D,
                                    0xffffff,
                                    "New 3D Window",
                                    true,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_3d_tab();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-2d",
                                    Icon::Section2D,
                                    ACCENT_INLINE,
                                    "New 2D Section",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_2d_tab(SliceAxis::Inline);
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-surface",
                                    Icon::Horizon,
                                    ACCENT_HORIZON,
                                    "2D Surface Viewer",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_surface_map_tab(None);
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-map",
                                    Icon::Map2D,
                                    ACCENT_HORIZON,
                                    "New 2D Map",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_map_tab();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-log",
                                    Icon::LogTracks,
                                    ACCENT_WELL,
                                    "Well Logs",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_log_tab();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-wheeler",
                                    Icon::Layers,
                                    0x34d399,
                                    "Wheeler",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_wheeler_tab();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "empty-add-xplot",
                                    Icon::Gauge,
                                    0xf472b6,
                                    "Crossplot",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.add_crossplot_tab();
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .into_any_element();
        }

        // Single-window mode
        if !self.tile_split_mode || self.viz_tabs.len() < 2 {
            let active_idx = self.active_viz_tab;
            let content = self.render_single_viz_pane(active_idx, window, cx);
            return div()
                .flex_1()
                .w_full()
                .flex()
                .overflow_hidden()
                .child(content)
                .into_any_element();
        }

        // 2-Up Tiled mode: stable Left/Right slots + draggable center sash!
        let active_idx = self.active_viz_tab;
        let (left_idx, right_idx) = self.resolved_split_slots();
        if left_idx == right_idx || left_idx >= self.viz_tabs.len() || right_idx >= self.viz_tabs.len() {
            let content = self.render_single_viz_pane(active_idx, window, cx);
            return div()
                .flex_1()
                .w_full()
                .flex()
                .overflow_hidden()
                .child(content)
                .into_any_element();
        }

        let both_3d = self.viz_tabs[left_idx].kind == VizWindowKind::Scene3D
            && self.viz_tabs[right_idx].kind == VizWindowKind::Scene3D;
        let left_tile = self.render_tiled_pane(left_idx, left_idx == active_idx, both_3d, window, cx);
        let right_tile = self.render_tiled_pane(right_idx, right_idx == active_idx, both_3d, window, cx);

        let stage_w_cell = self.stage_width_px.clone();
        let split_resizing = self.active_resize == Some(PaneResizeHandle::Split2Up);
        let sash = div()
            .id("split-2up-sash")
            .w(px(5.))
            .h_full()
            .flex_shrink_0()
            .cursor_col_resize()
            .bg(if split_resizing { c(ACCENT_BLUE) } else { c(0x161d29) })
            .hover(|s| s.bg(c(ACCENT_BLUE)))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, ev: &gpui::MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    if ev.click_count >= 2 {
                        this.split_ratio = 0.5;
                        this.active_resize = None;
                        this.mark_frame_dirty();
                        cx.notify();
                        return;
                    }
                    this.active_resize = Some(PaneResizeHandle::Split2Up);
                    this.resize_start_px = f32::from(ev.position.x);
                    this.resize_start_val = this.split_ratio;
                    cx.notify();
                }),
            );

        div()
            .relative()
            .flex_1()
            .w_full()
            .flex()
            .flex_row()
            .bg(c(0x070a0f))
            .overflow_hidden()
            .child(
                div()
                    .w(relative(self.split_ratio))
                    .h_full()
                    .flex_shrink_0()
                    .flex()
                    .overflow_hidden()
                    .child(left_tile),
            )
            .child(sash)
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .overflow_hidden()
                    .child(right_tile),
            )
            .child(
                canvas(
                    move |bounds, _, _| {
                        let w = f32::from(bounds.size.width);
                        if w > 10.0 {
                            stage_w_cell.set(w);
                        }
                    },
                    |_, _, _, _| {},
                )
                .absolute()
                .top_0()
                .left_0()
                .right_0()
                .h(px(0.)),
            )
            .into_any_element()
    }

    fn render_tiled_pane(
        &mut self,
        tab_idx: usize,
        is_focused: bool,
        both_3d: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(tab) = self.viz_tabs.get(tab_idx).cloned() else {
            return div().flex_1().into_any_element();
        };
        let accent = tab.kind.accent();
        let body = self.render_single_viz_pane(tab_idx, window, cx);

        div()
            .id(("tile-pane", tab.id as usize))
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .border_1()
            .border_color(if is_focused {
                c(accent)
            } else {
                c(BORDER_SUBTLE)
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    if this.active_viz_tab != tab_idx {
                        this.focus_viz_tab(tab_idx);
                        cx.notify();
                    }
                }),
            )
            .child(
                // Compact tile focus header bar
                div()
                    .h(px(24.))
                    .px(px(8.))
                    .bg(if is_focused { c(0x162030) } else { c(BG_HEADER) })
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(icon(
                                tab.kind.icon(),
                                11.5,
                                if is_focused { accent } else { TEXT_MUTED },
                            ))
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(if is_focused {
                                        gpui::FontWeight::SEMIBOLD
                                    } else {
                                        gpui::FontWeight::NORMAL
                                    })
                                    .text_color(if is_focused {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .child(tab.title.clone()),
                            )
                            .child(if is_focused {
                                div()
                                    .px(px(5.))
                                    .rounded(px(4.))
                                    .bg(c(accent))
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0b0e14))
                                    .child("TREE TARGET")
                            } else if both_3d && tab.kind == VizWindowKind::Scene3D {
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("(click to focus camera)")
                            } else {
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("(click to bind tree)")
                            }),
                    )
                    .child(
                        div()
                            .id(("tile-x", tab.id as usize))
                            .px(px(4.))
                            .rounded(px(3.))
                            .hover(|s| s.bg(rgba(0xef444444)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.close_viz_tab(tab_idx);
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            .child(div().flex_1().w_full().flex().overflow_hidden().child(body))
            .into_any_element()
    }

    fn render_single_viz_pane(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some(kind) = self.viz_tabs.get(tab_idx).map(|t| t.kind) else {
            return div().flex_1().into_any_element();
        };
        match kind {
            VizWindowKind::Scene3D => self.render_viewport_3d(tab_idx, window, cx),
            VizWindowKind::Section2D | VizWindowKind::Map2D => {
                self.render_view_2d(tab_idx, window, cx)
            }
            VizWindowKind::WellLogs => self.render_log_view(tab_idx, cx),
            VizWindowKind::Wheeler => self.render_wheeler_view(tab_idx, window, cx),
            VizWindowKind::Crossplot => self.render_crossplot_view(tab_idx, cx),
        }
    }

    /// Clean floating New Window launcher popover triggered by the single `+ New` tab-bar button.
    pub fn render_new_window_popover(&self, cx: &mut Context<Self>) -> AnyElement {
        let item = |id: &'static str,
                    ic: Icon,
                    accent: u32,
                    title: &'static str,
                    subtitle: &'static str,
                    on_click: Box<dyn Fn(&gpui::MouseDownEvent, &mut Window, &mut gpui::App)>| {
            div()
                .id(id)
                .px(px(10.))
                .py(px(7.))
                .rounded(px(7.))
                .bg(rgba(0x00000000))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .flex()
                .items_center()
                .gap(px(10.))
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
                .child(
                    div()
                        .w(px(28.))
                        .h(px(28.))
                        .rounded(px(6.))
                        .bg(c(0x111827))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(icon(ic, 14.0, accent)),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        )
                        .child(
                            div()
                                .text_size(px(10.))
                                .text_color(c(TEXT_MUTED))
                                .child(subtitle),
                        ),
                )
        };

        div()
            .id("new-win-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x00000055))
            .flex()
            .items_start()
            .justify_center()
            .pt(px(80.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.new_window_menu_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("new-win-card")
                    .w(px(340.))
                    .p(px(10.))
                    .rounded(px(10.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .px(px(8.))
                            .py(px(4.))
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("NEW VISUALIZATION WINDOW"),
                    )
                    .child(item(
                        "nw-3d",
                        Icon::Cube3D,
                        ACCENT_ZSLICE,
                        "3D Scene",
                        VizWindowKind::Scene3D.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_3d_tab();
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-2d",
                        Icon::Section2D,
                        ACCENT_INLINE,
                        "2D Seismic Section",
                        VizWindowKind::Section2D.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_2d_tab(SliceAxis::Inline);
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-surface-map",
                        Icon::Horizon,
                        ACCENT_HORIZON,
                        "2D Surface Viewer",
                        "Shaded-Relief Structure · Contours · Dip · Azimuth · Curvature · Faults",
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_surface_map_tab(None);
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-map",
                        Icon::Map2D,
                        ACCENT_HORIZON,
                        "2D Map / Geomorphology",
                        VizWindowKind::Map2D.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_map_tab();
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-log",
                        Icon::LogTracks,
                        ACCENT_WELL,
                        "Well Logs",
                        VizWindowKind::WellLogs.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_log_tab();
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-wheeler",
                        Icon::Layers,
                        0x34d399,
                        "Wheeler Chronostrat",
                        VizWindowKind::Wheeler.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_wheeler_tab();
                            cx.notify();
                        })),
                    ))
                    .child(item(
                        "nw-xplot",
                        Icon::Gauge,
                        0xf472b6,
                        "Rock-Physics Crossplot",
                        VizWindowKind::Crossplot.supported_summary(),
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.new_window_menu_open = false;
                            this.add_crossplot_tab();
                            cx.notify();
                        })),
                    )),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_window_visibility_stays_independent_across_tabs() {
        let curve_counts = [5, 5, 4, 4];
        let vis_3d = WindowVisibility::new(2, 1, 1, &curve_counts);
        let mut vis_2d = WindowVisibility::new(2, 1, 1, &curve_counts);
        vis_2d.horizons[0] = false;
        vis_2d.horizons[1] = true;
        vis_2d.wells[2] = false;

        // Explicit log visibility starts with ZERO wells or curves checked (no presets!)
        let mut vis_log = WindowVisibility::new_explicit_logs(2, 1, 1, &curve_counts);
        assert!(vis_log.wells.iter().all(|&v| !v));
        assert!(vis_log.well_seismic_tie.iter().all(|&v| !v));
        assert!(vis_log.well_synthetic.iter().all(|&v| !v));
        assert!(!vis_log.is_curve_checked(0, 0));

        // Explicitly select 2 wells with distinct curves per well
        vis_log.wells[0] = true;
        vis_log.wells[2] = true;
        vis_log.well_log_curves[0][0] = true;
        vis_log.well_log_curves[2][1] = true;
        vis_log.well_seismic_tie[0] = true;

        let tab_3d = VizWindow::new_3d(1, 1, vis_3d);
        let tab_2d = VizWindow::new_2d(2, 1, SliceAxis::Crossline, vis_2d);
        let tab_log = VizWindow::new_logs(3, 1, "Logs · 2 wells", vis_log);

        assert_eq!(tab_3d.kind, VizWindowKind::Scene3D);
        assert_eq!(tab_3d.title, "3D Window 1");
        assert_eq!(tab_2d.kind, VizWindowKind::Section2D);
        assert_eq!(tab_2d.title, "2D Crossline #1");
        assert_eq!(tab_2d.section_axis, SliceAxis::Crossline);
        assert_eq!(tab_log.kind, VizWindowKind::WellLogs);
        assert_eq!(tab_log.title, "Logs · 2 wells");

        // Each tab keeps its own independent Object Tree checkbox state
        assert!(tab_3d.vis.horizons[0]);
        assert!(!tab_2d.vis.horizons[0]);
        assert!(tab_2d.vis.horizons[1]);
        assert!(tab_3d.vis.wells[2]);
        assert!(!tab_2d.vis.wells[2]);
        assert!(tab_log.vis.wells[0]);
        assert!(!tab_log.vis.wells[1]);
        assert!(tab_log.vis.wells[2]);
        assert!(tab_log.vis.is_curve_checked(0, 0));
        assert!(!tab_log.vis.is_curve_checked(0, 1));
        assert!(tab_log.vis.is_curve_checked(2, 1));
        assert!(tab_log.vis.is_tie_checked(0));
        assert!(!tab_log.vis.is_tie_checked(2));
    }

    #[test]
    fn empty_3d_launch_visibility_starts_with_nothing_checked() {
        let vis = WindowVisibility::new_empty_3d(2, 1, 1, &[4, 4]);
        assert!(!vis.show_inline);
        assert!(!vis.show_crossline);
        assert!(!vis.show_zslice);
        assert!(!vis.show_cloud);
        assert!(vis.horizons.iter().all(|&v| !v));
        assert!(vis.faults.iter().all(|&v| !v));
        assert!(vis.point_sets.iter().all(|&v| !v));
        assert!(vis.wells.iter().all(|&v| !v));
        assert!(vis.geobodies.iter().all(|&v| !v));
        assert!(vis.extra_slices.is_empty());
    }

    #[test]
    fn surface_viewer_only_supports_gridded_surfaces_and_starts_without_default_surface() {
        let vis = WindowVisibility::new_empty_3d(3, 2, 1, &[4]);
        let tab = VizWindow::new_surface_map(7, 1, None, None, vis);
        assert!(tab.is_surface_viewer());
        assert!(tab.surface_only);
        assert_eq!(tab.map_horizon_idx, None);
        assert!(!tab.map_show_closures);
        assert!(tab.vis.horizons.iter().all(|&v| !v));
        assert!(tab.vis.faults.iter().all(|&v| !v));
        assert!(tab.vis.geobodies.iter().all(|&v| !v));
        assert!(!tab.vis.show_zslice);

        assert_eq!(
            tab.supports_object(TreeObjectKind::HorizonSurface),
            DisplaySupport::MultiToggle
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::FaultSurface),
            DisplaySupport::Unsupported
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::Geobody),
            DisplaySupport::Unsupported
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::WellTrajectory),
            DisplaySupport::Unsupported
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::PointSet),
            DisplaySupport::Unsupported
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::Polygon),
            DisplaySupport::Unsupported
        );
        assert_eq!(
            tab.supports_object(TreeObjectKind::SeismicZSlice),
            DisplaySupport::Unsupported
        );
    }

    #[test]
    fn window_visibility_sync_lengths_preserves_existing_checks_and_respects_explicit_logs() {
        let mut spatial_vis = WindowVisibility::new(2, 1, 1, &[4, 4]);
        spatial_vis.horizons[0] = false;
        spatial_vis.horizons[1] = true;
        spatial_vis.wells[0] = false;

        // Spatial window defaults newly imported well to ON
        spatial_vis.sync_lengths(3, 2, 2, &[4, 4, 6], true);
        assert_eq!(spatial_vis.horizons, vec![false, true, true]);
        assert_eq!(spatial_vis.faults, vec![true, true]);
        assert_eq!(spatial_vis.point_sets, vec![true, true]);
        assert_eq!(spatial_vis.wells, vec![false, true, true]);
        assert_eq!(spatial_vis.well_log_curves[2].len(), 6);

        // Explicit Log window keeps newly imported wells and curves OFF unless checked or pinned
        let mut log_vis = WindowVisibility::new_explicit_logs(2, 1, 1, &[4, 4]);
        log_vis.wells[0] = true;
        log_vis.well_log_curves[0][0] = true;
        log_vis.sync_lengths(3, 2, 2, &[4, 4, 6], false);
        assert_eq!(log_vis.wells, vec![true, false, false]);
        assert!(log_vis.is_curve_checked(0, 0));
        assert!(!log_vis.is_curve_checked(2, 0));
    }

    #[test]
    fn each_window_kind_enforces_domain_object_compatibility_matrix() {
        use DisplaySupport::*;
        use TreeObjectKind::*;
        use VizWindowKind::*;

        // Well Log Window CANNOT display seismic volumes, slices, horizons, faults, or point sets!
        for unsupported in [
            SeismicInline,
            SeismicCrossline,
            SeismicZSlice,
            SeismicVolumeCloud,
            HorizonSurface,
            FaultSurface,
            PointSet,
        ] {
            assert_eq!(WellLogs.supports(unsupported), Unsupported);
            assert!(!WellLogs.can_display(unsupported));
        }
        // Multi-well selection + explicit curves + seismic tie/synthetic
        assert_eq!(WellLogs.supports(WellTrajectory), MultiToggle);
        assert_eq!(WellLogs.supports(WellLogCurve), MultiToggle);
        assert_eq!(WellLogs.supports(SeismicWellTie), MultiToggle);

        // 3D Window supports all spatial objects, NOT 1D log curves or seismic well-tie track
        for supported_3d in [
            SeismicInline,
            SeismicCrossline,
            SeismicZSlice,
            SeismicVolumeCloud,
            HorizonSurface,
            FaultSurface,
            PointSet,
            WellTrajectory,
        ] {
            assert_eq!(Scene3D.supports(supported_3d), MultiToggle);
        }
        assert_eq!(Scene3D.supports(WellLogCurve), Unsupported);
        assert_eq!(Scene3D.supports(SeismicWellTie), Unsupported);

        // 2D Seismic Section supports Inline/Crossline/Time-Z Slice (exclusive) + projected overlays, NOT 3D Cloud
        assert_eq!(Section2D.supports(SeismicInline), ExclusiveSelect);
        assert_eq!(Section2D.supports(SeismicCrossline), ExclusiveSelect);
        assert_eq!(Section2D.supports(SeismicZSlice), ExclusiveSelect);
        assert_eq!(Section2D.supports(HorizonSurface), MultiToggle);
        assert_eq!(Section2D.supports(SeismicVolumeCloud), Unsupported);
        assert_eq!(Section2D.supports(WellLogCurve), Unsupported);

        // 2D Map supports Z-Slice + horizon contours + faults + points + wells, NOT vertical slices or 3D Cloud
        assert_eq!(Map2D.supports(SeismicZSlice), MultiToggle);
        assert_eq!(Map2D.supports(HorizonSurface), MultiToggle);
        assert_eq!(Map2D.supports(WellTrajectory), MultiToggle);
        assert_eq!(Map2D.supports(SeismicInline), Unsupported);
        assert_eq!(Map2D.supports(SeismicCrossline), Unsupported);
        assert_eq!(Map2D.supports(SeismicVolumeCloud), Unsupported);
        assert_eq!(Map2D.supports(WellLogCurve), Unsupported);

        // Wheeler Chronostratigraphic Window supports vertical IL/XL + horizons + wells, NOT Z-Slice or Log Curves
        assert_eq!(Wheeler.supports(SeismicInline), ExclusiveSelect);
        assert_eq!(Wheeler.supports(SeismicCrossline), ExclusiveSelect);
        assert_eq!(Wheeler.supports(HorizonSurface), MultiToggle);
        assert_eq!(Wheeler.supports(WellTrajectory), MultiToggle);
        assert_eq!(Wheeler.supports(SeismicZSlice), Unsupported);
        assert_eq!(Wheeler.supports(WellLogCurve), Unsupported);

        // Crossplot Window supports Wells, Log Curves, Horizons & Geobodies, NOT seismic slices
        assert_eq!(Crossplot.supports(WellTrajectory), MultiToggle);
        assert_eq!(Crossplot.supports(WellLogCurve), MultiToggle);
        assert_eq!(Crossplot.supports(HorizonSurface), MultiToggle);
        assert_eq!(Crossplot.supports(Geobody), MultiToggle);
        assert_eq!(Crossplot.supports(SeismicInline), Unsupported);
        assert_eq!(Crossplot.supports(SeismicZSlice), Unsupported);

        // Every object's preferred_window() MUST be able to display that object!
        for obj in [
            SeismicInline,
            SeismicCrossline,
            SeismicZSlice,
            SeismicVolumeCloud,
            HorizonSurface,
            FaultSurface,
            PointSet,
            WellTrajectory,
            WellLogCurve,
            SeismicWellTie,
            Geobody,
        ] {
            assert!(
                obj.preferred_window().can_display(obj),
                "preferred window for {obj:?} must support displaying it"
            );
        }
    }
}
