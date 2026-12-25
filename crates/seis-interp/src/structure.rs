use std::collections::{HashSet, VecDeque};

use seis_core::{SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::geobody::Geobody3D;
use crate::hypothesis::{EvidenceItem, FindingStatus, GeologicalHypothesis};
use crate::polygon::Polygon3D;

/// Review / confirmation lifecycle for a first-class [`GeologicalStructure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StructureStatus {
    /// Proposed by an autonomous scan or AI agent; awaiting human confirmation.
    Proposed,
    /// Confirmed by a geoscientist (accepted proposal or manually interpreted).
    #[default]
    Confirmed,
    /// Archived / rejected finding kept for auditability.
    Archived,
}

impl StructureStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Proposed => "PROPOSED",
            Self::Confirmed => "CONFIRMED",
            Self::Archived => "ARCHIVED",
        }
    }

    pub fn accent_hex(self) -> u32 {
        match self {
            Self::Proposed => 0xf59e0b,
            Self::Confirmed => 0x34d399,
            Self::Archived => 0x64748b,
        }
    }

    pub fn from_finding(status: FindingStatus) -> Self {
        match status {
            FindingStatus::Proposed => Self::Proposed,
            FindingStatus::Accepted => Self::Confirmed,
            FindingStatus::Rejected => Self::Archived,
        }
    }
}

/// Reference linking a [`GeologicalStructure`] to one of SeisTect's geometric primitives
/// (allowing a single structure—such as a salt diapir or gas prospect—to combine
/// surfaces, fault planes, 3D bodies, 2D/3D polygons, points, and bounding ROIs on one canvas).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", content = "ref")]
pub enum GeometryRef {
    Horizon(String),
    Fault(String),
    Geobody(String),
    Polygon(String),
    PointSet(String),
    RoiBox {
        min: [usize; 3],
        max: [usize; 3],
    },
}

/// Return a crisp default RGBA color for common geological structure kinds,
/// with deterministic fallback colors for any custom user/agent-defined structure tag.
pub fn default_color_for_structure_kind(kind: &str) -> [f32; 4] {
    let hex = structure_kind_accent_hex(kind);
    let r = ((hex >> 16) & 0xff) as f32 / 255.0;
    let g = ((hex >> 8) & 0xff) as f32 / 255.0;
    let b = (hex & 0xff) as f32 / 255.0;
    [r, g, b, 0.90]
}

/// Canonical accent hex color for a geological structure category (open string taxonomy).
pub fn structure_kind_accent_hex(kind: &str) -> u32 {
    let k = kind.trim().to_ascii_lowercase();
    if k.contains("fault") || k.contains("thrust") || k.contains("fracture") {
        0xf43f5e // rose red
    } else if k.contains("salt") || k.contains("diapir") || k.contains("evaporite") {
        0xd946ef // vivid fuchsia/magenta
    } else if k.contains("gas")
        || k.contains("bright")
        || k.contains("chimney")
        || k.contains("flat")
        || k.contains("dhi")
        || k.contains("hydrocarbon")
    {
        0xfbbf24 // bright amber/gold
    } else if k.contains("horizon") || k.contains("unconform") || k.contains("surface") {
        0x34d399 // emerald green
    } else if k.contains("channel") || k.contains("fan") || k.contains("turbidite") {
        0x38bdf8 // sky cyan
    } else if k.contains("reef") || k.contains("carbonate") || k.contains("karst") {
        0xa78bfa // violet
    } else if k.contains("closure") || k.contains("anticline") || k.contains("trap") {
        0xfb923c // warm orange
    } else if k.contains("mtc") || k.contains("slump") || k.contains("mass") {
        0x94a3b8 // slate
    } else if k.contains("sill") || k.contains("igneous") || k.contains("volcan") {
        0xf87171 // coral
    } else {
        // Deterministic pleasant palette for any custom geological tag
        const PALETTE: [u32; 6] = [0x2dd4bf, 0x60a5fa, 0xc084fc, 0xf472b6, 0xa3e635, 0xfacc15];
        let hash = k
            .bytes()
            .fold(0usize, |acc, b| acc.wrapping_mul(31).wrapping_add(b as usize));
        PALETTE[hash % PALETTE.len()]
    }
}

/// Normalize display category key so `"salt diapir"` and `"Salt Diapir"` group cleanly.
pub fn canonical_kind_label(kind: &str) -> String {
    let trimmed = kind.trim();
    if trimmed.is_empty() {
        return "Structure".to_string();
    }
    trimmed
        .split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let mut out = first.to_uppercase().to_string();
                    out.push_str(chars.as_str());
                    out
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// 3D surface display style for a [`GeologicalStructure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StructureRenderMode {
    /// Full smooth shaded opaque surface.
    #[default]
    Solid,
    /// Semi-transparent glass mode so horizons/faults inside or behind a body stay clearly visible.
    Glass,
    /// Clean wireframe mesh edges for structural skeletal comparison.
    Wireframe,
}

impl StructureRenderMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Solid => "Solid",
            Self::Glass => "Glass",
            Self::Wireframe => "Wire",
        }
    }

    pub fn cycle_next(self) -> Self {
        match self {
            Self::Solid => Self::Glass,
            Self::Glass => Self::Wireframe,
            Self::Wireframe => Self::Solid,
        }
    }
}

fn default_one() -> f32 {
    1.0
}

/// First-class Geological Structure unifying surfaces, faults, 3D bodies, polygons,
/// point picks, seismic-only quantitative evidence, and geological conclusions on one canvas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeologicalStructure {
    pub id: usize,
    pub name: String,
    /// Open geological category tag (e.g. `"Fault"`, `"Salt Diapir"`, `"Gas Show"`,
    /// `"Horizon"`, `"Channel"`, `"Closure"`, `"Gas Chimney"`, or any custom user/agent label).
    pub kind: String,
    pub color: [f32; 4],
    pub status: StructureStatus,
    pub visible: bool,
    /// Per-structure opacity multiplier `[0.1, 1.0]` applied to linked geometries.
    #[serde(default = "default_one")]
    pub opacity: f32,
    /// Per-structure 3D surface style (`Solid`, `Glass`, `Wireframe`).
    #[serde(default)]
    pub render_mode: StructureRenderMode,
    /// Calibrated confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Concise seismic observation (e.g. `"Low-coherence chaotic core with flanking dip pull-up"`).
    pub summary: String,
    /// Geological conclusion / play implication (e.g. `"Pierces Top Chalk and traps flanking gas"`).
    #[serde(default)]
    pub conclusion: String,
    pub roi_min: [usize; 3],
    pub roi_max: [usize; 3],
    /// Centroid `[il, xl, z]` for instant 1-click camera/slice spotlighting.
    pub focus_grid: [usize; 3],
    #[serde(default)]
    pub members: Vec<GeometryRef>,
    #[serde(default)]
    pub evidence: Vec<EvidenceItem>,
    #[serde(default)]
    pub related_structures: Vec<String>,
    #[serde(default)]
    pub provenance: String,
}

impl GeologicalStructure {
    pub fn new(
        id: usize,
        name: impl Into<String>,
        kind: impl Into<String>,
        focus_grid: [usize; 3],
    ) -> Self {
        let kind_clean = canonical_kind_label(&kind.into());
        let color = default_color_for_structure_kind(&kind_clean);
        Self {
            id,
            name: name.into(),
            kind: kind_clean,
            color,
            status: StructureStatus::Confirmed,
            visible: true,
            opacity: 1.0,
            render_mode: StructureRenderMode::Solid,
            confidence: 0.75,
            summary: String::new(),
            conclusion: String::new(),
            roi_min: focus_grid,
            roi_max: focus_grid,
            focus_grid,
            members: Vec::new(),
            evidence: Vec::new(),
            related_structures: Vec::new(),
            provenance: "Manual / Seismic".to_string(),
        }
    }

    /// Convert a legacy [`GeologicalHypothesis`] into a first-class [`GeologicalStructure`].
    pub fn from_hypothesis(h: &GeologicalHypothesis) -> Self {
        let kind = canonical_kind_label(&h.classification);
        let mut members = Vec::new();
        for obj in &h.linked_objects {
            if obj.starts_with("Geobody") {
                members.push(GeometryRef::Geobody(obj.clone()));
            }
        }
        members.push(GeometryRef::RoiBox {
            min: h.roi_min,
            max: h.roi_max,
        });
        Self {
            id: h.id,
            name: h.title.clone(),
            kind: kind.clone(),
            color: default_color_for_structure_kind(&kind),
            status: StructureStatus::from_finding(h.status),
            visible: h.status != FindingStatus::Rejected,
            opacity: 1.0,
            render_mode: StructureRenderMode::Solid,
            confidence: h.confidence,
            summary: h.claim.clone(),
            conclusion: String::new(),
            roi_min: h.roi_min,
            roi_max: h.roi_max,
            focus_grid: h.focus_grid,
            members,
            evidence: h.evidence.clone(),
            related_structures: Vec::new(),
            provenance: h.provenance.clone(),
        }
    }

    pub fn color_hex(&self) -> u32 {
        let r = (self.color[0].clamp(0.0, 1.0) * 255.0).round() as u32;
        let g = (self.color[1].clamp(0.0, 1.0) * 255.0).round() as u32;
        let b = (self.color[2].clamp(0.0, 1.0) * 255.0).round() as u32;
        (r << 16) | (g << 8) | b
    }

    pub fn attach_member(&mut self, member: GeometryRef) {
        if !self.members.contains(&member) {
            self.members.push(member);
        }
    }

    pub fn matches_kind(&self, query: &str) -> bool {
        let q = query.trim().to_ascii_lowercase();
        !q.is_empty()
            && (self.kind.to_ascii_lowercase() == q
                || self.kind.to_ascii_lowercase().contains(&q))
    }
}

/// Single navigable evidence beat inside a [`StoryChapter`].
///
/// Clicking a beat in SeisTect jumps the 3D/2D canvas to `focus_grid` / `slice_axis`, spotlights
/// `linked_structure_names`, and displays quantitative oracle evidence + alternative hypotheses.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoryBeat {
    pub id: String,
    pub title: String,
    pub claim: String,
    #[serde(default)]
    pub confidence: f32,
    #[serde(default)]
    pub oracle_verified: bool,
    #[serde(default)]
    pub focus_grid: [usize; 3],
    #[serde(default)]
    pub slice_axis: Option<String>,
    #[serde(default)]
    pub linked_structure_names: Vec<String>,
    #[serde(default)]
    pub evidence: Vec<EvidenceItem>,
    #[serde(default)]
    pub probe_image_path: Option<String>,
    #[serde(default)]
    pub alternative_hypotheses: Vec<String>,
}

/// Logical chapter inside a [`GeologicalStory`] (e.g. Data Audit, Structural Framework,
/// Chronostratigraphy, Traps & Fluids, Uncertainties).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StoryChapter {
    pub id: String,
    pub heading: String,
    /// e.g. `"data_audit"`, `"structure"`, `"stratigraphy"`, `"traps_fluids"`, `"uncertainties"`.
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub narrative: String,
    #[serde(default)]
    pub beats: Vec<StoryBeat>,
}

/// First-class, evidence-grounded, interactive geological narrative for a seismic survey.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeologicalStory {
    pub title: String,
    #[serde(default)]
    pub executive_summary: String,
    #[serde(default)]
    pub data_quality_caveats: Vec<String>,
    #[serde(default)]
    pub chapters: Vec<StoryChapter>,
    #[serde(default)]
    pub framework_oracle_score: Option<f32>,
    #[serde(default)]
    pub framework_oracle_passed: Option<bool>,
    #[serde(default)]
    pub updated_by: String,
}

impl GeologicalStory {
    pub fn total_beats(&self) -> usize {
        self.chapters.iter().map(|c| c.beats.len()).sum()
    }

    pub fn verified_beats(&self) -> usize {
        self.chapters
            .iter()
            .flat_map(|c| c.beats.iter())
            .filter(|b| b.oracle_verified)
            .count()
    }
}

/// Workspace-level seismic synthesis connecting interpreted structures into a geological conclusion.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeologicalSynthesis {
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub structural_style: String,
    #[serde(default)]
    pub fluid_and_dhi_notes: String,
    #[serde(default)]
    pub uncertainties: Vec<String>,
    #[serde(default)]
    pub recommended_next_steps: Vec<String>,
    #[serde(default)]
    pub updated_by: String,
    /// Structured, multi-chapter, evidence-linked geological story with navigable Story Beats.
    #[serde(default)]
    pub story: Option<GeologicalStory>,
}

/// Visual rendering emphasis for a geometry object under active canvas spotlighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HighlightVisual {
    Normal,
    /// Boosted spotlight with the owning structure's accent color.
    Highlighted([f32; 4]),
    /// Softly dimmed with an alpha scale (e.g. `0.18`) so spotlighted structures pop out cleanly.
    Dimmed(f32),
}

/// Canvas spotlight state synchronized across 3D, 2D Section, 2D Map, Layers Rail, and Agent Chat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighlightState {
    /// Pinned structure IDs spotlighted together (multi-select supported for storytelling).
    #[serde(default)]
    pub active_structure_ids: Vec<usize>,
    /// Transient hover spotlight (from hovering a chat pill, canvas label, or rail item).
    #[serde(skip)]
    pub hovered_structure_id: Option<usize>,
    /// Optional geological category filter spotlight (e.g. `"Salt Diapir"`, `"Fault"`, `"Gas Show"`).
    #[serde(default)]
    pub category_filter: Option<String>,
    /// Render crisp floating callout badges on the 3D & 2D canvas (spotlighted structures always
    /// display badges even when global labels are off).
    #[serde(default)]
    pub show_labels: bool,
    /// Opacity multiplier applied to non-spotlighted structures when spotlight is active.
    #[serde(default = "default_dim_opacity")]
    pub dim_opacity: f32,
}

fn default_dim_opacity() -> f32 {
    0.18
}

impl Default for HighlightState {
    fn default() -> Self {
        Self {
            active_structure_ids: Vec::new(),
            hovered_structure_id: None,
            category_filter: None,
            show_labels: false,
            dim_opacity: default_dim_opacity(),
        }
    }
}

impl HighlightState {
    pub fn is_spotlight_active(&self) -> bool {
        self.hovered_structure_id.is_some()
            || !self.active_structure_ids.is_empty()
            || self
                .category_filter
                .as_ref()
                .is_some_and(|c| !c.trim().is_empty())
    }

    pub fn clear(&mut self) {
        self.active_structure_ids.clear();
        self.hovered_structure_id = None;
        self.category_filter = None;
    }

    pub fn toggle_structure(&mut self, id: usize, multi: bool) {
        self.category_filter = None;
        if multi {
            if let Some(pos) = self.active_structure_ids.iter().position(|&x| x == id) {
                self.active_structure_ids.remove(pos);
            } else {
                self.active_structure_ids.push(id);
            }
        } else if self.active_structure_ids.len() == 1 && self.active_structure_ids[0] == id {
            self.active_structure_ids.clear();
        } else {
            self.active_structure_ids = vec![id];
        }
    }

    pub fn set_category(&mut self, category: Option<String>) {
        self.active_structure_ids.clear();
        self.category_filter = category.filter(|s| !s.trim().is_empty());
    }

    pub fn is_structure_highlighted(&self, s: &GeologicalStructure) -> bool {
        if let Some(hid) = self.hovered_structure_id {
            if s.id == hid {
                return true;
            }
        }
        if self.active_structure_ids.contains(&s.id) {
            return true;
        }
        if let Some(ref cat) = self.category_filter {
            if s.matches_kind(cat) {
                return true;
            }
        }
        false
    }

    /// Determine whether a primitive object (`Horizon`, `Fault`, `Geobody`, `Polygon`, `PointSet`)
    /// should render normally, spotlighted, or dimmed under the current [`HighlightState`].
    pub fn visual_for_member(
        &self,
        member: &GeometryRef,
        structures: &[GeologicalStructure],
    ) -> HighlightVisual {
        if !self.is_spotlight_active() {
            return HighlightVisual::Normal;
        }
        for s in structures {
            if s.visible && self.is_structure_highlighted(s) && s.members.contains(member) {
                return HighlightVisual::Highlighted(s.color);
            }
        }
        // Fallback: if category_filter targets a base kind directly ("horizon", "fault", "polygon")
        // allow standalone primitives of that kind to spotlight cleanly even if not yet wrapped.
        if let Some(ref cat) = self.category_filter {
            let q = cat.trim().to_ascii_lowercase();
            let direct_match = match member {
                GeometryRef::Horizon(_) => q.contains("horizon") || q.contains("surface"),
                GeometryRef::Fault(_) => q.contains("fault"),
                _ => false,
            };
            if direct_match {
                return HighlightVisual::Highlighted(default_color_for_structure_kind(cat));
            }
        }
        HighlightVisual::Dimmed(self.dim_opacity.clamp(0.06, 0.5))
    }
}

/// Thresholding mode for [`seismic_structure_scan`] enabling extraction of ANY seismic signature
/// (bright spots, polarity reversals, low-coherence salt diapirs/chimneys, high-chaos cores,
/// high-sweetness anomalies, dip-variance fault zones, or explicit value ranges).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum StructureScanMode {
    /// `|value| >= sigma * rms` (amplitude bright spots, tuning anomalies).
    BrightSpot { sigma: f32 },
    /// `value <= -sigma * rms` (negative/soft-sand gas bright spots).
    NegativeBrightSpot { sigma: f32 },
    /// `value >= sigma * rms` (positive/hard carbonate or top-salt peaks).
    PositiveBrightSpot { sigma: f32 },
    /// `value >= mean + sigma * std` (high Sweetness, Envelope, Chaos, DipVariance, Curvature).
    HighValue { sigma: f32 },
    /// `value <= mean - sigma * std` (low Structure Coherence -> salt diapirs, chimneys, faults, MTCs).
    LowValue { sigma: f32 },
    /// Explicit inclusive value range `min <= value <= max`.
    Range { min: f32, max: f32 },
}

impl Default for StructureScanMode {
    fn default() -> Self {
        Self::BrightSpot { sigma: 2.5 }
    }
}

/// Configuration for [`seismic_structure_scan`].
#[derive(Debug, Clone)]
pub struct StructureScanParams {
    /// Geological structure tag applied to extracted bodies (e.g. `"Salt Diapir"`, `"Gas Show"`,
    /// `"Gas Chimney"`, `"Channel"`, `"Fault Zone"`, or any custom geological label).
    pub structure_kind: String,
    /// Optional name prefix (defaults to `structure_kind`).
    pub name_prefix: Option<String>,
    pub mode: StructureScanMode,
    pub min_voxels: usize,
    pub max_bodies: usize,
    /// Optional `[il, xl, z]` inclusive search ROI.
    pub roi_min: Option<[usize; 3]>,
    pub roi_max: Option<[usize; 3]>,
    /// Starting ID for newly emitted [`GeologicalStructure`]s.
    pub start_structure_id: usize,
    /// Starting ID for newly emitted [`Geobody3D`]s.
    pub start_geobody_id: usize,
    pub volume_label: String,
}

impl Default for StructureScanParams {
    fn default() -> Self {
        Self {
            structure_kind: "Gas Show".to_string(),
            name_prefix: None,
            mode: StructureScanMode::default(),
            min_voxels: 15,
            max_bodies: 6,
            roi_min: None,
            roi_max: None,
            start_structure_id: 1,
            start_geobody_id: 0,
            volume_label: "Seismic".to_string(),
        }
    }
}

/// Multi-attribute, seismic-only 3D structure scanner that extracts ranked 3D bodies and wraps
/// each into a first-class [`GeologicalStructure`] with quantitative seismic evidence.
///
/// Works on ANY seismic or attribute volume (raw amplitude, coherence, chaos, sweetness,
/// envelope, dip variance, curvature) and optionally restricts extraction to an ROI box and/or
/// a user-sketched [`Polygon3D`] footprint (enabling 2D sketch -> 3D structure extension).
pub fn seismic_structure_scan(
    brick: &VolumeBrick,
    survey: &SurvInfo,
    params: &StructureScanParams,
    mask_polygon: Option<&Polygon3D>,
) -> Vec<(Geobody3D, GeologicalStructure)> {
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;
    if n_il == 0 || n_xl == 0 || n_z == 0 || params.max_bodies == 0 {
        return Vec::new();
    }

    let mut il_lo = params.roi_min.map(|r| r[0]).unwrap_or(0).min(n_il - 1);
    let mut xl_lo = params.roi_min.map(|r| r[1]).unwrap_or(0).min(n_xl - 1);
    let mut z_lo = params.roi_min.map(|r| r[2]).unwrap_or(0).min(n_z - 1);
    let mut il_hi = params.roi_max.map(|r| r[0]).unwrap_or(n_il - 1).min(n_il - 1);
    let mut xl_hi = params.roi_max.map(|r| r[1]).unwrap_or(n_xl - 1).min(n_xl - 1);
    let mut z_hi = params.roi_max.map(|r| r[2]).unwrap_or(n_z - 1).min(n_z - 1);
    if il_lo > il_hi {
        std::mem::swap(&mut il_lo, &mut il_hi);
    }
    if xl_lo > xl_hi {
        std::mem::swap(&mut xl_lo, &mut xl_hi);
    }
    if z_lo > z_hi {
        std::mem::swap(&mut z_lo, &mut z_hi);
    }

    // Precompute 2D polygon footprint mask when supplied (allows 2D sketch -> 3D extension)
    let sub_il = il_hi - il_lo + 1;
    let sub_xl = xl_hi - xl_lo + 1;
    let sub_z = z_hi - z_lo + 1;
    let poly_mask: Option<Vec<bool>> = mask_polygon.filter(|p| p.vertices.len() >= 3).map(|poly| {
        let mut mask = vec![false; sub_il * sub_xl];
        for di in 0..sub_il {
            for dx in 0..sub_xl {
                let il_f = (il_lo + di) as f32;
                let xl_f = (xl_lo + dx) as f32;
                mask[di * sub_xl + dx] = poly.contains_il_xl(il_f, xl_f);
            }
        }
        mask
    });

    // Compute robust background statistics (mean, std, rms) over the search region
    let sub_total = sub_il * sub_xl * sub_z;
    let stride = (sub_total / 120_000).max(1);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut cnt = 0usize;
    let mut linear = 0usize;
    for il in il_lo..=il_hi {
        for xl in xl_lo..=xl_hi {
            if let Some(ref m) = poly_mask {
                if !m[(il - il_lo) * sub_xl + (xl - xl_lo)] {
                    linear += sub_z;
                    continue;
                }
            }
            for z in z_lo..=z_hi {
                if linear % stride == 0 {
                    let v = brick.get(il, xl, z);
                    if v.is_finite() {
                        sum += v as f64;
                        sum_sq += (v as f64) * (v as f64);
                        cnt += 1;
                    }
                }
                linear += 1;
            }
        }
    }
    if cnt == 0 {
        return Vec::new();
    }
    let mean = (sum / cnt as f64) as f32;
    let rms = (sum_sq / cnt as f64).sqrt().max(1e-5) as f32;
    let var = ((sum_sq / cnt as f64) - (mean as f64) * (mean as f64)).max(0.0);
    let std = var.sqrt().max(1e-5) as f32;

    let (mode_desc, passes): (String, Box<dyn Fn(f32) -> bool>) = match params.mode {
        StructureScanMode::BrightSpot { sigma } => {
            let thr = (sigma.max(0.1) * rms).max(1e-5);
            (
                format!("|amp| >= {sigma:.2}σ ({thr:.3})"),
                Box::new(move |v| v.is_finite() && v.abs() >= thr),
            )
        }
        StructureScanMode::NegativeBrightSpot { sigma } => {
            let thr = -(sigma.max(0.1) * rms).max(1e-5);
            (
                format!("amp <= -{sigma:.2}σ ({thr:.3})"),
                Box::new(move |v| v.is_finite() && v <= thr),
            )
        }
        StructureScanMode::PositiveBrightSpot { sigma } => {
            let thr = (sigma.max(0.1) * rms).max(1e-5);
            (
                format!("amp >= +{sigma:.2}σ ({thr:.3})"),
                Box::new(move |v| v.is_finite() && v >= thr),
            )
        }
        StructureScanMode::HighValue { sigma } => {
            let thr = mean + sigma * std;
            (
                format!("val >= μ + {sigma:.2}σ ({thr:.3})"),
                Box::new(move |v| v.is_finite() && v >= thr),
            )
        }
        StructureScanMode::LowValue { sigma } => {
            let thr = mean - sigma * std;
            (
                format!("val <= μ - {sigma:.2}σ ({thr:.3})"),
                Box::new(move |v| v.is_finite() && v <= thr),
            )
        }
        StructureScanMode::Range { min, max } => {
            let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
            (
                format!("val in [{lo:.3}, {hi:.3}]"),
                Box::new(move |v| v.is_finite() && v >= lo && v <= hi),
            )
        }
    };

    let dz_m = match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => (survey.z.step as f64) * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    };
    let voxel_vol_m3 =
        (survey.inline_bin_size as f64) * (survey.crossline_bin_size as f64) * dz_m;

    let kind_label = canonical_kind_label(&params.structure_kind);
    let base_color = default_color_for_structure_kind(&kind_label);
    let prefix = params
        .name_prefix
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&kind_label)
        .to_string();

    let mut visited = vec![false; sub_total];
    let sub_off = |il: usize, xl: usize, z: usize| -> usize {
        ((il - il_lo) * sub_xl + (xl - xl_lo)) * sub_z + (z - z_lo)
    };
    let in_poly = |il: usize, xl: usize| -> bool {
        match &poly_mask {
            Some(m) => m[(il - il_lo) * sub_xl + (xl - xl_lo)],
            None => true,
        }
    };

    let mut queue: VecDeque<(usize, usize, usize)> = VecDeque::new();
    let mut raw_bodies: Vec<Geobody3D> = Vec::new();
    let prov = format!(
        "Seismic Structure Scan on '{}' ({kind_label}, {mode_desc})",
        params.volume_label
    );

    for il in il_lo..=il_hi {
        for xl in xl_lo..=xl_hi {
            if !in_poly(il, xl) {
                continue;
            }
            for z in z_lo..=z_hi {
                let sidx = sub_off(il, xl, z);
                if visited[sidx] || !passes(brick.get(il, xl, z)) {
                    continue;
                }
                visited[sidx] = true;
                queue.clear();
                queue.push_back((il, xl, z));

                let mut voxels: Vec<[u32; 3]> = Vec::new();
                let mut bmin = [il, xl, z];
                let mut bmax = [il, xl, z];
                let mut sum_il = 0.0f64;
                let mut sum_xl = 0.0f64;
                let mut sum_z = 0.0f64;
                let mut sum_val = 0.0f64;
                let mut sum_abs_dev = 0.0f64;
                let mut peak = f32::NEG_INFINITY;

                while let Some((ci, cx, cz)) = queue.pop_front() {
                    let v = brick.get(ci, cx, cz);
                    let dev = match params.mode {
                        StructureScanMode::LowValue { .. } => (mean - v) / std,
                        StructureScanMode::HighValue { .. } => (v - mean) / std,
                        StructureScanMode::NegativeBrightSpot { .. } => (-v) / rms,
                        StructureScanMode::PositiveBrightSpot { .. } => v / rms,
                        StructureScanMode::BrightSpot { .. } => v.abs() / rms,
                        StructureScanMode::Range { .. } => (v - mean).abs() / std,
                    };
                    voxels.push([ci as u32, cx as u32, cz as u32]);
                    bmin[0] = bmin[0].min(ci);
                    bmin[1] = bmin[1].min(cx);
                    bmin[2] = bmin[2].min(cz);
                    bmax[0] = bmax[0].max(ci);
                    bmax[1] = bmax[1].max(cx);
                    bmax[2] = bmax[2].max(cz);
                    sum_il += ci as f64;
                    sum_xl += cx as f64;
                    sum_z += cz as f64;
                    sum_val += v as f64;
                    sum_abs_dev += dev.max(0.0) as f64;
                    if v.abs() > peak {
                        peak = v.abs();
                    }

                    let neighbors = [
                        (ci > il_lo).then(|| (ci - 1, cx, cz)),
                        (ci < il_hi).then(|| (ci + 1, cx, cz)),
                        (cx > xl_lo).then(|| (ci, cx - 1, cz)),
                        (cx < xl_hi).then(|| (ci, cx + 1, cz)),
                        (cz > z_lo).then(|| (ci, cx, cz - 1)),
                        (cz < z_hi).then(|| (ci, cx, cz + 1)),
                    ];
                    for nb in neighbors.into_iter().flatten() {
                        let (ni, nx, nz) = nb;
                        if !in_poly(ni, nx) {
                            continue;
                        }
                        let nidx = sub_off(ni, nx, nz);
                        if !visited[nidx] && passes(brick.get(ni, nx, nz)) {
                            visited[nidx] = true;
                            queue.push_back((ni, nx, nz));
                        }
                    }
                }

                if voxels.len() >= params.min_voxels.max(1) {
                    let c = voxels.len() as f64;
                    let mean_v = (sum_val / c) as f32;
                    let snr = (sum_abs_dev / c) as f32;
                    raw_bodies.push(Geobody3D {
                        id: 0,
                        name: String::new(),
                        color: base_color,
                        visible: true,
                        voxels: voxels.into(),
                        bbox_min: bmin,
                        bbox_max: bmax,
                        centroid_grid: [
                            (sum_il / c) as f32,
                            (sum_xl / c) as f32,
                            (sum_z / c) as f32,
                        ],
                        peak_value: if peak.is_finite() { peak } else { mean_v.abs() },
                        mean_value: mean_v,
                        snr,
                        gross_rock_volume_m3: c * voxel_vol_m3,
                        provenance: prov.clone(),
                    });
                }
            }
        }
    }

    raw_bodies.sort_by(|a, b| {
        b.voxels
            .len()
            .cmp(&a.voxels.len())
            .then_with(|| b.snr.total_cmp(&a.snr))
    });
    raw_bodies.truncate(params.max_bodies);

    let unit = survey.z_domain.unit_label();
    let mut results = Vec::with_capacity(raw_bodies.len());
    for (idx, mut body) in raw_bodies.into_iter().enumerate() {
        let gb_id = params.start_geobody_id + idx;
        let st_id = params.start_structure_id + idx;
        let display_name = format!("{prefix} #{}", idx + 1);
        let gb_name = format!("{display_name} ({} vox)", body.voxels.len());
        body.id = gb_id;
        body.name = gb_name.clone();
        body.color = base_color;

        let ci = body.centroid_grid[0].round() as usize;
        let cx = body.centroid_grid[1].round() as usize;
        let cz = body.centroid_grid[2].round() as usize;
        let z0_phys = survey.z.value_at(body.bbox_min[2]);
        let z1_phys = survey.z.value_at(body.bbox_max[2]);
        let conf = (0.45 + (body.snr - 1.5).clamp(0.0, 3.5) * 0.14).clamp(0.35, 0.94);

        let mut structure = GeologicalStructure {
            id: st_id,
            name: display_name,
            kind: kind_label.clone(),
            color: base_color,
            status: StructureStatus::Proposed,
            visible: true,
            opacity: 1.0,
            render_mode: StructureRenderMode::Solid,
            confidence: conf,
            summary: format!(
                "{kind_label} detected on '{}' ({mode_desc}) across Z [{z0_phys:.0}–{z1_phys:.0} {unit}], {} voxels (GRV {:.2}M m³).",
                params.volume_label,
                body.voxels.len(),
                body.gross_rock_volume_m3 / 1e6
            ),
            conclusion: String::new(),
            roi_min: body.bbox_min,
            roi_max: body.bbox_max,
            focus_grid: [ci, cx, cz],
            members: vec![
                GeometryRef::Geobody(gb_name),
                GeometryRef::RoiBox {
                    min: body.bbox_min,
                    max: body.bbox_max,
                },
            ],
            evidence: vec![EvidenceItem::detector(
                format!("Seismic ({})", params.volume_label),
                format!(
                    "{} vox · GRV {:.2}M m³ · Contrast {:.2}σ · Mean {:.3} · Peak {:.3}",
                    body.voxels.len(),
                    body.gross_rock_volume_m3 / 1e6,
                    body.snr,
                    body.mean_value,
                    body.peak_value
                ),
                Some(body.snr),
            )],
            related_structures: Vec::new(),
            provenance: prov.clone(),
        };
        if let Some(poly) = mask_polygon {
            structure.attach_member(GeometryRef::Polygon(poly.name.clone()));
        }
        results.push((body, structure));
    }

    results
}

/// Return distinct geological structure categories present in a list of structures, with counts.
pub fn summarize_structure_categories(structures: &[GeologicalStructure]) -> Vec<(String, usize, u32)> {
    let mut order: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for s in structures {
        if !s.visible || s.status == StructureStatus::Archived {
            continue;
        }
        let key = s.kind.to_ascii_lowercase();
        if seen.insert(key) {
            order.push(s.kind.clone());
        }
    }
    order
        .into_iter()
        .map(|kind| {
            let count = structures
                .iter()
                .filter(|s| {
                    s.visible
                        && s.status != StructureStatus::Archived
                        && s.kind.eq_ignore_ascii_case(&kind)
                })
                .count();
            let accent = structure_kind_accent_hex(&kind);
            (kind, count, accent)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZRange};

    fn test_survey() -> SurvInfo {
        SurvInfo {
            name: "SynthSalt".into(),
            inline: RangeStep::new(1, 16, 1),
            crossline: RangeStep::new(1, 16, 1),
            z: ZRange::new(1000.0, 4.0, 24),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    #[test]
    fn low_coherence_scan_extracts_salt_diapir_and_respects_polygon_mask() {
        let survey = test_survey();
        // Background coherence = 0.90; two low-coherence zones (0.12) at IL 2..6 and IL 10..14
        let mut coh = VolumeBrick::zeros(16, 16, 24);
        coh.data.fill(0.90);
        for il in 2..6 {
            for xl in 2..6 {
                for z in 8..16 {
                    coh.set(il, xl, z, 0.12);
                }
            }
        }
        for il in 10..14 {
            for xl in 10..14 {
                for z in 8..16 {
                    coh.set(il, xl, z, 0.12);
                }
            }
        }

        // Mask polygon covering only the first diapir
        let mut poly = Polygon3D::new("SaltSketch", "Salt Diapir", [0.85, 0.27, 0.94, 1.0]);
        poly.add_vertex(1.0, 1.0, 12.0);
        poly.add_vertex(7.0, 1.0, 12.0);
        poly.add_vertex(7.0, 7.0, 12.0);
        poly.add_vertex(1.0, 7.0, 12.0);

        let params = StructureScanParams {
            structure_kind: "Salt Diapir".into(),
            name_prefix: Some("North Salt Diapir".into()),
            mode: StructureScanMode::LowValue { sigma: 1.5 },
            min_voxels: 10,
            max_bodies: 4,
            volume_label: "Structure Coherence".into(),
            ..Default::default()
        };

        let found = seismic_structure_scan(&coh, &survey, &params, Some(&poly));
        assert_eq!(found.len(), 1);
        let (gb, st) = &found[0];
        assert_eq!(gb.voxel_count(), 4 * 4 * 8);
        assert_eq!(st.kind, "Salt Diapir");
        assert!(st.members.iter().any(|m| matches!(m, GeometryRef::Geobody(_))));
        assert!(st.members.iter().any(|m| matches!(m, GeometryRef::Polygon(p) if p == "SaltSketch")));
        assert!(st.focus_grid[0] >= 2 && st.focus_grid[0] <= 5);
    }

    #[test]
    fn highlight_state_spotlights_structure_and_dims_others() {
        let mut salt = GeologicalStructure::new(1, "Salt A", "Salt Diapir", [5, 5, 10]);
        salt.attach_member(GeometryRef::Geobody("Salt A (128 vox)".into()));
        let mut gas = GeologicalStructure::new(2, "Gas #1", "Gas Show", [10, 10, 6]);
        gas.attach_member(GeometryRef::Geobody("Gas #1 (32 vox)".into()));
        let structures = vec![salt, gas];

        let mut hl = HighlightState::default();
        assert!(!hl.is_spotlight_active());
        assert_eq!(
            hl.visual_for_member(&GeometryRef::Geobody("Salt A (128 vox)".into()), &structures),
            HighlightVisual::Normal
        );

        hl.toggle_structure(1, false);
        assert!(hl.is_spotlight_active());
        assert!(matches!(
            hl.visual_for_member(&GeometryRef::Geobody("Salt A (128 vox)".into()), &structures),
            HighlightVisual::Highlighted(_)
        ));
        assert!(matches!(
            hl.visual_for_member(&GeometryRef::Geobody("Gas #1 (32 vox)".into()), &structures),
            HighlightVisual::Dimmed(_)
        ));

        // Category spotlight
        hl.set_category(Some("Gas Show".into()));
        assert!(matches!(
            hl.visual_for_member(&GeometryRef::Geobody("Gas #1 (32 vox)".into()), &structures),
            HighlightVisual::Highlighted(_)
        ));
        assert!(matches!(
            hl.visual_for_member(&GeometryRef::Geobody("Salt A (128 vox)".into()), &structures),
            HighlightVisual::Dimmed(_)
        ));
    }
}
