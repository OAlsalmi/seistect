use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};

use rayon::prelude::*;
use seis_core::{CowVec, SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::polygon::Polygon3D;

/// Seismic event type to snap and track along during 3D horizon auto-tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackEvent {
    Peak,
    Trough,
    ZeroCrossingPosNeg,
    ZeroCrossingNegPos,
}

impl TrackEvent {
    pub const ALL: [Self; 4] = [
        Self::Peak,
        Self::Trough,
        Self::ZeroCrossingPosNeg,
        Self::ZeroCrossingNegPos,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Peak => "Peak (+)",
            Self::Trough => "Trough (-)",
            Self::ZeroCrossingPosNeg => "Zero Crossing (+ -> -)",
            Self::ZeroCrossingNegPos => "Zero Crossing (- -> +)",
        }
    }
}

/// Configuration for seed-based 3D horizon auto-tracking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackerConfig {
    pub event: TrackEvent,
    pub seed_snap_window: usize,
    pub max_dip_samples: usize,
    pub corr_half_window: usize,
    pub min_correlation: f32,
    pub max_fault_tear_samples: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            event: TrackEvent::Peak,
            seed_snap_window: 6,
            max_dip_samples: 4,
            corr_half_window: 7,
            min_correlation: 0.72,
            max_fault_tear_samples: 5.5,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SeedPoint {
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: f32,
}

/// Petrel-style 3D surface coloring mode for interpreted horizons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HorizonColorMode {
    /// TWT / Depth rainbow elevation spectrum (shallow warm -> deep cool).
    #[default]
    DepthSpectrum,
    /// Uniform solid horizon tint.
    SolidColor,
    /// Live seismic amplitude draped directly across the horizon surface.
    AmplitudeDraped,
    /// Structural dip magnitude shading (highlights subtle flexures, faults & folds).
    DipMagnitude,
    /// Directional dip-azimuth relief shading (Petrel Dip-Azimuth map).
    AzimuthRelief,
}

impl HorizonColorMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::DepthSpectrum => "Depth",
            Self::SolidColor => "Solid",
            Self::AmplitudeDraped => "Amplitude",
            Self::DipMagnitude => "Dip",
            Self::AzimuthRelief => "Azimuth",
        }
    }

    pub fn cycle_next(self) -> Self {
        match self {
            Self::DepthSpectrum => Self::AmplitudeDraped,
            Self::AmplitudeDraped => Self::DipMagnitude,
            Self::DipMagnitude => Self::AzimuthRelief,
            Self::AzimuthRelief => Self::SolidColor,
            Self::SolidColor => Self::DepthSpectrum,
        }
    }
}

/// Geological stratigraphic role of an interpreted horizon surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceKind {
    #[default]
    Conformable,
    ErosionalUnconformity,
    OnlapBase,
    MaximumFlooding,
    Seafloor,
    SaltTop,
    Basement,
}

impl SurfaceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Conformable => "Conformable",
            Self::ErosionalUnconformity => "Erosional Unconformity",
            Self::OnlapBase => "Onlap Base",
            Self::MaximumFlooding => "Maximum Flooding Surface",
            Self::Seafloor => "Seafloor",
            Self::SaltTop => "Top Salt",
            Self::Basement => "Basement",
        }
    }

    pub fn is_unconformity(self) -> bool {
        matches!(self, Self::ErosionalUnconformity | Self::OnlapBase)
    }
}

/// Per-trace origin of a horizon pick (`z_grid[il * n_xl + xl]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PickProvenance {
    #[default]
    Unpicked,
    Seed,
    Tracked,
    HealedDropout,
    Gridded,
    Clipped,
}

/// Classified geological reason why a horizon stops at an unpicked boundary cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminationKind {
    #[default]
    None,
    FaultCutoff,
    UnconformityTruncation,
    OnlapDownlap,
    StratigraphicPinchout,
    BodyContact,
    SurveyEdge,
    LowSnrDropout,
}

impl TerminationKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::FaultCutoff => "Fault Cutoff",
            Self::UnconformityTruncation => "Unconformity Truncation",
            Self::OnlapDownlap => "Onlap / Downlap",
            Self::StratigraphicPinchout => "Stratigraphic Pinchout",
            Self::BodyContact => "Body Contact",
            Self::SurveyEdge => "Survey Edge",
            Self::LowSnrDropout => "Low-SNR Dropout",
        }
    }

    /// True for genuine geological boundaries that must NEVER be blindly bridged across by gridding.
    pub fn is_geologic(self) -> bool {
        matches!(
            self,
            Self::FaultCutoff
                | Self::UnconformityTruncation
                | Self::OnlapDownlap
                | Self::StratigraphicPinchout
                | Self::BodyContact
        )
    }
}

/// Compact summary of all classified terminations around a horizon's boundaries.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TerminationSummary {
    pub fault_cutoff_cells: usize,
    pub unconformity_truncation_cells: usize,
    pub onlap_downlap_cells: usize,
    pub stratigraphic_pinchout_cells: usize,
    pub body_contact_cells: usize,
    pub survey_edge_cells: usize,
    pub low_snr_dropout_cells: usize,
    pub referenced_features: Vec<String>,
}

/// Geological & attribute constraints enforced during 3D horizon tracking so surfaces stay
/// continuous across conformable intervals and halt cleanly at faults, unconformities, pinchouts,
/// and chaotic bodies.
#[derive(Clone, Copy)]
pub struct TrackingConstraints<'a> {
    /// Optional Hale FaultLikelihood cube (`0..1`, high = fault).
    pub fault_likelihood: Option<&'a VolumeBrick>,
    /// Optional Coherence cube (`0..1`, low = discontinuity).
    pub coherence: Option<&'a VolumeBrick>,
    /// Maximum FaultLikelihood permitted on a tracked cell (default `0.45`).
    pub max_fault_likelihood: f32,
    /// Minimum Coherence permitted on a tracked cell (default `0.26`).
    pub min_coherence: f32,
    /// Younger horizons (e.g. `ErosionalUnconformity`) bounding this surface from ABOVE.
    pub upper_bounds: &'a [&'a Horizon3D],
    /// Older horizons (e.g. `OnlapBase`, `Basement`) bounding this surface from BELOW.
    pub lower_bounds: &'a [&'a Horizon3D],
    /// Minimum vertical separation in samples before stopping as truncation/onlap/pinchout (default `2.5`).
    pub min_separation_samples: f32,
    /// Minimum correlation against seed wavelet template to prevent multi-trace drift (default `0.45`).
    pub min_seed_correlation: f32,
    /// Minimum allowed amplitude ratio relative to parent trace (`cand_amp / src_amp`, default `0.20`).
    pub min_amp_ratio: f32,
    /// Maximum allowed amplitude ratio relative to parent trace (`cand_amp / src_amp`, default `5.0`).
    pub max_amp_ratio: f32,
    /// Minimum allowed amplitude ratio relative to seed amplitude (default `0.15`, catches pinchouts).
    pub min_seed_amp_ratio: f32,
    /// Optional 3D geobodies (salt/chaotic bodies) excluded from conformable horizon tracking.
    pub exclude_geobodies: &'a [crate::geobody::Geobody3D],
}

impl Default for TrackingConstraints<'_> {
    fn default() -> Self {
        Self {
            fault_likelihood: None,
            coherence: None,
            max_fault_likelihood: 0.45,
            min_coherence: 0.26,
            upper_bounds: &[],
            lower_bounds: &[],
            min_separation_samples: 2.5,
            min_seed_correlation: 0.45,
            min_amp_ratio: 0.20,
            max_amp_ratio: 5.0,
            min_seed_amp_ratio: 0.15,
            exclude_geobodies: &[],
        }
    }
}

/// 3D interpreted seismic horizon grid `z_idx(il, xl)` (`NaN` indicates unpicked).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Horizon3D {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    pub color_by_depth: bool,
    #[serde(default)]
    pub color_mode: HorizonColorMode,
    /// Optional per-trace attribute values (`n_il * n_xl`) draped onto the horizon (e.g. seismic amplitude).
    #[serde(default)]
    pub draped_attr: CowVec<f32>,
    pub n_il: usize,
    pub n_xl: usize,
    pub z_grid: CowVec<f32>,
    pub seeds: Vec<SeedPoint>,
    /// Stratigraphic surface role (`Conformable`, `ErosionalUnconformity`, `OnlapBase`, etc.).
    #[serde(default)]
    pub surface_kind: SurfaceKind,
    /// Relative stratigraphic age rank (smaller = younger / shallower; larger = older / deeper).
    #[serde(default)]
    pub age_rank: Option<i32>,
    /// Per-trace tracking correlation confidence in `[-1, 1]` (`NaN` when unpicked/unscored).
    #[serde(default)]
    pub confidence_grid: CowVec<f32>,
    /// Per-trace pick provenance (`Seed`, `Tracked`, `HealedDropout`, `Gridded`, ...).
    #[serde(default)]
    pub provenance_grid: CowVec<PickProvenance>,
    /// Per-trace classified termination reason for unpicked boundary cells.
    #[serde(default)]
    pub termination_grid: CowVec<TerminationKind>,
    /// Lookup table of fault/unconformity/body names referenced by `termination_ref_ids` (1-based).
    #[serde(default)]
    pub termination_labels: Vec<String>,
    /// Per-trace 1-based index into `termination_labels` (`0` = no named feature).
    #[serde(default)]
    pub termination_ref_ids: CowVec<u16>,
    /// Optional on-disk `.f32` file backing `z_grid` when this hidden horizon is paged out of RAM.
    #[serde(skip)]
    pub backing_z_path: Option<std::path::PathBuf>,
    /// Cached finite pick count retained while `z_grid` is paged out on disk.
    #[serde(skip)]
    pub cached_pick_count: Option<usize>,
    /// Optional previous `z_grid` snapshot (O(1) CowVec clone) captured before edits/smoothing/re-tracking
    /// to power live 3D/2D signed ΔZ visual surface diffs + ghost wireframes.
    #[serde(skip)]
    pub prev_z_grid: Option<CowVec<f32>>,
}

/// Quantitative before-vs-after surface difference summary for a modified [`Horizon3D`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonDiffStats {
    pub horizon_name: String,
    pub overlapping_cells: usize,
    pub changed_cells: usize,
    pub added_cells: usize,
    pub removed_cells: usize,
    pub mean_abs_dz_samples: f32,
    pub max_abs_dz_samples: f32,
    pub rms_dz_samples: f32,
    pub signed_mean_dz_samples: f32,
    pub mean_abs_dz_phys: f32,
    pub max_abs_dz_phys: f32,
    pub z_unit: String,
}

impl Horizon3D {
    pub fn new(name: impl Into<String>, n_il: usize, n_xl: usize, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            color,
            visible: true,
            color_by_depth: true,
            color_mode: HorizonColorMode::DepthSpectrum,
            draped_attr: CowVec::new(),
            n_il,
            n_xl,
            z_grid: CowVec::from_elem(f32::NAN, n_il * n_xl),
            seeds: Vec::new(),
            surface_kind: SurfaceKind::Conformable,
            age_rank: None,
            confidence_grid: CowVec::new(),
            provenance_grid: CowVec::new(),
            termination_grid: CowVec::new(),
            termination_labels: Vec::new(),
            termination_ref_ids: CowVec::new(),
            backing_z_path: None,
            cached_pick_count: None,
            prev_z_grid: None,
        }
    }

    /// Snapshot the current `z_grid` in O(1) via Copy-on-Write before modifying this horizon
    /// so visual ΔZ diff overlays and probes can show exact before/after changes.
    pub fn snapshot_for_diff(&mut self) {
        if !self.z_grid.is_empty() {
            self.prev_z_grid = Some(self.z_grid.clone());
        }
    }

    /// Clear any staged ΔZ visual diff baseline (e.g. after accepting edits).
    pub fn clear_diff_snapshot(&mut self) {
        self.prev_z_grid = None;
    }

    /// Compute quantitative before-vs-after ΔZ statistics if `prev_z_grid` is present.
    pub fn diff_stats(&self, survey: &SurvInfo) -> Option<HorizonDiffStats> {
        let prev = self.prev_z_grid.as_ref()?;
        if prev.len() != self.z_grid.len() || self.z_grid.is_empty() {
            return None;
        }
        let mut overlapping = 0usize;
        let mut changed = 0usize;
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut sum_abs = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut sum_signed = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&old_z, &new_z) in prev.iter().zip(self.z_grid.iter()) {
            match (old_z.is_finite(), new_z.is_finite()) {
                (true, true) => {
                    overlapping += 1;
                    let dz = new_z - old_z;
                    let adz = dz.abs();
                    if adz > 1e-4 {
                        changed += 1;
                    }
                    sum_abs += adz as f64;
                    sum_sq += (dz as f64) * (dz as f64);
                    sum_signed += dz as f64;
                    max_abs = max_abs.max(adz);
                }
                (false, true) => added += 1,
                (true, false) => removed += 1,
                (false, false) => {}
            }
        }
        let denom = overlapping.max(1) as f64;
        let mean_abs = (sum_abs / denom) as f32;
        let rms = (sum_sq / denom).sqrt() as f32;
        let signed_mean = (sum_signed / denom) as f32;
        let step = survey.z.step.abs().max(1e-4);
        Some(HorizonDiffStats {
            horizon_name: self.name.clone(),
            overlapping_cells: overlapping,
            changed_cells: changed,
            added_cells: added,
            removed_cells: removed,
            mean_abs_dz_samples: mean_abs,
            max_abs_dz_samples: max_abs,
            rms_dz_samples: rms,
            signed_mean_dz_samples: signed_mean,
            mean_abs_dz_phys: mean_abs * step,
            max_abs_dz_phys: max_abs * step,
            z_unit: survey.z_domain.unit_label().to_string(),
        })
    }

    /// Returns `true` when this horizon's dense `z_grid` has been paged out to `backing_z_path`.
    #[inline]
    pub fn is_paged_out(&self) -> bool {
        self.backing_z_path.is_some()
            && self.z_grid.is_empty()
            && self.n_il.saturating_mul(self.n_xl) > 0
    }

    /// Release the derived `draped_attr` cache whenever the horizon is not using `AmplitudeDraped`.
    /// Returns approximate bytes freed.
    pub fn drop_unused_draped_attr(&mut self) -> usize {
        if self.effective_color_mode() != HorizonColorMode::AmplitudeDraped
            && !self.draped_attr.is_empty()
        {
            let freed = self.draped_attr.len() * std::mem::size_of::<f32>();
            self.draped_attr.clear();
            freed
        } else {
            0
        }
    }

    /// Page out this hidden horizon's dense `z_grid` (and derived/diagnostic arrays) to a little-endian
    /// `.f32` file on disk, keeping only lightweight metadata in RAM. Returns approximate bytes freed.
    pub fn evict_to_disk(&mut self, path: std::path::PathBuf) -> std::io::Result<usize> {
        let expected = self.n_il.saturating_mul(self.n_xl);
        if expected == 0 || self.is_paged_out() {
            return Ok(0);
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        // Write atomically via sibling temp file + rename
        let tmp = path.with_extension(format!("f32.{}.tmp", std::process::id()));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            let mut buf = Vec::with_capacity(self.z_grid.len() * 4);
            for &v in self.z_grid.as_slice() {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            f.write_all(&buf)?;
            f.flush()?;
        }
        if let Err(err) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(err);
        }
        self.cached_pick_count = Some(self.z_grid.iter().filter(|v| v.is_finite()).count());
        let freed = self.z_grid.len() * 4
            + self.draped_attr.len() * 4
            + self.confidence_grid.len() * 4
            + self.provenance_grid.len()
            + self.termination_grid.len()
            + self.termination_ref_ids.len() * 2;
        self.z_grid.clear();
        self.draped_attr.clear();
        self.confidence_grid.clear();
        self.provenance_grid.clear();
        self.termination_grid.clear();
        self.termination_ref_ids.clear();
        self.backing_z_path = Some(path);
        Ok(freed)
    }

    /// Reload a paged-out horizon's `z_grid` from `backing_z_path` back into RAM.
    /// Returns `Ok(true)` if data was reloaded from disk, `Ok(false)` if already resident.
    pub fn ensure_resident(&mut self) -> std::io::Result<bool> {
        if !self.is_paged_out() {
            return Ok(false);
        }
        let Some(ref path) = self.backing_z_path else {
            return Ok(false);
        };
        let bytes = std::fs::read(path)?;
        let expected = self.n_il.saturating_mul(self.n_xl);
        let mut vals = Vec::with_capacity(expected);
        for chunk in bytes.chunks_exact(4).take(expected) {
            vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        if vals.len() < expected {
            vals.resize(expected, f32::NAN);
        }
        self.z_grid = vals.into();
        self.cached_pick_count = None;
        Ok(true)
    }

    /// Ensure per-cell metadata grids (`confidence_grid`, `provenance_grid`, `termination_grid`,
    /// `termination_ref_ids`) are allocated and sized to `n_il * n_xl`.
    pub fn ensure_metadata_grids(&mut self) {
        let len = self.n_il.saturating_mul(self.n_xl);
        if self.confidence_grid.len() != len {
            self.confidence_grid = CowVec::from_elem(f32::NAN, len);
        }
        if self.provenance_grid.len() != len {
            self.provenance_grid = CowVec::from_elem(PickProvenance::Unpicked, len);
        }
        if self.termination_grid.len() != len {
            self.termination_grid = CowVec::from_elem(TerminationKind::None, len);
        }
        if self.termination_ref_ids.len() != len {
            self.termination_ref_ids = CowVec::from_elem(0u16, len);
        }
    }

    /// Register a feature name in `termination_labels` and return its 1-based reference ID.
    pub fn register_termination_label(&mut self, label: &str) -> u16 {
        if let Some(pos) = self.termination_labels.iter().position(|s| s == label) {
            return (pos + 1).min(u16::MAX as usize) as u16;
        }
        if self.termination_labels.len() < (u16::MAX as usize - 1) {
            self.termination_labels.push(label.to_string());
            self.termination_labels.len() as u16
        } else {
            0
        }
    }

    /// Record a classified termination at flat index `idx`.
    pub fn set_termination(&mut self, idx: usize, kind: TerminationKind, label: Option<&str>) {
        if idx >= self.n_il.saturating_mul(self.n_xl) {
            return;
        }
        self.ensure_metadata_grids();
        self.termination_grid[idx] = kind;
        self.termination_ref_ids[idx] = label
            .map(|l| self.register_termination_label(l))
            .unwrap_or(0);
    }

    /// True if cell `(il, xl)` is marked with a real geologic termination that must not be bridged.
    #[inline]
    pub fn is_geologic_termination_at(&self, il: usize, xl: usize) -> bool {
        if il >= self.n_il || xl >= self.n_xl || self.termination_grid.len() != self.n_il * self.n_xl {
            return false;
        }
        self.termination_grid[il * self.n_xl + xl].is_geologic()
    }

    /// Summarize all classified boundary terminations for reports, oracles, and agent reasoning.
    pub fn termination_summary(&self) -> TerminationSummary {
        let mut s = TerminationSummary {
            referenced_features: self.termination_labels.clone(),
            ..Default::default()
        };
        for &k in &self.termination_grid {
            match k {
                TerminationKind::None => {}
                TerminationKind::FaultCutoff => s.fault_cutoff_cells += 1,
                TerminationKind::UnconformityTruncation => s.unconformity_truncation_cells += 1,
                TerminationKind::OnlapDownlap => s.onlap_downlap_cells += 1,
                TerminationKind::StratigraphicPinchout => s.stratigraphic_pinchout_cells += 1,
                TerminationKind::BodyContact => s.body_contact_cells += 1,
                TerminationKind::SurveyEdge => s.survey_edge_cells += 1,
                TerminationKind::LowSnrDropout => s.low_snr_dropout_cells += 1,
            }
        }
        s
    }

    /// Resolve effective display color mode (respects legacy `color_by_depth == false`).
    pub fn effective_color_mode(&self) -> HorizonColorMode {
        if self.color_mode == HorizonColorMode::DepthSpectrum && !self.color_by_depth {
            HorizonColorMode::SolidColor
        } else {
            self.color_mode
        }
    }

    /// Sample seismic/attribute volume along every picked `(il, xl, z)` cell with sub-sample linear
    /// interpolation and cache the result in `draped_attr` for 3D amplitude-draped rendering.
    pub fn refresh_draped_amplitude(&mut self, brick: &VolumeBrick) {
        let n_il = self.n_il.min(brick.layout.n_il);
        let n_xl = self.n_xl.min(brick.layout.n_xl);
        let row_stride = self.n_xl;
        let z_grid = &self.z_grid;
        let mut vals = vec![f32::NAN; self.n_il * self.n_xl];
        vals[..n_il * row_stride]
            .par_chunks_mut(row_stride)
            .enumerate()
            .for_each(|(il, row)| {
                let base = il * row_stride;
                for xl in 0..n_xl {
                    let z = z_grid[base + xl];
                    if z.is_finite() {
                        row[xl] = sample_linear(brick.trace(il, xl), z);
                    }
                }
            });
        self.draped_attr = vals.into();
    }

    pub fn clear(&mut self) {
        if self.is_paged_out() {
            self.z_grid = CowVec::from_elem(f32::NAN, self.n_il.saturating_mul(self.n_xl));
            self.backing_z_path = None;
            self.cached_pick_count = None;
        } else {
            self.z_grid.fill(f32::NAN);
        }
        self.draped_attr.clear();
        self.seeds.clear();
    }

    /// Returns `true` only when this horizon represents an actual 2D gridded or tracked surface
    /// (at least 4 finite picks spanning multiple inlines AND crosslines, and not solely sparse
    /// ungridded manual seed clicks).
    pub fn is_gridded_surface(&self) -> bool {
        let total = self.n_il.saturating_mul(self.n_xl);
        if total < 4 {
            return false;
        }
        if self.is_paged_out() {
            let cnt = self.cached_pick_count.unwrap_or(0);
            return cnt >= 4 && (self.seeds.is_empty() || cnt > self.seeds.len());
        }
        if self.z_grid.len() < total {
            return false;
        }
        let has_prov = self.provenance_grid.len() == total;
        let mut finite_cnt = 0usize;
        let mut non_seed_prov_cnt = 0usize;
        let mut il_min = usize::MAX;
        let mut il_max = 0usize;
        let mut xl_min = usize::MAX;
        let mut xl_max = 0usize;
        for il in 0..self.n_il {
            let row = il * self.n_xl;
            for xl in 0..self.n_xl {
                let idx = row + xl;
                if self.z_grid[idx].is_finite() {
                    finite_cnt += 1;
                    il_min = il_min.min(il);
                    il_max = il_max.max(il);
                    xl_min = xl_min.min(xl);
                    xl_max = xl_max.max(xl);
                    if has_prov
                        && matches!(
                            self.provenance_grid[idx],
                            PickProvenance::Gridded
                                | PickProvenance::Tracked
                                | PickProvenance::HealedDropout
                        )
                    {
                        non_seed_prov_cnt += 1;
                    }
                }
            }
        }
        if finite_cnt < 4 || il_max <= il_min || xl_max <= xl_min {
            return false;
        }
        if has_prov {
            non_seed_prov_cnt > 0
        } else {
            self.seeds.is_empty() || finite_cnt > self.seeds.len()
        }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> Option<f32> {
        let v = *self.z_grid.get(il * self.n_xl + xl)?;
        v.is_finite().then_some(v)
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, z_idx: f32) {
        if self.is_paged_out() {
            let _ = self.ensure_resident();
        }
        if let Some(cell) = self.z_grid.as_mut_slice().get_mut(il * self.n_xl + xl) {
            *cell = z_idx;
        }
    }

    pub fn pick_count(&self) -> usize {
        if self.is_paged_out() {
            return self.cached_pick_count.unwrap_or(0);
        }
        self.z_grid.iter().filter(|v| v.is_finite()).count()
    }

    pub fn z_bounds(&self) -> Option<(f32, f32)> {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &self.z_grid {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// Return a copy of this horizon optionally interpolating unpicked gaps (`fill_gaps`)
    /// and applying `smooth_passes` of 3x3 Gaussian-weighted smoothing to suppress trace-to-trace
    /// auto-tracking jitter before horizon/stratal attribute extraction.
    pub fn smoothed_filled(&self, smooth_passes: usize, fill_gaps: bool) -> Self {
        let mut grid = self.z_grid.clone();
        let n_il = self.n_il;
        let n_xl = self.n_xl;

        if fill_gaps && n_il > 0 && n_xl > 0 {
            // Iterative diffusive neighbor infill (closes fault/salt dropouts smoothly).
            let max_iters = (n_il.max(n_xl) / 2).clamp(16, 128);
            let mut next = grid.clone();
            for _ in 0..max_iters {
                let filled_any = AtomicBool::new(false);
                next.par_chunks_mut(n_xl)
                    .enumerate()
                    .for_each(|(il, next_row)| {
                        let mut row_filled = false;
                        for xl in 0..n_xl {
                            let idx = il * n_xl + xl;
                            if grid[idx].is_finite() {
                                next_row[xl] = grid[idx];
                                continue;
                            }
                            let mut sum = 0.0f32;
                            let mut wsum = 0.0f32;
                            for di in -1isize..=1 {
                                let ni = il as isize + di;
                                if ni < 0 || ni >= n_il as isize {
                                    continue;
                                }
                                for dx in -1isize..=1 {
                                    if di == 0 && dx == 0 {
                                        continue;
                                    }
                                    let nx = xl as isize + dx;
                                    if nx < 0 || nx >= n_xl as isize {
                                        continue;
                                    }
                                    let v = grid[ni as usize * n_xl + nx as usize];
                                    if v.is_finite() {
                                        let w = if di == 0 || dx == 0 { 1.0 } else { 0.707 };
                                        sum += v * w;
                                        wsum += w;
                                    }
                                }
                            }
                            if wsum > 0.0 {
                                next_row[xl] = sum / wsum;
                                row_filled = true;
                            } else {
                                next_row[xl] = f32::NAN;
                            }
                        }
                        if row_filled {
                            filled_any.store(true, AtomicOrdering::Relaxed);
                        }
                    });
                std::mem::swap(&mut grid, &mut next);
                if !filled_any.load(AtomicOrdering::Relaxed) {
                    break;
                }
            }
        }

        // Gaussian-weighted 3x3 smoothing over finite cells only.
        let mut next = grid.clone();
        for _ in 0..smooth_passes {
            next.par_chunks_mut(n_xl)
                .enumerate()
                .for_each(|(il, next_row)| {
                    for xl in 0..n_xl {
                        let idx = il * n_xl + xl;
                        if !grid[idx].is_finite() {
                            next_row[xl] = f32::NAN;
                            continue;
                        }
                        let mut sum = 0.0f32;
                        let mut wsum = 0.0f32;
                        for di in -1isize..=1 {
                            let ni = il as isize + di;
                            if ni < 0 || ni >= n_il as isize {
                                continue;
                            }
                            for dx in -1isize..=1 {
                                let nx = xl as isize + dx;
                                if nx < 0 || nx >= n_xl as isize {
                                    continue;
                                }
                                let v = grid[ni as usize * n_xl + nx as usize];
                                if v.is_finite() {
                                    let w = match (di.abs(), dx.abs()) {
                                        (0, 0) => 4.0,
                                        (0, 1) | (1, 0) => 2.0,
                                        _ => 1.0,
                                    };
                                    sum += v * w;
                                    wsum += w;
                                }
                            }
                        }
                        next_row[xl] = if wsum > 0.0 { sum / wsum } else { grid[idx] };
                    }
                });
            std::mem::swap(&mut grid, &mut next);
        }

        Self {
            name: self.name.clone(),
            color: self.color,
            visible: self.visible,
            color_by_depth: self.color_by_depth,
            color_mode: self.color_mode,
            draped_attr: self.draped_attr.clone(),
            n_il,
            n_xl,
            z_grid: grid.into(),
            seeds: self.seeds.clone(),
            surface_kind: self.surface_kind,
            age_rank: self.age_rank,
            confidence_grid: self.confidence_grid.clone(),
            provenance_grid: self.provenance_grid.clone(),
            termination_grid: self.termination_grid.clone(),
            termination_labels: self.termination_labels.clone(),
            termination_ref_ids: self.termination_ref_ids.clone(),
            backing_z_path: None,
            cached_pick_count: self.cached_pick_count,
            prev_z_grid: Some(self.z_grid.clone()),
        }
    }

    /// Export horizon in standard seismic ASCII columns: `Inline Crossline X Y Z`.
    pub fn export_ascii(&self, survey: &SurvInfo) -> String {
        let mut out = String::with_capacity(self.pick_count() * 48);
        out.push_str(&format!(
            "# SeisTect Horizon Export: {}\n# Inline Crossline X Y {}\n",
            self.name,
            survey.z_domain.axis_label()
        ));
        for il in 0..self.n_il {
            for xl in 0..self.n_xl {
                if let Some(z_idx) = self.get(il, xl) {
                    let il_val = survey.inline.value_at(il);
                    let xl_val = survey.crossline.value_at(xl);
                    let [x, y, z] = survey.grid_to_world(il as f32, xl as f32, z_idx);
                    out.push_str(&format!("{il_val} {xl_val} {x:.2} {y:.2} {z:.3}\n"));
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct HeapNode {
    corr: f32,
    il: usize,
    xl: usize,
    z_idx: f32,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.corr.to_bits() == other.corr.to_bits()
            && self.il == other.il
            && self.xl == other.xl
    }
}
impl Eq for HeapNode {}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.corr.total_cmp(&other.corr)
    }
}

/// O(1) dilated 3D voxel occupancy grid for fast geobody exclusion checks during horizon tracking
/// and termination classification (replaces O(N_voxels) inner-loop scans on large salt diapirs).
pub(crate) struct GeobodyOccupancyGrid<'a> {
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    /// Flat `(n_il * n_xl * n_z)` array storing `0` if empty or `1 + body_idx` if occupied.
    grid: Vec<u16>,
    bodies: &'a [crate::geobody::Geobody3D],
}

impl<'a> GeobodyOccupancyGrid<'a> {
    pub(crate) fn build(
        n_il: usize,
        n_xl: usize,
        n_z: usize,
        bodies: &'a [crate::geobody::Geobody3D],
    ) -> Self {
        let has_any = bodies.iter().any(|gb| !gb.voxels.is_empty());
        if !has_any || n_il == 0 || n_xl == 0 || n_z == 0 {
            return Self {
                n_il,
                n_xl,
                n_z,
                grid: Vec::new(),
                bodies,
            };
        }
        let mut grid = vec![0u16; n_il * n_xl * n_z];
        for (bi, gb) in bodies.iter().enumerate() {
            let tag = (bi + 1).min(u16::MAX as usize) as u16;
            for [vi_u, vx_u, vz_u] in &gb.voxels {
                let vi = vi_u as usize;
                let vx = vx_u as usize;
                let vz = vz_u as usize;
                if vi >= n_il || vx >= n_xl || vz >= n_z {
                    continue;
                }
                let i0 = vi.saturating_sub(1);
                let i1 = (vi + 1).min(n_il - 1);
                let x0 = vx.saturating_sub(1);
                let x1 = (vx + 1).min(n_xl - 1);
                let z0 = vz.saturating_sub(2);
                let z1 = (vz + 2).min(n_z - 1);
                for ii in i0..=i1 {
                    let row = ii * n_xl;
                    for xx in x0..=x1 {
                        let base = (row + xx) * n_z;
                        for zz in z0..=z1 {
                            if grid[base + zz] == 0 {
                                grid[base + zz] = tag;
                            }
                        }
                    }
                }
            }
        }
        Self {
            n_il,
            n_xl,
            n_z,
            grid,
            bodies,
        }
    }

    #[inline]
    pub(crate) fn body_name_at(&self, il: usize, xl: usize, z: usize) -> Option<&'a str> {
        if self.grid.is_empty() || il >= self.n_il || xl >= self.n_xl || z >= self.n_z {
            return None;
        }
        let tag = self.grid[(il * self.n_xl + xl) * self.n_z + z];
        if tag == 0 {
            None
        } else {
            self.bodies.get((tag - 1) as usize).map(|b| b.name.as_str())
        }
    }
}

/// Best-first priority-queue 3D horizon auto-tracker (MPE).
pub struct HorizonTracker;

impl HorizonTracker {
    /// Snap an approximate Z pick to the nearest seismic event (Peak/Trough/Zero-Crossing)
    /// with sub-sample parabolic interpolation.
    pub fn snap_seed(
        brick: &VolumeBrick,
        il: usize,
        xl: usize,
        approx_z: f32,
        cfg: &TrackerConfig,
    ) -> f32 {
        let il = il.min(brick.layout.n_il.saturating_sub(1));
        let xl = xl.min(brick.layout.n_xl.saturating_sub(1));
        let trc = brick.trace(il, xl);
        find_event_near(trc, approx_z, cfg.seed_snap_window, cfg.event).unwrap_or(approx_z)
    }

    /// Track a 3D horizon outward from `horizon.seeds` using Petrel-grade 8-connected,
    /// cross-correlation-lag-first multi-pass confidence relaxation + MAD despiking +
    /// fault-aware small-pinhole biharmonic closure.
    /// Returns the total number of picked traces.
    pub fn track_from_seeds(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        cfg: &TrackerConfig,
    ) -> usize {
        Self::track_multipass_internal(brick, None, horizon, &[], cfg, None, None, None)
    }

    /// Fault-constrained 3D horizon auto-tracking: stops cleanly against continuous 3D fault
    /// planes so the wavefront never jumps cycles across interpreted faults.
    pub fn track_from_seeds_with_faults(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
    ) -> usize {
        Self::track_multipass_internal(brick, None, horizon, faults, cfg, None, None, None)
    }

    /// Dip-Guided 3D Horizon Auto-Tracking (Dip-Steered Multi-Pass MPE):
    /// projects each candidate step along local GST reflector dip (`z_pred = z + dip_il*di + dip_xl*dx`),
    /// picks the highest-correlating event across 8 neighbors with 3-stage confidence relaxation,
    /// despikes single-trace outliers, and seals small 1–4 trace tracking pinholes without crossing faults.
    pub fn track_from_seeds_dip_guided(
        brick: &VolumeBrick,
        dip_il: &VolumeBrick,
        dip_xl: &VolumeBrick,
        horizon: &mut Horizon3D,
        cfg: &TrackerConfig,
    ) -> usize {
        Self::track_multipass_internal(
            brick,
            Some((dip_il, dip_xl)),
            horizon,
            &[],
            cfg,
            None,
            None,
            None,
        )
    }

    /// Fault-constrained Dip-Guided 3D Horizon Auto-Tracking.
    pub fn track_from_seeds_dip_guided_with_faults(
        brick: &VolumeBrick,
        dip_il: &VolumeBrick,
        dip_xl: &VolumeBrick,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
    ) -> usize {
        Self::track_multipass_internal(
            brick,
            Some((dip_il, dip_xl)),
            horizon,
            faults,
            cfg,
            None,
            None,
            None,
        )
    }

    /// Geologically constrained 3D horizon auto-tracking: enforces dynamic 3D fault-mesh crossings,
    /// live FaultLikelihood/Coherence discontinuity stops, unconformity upper/lower stratigraphic
    /// bounds (recording `UnconformityTruncation`, `OnlapDownlap`, `StratigraphicPinchout`,
    /// `FaultCutoff`, `BodyContact`), seed-wavelet drift protection, and amplitude-ratio bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn track_geologically_constrained(
        brick: &VolumeBrick,
        dip_volumes: Option<(&VolumeBrick, &VolumeBrick)>,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
        constraints: &TrackingConstraints<'_>,
    ) -> usize {
        Self::track_multipass_internal(
            brick,
            dip_volumes,
            horizon,
            faults,
            cfg,
            None,
            None,
            Some(constraints),
        )
    }

    /// Core 8-connected multi-pass correlation-first wavefront tracker shared by global & grid tracking.
    #[allow(clippy::too_many_arguments)]
    fn track_multipass_internal(
        brick: &VolumeBrick,
        dip_volumes: Option<(&VolumeBrick, &VolumeBrick)>,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
        region: Option<InterpGridRegion>,
        polygon_mask: Option<&Polygon3D>,
        constraints: Option<&TrackingConstraints<'_>>,
    ) -> usize {
        let n_il = brick.layout.n_il;
        let n_xl = brick.layout.n_xl;
        let n_z = brick.layout.n_z;
        if n_il == 0 || n_xl == 0 || n_z < 3 {
            return 0;
        }
        if horizon.n_il != n_il || horizon.n_xl != n_xl {
            horizon.n_il = n_il;
            horizon.n_xl = n_xl;
            horizon.z_grid = CowVec::from_elem(f32::NAN, n_il * n_xl);
            horizon.confidence_grid.clear();
            horizon.provenance_grid.clear();
            horizon.termination_grid.clear();
            horizon.termination_ref_ids.clear();
            horizon.termination_labels.clear();
        } else if region.is_none() {
            horizon.z_grid.fill(f32::NAN);
            horizon.termination_labels.clear();
        }
        horizon.ensure_metadata_grids();
        if region.is_none() {
            horizon.confidence_grid.fill(f32::NAN);
            horizon.provenance_grid.fill(PickProvenance::Unpicked);
            horizon.termination_grid.fill(TerminationKind::None);
            horizon.termination_ref_ids.fill(0);
        }

        let reg = region
            .map(|r| r.clamped(n_il, n_xl, n_z))
            .unwrap_or(InterpGridRegion {
                il_min: 0,
                il_max: n_il - 1,
                xl_min: 0,
                xl_max: n_xl - 1,
                z_min: 0,
                z_max: n_z - 1,
                il_step: 1,
                xl_step: 1,
            });
        let z_lo_f = reg.z_min as f32;
        let z_hi_f = reg.z_max as f32;

        let in_mask = |il: usize, xl: usize| -> bool {
            il >= reg.il_min
                && il <= reg.il_max
                && xl >= reg.xl_min
                && xl <= reg.xl_max
                && polygon_mask
                    .is_none_or(|p| p.vertices.len() < 3 || p.contains_il_xl(il as f32, xl as f32))
        };

        if region.is_some() {
            for il in reg.il_min..=reg.il_max {
                for xl in reg.xl_min..=reg.xl_max {
                    if in_mask(il, xl) {
                        let flat = il * n_xl + xl;
                        horizon.z_grid[flat] = f32::NAN;
                        horizon.confidence_grid[flat] = f32::NAN;
                        horizon.provenance_grid[flat] = PickProvenance::Unpicked;
                        horizon.termination_grid[flat] = TerminationKind::None;
                        horizon.termination_ref_ids[flat] = 0;
                    }
                }
            }
        }

        let mut is_seed = vec![false; n_il * n_xl];
        let mut best_corr = vec![-2.0f32; n_il * n_xl];
        let mut finalized = vec![false; n_il * n_xl];
        let mut heap = BinaryHeap::new();
        let mut seed_templates: Vec<(usize, usize, f32, f32)> = Vec::new(); // (il, xl, z, amp)

        for seed in &horizon.seeds {
            if seed.il_idx < n_il && seed.xl_idx < n_xl && in_mask(seed.il_idx, seed.xl_idx) {
                let snapped = Self::snap_seed(brick, seed.il_idx, seed.xl_idx, seed.z_idx, cfg)
                    .clamp(z_lo_f, z_hi_f);
                let flat = seed.il_idx * n_xl + seed.xl_idx;
                horizon.z_grid[flat] = snapped;
                horizon.confidence_grid[flat] = 1.0;
                horizon.provenance_grid[flat] = PickProvenance::Seed;
                best_corr[flat] = 1.0;
                is_seed[flat] = true;
                let seed_amp = sample_linear(brick.trace(seed.il_idx, seed.xl_idx), snapped).abs();
                seed_templates.push((seed.il_idx, seed.xl_idx, snapped, seed_amp));
                heap.push(HeapNode {
                    corr: 1.0,
                    il: seed.il_idx,
                    xl: seed.xl_idx,
                    z_idx: snapped,
                });
            }
        }
        let seed_ref_amp = if seed_templates.is_empty() {
            0.0
        } else {
            let mut amps: Vec<f32> = seed_templates.iter().map(|s| s.3).collect();
            amps.sort_by(|a, b| a.total_cmp(b));
            amps[amps.len() / 2]
        };

        // Build dynamic 3D fault-mesh barrier so dipping fault planes block crossings at the
        // exact live tracked Z instead of a frozen seed elevation.
        let dyn_faults = if !faults.is_empty() {
            Some(crate::fault::DynamicFaultBarrier3D::from_faults(
                n_il, n_xl, faults,
            ))
        } else {
            None
        };

        let min_amp_ratio = constraints.map(|c| c.min_amp_ratio).unwrap_or(0.14);
        let max_amp_ratio = constraints.map(|c| c.max_amp_ratio).unwrap_or(7.0);
        let min_seed_amp_ratio = constraints.map(|c| c.min_seed_amp_ratio).unwrap_or(0.10);
        let min_seed_corr = constraints.map(|c| c.min_seed_correlation).unwrap_or(0.32);
        let min_sep = constraints
            .map(|c| c.min_separation_samples.max(0.75))
            .unwrap_or(2.0);

        // Build O(1) 3D exclusion occupancy grid for geobodies (salt/chaotic bodies) when supplied.
        let exclude_bodies = constraints.map(|c| c.exclude_geobodies).unwrap_or(&[]);
        let body_occ = GeobodyOccupancyGrid::build(n_il, n_xl, n_z, exclude_bodies);

        // 8-connected propagation (orthogonal + diagonal) prevents diagonal sawtooth dropouts.
        const DIRS8: [(isize, isize, f32); 8] = [
            (-1, 0, 0.0),
            (1, 0, 0.0),
            (0, -1, 0.0),
            (0, 1, 0.0),
            (-1, -1, 0.014),
            (-1, 1, 0.014),
            (1, -1, 0.014),
            (1, 1, 0.014),
        ];

        // Multi-pass confidence relaxation:
        // Pass 1 locks in the ultra-reliable skeleton; Pass 2 fills down to cfg.min_correlation;
        // Pass 3 bridges locally surrounded subtle dimming zones (>=3 coherent neighbors) without crossing faults.
        let t_skel = (cfg.min_correlation + 0.10).clamp(cfg.min_correlation, 0.90);
        let t_relax = (cfg.min_correlation - 0.14).max(0.46);
        let passes = [
            (t_skel, false),
            (cfg.min_correlation, false),
            (t_relax, true),
        ];

        for (pass_idx, &(thresh, guided_only)) in passes.iter().enumerate() {
            if pass_idx > 0 {
                // Re-seed frontier from all already-finalized cells that border an unfinalized cell.
                for il in reg.il_min..=reg.il_max {
                    for xl in reg.xl_min..=reg.xl_max {
                        let flat = il * n_xl + xl;
                        if !finalized[flat] {
                            continue;
                        }
                        let mut has_open_nb = false;
                        for &(di, dx, _) in &DIRS8 {
                            let ni = il as isize + di;
                            let nx = xl as isize + dx;
                            if ni >= 0
                                && nx >= 0
                                && ni < n_il as isize
                                && nx < n_xl as isize
                                && in_mask(ni as usize, nx as usize)
                                && !finalized[ni as usize * n_xl + nx as usize]
                            {
                                has_open_nb = true;
                                break;
                            }
                        }
                        if has_open_nb {
                            heap.push(HeapNode {
                                corr: best_corr[flat].max(0.5),
                                il,
                                xl,
                                z_idx: horizon.z_grid[flat],
                            });
                        }
                    }
                }
            }

            while let Some(node) = heap.pop() {
                let flat = node.il * n_xl + node.xl;
                if pass_idx == 0 {
                    if finalized[flat] || node.corr < best_corr[flat] - 1e-6 {
                        continue;
                    }
                    finalized[flat] = true;
                } else if !finalized[flat] {
                    if node.corr < best_corr[flat] - 1e-6 {
                        continue;
                    }
                    finalized[flat] = true;
                }

                let src_trc = brick.trace(node.il, node.xl);
                let z_int = (node.z_idx.round() as usize).min(n_z - 1);
                let (p_il, p_xl) = if let Some((dil, dxl)) = dip_volumes {
                    (
                        dil.get(node.il, node.xl, z_int),
                        dxl.get(node.il, node.xl, z_int),
                    )
                } else {
                    (0.0, 0.0)
                };

                for &(di, dx, diag_pen) in &DIRS8 {
                    let ni = node.il as isize + di;
                    let nx = node.xl as isize + dx;
                    if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                        continue;
                    }
                    let ni = ni as usize;
                    let nx = nx as usize;
                    if !in_mask(ni, nx) {
                        continue;
                    }
                    let nflat = ni * n_xl + nx;
                    if finalized[nflat] {
                        continue;
                    }

                    // Check already-picked neighbors around target (ni, nx) for multi-trace consistency!
                    let mut nb_zs = [0.0f32; 8];
                    let mut nb_cnt = 0usize;
                    for &(bi, bx, _) in &DIRS8 {
                        let qi = ni as isize + bi;
                        let qx = nx as isize + bx;
                        if qi >= 0 && qx >= 0 && qi < n_il as isize && qx < n_xl as isize {
                            let qz = horizon.z_grid[qi as usize * n_xl + qx as usize];
                            if qz.is_finite() {
                                nb_zs[nb_cnt] = qz;
                                nb_cnt += 1;
                            }
                        }
                    }

                    let mut z_pred = (node.z_idx + p_il * di as f32 + p_xl * dx as f32)
                        .clamp(z_lo_f, z_hi_f);

                    if guided_only {
                        // Conservative bridge pass: require >=3 coherent neighbors (never cross a fault cliff!)
                        if nb_cnt < 3 {
                            continue;
                        }
                        nb_zs[..nb_cnt].sort_by(|a, b| a.total_cmp(b));
                        let span = nb_zs[nb_cnt - 1] - nb_zs[0];
                        if span > cfg.max_fault_tear_samples * 0.65 {
                            continue;
                        }
                        let med = nb_zs[nb_cnt / 2];
                        z_pred = if dip_volumes.is_some() {
                            0.55 * z_pred + 0.45 * med
                        } else {
                            med
                        };
                    } else if nb_cnt >= 2 && dip_volumes.is_none() {
                        // Gentle multi-trace consensus predictor prevents single-trace drift
                        nb_zs[..nb_cnt].sort_by(|a, b| a.total_cmp(b));
                        let span = nb_zs[nb_cnt - 1] - nb_zs[0];
                        if span <= cfg.max_fault_tear_samples * 0.75 {
                            z_pred = 0.65 * z_pred + 0.35 * nb_zs[nb_cnt / 2];
                        }
                    }

                    // Dynamic 3D fault-plane crossing check at predicted live Z
                    if let Some(ref df) = dyn_faults
                        && let Some(fi) = df.segment_crosses_fault_3d(
                            [node.il as f32, node.xl as f32, node.z_idx],
                            [ni as f32, nx as f32, z_pred],
                        )
                    {
                        if !horizon.z_grid[nflat].is_finite() {
                            horizon.set_termination(
                                nflat,
                                TerminationKind::FaultCutoff,
                                Some(df.fault_name(fi)),
                            );
                        }
                        continue;
                    }

                    // Live discontinuity attribute gates (FaultLikelihood & Coherence)
                    let z_pred_i = (z_pred.round() as usize).min(n_z - 1);
                    if let Some(c) = constraints {
                        if let Some(fl) = c.fault_likelihood {
                            let fl_val = fl.get(ni, nx, z_pred_i);
                            if fl_val.is_finite() && fl_val > c.max_fault_likelihood {
                                if !horizon.z_grid[nflat].is_finite() {
                                    horizon.set_termination(
                                        nflat,
                                        TerminationKind::FaultCutoff,
                                        Some("Discontinuity"),
                                    );
                                }
                                continue;
                            }
                        }
                        if let Some(coh) = c.coherence {
                            let coh_val = coh.get(ni, nx, z_pred_i);
                            if coh_val.is_finite() && coh_val < c.min_coherence {
                                continue;
                            }
                        }
                        // O(1) exclusion check against interpreted 3D geobodies (salt/intrusive bodies)
                        if let Some(bname) = body_occ.body_name_at(ni, nx, z_pred_i) {
                            if !horizon.z_grid[nflat].is_finite() {
                                horizon.set_termination(
                                    nflat,
                                    TerminationKind::BodyContact,
                                    Some(bname),
                                );
                            }
                            continue;
                        }
                    }

                    let search_win = if guided_only {
                        (cfg.max_dip_samples / 2).clamp(1, 3)
                    } else if dip_volumes.is_some() {
                        (cfg.max_dip_samples / 2).clamp(2, 4)
                    } else {
                        let diag_extra = usize::from(di != 0 && dx != 0);
                        cfg.max_dip_samples + diag_extra
                    };

                    let dst_trc = brick.trace(ni, nx);
                    let Some((cand_z, raw_corr)) = find_best_correlated_event_bounded(
                        src_trc,
                        node.z_idx,
                        dst_trc,
                        z_pred,
                        search_win,
                        cfg.corr_half_window,
                        cfg.event,
                        min_amp_ratio,
                        max_amp_ratio,
                    ) else {
                        continue;
                    };

                    if cand_z < z_lo_f || cand_z > z_hi_f {
                        continue;
                    }
                    if (cand_z - z_pred).abs() > search_win as f32 + 0.75 {
                        continue;
                    }
                    // Reject sharp tear jumps so faults stay clean
                    if (cand_z - node.z_idx).abs() > cfg.max_fault_tear_samples {
                        continue;
                    }

                    // Re-verify dynamic 3D fault crossing at final candidate Z
                    if let Some(ref df) = dyn_faults
                        && let Some(fi) = df.segment_crosses_fault_3d(
                            [node.il as f32, node.xl as f32, node.z_idx],
                            [ni as f32, nx as f32, cand_z],
                        )
                    {
                        if !horizon.z_grid[nflat].is_finite() {
                            horizon.set_termination(
                                nflat,
                                TerminationKind::FaultCutoff,
                                Some(df.fault_name(fi)),
                            );
                        }
                        continue;
                    }

                    // Enforce stratigraphic upper/lower horizon bounds (erosional truncation, onlap, pinchout)
                    if let Some(c) = constraints {
                        let mut blocked_strat = false;
                        for &uh in c.upper_bounds {
                            if let Some(uz) = uh.get(ni, nx) {
                                if cand_z <= uz + min_sep {
                                    if !horizon.z_grid[nflat].is_finite() {
                                        let tkind = if uh.surface_kind == SurfaceKind::ErosionalUnconformity
                                        {
                                            TerminationKind::UnconformityTruncation
                                        } else {
                                            TerminationKind::StratigraphicPinchout
                                        };
                                        horizon.set_termination(nflat, tkind, Some(&uh.name));
                                    }
                                    blocked_strat = true;
                                    break;
                                }
                            }
                        }
                        if blocked_strat {
                            continue;
                        }
                        for &lh in c.lower_bounds {
                            if let Some(lz) = lh.get(ni, nx) {
                                if cand_z >= lz - min_sep {
                                    if !horizon.z_grid[nflat].is_finite() {
                                        let tkind = if lh.surface_kind.is_unconformity()
                                            || lh.surface_kind == SurfaceKind::Basement
                                        {
                                            TerminationKind::OnlapDownlap
                                        } else {
                                            TerminationKind::StratigraphicPinchout
                                        };
                                        horizon.set_termination(nflat, tkind, Some(&lh.name));
                                    }
                                    blocked_strat = true;
                                    break;
                                }
                            }
                        }
                        if blocked_strat {
                            continue;
                        }
                    }

                    // Seed-wavelet amplitude & template correlation guard: prevents multi-trace drift
                    // into dead noise, pinchouts, or fault-plane reflections.
                    if seed_ref_amp > 1e-6 && matches!(cfg.event, TrackEvent::Peak | TrackEvent::Trough) {
                        let cand_amp = sample_linear(dst_trc, cand_z).abs();
                        if cand_amp < seed_ref_amp * min_seed_amp_ratio {
                            continue;
                        }
                    }
                    if !seed_templates.is_empty() && min_seed_corr > 0.0 {
                        let mut best_seed_r = -1.0f32;
                        for &(si, sx, sz, _) in &seed_templates {
                            let r = local_waveform_correlation(
                                brick.trace(si, sx),
                                sz,
                                dst_trc,
                                cand_z,
                                cfg.corr_half_window,
                            );
                            if r > best_seed_r {
                                best_seed_r = r;
                            }
                        }
                        if best_seed_r < min_seed_corr {
                            continue;
                        }
                    }

                    let score = raw_corr - diag_pen;
                    if raw_corr >= thresh && score > best_corr[nflat] {
                        best_corr[nflat] = score;
                        horizon.z_grid[nflat] = cand_z;
                        horizon.confidence_grid[nflat] = raw_corr;
                        horizon.provenance_grid[nflat] = PickProvenance::Tracked;
                        horizon.termination_grid[nflat] = TerminationKind::None;
                        horizon.termination_ref_ids[nflat] = 0;
                        heap.push(HeapNode {
                            corr: score,
                            il: ni,
                            xl: nx,
                            z_idx: cand_z,
                        });
                    }
                }
            }
        }

        // Strip isolated single-trace cycle-skip spikes (3x3 MAD filter, fault-scarp safe).
        despike_horizon_grid(
            &mut horizon.z_grid,
            &is_seed,
            n_il,
            n_xl,
            &reg,
            polygon_mask,
            cfg.max_fault_tear_samples,
        );
        // Sync provenance for any cells cleared by despike.
        for idx in 0..(n_il * n_xl) {
            if !horizon.z_grid[idx].is_finite()
                && horizon.provenance_grid[idx] == PickProvenance::Tracked
            {
                horizon.provenance_grid[idx] = PickProvenance::Unpicked;
                horizon.confidence_grid[idx] = f32::NAN;
            }
        }

        // Automatically seal tiny conformable noise pinholes via fault-aware biharmonic
        // minimum curvature (strictly skips cells on or adjacent to geologic terminations!).
        // In geologically constrained mode, limit automatic sealing to 1-trace pinholes so larger
        // gaps go through `classify_horizon_terminations` + `heal_conformable_dropouts`.
        let pinhole_r = if constraints.is_some() { 1 } else { 3 };
        make_surface_biharmonic(
            horizon,
            faults,
            Some(reg),
            polygon_mask,
            cfg.max_fault_tear_samples,
            pinhole_r,
            0.25,
        );

        horizon.refresh_draped_amplitude(brick);
        horizon.pick_count()
    }

    /// Petrel-style **"Make Surface"** engine: fault-aware **Convergent Minimum Curvature /
    /// Tensioned Biharmonic Gridding (`∇⁴z = 0`)**.
    ///
    /// - Honors all existing picked control points strictly (`fixed = true`).
    /// - Respects explicit `FaultSurface` sticks AND horizon tear cliffs (`> max_fault_tear`)
    ///   as hard discontinuity barriers so faults never get bridged into stretched ramps.
    /// - Closes internal tracking holes up to `max_hole_radius` traces smoothly while preserving
    ///   exact dome/anticline curvature (zero crest flattening!).
    pub fn make_surface(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
        max_hole_radius: usize,
        snap_filled: bool,
    ) -> usize {
        // First strip isolated single-trace cycle skips before gridding
        let n_il = horizon.n_il;
        let n_xl = horizon.n_xl;
        let mut is_seed = vec![false; n_il * n_xl];
        for s in &horizon.seeds {
            if s.il_idx < n_il && s.xl_idx < n_xl {
                is_seed[s.il_idx * n_xl + s.xl_idx] = true;
            }
        }
        let full_reg = InterpGridRegion {
            il_min: 0,
            il_max: n_il.saturating_sub(1),
            xl_min: 0,
            xl_max: n_xl.saturating_sub(1),
            z_min: 0,
            z_max: brick.layout.n_z.saturating_sub(1),
            il_step: 1,
            xl_step: 1,
        };
        despike_horizon_grid(
            &mut horizon.z_grid,
            &is_seed,
            n_il,
            n_xl,
            &full_reg,
            None,
            cfg.max_fault_tear_samples,
        );

        let before: Vec<bool> = horizon.z_grid.iter().map(|v| v.is_finite()).collect();
        let filled = make_surface_biharmonic(
            horizon,
            faults,
            None,
            None,
            cfg.max_fault_tear_samples,
            max_hole_radius.max(1),
            0.22,
        );
        if snap_filled && filled > 0 {
            let max_z = brick.layout.n_z.saturating_sub(1) as f32;
            for il in 0..n_il.min(brick.layout.n_il) {
                for xl in 0..n_xl.min(brick.layout.n_xl) {
                    let idx = il * n_xl + xl;
                    if !before[idx] && horizon.z_grid[idx].is_finite() {
                        let z_est = horizon.z_grid[idx];
                        if let Some(snapped) =
                            find_event_near(brick.trace(il, xl), z_est, 2, cfg.event)
                            && (snapped - z_est).abs() <= 1.8
                        {
                            horizon.z_grid[idx] = snapped.clamp(0.0, max_z);
                        }
                    }
                }
            }
        }
        horizon.refresh_draped_amplitude(brick);
        horizon.pick_count()
    }

    /// Global **Dip-Guided Surface Solver** (`min Σ w_e ((z_j - z_i) - dip_e)² + λ Σ (z_s - z_seed)²`):
    /// integrates GST `dip_il` / `dip_xl` slopes across the entire survey anchored to `horizon.seeds`
    /// (plus any explicit fault barriers), producing a 100% hole-free, cycle-skip-free, structurally
    /// conformable surface even in noisy seismic!
    pub fn solve_surface_from_dip(
        brick: &VolumeBrick,
        dip_il: &VolumeBrick,
        dip_xl: &VolumeBrick,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        cfg: &TrackerConfig,
        snap_to_event: bool,
    ) -> usize {
        let n_il = brick.layout.n_il.min(dip_il.layout.n_il).min(dip_xl.layout.n_il);
        let n_xl = brick.layout.n_xl.min(dip_il.layout.n_xl).min(dip_xl.layout.n_xl);
        let n_z = brick.layout.n_z.min(dip_il.layout.n_z).min(dip_xl.layout.n_z);
        if n_il < 2 || n_xl < 2 || n_z < 3 || horizon.seeds.is_empty() {
            return horizon.pick_count();
        }
        if horizon.n_il != n_il || horizon.n_xl != n_xl {
            horizon.n_il = n_il;
            horizon.n_xl = n_xl;
            horizon.z_grid = CowVec::from_elem(f32::NAN, n_il * n_xl);
        }

        let mut pinned = vec![false; n_il * n_xl];
        let mut z_cur = vec![f32::NAN; n_il * n_xl];
        let mut seed_q = VecDeque::new();

        for s in &horizon.seeds {
            if s.il_idx < n_il && s.xl_idx < n_xl {
                let snapped = Self::snap_seed(brick, s.il_idx, s.xl_idx, s.z_idx, cfg)
                    .clamp(0.0, (n_z - 1) as f32);
                let idx = s.il_idx * n_xl + s.xl_idx;
                pinned[idx] = true;
                z_cur[idx] = snapped;
                seed_q.push_back((s.il_idx, s.xl_idx));
            }
        }
        if seed_q.is_empty() {
            return 0;
        }

        // Rasterize explicit fault surfaces as hard discontinuity barriers
        let fault_barriers = crate::fault::build_continuous_fault_barriers(
            n_il,
            n_xl,
            &z_cur,
            faults,
            cfg.max_fault_tear_samples,
            false,
        );
        let dyn_faults = crate::fault::DynamicFaultBarrier3D::from_faults(n_il, n_xl, faults);

        // Step 1: Dip-propagated BFS warm start strictly blocked by 3D fault barriers
        const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        while let Some((il, xl)) = seed_q.pop_front() {
            let z0 = z_cur[il * n_xl + xl];
            let z_i = (z0.round() as usize).min(n_z - 1);
            let pil = dip_il.get(il, xl, z_i).clamp(-3.5, 3.5);
            let pxl = dip_xl.get(il, xl, z_i).clamp(-3.5, 3.5);
            for &(di, dx) in &DIRS4 {
                let ni = il as isize + di;
                let nx = xl as isize + dx;
                if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                    continue;
                }
                let ni = ni as usize;
                let nx = nx as usize;
                let nidx = ni * n_xl + nx;
                if z_cur[nidx].is_finite() {
                    continue;
                }
                let z_next = (z0 + pil * di as f32 + pxl * dx as f32)
                    .clamp(0.0, (n_z - 1) as f32);
                if fault_barriers.is_wall(ni, nx)
                    || dyn_faults
                        .segment_crosses_fault_3d([il as f32, xl as f32, z0], [ni as f32, nx as f32, z_next])
                        .is_some()
                {
                    continue;
                }
                z_cur[nidx] = z_next;
                seed_q.push_back((ni, nx));
            }
        }

        // Step 2: Outer fixed-point dip refresh + Red-Black SOR weighted Poisson integration
        let omega = 1.62f32;
        let max_z = (n_z - 1) as f32;
        let outer_iters = 4usize;
        let inner_sweeps = (n_il.max(n_xl) / 2).clamp(28, 72);

        let mut p_il_grid = vec![0.0f32; n_il * n_xl];
        let mut p_xl_grid = vec![0.0f32; n_il * n_xl];
        let mut parity2: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
        for il in 0..n_il {
            for xl in 0..n_xl {
                let idx = il * n_xl + xl;
                if !pinned[idx] && z_cur[idx].is_finite() {
                    parity2[(il + xl) % 2].push((il, xl));
                }
            }
        }
        let mut updates: Vec<(usize, f32, f32)> = Vec::new();

        for _outer in 0..outer_iters {
            // Sample local GST dip along current evolving horizon Z in parallel per row
            p_il_grid
                .par_chunks_mut(n_xl)
                .zip(p_xl_grid.par_chunks_mut(n_xl))
                .enumerate()
                .for_each(|(il, (pi_row, px_row))| {
                    let row_off = il * n_xl;
                    for xl in 0..n_xl {
                        let zv = z_cur[row_off + xl];
                        if !zv.is_finite() {
                            continue;
                        }
                        let zi = (zv.round() as usize).min(n_z - 1);
                        pi_row[xl] = dip_il.get(il, xl, zi).clamp(-3.5, 3.5);
                        px_row[xl] = dip_xl.get(il, xl, zi).clamp(-3.5, 3.5);
                    }
                });

            let eval_cell = |buf: &[f32], il: usize, xl: usize| -> Option<(usize, f32, f32)> {
                let idx = il * n_xl + xl;
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                let p_i_c = p_il_grid[idx];
                let p_x_c = p_xl_grid[idx];
                let mut accum_nb = |ni: usize, nx: usize, p_nb: f32, p_c: f32, sign: f32| {
                    let nidx = ni * n_xl + nx;
                    if !buf[nidx].is_finite() {
                        return;
                    }
                    if fault_barriers.is_wall(il, xl)
                        || fault_barriers.is_wall(ni, nx)
                        || fault_barriers.segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                    {
                        return;
                    }
                    let dp = (p_nb - p_c).abs();
                    let w = 1.0 / (1.0 + dp * dp);
                    let p_mid = 0.5 * (p_nb + p_c);
                    num += w * (buf[nidx] + sign * p_mid);
                    den += w;
                };
                if il > 0 {
                    accum_nb(il - 1, xl, p_il_grid[(il - 1) * n_xl + xl], p_i_c, 1.0);
                }
                if il + 1 < n_il {
                    accum_nb(il + 1, xl, p_il_grid[(il + 1) * n_xl + xl], p_i_c, -1.0);
                }
                if xl > 0 {
                    accum_nb(il, xl - 1, p_xl_grid[il * n_xl + (xl - 1)], p_x_c, 1.0);
                }
                if xl + 1 < n_xl {
                    accum_nb(il, xl + 1, p_xl_grid[il * n_xl + (xl + 1)], p_x_c, -1.0);
                }
                if den > 1e-6 {
                    let old = buf[idx];
                    let target = (num / den).clamp(0.0, max_z);
                    let updated = (old + omega * (target - old)).clamp(0.0, max_z);
                    Some((idx, updated, (updated - old).abs()))
                } else {
                    None
                }
            };

            for _sweep in 0..inner_sweeps {
                let mut max_delta = 0.0f32;
                for cells in &parity2 {
                    if cells.len() >= 512 {
                        updates.clear();
                        updates.par_extend(
                            cells
                                .par_iter()
                                .filter_map(|&(il, xl)| eval_cell(&z_cur, il, xl)),
                        );
                        for &(idx, updated, delta) in &updates {
                            if delta > max_delta {
                                max_delta = delta;
                            }
                            z_cur[idx] = updated;
                        }
                    } else {
                        for &(il, xl) in cells {
                            if let Some((idx, updated, delta)) = eval_cell(&z_cur, il, xl) {
                                if delta > max_delta {
                                    max_delta = delta;
                                }
                                z_cur[idx] = updated;
                            }
                        }
                    }
                }
                if max_delta < 1e-3 {
                    break;
                }
            }
        }

        // Optional tight local seismic snap (clamped <= 1.5 samples so surface stays cycle-skip-free!)
        if snap_to_event {
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    if !pinned[idx] && z_cur[idx].is_finite() {
                        let z_est = z_cur[idx];
                        if let Some(snapped) =
                            find_event_near(brick.trace(il, xl), z_est, 2, cfg.event)
                            && (snapped - z_est).abs() <= 1.5
                        {
                            z_cur[idx] = snapped.clamp(0.0, max_z);
                        }
                    }
                }
            }
        }

        horizon.z_grid = z_cur.into();
        horizon.refresh_draped_amplitude(brick);
        horizon.pick_count()
    }

    /// Execute grid-constrained surface interpretation inside `region` (and optional `polygon_mask`).
    ///
    /// Supports:
    /// - [`GridInterpMode::Track`]: Best-first MPE (or dip-guided) tracking strictly inside `region` + optional polygon mask.
    /// - [`GridInterpMode::SnapWindow`]: Auto-picks the strongest Peak/Trough/Zero-Crossing inside `[z_min..=z_max]` on every grid node.
    /// - [`GridInterpMode::Interpolate`]: Harmonic Laplace infill from coarse grid picks/seeds across `region` (+ optional seismic snap).
    /// - [`GridInterpMode::Smooth`]: Localized 3x3 Gaussian smoothing strictly inside `region`.
    /// - [`GridInterpMode::Clear`]: Erases picks (`NaN`) strictly inside `region`.
    #[allow(clippy::too_many_arguments)]
    pub fn interpret_grid(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        region: InterpGridRegion,
        mode: GridInterpMode,
        cfg: &TrackerConfig,
        polygon_mask: Option<&Polygon3D>,
        dip_volumes: Option<(&VolumeBrick, &VolumeBrick)>,
        snap_after_interpolate: bool,
        smooth_passes: usize,
    ) -> GridInterpReport {
        Self::interpret_grid_with_faults(
            brick,
            horizon,
            &[],
            region,
            mode,
            cfg,
            polygon_mask,
            dip_volumes,
            snap_after_interpolate,
            smooth_passes,
        )
    }

    /// Fault-aware grid-constrained surface interpretation inside `region` (and optional `polygon_mask`).
    #[allow(clippy::too_many_arguments)]
    pub fn interpret_grid_with_faults(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        faults: &[crate::fault::FaultSurface],
        region: InterpGridRegion,
        mode: GridInterpMode,
        cfg: &TrackerConfig,
        polygon_mask: Option<&Polygon3D>,
        dip_volumes: Option<(&VolumeBrick, &VolumeBrick)>,
        snap_after_interpolate: bool,
        smooth_passes: usize,
    ) -> GridInterpReport {
        let n_il = brick.layout.n_il;
        let n_xl = brick.layout.n_xl;
        let n_z = brick.layout.n_z;
        if horizon.n_il != n_il || horizon.n_xl != n_xl {
            horizon.n_il = n_il;
            horizon.n_xl = n_xl;
            horizon.z_grid = CowVec::from_elem(f32::NAN, n_il * n_xl);
        }

        let reg = region.clamped(n_il, n_xl, n_z);
        let in_mask = |il: usize, xl: usize| -> bool {
            il >= reg.il_min
                && il <= reg.il_max
                && xl >= reg.xl_min
                && xl <= reg.xl_max
                && polygon_mask.is_none_or(|p| p.vertices.len() < 3 || p.contains_il_xl(il as f32, xl as f32))
        };
        let on_step = |il: usize, xl: usize| -> bool {
            ((il - reg.il_min) % reg.il_step == 0 || il == reg.il_max)
                && ((xl - reg.xl_min) % reg.xl_step == 0 || xl == reg.xl_max)
        };

        let mut total_cells = 0usize;
        for il in reg.il_min..=reg.il_max {
            for xl in reg.xl_min..=reg.xl_max {
                if in_mask(il, xl) {
                    total_cells += 1;
                }
            }
        }

        match mode {
            GridInterpMode::Clear => {
                for il in reg.il_min..=reg.il_max {
                    for xl in reg.xl_min..=reg.xl_max {
                        if in_mask(il, xl) {
                            horizon.z_grid[il * n_xl + xl] = f32::NAN;
                        }
                    }
                }
                horizon.seeds.retain(|s| !in_mask(s.il_idx, s.xl_idx));
            }
            GridInterpMode::SnapWindow => {
                // OpendTect-style continuous-reflector window picking: pick the strongest laterally
                // correlated seed inside [z_min..=z_max] and track the continuous reflector along
                // the seismic dip trend rather than independently snapping noisy per-trace peaks!
                let mut best_seed: Option<(f32, usize, usize, f32)> = None;
                let step_scan = ((reg.il_max - reg.il_min + 1).max(reg.xl_max - reg.xl_min + 1) / 16).max(1);
                for il in (reg.il_min..=reg.il_max).step_by(step_scan) {
                    for xl in (reg.xl_min..=reg.xl_max).step_by(step_scan) {
                        if !in_mask(il, xl) {
                            continue;
                        }
                        let trc = brick.trace(il, xl);
                        let Some(z) = find_strongest_event_in_window(trc, reg.z_min, reg.z_max, cfg.event)
                        else {
                            continue;
                        };
                        let amp = trc[(z.round() as usize).min(n_z - 1)].abs();
                        // Score by amplitude × local neighbor waveform correlation (favors continuous reflectors!)
                        let mut nb_corr = 0.0f32;
                        let mut nb_c = 0.0f32;
                        for &(di, dx) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let qi = il as isize + di;
                            let qx = xl as isize + dx;
                            if qi >= 0 && qx >= 0 && (qi as usize) < n_il && (qx as usize) < n_xl {
                                let ntrc = brick.trace(qi as usize, qx as usize);
                                let r = local_waveform_correlation(trc, z, ntrc, z, cfg.corr_half_window);
                                nb_corr += r.max(0.0);
                                nb_c += 1.0;
                            }
                        }
                        let continuity = if nb_c > 0.0 { nb_corr / nb_c } else { 0.5 };
                        let sc = amp * (0.25 + continuity);
                        if best_seed.is_none_or(|(bs, _, _, _)| sc > bs) {
                            best_seed = Some((sc, il, xl, z));
                        }
                    }
                }
                if let Some((_, si, sx, sz)) = best_seed {
                    horizon.seeds.push(SeedPoint {
                        il_idx: si,
                        xl_idx: sx,
                        z_idx: sz,
                    });
                    Self::track_multipass_internal(
                        brick,
                        dip_volumes,
                        horizon,
                        faults,
                        cfg,
                        Some(reg),
                        polygon_mask,
                        None,
                    );
                }
                // Fill remaining coarse lattice nodes only if completely untouched and on grid step
                if reg.il_step > 1 || reg.xl_step > 1 {
                    for il in reg.il_min..=reg.il_max {
                        for xl in reg.xl_min..=reg.xl_max {
                            if in_mask(il, xl) && !on_step(il, xl) {
                                horizon.z_grid[il * n_xl + xl] = f32::NAN;
                            }
                        }
                    }
                }
                if smooth_passes > 0 {
                    apply_local_smooth(horizon, &reg, polygon_mask, smooth_passes);
                }
            }
            GridInterpMode::Track => {
                // Ensure at least one seed exists inside the target region.
                let has_seed_in_mask = horizon
                    .seeds
                    .iter()
                    .any(|s| in_mask(s.il_idx, s.xl_idx));
                if !has_seed_in_mask {
                    let mid_il = (reg.il_min + reg.il_max) / 2;
                    let mid_xl = (reg.xl_min + reg.xl_max) / 2;
                    let mut chosen: Option<(usize, usize)> = None;
                    if in_mask(mid_il, mid_xl) {
                        chosen = Some((mid_il, mid_xl));
                    } else {
                        'find_cell: for il in reg.il_min..=reg.il_max {
                            for xl in reg.xl_min..=reg.xl_max {
                                if in_mask(il, xl) {
                                    chosen = Some((il, xl));
                                    break 'find_cell;
                                }
                            }
                        }
                    }
                    if let Some((si, sx)) = chosen {
                        let trc = brick.trace(si, sx);
                        let z = find_strongest_event_in_window(trc, reg.z_min, reg.z_max, cfg.event)
                            .unwrap_or(0.5 * (reg.z_min + reg.z_max) as f32);
                        horizon.seeds.push(SeedPoint {
                            il_idx: si,
                            xl_idx: sx,
                            z_idx: z,
                        });
                    }
                }

                Self::track_multipass_internal(
                    brick,
                    dip_volumes,
                    horizon,
                    faults,
                    cfg,
                    Some(reg),
                    polygon_mask,
                    None,
                );

                // If coarse grid spacing was requested, decimate picks inside region to the grid lattice.
                if reg.il_step > 1 || reg.xl_step > 1 {
                    for il in reg.il_min..=reg.il_max {
                        for xl in reg.xl_min..=reg.xl_max {
                            if in_mask(il, xl) && !on_step(il, xl) {
                                horizon.z_grid[il * n_xl + xl] = f32::NAN;
                            }
                        }
                    }
                }
                if smooth_passes > 0 {
                    apply_local_smooth(horizon, &reg, polygon_mask, smooth_passes);
                }
            }
            GridInterpMode::Interpolate | GridInterpMode::MakeSurface => {
                // Ensure any explicit seeds inside the region are materialized as pinned control picks.
                for seed in &horizon.seeds {
                    if in_mask(seed.il_idx, seed.xl_idx)
                        && !horizon.z_grid[seed.il_idx * n_xl + seed.xl_idx].is_finite()
                    {
                        horizon.z_grid[seed.il_idx * n_xl + seed.xl_idx] =
                            seed.z_idx.clamp(reg.z_min as f32, reg.z_max as f32);
                    }
                }

                let before: Vec<bool> = horizon.z_grid.iter().map(|v| v.is_finite()).collect();
                let max_radius = if matches!(mode, GridInterpMode::MakeSurface) {
                    (reg.il_max - reg.il_min).max(reg.xl_max - reg.xl_min).clamp(16, 64)
                } else {
                    (reg.il_max - reg.il_min + reg.xl_max - reg.xl_min).max(32)
                };

                // OpendTect-style Dip-Guided Seismic-Trend Residual Minimum Curvature when seismic/dip
                // is available; honors fault barriers & locks onto continuous reflectors!
                let dummy_survey = seis_core::SurvInfo {
                    name: "GridRegion".into(),
                    inline: seis_core::RangeStep::new(0, n_il.saturating_sub(1) as i32, 1),
                    crossline: seis_core::RangeStep::new(0, n_xl.saturating_sub(1) as i32, 1),
                    z: seis_core::ZRange::new(0.0, 1.0, n_z),
                    z_domain: seis_core::ZDomain::TimeMs,
                    origin_xy: [0.0, 0.0],
                    inline_bin_size: 25.0,
                    crossline_bin_size: 25.0,
                    azimuth_deg: 0.0,
                };
                let region_poly = if polygon_mask.is_some() {
                    None
                } else if reg.il_min > 0
                    || reg.xl_min > 0
                    || reg.il_max + 1 < n_il
                    || reg.xl_max + 1 < n_xl
                {
                    let mut rp = Polygon3D::new("GridBox", "Mask", [1.0, 1.0, 1.0, 1.0]);
                    rp.vertices = vec![
                        [reg.il_min as f32 - 0.5, reg.xl_min as f32 - 0.5, 0.0],
                        [reg.il_max as f32 + 0.5, reg.xl_min as f32 - 0.5, 0.0],
                        [reg.il_max as f32 + 0.5, reg.xl_max as f32 + 0.5, 0.0],
                        [reg.il_min as f32 - 0.5, reg.xl_max as f32 + 0.5, 0.0],
                    ];
                    rp.closed = true;
                    Some(rp)
                } else {
                    None
                };
                let grid_cfg = crate::gridding::HorizonGridConfig {
                    algorithm: crate::gridding::GridAlgorithm::DipGuidedTrend,
                    scope: crate::gridding::GridScope::BoundingBox,
                    max_hole_size: None,
                    max_search_radius: max_radius as f32,
                    tension: 0.22,
                    respect_faults: true,
                    max_fault_tear: cfg.max_fault_tear_samples,
                    despike_before: false,
                    smooth_passes: 0,
                    follow_seismic_trend: true,
                    snap_to_seismic: snap_after_interpolate,
                    snap_event: cfg.event,
                    min_reflector_corr: (cfg.min_correlation - 0.12).clamp(0.42, 0.85),
                    ..Default::default()
                };
                let trend_in = crate::gridding::SeismicTrendInputs {
                    seismic: Some(brick),
                    dip_il: dip_volumes.map(|(di, _)| di),
                    dip_xl: dip_volumes.map(|(_, dx)| dx),
                    coherence: None,
                };
                if crate::gridding::grid_horizon_seismic_guided(
                    horizon,
                    &dummy_survey,
                    faults,
                    polygon_mask.or(region_poly.as_ref()),
                    trend_in,
                    &grid_cfg,
                    None,
                    None,
                )
                .is_err()
                {
                    make_surface_biharmonic(
                        horizon,
                        faults,
                        Some(reg),
                        polygon_mask,
                        cfg.max_fault_tear_samples,
                        max_radius,
                        0.22,
                    );
                }
                let _ = before;
                // Keep picks strictly inside requested Z window
                let z_lo_f = reg.z_min as f32;
                let z_hi_f = reg.z_max as f32;
                for il in reg.il_min..=reg.il_max {
                    for xl in reg.xl_min..=reg.xl_max {
                        let idx = il * n_xl + xl;
                        if in_mask(il, xl) && horizon.z_grid[idx].is_finite() {
                            horizon.z_grid[idx] = horizon.z_grid[idx].clamp(z_lo_f, z_hi_f);
                        }
                    }
                }
                if smooth_passes > 0 {
                    apply_local_smooth(horizon, &reg, polygon_mask, smooth_passes);
                }
                horizon.refresh_draped_amplitude(brick);
            }
            GridInterpMode::DipSurface => {
                if let Some((dil, dxl)) = dip_volumes {
                    Self::solve_surface_from_dip(
                        brick,
                        dil,
                        dxl,
                        horizon,
                        faults,
                        cfg,
                        snap_after_interpolate,
                    );
                } else {
                    // Graceful fallback to biharmonic MakeSurface if dip volumes are not provided
                    make_surface_biharmonic(
                        horizon,
                        faults,
                        Some(reg),
                        polygon_mask,
                        cfg.max_fault_tear_samples,
                        48,
                        0.22,
                    );
                }
                if smooth_passes > 0 {
                    apply_local_smooth(horizon, &reg, polygon_mask, smooth_passes);
                }
                horizon.refresh_draped_amplitude(brick);
            }
            GridInterpMode::Smooth => {
                apply_local_smooth(horizon, &reg, polygon_mask, smooth_passes.max(1));
                horizon.refresh_draped_amplitude(brick);
            }
        }

        // Summarize coverage & Z statistics inside the selected grid region
        let mut picked_in_grid = 0usize;
        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;
        let mut z_sum = 0.0f64;
        for il in reg.il_min..=reg.il_max {
            for xl in reg.xl_min..=reg.xl_max {
                if !in_mask(il, xl) {
                    continue;
                }
                let v = horizon.z_grid[il * n_xl + xl];
                if v.is_finite() {
                    picked_in_grid += 1;
                    z_lo = z_lo.min(v);
                    z_hi = z_hi.max(v);
                    z_sum += v as f64;
                }
            }
        }
        let coverage_pct = if total_cells > 0 {
            (picked_in_grid as f32 / total_cells as f32) * 100.0
        } else {
            0.0
        };

        GridInterpReport {
            mode: mode.as_str().to_string(),
            picked_in_grid,
            total_grid_cells: total_cells,
            coverage_pct,
            total_horizon_picks: horizon.pick_count(),
            z_min_picked: (picked_in_grid > 0).then_some(z_lo),
            z_max_picked: (picked_in_grid > 0).then_some(z_hi),
            z_mean_picked: (picked_in_grid > 0).then_some((z_sum / picked_in_grid as f64) as f32),
            il_range: [reg.il_min, reg.il_max],
            xl_range: [reg.xl_min, reg.xl_max],
            z_range: [reg.z_min, reg.z_max],
            il_step: reg.il_step,
            xl_step: reg.xl_step,
            polygon_mask: polygon_mask.map(|p| p.name.clone()),
        }
    }
}

/// Selected 3D grid region & line step spacing for localized surface interpretation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterpGridRegion {
    pub il_min: usize,
    pub il_max: usize,
    pub xl_min: usize,
    pub xl_max: usize,
    pub z_min: usize,
    pub z_max: usize,
    #[serde(default = "default_step_one")]
    pub il_step: usize,
    #[serde(default = "default_step_one")]
    pub xl_step: usize,
}

fn default_step_one() -> usize {
    1
}

impl InterpGridRegion {
    pub fn full_survey(survey: &SurvInfo) -> Self {
        Self {
            il_min: 0,
            il_max: survey.n_il().saturating_sub(1),
            xl_min: 0,
            xl_max: survey.n_xl().saturating_sub(1),
            z_min: 0,
            z_max: survey.n_z().saturating_sub(1),
            il_step: 1,
            xl_step: 1,
        }
    }

    pub fn from_polygon(poly: &Polygon3D, survey: &SurvInfo, z_pad: usize) -> Option<Self> {
        let (il_b, xl_b, z_b) = poly.grid_bounds()?;
        let n_il = survey.n_il().saturating_sub(1);
        let n_xl = survey.n_xl().saturating_sub(1);
        let n_z = survey.n_z().saturating_sub(1);
        let z0 = (z_b[0].floor().max(0.0) as usize).saturating_sub(z_pad).min(n_z);
        let z1 = ((z_b[1].ceil().max(0.0) as usize) + z_pad).min(n_z);
        Some(Self {
            il_min: (il_b[0].floor().max(0.0) as usize).min(n_il),
            il_max: (il_b[1].ceil().max(0.0) as usize).min(n_il),
            xl_min: (xl_b[0].floor().max(0.0) as usize).min(n_xl),
            xl_max: (xl_b[1].ceil().max(0.0) as usize).min(n_xl),
            z_min: z0,
            z_max: z1.max(z0),
            il_step: 1,
            xl_step: 1,
        })
    }

    pub fn clamped(self, n_il: usize, n_xl: usize, n_z: usize) -> Self {
        let max_il = n_il.saturating_sub(1);
        let max_xl = n_xl.saturating_sub(1);
        let max_z = n_z.saturating_sub(1);
        let il_min = self.il_min.min(self.il_max).min(max_il);
        let il_max = self.il_max.max(self.il_min).min(max_il);
        let xl_min = self.xl_min.min(self.xl_max).min(max_xl);
        let xl_max = self.xl_max.max(self.xl_min).min(max_xl);
        let z_min = self.z_min.min(self.z_max).min(max_z);
        let z_max = self.z_max.max(self.z_min).min(max_z);
        Self {
            il_min,
            il_max,
            xl_min,
            xl_max,
            z_min,
            z_max,
            il_step: self.il_step.max(1),
            xl_step: self.xl_step.max(1),
        }
    }
}

/// Grid-based surface interpretation operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GridInterpMode {
    Track,
    SnapWindow,
    Interpolate,
    MakeSurface,
    DipSurface,
    Smooth,
    Clear,
}

impl GridInterpMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "track" | "autotrack" | "mpe" => Some(Self::Track),
            "snap" | "snap_window" | "window" | "event" => Some(Self::SnapWindow),
            "interpolate" | "infill" | "grid_interp" => Some(Self::Interpolate),
            "make_surface" | "surface" | "biharmonic" | "min_curvature" => Some(Self::MakeSurface),
            "dip_surface" | "dip_solve" | "global_dip" => Some(Self::DipSurface),
            "smooth" => Some(Self::Smooth),
            "clear" | "erase" => Some(Self::Clear),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Track => "track",
            Self::SnapWindow => "snap_window",
            Self::Interpolate => "interpolate",
            Self::MakeSurface => "make_surface",
            Self::DipSurface => "dip_surface",
            Self::Smooth => "smooth",
            Self::Clear => "clear",
        }
    }
}

/// Quantitative report returned after grid-based surface interpretation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridInterpReport {
    pub mode: String,
    pub picked_in_grid: usize,
    pub total_grid_cells: usize,
    pub coverage_pct: f32,
    pub total_horizon_picks: usize,
    pub z_min_picked: Option<f32>,
    pub z_max_picked: Option<f32>,
    pub z_mean_picked: Option<f32>,
    pub il_range: [usize; 2],
    pub xl_range: [usize; 2],
    pub z_range: [usize; 2],
    pub il_step: usize,
    pub xl_step: usize,
    pub polygon_mask: Option<String>,
}

fn find_strongest_event_in_window(
    trc: &[f32],
    z_min: usize,
    z_max: usize,
    event: TrackEvent,
) -> Option<f32> {
    let n = trc.len();
    if n < 3 {
        return None;
    }
    let lo = z_min.max(1).min(n - 2);
    let hi = z_max.max(lo).min(n - 2);

    let mut best_z: Option<f32> = None;
    let mut best_score = f32::NEG_INFINITY;

    match event {
        TrackEvent::Peak => {
            for z in lo..=hi {
                let (v0, v1, v2) = (trc[z - 1], trc[z], trc[z + 1]);
                if v1 >= v0 && v1 >= v2 && v1 > best_score {
                    best_score = v1;
                    best_z = Some(parabolic_peak(z, v0, v1, v2));
                }
            }
        }
        TrackEvent::Trough => {
            for z in lo..=hi {
                let (v0, v1, v2) = (trc[z - 1], trc[z], trc[z + 1]);
                if v1 <= v0 && v1 <= v2 && (-v1) > best_score {
                    best_score = -v1;
                    best_z = Some(parabolic_peak(z, -v0, -v1, -v2));
                }
            }
        }
        TrackEvent::ZeroCrossingPosNeg => {
            for z in lo..=hi {
                let (v0, v1) = (trc[z], trc[z + 1]);
                if v0 >= 0.0 && v1 < 0.0 {
                    let slope = v0 - v1;
                    if slope > best_score {
                        best_score = slope;
                        best_z = Some(z as f32 + v0 / slope.max(1e-6));
                    }
                }
            }
        }
        TrackEvent::ZeroCrossingNegPos => {
            for z in lo..=hi {
                let (v0, v1) = (trc[z], trc[z + 1]);
                if v0 <= 0.0 && v1 > 0.0 {
                    let slope = v1 - v0;
                    if slope > best_score {
                        best_score = slope;
                        best_z = Some(z as f32 + (-v0) / slope.max(1e-6));
                    }
                }
            }
        }
    }
    best_z
}

fn apply_local_smooth(
    horizon: &mut Horizon3D,
    reg: &InterpGridRegion,
    polygon_mask: Option<&Polygon3D>,
    passes: usize,
) {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let in_mask = |il: usize, xl: usize| -> bool {
        il >= reg.il_min
            && il <= reg.il_max
            && xl >= reg.xl_min
            && xl <= reg.xl_max
            && polygon_mask.is_none_or(|p| p.vertices.len() < 3 || p.contains_il_xl(il as f32, xl as f32))
    };

    for _ in 0..passes {
        let prev = horizon.z_grid.clone();
        for il in reg.il_min..=reg.il_max {
            for xl in reg.xl_min..=reg.xl_max {
                if !in_mask(il, xl) {
                    continue;
                }
                let center = prev[il * n_xl + xl];
                if !center.is_finite() {
                    continue;
                }
                let mut sum = 4.0 * center;
                let mut wsum = 4.0f32;
                for di in -1isize..=1 {
                    let ni = il as isize + di;
                    if ni < 0 || ni >= n_il as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if di == 0 && dx == 0 {
                            continue;
                        }
                        let nx = xl as isize + dx;
                        if nx < 0 || nx >= n_xl as isize {
                            continue;
                        }
                        let v = prev[ni as usize * n_xl + nx as usize];
                        if v.is_finite() {
                            let w = if di == 0 || dx == 0 { 2.0 } else { 1.0 };
                            sum += w * v;
                            wsum += w;
                        }
                    }
                }
                horizon.z_grid[il * n_xl + xl] = sum / wsum;
            }
        }
    }
}

fn find_event_near(
    trc: &[f32],
    center_z: f32,
    half_win: usize,
    event: TrackEvent,
) -> Option<f32> {
    let n = trc.len();
    if n < 3 {
        return None;
    }
    let c = center_z.round().clamp(1.0, (n - 2) as f32) as usize;
    let lo = c.saturating_sub(half_win).max(1);
    let hi = (c + half_win).min(n - 2);

    let mut best_z: Option<f32> = None;
    let mut best_dist = f32::INFINITY;

    match event {
        TrackEvent::Peak => {
            for z in lo..=hi {
                let v0 = trc[z - 1];
                let v1 = trc[z];
                let v2 = trc[z + 1];
                if v1 >= v0 && v1 >= v2 && v1 > 0.0 {
                    let refined = parabolic_peak(z, v0, v1, v2);
                    let dist = (refined - center_z).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_z = Some(refined);
                    }
                }
            }
        }
        TrackEvent::Trough => {
            for z in lo..=hi {
                let v0 = trc[z - 1];
                let v1 = trc[z];
                let v2 = trc[z + 1];
                if v1 <= v0 && v1 <= v2 && v1 < 0.0 {
                    let refined = parabolic_peak(z, -v0, -v1, -v2);
                    let dist = (refined - center_z).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_z = Some(refined);
                    }
                }
            }
        }
        TrackEvent::ZeroCrossingPosNeg => {
            for z in lo..=hi {
                let v0 = trc[z];
                let v1 = trc[z + 1];
                if v0 >= 0.0 && v1 < 0.0 {
                    let frac = v0 / (v0 - v1).max(1e-6);
                    let refined = z as f32 + frac;
                    let dist = (refined - center_z).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_z = Some(refined);
                    }
                }
            }
        }
        TrackEvent::ZeroCrossingNegPos => {
            for z in lo..=hi {
                let v0 = trc[z];
                let v1 = trc[z + 1];
                if v0 <= 0.0 && v1 > 0.0 {
                    let frac = (-v0) / (v1 - v0).max(1e-6);
                    let refined = z as f32 + frac;
                    let dist = (refined - center_z).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_z = Some(refined);
                    }
                }
            }
        }
    }
    best_z
}

#[inline]
fn parabolic_peak(z: usize, v0: f32, v1: f32, v2: f32) -> f32 {
    let denom = v0 - 2.0 * v1 + v2;
    if denom.abs() < 1e-7 {
        return z as f32;
    }
    let delta = (0.5 * (v0 - v2) / denom).clamp(-0.5, 0.5);
    z as f32 + delta
}

#[inline]
fn sample_linear(trc: &[f32], z: f32) -> f32 {
    let z = z.clamp(0.0, (trc.len() - 1) as f32);
    let i0 = z.floor() as usize;
    let i1 = (i0 + 1).min(trc.len() - 1);
    let f = z - i0 as f32;
    trc[i0] * (1.0 - f) + trc[i1] * f
}

/// Zero-mean normalized Pearson waveform correlation across `[-half_win..=half_win]`.
/// Rejects flat/DC-biased and dead traces (returns `0.0` when variance vanishes).
fn local_waveform_correlation(
    trc_a: &[f32],
    za: f32,
    trc_b: &[f32],
    zb: f32,
    half_win: usize,
) -> f32 {
    let hw = half_win as isize;
    let count = (2 * hw + 1) as f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for k in -hw..=hw {
        sum_a += sample_linear(trc_a, za + k as f32) as f64;
        sum_b += sample_linear(trc_b, zb + k as f32) as f64;
    }
    let mean_a = sum_a / count;
    let mean_b = sum_b / count;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for k in -hw..=hw {
        let va = sample_linear(trc_a, za + k as f32) as f64 - mean_a;
        let vb = sample_linear(trc_b, zb + k as f32) as f64 - mean_b;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-9 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Cross-correlation-lag-first seismic event picker with scale-aware amplitude floor and
/// parent-to-child amplitude ratio bounds so dimmed noise / pinchout traces are rejected.
#[allow(clippy::too_many_arguments)]
fn find_best_correlated_event_bounded(
    src_trc: &[f32],
    src_z: f32,
    dst_trc: &[f32],
    pred_z: f32,
    half_win: usize,
    corr_hw: usize,
    event: TrackEvent,
    min_amp_ratio: f32,
    max_amp_ratio: f32,
) -> Option<(f32, f32)> {
    let n = dst_trc.len();
    if n < 3 {
        return None;
    }
    let c = pred_z.round().clamp(1.0, (n - 2) as f32) as usize;
    let lo = c.saturating_sub(half_win).max(1);
    let hi = (c + half_win).min(n - 2);
    let src_amp = sample_linear(src_trc, src_z).abs();

    // Compute local RMS of source window so amplitude floor scales cleanly with SEG-Y units.
    let hw = corr_hw as isize;
    let mut sq = 0.0f64;
    for k in -hw..=hw {
        let v = sample_linear(src_trc, src_z + k as f32) as f64;
        sq += v * v;
    }
    let src_rms = (sq / (2 * hw + 1) as f64).sqrt() as f32;
    let min_amp = (src_amp * min_amp_ratio)
        .max(src_rms * 0.12)
        .max(1e-6);
    let max_amp = if src_amp > 1e-6 {
        src_amp * max_amp_ratio
    } else {
        f32::INFINITY
    };

    let mut best: Option<(f32, f32, f32)> = None; // (score, cand_z, raw_corr)
    let mut consider = |cand_z: f32| {
        let corr = local_waveform_correlation(src_trc, src_z, dst_trc, cand_z, corr_hw);
        let dist = (cand_z - pred_z).abs();
        let score = corr - 0.018 * dist;
        if best.is_none_or(|(bs, _, _)| score > bs) {
            best = Some((score, cand_z, corr));
        }
    };

    match event {
        TrackEvent::Peak => {
            for z in lo..=hi {
                let (v0, v1, v2) = (dst_trc[z - 1], dst_trc[z], dst_trc[z + 1]);
                if v1 >= v0 && v1 >= v2 && v1 > min_amp && v1 <= max_amp {
                    consider(parabolic_peak(z, v0, v1, v2));
                }
            }
        }
        TrackEvent::Trough => {
            for z in lo..=hi {
                let (v0, v1, v2) = (dst_trc[z - 1], dst_trc[z], dst_trc[z + 1]);
                let mag = -v1;
                if v1 <= v0 && v1 <= v2 && mag > min_amp && mag <= max_amp {
                    consider(parabolic_peak(z, -v0, -v1, -v2));
                }
            }
        }
        TrackEvent::ZeroCrossingPosNeg => {
            let min_slope = (src_rms * 0.10).max(1e-6);
            for z in lo..=hi {
                let (v0, v1) = (dst_trc[z], dst_trc[z + 1]);
                if v0 >= 0.0 && v1 < 0.0 && (v0 - v1) >= min_slope {
                    let frac = v0 / (v0 - v1).max(1e-6);
                    consider(z as f32 + frac);
                }
            }
        }
        TrackEvent::ZeroCrossingNegPos => {
            let min_slope = (src_rms * 0.10).max(1e-6);
            for z in lo..=hi {
                let (v0, v1) = (dst_trc[z], dst_trc[z + 1]);
                if v0 <= 0.0 && v1 > 0.0 && (v1 - v0) >= min_slope {
                    let frac = (-v0) / (v1 - v0).max(1e-6);
                    consider(z as f32 + frac);
                }
            }
        }
    }
    best.map(|(_, z, corr)| (z, corr))
}

/// 3x3 MAD (Median Absolute Deviation) despiker that removes isolated single-trace cycle skips
/// without touching explicit seeds or genuine fault scarps.
pub fn despike_horizon_grid(
    z_grid: &mut [f32],
    is_seed: &[bool],
    n_il: usize,
    n_xl: usize,
    reg: &InterpGridRegion,
    polygon_mask: Option<&Polygon3D>,
    max_tear: f32,
) -> usize {
    if n_il < 3 || n_xl < 3 {
        return 0;
    }
    let snapshot = z_grid.to_vec();
    let fixed_cnt = AtomicUsize::new(0);
    let scarp_mad_cap = (max_tear * 0.38).max(0.6);

    z_grid
        .par_chunks_mut(n_xl)
        .enumerate()
        .for_each(|(il, row)| {
            if il < reg.il_min || il > reg.il_max {
                return;
            }
            let mut local_fixed = 0usize;
            for xl in reg.xl_min..=reg.xl_max {
                let idx = il * n_xl + xl;
                if is_seed.get(idx).copied().unwrap_or(false) {
                    continue;
                }
                let zc = snapshot[idx];
                if !zc.is_finite() {
                    continue;
                }
                if polygon_mask
                    .is_some_and(|p| p.vertices.len() >= 3 && !p.contains_il_xl(il as f32, xl as f32))
                {
                    continue;
                }
                let mut nbs = [0.0f32; 8];
                let mut cnt = 0usize;
                for di in -1isize..=1 {
                    let ni = il as isize + di;
                    if ni < 0 || ni >= n_il as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if di == 0 && dx == 0 {
                            continue;
                        }
                        let nx = xl as isize + dx;
                        if nx < 0 || nx >= n_xl as isize {
                            continue;
                        }
                        let v = snapshot[ni as usize * n_xl + nx as usize];
                        if v.is_finite() {
                            nbs[cnt] = v;
                            cnt += 1;
                        }
                    }
                }
                if cnt < 4 {
                    continue;
                }
                nbs[..cnt].sort_by(|a, b| a.total_cmp(b));
                let med = nbs[cnt / 2];
                let mut devs = [0.0f32; 8];
                for k in 0..cnt {
                    devs[k] = (nbs[k] - med).abs();
                }
                devs[..cnt].sort_by(|a, b| a.total_cmp(b));
                let mad = devs[cnt / 2];
                if mad <= scarp_mad_cap && (zc - med).abs() > (mad * 3.2).max(1.5) {
                    row[xl] = med;
                    local_fixed += 1;
                }
            }
            if local_fixed > 0 {
                fixed_cnt.fetch_add(local_fixed, AtomicOrdering::Relaxed);
            }
        });
    fixed_cnt.load(AtomicOrdering::Relaxed)
}

/// Petrel-style Fault-Aware **Convergent Minimum Curvature / Tensioned Biharmonic Gridding (`∇⁴z = 0`)**:
///
/// Uses the Smith & Wessel (1990) 13-point tensioned biharmonic stencil with Red-Black SOR:
/// - Preserves dome/anticline curvature accurately (unlike flat Laplace averaging).
/// - Keeps all originally picked traces strictly pinned (`fixed = true`).
/// - Respects fault barriers and bounds fill strictly to holes within `max_hole_radius` of valid picks.
/// Returns the number of newly filled cells.
pub fn make_surface_biharmonic(
    horizon: &mut Horizon3D,
    faults: &[crate::fault::FaultSurface],
    region: Option<InterpGridRegion>,
    polygon_mask: Option<&Polygon3D>,
    max_tear: f32,
    max_hole_radius: usize,
    tension: f32,
) -> usize {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    if n_il < 2 || n_xl < 2 || max_hole_radius == 0 {
        return 0;
    }

    let reg = region.unwrap_or(InterpGridRegion {
        il_min: 0,
        il_max: n_il - 1,
        xl_min: 0,
        xl_max: n_xl - 1,
        z_min: 0,
        z_max: usize::MAX,
        il_step: 1,
        xl_step: 1,
    });
    let il0 = reg.il_min.min(n_il - 1);
    let il1 = reg.il_max.min(n_il - 1).max(il0);
    let xl0 = reg.xl_min.min(n_xl - 1);
    let xl1 = reg.xl_max.min(n_xl - 1).max(xl0);
    let sub_il = il1 - il0 + 1;
    let sub_xl = xl1 - xl0 + 1;
    let in_mask = |il: usize, xl: usize| -> bool {
        il >= il0
            && il <= il1
            && xl >= xl0
            && xl <= xl1
            && polygon_mask
                .is_none_or(|p| p.vertices.len() < 3 || p.contains_il_xl(il as f32, xl as f32))
    };

    let fault_barriers =
        crate::fault::build_continuous_fault_barriers(n_il, n_xl, &horizon.z_grid, faults, max_tear, true);

    let mut fixed = vec![false; sub_il * sub_xl];
    let mut vals = vec![f32::NAN; sub_il * sub_xl];
    let mut dist = vec![u32::MAX; sub_il * sub_xl];
    let mut queue = VecDeque::new();
    let mut min_known = f32::INFINITY;
    let mut max_known = f32::NEG_INFINITY;

    for li in 0..sub_il {
        let il = il0 + li;
        for lx in 0..sub_xl {
            let xl = xl0 + lx;
            if !in_mask(il, xl) {
                continue;
            }
            let v = horizon.z_grid[il * n_xl + xl];
            if v.is_finite() {
                let lidx = li * sub_xl + lx;
                fixed[lidx] = true;
                vals[lidx] = v;
                dist[lidx] = 0;
                min_known = min_known.min(v);
                max_known = max_known.max(v);
                queue.push_back((li, lx));
            }
        }
    }
    if queue.is_empty() {
        return 0;
    }

    // Step 1: Bounded multi-source BFS warm start respecting fault barriers and max_hole_radius.
    // For small automatic pinhole healing (max_hole_radius <= 5), only fill interior holes
    // surrounded on >= 2 opposite sides AND never bridge cells on/adjacent to geologic terminations!
    const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let max_r_u32 = max_hole_radius as u32;
    let interior_only = max_hole_radius <= 5;
    let mut active_fill = vec![false; sub_il * sub_xl];

    let touches_geologic_term = |g_il: usize, g_xl: usize| -> bool {
        if horizon.is_geologic_termination_at(g_il, g_xl) {
            return true;
        }
        for &(di, dx) in &DIRS4 {
            let qi = g_il as isize + di;
            let qx = g_xl as isize + dx;
            if qi >= 0
                && qx >= 0
                && (qi as usize) < n_il
                && (qx as usize) < n_xl
                && horizon.is_geologic_termination_at(qi as usize, qx as usize)
            {
                return true;
            }
        }
        false
    };

    while let Some((li, lx)) = queue.pop_front() {
        let lidx = li * sub_xl + lx;
        let d = dist[lidx];
        if d >= max_r_u32 {
            continue;
        }
        let v = vals[lidx];
        let src_il = il0 + li;
        let src_xl = xl0 + lx;
        for &(di, dx) in &DIRS4 {
            let ni = li as isize + di;
            let nx = lx as isize + dx;
            if ni < 0 || nx < 0 || ni >= sub_il as isize || nx >= sub_xl as isize {
                continue;
            }
            let ni = ni as usize;
            let nx = nx as usize;
            let g_il = il0 + ni;
            let g_xl = xl0 + nx;
            if !in_mask(g_il, g_xl)
                || fault_barriers.is_wall(g_il, g_xl)
                || fault_barriers.segment_blocked([src_il as f32, src_xl as f32], [g_il as f32, g_xl as f32])
            {
                continue;
            }
            if interior_only && touches_geologic_term(g_il, g_xl) {
                continue;
            }
            let nidx = ni * sub_xl + nx;
            if dist[nidx] != u32::MAX {
                continue;
            }
            dist[nidx] = d + 1;
            vals[nidx] = v;
            active_fill[nidx] = true;
            queue.push_back((ni, nx));
        }
    }

    // For automatic pinhole healing, prune border fringe cells that aren't genuinely enclosed
    // by picked cells on both sides (north-south OR east-west) within max_hole_radius.
    if interior_only {
        for li in 0..sub_il {
            for lx in 0..sub_xl {
                let lidx = li * sub_xl + lx;
                if !active_fill[lidx] {
                    continue;
                }
                let has_dir = |di: isize, dx: isize| -> bool {
                    for step in 1..=(max_hole_radius as isize) {
                        let qi = li as isize + di * step;
                        let qx = lx as isize + dx * step;
                        if qi < 0 || qx < 0 || qi >= sub_il as isize || qx >= sub_xl as isize {
                            return false;
                        }
                        let qidx = qi as usize * sub_xl + qx as usize;
                        if fixed[qidx] {
                            return true;
                        }
                        if !active_fill[qidx] {
                            return false;
                        }
                    }
                    false
                };
                let enclosed = (has_dir(-1, 0) && has_dir(1, 0))
                    || (has_dir(0, -1) && has_dir(0, 1))
                    || (has_dir(-1, -1) && has_dir(1, 1))
                    || (has_dir(-1, 1) && has_dir(1, -1));
                if !enclosed {
                    active_fill[lidx] = false;
                    vals[lidx] = f32::NAN;
                }
            }
        }
    }

    let fill_count = active_fill.iter().filter(|&&f| f).count();
    if fill_count == 0 {
        return 0;
    }

    // Step 2: 13-point Tensioned Biharmonic Minimum Curvature (Smith & Wessel 1990) via Red-Black SOR.
    // Smooth warm-up with 12 harmonic sweeps prevents initial BFS step-edge ringing in the ∇⁴ stencil.
    let z_clamp_lo = (min_known - max_tear * 1.5).max(0.0);
    let z_clamp_hi = max_known + max_tear * 1.5;
    let tension = tension.clamp(0.05, 0.85);
    let omega_lap = 1.45f32;
    let omega_bih = 1.32f32;

    let mut parity2: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
    let mut color9: [Vec<(usize, usize)>; 9] = std::array::from_fn(|_| Vec::new());
    for li in 0..sub_il {
        for lx in 0..sub_xl {
            if active_fill[li * sub_xl + lx] {
                parity2[(li + lx) % 2].push((li, lx));
                color9[(li % 3) * 3 + (lx % 3)].push((li, lx));
            }
        }
    }
    let mut lap_updates: Vec<(usize, f32)> = Vec::new();

    for _ in 0..14 {
        for cells in &parity2 {
            let eval_lap = |buf: &[f32], li: usize, lx: usize| -> Option<(usize, f32)> {
                let lidx = li * sub_xl + lx;
                let g_il = (il0 + li) as f32;
                let g_xl = (xl0 + lx) as f32;
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for &(di, dx) in &DIRS4 {
                    let ni = li as isize + di;
                    let nx = lx as isize + dx;
                    if ni >= 0 && nx >= 0 && ni < sub_il as isize && nx < sub_xl as isize {
                        let t_il = (il0 as isize + ni) as f32;
                        let t_xl = (xl0 as isize + nx) as f32;
                        if fault_barriers.segment_blocked([g_il, g_xl], [t_il, t_xl]) {
                            continue;
                        }
                        let nv = buf[ni as usize * sub_xl + nx as usize];
                        if nv.is_finite() {
                            sum += nv;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt > 0.0 {
                    let avg = sum / cnt;
                    Some((
                        lidx,
                        (buf[lidx] + omega_lap * (avg - buf[lidx])).clamp(z_clamp_lo, z_clamp_hi),
                    ))
                } else {
                    None
                }
            };
            if cells.len() >= 512 {
                lap_updates.clear();
                lap_updates.par_extend(
                    cells
                        .par_iter()
                        .filter_map(|&(li, lx)| eval_lap(&vals, li, lx)),
                );
                for &(lidx, v) in &lap_updates {
                    vals[lidx] = v;
                }
            } else {
                for &(li, lx) in cells {
                    if let Some((lidx, v)) = eval_lap(&vals, li, lx) {
                        vals[lidx] = v;
                    }
                }
            }
        }
    }

    let max_iters = (max_hole_radius * 6).clamp(32, 180);
    // Ray-blocked stencil tap so neither diagonal (±1,±1) nor distance-2 (±2,0) taps can leap over 1-cell fault walls!
    let sample_at = |vals: &[f32], src_li: isize, src_lx: isize, li: isize, lx: isize| -> Option<f32> {
        if li < 0 || lx < 0 || li >= sub_il as isize || lx >= sub_xl as isize {
            return None;
        }
        let g_src = [(il0 as isize + src_li) as f32, (xl0 as isize + src_lx) as f32];
        let g_dst = [(il0 as isize + li) as f32, (xl0 as isize + lx) as f32];
        if fault_barriers.segment_blocked(g_src, g_dst) {
            return None;
        }
        let v = vals[li as usize * sub_xl + lx as usize];
        v.is_finite().then_some(v)
    };

    let eval_bih = |buf: &[f32], li: usize, lx: usize| -> Option<(usize, f32, f32)> {
        let lidx = li * sub_xl + lx;
        let i = li as isize;
        let x = lx as isize;
        let old = buf[lidx];

        let n1 = sample_at(buf, i, x, i - 1, x);
        let s1 = sample_at(buf, i, x, i + 1, x);
        let w1 = sample_at(buf, i, x, i, x - 1);
        let e1 = sample_at(buf, i, x, i, x + 1);
        let mut lap_sum = 0.0f32;
        let mut lap_cnt = 0.0f32;
        for o in [n1, s1, w1, e1].into_iter().flatten() {
            lap_sum += o;
            lap_cnt += 1.0;
        }
        if lap_cnt == 0.0 {
            return None;
        }
        let z_lap = lap_sum / lap_cnt;

        let target = if let (Some(vn), Some(vs), Some(vw), Some(ve)) = (n1, s1, w1, e1)
            && let (Some(vnw), Some(vne), Some(vsw), Some(vse)) = (
                sample_at(buf, i, x, i - 1, x - 1),
                sample_at(buf, i, x, i - 1, x + 1),
                sample_at(buf, i, x, i + 1, x - 1),
                sample_at(buf, i, x, i + 1, x + 1),
            )
            && let (Some(vn2), Some(vs2), Some(vw2), Some(ve2)) = (
                sample_at(buf, i, x, i - 2, x),
                sample_at(buf, i, x, i + 2, x),
                sample_at(buf, i, x, i, x - 2),
                sample_at(buf, i, x, i, x + 2),
            )
        {
            let z_bih = (8.0 * (vn + vs + vw + ve)
                - 2.0 * (vnw + vne + vsw + vse)
                - (vn2 + vs2 + vw2 + ve2))
                / 20.0;
            (1.0 - tension) * z_bih + tension * z_lap
        } else {
            z_lap
        };

        let updated = (old + omega_bih * (target - old)).clamp(z_clamp_lo, z_clamp_hi);
        Some((lidx, updated, (updated - old).abs()))
    };

    let mut bih_updates: Vec<(usize, f32, f32)> = Vec::new();
    for _ in 0..max_iters {
        let mut max_delta = 0.0f32;
        for cells in &color9 {
            if cells.len() >= 256 {
                bih_updates.clear();
                bih_updates.par_extend(
                    cells
                        .par_iter()
                        .filter_map(|&(li, lx)| eval_bih(&vals, li, lx)),
                );
                for &(lidx, updated, delta) in &bih_updates {
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    vals[lidx] = updated;
                }
            } else {
                for &(li, lx) in cells {
                    if let Some((lidx, updated, delta)) = eval_bih(&vals, li, lx) {
                        if delta > max_delta {
                            max_delta = delta;
                        }
                        vals[lidx] = updated;
                    }
                }
            }
        }
        if max_delta < 5e-4 {
            break;
        }
    }

    // Write newly gridded cells back into horizon.z_grid (and sync provenance when allocated)
    let has_prov = horizon.provenance_grid.len() == n_il * n_xl;
    let has_term = horizon.termination_grid.len() == n_il * n_xl;
    let fill_prov = if interior_only {
        PickProvenance::HealedDropout
    } else {
        PickProvenance::Gridded
    };
    let mut written = 0usize;
    for li in 0..sub_il {
        let il = il0 + li;
        for lx in 0..sub_xl {
            let xl = xl0 + lx;
            let lidx = li * sub_xl + lx;
            if active_fill[lidx] && vals[lidx].is_finite() {
                let gidx = il * n_xl + xl;
                horizon.z_grid[gidx] = vals[lidx];
                if has_prov {
                    horizon.provenance_grid[gidx] = fill_prov;
                }
                if has_term && horizon.termination_grid[gidx] == TerminationKind::LowSnrDropout {
                    horizon.termination_grid[gidx] = TerminationKind::None;
                }
                written += 1;
            }
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_io::{SyntheticConfig, VolumeStore, generate_synthetic_volume};

    #[test]
    fn mpe_tracker_tracks_synthetic_anticline_reservoir() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 48,
            n_xl: 48,
            n_z: 128,
            ..Default::default()
        });
        let brick = vol.read_brick(vol.survey().full_sampling());
        let cfg = TrackerConfig::default();

        // Drop a seed on the anticline crest reservoir peak (~z_frac 0.35..0.44 at il=18, xl=21)
        let mut hor = Horizon3D::new("Reservoir Top", 48, 48, [1.0, 0.85, 0.2, 1.0]);
        let seed_z = HorizonTracker::snap_seed(&brick, 18, 21, 46.0, &cfg);
        hor.seeds.push(SeedPoint {
            il_idx: 18,
            xl_idx: 21,
            z_idx: seed_z,
        });

        let picked = HorizonTracker::track_from_seeds(&brick, &mut hor, &cfg);
        assert!(
            picked > 400,
            "expected MPE tracker to propagate across footwall anticline, got only {picked} picks"
        );
        let ascii = hor.export_ascii(vol.survey());
        assert!(ascii.contains("SeisTect Horizon Export"));
    }

    #[test]
    fn dip_guided_tracker_follows_steep_reflector() {
        // Steep dipping plane: z(il, xl) = 10 + 1.5*il + 0.5*xl
        let (n_il, n_xl, n_z) = (16, 16, 64);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = 10.0 + 1.5 * il as f32 + 0.5 * xl as f32;
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    brick.set(il, xl, z, (-(dz * dz) / 3.5).exp());
                    dip_il.set(il, xl, z, 1.5);
                    dip_xl.set(il, xl, z, 0.5);
                }
            }
        }
        let cfg = TrackerConfig {
            event: TrackEvent::Peak,
            min_correlation: 0.75,
            max_dip_samples: 4,
            ..Default::default()
        };
        let mut hor = Horizon3D::new("Steep Clinoform", n_il, n_xl, [0.2, 0.9, 0.6, 1.0]);
        hor.seeds.push(SeedPoint {
            il_idx: 8,
            xl_idx: 8,
            z_idx: 10.0 + 1.5 * 8.0 + 0.5 * 8.0,
        });
        let picked = HorizonTracker::track_from_seeds_dip_guided(&brick, &dip_il, &dip_xl, &mut hor, &cfg);
        assert!(picked >= 200, "dip-guided tracker should cover steep plane: got {picked}");
        let z_end = hor.get(14, 14).expect("picked at (14,14)");
        let expected = 10.0 + 1.5 * 14.0 + 0.5 * 14.0;
        assert!((z_end - expected).abs() < 0.6, "expected {expected}, got {z_end}");
    }

    #[test]
    fn grid_interpretation_snap_coarse_interpolate_and_polygon_mask() {
        let (n_il, n_xl, n_z) = (24, 24, 64);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = 20.0 + 0.4 * il as f32 + 0.25 * xl as f32;
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    brick.set(il, xl, z, (-(dz * dz) / 3.0).exp());
                }
            }
        }
        let cfg = TrackerConfig::default();
        let mut hor = Horizon3D::new("Grid Surface", n_il, n_xl, [0.3, 0.9, 1.0, 1.0]);
        let coarse_reg = InterpGridRegion {
            il_min: 4,
            il_max: 20,
            xl_min: 4,
            xl_max: 20,
            z_min: 14,
            z_max: 42,
            il_step: 4,
            xl_step: 4,
        };
        let rep_snap = HorizonTracker::interpret_grid(
            &brick,
            &mut hor,
            coarse_reg,
            GridInterpMode::SnapWindow,
            &cfg,
            None,
            None,
            false,
            0,
        );
        assert_eq!(rep_snap.picked_in_grid, 25); // 5 x 5 coarse grid nodes
        assert!(hor.get(0, 0).is_none(), "outside grid must stay unpicked");

        let dense_reg = InterpGridRegion {
            il_step: 1,
            xl_step: 1,
            ..coarse_reg
        };
        let rep_interp = HorizonTracker::interpret_grid(
            &brick,
            &mut hor,
            dense_reg,
            GridInterpMode::Interpolate,
            &cfg,
            None,
            None,
            true,
            1,
        );
        assert_eq!(rep_interp.picked_in_grid, 17 * 17);
        let z_mid = hor.get(12, 12).expect("interpolated interior");
        let exp_mid = 20.0 + 0.4 * 12.0 + 0.25 * 12.0;
        assert!((z_mid - exp_mid).abs() < 0.6, "expected {exp_mid}, got {z_mid}");

        // Clear strictly inside a polygon
        let mut poly = Polygon3D::new("Cutout", "ROI", [1.0, 0.5, 0.2, 1.0]);
        for [il, xl] in [[9.5, 9.5], [14.5, 9.5], [14.5, 14.5], [9.5, 14.5]] {
            poly.add_vertex(il, xl, 28.0);
        }
        let _ = HorizonTracker::interpret_grid(
            &brick,
            &mut hor,
            dense_reg,
            GridInterpMode::Clear,
            &cfg,
            Some(&poly),
            None,
            false,
            0,
        );
        assert!(hor.get(12, 12).is_none(), "interior of polygon should be cleared");
        assert!(hor.get(5, 5).is_some(), "outside polygon should remain intact");
    }

    #[test]
    fn biharmonic_make_surface_preserves_dome_curvature_and_stops_at_fault() {
        let (n_il, n_xl) = (28, 28);
        let mut hor = Horizon3D::new("Anticline Dome", n_il, n_xl, [1.0, 0.8, 0.2, 1.0]);
        let true_z = |il: usize, xl: usize| -> f32 {
            let di = il as f32 - 14.0;
            let dx = xl as f32 - 14.0;
            // Smooth parabolic dome crest (z = 22 at crest, deeper on flanks)
            22.0 + 0.045 * (di * di + dx * dx)
        };
        for il in 0..n_il {
            for xl in 0..n_xl {
                hor.set(il, xl, true_z(il, xl));
            }
        }
        // Punch a 5x5 tracking hole directly across the anticline crest (12..=16, 12..=16)
        for il in 12..=16 {
            for xl in 12..=16 {
                hor.set(il, xl, f32::NAN);
            }
        }
        let filled = make_surface_biharmonic(&mut hor, &[], None, None, 5.5, 16, 0.15);
        assert_eq!(filled, 25);
        // Biharmonic minimum curvature must recover the dome crest smoothly without flattening it!
        let crest_z = hor.get(14, 14).expect("crest filled");
        let expected_crest = true_z(14, 14);
        assert!(
            (crest_z - expected_crest).abs() < 0.28,
            "biharmonic failed to preserve dome crest curvature: got {crest_z}, expected {expected_crest}"
        );
    }

    #[test]
    fn global_dip_surface_solver_produces_hole_free_anticline_from_single_seed() {
        let (n_il, n_xl, n_z) = (24, 24, 64);
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let true_z = |il: usize, xl: usize| -> f32 {
            let di = il as f32 - 12.0;
            let dx = xl as f32 - 12.0;
            24.0 + 0.05 * (di * di + dx * dx)
        };
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = true_z(il, xl);
                let pil = 0.10 * (il as f32 - 12.0);
                let pxl = 0.10 * (xl as f32 - 12.0);
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    brick.set(il, xl, z, (-(dz * dz) / 3.0).exp());
                    dip_il.set(il, xl, z, pil);
                    dip_xl.set(il, xl, z, pxl);
                }
            }
        }
        let mut hor = Horizon3D::new("Dip Surface", n_il, n_xl, [0.3, 0.9, 1.0, 1.0]);
        hor.seeds.push(SeedPoint {
            il_idx: 12,
            xl_idx: 12,
            z_idx: 24.0,
        });
        let cnt = HorizonTracker::solve_surface_from_dip(
            &brick,
            &dip_il,
            &dip_xl,
            &mut hor,
            &[],
            &TrackerConfig::default(),
            true,
        );
        assert_eq!(cnt, n_il * n_xl, "dip-guided surface must be 100% hole-free");
        let z_corner = hor.get(4, 19).expect("corner picked");
        let exp_corner = true_z(4, 19);
        assert!(
            (z_corner - exp_corner).abs() < 0.75,
            "dip surface corner error too high: got {z_corner}, expected {exp_corner}"
        );
    }

    #[test]
    fn is_gridded_surface_distinguishes_empty_seeds_1d_lines_from_2d_surfaces() {
        // 1. Empty horizon is NOT gridded
        let empty = Horizon3D::new("Empty", 16, 16, [1.0, 1.0, 1.0, 1.0]);
        assert!(!empty.is_gridded_surface());

        // 2. Sparse ungridded manual seeds are NOT gridded
        let mut seeds_only = Horizon3D::new("Seeds Only", 16, 16, [1.0, 1.0, 1.0, 1.0]);
        for &(il, xl, z) in &[(2, 2, 10.0), (2, 8, 10.5), (8, 2, 11.0), (8, 8, 11.5)] {
            seeds_only.set(il, xl, z);
            seeds_only.seeds.push(SeedPoint { il_idx: il, xl_idx: xl, z_idx: z });
        }
        assert!(!seeds_only.is_gridded_surface());

        // 3. 1D single-inline line picks are NOT a 2D gridded surface
        let mut line_1d = Horizon3D::new("1D Line", 16, 16, [1.0, 1.0, 1.0, 1.0]);
        for xl in 0..16 {
            line_1d.set(4, xl, 12.0);
        }
        assert!(!line_1d.is_gridded_surface());

        // 4. 2D gridded surface IS gridded
        let mut gridded = Horizon3D::new("Gridded Top", 16, 16, [1.0, 1.0, 1.0, 1.0]);
        gridded.ensure_metadata_grids();
        for il in 2..12 {
            for xl in 2..12 {
                gridded.set(il, xl, 15.0 + 0.1 * il as f32);
                gridded.provenance_grid[il * 16 + xl] = PickProvenance::Gridded;
            }
        }
        assert!(gridded.is_gridded_surface());
    }
}

/// Parameters for localized surgical horizon re-tracking strictly inside an ROI patch
/// (fixing cycle skips, fault-block misties, or noisy dropouts in milliseconds without
/// modifying any cell outside the target ROI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalRetrackParams {
    pub il_min: usize,
    pub il_max: usize,
    pub xl_min: usize,
    pub xl_max: usize,
    /// Optional explicit seed point `(il, xl, z)` inside the ROI; when `None`, highest-confidence
    /// perimeter/interior picks of the existing horizon are automatically seeded.
    pub seed: Option<[f32; 3]>,
    pub event: TrackEvent,
    pub min_correlation: f32,
    pub max_dip_samples: usize,
    pub corr_half_window: usize,
    pub respect_faults: bool,
    /// Border feathering width (cells) for smooth C0 transition to unchanged exterior picks (`2`).
    pub feather_border: usize,
}

impl Default for SurgicalRetrackParams {
    fn default() -> Self {
        Self {
            il_min: 0,
            il_max: 0,
            xl_min: 0,
            xl_max: 0,
            seed: None,
            event: TrackEvent::Peak,
            min_correlation: 0.55,
            max_dip_samples: 4,
            corr_half_window: 6,
            respect_faults: true,
            feather_border: 2,
        }
    }
}

/// Quantitative report returned by [`retrack_horizon_roi`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalRetrackReport {
    pub horizon_name: String,
    pub roi_il: [usize; 2],
    pub roi_xl: [usize; 2],
    pub seeds_used: usize,
    pub tracked_cells: usize,
    pub before_mean_corr: f32,
    pub after_mean_corr: f32,
    pub diff_stats: Option<HorizonDiffStats>,
}

/// Re-track a [`Horizon3D`] strictly inside `[il_min..=il_max, xl_min..=xl_max]` using ONLY a
/// local ROI seismic sub-brick (`roi_brick` covering `[brick_il0.., brick_xl0.., 0..n_z]`) so even
/// multi-GB `.sbrk` cubes execute in milliseconds with < 5 MB RAM!
///
/// Automatically snapshots `horizon.prev_z_grid` before mutating so 2D/3D `ΔZ Diff` overlays
/// immediately visualize the exact surgical change. Every cell outside the ROI is preserved bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn retrack_horizon_roi(
    horizon: &mut Horizon3D,
    roi_brick: &VolumeBrick,
    brick_il0: usize,
    brick_xl0: usize,
    faults: &[crate::fault::FaultSurface],
    polygon_mask: Option<&Polygon3D>,
    survey: &SurvInfo,
    params: &SurgicalRetrackParams,
) -> Result<SurgicalRetrackReport, String> {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let n_z = roi_brick.layout.n_z;
    if n_il == 0 || n_xl == 0 || n_z < 5 {
        return Err("Empty horizon or seismic ROI brick".into());
    }
    let il_lo = params.il_min.min(params.il_max).min(n_il - 1);
    let il_hi = params.il_min.max(params.il_max).min(n_il - 1);
    let xl_lo = params.xl_min.min(params.xl_max).min(n_xl - 1);
    let xl_hi = params.xl_min.max(params.xl_max).min(n_xl - 1);
    let r_il = il_hi - il_lo + 1;
    let r_xl = xl_hi - xl_lo + 1;
    if il_lo < brick_il0
        || il_hi >= brick_il0 + roi_brick.layout.n_il
        || xl_lo < brick_xl0
        || xl_hi >= brick_xl0 + roi_brick.layout.n_xl
    {
        return Err("ROI seismic brick does not cover requested [il_min..il_max, xl_min..xl_max]".into());
    }

    // Snapshot previous surface in O(1) via CowVec for instant 2D/3D ΔZ visual diff!
    horizon.snapshot_for_diff();
    horizon.ensure_metadata_grids();

    // Helper: fetch seismic trace inside `roi_brick` at global (il, xl).
    let trace_at = |il: usize, xl: usize| -> &[f32] {
        roi_brick.trace(il - brick_il0, xl - brick_xl0)
    };
    let snap_local = |il: usize, xl: usize, z_est: f32, win: usize| -> f32 {
        let trc = trace_at(il, xl);
        let zc = (z_est.round() as isize).clamp(1, (n_z - 2) as isize) as usize;
        let z0 = zc.saturating_sub(win).max(1);
        let z1 = (zc + win).min(n_z - 2);
        let mut best_z = zc as f32;
        let mut best_score = f32::NEG_INFINITY;
        for z in z0..=z1 {
            let v0 = trc[z - 1];
            let v1 = trc[z];
            let v2 = trc[z + 1];
            let ok = match params.event {
                TrackEvent::Peak => v1 >= v0 && v1 >= v2,
                TrackEvent::Trough => v1 <= v0 && v1 <= v2,
                TrackEvent::ZeroCrossingPosNeg => v0 > 0.0 && v2 <= 0.0,
                TrackEvent::ZeroCrossingNegPos => v0 < 0.0 && v2 >= 0.0,
            };
            let mag = match params.event {
                TrackEvent::Peak => v1,
                TrackEvent::Trough => -v1,
                TrackEvent::ZeroCrossingPosNeg | TrackEvent::ZeroCrossingNegPos => (v2 - v0).abs(),
            };
            let dist_pen = 0.04 * (z as f32 - z_est).abs();
            let score = if ok { mag - dist_pen } else { mag * 0.25 - 1e3 - dist_pen };
            if score > best_score {
                best_score = score;
                best_z = z as f32;
                if matches!(params.event, TrackEvent::Peak | TrackEvent::Trough) {
                    let denom = v0 - 2.0 * v1 + v2;
                    if denom.abs() > 1e-6 {
                        let frac = (0.5 * (v0 - v2) / denom).clamp(-0.5, 0.5);
                        best_z = (z as f32 + frac).clamp(0.0, (n_z - 1) as f32);
                    }
                }
            }
        }
        best_z
    };

    let ncc_at = |il_a: usize, xl_a: usize, z_a: f32, il_b: usize, xl_b: usize, z_b: f32| -> f32 {
        let ta = trace_at(il_a, xl_a);
        let tb = trace_at(il_b, xl_b);
        let hw = params.corr_half_window.max(2) as isize;
        let za = z_a.round() as isize;
        let zb = z_b.round() as isize;
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for d in -hw..=hw {
            let ia = za + d;
            let ib = zb + d;
            if ia >= 0 && ia < n_z as isize && ib >= 0 && ib < n_z as isize {
                let va = ta[ia as usize] as f64;
                let vb = tb[ib as usize] as f64;
                ab += va * vb;
                aa += va * va;
                bb += vb * vb;
            }
        }
        let den = (aa * bb).sqrt();
        if den > 1e-9 { (ab / den) as f32 } else { 0.0 }
    };

    // Build optional polygon mask inside ROI.
    let mut in_roi = vec![true; r_il * r_xl];
    if let Some(poly) = polygon_mask
        && poly.vertices.len() >= 3
    {
        for li in 0..r_il {
            let il = (il_lo + li) as f32;
            for lx in 0..r_xl {
                let xl = (xl_lo + lx) as f32;
                in_roi[li * r_xl + lx] = poly.contains_il_xl(il, xl);
            }
        }
    }

    // Build local fault barrier bitmap inside ROI when `respect_faults` is true.
    let mut blocked = vec![false; r_il * r_xl];
    if params.respect_faults && !faults.is_empty() {
        let mut z_sum = 0.0f64;
        let mut z_cnt = 0usize;
        for li in 0..r_il {
            for lx in 0..r_xl {
                if let Some(z) = horizon.get(il_lo + li, xl_lo + lx) {
                    z_sum += z as f64;
                    z_cnt += 1;
                }
            }
        }
        let z_ref = params
            .seed
            .map(|s| s[2])
            .unwrap_or_else(|| if z_cnt > 0 { (z_sum / z_cnt as f64) as f32 } else { n_z as f32 * 0.5 });
        let z_tol = (n_z as f32 * 0.15).max(8.0);
        for f in faults {
            if !f.visible {
                continue;
            }
            for st in &f.sticks {
                for w in st.points.windows(2) {
                    let p0 = w[0];
                    let p1 = w[1];
                    let zmin_s = p0[2].min(p1[2]);
                    let zmax_s = p0[2].max(p1[2]);
                    if z_ref + z_tol < zmin_s || z_ref - z_tol > zmax_s {
                        continue;
                    }
                    let steps = ((p1[0] - p0[0]).abs().max((p1[1] - p0[1]).abs()).ceil() as usize).max(1);
                    for s in 0..=steps {
                        let t = s as f32 / steps as f32;
                        let fi = (p0[0] + (p1[0] - p0[0]) * t).round() as isize;
                        let fx = (p0[1] + (p1[1] - p0[1]) * t).round() as isize;
                        if fi >= il_lo as isize && fi <= il_hi as isize && fx >= xl_lo as isize && fx <= xl_hi as isize {
                            blocked[(fi as usize - il_lo) * r_xl + (fx as usize - xl_lo)] = true;
                        }
                    }
                }
            }
        }
    }

    // Measure pre-retrack waveform correlation inside ROI.
    let mut pre_corr_sum = 0.0f64;
    let mut pre_corr_n = 0usize;
    for li in 0..r_il {
        for lx in 0..r_xl {
            if !in_roi[li * r_xl + lx] {
                continue;
            }
            let il = il_lo + li;
            let xl = xl_lo + lx;
            if let Some(z0) = horizon.get(il, xl)
                && lx + 1 < r_xl
                && let Some(z1) = horizon.get(il, xl + 1)
            {
                pre_corr_sum += ncc_at(il, xl, z0, il, xl + 1, z1) as f64;
                pre_corr_n += 1;
            }
        }
    }
    let before_mean_corr = if pre_corr_n > 0 {
        (pre_corr_sum / pre_corr_n as f64) as f32
    } else {
        0.0
    };

    // Priority-queue wavefront tracking strictly inside the ROI.
    #[derive(Clone, Copy)]
    struct Node {
        score: f32,
        li: usize,
        lx: usize,
        z: f32,
    }
    impl PartialEq for Node {
        fn eq(&self, other: &Self) -> bool {
            self.score.to_bits() == other.score.to_bits()
        }
    }
    impl Eq for Node {}
    impl PartialOrd for Node {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Node {
        fn cmp(&self, other: &Self) -> Ordering {
            self.score.total_cmp(&other.score)
        }
    }

    let mut visited = vec![false; r_il * r_xl];
    let mut out_z = vec![f32::NAN; r_il * r_xl];
    let mut out_corr = vec![f32::NAN; r_il * r_xl];
    let mut heap: BinaryHeap<Node> = BinaryHeap::new();
    let mut seeds_used = 0usize;

    if let Some([si, sx, sz]) = params.seed {
        let il_s = (si.round().max(0.0) as usize).clamp(il_lo, il_hi);
        let xl_s = (sx.round().max(0.0) as usize).clamp(xl_lo, xl_hi);
        let z_snap = snap_local(il_s, xl_s, sz, params.max_dip_samples.max(4));
        let (li, lx) = (il_s - il_lo, xl_s - xl_lo);
        visited[li * r_xl + lx] = true;
        out_z[li * r_xl + lx] = z_snap;
        out_corr[li * r_xl + lx] = 1.0;
        heap.push(Node { score: 1.0, li, lx, z: z_snap });
        seeds_used = 1;
    } else {
        // Auto-seed from top-correlated existing picks on the ROI perimeter (or interior).
        let mut cands: Vec<(f32, usize, usize, f32)> = Vec::new();
        for li in 0..r_il {
            for lx in 0..r_xl {
                let idx = li * r_xl + lx;
                if !in_roi[idx] || blocked[idx] {
                    continue;
                }
                let is_border = li == 0 || li + 1 == r_il || lx == 0 || lx + 1 == r_xl;
                let il = il_lo + li;
                let xl = xl_lo + lx;
                if let Some(z0) = horizon.get(il, xl) {
                    let c_nb = if xl + 1 < n_xl
                        && let Some(zn) = horizon.get(il, xl + 1)
                    {
                        ncc_at(il, xl, z0, il, xl + 1, zn)
                    } else {
                        0.5
                    };
                    let bonus = if is_border { 0.15 } else { 0.0 };
                    cands.push((c_nb + bonus, li, lx, z0));
                }
            }
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        let take_n = (cands.len() / 16).clamp(1, 16).min(cands.len());
        for &(sc, li, lx, z0) in cands.iter().take(take_n) {
            let idx = li * r_xl + lx;
            if visited[idx] {
                continue;
            }
            let z_snap = snap_local(il_lo + li, xl_lo + lx, z0, 2);
            visited[idx] = true;
            out_z[idx] = z_snap;
            out_corr[idx] = sc.clamp(0.0, 1.0);
            heap.push(Node { score: sc, li, lx, z: z_snap });
            seeds_used += 1;
        }
    }

    if seeds_used == 0 {
        return Err("No valid seed found inside target ROI; supply explicit seed [il, xl, z]".into());
    }

    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let mut tracked_cells = seeds_used;
    while let Some(cur) = heap.pop() {
        let il_c = il_lo + cur.li;
        let xl_c = xl_lo + cur.lx;
        for &(di, dx) in &dirs {
            let ni = cur.li as isize + di;
            let nx = cur.lx as isize + dx;
            if ni < 0 || nx < 0 || ni >= r_il as isize || nx >= r_xl as isize {
                continue;
            }
            let (niu, nxu) = (ni as usize, nx as usize);
            let nidx = niu * r_xl + nxu;
            if visited[nidx] || !in_roi[nidx] || blocked[nidx] {
                continue;
            }
            let il_n = il_lo + niu;
            let xl_n = xl_lo + nxu;
            let z_cand = snap_local(il_n, xl_n, cur.z, params.max_dip_samples.max(1));
            if (z_cand - cur.z).abs() > (params.max_dip_samples as f32 + 0.75) {
                continue;
            }
            let corr = ncc_at(il_c, xl_c, cur.z, il_n, xl_n, z_cand);
            if corr < params.min_correlation {
                continue;
            }
            visited[nidx] = true;
            out_z[nidx] = z_cand;
            out_corr[nidx] = corr;
            tracked_cells += 1;
            heap.push(Node {
                score: corr,
                li: niu,
                lx: nxu,
                z: z_cand,
            });
        }
    }

    // Smooth C0 border feathering into unchanged exterior picks (never across fault barriers).
    let fb = params.feather_border;
    for li in 0..r_il {
        for lx in 0..r_xl {
            let idx = li * r_xl + lx;
            let z_new = out_z[idx];
            if !z_new.is_finite() || !in_roi[idx] || blocked[idx] {
                continue;
            }
            let il = il_lo + li;
            let xl = xl_lo + lx;
            let mut z_final = z_new;
            if fb > 0 && params.seed.is_none() {
                let d_edge = li.min(r_il - 1 - li).min(lx).min(r_xl - 1 - lx);
                if d_edge < fb
                    && let Some(z_old) = horizon.get(il, xl)
                    && (z_new - z_old).abs() <= params.max_dip_samples as f32
                {
                    let w_new = (d_edge + 1) as f32 / (fb + 1) as f32;
                    z_final = z_old * (1.0 - w_new) + z_new * w_new;
                }
            }
            horizon.set(il, xl, z_final);
            let gidx = il * n_xl + xl;
            if gidx < horizon.confidence_grid.len() {
                horizon.confidence_grid.make_mut()[gidx] = out_corr[idx];
            }
            if gidx < horizon.provenance_grid.len() {
                horizon.provenance_grid.make_mut()[gidx] = PickProvenance::Tracked;
            }
        }
    }

    let mut post_corr_sum = 0.0f64;
    let mut post_corr_n = 0usize;
    for li in 0..r_il {
        for lx in 0..r_xl {
            if !in_roi[li * r_xl + lx] {
                continue;
            }
            let il = il_lo + li;
            let xl = xl_lo + lx;
            if let Some(z0) = horizon.get(il, xl)
                && lx + 1 < r_xl
                && let Some(z1) = horizon.get(il, xl + 1)
            {
                post_corr_sum += ncc_at(il, xl, z0, il, xl + 1, z1) as f64;
                post_corr_n += 1;
            }
        }
    }
    let after_mean_corr = if post_corr_n > 0 {
        (post_corr_sum / post_corr_n as f64) as f32
    } else {
        0.0
    };
    let diff_stats = horizon.diff_stats(survey);

    Ok(SurgicalRetrackReport {
        horizon_name: horizon.name.clone(),
        roi_il: [il_lo, il_hi],
        roi_xl: [xl_lo, xl_hi],
        seeds_used,
        tracked_cells,
        before_mean_corr,
        after_mean_corr,
        diff_stats,
    })
}
