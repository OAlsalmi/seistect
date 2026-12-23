use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::fault::{
    DynamicFaultBarrier3D, FaultBarrierField, FaultHorizonCutoff, FaultSurface,
    build_continuous_fault_barriers, intersect_fault_with_horizon,
};
use crate::horizon::{
    Horizon3D, InterpGridRegion, PickProvenance, TrackEvent, despike_horizon_grid,
};
use crate::polygon::Polygon3D;

/// Optional 3D seismic + Background SteeringCube context for OpendTect-grade dip-guided
/// continuous-reflector gridding.
#[derive(Clone, Copy, Default)]
pub struct SeismicTrendInputs<'a> {
    pub seismic: Option<&'a VolumeBrick>,
    pub dip_il: Option<&'a VolumeBrick>,
    pub dip_xl: Option<&'a VolumeBrick>,
    pub coherence: Option<&'a VolumeBrick>,
}

impl<'a> SeismicTrendInputs<'a> {
    #[inline]
    pub fn has_dip(&self) -> bool {
        self.dip_il.is_some() && self.dip_xl.is_some()
    }

    #[inline]
    pub fn has_trend_source(&self) -> bool {
        self.has_dip() || self.seismic.is_some()
    }
}

/// OpendTect / Petrel-grade horizon gridding & surface interpolation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridAlgorithm {
    /// OpendTect-inspired Dip-Steered Seismic-Trend Residual Minimum Curvature:
    /// solves a Background-SteeringCube dip-trend surface `Z_trend` (re-sampled at live Z),
    /// grids control-pick residuals via fault-blocked tensioned biharmonic minimum curvature
    /// (`∇⁴r = 0`), and locks onto continuous seismic reflectors via wavelet-gated sub-sample
    /// wavefront refinement.
    #[default]
    DipGuidedTrend,
    /// Smith & Wessel (1990) tensioned biharmonic minimum curvature (`∇⁴z = 0`) with continuous
    /// fault-plane barriers. Preserves anticline/syncline curvature without flattening domes.
    MinimumCurvature,
    /// Fault-respecting 2D Delaunay Triangulated Irregular Network (TIN) with optional max-edge
    /// cutoff. Fast, exact at every pick, zero overshoot.
    DelaunayTin,
    /// Line-of-sight fault-aware Inverse Distance Weighting (`w = 1 / d^p`) with spatial bucketing.
    InverseDistance,
}

impl GridAlgorithm {
    pub const ALL: [Self; 4] = [
        Self::DipGuidedTrend,
        Self::MinimumCurvature,
        Self::DelaunayTin,
        Self::InverseDistance,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DipGuidedTrend => "Dip Trend",
            Self::MinimumCurvature => "Min Curv",
            Self::DelaunayTin => "Delaunay",
            Self::InverseDistance => "Fault IDW",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::DipGuidedTrend => "dip_guided_trend",
            Self::MinimumCurvature => "minimum_curvature",
            Self::DelaunayTin => "delaunay_tin",
            Self::InverseDistance => "idw",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "dip_guided_trend" | "dip_trend" | "dip_steered" | "seismic_trend" | "trend" => {
                Self::DipGuidedTrend
            }
            "delaunay" | "delaunay_tin" | "tin" | "triangulation" => Self::DelaunayTin,
            "idw" | "inverse_distance" | "fault_idw" => Self::InverseDistance,
            _ => Self::MinimumCurvature,
        }
    }
}

/// Spatial extent / boundary scope controlling *where* empty cells are allowed to be gridded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridScope {
    /// Fill only interior holes surrounded by picks (never extrapolating outside survey/pick
    /// margins). Optional `max_hole_size` keeps large features like salt diapirs or wide fault
    /// heaves open.
    #[default]
    OnlyHoles,
    /// Restrict gridding strictly inside the 2D convex hull of existing picks (no corner blowout).
    ConvexHull,
    /// Tight rectangular `[il_min..=il_max, xl_min..=xl_max]` bounding box of existing picks.
    BoundingBox,
    /// Extrapolate/grid across the entire survey rectangle.
    FullSurvey,
    /// Grid strictly inside a user-specified closed polygon.
    InsidePolygon,
}

impl GridScope {
    pub const ALL: [Self; 4] = [
        Self::OnlyHoles,
        Self::ConvexHull,
        Self::BoundingBox,
        Self::FullSurvey,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::OnlyHoles => "Only Holes",
            Self::ConvexHull => "Convex Hull",
            Self::BoundingBox => "BBox",
            Self::FullSurvey => "Full Survey",
            Self::InsidePolygon => "Polygon",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OnlyHoles => "only_holes",
            Self::ConvexHull => "convex_hull",
            Self::BoundingBox => "bounding_box",
            Self::FullSurvey => "full_survey",
            Self::InsidePolygon => "polygon",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "convex_hull" | "hull" => Self::ConvexHull,
            "bounding_box" | "bbox" => Self::BoundingBox,
            "full_survey" | "full" => Self::FullSurvey,
            "polygon" | "inside_polygon" => Self::InsidePolygon,
            _ => Self::OnlyHoles,
        }
    }
}

/// Full configuration for fault-aware horizon gridding & interpolation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonGridConfig {
    pub algorithm: GridAlgorithm,
    pub scope: GridScope,
    /// Maximum interior hole size (in cells/bins) to fill when `scope == OnlyHoles`.
    /// `None` fills all interior holes regardless of area; e.g. `Some(400)` keeps salt diapirs
    /// and wide fault heave gaps open.
    pub max_hole_size: Option<usize>,
    /// Maximum search radius / TIN max edge length / biharmonic reach in trace bins (`0` = auto).
    pub max_search_radius: f32,
    /// Tension factor (`0.05..=0.85`) for Minimum Curvature (`0.05` = pure biharmonic curvature,
    /// `0.85` = harmonic membrane).
    pub tension: f32,
    /// Distance exponent for Inverse Distance Weighting (default `2.0`).
    pub idw_power: f32,
    /// Enforce continuous 3D fault-plane barriers & sharp tear cliffs during interpolation.
    pub respect_faults: bool,
    /// Maximum Z jump (samples) treated as a structural fault cliff.
    pub max_fault_tear: f32,
    /// Strip isolated single-trace cycle skips with a 3x3 fault-safe MAD filter before gridding.
    pub despike_before: bool,
    /// Optional fault-preserving post-gridding smoothing passes (`0` = exact pick preservation).
    pub smooth_passes: usize,
    /// Follow 3D seismic dip trend (`Background SteeringCube` residual gridding) even when
    /// using `MinimumCurvature`, `DelaunayTin`, or `InverseDistance`. Always active for
    /// [`GridAlgorithm::DipGuidedTrend`].
    #[serde(default = "default_true")]
    pub follow_seismic_trend: bool,
    /// Lock newly filled cells onto continuous seismic reflectors via OpendTect MPE-style
    /// wavelet-correlated sub-sample wavefront refinement when seismic is provided.
    pub snap_to_seismic: bool,
    pub snap_event: TrackEvent,
    /// Minimum zero-mean Pearson waveform correlation required to lock a gridded cell onto
    /// a continuous seismic reflector (cells below this stay smoothly on the dip trend).
    #[serde(default = "default_min_reflector_corr")]
    pub min_reflector_corr: f32,
}

fn default_true() -> bool {
    true
}

fn default_min_reflector_corr() -> f32 {
    0.58
}

impl Default for HorizonGridConfig {
    fn default() -> Self {
        Self {
            algorithm: GridAlgorithm::DipGuidedTrend,
            scope: GridScope::OnlyHoles,
            max_hole_size: Some(2500),
            max_search_radius: 48.0,
            tension: 0.25,
            idw_power: 2.0,
            respect_faults: true,
            max_fault_tear: 5.5,
            despike_before: true,
            smooth_passes: 0,
            follow_seismic_trend: true,
            snap_to_seismic: true,
            snap_event: TrackEvent::Peak,
            min_reflector_corr: 0.58,
        }
    }
}

/// Quantitative report returned by [`grid_horizon`] / [`grid_horizon_seismic_guided`] for UI
/// feedback and MCP/AI agent QC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonGridReport {
    pub horizon_name: String,
    pub algorithm: String,
    pub scope: String,
    pub picks_before: usize,
    pub picks_after: usize,
    pub cells_filled: usize,
    pub coverage_before_pct: f32,
    pub coverage_after_pct: f32,
    pub despiked_cells: usize,
    pub snapped_cells: usize,
    #[serde(default)]
    pub trend_guided: bool,
    #[serde(default)]
    pub mean_reflector_corr: f32,
    #[serde(default)]
    pub rms_dip_residual: f32,
    pub holes_filled_count: usize,
    pub holes_preserved_count: usize,
    pub active_fault_barriers: usize,
    pub fault_barrier_cells: usize,
    pub fault_cutoffs: Vec<FaultHorizonCutoff>,
    pub elapsed_ms: f32,
}

fn set_pct(progress_pct: Option<&AtomicU32>, pct: u32) {
    if let Some(p) = progress_pct {
        p.store(pct.min(100), Ordering::Relaxed);
    }
}

/// Run OpendTect/Petrel-grade fault-aware horizon gridding & interpolation in-place on `horizon`.
///
/// Convenience entry point delegating to [`grid_horizon_seismic_guided`] when only raw seismic
/// (or purely geometric picks) are supplied.
#[allow(clippy::too_many_arguments)]
pub fn grid_horizon(
    horizon: &mut Horizon3D,
    survey: &SurvInfo,
    faults: &[FaultSurface],
    polygon_mask: Option<&Polygon3D>,
    seismic_brick: Option<&VolumeBrick>,
    cfg: &HorizonGridConfig,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<HorizonGridReport, String> {
    let trend = SeismicTrendInputs {
        seismic: seismic_brick,
        dip_il: None,
        dip_xl: None,
        coherence: None,
    };
    grid_horizon_seismic_guided(
        horizon,
        survey,
        faults,
        polygon_mask,
        trend,
        cfg,
        cancel,
        progress_pct,
    )
}

/// Run OpendTect-grade **Dip-Guided Continuous-Reflector Horizon Gridding** in-place on `horizon`.
///
/// Follows industry best practices inspired by OpendTect's Dip-Steering + Continuous Curvature +
/// MPE Event Tracker workflow:
/// 1. Fault-safe 3×3 MAD despiking before gridding (preserves seed picks and real fault throws).
/// 2. Continuous 3D fault-plane barrier construction (`FaultBarrierField` + `DynamicFaultBarrier3D`).
/// 3. **Background SteeringCube Seismic Trend + Residual Gridding**: iteratively solves a
///    fault-blocked weighted dip-integration surface `Z_trend` (re-sampling the 3D SteeringCube
///    at live Z with 3×3 median background filtering), then interpolates exact pick residuals
///    `r = Z_pick - Z_trend` via the selected fault-blocked solver (`MinimumCurvature`,
///    `DelaunayTin`, or `InverseDistance`) so every control pick is honored exactly while
///    unpicked areas follow the true 3D seismic structural trend.
/// 4. **Wavelet-Locked Continuous-Reflector Refinement**: prioritizes newly gridded traces in
///    coherence/correlation wavefront order and sub-sample locks cells whose waveform correlates
///    strongly (`>= min_reflector_corr`) with neighboring traces and the seed reference wavelet,
///    leaving dimmed/noisy pockets smoothly on the seismic trend.
#[allow(clippy::too_many_arguments)]
pub fn grid_horizon_seismic_guided(
    horizon: &mut Horizon3D,
    survey: &SurvInfo,
    faults: &[FaultSurface],
    polygon_mask: Option<&Polygon3D>,
    trend: SeismicTrendInputs<'_>,
    cfg: &HorizonGridConfig,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<HorizonGridReport, String> {
    let seismic_brick = trend.seismic;
    let t0 = Instant::now();
    set_pct(progress_pct, 2);

    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    let total_cells = n_il.saturating_mul(n_xl);
    if n_il < 2 || n_xl < 2 || horizon.z_grid.len() != total_cells {
        return Err("Horizon grid dimensions are invalid or empty".into());
    }
    let picks_before = horizon.pick_count();
    if picks_before == 0 {
        return Err("Horizon has no picked control points to grid".into());
    }
    let coverage_before_pct = (picks_before as f32 / total_cells as f32) * 100.0;

    // 1. Optional fault-safe 3x3 MAD despiking before gridding
    let mut despiked_cells = 0usize;
    if cfg.despike_before {
        let mut is_seed = vec![false; total_cells];
        for s in &horizon.seeds {
            if s.il_idx < n_il && s.xl_idx < n_xl {
                is_seed[s.il_idx * n_xl + s.xl_idx] = true;
            }
        }
        let full_reg = InterpGridRegion {
            il_min: 0,
            il_max: n_il - 1,
            xl_min: 0,
            xl_max: n_xl - 1,
            z_min: 0,
            z_max: survey.n_z().saturating_sub(1),
            il_step: 1,
            xl_step: 1,
        };
        despiked_cells = despike_horizon_grid(
            &mut horizon.z_grid,
            &is_seed,
            n_il,
            n_xl,
            &full_reg,
            polygon_mask,
            cfg.max_fault_tear,
        );
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("Cancelled".into());
    }
    set_pct(progress_pct, 8);

    // 2. Build continuous 3D fault-plane barrier field (seals gaps between sparse sticks!)
    let barriers = if cfg.respect_faults {
        build_continuous_fault_barriers(
            n_il,
            n_xl,
            &horizon.z_grid,
            faults,
            cfg.max_fault_tear,
            true,
        )
    } else {
        FaultBarrierField {
            n_il,
            n_xl,
            wall: vec![false; total_cells],
            segments: Vec::new(),
            active_fault_count: 0,
            barrier_cell_count: 0,
        }
    };
    set_pct(progress_pct, 16);

    // 3. Determine exact target mask based on GridScope + polygon mask + fault barrier cells
    let (target_mask, holes_filled_count, holes_preserved_count) = build_scope_target_mask(
        &horizon.z_grid,
        n_il,
        n_xl,
        cfg.scope,
        cfg.max_hole_size,
        polygon_mask,
        &barriers,
    );
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("Cancelled".into());
    }
    set_pct(progress_pct, 24);

    horizon.ensure_metadata_grids();
    let before_valid: Vec<bool> = horizon.z_grid.iter().map(|v| v.is_finite()).collect();
    let max_z = survey.n_z().saturating_sub(1) as f32;
    let search_r = if cfg.max_search_radius > 0.0 {
        cfg.max_search_radius
    } else {
        (n_il.max(n_xl) as f32 * 0.5).max(32.0)
    };

    // 4. Execute selected interpolation algorithm over `target_mask` (progress 24..84%)
    let target_count = target_mask.iter().filter(|&&b| b).count();
    let use_trend = (cfg.algorithm == GridAlgorithm::DipGuidedTrend || cfg.follow_seismic_trend)
        && trend.has_trend_source();
    let mut trend_guided = false;
    let mut rms_dip_residual = 0.0f32;

    if target_count > 0 {
        if use_trend {
            // OpendTect-grade Background-SteeringCube Trend + Residual Fault-Blocked Gridding:
            // Step 4A: Solve smooth 3D dip-trend surface Z_trend honoring fault barriers
            if let Some(z_trend) = solve_seismic_dip_trend_surface(
                &horizon.z_grid,
                n_il,
                n_xl,
                &target_mask,
                &barriers,
                trend,
                search_r.ceil() as usize,
                max_z,
                cancel,
                progress_pct,
            )? {
                trend_guided = true;
                // Step 4B: Compute exact control-pick residuals r = Z_pick - Z_trend
                let mut res_grid = vec![f32::NAN; total_cells];
                let mut res_target = vec![false; total_cells];
                for idx in 0..total_cells {
                    if before_valid[idx] && z_trend[idx].is_finite() {
                        res_grid[idx] = horizon.z_grid[idx] - z_trend[idx];
                    } else if target_mask[idx] && z_trend[idx].is_finite() {
                        res_target[idx] = true;
                    }
                }
                // Step 4C: Interpolate signed residuals via chosen fault-blocked base solver
                let base_algo = match cfg.algorithm {
                    GridAlgorithm::DipGuidedTrend => GridAlgorithm::MinimumCurvature,
                    other => other,
                };
                match base_algo {
                    GridAlgorithm::MinimumCurvature | GridAlgorithm::DipGuidedTrend => {
                        solve_minimum_curvature_masked(
                            &mut res_grid,
                            n_il,
                            n_xl,
                            &res_target,
                            &barriers,
                            search_r.ceil() as usize,
                            cfg.tension,
                            cfg.max_fault_tear,
                            -max_z,
                            max_z,
                            cancel,
                            progress_pct,
                        )?;
                    }
                    GridAlgorithm::DelaunayTin => {
                        solve_delaunay_tin_masked(
                            &mut res_grid,
                            n_il,
                            n_xl,
                            &res_target,
                            &barriers,
                            search_r,
                            -max_z,
                            max_z,
                            cancel,
                            progress_pct,
                        )?;
                    }
                    GridAlgorithm::InverseDistance => {
                        solve_fault_idw_masked(
                            &mut res_grid,
                            n_il,
                            n_xl,
                            &res_target,
                            &barriers,
                            search_r,
                            cfg.idw_power.clamp(0.5, 6.0),
                            -max_z,
                            max_z,
                            cancel,
                            progress_pct,
                        )?;
                    }
                }
                // Step 4D: Recombine Z = Z_trend + r (exact at picks, seismic-trend-guided between!)
                for idx in 0..total_cells {
                    if res_target[idx] {
                        let r = if res_grid[idx].is_finite() {
                            res_grid[idx]
                        } else {
                            0.0
                        };
                        horizon.z_grid[idx] = (z_trend[idx] + r).clamp(0.0, max_z);
                        horizon.provenance_grid[idx] = PickProvenance::Gridded;
                    }
                }
            }
        }

        if !trend_guided {
            match cfg.algorithm {
                GridAlgorithm::DipGuidedTrend | GridAlgorithm::MinimumCurvature => {
                    solve_minimum_curvature_masked(
                        &mut horizon.z_grid,
                        n_il,
                        n_xl,
                        &target_mask,
                        &barriers,
                        search_r.ceil() as usize,
                        cfg.tension,
                        cfg.max_fault_tear,
                        0.0,
                        max_z,
                        cancel,
                        progress_pct,
                    )?;
                }
                GridAlgorithm::DelaunayTin => {
                    solve_delaunay_tin_masked(
                        &mut horizon.z_grid,
                        n_il,
                        n_xl,
                        &target_mask,
                        &barriers,
                        search_r,
                        0.0,
                        max_z,
                        cancel,
                        progress_pct,
                    )?;
                }
                GridAlgorithm::InverseDistance => {
                    solve_fault_idw_masked(
                        &mut horizon.z_grid,
                        n_il,
                        n_xl,
                        &target_mask,
                        &barriers,
                        search_r,
                        cfg.idw_power.clamp(0.5, 6.0),
                        0.0,
                        max_z,
                        cancel,
                        progress_pct,
                    )?;
                }
            }
            for idx in 0..total_cells {
                if !before_valid[idx] && horizon.z_grid[idx].is_finite() {
                    horizon.provenance_grid[idx] = PickProvenance::Gridded;
                }
            }
        }
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err("Cancelled".into());
    }
    set_pct(progress_pct, 86);

    // 5. Optional fault-preserving post-smoothing
    if cfg.smooth_passes > 0 {
        smooth_respecting_barriers(
            &mut horizon.z_grid,
            n_il,
            n_xl,
            &barriers,
            cfg.max_fault_tear,
            cfg.smooth_passes.min(12),
        );
    }

    // 6. OpendTect MPE-style Wavelet-Locked Continuous-Reflector Refinement on newly gridded cells
    //    (original picks stay pinned; dimmed/low-correlation pockets remain smoothly on dip trend!)
    let mut snapped_cells = 0usize;
    let mut mean_reflector_corr = 0.0f32;
    if let Some(brick) = seismic_brick {
        if cfg.snap_to_seismic {
            let dyn_faults = if cfg.respect_faults && !faults.is_empty() {
                Some(DynamicFaultBarrier3D::from_faults(n_il, n_xl, faults))
            } else {
                None
            };
            let (locked, avg_r) = refine_gridded_on_continuous_reflector(
                horizon,
                &before_valid,
                brick,
                trend.coherence,
                &barriers,
                dyn_faults.as_ref(),
                cfg.snap_event,
                cfg.min_reflector_corr.clamp(0.35, 0.92),
                max_z,
            );
            snapped_cells = locked;
            mean_reflector_corr = avg_r;
        }
        horizon.refresh_draped_amplitude(brick);
    }
    if trend.has_trend_source() {
        rms_dip_residual =
            measure_surface_dip_residual(&horizon.z_grid, n_il, n_xl, &barriers, trend);
    }
    set_pct(progress_pct, 92);

    // 7. Compute quantitative 3D fault-horizon cutoffs across all visible faults
    let mut fault_cutoffs = Vec::new();
    for flt in faults {
        if !flt.visible {
            continue;
        }
        if let Some(cutoff) = intersect_fault_with_horizon(flt, horizon, survey) {
            fault_cutoffs.push(cutoff);
        }
    }

    let picks_after = horizon.pick_count();
    let cells_filled = picks_after.saturating_sub(picks_before);
    let coverage_after_pct = (picks_after as f32 / total_cells as f32) * 100.0;
    set_pct(progress_pct, 100);

    Ok(HorizonGridReport {
        horizon_name: horizon.name.clone(),
        algorithm: cfg.algorithm.as_str().to_string(),
        scope: cfg.scope.as_str().to_string(),
        picks_before,
        picks_after,
        cells_filled,
        coverage_before_pct,
        coverage_after_pct,
        despiked_cells,
        snapped_cells,
        trend_guided,
        mean_reflector_corr,
        rms_dip_residual,
        holes_filled_count,
        holes_preserved_count,
        active_fault_barriers: barriers.active_fault_count,
        fault_barrier_cells: barriers.barrier_cell_count,
        fault_cutoffs,
        elapsed_ms: t0.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Build the exact boolean mask of unpicked cells eligible for filling under `scope`.
fn build_scope_target_mask(
    z_grid: &[f32],
    n_il: usize,
    n_xl: usize,
    scope: GridScope,
    max_hole_size: Option<usize>,
    polygon_mask: Option<&Polygon3D>,
    barriers: &FaultBarrierField,
) -> (Vec<bool>, usize, usize) {
    let total = n_il * n_xl;
    let mut target = vec![false; total];
    let poly_ok = |il: usize, xl: usize| -> bool {
        polygon_mask.is_none_or(|p| p.vertices.len() < 3 || p.contains_il_xl(il as f32, xl as f32))
    };

    match scope {
        GridScope::OnlyHoles => {
            // Label 4-connected components of unpicked cells; any component touching the survey
            // border is exterior (never filled). Interior pockets <= max_hole_size are filled;
            // larger pockets (salt bodies, wide fault heaves) stay open!
            let mut visited = vec![false; total];
            let mut queue = VecDeque::new();
            let mut comp = Vec::new();
            let mut filled_holes = 0usize;
            let mut preserved_holes = 0usize;
            const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

            for il in 0..n_il {
                for xl in 0..n_xl {
                    let start = il * n_xl + xl;
                    if visited[start] || z_grid[start].is_finite() || barriers.wall[start] {
                        continue;
                    }
                    visited[start] = true;
                    queue.clear();
                    comp.clear();
                    queue.push_back((il, xl));
                    let mut touches_border = false;

                    while let Some((ci, cx)) = queue.pop_front() {
                        if ci == 0 || cx == 0 || ci + 1 == n_il || cx + 1 == n_xl {
                            touches_border = true;
                        }
                        comp.push((ci, cx));
                        for &(di, dx) in &DIRS4 {
                            let ni = ci as isize + di;
                            let nx = cx as isize + dx;
                            if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                                continue;
                            }
                            let ni = ni as usize;
                            let nx = nx as usize;
                            let nidx = ni * n_xl + nx;
                            if !visited[nidx] && !z_grid[nidx].is_finite() && !barriers.wall[nidx] {
                                visited[nidx] = true;
                                queue.push_back((ni, nx));
                            }
                        }
                    }

                    if !touches_border {
                        let within_limit = max_hole_size.is_none_or(|lim| comp.len() <= lim);
                        if within_limit {
                            let mut any_in_poly = false;
                            for &(ci, cx) in &comp {
                                if poly_ok(ci, cx) {
                                    target[ci * n_xl + cx] = true;
                                    any_in_poly = true;
                                }
                            }
                            if any_in_poly {
                                filled_holes += 1;
                            }
                        } else {
                            preserved_holes += 1;
                        }
                    }
                }
            }
            (target, filled_holes, preserved_holes)
        }
        GridScope::ConvexHull => {
            let mut picked_pts = Vec::new();
            for il in 0..n_il {
                for xl in 0..n_xl {
                    if z_grid[il * n_xl + xl].is_finite() {
                        picked_pts.push([il as f32, xl as f32]);
                    }
                }
            }
            let hull = convex_hull_2d(&picked_pts);
            if hull.len() < 3 {
                return (target, 0, 0);
            }
            let mut il_min = f32::INFINITY;
            let mut il_max = f32::NEG_INFINITY;
            let mut xl_min = f32::INFINITY;
            let mut xl_max = f32::NEG_INFINITY;
            for p in &hull {
                il_min = il_min.min(p[0]);
                il_max = il_max.max(p[0]);
                xl_min = xl_min.min(p[1]);
                xl_max = xl_max.max(p[1]);
            }
            let i0 = (il_min.floor().max(0.0) as usize).min(n_il - 1);
            let i1 = (il_max.ceil().max(0.0) as usize).min(n_il - 1);
            let x0 = (xl_min.floor().max(0.0) as usize).min(n_xl - 1);
            let x1 = (xl_max.ceil().max(0.0) as usize).min(n_xl - 1);
            for il in i0..=i1 {
                for xl in x0..=x1 {
                    let idx = il * n_xl + xl;
                    if !z_grid[idx].is_finite()
                        && !barriers.wall[idx]
                        && poly_ok(il, xl)
                        && point_in_convex_hull([il as f32, xl as f32], &hull)
                    {
                        target[idx] = true;
                    }
                }
            }
            (target, 0, 0)
        }
        GridScope::BoundingBox => {
            let mut i0 = n_il;
            let mut i1 = 0usize;
            let mut x0 = n_xl;
            let mut x1 = 0usize;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    if z_grid[il * n_xl + xl].is_finite() {
                        i0 = i0.min(il);
                        i1 = i1.max(il);
                        x0 = x0.min(xl);
                        x1 = x1.max(xl);
                    }
                }
            }
            if i0 <= i1 && x0 <= x1 {
                for il in i0..=i1 {
                    for xl in x0..=x1 {
                        let idx = il * n_xl + xl;
                        if !z_grid[idx].is_finite() && !barriers.wall[idx] && poly_ok(il, xl) {
                            target[idx] = true;
                        }
                    }
                }
            }
            (target, 0, 0)
        }
        GridScope::FullSurvey | GridScope::InsidePolygon => {
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    if !z_grid[idx].is_finite() && !barriers.wall[idx] && poly_ok(il, xl) {
                        target[idx] = true;
                    }
                }
            }
            (target, 0, 0)
        }
    }
}

/// Tensioned Biharmonic Minimum Curvature (`∇⁴z = 0`, Smith & Wessel 1990) over `target_mask`,
/// strictly honoring continuous fault barriers and pinning all originally picked traces.
#[allow(clippy::too_many_arguments)]
fn solve_minimum_curvature_masked(
    z_grid: &mut [f32],
    n_il: usize,
    n_xl: usize,
    target_mask: &[bool],
    barriers: &FaultBarrierField,
    max_reach: usize,
    tension: f32,
    max_tear: f32,
    clamp_min: f32,
    clamp_max: f32,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<(), String> {
    let total = n_il * n_xl;
    let mut vals = z_grid.to_vec();
    let mut dist = vec![u32::MAX; total];
    let mut active = vec![false; total];
    let mut queue = VecDeque::new();
    let mut min_known = f32::INFINITY;
    let mut max_known = f32::NEG_INFINITY;

    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            let v = z_grid[idx];
            if v.is_finite() {
                dist[idx] = 0;
                min_known = min_known.min(v);
                max_known = max_known.max(v);
                queue.push_back((il, xl));
            }
        }
    }
    if queue.is_empty() {
        return Ok(());
    }

    // Step 1: Multi-source BFS warm start strictly inside `target_mask` and blocked by `barriers.wall`
    const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let reach_u32 = max_reach.max(1) as u32;
    while let Some((il, xl)) = queue.pop_front() {
        let idx = il * n_xl + xl;
        let d = dist[idx];
        if d >= reach_u32 {
            continue;
        }
        let v = vals[idx];
        for &(di, dx) in &DIRS4 {
            let ni = il as isize + di;
            let nx = xl as isize + dx;
            if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                continue;
            }
            let ni = ni as usize;
            let nx = nx as usize;
            let nidx = ni * n_xl + nx;
            if !target_mask[nidx]
                || barriers.wall[nidx]
                || barriers.segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                || dist[nidx] != u32::MAX
            {
                continue;
            }
            dist[nidx] = d + 1;
            vals[nidx] = v;
            active[nidx] = true;
            queue.push_back((ni, nx));
        }
    }

    let active_indices: Vec<(usize, usize)> = (0..n_il)
        .flat_map(|il| (0..n_xl).map(move |xl| (il, xl)))
        .filter(|&(il, xl)| active[il * n_xl + xl])
        .collect();
    if active_indices.is_empty() {
        return Ok(());
    }

    let mut parity2: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
    let mut color9: [Vec<(usize, usize)>; 9] = std::array::from_fn(|_| Vec::new());
    for &(il, xl) in &active_indices {
        parity2[(il + xl) % 2].push((il, xl));
        color9[(il % 3) * 3 + (xl % 3)].push((il, xl));
    }

    let z_lo = (min_known - max_tear * 2.0).max(clamp_min);
    let z_hi = (max_known + max_tear * 2.0).min(clamp_max);
    let tension = tension.clamp(0.05, 0.85);
    let omega_lap = 1.45f32;
    let omega_bih = 1.32f32;
    let mut updates: Vec<(usize, f32)> = Vec::new();

    // Step 2: 14 harmonic warm-up sweeps (exact 2-color Red-Black parallel SOR)
    for _ in 0..14 {
        for cells in &parity2 {
            if cells.len() >= 512 {
                updates.clear();
                updates.par_extend(cells.par_iter().filter_map(|&(il, xl)| {
                    let idx = il * n_xl + xl;
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for &(di, dx) in &DIRS4 {
                        let ni = il as isize + di;
                        let nx = xl as isize + dx;
                        if ni >= 0 && nx >= 0 && ni < n_il as isize && nx < n_xl as isize {
                            let nidx = ni as usize * n_xl + nx as usize;
                            if !barriers.wall[nidx]
                                && !barriers
                                    .segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                                && vals[nidx].is_finite()
                            {
                                sum += vals[nidx];
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        let avg = sum / cnt;
                        Some((idx, (vals[idx] + omega_lap * (avg - vals[idx])).clamp(z_lo, z_hi)))
                    } else {
                        None
                    }
                }));
                for &(idx, v) in &updates {
                    vals[idx] = v;
                }
            } else {
                for &(il, xl) in cells {
                    let idx = il * n_xl + xl;
                    let mut sum = 0.0f32;
                    let mut cnt = 0.0f32;
                    for &(di, dx) in &DIRS4 {
                        let ni = il as isize + di;
                        let nx = xl as isize + dx;
                        if ni >= 0 && nx >= 0 && ni < n_il as isize && nx < n_xl as isize {
                            let nidx = ni as usize * n_xl + nx as usize;
                            if !barriers.wall[nidx]
                                && !barriers
                                    .segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                                && vals[nidx].is_finite()
                            {
                                sum += vals[nidx];
                                cnt += 1.0;
                            }
                        }
                    }
                    if cnt > 0.0 {
                        let avg = sum / cnt;
                        vals[idx] = (vals[idx] + omega_lap * (avg - vals[idx])).clamp(z_lo, z_hi);
                    }
                }
            }
        }
    }
    set_pct(progress_pct, 36);

    // Step 3: Tensioned 13-point Biharmonic 9-Color Parallel SOR (mod-3 x mod-3 coloring guarantees
    // zero stencil overlap within every color for exact Gauss-Seidel convergence & ray-blocked walls!)
    let max_iters = (max_reach * 4).clamp(48, 220);
    let get_v = |buf: &[f32], src_il: isize, src_xl: isize, il: isize, xl: isize| -> Option<f32> {
        if il < 0 || xl < 0 || il >= n_il as isize || xl >= n_xl as isize {
            return None;
        }
        let nidx = il as usize * n_xl + xl as usize;
        if barriers.wall[nidx]
            || barriers.segment_blocked([src_il as f32, src_xl as f32], [il as f32, xl as f32])
        {
            return None;
        }
        let v = buf[nidx];
        v.is_finite().then_some(v)
    };

    let eval_bih_cell = |buf: &[f32], il: usize, xl: usize| -> Option<(usize, f32, f32)> {
        let idx = il * n_xl + xl;
        let ii = il as isize;
        let xx = xl as isize;

        let n1 = [
            get_v(buf, ii, xx, ii - 1, xx),
            get_v(buf, ii, xx, ii + 1, xx),
            get_v(buf, ii, xx, ii, xx - 1),
            get_v(buf, ii, xx, ii, xx + 1),
        ];
        let mut h_sum = 0.0f32;
        let mut h_cnt = 0.0f32;
        for v in n1.into_iter().flatten() {
            h_sum += v;
            h_cnt += 1.0;
        }
        if h_cnt == 0.0 {
            return None;
        }
        let z_harm = h_sum / h_cnt;

        let z_target = if let (Some(u), Some(d), Some(l), Some(r)) = (n1[0], n1[1], n1[2], n1[3])
            && let (Some(ul), Some(ur), Some(dl), Some(dr)) = (
                get_v(buf, ii, xx, ii - 1, xx - 1),
                get_v(buf, ii, xx, ii - 1, xx + 1),
                get_v(buf, ii, xx, ii + 1, xx - 1),
                get_v(buf, ii, xx, ii + 1, xx + 1),
            )
            && let (Some(uu), Some(dd), Some(ll), Some(rr)) = (
                get_v(buf, ii, xx, ii - 2, xx),
                get_v(buf, ii, xx, ii + 2, xx),
                get_v(buf, ii, xx, ii, xx - 2),
                get_v(buf, ii, xx, ii, xx + 2),
            )
        {
            let z_bih = (8.0 * (u + d + l + r) - 2.0 * (ul + ur + dl + dr) - (uu + dd + ll + rr))
                / 20.0;
            (1.0 - tension) * z_bih + tension * z_harm
        } else {
            z_harm
        };

        let old = buf[idx];
        let next = (old + omega_bih * (z_target - old)).clamp(z_lo, z_hi);
        Some((idx, next, (next - old).abs()))
    };

    let mut bih_updates: Vec<(usize, f32, f32)> = Vec::new();
    for iter in 0..max_iters {
        if iter % 8 == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            let pct = 36 + ((iter * 48) / max_iters) as u32;
            set_pct(progress_pct, pct);
        }
        let mut max_delta = 0.0f32;
        for cells in &color9 {
            if cells.len() >= 256 {
                bih_updates.clear();
                bih_updates.par_extend(
                    cells
                        .par_iter()
                        .filter_map(|&(il, xl)| eval_bih_cell(&vals, il, xl)),
                );
                for &(idx, next, delta) in &bih_updates {
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    vals[idx] = next;
                }
            } else {
                for &(il, xl) in cells {
                    if let Some((idx, next, delta)) = eval_bih_cell(&vals, il, xl) {
                        if delta > max_delta {
                            max_delta = delta;
                        }
                        vals[idx] = next;
                    }
                }
            }
        }
        if max_delta < 1e-3 {
            break;
        }
    }

    for &(il, xl) in &active_indices {
        let idx = il * n_xl + xl;
        z_grid[idx] = vals[idx];
    }
    set_pct(progress_pct, 84);
    Ok(())
}

/// Fault-respecting 2D Delaunay TIN interpolation (Bowyer–Watson) over `target_mask`.
#[allow(clippy::too_many_arguments)]
fn solve_delaunay_tin_masked(
    z_grid: &mut [f32],
    n_il: usize,
    n_xl: usize,
    target_mask: &[bool],
    barriers: &FaultBarrierField,
    max_edge_dist: f32,
    clamp_min: f32,
    clamp_max: f32,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<(), String> {
    // Collect boundary picks (picked cells adjacent to a target cell or unpicked gap) so dense
    // 1024x1024 horizons triangulate in milliseconds without wasting vertices on solid interiors!
    let mut sites = collect_interpolation_control_points(z_grid, n_il, n_xl, target_mask, 6_000);
    if sites.len() < 3 {
        return Ok(());
    }
    set_pct(progress_pct, 32);

    // Deterministic Bowyer-Watson 2D Delaunay triangulation
    let tris = bowyer_watson_delaunay(&sites, cancel, progress_pct, 32, 66)?;
    if tris.is_empty() {
        return Ok(());
    }

    let max_edge_sq = max_edge_dist * max_edge_dist;
    let total_tris = tris.len().max(1);
    for (ti, &[ia, ib, ic]) in tris.iter().enumerate() {
        if ti % 256 == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            set_pct(progress_pct, 66 + ((ti * 18) / total_tris) as u32);
        }
        let a = sites[ia];
        let b = sites[ib];
        let c = sites[ic];

        // Reject overly long triangles exceeding OpendTect's Max Distance cutoff
        let d_ab = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
        let d_bc = (b[0] - c[0]).powi(2) + (b[1] - c[1]).powi(2);
        let d_ca = (c[0] - a[0]).powi(2) + (c[1] - a[1]).powi(2);
        if d_ab > max_edge_sq || d_bc > max_edge_sq || d_ca > max_edge_sq {
            continue;
        }

        // Reject any triangle whose edges cross a continuous 3D fault plane or tear-cliff wall!
        let pa = [a[0], a[1]];
        let pb = [b[0], b[1]];
        let pc = [c[0], c[1]];
        if barriers.segment_blocked(pa, pb)
            || barriers.segment_blocked(pb, pc)
            || barriers.segment_blocked(pc, pa)
        {
            continue;
        }

        // Rasterize triangle bounding box onto `target_mask` via exact barycentric interpolation
        let i0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
        let i1 = (a[0].max(b[0]).max(c[0]).ceil().max(0.0) as usize).min(n_il - 1);
        let x0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
        let x1 = (a[1].max(b[1]).max(c[1]).ceil().max(0.0) as usize).min(n_xl - 1);

        let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if denom.abs() < 1e-6 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        for il in i0..=i1 {
            let py = il as f32;
            for xl in x0..=x1 {
                let idx = il * n_xl + xl;
                if !target_mask[idx] || barriers.wall[idx] {
                    continue;
                }
                let px = xl as f32;
                let w0 = ((b[1] - c[1]) * (py - c[0]) + (c[0] - b[0]) * (px - c[1])) * inv_denom;
                let w1 = ((c[1] - a[1]) * (py - c[0]) + (a[0] - c[0]) * (px - c[1])) * inv_denom;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let z_val = (w0 * a[2] + w1 * b[2] + w2 * c[2]).clamp(clamp_min, clamp_max);
                    z_grid[idx] = z_val;
                }
            }
        }
    }
    sites.clear();
    set_pct(progress_pct, 84);
    Ok(())
}

/// Line-of-sight Fault-Aware Inverse Distance Weighting (`w = 1 / d^p`) with spatial bucketing.
#[allow(clippy::too_many_arguments)]
fn solve_fault_idw_masked(
    z_grid: &mut [f32],
    n_il: usize,
    n_xl: usize,
    target_mask: &[bool],
    barriers: &FaultBarrierField,
    search_radius: f32,
    power: f32,
    clamp_min: f32,
    clamp_max: f32,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<(), String> {
    let sites = collect_interpolation_control_points(z_grid, n_il, n_xl, target_mask, 48_000);
    if sites.is_empty() {
        return Ok(());
    }

    let cell_sz = (search_radius / 4.0).clamp(4.0, 32.0);
    let gx_n = ((n_il as f32 / cell_sz).ceil() as usize).max(1);
    let gy_n = ((n_xl as f32 / cell_sz).ceil() as usize).max(1);
    let mut buckets: Vec<Vec<[f32; 3]>> = vec![Vec::new(); gx_n * gy_n];
    for &s in &sites {
        let bx = ((s[0] / cell_sz) as usize).min(gx_n - 1);
        let by = ((s[1] / cell_sz) as usize).min(gy_n - 1);
        buckets[bx * gy_n + by].push(s);
    }

    let r_sq = search_radius * search_radius;
    let b_rad = (search_radius / cell_sz).ceil() as isize;
    let half_p = power * 0.5;

    let targets: Vec<(usize, usize)> = (0..n_il)
        .flat_map(|il| (0..n_xl).map(move |xl| (il, xl)))
        .filter(|&(il, xl)| target_mask[il * n_xl + xl] && !barriers.wall[il * n_xl + xl])
        .collect();
    let total_t = targets.len().max(1);
    let done_counter = AtomicUsize::new(0);
    let out_vals: Result<Vec<Option<(usize, f32)>>, String> = targets
        .par_iter()
        .map(|&(il, xl)| {
            let done = done_counter.fetch_add(1, Ordering::Relaxed);
            if done % 512 == 0 {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err("Cancelled".into());
                }
                set_pct(progress_pct, 26 + ((done * 58) / total_t) as u32);
            }
            let q = [il as f32, xl as f32];
            let bx0 = ((q[0] / cell_sz) as isize).clamp(0, gx_n as isize - 1);
            let by0 = ((q[1] / cell_sz) as isize).clamp(0, gy_n as isize - 1);
            let mut w_sum = 0.0f64;
            let mut wz_sum = 0.0f64;

            let bx_lo = (bx0 - b_rad).max(0) as usize;
            let bx_hi = (bx0 + b_rad).min(gx_n as isize - 1) as usize;
            let by_lo = (by0 - b_rad).max(0) as usize;
            let by_hi = (by0 + b_rad).min(gy_n as isize - 1) as usize;

            for bx in bx_lo..=bx_hi {
                for by in by_lo..=by_hi {
                    for &s in &buckets[bx * gy_n + by] {
                        let d2 = (s[0] - q[0]).powi(2) + (s[1] - q[1]).powi(2);
                        if d2 > r_sq || d2 < 1e-8 {
                            continue;
                        }
                        // Line-of-sight fault barrier check (includes tear-cliff walls): never blend across faults!
                        if barriers.segment_blocked(q, [s[0], s[1]]) {
                            continue;
                        }
                        let w = 1.0 / (d2 as f64).powf(half_p as f64);
                        w_sum += w;
                        wz_sum += w * s[2] as f64;
                    }
                }
            }
            Ok((w_sum > 1e-12).then_some((il * n_xl + xl, (wz_sum / w_sum) as f32)))
        })
        .collect();

    for (idx, v) in out_vals?.into_iter().flatten() {
        z_grid[idx] = v.clamp(clamp_min, clamp_max);
    }
    set_pct(progress_pct, 84);
    Ok(())
}

/// Collect picked control points relevant to interpolating `target_mask`.
/// Prefers boundary picks (adjacent to unpicked cells) when the horizon is dense, and uniformly
/// thins if `max_sites` is exceeded so Bowyer–Watson TIN stays responsive on 1024×1024+ cubes.
fn collect_interpolation_control_points(
    z_grid: &[f32],
    n_il: usize,
    n_xl: usize,
    target_mask: &[bool],
    max_sites: usize,
) -> Vec<[f32; 3]> {
    let mut all_picks = Vec::new();
    let mut boundary_picks = Vec::new();
    const DIRS8: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];

    for il in 0..n_il {
        for xl in 0..n_xl {
            let v = z_grid[il * n_xl + xl];
            if !v.is_finite() {
                continue;
            }
            let pt = [il as f32, xl as f32, v];
            all_picks.push(pt);
            let mut touches_open = false;
            for &(di, dx) in &DIRS8 {
                let ni = il as isize + di;
                let nx = xl as isize + dx;
                if ni >= 0 && nx >= 0 && ni < n_il as isize && nx < n_xl as isize {
                    let nidx = ni as usize * n_xl + nx as usize;
                    if !z_grid[nidx].is_finite() || target_mask[nidx] {
                        touches_open = true;
                        break;
                    }
                }
            }
            if touches_open {
                boundary_picks.push(pt);
            }
        }
    }

    let chosen = if all_picks.len() <= max_sites {
        all_picks
    } else if boundary_picks.len() >= 3 {
        boundary_picks
    } else {
        all_picks
    };

    if chosen.len() <= max_sites {
        return chosen;
    }
    let step = chosen.len().div_ceil(max_sites);
    chosen.into_iter().step_by(step).collect()
}

/// Pure-Rust 2D Bowyer–Watson Delaunay triangulation returning triangle index triples `[i, j, k]`.
fn bowyer_watson_delaunay(
    pts: &[[f32; 3]],
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
    pct_start: u32,
    pct_end: u32,
) -> Result<Vec<[usize; 3]>, String> {
    let n = pts.len();
    if n < 3 {
        return Ok(Vec::new());
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut coords: Vec<[f64; 2]> = Vec::with_capacity(n + 3);
    for p in pts {
        let x = p[0] as f64;
        let y = p[1] as f64;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        coords.push([x, y]);
    }

    let dx = (max_x - min_x).max(1.0);
    let dy = (max_y - min_y).max(1.0);
    let delta = dx.max(dy) * 10.0;
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);

    // Super-triangle vertices appended at indices n, n+1, n+2
    let st0 = n;
    let st1 = n + 1;
    let st2 = n + 2;
    coords.push([mid_x - 2.0 * delta, mid_y - delta]);
    coords.push([mid_x, mid_y + 2.0 * delta]);
    coords.push([mid_x + 2.0 * delta, mid_y - delta]);

    #[derive(Clone, Copy)]
    struct Tri {
        v: [usize; 3],
        cx: f64,
        cy: f64,
        r2: f64,
    }

    let make_tri = |a: usize, b: usize, c: usize, coords: &[[f64; 2]]| -> Option<Tri> {
        let (ax, ay) = (coords[a][0], coords[a][1]);
        let (bx, by) = (coords[b][0], coords[b][1]);
        let (cx, cy) = (coords[c][0], coords[c][1]);
        let d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
        if d.abs() < 1e-10 {
            return None;
        }
        let a2 = ax * ax + ay * ay;
        let b2 = bx * bx + by * by;
        let c2 = cx * cx + cy * cy;
        let ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
        let uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
        let r2 = (ux - ax) * (ux - ax) + (uy - ay) * (uy - ay);
        Some(Tri {
            v: [a, b, c],
            cx: ux,
            cy: uy,
            r2,
        })
    };

    let Some(super_tri) = make_tri(st0, st1, st2, &coords) else {
        return Ok(Vec::new());
    };
    let mut tris = Vec::with_capacity(n * 2 + 8);
    tris.push(super_tri);

    // Sort insertion order along X to keep active circumcircle scan cache-friendly
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        coords[i][0]
            .total_cmp(&coords[j][0])
            .then_with(|| coords[i][1].total_cmp(&coords[j][1]))
    });

    let mut bad_edges: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut next_tris: Vec<Tri> = Vec::with_capacity(n * 2 + 8);
    let pct_span = pct_end.saturating_sub(pct_start);

    for (step, &pi) in order.iter().enumerate() {
        if step % 128 == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            set_pct(progress_pct, pct_start + ((step * pct_span as usize) / n.max(1)) as u32);
        }
        let px = coords[pi][0];
        let py = coords[pi][1];
        bad_edges.clear();
        next_tris.clear();

        for &t in &tris {
            let d2 = (px - t.cx) * (px - t.cx) + (py - t.cy) * (py - t.cy);
            if d2 <= t.r2 + 1e-8 {
                bad_edges.push((t.v[0], t.v[1]));
                bad_edges.push((t.v[1], t.v[2]));
                bad_edges.push((t.v[2], t.v[0]));
            } else {
                next_tris.push(t);
            }
        }

        // Keep only boundary edges of the polygonal cavity (edges that appear once)
        for i in 0..bad_edges.len() {
            let (u, v) = bad_edges[i];
            let mut shared = false;
            for (j, &(ou, ov)) in bad_edges.iter().enumerate() {
                if i != j && ((u == ou && v == ov) || (u == ov && v == ou)) {
                    shared = true;
                    break;
                }
            }
            if !shared && let Some(nt) = make_tri(u, v, pi, &coords) {
                next_tris.push(nt);
            }
        }
        std::mem::swap(&mut tris, &mut next_tris);
    }

    Ok(tris
        .into_iter()
        .filter(|t| t.v[0] < n && t.v[1] < n && t.v[2] < n)
        .map(|t| t.v)
        .collect())
}

/// Andrew's monotone chain 2D convex hull (`O(N log N)`), returning CCW vertices.
fn convex_hull_2d(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5);
    if p.len() < 3 {
        return p;
    }

    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f64 {
        (a[0] as f64 - o[0] as f64) * (b[1] as f64 - o[1] as f64)
            - (a[1] as f64 - o[1] as f64) * (b[0] as f64 - o[0] as f64)
    };

    let mut lower: Vec<[f32; 2]> = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper: Vec<[f32; 2]> = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn point_in_convex_hull(pt: [f32; 2], hull: &[[f32; 2]]) -> bool {
    let n = hull.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = hull[i];
        let b = hull[(i + 1) % n];
        let c = (b[0] as f64 - a[0] as f64) * (pt[1] as f64 - a[1] as f64)
            - (b[1] as f64 - a[1] as f64) * (pt[0] as f64 - a[0] as f64);
        if c < -1e-6 {
            return false;
        }
    }
    true
}

fn smooth_respecting_barriers(
    z_grid: &mut [f32],
    n_il: usize,
    n_xl: usize,
    barriers: &FaultBarrierField,
    max_tear: f32,
    passes: usize,
) {
    let tear_lim = max_tear.max(1.0);
    let mut next = z_grid.to_vec();
    for _ in 0..passes {
        next.par_chunks_mut(n_xl)
            .enumerate()
            .for_each(|(il, next_row)| {
                let il0 = il.saturating_sub(1);
                let il1 = (il + 1).min(n_il - 1);
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    let zc = z_grid[idx];
                    if !zc.is_finite() || barriers.wall[idx] {
                        next_row[xl] = zc;
                        continue;
                    }
                    let mut sum = zc * 2.0;
                    let mut wsum = 2.0f32;
                    let xl0 = xl.saturating_sub(1);
                    let xl1 = (xl + 1).min(n_xl - 1);
                    for ni in il0..=il1 {
                        for nx in xl0..=xl1 {
                            if ni == il && nx == xl {
                                continue;
                            }
                            let nidx = ni * n_xl + nx;
                            if barriers.wall[nidx] {
                                continue;
                            }
                            let zn = z_grid[nidx];
                            if zn.is_finite() && (zn - zc).abs() <= tear_lim {
                                let w = if ni == il || nx == xl { 1.0 } else { 0.5 };
                                sum += zn * w;
                                wsum += w;
                            }
                        }
                    }
                    next_row[xl] = sum / wsum;
                }
            });
        z_grid.copy_from_slice(&next);
    }
}

/// Sample local seismic bedding dip `(p_il, p_xl)` (samples/trace) and continuity weight `[0..1]`
/// at `(il, xl, z_f)` either from a precomputed GST SteeringCube or on-the-fly from a local
/// 3×3×5 least-squares seismic gradient tensor.
fn sample_local_dip_and_coh(
    il: usize,
    xl: usize,
    z_f: f32,
    trend: SeismicTrendInputs<'_>,
) -> (f32, f32, f32) {
    if let (Some(dil), Some(dxl)) = (trend.dip_il, trend.dip_xl) {
        let di = il.min(dil.layout.n_il.saturating_sub(1));
        let dx = xl.min(dil.layout.n_xl.saturating_sub(1));
        let n_z = dil.layout.n_z;
        if n_z > 0 {
            let zc = z_f.clamp(0.0, (n_z - 1) as f32);
            let z0 = zc.floor() as usize;
            let z1 = (z0 + 1).min(n_z - 1);
            let f = zc - z0 as f32;
            let pi = (dil.get(di, dx, z0) * (1.0 - f) + dil.get(di, dx, z1) * f).clamp(-4.5, 4.5);
            let px = (dxl.get(di, dx, z0) * (1.0 - f) + dxl.get(di, dx, z1) * f).clamp(-4.5, 4.5);
            let c = trend
                .coherence
                .map(|cb| {
                    let ci = il.min(cb.layout.n_il.saturating_sub(1));
                    let cx = xl.min(cb.layout.n_xl.saturating_sub(1));
                    let cz0 = z0.min(cb.layout.n_z.saturating_sub(1));
                    let cz1 = z1.min(cb.layout.n_z.saturating_sub(1));
                    (cb.get(ci, cx, cz0) * (1.0 - f) + cb.get(ci, cx, cz1) * f).clamp(0.0, 1.0)
                })
                .unwrap_or(0.85);
            return (
                if pi.is_finite() { pi } else { 0.0 },
                if px.is_finite() { px } else { 0.0 },
                if c.is_finite() { c } else { 0.5 },
            );
        }
    }

    // On-the-fly 3D local gradient structure tensor (fast fallback when GST cubes aren't precomputed)
    let Some(seis) = trend.seismic else {
        return (0.0, 0.0, 0.5);
    };
    let (n_il, n_xl, n_z) = (seis.layout.n_il, seis.layout.n_xl, seis.layout.n_z);
    if n_il < 3 || n_xl < 3 || n_z < 5 {
        return (0.0, 0.0, 0.5);
    }
    let ci = il.clamp(1, n_il - 2);
    let cx = xl.clamp(1, n_xl - 2);
    let cz = (z_f.round() as isize).clamp(2, (n_z - 3) as isize) as usize;

    let mut g_zz = 0.0f64;
    let mut g_iz = 0.0f64;
    let mut g_xz = 0.0f64;
    let mut g_ii = 0.0f64;
    let mut g_xx = 0.0f64;
    for di in -1isize..=1 {
        let qi = (ci as isize + di).clamp(1, (n_il - 2) as isize) as usize;
        for dx in -1isize..=1 {
            let qx = (cx as isize + dx).clamp(1, (n_xl - 2) as isize) as usize;
            let trc_c = seis.trace(qi, qx);
            let trc_im = seis.trace(qi - 1, qx);
            let trc_ip = seis.trace(qi + 1, qx);
            let trc_xm = seis.trace(qi, qx - 1);
            let trc_xp = seis.trace(qi, qx + 1);
            for dz in -2isize..=2 {
                let qz = (cz as isize + dz).clamp(1, (n_z - 2) as isize) as usize;
                let gi = 0.5 * (trc_ip[qz] - trc_im[qz]) as f64;
                let gx = 0.5 * (trc_xp[qz] - trc_xm[qz]) as f64;
                let gz = 0.5 * (trc_c[qz + 1] - trc_c[qz - 1]) as f64;
                g_zz += gz * gz;
                g_iz += gi * gz;
                g_xz += gx * gz;
                g_ii += gi * gi;
                g_xx += gx * gx;
            }
        }
    }
    if g_zz < 1e-10 {
        return (0.0, 0.0, 0.25);
    }
    let reg = 0.02 * (g_zz + g_ii + g_xx).max(1e-10);
    let p_il = (-g_iz / (g_zz + reg)).clamp(-3.5, 3.5) as f32;
    let p_xl = (-g_xz / (g_zz + reg)).clamp(-3.5, 3.5) as f32;
    let total_e = (g_zz + g_ii + g_xx).max(1e-10);
    let coh = (g_zz / total_e).sqrt().clamp(0.15, 1.0) as f32;
    (p_il, p_xl, coh)
}

/// Fault-safe 3×3 median Background Steering filter on a 2D horizon-level dip field (inspired by
/// OpendTect's Background SteeringCube: suppresses local trace noise while keeping real structural dips).
fn median_filter_dip_plane(
    src: &[f32],
    valid: &[bool],
    barriers: &FaultBarrierField,
    n_il: usize,
    n_xl: usize,
) -> Vec<f32> {
    let mut dst = src.to_vec();
    dst.par_chunks_mut(n_xl)
        .enumerate()
        .for_each(|(il, dst_row)| {
            let mut buf = [0.0f32; 9];
            for xl in 0..n_xl {
                let idx = il * n_xl + xl;
                if !valid[idx] || barriers.wall[idx] {
                    continue;
                }
                let mut cnt = 0usize;
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let ni = il as isize + di;
                        let nx = xl as isize + dx;
                        if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                            continue;
                        }
                        let ni = ni as usize;
                        let nx = nx as usize;
                        let nidx = ni * n_xl + nx;
                        if valid[nidx]
                            && !barriers.wall[nidx]
                            && !barriers
                                .segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                        {
                            buf[cnt] = src[nidx];
                            cnt += 1;
                        }
                    }
                }
                if cnt >= 3 {
                    buf[..cnt].sort_by(|a, b| a.total_cmp(b));
                    dst_row[xl] = buf[cnt / 2];
                }
            }
        });
    dst
}

/// Solve an OpendTect-style Background-SteeringCube **Seismic Dip-Trend Surface** `Z_trend(il, xl)`
/// over all active cells (control picks + reachable `target_mask`), strictly blocked across
/// `FaultBarrierField`. Softly anchored at control picks (`anchor_w = 0.06`) so each fault block
/// floats at the right stratigraphic level while remaining smoothly aligned to the 3D dip field,
/// ready for exact residual minimum-curvature gridding!
#[allow(clippy::too_many_arguments)]
fn solve_seismic_dip_trend_surface(
    z_picks: &[f32],
    n_il: usize,
    n_xl: usize,
    target_mask: &[bool],
    barriers: &FaultBarrierField,
    trend: SeismicTrendInputs<'_>,
    max_reach: usize,
    max_z: f32,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<Option<Vec<f32>>, String> {
    let total = n_il * n_xl;
    let mut vals = z_picks.to_vec();
    let mut dist = vec![u32::MAX; total];
    let mut domain = vec![false; total];
    let mut queue = VecDeque::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            if z_picks[idx].is_finite() {
                dist[idx] = 0;
                domain[idx] = true;
                queue.push_back((il, xl));
            }
        }
    }
    if queue.is_empty() {
        return Ok(None);
    }

    // Step 1: Dip-steered multi-source BFS warm start strictly inside each fault block!
    const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let reach_u32 = max_reach.max(1) as u32;
    while let Some((il, xl)) = queue.pop_front() {
        let idx = il * n_xl + xl;
        let d = dist[idx];
        if d >= reach_u32 {
            continue;
        }
        let zc = vals[idx];
        let (p_il, p_xl, _) = sample_local_dip_and_coh(il, xl, zc, trend);
        for &(di, dx) in &DIRS4 {
            let ni = il as isize + di;
            let nx = xl as isize + dx;
            if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                continue;
            }
            let ni = ni as usize;
            let nx = nx as usize;
            let nidx = ni * n_xl + nx;
            if !target_mask[nidx]
                || barriers.wall[nidx]
                || barriers.segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                || dist[nidx] != u32::MAX
            {
                continue;
            }
            dist[nidx] = d + 1;
            vals[nidx] = (zc + p_il * di as f32 + p_xl * dx as f32).clamp(0.0, max_z);
            domain[nidx] = true;
            queue.push_back((ni, nx));
        }
    }

    let domain_cells: Vec<(usize, usize)> = (0..n_il)
        .flat_map(|il| (0..n_xl).map(move |xl| (il, xl)))
        .filter(|&(il, xl)| domain[il * n_xl + xl])
        .collect();
    if domain_cells.is_empty() {
        return Ok(None);
    }

    let mut domain_parity: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
    for &(il, xl) in &domain_cells {
        domain_parity[(il + xl) % 2].push((il, xl));
    }

    let mut dip_i_raw = vec![0.0f32; total];
    let mut dip_x_raw = vec![0.0f32; total];
    let mut coh_plane = vec![0.5f32; total];
    let omega = 1.46f32;
    let outer_stages = 4usize;
    let inner_sweeps = 34usize;
    let mut sweep_updates: Vec<(usize, f32, f32)> = Vec::new();

    // Step 2: Iterative Background-SteeringCube Weighted Dip Integration PDE
    for stage in 0..outer_stages {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err("Cancelled".into());
        }
        set_pct(progress_pct, 25 + (stage as u32) * 8);

        dip_i_raw
            .par_chunks_mut(n_xl)
            .zip(dip_x_raw.par_chunks_mut(n_xl))
            .zip(coh_plane.par_chunks_mut(n_xl))
            .enumerate()
            .for_each(|(il, ((di_row, dx_row), c_row))| {
                let row_off = il * n_xl;
                for xl in 0..n_xl {
                    let idx = row_off + xl;
                    if !domain[idx] {
                        continue;
                    }
                    let (pi, px, c) = sample_local_dip_and_coh(il, xl, vals[idx], trend);
                    di_row[xl] = pi;
                    dx_row[xl] = px;
                    c_row[xl] = c;
                }
            });
        let dip_i = median_filter_dip_plane(&dip_i_raw, &domain, barriers, n_il, n_xl);
        let dip_x = median_filter_dip_plane(&dip_x_raw, &domain, barriers, n_il, n_xl);

        let eval_trend_cell = |buf: &[f32], il: usize, xl: usize| -> Option<(usize, f32, f32)> {
            let idx = il * n_xl + xl;
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            let c_self = coh_plane[idx];

            // Soft anchor at control picks keeps Z_trend tied to the right fault-block
            // datum without introducing sharp local kinks (residual biharmonic handles exact fit!)
            if z_picks[idx].is_finite() {
                let w_pin = 0.08f32;
                num += w_pin * z_picks[idx];
                den += w_pin;
            }

            for &(di, dx) in &DIRS4 {
                let ni = il as isize + di;
                let nx = xl as isize + dx;
                if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                    continue;
                }
                let ni = ni as usize;
                let nx = nx as usize;
                let nidx = ni * n_xl + nx;
                if !domain[nidx]
                    || barriers.wall[nidx]
                    || barriers.segment_blocked([il as f32, xl as f32], [ni as f32, nx as f32])
                {
                    continue;
                }
                let p_il_mid = 0.5 * (dip_i[idx] + dip_i[nidx]);
                let p_xl_mid = 0.5 * (dip_x[idx] + dip_x[nidx]);
                let z_pred = buf[nidx] - p_il_mid * di as f32 - p_xl_mid * dx as f32;
                let w = (c_self * coh_plane[nidx]).clamp(0.18, 1.0);
                num += w * z_pred;
                den += w;
            }

            if den > 1e-5 {
                let old = buf[idx];
                let target = (num / den).clamp(0.0, max_z);
                let next = (old + omega * (target - old)).clamp(0.0, max_z);
                Some((idx, next, (next - old).abs()))
            } else {
                None
            }
        };

        for sweep in 0..inner_sweeps {
            if sweep % 8 == 0 && cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            let mut max_delta = 0.0f32;
            for cells in &domain_parity {
                if cells.len() >= 512 {
                    sweep_updates.clear();
                    sweep_updates.par_extend(
                        cells
                            .par_iter()
                            .filter_map(|&(il, xl)| eval_trend_cell(&vals, il, xl)),
                    );
                    for &(idx, next, delta) in &sweep_updates {
                        if delta > max_delta {
                            max_delta = delta;
                        }
                        vals[idx] = next;
                    }
                } else {
                    for &(il, xl) in cells {
                        if let Some((idx, next, delta)) = eval_trend_cell(&vals, il, xl) {
                            if delta > max_delta {
                                max_delta = delta;
                            }
                            vals[idx] = next;
                        }
                    }
                }
            }
            if max_delta < 1e-3 {
                break;
            }
        }
    }
    set_pct(progress_pct, 58);
    Ok(Some(vals))
}

#[derive(Clone, Copy)]
struct RefineNode {
    score: f32,
    il: usize,
    xl: usize,
}
impl PartialEq for RefineNode {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.il == other.il && self.xl == other.xl
    }
}
impl Eq for RefineNode {}
impl PartialOrd for RefineNode {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for RefineNode {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.score.total_cmp(&other.score)
    }
}

#[inline]
fn sample_trc_linear(trc: &[f32], z: f32) -> f32 {
    let n = trc.len();
    if n == 0 {
        return 0.0;
    }
    let zc = z.clamp(0.0, (n - 1) as f32);
    let i0 = zc.floor() as usize;
    let i1 = (i0 + 1).min(n - 1);
    let f = zc - i0 as f32;
    trc[i0] * (1.0 - f) + trc[i1] * f
}

fn zero_mean_pearson(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let inv = 1.0 / n as f64;
    let ma = a[..n].iter().map(|&v| v as f64).sum::<f64>() * inv;
    let mb = b[..n].iter().map(|&v| v as f64).sum::<f64>() * inv;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for i in 0..n {
        let xa = a[i] as f64 - ma;
        let xb = b[i] as f64 - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den < 1e-10 {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0) as f32
    }
}

/// OpendTect MPE-style wavelet-locked continuous-reflector refinement over newly gridded cells.
///
/// Propagates outward in correlation-prioritized wavefront order from existing control picks,
/// locking gridded cells within `±2.5` samples onto the exact parabolic sub-sample reflector
/// ONLY when local waveform correlation (`>= min_corr`), global seed-wavelet match, amplitude
/// continuity, coherence, and 3D fault barriers all pass. Dimmed or incoherent zones remain
/// smoothly on the seismic-trend surface (`PickProvenance::Gridded`).
#[allow(clippy::too_many_arguments)]
fn refine_gridded_on_continuous_reflector(
    horizon: &mut Horizon3D,
    before_valid: &[bool],
    brick: &VolumeBrick,
    coherence: Option<&VolumeBrick>,
    barriers: &FaultBarrierField,
    dyn_faults: Option<&DynamicFaultBarrier3D>,
    event: TrackEvent,
    min_corr: f32,
    max_z: f32,
) -> (usize, f32) {
    const HW: usize = 5;
    const WLEN: usize = HW * 2 + 1;

    let n_il = horizon.n_il.min(brick.layout.n_il);
    let n_xl = horizon.n_xl.min(brick.layout.n_xl);
    let n_z = brick.layout.n_z;
    if n_il < 2 || n_xl < 2 || n_z < WLEN + 2 {
        return (0, 0.0);
    }

    // 1. Build median reference wavelet & amplitude from existing high-confidence control picks
    let mut ref_samples: [Vec<f32>; WLEN] = std::array::from_fn(|_| Vec::new());
    let mut ref_amps: Vec<f32> = Vec::new();
    let total_picks = before_valid.iter().filter(|&&b| b).count();
    let sample_stride = (total_picks / 256).max(1);
    let mut seen_p = 0usize;

    let mut visited = vec![false; horizon.n_il * horizon.n_xl];
    let mut heap = BinaryHeap::new();

    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * horizon.n_xl + xl;
            if before_valid[idx] && horizon.z_grid[idx].is_finite() {
                visited[idx] = true;
                heap.push(RefineNode {
                    score: 1.0,
                    il,
                    xl,
                });
                if seen_p % sample_stride == 0 {
                    let z = horizon.z_grid[idx];
                    let trc = brick.trace(il, xl);
                    ref_amps.push(sample_trc_linear(trc, z).abs());
                    for k in 0..WLEN {
                        ref_samples[k].push(sample_trc_linear(trc, z + k as f32 - HW as f32));
                    }
                }
                seen_p += 1;
            }
        }
    }
    if ref_amps.is_empty() {
        return (0, 0.0);
    }
    ref_amps.sort_by(|a, b| a.total_cmp(b));
    let ref_amp = ref_amps[ref_amps.len() / 2].max(1e-5);
    let mut ref_wave = [0.0f32; WLEN];
    for k in 0..WLEN {
        ref_samples[k].sort_by(|a, b| a.total_cmp(b));
        ref_wave[k] = ref_samples[k][ref_samples[k].len() / 2];
    }

    // 2. Wavefront correlation-prioritized continuous-reflector locking
    const DIRS8: [(isize, isize); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ];
    let min_ref_corr = (min_corr - 0.14).max(0.32);
    let mut src_win = [0.0f32; WLEN];
    let mut dst_win = [0.0f32; WLEN];
    let mut locked_cnt = 0usize;
    let mut corr_sum = 0.0f64;

    while let Some(node) = heap.pop() {
        let idx = node.il * horizon.n_xl + node.xl;
        let z_src = horizon.z_grid[idx];
        let src_trc = brick.trace(node.il, node.xl);
        for k in 0..WLEN {
            src_win[k] = sample_trc_linear(src_trc, z_src + k as f32 - HW as f32);
        }

        for &(di, dx) in &DIRS8 {
            let ni = node.il as isize + di;
            let nx = node.xl as isize + dx;
            if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                continue;
            }
            let ni = ni as usize;
            let nx = nx as usize;
            let nidx = ni * horizon.n_xl + nx;
            if visited[nidx] || before_valid[nidx] || !horizon.z_grid[nidx].is_finite() {
                continue;
            }
            if barriers.wall[nidx]
                || barriers.segment_blocked([node.il as f32, node.xl as f32], [ni as f32, nx as f32])
            {
                continue;
            }
            let z_est = horizon.z_grid[nidx];
            if let Some(df) = dyn_faults
                && df
                    .segment_crosses_fault_3d(
                        [node.il as f32, node.xl as f32, z_src],
                        [ni as f32, nx as f32, z_est],
                    )
                    .is_some()
            {
                continue;
            }
            if let Some(coh) = coherence {
                let zi = (z_est.round() as usize).min(coh.layout.n_z.saturating_sub(1));
                let cv = coh.get(
                    ni.min(coh.layout.n_il.saturating_sub(1)),
                    nx.min(coh.layout.n_xl.saturating_sub(1)),
                    zi,
                );
                if cv.is_finite() && cv < 0.28 {
                    visited[nidx] = true;
                    continue;
                }
            }

            let dst_trc = brick.trace(ni, nx);
            // Evaluate all matching event candidates within ±2.5 samples of trend elevation `z_est`
            let center = (z_est.round() as isize).clamp(1, (n_z - 2) as isize);
            let lo = (center - 2).max(1) as usize;
            let hi = (center + 2).min((n_z - 2) as isize) as usize;

            let parabolic = |z: usize, v0: f32, v1: f32, v2: f32| -> f32 {
                let denom = v0 - 2.0 * v1 + v2;
                if denom.abs() < 1e-6 {
                    z as f32
                } else {
                    z as f32 + (0.5 * (v0 - v2) / denom).clamp(-0.5, 0.5)
                }
            };

            let mut best: Option<(f32, f32, f32)> = None; // (combined_score, z_cand, r_nb)
            let mut eval_cand = |z_cand: f32| {
                if (z_cand - z_est).abs() > 2.5 {
                    return;
                }
                let amp = sample_trc_linear(dst_trc, z_cand).abs();
                let is_zero_x = matches!(
                    event,
                    TrackEvent::ZeroCrossingPosNeg | TrackEvent::ZeroCrossingNegPos
                );
                if !is_zero_x && (amp < ref_amp * 0.16 || amp > ref_amp * 6.0) {
                    return;
                }
                for k in 0..WLEN {
                    dst_win[k] = sample_trc_linear(dst_trc, z_cand + k as f32 - HW as f32);
                }
                let r_nb = zero_mean_pearson(&src_win, &dst_win);
                let r_ref = zero_mean_pearson(&ref_wave, &dst_win);
                if r_nb >= min_corr && r_ref >= min_ref_corr {
                    let dist_pen = 0.04 * (z_cand - z_est).abs();
                    let sc = 0.65 * r_nb + 0.35 * r_ref - dist_pen;
                    if best.is_none_or(|(bs, _, _)| sc > bs) {
                        best = Some((sc, z_cand, r_nb));
                    }
                }
            };

            match event {
                TrackEvent::Peak => {
                    for z in lo..=hi {
                        let (v0, v1, v2) = (dst_trc[z - 1], dst_trc[z], dst_trc[z + 1]);
                        if v1 >= v0 && v1 >= v2 && v1 > 0.0 {
                            eval_cand(parabolic(z, v0, v1, v2));
                        }
                    }
                }
                TrackEvent::Trough => {
                    for z in lo..=hi {
                        let (v0, v1, v2) = (dst_trc[z - 1], dst_trc[z], dst_trc[z + 1]);
                        if v1 <= v0 && v1 <= v2 && v1 < 0.0 {
                            eval_cand(parabolic(z, -v0, -v1, -v2));
                        }
                    }
                }
                TrackEvent::ZeroCrossingPosNeg => {
                    for z in lo..=hi {
                        if dst_trc[z] >= 0.0 && dst_trc[z + 1] < 0.0 {
                            let f = dst_trc[z] / (dst_trc[z] - dst_trc[z + 1]).max(1e-6);
                            eval_cand(z as f32 + f);
                        }
                    }
                }
                TrackEvent::ZeroCrossingNegPos => {
                    for z in lo..=hi {
                        if dst_trc[z] <= 0.0 && dst_trc[z + 1] > 0.0 {
                            let f = (-dst_trc[z]) / (dst_trc[z + 1] - dst_trc[z]).max(1e-6);
                            eval_cand(z as f32 + f);
                        }
                    }
                }
            }

            visited[nidx] = true;
            if let Some((sc, z_locked, r_nb)) = best {
                horizon.z_grid[nidx] = z_locked.clamp(0.0, max_z);
                horizon.provenance_grid[nidx] = PickProvenance::Tracked;
                horizon.confidence_grid[nidx] = sc.clamp(0.0, 1.0);
                locked_cnt += 1;
                corr_sum += r_nb as f64;
                heap.push(RefineNode {
                    score: sc,
                    il: ni,
                    xl: nx,
                });
            }
        }
    }

    let mean_r = if locked_cnt > 0 {
        (corr_sum / locked_cnt as f64) as f32
    } else {
        0.0
    };
    (locked_cnt, mean_r)
}

/// Measure RMS alignment error (in samples/trace) between the gridded horizon's local slopes
/// and the 3D seismic dip trend (ignoring fault-barrier edges).
fn measure_surface_dip_residual(
    z_grid: &[f32],
    n_il: usize,
    n_xl: usize,
    barriers: &FaultBarrierField,
    trend: SeismicTrendInputs<'_>,
) -> f32 {
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let step = ((n_il * n_xl) / 4096).max(1).isqrt().max(1);
    for il in (0..n_il.saturating_sub(1)).step_by(step) {
        for xl in (0..n_xl.saturating_sub(1)).step_by(step) {
            let idx = il * n_xl + xl;
            let zc = z_grid[idx];
            if !zc.is_finite() || barriers.wall[idx] {
                continue;
            }
            let (pi, px, _) = sample_local_dip_and_coh(il, xl, zc, trend);
            let idx_i = (il + 1) * n_xl + xl;
            if z_grid[idx_i].is_finite()
                && !barriers.wall[idx_i]
                && !barriers.segment_blocked([il as f32, xl as f32], [(il + 1) as f32, xl as f32])
            {
                let dz = z_grid[idx_i] - zc;
                let err = (dz - pi) as f64;
                sq += err * err;
                cnt += 1;
            }
            let idx_x = il * n_xl + (xl + 1);
            if z_grid[idx_x].is_finite()
                && !barriers.wall[idx_x]
                && !barriers.segment_blocked([il as f32, xl as f32], [il as f32, (xl + 1) as f32])
            {
                let dz = z_grid[idx_x] - zc;
                let err = (dz - px) as f64;
                sq += err * err;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        0.0
    } else {
        (sq / cnt as f64).sqrt() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    fn test_survey(n_il: usize, n_xl: usize, n_z: usize) -> SurvInfo {
        SurvInfo {
            name: "GridTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    #[test]
    fn only_holes_preserves_large_salt_gap_and_fills_small_pinholes() {
        let survey = test_survey(36, 36, 80);
        let mut h = Horizon3D::new("Top", 36, 36, [0.2, 0.9, 0.5, 1.0]);
        for il in 0..36 {
            for xl in 0..36 {
                // Small 3x3 pinhole around (8, 8) -> 9 cells (should be FILLED)
                let in_small = (7..=9).contains(&il) && (7..=9).contains(&xl);
                // Large 10x10 salt diapir around (22, 22) -> 100 cells (should stay OPEN)
                let in_salt = (18..=27).contains(&il) && (18..=27).contains(&xl);
                if !in_small && !in_salt {
                    h.set(il, xl, 30.0 + 0.1 * il as f32);
                }
            }
        }
        let cfg = HorizonGridConfig {
            algorithm: GridAlgorithm::MinimumCurvature,
            scope: GridScope::OnlyHoles,
            max_hole_size: Some(25),
            despike_before: false,
            ..Default::default()
        };
        let prog = AtomicU32::new(0);
        let rep = grid_horizon(&mut h, &survey, &[], None, None, &cfg, None, Some(&prog)).unwrap();
        assert_eq!(prog.load(Ordering::Relaxed), 100);
        assert_eq!(rep.holes_filled_count, 1);
        assert_eq!(rep.holes_preserved_count, 1);
        assert!(h.get(8, 8).is_some(), "small pinhole must be filled");
        assert!(h.get(22, 22).is_none(), "large salt diapir hole must stay open");
    }

    #[test]
    fn delaunay_tin_and_fault_idw_never_bleed_across_continuous_fault_plane() {
        let survey = test_survey(32, 32, 80);
        // Normal fault cutting across XL=16 with sticks ONLY at IL=2 and IL=30 (widely spaced!)
        let mut flt = FaultSurface::new("F1", [1.0, 0.2, 0.4, 1.0]);
        for &il in &[2.0f32, 30.0] {
            flt.start_new_stick();
            flt.add_pick(il, 16.0, 10.0);
            flt.add_pick(il, 16.0, 60.0);
        }

        // Sparse picks on both sides of the fault: footwall z=20 (XL<=13), hanging wall z=40 (XL>=19)
        let mut base = Horizon3D::new("Faulted", 32, 32, [0.2, 0.8, 0.9, 1.0]);
        for il in (2..30).step_by(4) {
            for xl in [4usize, 8, 12, 20, 24, 28] {
                base.set(il, xl, if xl < 16 { 20.0 } else { 40.0 });
            }
        }

        for algo in [
            GridAlgorithm::DelaunayTin,
            GridAlgorithm::InverseDistance,
            GridAlgorithm::MinimumCurvature,
        ] {
            let mut h = base.clone();
            let cfg = HorizonGridConfig {
                algorithm: algo,
                scope: GridScope::ConvexHull,
                max_search_radius: 14.0,
                respect_faults: true,
                despike_before: false,
                ..Default::default()
            };
            let rep = grid_horizon(
                &mut h,
                &survey,
                std::slice::from_ref(&flt),
                None,
                None,
                &cfg,
                None,
                None,
            )
            .expect("grid_horizon");
            assert_eq!(rep.active_fault_barriers, 1);
            // Footwall side (IL=16, XL=10) must stay ~20.0 (zero cross-fault bleeding from z=40!)
            if let Some(z_fw) = h.get(16, 10) {
                assert!(
                    (z_fw - 20.0).abs() < 0.5,
                    "{algo:?} bled across fault on footwall: z={z_fw}"
                );
            }
            // Hanging-wall side (IL=16, XL=22) must stay ~40.0 (zero cross-fault bleeding from z=20!)
            if let Some(z_hw) = h.get(16, 22) {
                assert!(
                    (z_hw - 40.0).abs() < 0.5,
                    "{algo:?} bled across fault on hanging wall: z={z_hw}"
                );
            }
        }
    }

    #[test]
    fn dip_guided_trend_recovers_hidden_anticline_crest_on_continuous_reflector() {
        let (n_il, n_xl, n_z) = (40, 40, 80);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seismic = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh.data.fill(0.95);

        // True buried 4-way anticline whose crest sits right in the middle of an unpicked interior!
        let true_z = |il: f32, xl: f32| -> f32 {
            let di = il - 20.0;
            let dx = xl - 20.0;
            44.0 - 12.0 * (-(di * di + dx * dx) / 72.0).exp()
        };
        for il in 0..n_il {
            for xl in 0..n_xl {
                let z0 = true_z(il as f32, xl as f32);
                let pi = 0.5 * (true_z(il as f32 + 1.0, xl as f32) - true_z(il as f32 - 1.0, xl as f32));
                let px = 0.5 * (true_z(il as f32, xl as f32 + 1.0) - true_z(il as f32, xl as f32 - 1.0));
                for z in 0..n_z {
                    let dz = z as f32 - z0;
                    // Ricker-like continuous reflector peaking at z == z0
                    let u = dz * 0.42;
                    let ricker = (1.0 - 2.0 * u * u) * (-u * u).exp();
                    let bg = 0.25 * ((dz * 0.55).cos());
                    seismic.set(il, xl, z, ricker + bg);
                    dip_il.set(il, xl, z, pi);
                    dip_xl.set(il, xl, z, px);
                }
            }
        }

        // Give picks ONLY on the outer flank ring (radius >= 12 traces — crest is 100% unpicked!)
        let mut h_geom = Horizon3D::new("GeomOnly", n_il, n_xl, [0.8, 0.4, 0.2, 1.0]);
        let mut h_dip = Horizon3D::new("DipTrend", n_il, n_xl, [0.2, 0.9, 0.5, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let r = ((il as f32 - 20.0).powi(2) + (xl as f32 - 20.0).powi(2)).sqrt();
                if r >= 12.0 {
                    let zt = true_z(il as f32, xl as f32);
                    h_geom.set(il, xl, zt);
                    h_dip.set(il, xl, zt);
                }
            }
        }

        // Plain geometric Minimum Curvature cuts across the flank and flattens the buried crest!
        let cfg_geom = HorizonGridConfig {
            algorithm: GridAlgorithm::MinimumCurvature,
            scope: GridScope::OnlyHoles,
            max_hole_size: None,
            follow_seismic_trend: false,
            snap_to_seismic: false,
            despike_before: false,
            ..Default::default()
        };
        grid_horizon(&mut h_geom, &survey, &[], None, None, &cfg_geom, None, None).unwrap();

        // OpendTect Dip-Guided Trend + Continuous-Reflector Refinement follows the seismic dip
        // right up over the crest and locks onto the continuous reflector!
        let cfg_dip = HorizonGridConfig {
            algorithm: GridAlgorithm::DipGuidedTrend,
            scope: GridScope::OnlyHoles,
            max_hole_size: None,
            follow_seismic_trend: true,
            snap_to_seismic: true,
            snap_event: TrackEvent::Peak,
            despike_before: false,
            ..Default::default()
        };
        let trend = SeismicTrendInputs {
            seismic: Some(&seismic),
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            coherence: Some(&coh),
        };
        let rep = grid_horizon_seismic_guided(
            &mut h_dip,
            &survey,
            &[],
            None,
            trend,
            &cfg_dip,
            None,
            None,
        )
        .unwrap();

        let z_true_crest = true_z(20.0, 20.0);
        let z_geom_crest = h_geom.get(20, 20).expect("geom crest");
        let z_dip_crest = h_dip.get(20, 20).expect("dip crest");
        let err_geom = (z_geom_crest - z_true_crest).abs();
        let err_dip = (z_dip_crest - z_true_crest).abs();
        assert!(rep.trend_guided, "expected seismic trend guidance");
        assert!(rep.snapped_cells > 200, "expected continuous reflector locking across crest");
        assert!(
            rep.mean_reflector_corr > 0.88,
            "expected high reflector correlation, got {}",
            rep.mean_reflector_corr
        );
        assert!(
            err_dip < 0.35 && err_dip < err_geom * 0.2,
            "DipGuidedTrend must accurately recover buried anticline crest (true={z_true_crest:.2}, dip={z_dip_crest:.2} err={err_dip:.2} vs geom={z_geom_crest:.2} err={err_geom:.2})"
        );
    }
}
