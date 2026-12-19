use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::fault::{
    FaultBarrierField, FaultHorizonCutoff, FaultSurface, build_continuous_fault_barriers,
    intersect_fault_with_horizon,
};
use crate::horizon::{Horizon3D, InterpGridRegion, TrackEvent, despike_horizon_grid};
use crate::polygon::Polygon3D;

/// OpendTect / Petrel-grade horizon gridding & surface interpolation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridAlgorithm {
    /// Smith & Wessel (1990) tensioned biharmonic minimum curvature (`∇⁴z = 0`) with continuous
    /// fault-plane barriers. Preserves anticline/syncline curvature without flattening domes.
    #[default]
    MinimumCurvature,
    /// Fault-respecting 2D Delaunay Triangulated Irregular Network (TIN) with optional max-edge
    /// cutoff. Fast, exact at every pick, zero overshoot.
    DelaunayTin,
    /// Line-of-sight fault-aware Inverse Distance Weighting (`w = 1 / d^p`) with spatial bucketing.
    InverseDistance,
}

impl GridAlgorithm {
    pub const ALL: [Self; 3] = [
        Self::MinimumCurvature,
        Self::DelaunayTin,
        Self::InverseDistance,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::MinimumCurvature => "Min Curvature",
            Self::DelaunayTin => "Delaunay TIN",
            Self::InverseDistance => "Fault IDW",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MinimumCurvature => "minimum_curvature",
            Self::DelaunayTin => "delaunay_tin",
            Self::InverseDistance => "idw",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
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
    /// Snap newly filled cells (within ±2 samples) to the nearest seismic event when a brick is provided.
    pub snap_to_seismic: bool,
    pub snap_event: TrackEvent,
}

impl Default for HorizonGridConfig {
    fn default() -> Self {
        Self {
            algorithm: GridAlgorithm::MinimumCurvature,
            scope: GridScope::OnlyHoles,
            max_hole_size: Some(2500),
            max_search_radius: 48.0,
            tension: 0.25,
            idw_power: 2.0,
            respect_faults: true,
            max_fault_tear: 5.5,
            despike_before: true,
            smooth_passes: 0,
            snap_to_seismic: false,
            snap_event: TrackEvent::Peak,
        }
    }
}

/// Quantitative report returned by [`grid_horizon`] for UI feedback and MCP/AI agent QC.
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
/// Supports cooperative cancellation (`cancel`) and live `0..=100%` progress (`progress_pct`)
/// so both interactive UI jobs and MCP tool calls stay responsive on multi-GB surveys.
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

    let before_valid: Vec<bool> = horizon.z_grid.iter().map(|v| v.is_finite()).collect();
    let max_z = survey.n_z().saturating_sub(1) as f32;
    let search_r = if cfg.max_search_radius > 0.0 {
        cfg.max_search_radius
    } else {
        (n_il.max(n_xl) as f32 * 0.5).max(32.0)
    };

    // 4. Execute selected interpolation algorithm over `target_mask` (progress 24..84%)
    let target_count = target_mask.iter().filter(|&&b| b).count();
    if target_count > 0 {
        match cfg.algorithm {
            GridAlgorithm::MinimumCurvature => {
                solve_minimum_curvature_masked(
                    &mut horizon.z_grid,
                    n_il,
                    n_xl,
                    &target_mask,
                    &barriers,
                    search_r.ceil() as usize,
                    cfg.tension,
                    cfg.max_fault_tear,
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
                    max_z,
                    cancel,
                    progress_pct,
                )?;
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

    // 6. Optional seismic event snapping on newly filled cells only (original picks stay pinned!)
    let mut snapped_cells = 0usize;
    if cfg.snap_to_seismic
        && let Some(brick) = seismic_brick
    {
        for il in 0..n_il.min(brick.layout.n_il) {
            for xl in 0..n_xl.min(brick.layout.n_xl) {
                let idx = il * n_xl + xl;
                if !before_valid[idx] && horizon.z_grid[idx].is_finite() {
                    let z_est = horizon.z_grid[idx];
                    if let Some(snapped) = snap_near_event(brick.trace(il, xl), z_est, 2, cfg.snap_event)
                        && (snapped - z_est).abs() <= 1.8
                    {
                        horizon.z_grid[idx] = snapped.clamp(0.0, max_z);
                        snapped_cells += 1;
                    }
                }
            }
        }
    }
    if let Some(brick) = seismic_brick {
        horizon.refresh_draped_amplitude(brick);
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
    max_z: f32,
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
            if !target_mask[nidx] || barriers.wall[nidx] || dist[nidx] != u32::MAX {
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

    let z_lo = (min_known - max_tear * 2.0).max(0.0);
    let z_hi = (max_known + max_tear * 2.0).min(max_z);
    let tension = tension.clamp(0.05, 0.85);
    let omega_lap = 1.45f32;
    let omega_bih = 1.32f32;

    // Step 2: 14 harmonic warm-up sweeps
    for _ in 0..14 {
        for parity in 0..2 {
            for &(il, xl) in &active_indices {
                if (il + xl) % 2 != parity {
                    continue;
                }
                let idx = il * n_xl + xl;
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for &(di, dx) in &DIRS4 {
                    let ni = il as isize + di;
                    let nx = xl as isize + dx;
                    if ni >= 0 && nx >= 0 && ni < n_il as isize && nx < n_xl as isize {
                        let nidx = ni as usize * n_xl + nx as usize;
                        if !barriers.wall[nidx] && vals[nidx].is_finite() {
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
    set_pct(progress_pct, 36);

    // Step 3: Tensioned 13-point Biharmonic Red-Black SOR
    let max_iters = (max_reach * 4).clamp(48, 220);
    let get_v = |buf: &[f32], il: isize, xl: isize| -> Option<f32> {
        if il < 0 || xl < 0 || il >= n_il as isize || xl >= n_xl as isize {
            return None;
        }
        let nidx = il as usize * n_xl + xl as usize;
        if barriers.wall[nidx] {
            return None;
        }
        let v = buf[nidx];
        v.is_finite().then_some(v)
    };

    for iter in 0..max_iters {
        if iter % 8 == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            let pct = 36 + ((iter * 48) / max_iters) as u32;
            set_pct(progress_pct, pct);
        }
        let mut max_delta = 0.0f32;
        for parity in 0..2 {
            for &(il, xl) in &active_indices {
                if (il + xl) % 2 != parity {
                    continue;
                }
                let idx = il * n_xl + xl;
                let ii = il as isize;
                let xx = xl as isize;

                // Harmonic 4-neighbor average
                let n1 = [
                    get_v(&vals, ii - 1, xx),
                    get_v(&vals, ii + 1, xx),
                    get_v(&vals, ii, xx - 1),
                    get_v(&vals, ii, xx + 1),
                ];
                let mut h_sum = 0.0f32;
                let mut h_cnt = 0.0f32;
                for v in n1.into_iter().flatten() {
                    h_sum += v;
                    h_cnt += 1.0;
                }
                if h_cnt == 0.0 {
                    continue;
                }
                let z_harm = h_sum / h_cnt;

                // Biharmonic 13-point stencil (falls back gracefully to harmonic near fault walls)
                let z_target = if let (Some(u), Some(d), Some(l), Some(r)) =
                    (n1[0], n1[1], n1[2], n1[3])
                    && let (Some(ul), Some(ur), Some(dl), Some(dr)) = (
                        get_v(&vals, ii - 1, xx - 1),
                        get_v(&vals, ii - 1, xx + 1),
                        get_v(&vals, ii + 1, xx - 1),
                        get_v(&vals, ii + 1, xx + 1),
                    )
                    && let (Some(uu), Some(dd), Some(ll), Some(rr)) = (
                        get_v(&vals, ii - 2, xx),
                        get_v(&vals, ii + 2, xx),
                        get_v(&vals, ii, xx - 2),
                        get_v(&vals, ii, xx + 2),
                    )
                {
                    let z_bih = (8.0 * (u + d + l + r)
                        - 2.0 * (ul + ur + dl + dr)
                        - (uu + dd + ll + rr))
                        / 20.0;
                    (1.0 - tension) * z_bih + tension * z_harm
                } else {
                    z_harm
                };

                let next = (vals[idx] + omega_bih * (z_target - vals[idx])).clamp(z_lo, z_hi);
                max_delta = max_delta.max((next - vals[idx]).abs());
                vals[idx] = next;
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
    max_z: f32,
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

        // Reject any triangle whose edges cross a continuous 3D fault plane barrier!
        let pa = [a[0], a[1]];
        let pb = [b[0], b[1]];
        let pc = [c[0], c[1]];
        if barriers.segment_crosses_fault(pa, pb)
            || barriers.segment_crosses_fault(pb, pc)
            || barriers.segment_crosses_fault(pc, pa)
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
                    let z_val = (w0 * a[2] + w1 * b[2] + w2 * c[2]).clamp(0.0, max_z);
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
    max_z: f32,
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
    let mut out_vals = Vec::with_capacity(targets.len());

    for (ti, &(il, xl)) in targets.iter().enumerate() {
        if ti % 512 == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            set_pct(progress_pct, 26 + ((ti * 58) / total_t) as u32);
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
                    // Line-of-sight fault barrier check: never blend footwall & hanging-wall picks!
                    if barriers.segment_crosses_fault(q, [s[0], s[1]]) {
                        continue;
                    }
                    let w = 1.0 / (d2 as f64).powf(half_p as f64);
                    w_sum += w;
                    wz_sum += w * s[2] as f64;
                }
            }
        }
        if w_sum > 1e-12 {
            out_vals.push((il * n_xl + xl, (wz_sum / w_sum) as f32));
        }
    }

    for (idx, v) in out_vals {
        z_grid[idx] = v.clamp(0.0, max_z);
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
        for il in 0..n_il {
            for xl in 0..n_xl {
                let idx = il * n_xl + xl;
                let zc = z_grid[idx];
                if !zc.is_finite() || barriers.wall[idx] {
                    next[idx] = zc;
                    continue;
                }
                let mut sum = zc * 2.0;
                let mut wsum = 2.0f32;
                let il0 = il.saturating_sub(1);
                let il1 = (il + 1).min(n_il - 1);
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
                next[idx] = sum / wsum;
            }
        }
        z_grid.copy_from_slice(&next);
    }
}

fn snap_near_event(trc: &[f32], z_est: f32, half_win: usize, event: TrackEvent) -> Option<f32> {
    let n_z = trc.len();
    if n_z < 3 {
        return None;
    }
    let center = (z_est.round() as isize).clamp(1, (n_z - 2) as isize);
    let lo = (center - half_win as isize).max(1) as usize;
    let hi = (center + half_win as isize).min((n_z - 2) as isize) as usize;
    let mut best: Option<(f32, f32)> = None;
    let mut consider = |z_cand: f32| {
        let d = (z_cand - z_est).abs();
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, z_cand));
        }
    };
    let parabolic = |z: usize, v0: f32, v1: f32, v2: f32| -> f32 {
        let denom = v0 - 2.0 * v1 + v2;
        if denom.abs() < 1e-6 {
            z as f32
        } else {
            let delta = (0.5 * (v0 - v2) / denom).clamp(-0.5, 0.5);
            z as f32 + delta
        }
    };
    match event {
        TrackEvent::Peak => {
            for z in lo..=hi {
                let (v0, v1, v2) = (trc[z - 1], trc[z], trc[z + 1]);
                if v1 >= v0 && v1 >= v2 && v1 > 0.0 {
                    consider(parabolic(z, v0, v1, v2));
                }
            }
        }
        TrackEvent::Trough => {
            for z in lo..=hi {
                let (v0, v1, v2) = (trc[z - 1], trc[z], trc[z + 1]);
                if v1 <= v0 && v1 <= v2 && v1 < 0.0 {
                    consider(parabolic(z, -v0, -v1, -v2));
                }
            }
        }
        TrackEvent::ZeroCrossingPosNeg => {
            for z in lo..=hi {
                if trc[z] >= 0.0 && trc[z + 1] < 0.0 {
                    let f = trc[z] / (trc[z] - trc[z + 1]).max(1e-6);
                    consider(z as f32 + f);
                }
            }
        }
        TrackEvent::ZeroCrossingNegPos => {
            for z in lo..=hi {
                if trc[z] <= 0.0 && trc[z + 1] > 0.0 {
                    let f = (-trc[z]) / (trc[z + 1] - trc[z]).max(1e-6);
                    consider(z as f32 + f);
                }
            }
        }
    }
    best.map(|(_, z)| z)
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
}
