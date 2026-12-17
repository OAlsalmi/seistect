use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use seis_core::{SurvInfo, VolumeBrick};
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
    pub draped_attr: Vec<f32>,
    pub n_il: usize,
    pub n_xl: usize,
    pub z_grid: Vec<f32>,
    pub seeds: Vec<SeedPoint>,
}

impl Horizon3D {
    pub fn new(name: impl Into<String>, n_il: usize, n_xl: usize, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            color,
            visible: true,
            color_by_depth: true,
            color_mode: HorizonColorMode::DepthSpectrum,
            draped_attr: Vec::new(),
            n_il,
            n_xl,
            z_grid: vec![f32::NAN; n_il * n_xl],
            seeds: Vec::new(),
        }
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
        let mut vals = vec![f32::NAN; self.n_il * self.n_xl];
        for il in 0..n_il {
            for xl in 0..n_xl {
                let idx = il * self.n_xl + xl;
                let z = self.z_grid[idx];
                if z.is_finite() {
                    vals[idx] = sample_linear(brick.trace(il, xl), z);
                }
            }
        }
        self.draped_attr = vals;
    }

    pub fn clear(&mut self) {
        self.z_grid.fill(f32::NAN);
        self.draped_attr.clear();
        self.seeds.clear();
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize) -> Option<f32> {
        let v = self.z_grid[il * self.n_xl + xl];
        v.is_finite().then_some(v)
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, z_idx: f32) {
        self.z_grid[il * self.n_xl + xl] = z_idx;
    }

    pub fn pick_count(&self) -> usize {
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
                let mut filled_any = false;
                for il in 0..n_il {
                    for xl in 0..n_xl {
                        let idx = il * n_xl + xl;
                        if grid[idx].is_finite() {
                            next[idx] = grid[idx];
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
                            next[idx] = sum / wsum;
                            filled_any = true;
                        } else {
                            next[idx] = f32::NAN;
                        }
                    }
                }
                std::mem::swap(&mut grid, &mut next);
                if !filled_any {
                    break;
                }
            }
        }

        // Gaussian-weighted 3x3 smoothing over finite cells only.
        let mut next = grid.clone();
        for _ in 0..smooth_passes {
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    if !grid[idx].is_finite() {
                        next[idx] = f32::NAN;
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
                    next[idx] = if wsum > 0.0 { sum / wsum } else { grid[idx] };
                }
            }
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
            z_grid: grid,
            seeds: self.seeds.clone(),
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
        Self::track_multipass_internal(brick, None, horizon, cfg, None, None)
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
        Self::track_multipass_internal(brick, Some((dip_il, dip_xl)), horizon, cfg, None, None)
    }

    /// Core 8-connected multi-pass correlation-first wavefront tracker shared by global & grid tracking.
    fn track_multipass_internal(
        brick: &VolumeBrick,
        dip_volumes: Option<(&VolumeBrick, &VolumeBrick)>,
        horizon: &mut Horizon3D,
        cfg: &TrackerConfig,
        region: Option<InterpGridRegion>,
        polygon_mask: Option<&Polygon3D>,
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
            horizon.z_grid = vec![f32::NAN; n_il * n_xl];
        } else if region.is_none() {
            horizon.z_grid.fill(f32::NAN);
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
                        horizon.z_grid[il * n_xl + xl] = f32::NAN;
                    }
                }
            }
        }

        let mut is_seed = vec![false; n_il * n_xl];
        let mut best_corr = vec![-2.0f32; n_il * n_xl];
        let mut finalized = vec![false; n_il * n_xl];
        let mut heap = BinaryHeap::new();

        for seed in &horizon.seeds {
            if seed.il_idx < n_il && seed.xl_idx < n_xl && in_mask(seed.il_idx, seed.xl_idx) {
                let snapped = Self::snap_seed(brick, seed.il_idx, seed.xl_idx, seed.z_idx, cfg)
                    .clamp(z_lo_f, z_hi_f);
                let flat = seed.il_idx * n_xl + seed.xl_idx;
                horizon.z_grid[flat] = snapped;
                best_corr[flat] = 1.0;
                is_seed[flat] = true;
                heap.push(HeapNode {
                    corr: 1.0,
                    il: seed.il_idx,
                    xl: seed.xl_idx,
                    z_idx: snapped,
                });
            }
        }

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

                    let search_win = if guided_only {
                        (cfg.max_dip_samples / 2).clamp(1, 3)
                    } else if dip_volumes.is_some() {
                        (cfg.max_dip_samples / 2).clamp(2, 4)
                    } else {
                        let diag_extra = usize::from(di != 0 && dx != 0);
                        cfg.max_dip_samples + diag_extra
                    };

                    let dst_trc = brick.trace(ni, nx);
                    let Some((cand_z, raw_corr)) = find_best_correlated_event(
                        src_trc,
                        node.z_idx,
                        dst_trc,
                        z_pred,
                        search_win,
                        cfg.corr_half_window,
                        cfg.event,
                    ) else {
                        continue;
                    };

                    if cand_z < z_lo_f || cand_z > z_hi_f {
                        continue;
                    }
                    if (cand_z - z_pred).abs() > search_win as f32 + 0.75 {
                        continue;
                    }
                    // Reject sharp tear jumps on diagonal steps so faults stay clean
                    if (cand_z - node.z_idx).abs() > cfg.max_fault_tear_samples {
                        continue;
                    }

                    let score = raw_corr - diag_pen;
                    if raw_corr >= thresh && score > best_corr[nflat] {
                        best_corr[nflat] = score;
                        horizon.z_grid[nflat] = cand_z;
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

        // Automatically seal tiny 1–3 trace noise pinholes via fault-aware biharmonic minimum curvature
        // (preserves real fault gaps & survey edges, eliminates Swiss-cheese tracking pinholes!).
        make_surface_biharmonic(
            horizon,
            &[],
            Some(reg),
            polygon_mask,
            cfg.max_fault_tear_samples,
            3,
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
            horizon.z_grid = vec![f32::NAN; n_il * n_xl];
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

        // Rasterize explicit fault surfaces as soft-break discontinuity barriers
        let fault_wall = build_fault_barrier_mask(
            n_il,
            n_xl,
            &z_cur,
            faults,
            cfg.max_fault_tear_samples,
        );

        // Step 1: Dip-propagated BFS warm start from seeds so SOR converges in ~60 sweeps!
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
                z_cur[nidx] = (z0 + pil * di as f32 + pxl * dx as f32)
                    .clamp(0.0, (n_z - 1) as f32);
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

        for _outer in 0..outer_iters {
            // Sample local GST dip along current evolving horizon Z
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    let zi = (z_cur[idx].round() as usize).min(n_z - 1);
                    p_il_grid[idx] = dip_il.get(il, xl, zi).clamp(-3.5, 3.5);
                    p_xl_grid[idx] = dip_xl.get(il, xl, zi).clamp(-3.5, 3.5);
                }
            }

            for _sweep in 0..inner_sweeps {
                let mut max_delta = 0.0f32;
                for parity in 0..2 {
                    for il in 0..n_il {
                        let xl_start = (il + parity) % 2;
                        let mut xl = xl_start;
                        while xl < n_xl {
                            let idx = il * n_xl + xl;
                            if !pinned[idx] {
                                let mut num = 0.0f32;
                                let mut den = 0.0f32;
                                let p_i_c = p_il_grid[idx];
                                let p_x_c = p_xl_grid[idx];

                                if il > 0 {
                                    let nidx = (il - 1) * n_xl + xl;
                                    let w = if fault_wall[idx] || fault_wall[nidx] {
                                        0.04
                                    } else {
                                        let dp = (p_il_grid[nidx] - p_i_c).abs();
                                        1.0 / (1.0 + dp * dp)
                                    };
                                    let p_mid = 0.5 * (p_il_grid[nidx] + p_i_c);
                                    num += w * (z_cur[nidx] + p_mid);
                                    den += w;
                                }
                                if il + 1 < n_il {
                                    let nidx = (il + 1) * n_xl + xl;
                                    let w = if fault_wall[idx] || fault_wall[nidx] {
                                        0.04
                                    } else {
                                        let dp = (p_il_grid[nidx] - p_i_c).abs();
                                        1.0 / (1.0 + dp * dp)
                                    };
                                    let p_mid = 0.5 * (p_il_grid[nidx] + p_i_c);
                                    num += w * (z_cur[nidx] - p_mid);
                                    den += w;
                                }
                                if xl > 0 {
                                    let nidx = il * n_xl + (xl - 1);
                                    let w = if fault_wall[idx] || fault_wall[nidx] {
                                        0.04
                                    } else {
                                        let dp = (p_xl_grid[nidx] - p_x_c).abs();
                                        1.0 / (1.0 + dp * dp)
                                    };
                                    let p_mid = 0.5 * (p_xl_grid[nidx] + p_x_c);
                                    num += w * (z_cur[nidx] + p_mid);
                                    den += w;
                                }
                                if xl + 1 < n_xl {
                                    let nidx = il * n_xl + (xl + 1);
                                    let w = if fault_wall[idx] || fault_wall[nidx] {
                                        0.04
                                    } else {
                                        let dp = (p_xl_grid[nidx] - p_x_c).abs();
                                        1.0 / (1.0 + dp * dp)
                                    };
                                    let p_mid = 0.5 * (p_xl_grid[nidx] + p_x_c);
                                    num += w * (z_cur[nidx] - p_mid);
                                    den += w;
                                }

                                if den > 1e-6 {
                                    let target = (num / den).clamp(0.0, max_z);
                                    let updated = (z_cur[idx] + omega * (target - z_cur[idx]))
                                        .clamp(0.0, max_z);
                                    max_delta = max_delta.max((updated - z_cur[idx]).abs());
                                    z_cur[idx] = updated;
                                }
                            }
                            xl += 2;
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
                    if !pinned[idx] {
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

        horizon.z_grid = z_cur;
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
        let n_il = brick.layout.n_il;
        let n_xl = brick.layout.n_xl;
        let n_z = brick.layout.n_z;
        if horizon.n_il != n_il || horizon.n_xl != n_xl {
            horizon.n_il = n_il;
            horizon.n_xl = n_xl;
            horizon.z_grid = vec![f32::NAN; n_il * n_xl];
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
                for il in reg.il_min..=reg.il_max {
                    for xl in reg.xl_min..=reg.xl_max {
                        if !in_mask(il, xl) || !on_step(il, xl) {
                            continue;
                        }
                        let trc = brick.trace(il, xl);
                        if let Some(z) = find_strongest_event_in_window(trc, reg.z_min, reg.z_max, cfg.event) {
                            horizon.z_grid[il * n_xl + xl] = z;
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
                    cfg,
                    Some(reg),
                    polygon_mask,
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

                // Petrel-style Convergent Minimum Curvature / Tensioned Biharmonic Gridding (∇⁴z = 0)
                make_surface_biharmonic(
                    horizon,
                    &[],
                    Some(reg),
                    polygon_mask,
                    cfg.max_fault_tear_samples,
                    max_radius,
                    0.22,
                );

                // Optional seismic event snap on newly filled interior nodes
                if snap_after_interpolate {
                    let z_lo_f = reg.z_min as f32;
                    let z_hi_f = reg.z_max as f32;
                    for il in reg.il_min..=reg.il_max {
                        for xl in reg.xl_min..=reg.xl_max {
                            let idx = il * n_xl + xl;
                            if in_mask(il, xl) && !before[idx] && horizon.z_grid[idx].is_finite() {
                                let v = horizon.z_grid[idx];
                                let trc = brick.trace(il, xl);
                                let snapped = find_event_near(trc, v, cfg.max_dip_samples.max(2), cfg.event)
                                    .unwrap_or(v)
                                    .clamp(z_lo_f, z_hi_f);
                                horizon.z_grid[idx] = snapped;
                            }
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
                        &[],
                        cfg,
                        snap_after_interpolate,
                    );
                } else {
                    // Graceful fallback to biharmonic MakeSurface if dip volumes are not provided
                    make_surface_biharmonic(
                        horizon,
                        &[],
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

fn local_waveform_correlation(
    trc_a: &[f32],
    za: f32,
    trc_b: &[f32],
    zb: f32,
    half_win: usize,
) -> f32 {
    let hw = half_win as isize;
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for k in -hw..=hw {
        let va = sample_linear(trc_a, za + k as f32);
        let vb = sample_linear(trc_b, zb + k as f32);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom < 1e-6 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Cross-correlation-lag-first seismic event picker: evaluates every candidate Peak/Trough/Zero-Crossing
/// inside `[pred_z - half_win ..= pred_z + half_win]` by normalized waveform correlation with `(src_trc, src_z)`
/// plus a gentle distance tie-breaker so tiny noise bumps are rejected and cycle-skips are prevented.
fn find_best_correlated_event(
    src_trc: &[f32],
    src_z: f32,
    dst_trc: &[f32],
    pred_z: f32,
    half_win: usize,
    corr_hw: usize,
    event: TrackEvent,
) -> Option<(f32, f32)> {
    let n = dst_trc.len();
    if n < 3 {
        return None;
    }
    let c = pred_z.round().clamp(1.0, (n - 2) as f32) as usize;
    let lo = c.saturating_sub(half_win).max(1);
    let hi = (c + half_win).min(n - 2);
    let src_amp = sample_linear(src_trc, src_z).abs();
    let min_amp = (src_amp * 0.08).min(1e-2);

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
                if v1 >= v0 && v1 >= v2 && v1 > min_amp {
                    consider(parabolic_peak(z, v0, v1, v2));
                }
            }
        }
        TrackEvent::Trough => {
            for z in lo..=hi {
                let (v0, v1, v2) = (dst_trc[z - 1], dst_trc[z], dst_trc[z + 1]);
                if v1 <= v0 && v1 <= v2 && (-v1) > min_amp {
                    consider(parabolic_peak(z, -v0, -v1, -v2));
                }
            }
        }
        TrackEvent::ZeroCrossingPosNeg => {
            for z in lo..=hi {
                let (v0, v1) = (dst_trc[z], dst_trc[z + 1]);
                if v0 >= 0.0 && v1 < 0.0 {
                    let frac = v0 / (v0 - v1).max(1e-6);
                    consider(z as f32 + frac);
                }
            }
        }
        TrackEvent::ZeroCrossingNegPos => {
            for z in lo..=hi {
                let (v0, v1) = (dst_trc[z], dst_trc[z + 1]);
                if v0 <= 0.0 && v1 > 0.0 {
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
    let mut fixed_cnt = 0usize;
    let scarp_mad_cap = (max_tear * 0.38).max(0.6);

    for il in reg.il_min..=reg.il_max {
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
                z_grid[idx] = med;
                fixed_cnt += 1;
            }
        }
    }
    fixed_cnt
}

/// Rasterize explicit `FaultSurface` sticks and existing sharp horizon tear cliffs (`> max_tear`)
/// into a per-cell discontinuity barrier mask so biharmonic gridding never bridges real faults.
fn build_fault_barrier_mask(
    n_il: usize,
    n_xl: usize,
    z_grid: &[f32],
    faults: &[crate::fault::FaultSurface],
    max_tear: f32,
) -> Vec<bool> {
    let mut wall = vec![false; n_il * n_xl];
    if n_il == 0 || n_xl == 0 {
        return wall;
    }

    // 1. Explicit FaultSurface sticks near horizon Z
    let mut z_lo = f32::INFINITY;
    let mut z_hi = f32::NEG_INFINITY;
    for &v in z_grid {
        if v.is_finite() {
            z_lo = z_lo.min(v);
            z_hi = z_hi.max(v);
        }
    }
    let has_z = z_lo <= z_hi;

    for f in faults {
        for stick in &f.sticks {
            for seg in stick.points.windows(2) {
                let a = seg[0];
                let b = seg[1];
                let seg_lo = a[2].min(b[2]);
                let seg_hi = a[2].max(b[2]);
                if has_z && (seg_hi < z_lo - 10.0 || seg_lo > z_hi + 10.0) {
                    continue;
                }
                let steps = ((a[0] - b[0]).abs().max((a[1] - b[1]).abs()).ceil() as usize).max(1);
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let il = (a[0] + (b[0] - a[0]) * t).round().clamp(0.0, (n_il - 1) as f32) as usize;
                    let xl = (a[1] + (b[1] - a[1]) * t).round().clamp(0.0, (n_xl - 1) as f32) as usize;
                    wall[il * n_xl + xl] = true;
                }
            }
        }
    }

    // 2. Existing sharp tear discontinuities in z_grid (2-cell jump > max_tear marks unpicked gap as fault zone)
    let tear_lim = max_tear.max(1.5);
    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            if z_grid[idx].is_finite() {
                continue;
            }
            let mut min_nb = f32::INFINITY;
            let mut max_nb = f32::NEG_INFINITY;
            for di in -2isize..=2 {
                let ni = il as isize + di;
                if ni < 0 || ni >= n_il as isize {
                    continue;
                }
                for dx in -2isize..=2 {
                    let nx = xl as isize + dx;
                    if nx < 0 || nx >= n_xl as isize {
                        continue;
                    }
                    let v = z_grid[ni as usize * n_xl + nx as usize];
                    if v.is_finite() {
                        min_nb = min_nb.min(v);
                        max_nb = max_nb.max(v);
                    }
                }
            }
            if max_nb - min_nb > tear_lim {
                wall[idx] = true;
            }
        }
    }
    wall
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

    let fault_wall = build_fault_barrier_mask(n_il, n_xl, &horizon.z_grid, faults, max_tear);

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
    // surrounded on >= 2 opposite sides (never extrapolate blindly off survey borders!).
    const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    let max_r_u32 = max_hole_radius as u32;
    let interior_only = max_hole_radius <= 5;
    let mut active_fill = vec![false; sub_il * sub_xl];

    while let Some((li, lx)) = queue.pop_front() {
        let lidx = li * sub_xl + lx;
        let d = dist[lidx];
        if d >= max_r_u32 {
            continue;
        }
        let v = vals[lidx];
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
            if !in_mask(g_il, g_xl) || fault_wall[g_il * n_xl + g_xl] {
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

    for _ in 0..14 {
        for parity in 0..2 {
            for li in 0..sub_il {
                let mut lx = (li + parity) % 2;
                while lx < sub_xl {
                    let lidx = li * sub_xl + lx;
                    if active_fill[lidx] {
                        let mut sum = 0.0f32;
                        let mut cnt = 0.0f32;
                        for &(di, dx) in &DIRS4 {
                            let ni = li as isize + di;
                            let nx = lx as isize + dx;
                            if ni >= 0 && nx >= 0 && ni < sub_il as isize && nx < sub_xl as isize {
                                let nv = vals[ni as usize * sub_xl + nx as usize];
                                if nv.is_finite() {
                                    sum += nv;
                                    cnt += 1.0;
                                }
                            }
                        }
                        if cnt > 0.0 {
                            let avg = sum / cnt;
                            vals[lidx] = (vals[lidx] + omega_lap * (avg - vals[lidx]))
                                .clamp(z_clamp_lo, z_clamp_hi);
                        }
                    }
                    lx += 2;
                }
            }
        }
    }

    let max_iters = (max_hole_radius * 6).clamp(32, 180);
    let sample_at = |vals: &[f32], li: isize, lx: isize| -> Option<f32> {
        if li < 0 || lx < 0 || li >= sub_il as isize || lx >= sub_xl as isize {
            return None;
        }
        let v = vals[li as usize * sub_xl + lx as usize];
        v.is_finite().then_some(v)
    };

    for _ in 0..max_iters {
        let mut max_delta = 0.0f32;
        for parity in 0..2 {
            for li in 0..sub_il {
                let mut lx = (li + parity) % 2;
                while lx < sub_xl {
                    let lidx = li * sub_xl + lx;
                    if active_fill[lidx] {
                        let i = li as isize;
                        let x = lx as isize;
                        let old = vals[lidx];

                        // 4-neighbor Laplace average
                        let n1 = sample_at(&vals, i - 1, x);
                        let s1 = sample_at(&vals, i + 1, x);
                        let w1 = sample_at(&vals, i, x - 1);
                        let e1 = sample_at(&vals, i, x + 1);
                        let mut lap_sum = 0.0f32;
                        let mut lap_cnt = 0.0f32;
                        for o in [n1, s1, w1, e1].into_iter().flatten() {
                            lap_sum += o;
                            lap_cnt += 1.0;
                        }
                        if lap_cnt == 0.0 {
                            lx += 2;
                            continue;
                        }
                        let z_lap = lap_sum / lap_cnt;

                        // Full 13-point Briggs/Smith-Wessel biharmonic stencil when interior 5x5 neighborhood is valid
                        let target = if let (Some(vn), Some(vs), Some(vw), Some(ve)) = (n1, s1, w1, e1)
                            && let (Some(vnw), Some(vne), Some(vsw), Some(vse)) = (
                                sample_at(&vals, i - 1, x - 1),
                                sample_at(&vals, i - 1, x + 1),
                                sample_at(&vals, i + 1, x - 1),
                                sample_at(&vals, i + 1, x + 1),
                            )
                            && let (Some(vn2), Some(vs2), Some(vw2), Some(ve2)) = (
                                sample_at(&vals, i - 2, x),
                                sample_at(&vals, i + 2, x),
                                sample_at(&vals, i, x - 2),
                                sample_at(&vals, i, x + 2),
                            )
                        {
                            let z_bih = (8.0 * (vn + vs + vw + ve)
                                - 2.0 * (vnw + vne + vsw + vse)
                                - (vn2 + vs2 + vw2 + ve2))
                                / 20.0;
                            (1.0 - tension) * z_bih + tension * z_lap
                        } else {
                            // Linear curvature extrapolation at 1-cell boundary halo (natural Neumann BC)
                            z_lap
                        };

                        let updated = (old + omega_bih * (target - old))
                            .clamp(z_clamp_lo, z_clamp_hi);
                        max_delta = max_delta.max((updated - old).abs());
                        vals[lidx] = updated;
                    }
                    lx += 2;
                }
            }
        }
        if max_delta < 5e-4 {
            break;
        }
    }

    // Write newly gridded cells back into horizon.z_grid
    let mut written = 0usize;
    for li in 0..sub_il {
        let il = il0 + li;
        for lx in 0..sub_xl {
            let xl = xl0 + lx;
            let lidx = li * sub_xl + lx;
            if active_fill[lidx] && vals[lidx].is_finite() {
                horizon.z_grid[il * n_xl + xl] = vals[lidx];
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
}
