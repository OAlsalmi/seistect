use std::cmp::Ordering;
use std::collections::BinaryHeap;

use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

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

/// 3D interpreted seismic horizon grid `z_idx(il, xl)` (`NaN` indicates unpicked).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Horizon3D {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    pub color_by_depth: bool,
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
            n_il,
            n_xl,
            z_grid: vec![f32::NAN; n_il * n_xl],
            seeds: Vec::new(),
        }
    }

    pub fn clear(&mut self) {
        self.z_grid.fill(f32::NAN);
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

    /// Track a 3D horizon outward from `horizon.seeds` using best-correlation-first wavefront propagation.
    /// Returns the total number of picked traces.
    pub fn track_from_seeds(
        brick: &VolumeBrick,
        horizon: &mut Horizon3D,
        cfg: &TrackerConfig,
    ) -> usize {
        let n_il = brick.layout.n_il;
        let n_xl = brick.layout.n_xl;
        if horizon.n_il != n_il || horizon.n_xl != n_xl {
            horizon.n_il = n_il;
            horizon.n_xl = n_xl;
            horizon.z_grid = vec![f32::NAN; n_il * n_xl];
        } else {
            horizon.z_grid.fill(f32::NAN);
        }

        let mut heap = BinaryHeap::new();
        let mut best_corr = vec![-2.0f32; n_il * n_xl];
        let mut finalized = vec![false; n_il * n_xl];

        for seed in &horizon.seeds {
            if seed.il_idx < n_il && seed.xl_idx < n_xl {
                let snapped = Self::snap_seed(brick, seed.il_idx, seed.xl_idx, seed.z_idx, cfg);
                let flat = seed.il_idx * n_xl + seed.xl_idx;
                horizon.z_grid[flat] = snapped;
                best_corr[flat] = 1.0;
                heap.push(HeapNode {
                    corr: 1.0,
                    il: seed.il_idx,
                    xl: seed.xl_idx,
                    z_idx: snapped,
                });
            }
        }

        const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

        while let Some(node) = heap.pop() {
            let flat = node.il * n_xl + node.xl;
            if finalized[flat] || node.corr < best_corr[flat] - 1e-6 {
                continue;
            }
            finalized[flat] = true;
            let src_trc = brick.trace(node.il, node.xl);

            for &(di, dx) in &DIRS {
                let ni = node.il as isize + di;
                let nx = node.xl as isize + dx;
                if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                    continue;
                }
                let ni = ni as usize;
                let nx = nx as usize;
                let nflat = ni * n_xl + nx;
                if finalized[nflat] {
                    continue;
                }

                let dst_trc = brick.trace(ni, nx);
                let Some(cand_z) = find_event_near(dst_trc, node.z_idx, cfg.max_dip_samples, cfg.event)
                else {
                    continue;
                };

                if (cand_z - node.z_idx).abs() > cfg.max_dip_samples as f32 + 0.75 {
                    continue;
                }

                let corr = local_waveform_correlation(
                    src_trc,
                    node.z_idx,
                    dst_trc,
                    cand_z,
                    cfg.corr_half_window,
                );

                if corr >= cfg.min_correlation && corr > best_corr[nflat] {
                    best_corr[nflat] = corr;
                    horizon.z_grid[nflat] = cand_z;
                    heap.push(HeapNode {
                        corr,
                        il: ni,
                        xl: nx,
                        z_idx: cand_z,
                    });
                }
            }
        }

        horizon.pick_count()
    }

    /// Dip-Guided 3D Horizon Auto-Tracking (Dip-Steered MPE):
    /// uses GST `dip_il` and `dip_xl` slopes to project each candidate step along the local
    /// reflector dip (`z_pred = z + dip_il*di + dip_xl*dx`) before snapping and correlating.
    pub fn track_from_seeds_dip_guided(
        brick: &VolumeBrick,
        dip_il: &VolumeBrick,
        dip_xl: &VolumeBrick,
        horizon: &mut Horizon3D,
        cfg: &TrackerConfig,
    ) -> usize {
        let n_il = brick.layout.n_il.min(horizon.n_il).min(dip_il.layout.n_il);
        let n_xl = brick.layout.n_xl.min(horizon.n_xl).min(dip_xl.layout.n_xl);
        let n_z = brick.layout.n_z;
        horizon.z_grid.fill(f32::NAN);

        let mut heap = BinaryHeap::new();
        let mut best_corr = vec![-2.0f32; n_il * n_xl];
        let mut finalized = vec![false; n_il * n_xl];

        for seed in &horizon.seeds {
            if seed.il_idx < n_il && seed.xl_idx < n_xl {
                let snapped = Self::snap_seed(brick, seed.il_idx, seed.xl_idx, seed.z_idx, cfg);
                let flat = seed.il_idx * n_xl + seed.xl_idx;
                horizon.z_grid[flat] = snapped;
                best_corr[flat] = 1.0;
                heap.push(HeapNode {
                    corr: 1.0,
                    il: seed.il_idx,
                    xl: seed.xl_idx,
                    z_idx: snapped,
                });
            }
        }

        const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

        while let Some(node) = heap.pop() {
            let flat = node.il * n_xl + node.xl;
            if finalized[flat] || node.corr < best_corr[flat] - 1e-6 {
                continue;
            }
            finalized[flat] = true;
            let src_trc = brick.trace(node.il, node.xl);
            let zc = node.z_idx.round().clamp(0.0, (n_z - 1) as f32) as usize;
            let p_il = dip_il.get(node.il, node.xl, zc);
            let p_xl = dip_xl.get(node.il, node.xl, zc);

            for &(di, dx) in &DIRS {
                let ni = node.il as isize + di;
                let nx = node.xl as isize + dx;
                if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                    continue;
                }
                let ni = ni as usize;
                let nx = nx as usize;
                let nflat = ni * n_xl + nx;
                if finalized[nflat] {
                    continue;
                }

                // Predict neighbor reflector depth along local structural dip!
                let z_pred = (node.z_idx + p_il * di as f32 + p_xl * dx as f32)
                    .clamp(1.0, (n_z.saturating_sub(2)) as f32);

                let dst_trc = brick.trace(ni, nx);
                let search_win = (cfg.max_dip_samples / 2).max(2);
                let Some(cand_z) = find_event_near(dst_trc, z_pred, search_win, cfg.event) else {
                    continue;
                };

                if (cand_z - z_pred).abs() > search_win as f32 + 0.75 {
                    continue;
                }

                let corr = local_waveform_correlation(
                    src_trc,
                    node.z_idx,
                    dst_trc,
                    cand_z,
                    cfg.corr_half_window,
                );

                if corr >= cfg.min_correlation && corr > best_corr[nflat] {
                    best_corr[nflat] = corr;
                    horizon.z_grid[nflat] = cand_z;
                    heap.push(HeapNode {
                        corr,
                        il: ni,
                        xl: nx,
                        z_idx: cand_z,
                    });
                }
            }
        }

        horizon.pick_count()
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
}
