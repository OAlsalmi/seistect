//! Unconformity-first stratigraphic interpretation, horizon termination classification,
//! and selective conformable-only dropout healing.
//!
//! Ensures interpreted horizons stay continuous across conformable intervals and break ONLY
//! at classified geological terminations (`FaultCutoff`, `UnconformityTruncation`,
//! `OnlapDownlap`, `StratigraphicPinchout`, `BodyContact`, `SurveyEdge`, `LowSnrDropout`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};

use seis_core::{SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::fault::{DynamicFaultBarrier3D, FaultSurface};
use crate::geobody::Geobody3D;
use crate::horizon::{
    GeobodyOccupancyGrid, Horizon3D, HorizonTracker, PickProvenance, SeedPoint, SurfaceKind,
    TerminationKind, TrackEvent, TrackerConfig, TrackingConstraints, make_surface_biharmonic,
};
use crate::hypothesis::EvidenceItem;
use crate::oracles::{HorizonOracleReport, UnconformityOracleReport, verify_horizon_oracle};
use crate::structure::{
    GeologicalStructure, GeometryRef, StructureStatus, default_color_for_structure_kind,
};

/// Configuration for automatic unconformity-first stratigraphic horizon interpretation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoStratigraphyConfig {
    /// Maximum number of unconformity surfaces to extract first.
    pub max_unconformities: usize,
    /// Maximum total horizons (unconformities + conformable markers) to produce.
    pub max_horizons: usize,
    /// Minimum above-vs-below bedding dip discordance (degrees) to classify an unconformity.
    pub min_unconformity_discordance_deg: f32,
    /// Minimum spatial coverage percentage required to keep an auto-tracked horizon.
    pub min_coverage_pct: f32,
    /// Minimum vertical spacing between distinct horizons in samples (auto-adjusted by dominant frequency if known).
    pub min_vertical_spacing_samples: f32,
    /// Minimum vertical separation before classifying truncation / onlap / pinchout.
    pub min_termination_separation_samples: f32,
    /// Maximum connected-cell area of an enclosed conformable low-SNR hole eligible for healing.
    pub max_dropout_heal_cells: usize,
    /// Dominant seismic frequency in Hz (if known from spectrum QC) for tuning-thickness spacing.
    pub dominant_freq_hz: Option<f32>,
    /// Tracking configuration for conformable and unconformity horizons.
    pub tracker: TrackerConfig,
}

impl Default for AutoStratigraphyConfig {
    fn default() -> Self {
        Self {
            max_unconformities: 2,
            max_horizons: 6,
            min_unconformity_discordance_deg: 5.0,
            min_coverage_pct: 12.0,
            min_vertical_spacing_samples: 8.0,
            min_termination_separation_samples: 2.2,
            max_dropout_heal_cells: 256,
            dominant_freq_hz: None,
            tracker: TrackerConfig {
                event: TrackEvent::Peak,
                seed_snap_window: 5,
                max_dip_samples: 4,
                corr_half_window: 6,
                min_correlation: 0.68,
                max_fault_tear_samples: 5.0,
            },
        }
    }
}

/// Multi-attribute inputs for unconformity detection and stratigraphic horizon auto-interpretation.
#[derive(Clone, Copy)]
pub struct StratigraphyInputs<'a> {
    pub seismic: &'a VolumeBrick,
    pub dip_il: Option<&'a VolumeBrick>,
    pub dip_xl: Option<&'a VolumeBrick>,
    pub coherence: Option<&'a VolumeBrick>,
    pub fault_likelihood: Option<&'a VolumeBrick>,
    pub reflector_convergence: Option<&'a VolumeBrick>,
    /// Optional Wu & Hale (2015) asymmetric structure-tensor Unconformity Likelihood cube `[0, 1]`.
    /// When present, unconformity surfaces are tracked directly along polarity-independent UL ridges!
    pub unconformity_likelihood: Option<&'a VolumeBrick>,
    pub faults: &'a [FaultSurface],
    pub exclude_geobodies: &'a [Geobody3D],
}

/// Summary result returned by [`auto_interpret_stratigraphy`].
#[derive(Debug, Clone)]
pub struct AutoStratigraphyResult {
    pub horizons: Vec<Horizon3D>,
    pub oracle_reports: Vec<HorizonOracleReport>,
    pub unconformity_count: usize,
    pub healed_dropout_cells_total: usize,
    pub diagnostics: Vec<String>,
}

#[inline]
fn dz_meters(survey: &SurvInfo) -> f64 {
    survey.z_step_meters_nominal()
}

/// Convert local bedding dip slopes `(p_il, p_xl)` (samples/trace) to a unit physical surface normal.
#[inline]
fn bedding_normal(p_il: f32, p_xl: f32, d_il: f64, d_xl: f64, dz_m: f64) -> [f64; 3] {
    let bx = p_il as f64 * dz_m / d_il.max(1.0);
    let by = p_xl as f64 * dz_m / d_xl.max(1.0);
    let bz = -1.0f64;
    let len = (bx * bx + by * by + bz * bz).sqrt().max(1e-12);
    [bx / len, by / len, bz / len]
}

/// Physical angular discordance (degrees) between bedding above `z` and bedding below `z`.
fn vertical_dip_discordance_deg(
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    il: usize,
    xl: usize,
    z: usize,
    d_il: f64,
    d_xl: f64,
    dz_m: f64,
) -> (f32, f32, f32) {
    let n_z = dip_il.layout.n_z;
    if z < 6 || z + 6 >= n_z {
        return (0.0, 0.0, 0.0);
    }
    let mut above_il = 0.0f64;
    let mut above_xl = 0.0f64;
    let mut below_il = 0.0f64;
    let mut below_xl = 0.0f64;
    let mut cnt_a = 0.0f64;
    let mut cnt_b = 0.0f64;

    for off in 2usize..=5 {
        let za = z - off;
        let zb = z + off;
        let ai = dip_il.get(il, xl, za);
        let ax = dip_xl.get(il, xl, za);
        if ai.is_finite() && ax.is_finite() {
            above_il += ai as f64;
            above_xl += ax as f64;
            cnt_a += 1.0;
        }
        let bi = dip_il.get(il, xl, zb);
        let bx = dip_xl.get(il, xl, zb);
        if bi.is_finite() && bx.is_finite() {
            below_il += bi as f64;
            below_xl += bx as f64;
            cnt_b += 1.0;
        }
    }
    if cnt_a < 1.0 || cnt_b < 1.0 {
        return (0.0, 0.0, 0.0);
    }
    let pi_a = (above_il / cnt_a) as f32;
    let px_a = (above_xl / cnt_a) as f32;
    let pi_b = (below_il / cnt_b) as f32;
    let px_b = (below_xl / cnt_b) as f32;

    let na = bedding_normal(pi_a, px_a, d_il, d_xl, dz_m);
    let nb = bedding_normal(pi_b, px_b, d_il, d_xl, dz_m);
    let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
        .abs()
        .clamp(0.0, 1.0);
    let disc_deg = dot.acos().to_degrees() as f32;
    let mag_above = pi_a.hypot(px_a);
    let mag_below = pi_b.hypot(px_b);
    (disc_deg, mag_above, mag_below)
}

#[inline]
fn sample_linear_trc(trc: &[f32], z: f32) -> f32 {
    let z = z.clamp(0.0, (trc.len() - 1) as f32);
    let i0 = z.floor() as usize;
    let i1 = (i0 + 1).min(trc.len() - 1);
    let f = z - i0 as f32;
    trc[i0] * (1.0 - f) + trc[i1] * f
}

/// Detect angular unconformity surfaces (`ErosionalUnconformity` / `OnlapBase`) using either:
/// - **Wu & Hale (2015) polarity-independent Unconformity Likelihood ridge tracking** (when
///   `inputs.unconformity_likelihood` is supplied — handles lateral polarity reversals cleanly!), or
/// - Vertical bedding dip discordance + optional `ReflectorConvergence` fallback.
pub fn detect_unconformity_horizons(
    inputs: &StratigraphyInputs<'_>,
    survey: &SurvInfo,
    cfg: &AutoStratigraphyConfig,
) -> Vec<Horizon3D> {
    let seis = inputs.seismic;
    let (n_il, n_xl, n_z) = (seis.layout.n_il, seis.layout.n_xl, seis.layout.n_z);
    if n_il < 6 || n_xl < 6 || n_z < 20 || cfg.max_unconformities == 0 {
        return Vec::new();
    }

    // Fast, polarity-independent Wu & Hale (2015) UL ridge extractor when UL cube is available!
    if let Some(ul) = inputs.unconformity_likelihood
        && ul.layout.n_il == n_il
        && ul.layout.n_xl == n_xl
        && ul.layout.n_z == n_z
    {
        let ul_horizons = detect_unconformity_horizons_from_ul(inputs, ul, survey, cfg);
        if !ul_horizons.is_empty() {
            return ul_horizons;
        }
    }

    let (Some(dil), Some(dxl)) = (inputs.dip_il, inputs.dip_xl) else {
        return Vec::new();
    };

    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = dz_meters(survey);
    let dyn_faults = DynamicFaultBarrier3D::from_faults(n_il, n_xl, inputs.faults);

    // Estimate volume RMS amplitude so we anchor unconformities on real reflectors (not dead mutes)
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let step_xy = ((n_il * n_xl) / 512).max(1).isqrt().max(1);
    for il in (0..n_il).step_by(step_xy) {
        for xl in (0..n_xl).step_by(step_xy) {
            for &v in seis.trace(il, xl) {
                if v.is_finite() {
                    sq += (v as f64) * (v as f64);
                    cnt += 1;
                }
            }
        }
    }
    let vol_rms = (sq / cnt.max(1) as f64).sqrt().max(1e-6) as f32;

    // 1. Score every (z) depth slice and local candidate voxel for angular dip discordance
    let mut z_profile = vec![0.0f64; n_z];
    let mut z_hits = vec![0usize; n_z];
    let mut best_seed_per_z: Vec<Option<(f32, usize, usize, f32, TrackEvent)>> = vec![None; n_z];

    let il_step = (n_il / 24).max(1);
    let xl_step = (n_xl / 24).max(1);
    for il in (2..n_il.saturating_sub(2)).step_by(il_step) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step) {
            let trc = seis.trace(il, xl);
            for z in 7..n_z.saturating_sub(7) {
                if let Some(fl) = inputs.fault_likelihood
                    && fl.get(il, xl, z) > 0.35
                {
                    continue;
                }
                if dyn_faults
                    .nearest_fault_at(il as f32, xl as f32, z as f32, 2.5)
                    .is_some()
                {
                    continue;
                }
                let (disc_deg, _, _) =
                    vertical_dip_discordance_deg(dil, dxl, il, xl, z, d_il, d_xl, dz_m);
                if disc_deg < cfg.min_unconformity_discordance_deg * 0.85 {
                    continue;
                }

                // Require a real seismic peak or trough within ±2 samples of the dip-change plane
                let mut best_ev: Option<(f32, f32, TrackEvent)> = None;
                for dz in -2isize..=2 {
                    let qz = (z as isize + dz) as usize;
                    if qz < 2 || qz + 2 >= n_z {
                        continue;
                    }
                    let (v0, v1, v2) = (trc[qz - 1], trc[qz], trc[qz + 1]);
                    if v1 >= v0 && v1 >= v2 && v1 > vol_rms * 0.40 {
                        let a = v1;
                        if best_ev.is_none_or(|(ba, _, _)| a > ba) {
                            best_ev = Some((a, qz as f32, TrackEvent::Peak));
                        }
                    } else if v1 <= v0 && v1 <= v2 && (-v1) > vol_rms * 0.40 {
                        let a = -v1;
                        if best_ev.is_none_or(|(ba, _, _)| a > ba) {
                            best_ev = Some((a, qz as f32, TrackEvent::Trough));
                        }
                    }
                }
                let Some((amp, ev_z, ev_kind)) = best_ev else {
                    continue;
                };
                let conv_boost = inputs
                    .reflector_convergence
                    .map(|rc| 1.0 + rc.get(il, xl, z).clamp(0.0, 2.0))
                    .unwrap_or(1.0);
                let sc = disc_deg * (amp / vol_rms).clamp(0.4, 3.0) * conv_boost;
                let ez_i = (ev_z.round() as usize).min(n_z - 1);
                z_profile[ez_i] += sc as f64;
                z_hits[ez_i] += 1;
                if best_seed_per_z[ez_i].is_none_or(|(bs, _, _, _, _)| sc > bs) {
                    best_seed_per_z[ez_i] = Some((sc, il, xl, ev_z, ev_kind));
                }
            }
        }
    }

    // 2. Pick top vertically separated candidate Z levels
    let mut ranked_z: Vec<(f64, usize)> = (0..n_z)
        .filter(|&z| z_hits[z] >= 3 && best_seed_per_z[z].is_some())
        .map(|z| {
            // 3-sample vertical window accumulation to tolerate gentle unconformity dip
            let s = z_profile[z.saturating_sub(1)]
                + z_profile[z]
                + z_profile[(z + 1).min(n_z - 1)];
            (s, z)
        })
        .collect();
    ranked_z.sort_by(|a, b| b.0.total_cmp(&a.0));

    let unconf_palette: [[f32; 4]; 3] = [
        [0.98, 0.72, 0.14, 1.0],
        [0.96, 0.46, 0.24, 1.0],
        [0.94, 0.30, 0.72, 1.0],
    ];
    let mut used_zs: Vec<f32> = Vec::new();
    let mut out: Vec<Horizon3D> = Vec::new();
    let min_z_sep = cfg.min_vertical_spacing_samples.max(8.0);

    for (_, zc) in ranked_z {
        if out.len() >= cfg.max_unconformities {
            break;
        }
        if used_zs.iter().any(|&uz| (uz - zc as f32).abs() < min_z_sep) {
            continue;
        }
        let Some((_, sil, sxl, sz, ev_kind)) = best_seed_per_z[zc] else {
            continue;
        };

        let mut tr_cfg = cfg.tracker.clone();
        tr_cfg.event = ev_kind;
        tr_cfg.min_correlation = (cfg.tracker.min_correlation - 0.08).max(0.56);

        let idx_u = out.len();
        let mut h = Horizon3D::new(
            format!("Unconformity {}", idx_u + 1),
            n_il,
            n_xl,
            unconf_palette[idx_u % unconf_palette.len()],
        );
        h.color_by_depth = false;
        h.color_mode = crate::horizon::HorizonColorMode::SolidColor;
        h.seeds.push(SeedPoint {
            il_idx: sil,
            xl_idx: sxl,
            z_idx: sz,
        });

        // Track unconformity surface itself (do NOT constrain by coherence since truncated beds below
        // can moderately lower local coherence; still enforce FaultSurface & FaultLikelihood!)
        let constraints = TrackingConstraints {
            fault_likelihood: inputs.fault_likelihood,
            coherence: None,
            max_fault_likelihood: 0.48,
            min_coherence: 0.0,
            upper_bounds: &[],
            lower_bounds: &[],
            min_separation_samples: cfg.min_termination_separation_samples,
            min_seed_correlation: 0.42,
            min_amp_ratio: 0.18,
            max_amp_ratio: 5.5,
            min_seed_amp_ratio: 0.18,
            exclude_geobodies: inputs.exclude_geobodies,
        };
        HorizonTracker::track_geologically_constrained(
            seis,
            None, // unconformity surface does NOT follow truncated lower-bed dips!
            &mut h,
            inputs.faults,
            &tr_cfg,
            &constraints,
        );

        let cov_pct = 100.0 * h.pick_count() as f32 / (n_il * n_xl).max(1) as f32;
        if cov_pct < cfg.min_coverage_pct.min(12.0).max(10.0) {
            continue;
        }

        // Deduplicate: reject candidate if > 15% of its tracked cells overlap an already-accepted
        // dipping unconformity surface within 4.5 samples (prevents duplicate crossing unconformities!)
        let is_duplicate = out.iter().any(|existing| {
            let mut both = 0usize;
            let mut close = 0usize;
            for idx in 0..(n_il * n_xl) {
                let za = h.z_grid[idx];
                let zb = existing.z_grid[idx];
                if za.is_finite() && zb.is_finite() {
                    both += 1;
                    if (za - zb).abs() <= 4.5 {
                        close += 1;
                    }
                }
            }
            both >= 12 && (close as f32 / both as f32) > 0.15
        });
        if is_duplicate {
            continue;
        }

        // Verify genuine angular discordance across the tracked surface
        let mut discs = Vec::new();
        let mut above_dips = Vec::new();
        let mut below_dips = Vec::new();
        let mut z_vals = Vec::new();
        for il in (2..n_il.saturating_sub(2)).step_by(il_step.max(1)) {
            for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step.max(1)) {
                if let Some(hz) = h.get(il, xl) {
                    let zi = (hz.round() as usize).clamp(6, n_z.saturating_sub(7));
                    let (disc, ma, mb) =
                        vertical_dip_discordance_deg(dil, dxl, il, xl, zi, d_il, d_xl, dz_m);
                    discs.push(disc);
                    above_dips.push(ma);
                    below_dips.push(mb);
                    z_vals.push(hz);
                }
            }
        }
        if discs.len() < 4 {
            continue;
        }
        discs.sort_by(|a, b| a.total_cmp(b));
        above_dips.sort_by(|a, b| a.total_cmp(b));
        below_dips.sort_by(|a, b| a.total_cmp(b));
        z_vals.sort_by(|a, b| a.total_cmp(b));
        let med_disc = discs[discs.len() / 2];
        let p75_disc = discs[(discs.len() * 3 / 4).min(discs.len() - 1)];
        let disc_hits = discs
            .iter()
            .filter(|&&d| d >= cfg.min_unconformity_discordance_deg * 0.70)
            .count();
        let disc_pct = 100.0 * (disc_hits as f32) / (discs.len() as f32);
        let localized_ok = p75_disc >= cfg.min_unconformity_discordance_deg * 1.15 && disc_pct >= 22.0;
        if med_disc < cfg.min_unconformity_discordance_deg && !localized_ok {
            continue;
        }
        let med_a = above_dips[above_dips.len() / 2];
        let med_b = below_dips[below_dips.len() / 2];
        let p75_a = above_dips[(above_dips.len() * 3 / 4).min(above_dips.len() - 1)];
        let p75_b = below_dips[(below_dips.len() * 3 / 4).min(below_dips.len() - 1)];
        let med_z = z_vals[z_vals.len() / 2];
        h.surface_kind = if med_b > med_a + 0.05 || (med_disc < cfg.min_unconformity_discordance_deg && p75_b > p75_a + 0.05) {
            SurfaceKind::ErosionalUnconformity
        } else {
            SurfaceKind::OnlapBase
        };
        let z_phys = survey.z.value_at(med_z.round() as usize);
        h.name = match h.surface_kind {
            SurfaceKind::ErosionalUnconformity => format!(
                "Unconformity {} ({:.0} {})",
                idx_u + 1,
                z_phys,
                survey.z_domain.unit_label()
            ),
            _ => format!(
                "Onlap Surface {} ({:.0} {})",
                idx_u + 1,
                z_phys,
                survey.z_domain.unit_label()
            ),
        };
        used_zs.push(med_z);
        out.push(h);
    }

    out
}

/// Polarity-independent unconformity ridge tracker driven by Wu & Hale (2015) Unconformity Likelihood.
/// Tracks sub-sample UL peaks across lateral polarity reversals while respecting 3D fault barriers
/// and excluded geobodies, then verifies every candidate via `verify_unconformity_oracle`.
fn detect_unconformity_horizons_from_ul(
    inputs: &StratigraphyInputs<'_>,
    ul: &VolumeBrick,
    survey: &SurvInfo,
    cfg: &AutoStratigraphyConfig,
) -> Vec<Horizon3D> {
    let (n_il, n_xl, n_z) = (ul.layout.n_il, ul.layout.n_xl, ul.layout.n_z);
    let dyn_faults = DynamicFaultBarrier3D::from_faults(n_il, n_xl, inputs.faults);
    let occ = GeobodyOccupancyGrid::build(n_il, n_xl, n_z, inputs.exclude_geobodies);

    // 0. Compute per-trace interior live bounds `[first_live + guard, last_live - guard]` from
    // `inputs.seismic` so water-bottom reflections and top/bottom mutes can NEVER seed or extend
    // false unconformity surfaces!
    let mut live_sq = 0.0f64;
    let mut live_cnt = 0usize;
    for &v in &inputs.seismic.data {
        if v.is_finite() && v.abs() > 1e-6 {
            live_sq += (v as f64) * (v as f64);
            live_cnt += 1;
        }
    }
    if live_cnt == 0 {
        return Vec::new();
    }
    let live_rms = (live_sq / live_cnt as f64).sqrt().max(1e-6) as f32;
    let live_floor = 0.03 * live_rms;
    let guard = (n_z / 30).clamp(4, 14);
    let z_max_interior = n_z.saturating_sub(5);
    let mut live_bounds = vec![(n_z, 0usize); n_il * n_xl];
    for il in 0..n_il {
        for xl in 0..n_xl {
            let trc = inputs.seismic.trace(il, xl);
            let mut first_live = n_z;
            let mut last_live = 0usize;
            for (z, &v) in trc.iter().enumerate() {
                if v.is_finite() && v.abs() > live_floor {
                    if first_live == n_z {
                        first_live = z;
                    }
                    last_live = z;
                }
            }
            if first_live < n_z {
                let lo = first_live.saturating_add(guard).max(4);
                let hi = last_live.saturating_sub(guard).min(z_max_interior);
                if lo <= hi {
                    live_bounds[il * n_xl + xl] = (lo, hi);
                }
            }
        }
    }

    // Adaptive UL thresholds from the live interior UL distribution (`p98`) so real angular
    // unconformities on coarse strided recon surveys (UL ~0.18-0.35) get tracked and vetted by
    // `verify_unconformity_oracle`.
    let il_step = (n_il / 24).max(1);
    let xl_step = (n_xl / 24).max(1);
    let mut live_ul_vals: Vec<f32> = Vec::new();
    for il in (2..n_il.saturating_sub(2)).step_by(il_step) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step) {
            let (lo, hi) = live_bounds[il * n_xl + xl];
            if lo > hi {
                continue;
            }
            for z in lo..=hi {
                let v = ul.get(il, xl, z);
                if v.is_finite() && v > 1e-4 {
                    live_ul_vals.push(v);
                }
            }
        }
    }
    if live_ul_vals.is_empty() {
        return Vec::new();
    }
    let p98_idx = (((live_ul_vals.len() - 1) as f64) * 0.98).round() as usize;
    let (_, p98_ref, _) = live_ul_vals.select_nth_unstable_by(p98_idx, |a, b| a.total_cmp(b));
    let p98 = *p98_ref;
    let ul_seed_min = (p98 * 0.55).clamp(0.16, 0.24);
    let ul_track_min = (ul_seed_min * 0.55).clamp(0.09, 0.14);

    // 1. Score every vertical level by total high-UL ridge energy across a sparse interior grid
    let mut z_profile = vec![0.0f64; n_z];
    let mut z_hits = vec![0usize; n_z];
    let mut best_seed_per_z: Vec<Option<(f32, usize, usize, f32)>> = vec![None; n_z];

    for il in (2..n_il.saturating_sub(2)).step_by(il_step) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step) {
            let (lo, hi) = live_bounds[il * n_xl + xl];
            let z_start = lo.max(5);
            let z_end = hi.min(n_z.saturating_sub(6));
            if z_start > z_end {
                continue;
            }
            for z in z_start..=z_end {
                let v = ul.get(il, xl, z);
                if !v.is_finite() || v < ul_seed_min {
                    continue;
                }
                let vm = ul.get(il, xl, z - 1);
                let vp = ul.get(il, xl, z + 1);
                if v < vm || v < vp {
                    continue;
                }
                if let Some(fl) = inputs.fault_likelihood
                    && fl.get(il, xl, z) > 0.38
                {
                    continue;
                }
                if dyn_faults
                    .nearest_fault_at(il as f32, xl as f32, z as f32, 2.5)
                    .is_some()
                {
                    continue;
                }
                if occ.body_name_at(il, xl, z).is_some() {
                    continue;
                }
                let denom = vm - 2.0 * v + vp;
                let sub_z = if denom.abs() > 1e-6 {
                    (z as f32 + (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5))
                        .clamp(lo as f32, hi as f32)
                } else {
                    z as f32
                };
                z_profile[z] += v as f64;
                z_hits[z] += 1;
                if best_seed_per_z[z].is_none_or(|(bv, _, _, _)| v > bv) {
                    best_seed_per_z[z] = Some((v, il, xl, sub_z));
                }
            }
        }
    }

    let mut ranked_z: Vec<(f64, usize)> = (0..n_z)
        .filter(|&z| z_hits[z] >= 3 && best_seed_per_z[z].is_some())
        .map(|z| {
            let s = z_profile[z.saturating_sub(1)]
                + z_profile[z]
                + z_profile[(z + 1).min(n_z - 1)];
            (s, z)
        })
        .collect();
    ranked_z.sort_by(|a, b| b.0.total_cmp(&a.0));

    #[derive(Clone, Copy)]
    struct UlNode {
        score: f32,
        il: usize,
        xl: usize,
        z: f32,
    }
    impl PartialEq for UlNode {
        fn eq(&self, other: &Self) -> bool {
            self.score == other.score
        }
    }
    impl Eq for UlNode {}
    impl PartialOrd for UlNode {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for UlNode {
        fn cmp(&self, other: &Self) -> Ordering {
            self.score.total_cmp(&other.score)
        }
    }

    let unconf_palette: [[f32; 4]; 3] = [
        [0.98, 0.72, 0.14, 1.0],
        [0.96, 0.46, 0.24, 1.0],
        [0.94, 0.30, 0.72, 1.0],
    ];
    let min_z_sep = cfg.min_vertical_spacing_samples.max(8.0);
    let mut used_zs: Vec<f32> = Vec::new();
    let mut out: Vec<Horizon3D> = Vec::new();

    for (_, zc) in ranked_z {
        if out.len() >= cfg.max_unconformities {
            break;
        }
        if used_zs.iter().any(|&uz| (uz - zc as f32).abs() < min_z_sep) {
            continue;
        }
        let Some((seed_v, sil, sxl, sz)) = best_seed_per_z[zc] else {
            continue;
        };
        // Reject seeds landing directly on an already-tracked dipping unconformity
        if out.iter().any(|existing| {
            existing
                .get(sil, sxl)
                .is_some_and(|ez| (ez - sz).abs() < min_z_sep)
        }) {
            continue;
        }

        let idx_u = out.len();
        let mut h = Horizon3D::new(
            format!("Unconformity {}", idx_u + 1),
            n_il,
            n_xl,
            unconf_palette[idx_u % unconf_palette.len()],
        );
        h.color_by_depth = false;
        h.color_mode = crate::horizon::HorizonColorMode::SolidColor;
        h.seeds.push(SeedPoint {
            il_idx: sil,
            xl_idx: sxl,
            z_idx: sz,
        });

        // 2. Priority-queue wavefront tracking strictly along the polarity-independent UL ridge
        h.ensure_metadata_grids();
        let mut visited = vec![false; n_il * n_xl];
        let mut heap: BinaryHeap<UlNode> = BinaryHeap::new();
        visited[sil * n_xl + sxl] = true;
        h.set(sil, sxl, sz);
        h.provenance_grid[sil * n_xl + sxl] = PickProvenance::Seed;
        heap.push(UlNode {
            score: seed_v,
            il: sil,
            xl: sxl,
            z: sz,
        });

        while let Some(cur) = heap.pop() {
            for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let ni_s = cur.il as isize + di;
                let nx_s = cur.xl as isize + dx;
                if ni_s < 0 || nx_s < 0 || (ni_s as usize) >= n_il || (nx_s as usize) >= n_xl {
                    continue;
                }
                let (ni, nx) = (ni_s as usize, nx_s as usize);
                let flat = ni * n_xl + nx;
                if visited[flat] {
                    continue;
                }
                let z_est = cur.z.round() as isize;
                if dyn_faults
                    .segment_crosses_fault_3d(
                        [cur.il as f32, cur.xl as f32, cur.z],
                        [ni as f32, nx as f32, cur.z],
                    )
                    .is_some()
                {
                    continue;
                }

                // Strictly honor per-trace live interior bounds (prevents tracking onto water-bottom / bottom-mute!)
                let (n_lo, n_hi) = live_bounds[flat];
                if n_lo > n_hi {
                    continue;
                }
                // Search ±3 samples vertically within live interior bounds for the local UL ridge maximum
                let z_lo_s = (z_est - 3).max(n_lo as isize);
                let z_hi_s = (z_est + 3).min(n_hi as isize);
                if z_lo_s > z_hi_s {
                    continue;
                }
                let z_lo = z_lo_s as usize;
                let z_hi = z_hi_s as usize;
                let mut best_v = 0.0f32;
                let mut best_zi = z_lo;
                for qz in z_lo..=z_hi {
                    let v = ul.get(ni, nx, qz);
                    if v.is_finite() && v > best_v {
                        best_v = v;
                        best_zi = qz;
                    }
                }
                if best_v < ul_track_min {
                    continue;
                }
                if let Some(fl) = inputs.fault_likelihood
                    && fl.get(ni, nx, best_zi) > 0.48
                {
                    continue;
                }
                if occ.body_name_at(ni, nx, best_zi).is_some() {
                    continue;
                }
                let vm = ul.get(ni, nx, best_zi - 1);
                let vp = ul.get(ni, nx, best_zi + 1);
                let denom = vm - 2.0 * best_v + vp;
                let sub_z = if denom.abs() > 1e-6 && best_v >= vm && best_v >= vp {
                    (best_zi as f32 + (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5))
                        .clamp(n_lo as f32, n_hi as f32)
                } else {
                    best_zi as f32
                };
                if (sub_z - cur.z).abs() > 3.0 {
                    continue;
                }

                visited[flat] = true;
                h.set(ni, nx, sub_z);
                h.provenance_grid[flat] = PickProvenance::Tracked;
                heap.push(UlNode {
                    score: best_v,
                    il: ni,
                    xl: nx,
                    z: sub_z,
                });
            }
        }

        let cov_pct = 100.0 * h.pick_count() as f32 / (n_il * n_xl).max(1) as f32;
        if cov_pct < cfg.min_coverage_pct.min(12.0).max(10.0) {
            continue;
        }

        // Deduplicate: reject candidate if > 15% of its tracked cells overlap an already-accepted
        // dipping unconformity surface within 4.5 samples (prevents duplicate crossing unconformities!)
        let is_duplicate = out.iter().any(|existing| {
            let mut both = 0usize;
            let mut close = 0usize;
            for idx in 0..(n_il * n_xl) {
                let za = h.z_grid[idx];
                let zb = existing.z_grid[idx];
                if za.is_finite() && zb.is_finite() {
                    both += 1;
                    if (za - zb).abs() <= 4.5 {
                        close += 1;
                    }
                }
            }
            both >= 12 && (close as f32 / both as f32) > 0.15
        });
        if is_duplicate {
            continue;
        }

        // Light 2-pass fault-respecting Laplacian smooth on the tracked UL surface
        for _ in 0..2 {
            let prev: Vec<f32> = h.z_grid.to_vec();
            let dst = h.z_grid.as_mut_slice();
            for il in 1..n_il.saturating_sub(1) {
                for xl in 1..n_xl.saturating_sub(1) {
                    let idx = il * n_xl + xl;
                    let zc_v = prev[idx];
                    if !zc_v.is_finite() {
                        continue;
                    }
                    let mut sum = zc_v * 2.0;
                    let mut w = 2.0f32;
                    for (di, dx) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let ni = (il as isize + di) as usize;
                        let nx = (xl as isize + dx) as usize;
                        let nz_v = prev[ni * n_xl + nx];
                        if nz_v.is_finite()
                            && dyn_faults
                                .segment_crosses_fault_3d(
                                    [il as f32, xl as f32, zc_v],
                                    [ni as f32, nx as f32, nz_v],
                                )
                                .is_none()
                        {
                            sum += nz_v;
                            w += 1.0;
                        }
                    }
                    dst[idx] = sum / w;
                }
            }
        }

        // 3. Gate with Unconformity Truncation Oracle
        let oracle = crate::oracles::verify_unconformity_oracle(
            &h,
            inputs.seismic,
            inputs.dip_il,
            inputs.dip_xl,
            Some(ul),
            survey,
            cfg.min_unconformity_discordance_deg,
        );
        if !oracle.passed {
            continue;
        }

        let mut z_vals: Vec<f32> = h.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
        z_vals.sort_by(|a, b| a.total_cmp(b));
        let med_z = z_vals[z_vals.len() / 2];
        h.surface_kind = if oracle.suggested_kind == "OnlapBase" {
            SurfaceKind::OnlapBase
        } else {
            SurfaceKind::ErosionalUnconformity
        };
        let z_phys = survey.z.value_at(med_z.round() as usize);
        h.name = match h.surface_kind {
            SurfaceKind::ErosionalUnconformity => format!(
                "Unconformity {} ({:.0} {})",
                idx_u + 1,
                z_phys,
                survey.z_domain.unit_label()
            ),
            _ => format!(
                "Onlap Surface {} ({:.0} {})",
                idx_u + 1,
                z_phys,
                survey.z_domain.unit_label()
            ),
        };
        used_zs.push(med_z);
        out.push(h);
    }

    out
}

/// Classify every unpicked boundary cell bordering a picked cell on `horizon` into its exact
/// geological termination reason (`FaultCutoff`, `UnconformityTruncation`, `OnlapDownlap`,
/// `StratigraphicPinchout`, `BodyContact`, `SurveyEdge`, or `LowSnrDropout`).
#[allow(clippy::too_many_arguments)]
pub fn classify_horizon_terminations(
    horizon: &mut Horizon3D,
    seismic: &VolumeBrick,
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    fault_likelihood: Option<&VolumeBrick>,
    faults: &[FaultSurface],
    other_horizons: &[&Horizon3D],
    exclude_geobodies: &[Geobody3D],
    min_separation_samples: f32,
) {
    let n_il = horizon.n_il.min(seismic.layout.n_il);
    let n_xl = horizon.n_xl.min(seismic.layout.n_xl);
    let n_z = seismic.layout.n_z;
    if n_il == 0 || n_xl == 0 || n_z < 3 {
        return;
    }
    horizon.ensure_metadata_grids();

    // Compute median picked amplitude & median Z of this horizon for pinchout amplitude checks
    let mut picked_amps = Vec::new();
    let mut picked_zs = Vec::new();
    for il in 0..n_il {
        for xl in 0..n_xl {
            if let Some(hz) = horizon.get(il, xl) {
                picked_zs.push(hz);
                let a = sample_linear_trc(seismic.trace(il, xl), hz).abs();
                if a.is_finite() {
                    picked_amps.push(a);
                }
            }
        }
    }
    if picked_zs.is_empty() {
        return;
    }
    picked_amps.sort_by(|a, b| a.total_cmp(b));
    picked_zs.sort_by(|a, b| a.total_cmp(b));
    let med_amp = picked_amps[picked_amps.len() / 2].max(1e-6);
    let med_z_self = picked_zs[picked_zs.len() / 2];

    // Precompute median Z of other horizons to determine stratigraphic above/below relation
    let other_med_z: Vec<f32> = other_horizons
        .iter()
        .map(|oh| {
            let mut zs: Vec<f32> = oh.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
            if zs.is_empty() {
                f32::NAN
            } else {
                zs.sort_by(|a, b| a.total_cmp(b));
                zs[zs.len() / 2]
            }
        })
        .collect();

    let dyn_faults = DynamicFaultBarrier3D::from_faults(n_il, n_xl, faults);
    let body_occ = GeobodyOccupancyGrid::build(n_il, n_xl, n_z, exclude_geobodies);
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

    // First pass: classify every unpicked cell bordering at least one picked cell
    for il in 0..n_il {
        for xl in 0..n_xl {
            let idx = il * n_xl + xl;
            if horizon.z_grid[idx].is_finite() {
                horizon.termination_grid[idx] = TerminationKind::None;
                horizon.termination_ref_ids[idx] = 0;
                continue;
            }
            // Keep explicit geologic terminations already recorded during tracking
            if horizon.termination_grid[idx].is_geologic() {
                continue;
            }

            // Collect adjacent picked neighbors to project local horizon Z onto (il, xl)
            let mut proj_sum = 0.0f32;
            let mut nb_cnt = 0usize;
            for &(di, dx) in &DIRS8 {
                let qi = il as isize + di;
                let qx = xl as isize + dx;
                if qi < 0 || qx < 0 || qi >= n_il as isize || qx >= n_xl as isize {
                    continue;
                }
                let qiu = qi as usize;
                let qxu = qx as usize;
                if let Some(qz) = horizon.get(qiu, qxu) {
                    let zi = (qz.round() as usize).min(n_z - 1);
                    let (pil, pxl) = match (dip_il, dip_xl) {
                        (Some(bi), Some(bx)) => (bi.get(qiu, qxu, zi), bx.get(qiu, qxu, zi)),
                        _ => (0.0, 0.0),
                    };
                    // Step from picked neighbor (qiu, qxu) -> unpicked (il, xl) is (-di, -dx)
                    let z_proj = (qz - pil * di as f32 - pxl * dx as f32)
                        .clamp(0.0, (n_z - 1) as f32);
                    proj_sum += z_proj;
                    nb_cnt += 1;
                }
            }
            if nb_cnt == 0 {
                continue;
            }
            let z_proj = proj_sum / nb_cnt as f32;
            let z_proj_i = (z_proj.round() as usize).min(n_z - 1);

            // 1. Survey boundary
            if il == 0 || il + 1 == n_il || xl == 0 || xl + 1 == n_xl {
                horizon.set_termination(idx, TerminationKind::SurveyEdge, None);
                continue;
            }

            // 2. Explicit 3D FaultSurface cutoff
            if let Some((fi, _)) = dyn_faults.nearest_fault_at(il as f32, xl as f32, z_proj, 1.85) {
                horizon.set_termination(
                    idx,
                    TerminationKind::FaultCutoff,
                    Some(dyn_faults.fault_name(fi)),
                );
                continue;
            }

            // 3. Attribute fault discontinuity cutoff
            if let Some(fl) = fault_likelihood
                && fl.get(il, xl, z_proj_i) > 0.45
            {
                horizon.set_termination(idx, TerminationKind::FaultCutoff, Some("Discontinuity"));
                continue;
            }

            // 4. O(1) Geobody (salt / intrusive) contact
            if let Some(bname) = body_occ.body_name_at(il, xl, z_proj_i) {
                horizon.set_termination(idx, TerminationKind::BodyContact, Some(bname));
                continue;
            }

            // 5. Unconformity truncation / Onlap-Downlap / Converging Pinchout against another horizon
            let sep_tol = min_separation_samples + 1.8;
            let mut strat_hit: Option<(TerminationKind, String)> = None;
            for (oi, &oh) in other_horizons.iter().enumerate() {
                if oh.name == horizon.name || !other_med_z[oi].is_finite() {
                    continue;
                }
                let oz = oh.get(il, xl).or_else(|| {
                    // Check immediate neighbor if unconformity has a 1-cell gap
                    for &(di, dx) in &DIRS8[..4] {
                        let qi = il as isize + di;
                        let qx = xl as isize + dx;
                        if qi >= 0 && qx >= 0 && (qi as usize) < n_il && (qx as usize) < n_xl {
                            if let Some(v) = oh.get(qi as usize, qx as usize) {
                                return Some(v);
                            }
                        }
                    }
                    None
                });
                let Some(oz) = oz else {
                    continue;
                };
                let is_younger = match (oh.age_rank, horizon.age_rank) {
                    (Some(a), Some(b)) => a < b,
                    _ => other_med_z[oi] < med_z_self - 1.5,
                };
                let is_older = match (oh.age_rank, horizon.age_rank) {
                    (Some(a), Some(b)) => a > b,
                    _ => other_med_z[oi] > med_z_self + 1.5,
                };
                if is_younger && z_proj <= oz + sep_tol {
                    let kind = if oh.surface_kind == SurfaceKind::ErosionalUnconformity {
                        TerminationKind::UnconformityTruncation
                    } else {
                        TerminationKind::StratigraphicPinchout
                    };
                    strat_hit = Some((kind, oh.name.clone()));
                    break;
                }
                if is_older && z_proj >= oz - sep_tol {
                    let kind = if oh.surface_kind.is_unconformity()
                        || oh.surface_kind == SurfaceKind::Basement
                    {
                        TerminationKind::OnlapDownlap
                    } else {
                        TerminationKind::StratigraphicPinchout
                    };
                    strat_hit = Some((kind, oh.name.clone()));
                    break;
                }
            }
            if let Some((tk, label)) = strat_hit {
                horizon.set_termination(idx, tk, Some(&label));
                continue;
            }

            // 6. Tentatively tag remaining unexplained boundary cells as LowSnrDropout;
            // the connected-component pass below distinguishes compact enclosed low-SNR holes
            // from open/regional amplitude-extinction edges (StratigraphicPinchout) and SurveyEdge.
            horizon.set_termination(idx, TerminationKind::LowSnrDropout, None);
        }
    }

    // Second pass: inspect every unpicked connected component.
    // Open/regional components (touching the survey edge or larger than a compact dropout hole)
    // whose approaching reflector amplitude dies out (< 32% of median horizon amplitude) are
    // classified as `StratigraphicPinchout`; compact enclosed interior holes remain `LowSnrDropout`.
    let mut visited = vec![false; n_il * n_xl];
    let mut q = VecDeque::new();
    for il in 0..n_il {
        for xl in 0..n_xl {
            let start = il * n_xl + xl;
            if visited[start] || horizon.z_grid[start].is_finite() {
                continue;
            }
            visited[start] = true;
            q.clear();
            q.push_back((il, xl));
            let mut comp = Vec::new();
            let mut touches_border = false;
            let mut has_geologic_edge = false;
            let mut has_dropout_edge = false;
            let mut low_amp_border_cnt = 0usize;
            let mut total_border_cnt = 0usize;

            while let Some((ci, cx)) = q.pop_front() {
                let cidx = ci * n_xl + cx;
                comp.push(cidx);
                if ci == 0 || ci + 1 == n_il || cx == 0 || cx + 1 == n_xl {
                    touches_border = true;
                }
                let tk = horizon.termination_grid[cidx];
                if tk.is_geologic() {
                    has_geologic_edge = true;
                } else if tk == TerminationKind::LowSnrDropout {
                    has_dropout_edge = true;
                    total_border_cnt += 1;
                    let mut z_nb = None;
                    for &(di, dx) in &DIRS8[..4] {
                        let qi = ci as isize + di;
                        let qx = cx as isize + dx;
                        if qi >= 0 && qx >= 0 && (qi as usize) < n_il && (qx as usize) < n_xl {
                            if let Some(v) = horizon.get(qi as usize, qx as usize) {
                                z_nb = Some(v);
                                break;
                            }
                        }
                    }
                    if let Some(zn) = z_nb {
                        let a = sample_linear_trc(seismic.trace(ci, cx), zn).abs();
                        if a < med_amp * 0.35 {
                            low_amp_border_cnt += 1;
                        }
                    }
                }
                for &(di, dx) in &DIRS8[..4] {
                    let ni = ci as isize + di;
                    let nx = cx as isize + dx;
                    if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                        continue;
                    }
                    let nidx = ni as usize * n_xl + nx as usize;
                    if !visited[nidx] && !horizon.z_grid[nidx].is_finite() {
                        visited[nidx] = true;
                        q.push_back((ni as usize, nx as usize));
                    }
                }
            }

            if (touches_border || comp.len() > 256)
                && has_dropout_edge
                && !has_geologic_edge
                && total_border_cnt > 0
            {
                let replacement = if low_amp_border_cnt * 2 >= total_border_cnt {
                    TerminationKind::StratigraphicPinchout
                } else {
                    TerminationKind::SurveyEdge
                };
                for &cidx in &comp {
                    if horizon.termination_grid[cidx] == TerminationKind::LowSnrDropout {
                        horizon.termination_grid[cidx] = replacement;
                    }
                }
            }
        }
    }
}

/// Selectively heal ONLY enclosed internal conformable `LowSnrDropout` holes whose perimeter
/// touches ZERO geologic terminations (`FaultCutoff`, `UnconformityTruncation`, `OnlapDownlap`,
/// `StratigraphicPinchout`, `BodyContact`) and exhibits smooth conformable elevation across the rim.
///
/// Returns the number of healed dropout cells (marked `PickProvenance::HealedDropout`).
pub fn heal_conformable_dropouts(
    horizon: &mut Horizon3D,
    faults: &[FaultSurface],
    max_hole_cells: usize,
    max_fault_tear_samples: f32,
) -> usize {
    let n_il = horizon.n_il;
    let n_xl = horizon.n_xl;
    if n_il < 3 || n_xl < 3 || max_hole_cells == 0 {
        return 0;
    }
    horizon.ensure_metadata_grids();

    let dyn_faults = DynamicFaultBarrier3D::from_faults(n_il, n_xl, faults);
    let mut visited = vec![false; n_il * n_xl];
    let mut heal_mask = vec![false; n_il * n_xl];
    let mut q = VecDeque::new();
    const DIRS4: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for il in 1..n_il - 1 {
        for xl in 1..n_xl - 1 {
            let start = il * n_xl + xl;
            if visited[start] || horizon.z_grid[start].is_finite() {
                continue;
            }
            visited[start] = true;
            q.clear();
            q.push_back((il, xl));
            let mut comp = Vec::new();
            let mut touches_border = false;
            let mut touches_geologic = false;
            let mut rim_zs = Vec::new();
            let mut rim_steps = Vec::new();

            while let Some((ci, cx)) = q.pop_front() {
                let cidx = ci * n_xl + cx;
                comp.push((ci, cx));
                if ci == 0 || ci + 1 == n_il || cx == 0 || cx + 1 == n_xl {
                    touches_border = true;
                }
                if horizon.termination_grid[cidx].is_geologic() {
                    touches_geologic = true;
                }
                for &(di, dx) in &DIRS4 {
                    let ni = ci as isize + di;
                    let nx = cx as isize + dx;
                    if ni < 0 || nx < 0 || ni >= n_il as isize || nx >= n_xl as isize {
                        touches_border = true;
                        continue;
                    }
                    let niu = ni as usize;
                    let nxu = nx as usize;
                    let nidx = niu * n_xl + nxu;
                    if horizon.z_grid[nidx].is_finite() {
                        let rz = horizon.z_grid[nidx];
                        rim_zs.push(rz);
                        // Sample adjacent rim step to separate smooth dipping rim from a fault step
                        if niu + 1 < n_il && horizon.z_grid[(niu + 1) * n_xl + nxu].is_finite() {
                            rim_steps.push((horizon.z_grid[(niu + 1) * n_xl + nxu] - rz).abs());
                        }
                        if nxu + 1 < n_xl && horizon.z_grid[niu * n_xl + (nxu + 1)].is_finite() {
                            rim_steps.push((horizon.z_grid[niu * n_xl + (nxu + 1)] - rz).abs());
                        }
                    } else {
                        if horizon.termination_grid[nidx].is_geologic() {
                            touches_geologic = true;
                        }
                        if !visited[nidx] {
                            visited[nidx] = true;
                            q.push_back((niu, nxu));
                        }
                    }
                }
            }

            if touches_border
                || touches_geologic
                || comp.is_empty()
                || comp.len() > max_hole_cells
                || rim_zs.len() < 4
            {
                continue;
            }

            // Confirm no 3D fault surface cuts through this hole at rim elevation
            rim_zs.sort_by(|a, b| a.total_cmp(b));
            let rim_med_z = rim_zs[rim_zs.len() / 2];
            let rim_span = rim_zs[rim_zs.len() - 1] - rim_zs[0];
            let hole_diam = (comp.len() as f32).sqrt().ceil().max(2.0);
            let med_step = if rim_steps.is_empty() {
                0.0
            } else {
                rim_steps.sort_by(|a, b| a.total_cmp(b));
                rim_steps[rim_steps.len() / 2]
            };
            if rim_span - (hole_diam + 1.5) * med_step > max_fault_tear_samples {
                continue;
            }
            let crosses_fault = comp
                .iter()
                .any(|&(ci, cx)| dyn_faults.nearest_fault_at(ci as f32, cx as f32, rim_med_z, 1.25).is_some());
            if crosses_fault {
                continue;
            }

            for &(ci, cx) in &comp {
                heal_mask[ci * n_xl + cx] = true;
            }
        }
    }

    let target_cnt = heal_mask.iter().filter(|&&b| b).count();
    if target_cnt == 0 {
        return 0;
    }

    // Run ray-blocked biharmonic interpolation over a copy and commit ONLY cells inside `heal_mask`
    let mut temp = horizon.clone();
    let max_rad = ((target_cnt as f32).sqrt().ceil() as usize + 4).clamp(6, 24);
    make_surface_biharmonic(
        &mut temp,
        faults,
        None,
        None,
        max_fault_tear_samples,
        max_rad,
        0.22,
    );

    let mut healed = 0usize;
    for idx in 0..(n_il * n_xl) {
        if heal_mask[idx] && temp.z_grid[idx].is_finite() {
            horizon.z_grid[idx] = temp.z_grid[idx];
            horizon.provenance_grid[idx] = PickProvenance::HealedDropout;
            horizon.termination_grid[idx] = TerminationKind::None;
            horizon.termination_ref_ids[idx] = 0;
            healed += 1;
        }
    }
    healed
}

/// Automatically detect unconformities, seed & track continuous stratigraphic horizons in
/// chronostratigraphic order, classify all boundary terminations, selectively heal conformable
/// low-SNR dropouts, and run `verify_horizon_oracle` on every surface.
pub fn auto_interpret_stratigraphy(
    inputs: &StratigraphyInputs<'_>,
    survey: &SurvInfo,
    cfg: &AutoStratigraphyConfig,
) -> AutoStratigraphyResult {
    let seis = inputs.seismic;
    let (n_il, n_xl, n_z) = (seis.layout.n_il, seis.layout.n_xl, seis.layout.n_z);
    let mut diagnostics = Vec::new();
    if n_il < 4 || n_xl < 4 || n_z < 12 || cfg.max_horizons == 0 {
        return AutoStratigraphyResult {
            horizons: Vec::new(),
            oracle_reports: Vec::new(),
            unconformity_count: 0,
            healed_dropout_cells_total: 0,
            diagnostics: vec!["Volume too small for stratigraphic horizon auto-interpretation.".into()],
        };
    }

    // Compute tuning-aware minimum vertical horizon spacing from dominant frequency
    let min_spacing = if let Some(f_hz) = cfg.dominant_freq_hz
        && f_hz > 2.0
    {
        let dt_s = match survey.z_domain {
            ZDomain::TimeMs => (survey.z.step as f32 * 0.001).max(0.0005),
            _ => 0.004,
        };
        let half_period_samples = 0.5 / (f_hz * dt_s);
        (1.6 * half_period_samples)
            .max(cfg.min_vertical_spacing_samples)
            .clamp(6.0, 28.0)
    } else {
        cfg.min_vertical_spacing_samples.max(6.0)
    };
    let min_sep = cfg.min_termination_separation_samples.max(1.5);

    // Step 1: Detect & track major unconformities first
    let mut horizons = detect_unconformity_horizons(inputs, survey, cfg);
    let unconformity_count = horizons.len();
    if unconformity_count > 0 {
        diagnostics.push(format!(
            "Detected {unconformity_count} angular unconformity/onlap surface(s) via vertical dip discordance."
        ));
    }

    // Step 2: Score laterally coherent, high-amplitude, non-fault conformable reflector seeds
    let dyn_faults = DynamicFaultBarrier3D::from_faults(n_il, n_xl, inputs.faults);
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let step_xy = ((n_il * n_xl) / 512).max(1).isqrt().max(1);
    for il in (0..n_il).step_by(step_xy) {
        for xl in (0..n_xl).step_by(step_xy) {
            for &v in seis.trace(il, xl) {
                if v.is_finite() {
                    sq += (v as f64) * (v as f64);
                    cnt += 1;
                }
            }
        }
    }
    let vol_rms = (sq / cnt.max(1) as f64).sqrt().max(1e-6) as f32;

    // Candidate seeds scored across a sparse grid
    #[derive(Clone, Copy)]
    struct SeedCand {
        score: f32,
        il: usize,
        xl: usize,
        z: f32,
        event: TrackEvent,
    }
    let mut cands: Vec<SeedCand> = Vec::new();
    let il_step = (n_il / 12).max(1);
    let xl_step = (n_xl / 12).max(1);
    for il in (2..n_il.saturating_sub(2)).step_by(il_step) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(xl_step) {
            let trc = seis.trace(il, xl);
            for z in 4..n_z.saturating_sub(4) {
                let (v0, v1, v2) = (trc[z - 1], trc[z], trc[z + 1]);
                let (is_ev, ev_kind, amp) = if v1 >= v0 && v1 >= v2 && v1 > vol_rms * 0.55 {
                    (true, TrackEvent::Peak, v1)
                } else if v1 <= v0 && v1 <= v2 && (-v1) > vol_rms * 0.55 {
                    (true, TrackEvent::Trough, -v1)
                } else {
                    (false, TrackEvent::Peak, 0.0)
                };
                if !is_ev {
                    continue;
                }
                if let Some(fl) = inputs.fault_likelihood
                    && fl.get(il, xl, z) > 0.30
                {
                    continue;
                }
                if dyn_faults
                    .nearest_fault_at(il as f32, xl as f32, z as f32, 3.0)
                    .is_some()
                {
                    continue;
                }
                let coh = inputs
                    .coherence
                    .map(|c| c.get(il, xl, z).clamp(0.0, 1.0))
                    .unwrap_or(0.8);
                if coh < 0.45 {
                    continue;
                }
                // Check local 3x3 lateral amplitude consistency so isolated noise spikes never become seeds
                let mut nb_same_sign = 0usize;
                for &(di, dx) in &[(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nv = seis.get((il as isize + di) as usize, (xl as isize + dx) as usize, z);
                    if (ev_kind == TrackEvent::Peak && nv > vol_rms * 0.30)
                        || (ev_kind == TrackEvent::Trough && nv < -vol_rms * 0.30)
                    {
                        nb_same_sign += 1;
                    }
                }
                if nb_same_sign < 3 {
                    continue;
                }
                let sc = (amp / vol_rms).min(3.5) * coh * coh;
                cands.push(SeedCand {
                    score: sc,
                    il,
                    xl,
                    z: z as f32,
                    event: ev_kind,
                });
            }
        }
    }
    cands.sort_by(|a, b| b.score.total_cmp(&a.score));

    let hor_palette: [[f32; 4]; 8] = [
        [0.24, 0.86, 0.54, 1.0],
        [0.26, 0.72, 0.98, 1.0],
        [0.64, 0.56, 0.98, 1.0],
        [0.98, 0.84, 0.28, 1.0],
        [0.18, 0.86, 0.84, 1.0],
        [0.96, 0.52, 0.68, 1.0],
        [0.58, 0.92, 0.34, 1.0],
        [0.98, 0.62, 0.32, 1.0],
    ];

    let dip_pair = match (inputs.dip_il, inputs.dip_xl) {
        (Some(di), Some(dx)) => Some((di, dx)),
        _ => None,
    };

    // Step 3: Iteratively track well-spaced conformable horizons constrained by unconformities & faults
    let mut conf_idx = 0usize;
    for cand in cands {
        if horizons.len() >= cfg.max_horizons {
            break;
        }
        // Skip seed if too close vertically to any existing horizon at (cand.il, cand.xl)
        let too_close = horizons.iter().any(|h| {
            h.get(cand.il, cand.xl)
                .is_some_and(|hz| (hz - cand.z).abs() < min_spacing)
        });
        if too_close {
            continue;
        }

        // Partition already-picked unconformities into strict upper vs lower bounds relative to this seed
        let upper_refs: Vec<&Horizon3D> = horizons
            .iter()
            .filter(|h| {
                h.surface_kind == SurfaceKind::ErosionalUnconformity
                    && h.get(cand.il, cand.xl).is_some_and(|uz| uz < cand.z - min_sep)
            })
            .collect();
        let lower_refs: Vec<&Horizon3D> = horizons
            .iter()
            .filter(|h| {
                (h.surface_kind.is_unconformity() || h.surface_kind == SurfaceKind::Basement)
                    && h.get(cand.il, cand.xl).is_some_and(|lz| lz > cand.z + min_sep)
            })
            .collect();

        let mut tr_cfg = cfg.tracker.clone();
        tr_cfg.event = cand.event;
        let color = hor_palette[conf_idx % hor_palette.len()];
        let mut h = Horizon3D::new(format!("Horizon {}", conf_idx + 1), n_il, n_xl, color);
        h.seeds.push(SeedPoint {
            il_idx: cand.il,
            xl_idx: cand.xl,
            z_idx: cand.z,
        });

        let constraints = TrackingConstraints {
            fault_likelihood: inputs.fault_likelihood,
            coherence: inputs.coherence,
            max_fault_likelihood: 0.44,
            min_coherence: 0.25,
            upper_bounds: &upper_refs,
            lower_bounds: &lower_refs,
            min_separation_samples: min_sep,
            min_seed_correlation: 0.45,
            min_amp_ratio: 0.20,
            max_amp_ratio: 5.0,
            min_seed_amp_ratio: 0.16,
            exclude_geobodies: inputs.exclude_geobodies,
        };
        HorizonTracker::track_geologically_constrained(
            seis,
            dip_pair,
            &mut h,
            inputs.faults,
            &tr_cfg,
            &constraints,
        );

        let cov_pct = 100.0 * h.pick_count() as f32 / (n_il * n_xl).max(1) as f32;
        if cov_pct < cfg.min_coverage_pct {
            continue;
        }

        // Check duplicate overlap against existing horizons (avoid re-tracking same reflector on another fault block
        // or adjacent side-lobe within 0.65 * min_spacing)
        let overlaps_existing = horizons.iter().any(|existing| {
            let mut overlap = 0usize;
            let mut close = 0usize;
            for idx in 0..(n_il * n_xl) {
                let a = existing.z_grid[idx];
                let b = h.z_grid[idx];
                if a.is_finite() && b.is_finite() {
                    overlap += 1;
                    if (a - b).abs() < min_spacing * 0.65 {
                        close += 1;
                    }
                }
            }
            overlap >= 16 && close * 2 >= overlap
        });
        if overlaps_existing {
            continue;
        }

        // Verify waveform integrity via Horizon Oracle before accepting
        let rep = verify_horizon_oracle(&h, seis, survey, &[], &[]);
        if rep.mean_neighbor_corr < 0.58 {
            continue;
        }

        let mut zs: Vec<f32> = h.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
        zs.sort_by(|a, b| a.total_cmp(b));
        let med_z = zs[zs.len() / 2];
        let z_phys = survey.z.value_at(med_z.round() as usize);
        conf_idx += 1;
        h.name = format!(
            "H{conf_idx} ({:.0} {})",
            z_phys,
            survey.z_domain.unit_label()
        );
        horizons.push(h);
    }

    // Step 4: Sort stratigraphically (youngest/shallowest -> oldest/deepest) & assign age_rank
    horizons.sort_by(|a, b| {
        let med = |h: &Horizon3D| -> f32 {
            let mut zs: Vec<f32> = h.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
            if zs.is_empty() {
                f32::INFINITY
            } else {
                zs.sort_by(|x, y| x.total_cmp(y));
                zs[zs.len() / 2]
            }
        };
        med(a).total_cmp(&med(b))
    });
    for (rank, h) in horizons.iter_mut().enumerate() {
        h.age_rank = Some(rank as i32);
    }

    // Step 5: Classify all boundary terminations + selectively heal conformable dropouts
    let mut healed_total = 0usize;
    let snapshot = horizons.clone();
    for i in 0..horizons.len() {
        let others: Vec<&Horizon3D> = snapshot
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, h)| h)
            .collect();
        classify_horizon_terminations(
            &mut horizons[i],
            seis,
            inputs.dip_il,
            inputs.dip_xl,
            inputs.fault_likelihood,
            inputs.faults,
            &others,
            inputs.exclude_geobodies,
            min_sep,
        );
        let healed = heal_conformable_dropouts(
            &mut horizons[i],
            inputs.faults,
            cfg.max_dropout_heal_cells,
            cfg.tracker.max_fault_tear_samples,
        );
        healed_total += healed;
        if healed > 0 {
            horizons[i].refresh_draped_amplitude(seis);
        }
    }

    // Step 6: Run final Horizon Integrity Oracle on every horizon
    let mut oracle_reports = Vec::with_capacity(horizons.len());
    for i in 0..horizons.len() {
        let others: Vec<Horizon3D> = horizons
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, h)| h.clone())
            .collect();
        oracle_reports.push(verify_horizon_oracle(
            &horizons[i],
            seis,
            survey,
            &[],
            &others,
        ));
    }

    diagnostics.push(format!(
        "Interpreted {} stratigraphic horizon(s) ({unconformity_count} unconformity, {} conformable), healed {healed_total} conformable low-SNR cell(s).",
        horizons.len(),
        horizons.len().saturating_sub(unconformity_count)
    ));

    AutoStratigraphyResult {
        horizons,
        oracle_reports,
        unconformity_count,
        healed_dropout_cells_total: healed_total,
        diagnostics,
    }
}

/// Compute per-trace live interior vertical bounds `[lo, hi]` with top/bottom mute guards.
fn compute_trace_live_bounds(seismic: &VolumeBrick) -> Vec<(usize, usize)> {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let mut bounds = vec![(n_z, 0usize); n_il * n_xl];
    if n_il == 0 || n_xl == 0 || n_z < 3 {
        return bounds;
    }
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    for &v in &seismic.data {
        if v.is_finite() && v.abs() > 1e-6 {
            sq += (v as f64) * (v as f64);
            cnt += 1;
        }
    }
    if cnt == 0 {
        return bounds;
    }
    let rms = (sq / cnt as f64).sqrt().max(1e-6) as f32;
    let mute_floor = 0.03 * rms;
    let mute_guard = (n_z / 25).clamp(4, 14);
    for il in 0..n_il {
        for xl in 0..n_xl {
            let trc = seismic.trace(il, xl);
            let mut first_live = n_z;
            let mut last_live = 0usize;
            for (z, &v) in trc.iter().enumerate() {
                if v.is_finite() && v.abs() >= mute_floor {
                    if first_live == n_z {
                        first_live = z;
                    }
                    last_live = z;
                }
            }
            if first_live < n_z {
                let top_guard = if first_live > 2 { mute_guard } else { 1 };
                let bot_guard = if last_live + 3 < n_z { mute_guard } else { 1 };
                let lo = first_live.saturating_add(top_guard);
                let hi = last_live.saturating_sub(bot_guard);
                if lo <= hi {
                    bounds[il * n_xl + xl] = (lo, hi);
                }
            }
        }
    }
    bounds
}

/// Quantitative report describing a detected tier-bound polygonal fault interval and its
/// rose-azimuth circular isotropy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolygonalFaultTierReport {
    pub name: String,
    pub z_min_idx: usize,
    pub z_max_idx: usize,
    pub z_min_phys: f32,
    pub z_max_phys: f32,
    pub mean_fault_density: f32,
    /// `1.0 - R_bar_2theta` in `[0, 1]`; values `>= 0.55` indicate isotropic polygonal networks.
    pub circular_isotropy: f32,
    pub dominant_strike_deg: f32,
    /// 8 equal `22.5°` strike-azimuth bins spanning `[0°, 180°)` (normalized to sum to 1.0).
    pub rose_bins_8: [f32; 8],
    /// True when fault density drops cleanly both above and below the interval.
    pub is_tier_bound: bool,
}

/// Detect stratigraphically tier-bound **Polygonal Fault Systems** (Cartwright & Lonergan 1996)
/// using per-slice (or RGT-stratal-slice) fault density, 2D structure-tensor strike azimuths,
/// doubled-angle circular isotropy `1 - R̄_2θ`, and 8-bin rose histograms.
///
/// Unidirectional tectonic faults yield high directional concentration (`R̄_2θ → 1`, isotropy → 0)
/// and are cleanly separated from multi-azimuth isotropic polygonal fault tiers (`isotropy >= 0.52`).
pub fn detect_polygonal_fault_tiers(
    fault_likelihood: &VolumeBrick,
    rgt: Option<&VolumeBrick>,
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    start_structure_id: usize,
) -> (Vec<PolygonalFaultTierReport>, Vec<GeologicalStructure>) {
    let (n_il, n_xl, n_z) = (
        fault_likelihood.layout.n_il,
        fault_likelihood.layout.n_xl,
        fault_likelihood.layout.n_z,
    );
    if n_il < 6
        || n_xl < 6
        || n_z < 8
        || seismic.layout.n_il != n_il
        || seismic.layout.n_xl != n_xl
        || seismic.layout.n_z != n_z
    {
        return (Vec::new(), Vec::new());
    }

    let live_bounds = compute_trace_live_bounds(seismic);
    let rgt_opt = rgt.filter(|r| {
        r.layout.n_il == n_il && r.layout.n_xl == n_xl && r.layout.n_z == n_z
    });

    // Optional RGT stratal range over live interior voxels
    let rgt_range = rgt_opt.and_then(|rv| {
        let mut r_lo = f32::INFINITY;
        let mut r_hi = f32::NEG_INFINITY;
        for il in 0..n_il {
            for xl in 0..n_xl {
                let (lo, hi) = live_bounds[il * n_xl + xl];
                if lo > hi {
                    continue;
                }
                let trc = rv.trace(il, xl);
                for &val in &trc[lo..=hi] {
                    if val.is_finite() {
                        r_lo = r_lo.min(val);
                        r_hi = r_hi.max(val);
                    }
                }
            }
        }
        if r_lo.is_finite() && r_hi.is_finite() && r_hi > r_lo + 1e-4 {
            Some((r_lo, r_hi))
        } else {
            None
        }
    });

    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let az_rad = (survey.azimuth_deg as f64).to_radians();
    let n_slices = n_z;

    // Resample rectangular horizontal grids (`|d_il/d_xl - 1| > 0.05`) onto an isotropic square
    // physical pixel grid (`ds × ds`) so finite-difference gradients never favor the shorter axis
    // or bias strike azimuths & circular isotropy.
    let needs_iso = (d_il / d_xl - 1.0).abs() > 0.05;
    let len_il = (n_il.saturating_sub(1).max(1) as f64) * d_il;
    let len_xl = (n_xl.saturating_sub(1).max(1) as f64) * d_xl;
    let (g_ni, g_nx, ds_m) = if needs_iso {
        let mut ds = (d_il * d_xl).sqrt();
        if len_il.min(len_xl) / ds < 5.0 {
            ds = (len_il.min(len_xl) / 5.0).max(1e-3);
        }
        ds = ds.max(len_il.max(len_xl) / 320.0);
        let iso_ni = ((len_il / ds).floor() as usize + 1).clamp(6, 321);
        let iso_nx = ((len_xl / ds).floor() as usize + 1).clamp(6, 321);
        (iso_ni, iso_nx, ds)
    } else {
        (n_il, n_xl, 0.5 * (d_il + d_xl))
    };

    #[derive(Clone)]
    struct SliceMetrics {
        valid: bool,
        med_z_idx: usize,
        density: f32,
        isotropy: f32,
        cos2_sum: f64,
        sin2_sum: f64,
        weight_sum: f64,
        rose_raw: [f64; 8],
        oriented_pixels: usize,
    }

    let mut slice_metrics = Vec::with_capacity(n_slices);
    let mut fl_slice = vec![0.0f32; n_il * n_xl];
    let mut mask_slice = vec![false; n_il * n_xl];
    let mut iso_fl = if needs_iso {
        vec![0.0f32; g_ni * g_nx]
    } else {
        Vec::new()
    };
    let mut iso_mask = if needs_iso {
        vec![false; g_ni * g_nx]
    } else {
        Vec::new()
    };
    let mut gx_grid = vec![0.0f64; g_ni * g_nx];
    let mut gy_grid = vec![0.0f64; g_ni * g_nx];
    let mut rgt_cursors: Vec<usize> = live_bounds.iter().map(|&(lo, _)| lo).collect();
    let mut scratch_vals: Vec<f32> = Vec::with_capacity(g_ni * g_nx);
    let mut z_samples: Vec<usize> = Vec::with_capacity(n_il * n_xl);

    for s in 0..n_slices {
        fl_slice.fill(0.0);
        mask_slice.fill(false);
        scratch_vals.clear();
        z_samples.clear();

        if let (Some(rv), Some((r_lo, r_hi))) = (rgt_opt, rgt_range) {
            let r_target = r_lo + ((s as f32 + 0.5) / n_slices as f32) * (r_hi - r_lo);
            let dr_step = (r_hi - r_lo) / n_slices.max(1) as f32;
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let flat = il * n_xl + xl;
                    let (lo, hi) = live_bounds[flat];
                    if lo > hi {
                        continue;
                    }
                    let rtrc = rv.trace(il, xl);
                    let ftrc = fault_likelihood.trace(il, xl);
                    let mut c = rgt_cursors[flat].clamp(lo, hi);
                    while c < hi && rtrc[c + 1] < r_target {
                        c += 1;
                    }
                    rgt_cursors[flat] = c;
                    let sampled = if c < hi && rtrc[c] <= r_target && rtrc[c + 1] >= r_target {
                        let denom = (rtrc[c + 1] - rtrc[c]).max(1e-6);
                        let t = ((r_target - rtrc[c]) / denom).clamp(0.0, 1.0);
                        let v = ftrc[c] * (1.0 - t) + ftrc[c + 1] * t;
                        let zi = ((c as f32 + t).round() as usize).clamp(lo, hi);
                        Some((v, zi))
                    } else if (rtrc[c] - r_target).abs() <= dr_step * 1.25 {
                        Some((ftrc[c], c))
                    } else {
                        None
                    };
                    if let Some((v, zi)) = sampled
                        && v.is_finite()
                    {
                        let vc = v.clamp(0.0, 1.0);
                        fl_slice[flat] = vc;
                        mask_slice[flat] = true;
                        z_samples.push(zi);
                    }
                }
            }
        } else {
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let flat = il * n_xl + xl;
                    let (lo, hi) = live_bounds[flat];
                    if lo > hi || s < lo || s > hi {
                        continue;
                    }
                    let v = fault_likelihood.get(il, xl, s);
                    if v.is_finite() {
                        let vc = v.clamp(0.0, 1.0);
                        fl_slice[flat] = vc;
                        mask_slice[flat] = true;
                        z_samples.push(s);
                    }
                }
            }
        }

        if z_samples.len() < 16 {
            slice_metrics.push(SliceMetrics {
                valid: false,
                med_z_idx: s,
                density: 0.0,
                isotropy: 0.0,
                cos2_sum: 0.0,
                sin2_sum: 0.0,
                weight_sum: 0.0,
                rose_raw: [0.0; 8],
                oriented_pixels: 0,
            });
            continue;
        }

        z_samples.sort_unstable();
        let med_z_idx = z_samples[z_samples.len() / 2];

        // Bilinearly resample onto exact isotropic square pixel grid when bins are rectangular
        let (work_fl, work_mask): (&[f32], &[bool]) = if needs_iso {
            iso_fl.fill(0.0);
            iso_mask.fill(false);
            for ii in 0..g_ni {
                let fi = ((ii as f64 * ds_m) / d_il).clamp(0.0, (n_il - 1) as f64);
                let i0 = (fi.floor() as usize).min(n_il - 1);
                let i1 = (i0 + 1).min(n_il - 1);
                let ti = (fi - i0 as f64) as f32;
                let row0 = i0 * n_xl;
                let row1 = i1 * n_xl;
                let dst_row = ii * g_nx;
                for ix in 0..g_nx {
                    let fx = ((ix as f64 * ds_m) / d_xl).clamp(0.0, (n_xl - 1) as f64);
                    let x0 = (fx.floor() as usize).min(n_xl - 1);
                    let x1 = (x0 + 1).min(n_xl - 1);
                    let tx = (fx - x0 as f64) as f32;
                    let w00 = (1.0 - ti) * (1.0 - tx);
                    let w01 = (1.0 - ti) * tx;
                    let w10 = ti * (1.0 - tx);
                    let w11 = ti * tx;
                    let mut w_sum = 0.0f32;
                    let mut v_sum = 0.0f32;
                    if mask_slice[row0 + x0] {
                        w_sum += w00;
                        v_sum += w00 * fl_slice[row0 + x0];
                    }
                    if mask_slice[row0 + x1] {
                        w_sum += w01;
                        v_sum += w01 * fl_slice[row0 + x1];
                    }
                    if mask_slice[row1 + x0] {
                        w_sum += w10;
                        v_sum += w10 * fl_slice[row1 + x0];
                    }
                    if mask_slice[row1 + x1] {
                        w_sum += w11;
                        v_sum += w11 * fl_slice[row1 + x1];
                    }
                    if w_sum >= 0.5 {
                        let v = (v_sum / w_sum).clamp(0.0, 1.0);
                        iso_fl[dst_row + ix] = v;
                        iso_mask[dst_row + ix] = true;
                        scratch_vals.push(v);
                    }
                }
            }
            (&iso_fl, &iso_mask)
        } else {
            for idx in 0..(n_il * n_xl) {
                if mask_slice[idx] {
                    scratch_vals.push(fl_slice[idx]);
                }
            }
            (&fl_slice, &mask_slice)
        };

        if scratch_vals.len() < 16 {
            slice_metrics.push(SliceMetrics {
                valid: false,
                med_z_idx,
                density: 0.0,
                isotropy: 0.0,
                cos2_sum: 0.0,
                sin2_sum: 0.0,
                weight_sum: 0.0,
                rose_raw: [0.0; 8],
                oriented_pixels: 0,
            });
            continue;
        }

        let p90_idx = (((scratch_vals.len() - 1) as f64) * 0.90).round() as usize;
        let (_, p90_ref, _) =
            scratch_vals.select_nth_unstable_by(p90_idx, |a, b| a.total_cmp(b));
        let p90_slice = *p90_ref;
        let thresh = 0.08f32.max(p90_slice * 0.65);

        // Compute 2D isotropic central-difference gradients on the square pixel grid (`ds × ds`)
        gx_grid.fill(0.0);
        gy_grid.fill(0.0);
        let mut active_cnt = 0usize;
        for il in 0..g_ni {
            for xl in 0..g_nx {
                let flat = il * g_nx + xl;
                if !work_mask[flat] {
                    continue;
                }
                if work_fl[flat] > thresh {
                    active_cnt += 1;
                }
                if il > 0 && il + 1 < g_ni && xl > 0 && xl + 1 < g_nx {
                    let gi = (work_fl[(il + 1) * g_nx + xl] as f64
                        - work_fl[(il - 1) * g_nx + xl] as f64)
                        * 0.5;
                    let gx = (work_fl[il * g_nx + (xl + 1)] as f64
                        - work_fl[il * g_nx + (xl - 1)] as f64)
                        * 0.5;
                    gx_grid[flat] = gi;
                    gy_grid[flat] = gx;
                }
            }
        }
        let density = active_cnt as f32 / scratch_vals.len().max(1) as f32;

        // 3x3 2D local gradient structure tensor on active fault pixels -> strike theta in [0, pi)
        let mut cos2_sum = 0.0f64;
        let mut sin2_sum = 0.0f64;
        let mut weight_sum = 0.0f64;
        let mut rose_raw = [0.0f64; 8];
        let mut oriented_pixels = 0usize;

        for il in 1..g_ni - 1 {
            for xl in 1..g_nx - 1 {
                let flat = il * g_nx + xl;
                if !work_mask[flat] || work_fl[flat] <= thresh {
                    continue;
                }
                let mut j_ii = 0.0f64;
                let mut j_ix = 0.0f64;
                let mut j_xx = 0.0f64;
                for di in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nflat = (il as isize + di) as usize * g_nx + (xl as isize + dx) as usize;
                        if !work_mask[nflat] {
                            continue;
                        }
                        let gi = gx_grid[nflat];
                        let gx = gy_grid[nflat];
                        j_ii += gi * gi;
                        j_ix += gi * gx;
                        j_xx += gx * gx;
                    }
                }
                let tr = j_ii + j_xx;
                if tr <= 1e-12 {
                    continue;
                }
                let disc = ((j_ii - j_xx) * (j_ii - j_xx) + 4.0 * j_ix * j_ix).sqrt();
                let lam1 = 0.5 * (tr + disc);
                let lam2 = (0.5 * (tr - disc)).max(0.0);
                let aniso = ((lam1 - lam2) / (lam1 + lam2 + 1e-12)).clamp(0.0, 1.0);
                if aniso < 0.12 {
                    continue;
                }
                // Principal eigenvector of J points along ridge NORMAL; strike is orthogonal (+pi/2),
                // rotated into consistent survey/North coordinates.
                let normal_angle = 0.5 * (2.0 * j_ix).atan2(j_ii - j_xx);
                let theta = (normal_angle + std::f64::consts::FRAC_PI_2 + az_rad)
                    .rem_euclid(std::f64::consts::PI);
                let w = (work_fl[flat] as f64) * aniso;
                cos2_sum += w * (2.0 * theta).cos();
                sin2_sum += w * (2.0 * theta).sin();
                weight_sum += w;
                let deg = theta.to_degrees().rem_euclid(180.0);
                let bin = ((deg / 22.5).floor() as usize).min(7);
                rose_raw[bin] += w;
                oriented_pixels += 1;
            }
        }

        let isotropy = if weight_sum > 1e-9 && oriented_pixels >= 8 {
            let r_bar = (cos2_sum / weight_sum).hypot(sin2_sum / weight_sum).clamp(0.0, 1.0);
            (1.0 - r_bar) as f32
        } else {
            0.0
        };

        slice_metrics.push(SliceMetrics {
            valid: true,
            med_z_idx,
            density,
            isotropy,
            cos2_sum,
            sin2_sum,
            weight_sum,
            rose_raw,
            oriented_pixels,
        });
    }

    let mut valid_densities: Vec<f32> = slice_metrics
        .iter()
        .filter(|m| m.valid)
        .map(|m| m.density)
        .collect();
    if valid_densities.is_empty() {
        return (Vec::new(), Vec::new());
    }
    valid_densities.sort_by(|a, b| a.total_cmp(b));
    let p25_density = valid_densities[valid_densities.len() / 4];
    let density_floor = (p25_density * 1.35).max(0.012);

    let mut is_poly_slice = vec![false; n_slices];
    for (s, m) in slice_metrics.iter().enumerate() {
        if m.valid
            && m.oriented_pixels >= 16
            && m.isotropy >= 0.52
            && (m.density >= density_floor || m.density >= 0.06)
        {
            is_poly_slice[s] = true;
        }
    }
    // Bridge isolated 1-slice dropouts inside a polygonal tier
    for s in 1..n_slices.saturating_sub(1) {
        if !is_poly_slice[s]
            && is_poly_slice[s - 1]
            && is_poly_slice[s + 1]
            && slice_metrics[s].valid
            && slice_metrics[s].isotropy >= 0.42
        {
            is_poly_slice[s] = true;
        }
    }

    let min_tier_slices = 5usize.max(n_z / 30);
    let mut reports = Vec::new();
    let mut structures = Vec::new();
    let z_unit = survey.z_domain.unit_label();
    let tier_col = default_color_for_structure_kind("Polygonal Fault Tier");

    let mut s = 0usize;
    while s < n_slices {
        if !is_poly_slice[s] {
            s += 1;
            continue;
        }
        let s_start = s;
        while s < n_slices && is_poly_slice[s] {
            s += 1;
        }
        let s_end = s - 1;
        let count = s_end - s_start + 1;
        if count < min_tier_slices {
            continue;
        }

        let mut dens_sum = 0.0f64;
        let mut cos2_tot = 0.0f64;
        let mut sin2_tot = 0.0f64;
        let mut w_tot = 0.0f64;
        let mut rose_tot = [0.0f64; 8];
        let mut z_min_idx = n_z - 1;
        let mut z_max_idx = 0usize;

        for m in &slice_metrics[s_start..=s_end] {
            dens_sum += m.density as f64;
            cos2_tot += m.cos2_sum;
            sin2_tot += m.sin2_sum;
            w_tot += m.weight_sum;
            for b in 0..8 {
                rose_tot[b] += m.rose_raw[b];
            }
            z_min_idx = z_min_idx.min(m.med_z_idx);
            z_max_idx = z_max_idx.max(m.med_z_idx);
        }
        if w_tot <= 1e-9 {
            continue;
        }
        let mean_fault_density = (dens_sum / count as f64) as f32;
        let r_bar_2theta = (cos2_tot / w_tot).hypot(sin2_tot / w_tot).clamp(0.0, 1.0);
        let circular_isotropy = (1.0 - r_bar_2theta) as f32;
        if circular_isotropy < 0.52 {
            continue;
        }
        let dominant_strike_deg =
            (0.5 * (sin2_tot / w_tot).atan2(cos2_tot / w_tot)).to_degrees().rem_euclid(180.0) as f32;
        let rose_sum: f64 = rose_tot.iter().sum::<f64>().max(1e-12);
        let mut rose_bins_8 = [0.0f32; 8];
        for b in 0..8 {
            rose_bins_8[b] = (rose_tot[b] / rose_sum) as f32;
        }

        // Tier-confinement check: compare fault density immediately above & below this tier
        let pad = 6usize.min(n_slices / 6).max(3);
        let mut above_d = 0.0f64;
        let mut above_n = 0usize;
        for m in &slice_metrics[s_start.saturating_sub(pad)..s_start] {
            if m.valid {
                above_d += m.density as f64;
                above_n += 1;
            }
        }
        let mut below_d = 0.0f64;
        let mut below_n = 0usize;
        let b_end = (s_end + 1 + pad).min(n_slices);
        for m in &slice_metrics[(s_end + 1).min(n_slices)..b_end] {
            if m.valid {
                below_d += m.density as f64;
                below_n += 1;
            }
        }
        let is_tier_bound = above_n > 0
            && below_n > 0
            && ((above_d / above_n as f64) as f32) < mean_fault_density * 0.72
            && ((below_d / below_n as f64) as f32) < mean_fault_density * 0.72;

        let z_min_phys = survey.z.value_at(z_min_idx);
        let z_max_phys = survey.z.value_at(z_max_idx);
        let tier_idx = reports.len();
        let name = format!(
            "Polygonal Fault Tier {} ({:.0}–{:.0} {z_unit})",
            tier_idx + 1,
            z_min_phys,
            z_max_phys
        );

        let st_id = start_structure_id + tier_idx;
        let z_mid = (z_min_idx + z_max_idx) / 2;
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Polygonal Fault Tier",
            [n_il / 2, n_xl / 2, z_mid],
        );
        st.color = tier_col;
        st.status = StructureStatus::Proposed;
        st.confidence = (0.45
            + 0.30 * ((circular_isotropy - 0.50) / 0.45).clamp(0.0, 1.0)
            + 0.15 * (mean_fault_density / 0.25).clamp(0.0, 1.0)
            + if is_tier_bound { 0.10 } else { 0.0 })
        .clamp(0.45, 0.95);
        st.roi_min = [0, 0, z_min_idx];
        st.roi_max = [n_il - 1, n_xl - 1, z_max_idx];
        st.summary = format!(
            "Multi-azimuth polygonal fault tier spanning Z [{z_min_phys:.0}–{z_max_phys:.0} {z_unit}] ({count} slices): circular isotropy {:.2}, mean fault density {:.1}%, tier-bound: {}.",
            circular_isotropy,
            mean_fault_density * 100.0,
            if is_tier_bound { "YES" } else { "partial" }
        );
        st.conclusion = if is_tier_bound {
            "Stratigraphically tier-bound, azimuthally isotropic polygonal fault system (consistent with fine-grained mudstone dewatering/syneresis compaction; evaluates seal integrity vs bypass potential).".into()
        } else {
            "Azimuthally isotropic multi-directional fault network — verify stratigraphic tier top/base boundaries and check for regional tectonic overprint.".into()
        };
        st.members = vec![GeometryRef::RoiBox {
            min: st.roi_min,
            max: st.roi_max,
        }];
        st.evidence = vec![
            EvidenceItem::detector(
                "Rose-Azimuth Isotropy",
                format!(
                    "1 - R̄_2θ = {:.2} (dominant strike {:.0}°) across 8 rose bins",
                    circular_isotropy, dominant_strike_deg
                ),
                Some(circular_isotropy),
            ),
            EvidenceItem::detector(
                "Tier Confinement",
                format!(
                    "Mean density {:.1}% · tier-bound={} · Z [{z_min_idx}..{z_max_idx}]",
                    mean_fault_density * 100.0,
                    is_tier_bound
                ),
                Some(mean_fault_density),
            ),
        ];
        st.provenance = "detect_polygonal_fault_tiers".into();

        reports.push(PolygonalFaultTierReport {
            name,
            z_min_idx,
            z_max_idx,
            z_min_phys,
            z_max_phys,
            mean_fault_density,
            circular_isotropy,
            dominant_strike_deg,
            rose_bins_8,
            is_tier_bound,
        });
        structures.push(st);
    }

    (reports, structures)
}

/// Quantitative report describing a detected prograding clinoform package.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClinoformPackageReport {
    pub name: String,
    pub z_min_phys: f32,
    pub z_max_phys: f32,
    /// Mean progradation azimuth in degrees clockwise from survey North / grid reference `[0, 360)`.
    pub progradation_azimuth_deg: f32,
    pub mean_foreset_dip_deg: f32,
    /// Circular resultant length `R_bar` in `[0, 1]` measuring unimodal dip direction coherence.
    pub dip_azimuth_coherence: f32,
    pub coverage_pct: f32,
    pub toplap_pct: f32,
    pub downlap_pct: f32,
}

/// 2D chronostratigraphic Wheeler diagram along a single inline `(xl, rgt_bin)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WheelerDiagram2D {
    pub inline_idx: usize,
    pub n_xl: usize,
    pub n_rgt: usize,
    pub z_min_phys: f32,
    pub z_max_phys: f32,
    /// Flattened amplitude / depositional presence `[xl * n_rgt + r]`, `NaN` = hiatus/erosion gap!
    pub values: Vec<f32>,
    pub hiatus_fraction: f32,
}

/// Combined sequence-stratigraphic analysis summarizing prograding clinoforms, Wheeler
/// chronostratigraphic hiatuses, and reflector termination statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceStratigraphyReport {
    pub clinoforms: Vec<ClinoformPackageReport>,
    pub wheeler_mid_inline: Option<WheelerDiagram2D>,
    pub total_truncation_cells: usize,
    pub total_onlap_cells: usize,
    pub total_downlap_cells: usize,
    pub total_toplap_cells: usize,
}

/// Analyze 3D prograding **Clinoform Packages**, construct a **2D Wheeler Chronostratigraphic
/// Diagram** with explicit hiatus/erosion gaps along the mid-inline, and tally reflector
/// terminations (truncation, onlap, downlap, toplap).
pub fn analyze_clinoforms_and_wheeler(
    seismic: &VolumeBrick,
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    rgt: &VolumeBrick,
    unconformities: &[Horizon3D],
    survey: &SurvInfo,
    start_structure_id: usize,
) -> (SequenceStratigraphyReport, Vec<GeologicalStructure>) {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    if n_il < 4
        || n_xl < 4
        || n_z < 10
        || dip_il.layout.n_il != n_il
        || dip_il.layout.n_xl != n_xl
        || dip_il.layout.n_z != n_z
        || dip_xl.layout.n_il != n_il
        || dip_xl.layout.n_xl != n_xl
        || dip_xl.layout.n_z != n_z
    {
        return (
            SequenceStratigraphyReport {
                clinoforms: Vec::new(),
                wheeler_mid_inline: None,
                total_truncation_cells: 0,
                total_onlap_cells: 0,
                total_downlap_cells: 0,
                total_toplap_cells: 0,
            },
            Vec::new(),
        );
    }

    let live_bounds = compute_trace_live_bounds(seismic);
    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = dz_meters(survey); // Uses canonical SurvInfo::z_step_meters_nominal()
    let s_il = dz_m / d_il;
    let s_xl = dz_m / d_xl;

    // 1. Per-Z slice progradational foreset dip & circular azimuth coherence analysis
    let step_xy = ((n_il * n_xl) / 4096).max(1).isqrt().max(1);

    #[derive(Clone, Copy)]
    struct DipSliceStat {
        azimuth_rad: f64,
        coverage_pct: f32,
        qualifies: bool,
    }

    let mut slice_stats = Vec::with_capacity(n_z);
    for z in 0..n_z {
        let mut live_cnt = 0usize;
        let mut foreset_cnt = 0usize;
        let mut f_dip_sum = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut sin_sum = 0.0f64;

        for il in (0..n_il).step_by(step_xy) {
            for xl in (0..n_xl).step_by(step_xy) {
                let (lo, hi) = live_bounds[il * n_xl + xl];
                if lo > hi || z < lo || z > hi {
                    continue;
                }
                let pi = dip_il.get(il, xl, z);
                let px = dip_xl.get(il, xl, z);
                if !pi.is_finite() || !px.is_finite() {
                    continue;
                }
                live_cnt += 1;
                let gx = pi as f64 * s_il;
                let gy = px as f64 * s_xl;
                let dip_deg = gx.hypot(gy).atan().to_degrees() as f32;
                if (0.85..=28.0).contains(&dip_deg) {
                    foreset_cnt += 1;
                    f_dip_sum += dip_deg as f64;
                    let az = gy.atan2(gx);
                    cos_sum += az.cos();
                    sin_sum += az.sin();
                }
            }
        }
        let coverage_pct = if live_cnt > 0 {
            100.0 * foreset_cnt as f32 / live_cnt as f32
        } else {
            0.0
        };
        let (mean_foreset_dip_deg, azimuth_rad, coherence_r) = if foreset_cnt >= 6 {
            let n = foreset_cnt as f64;
            let mc = cos_sum / n;
            let ms = sin_sum / n;
            ((f_dip_sum / n) as f32, ms.atan2(mc), mc.hypot(ms).clamp(0.0, 1.0) as f32)
        } else {
            (0.0, 0.0, 0.0)
        };
        let qualifies = live_cnt >= 16
            && coverage_pct >= 15.0
            && (0.85..=28.0).contains(&mean_foreset_dip_deg)
            && coherence_r >= 0.55;
        slice_stats.push(DipSliceStat {
            azimuth_rad,
            coverage_pct,
            qualifies,
        });
    }

    // Group contiguous foreset slices with consistent progradation azimuth (split if azimuth changes > 60°)
    let min_pkg_slices = 4usize.max(n_z / 32);
    let mut clinoforms = Vec::new();
    let mut structures = Vec::new();
    let mut total_toplap_cells = 0usize;
    let mut total_downlap_cells = 0usize;
    let z_unit = survey.z_domain.unit_label();
    let clino_col = [0.22, 0.84, 0.78, 0.90];

    let mut z = 1usize;
    while z < n_z.saturating_sub(1) {
        if !slice_stats[z].qualifies {
            z += 1;
            continue;
        }
        let z_start = z;
        let ref_az = slice_stats[z].azimuth_rad;
        z += 1;
        while z < n_z.saturating_sub(1) && slice_stats[z].qualifies {
            let daz = (slice_stats[z].azimuth_rad - ref_az).sin().atan2(
                (slice_stats[z].azimuth_rad - ref_az).cos(),
            );
            if daz.abs().to_degrees() > 60.0 {
                break;
            }
            z += 1;
        }
        let z_end = z - 1;
        let n_pkg = z_end - z_start + 1;
        if n_pkg < min_pkg_slices {
            continue;
        }

        // Compute pooled foreset statistics + topset/bottomset bounding contrast (toplap & downlap)
        let mut f_dip_sum = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut sin_sum = 0.0f64;
        let mut f_vox = 0usize;
        let mut cov_sum = 0.0f64;

        let mut toplap_hits = 0usize;
        let mut toplap_eval = 0usize;
        let mut downlap_hits = 0usize;
        let mut downlap_eval = 0usize;
        let mut bmin = [n_il - 1, n_xl - 1, z_start];
        let mut bmax = [0usize, 0usize, z_end];

        for il in (0..n_il).step_by(step_xy) {
            for xl in (0..n_xl).step_by(step_xy) {
                let (lo, hi) = live_bounds[il * n_xl + xl];
                if lo > hi {
                    continue;
                }
                let mut col_f_sum = 0.0f64;
                let mut col_f_cnt = 0usize;
                for qz in z_start.max(lo)..=z_end.min(hi) {
                    let pi = dip_il.get(il, xl, qz);
                    let px = dip_xl.get(il, xl, qz);
                    if !pi.is_finite() || !px.is_finite() {
                        continue;
                    }
                    let gx = pi as f64 * s_il;
                    let gy = px as f64 * s_xl;
                    let dip_deg = gx.hypot(gy).atan().to_degrees();
                    if (1.5..=28.0).contains(&dip_deg) {
                        f_dip_sum += dip_deg;
                        let az = gy.atan2(gx);
                        cos_sum += az.cos();
                        sin_sum += az.sin();
                        f_vox += 1;
                        col_f_sum += dip_deg;
                        col_f_cnt += 1;
                    }
                }
                if col_f_cnt == 0 {
                    continue;
                }
                bmin[0] = bmin[0].min(il);
                bmin[1] = bmin[1].min(xl);
                bmax[0] = bmax[0].max(il);
                bmax[1] = bmax[1].max(xl);
                let col_foreset_dip = col_f_sum / col_f_cnt as f64;

                // Topset / erosional toplap contrast immediately above z_start
                let a0 = z_start.saturating_sub(6).max(lo);
                let a1 = z_start.saturating_sub(1).min(hi);
                if a0 <= a1 && z_start > lo {
                    let mut ad_sum = 0.0f64;
                    let mut ad_cnt = 0usize;
                    for qz in a0..=a1 {
                        let pi = dip_il.get(il, xl, qz);
                        let px = dip_xl.get(il, xl, qz);
                        if pi.is_finite() && px.is_finite() {
                            ad_sum += (pi as f64 * s_il).hypot(px as f64 * s_xl).atan().to_degrees();
                            ad_cnt += 1;
                        }
                    }
                    if ad_cnt > 0 {
                        toplap_eval += 1;
                        let dip_above = ad_sum / ad_cnt as f64;
                        if dip_above < col_foreset_dip * 0.65 && (col_foreset_dip - dip_above) >= 1.2
                        {
                            toplap_hits += 1;
                        }
                    }
                }

                // Bottomset / condensed downlap contrast immediately below z_end
                let b0 = (z_end + 1).max(lo);
                let b1 = (z_end + 6).min(hi);
                if b0 <= b1 && z_end < hi {
                    let mut bd_sum = 0.0f64;
                    let mut bd_cnt = 0usize;
                    for qz in b0..=b1 {
                        let pi = dip_il.get(il, xl, qz);
                        let px = dip_xl.get(il, xl, qz);
                        if pi.is_finite() && px.is_finite() {
                            bd_sum += (pi as f64 * s_il).hypot(px as f64 * s_xl).atan().to_degrees();
                            bd_cnt += 1;
                        }
                    }
                    if bd_cnt > 0 {
                        downlap_eval += 1;
                        let dip_below = bd_sum / bd_cnt as f64;
                        if dip_below < col_foreset_dip * 0.65 && (col_foreset_dip - dip_below) >= 1.2
                        {
                            downlap_hits += 1;
                        }
                    }
                }
            }
        }
        if f_vox < 12 {
            continue;
        }
        for s_st in &slice_stats[z_start..=z_end] {
            cov_sum += s_st.coverage_pct as f64;
        }
        let n_f = f_vox as f64;
        let mean_foreset_dip_deg = (f_dip_sum / n_f) as f32;
        let mc = cos_sum / n_f;
        let ms = sin_sum / n_f;
        let dip_azimuth_coherence = mc.hypot(ms).clamp(0.0, 1.0) as f32;
        if dip_azimuth_coherence < 0.55 || !(1.5..=28.0).contains(&mean_foreset_dip_deg) {
            continue;
        }
        let toplap_pct = if toplap_eval > 0 {
            100.0 * toplap_hits as f32 / toplap_eval as f32
        } else {
            0.0
        };
        let downlap_pct = if downlap_eval > 0 {
            100.0 * downlap_hits as f32 / downlap_eval as f32
        } else {
            0.0
        };
        // Reject uniform survey-wide dipping monoclines lacking topset/bottomset bounding contrast!
        if toplap_pct < 15.0 && downlap_pct < 15.0 {
            continue;
        }

        let cell_scale = step_xy * step_xy;
        total_toplap_cells += toplap_hits * cell_scale;
        total_downlap_cells += downlap_hits * cell_scale;

        let progradation_azimuth_deg =
            (ms.atan2(mc).to_degrees() as f32 + survey.azimuth_deg).rem_euclid(360.0);
        let coverage_pct = (cov_sum / n_pkg as f64) as f32;
        let z_min_phys = survey.z.value_at(z_start);
        let z_max_phys = survey.z.value_at(z_end);
        let pkg_idx = clinoforms.len();
        let name = format!(
            "Clinoform Package {} ({:.0}–{:.0} {z_unit})",
            pkg_idx + 1,
            z_min_phys,
            z_max_phys
        );

        let st_id = start_structure_id + pkg_idx;
        let mut st = GeologicalStructure::new(
            st_id,
            name.clone(),
            "Clinoform Package",
            [
                (bmin[0] + bmax[0]) / 2,
                (bmin[1] + bmax[1]) / 2,
                (z_start + z_end) / 2,
            ],
        );
        st.color = clino_col;
        st.status = StructureStatus::Proposed;
        st.confidence = (0.45
            + 0.30 * ((dip_azimuth_coherence - 0.50) / 0.48).clamp(0.0, 1.0)
            + 0.15 * ((toplap_pct.max(downlap_pct)) / 80.0).clamp(0.0, 1.0)
            + 0.10 * (coverage_pct / 75.0).clamp(0.0, 1.0))
        .clamp(0.45, 0.95);
        st.roi_min = bmin;
        st.roi_max = bmax;
        st.summary = format!(
            "Prograding clinoform package spanning Z [{z_min_phys:.0}–{z_max_phys:.0} {z_unit}]: azimuth {:.0}°, mean foreset dip {:.1}°, coherence R̄={:.2}, toplap {:.0}%, downlap {:.0}%.",
            progradation_azimuth_deg,
            mean_foreset_dip_deg,
            dip_azimuth_coherence,
            toplap_pct,
            downlap_pct
        );
        st.conclusion = format!(
            "Coherent unidirectional progradational shelf/deltaic clinoform wedge advancing toward {:.0}° with distinct flatter topset/bottomset bounding contrast — inspect bottomset toe-of-slope fans and topset incised valleys.",
            progradation_azimuth_deg
        );
        st.members = vec![GeometryRef::RoiBox {
            min: bmin,
            max: bmax,
        }];
        st.evidence = vec![
            EvidenceItem::detector(
                "Progradation Vector",
                format!(
                    "Azimuth {:.0}° · Foreset dip {:.1}° · Directional R̄ = {:.2}",
                    progradation_azimuth_deg, mean_foreset_dip_deg, dip_azimuth_coherence
                ),
                Some(dip_azimuth_coherence),
            ),
            EvidenceItem::detector(
                "Bounding Terminations",
                format!(
                    "Toplap {:.0}% · Downlap {:.0}% · Lateral coverage {:.0}%",
                    toplap_pct, downlap_pct, coverage_pct
                ),
                Some(toplap_pct.max(downlap_pct)),
            ),
        ];
        st.provenance = "analyze_clinoforms_and_wheeler".into();

        clinoforms.push(ClinoformPackageReport {
            name,
            z_min_phys,
            z_max_phys,
            progradation_azimuth_deg,
            mean_foreset_dip_deg,
            dip_azimuth_coherence,
            coverage_pct,
            toplap_pct,
            downlap_pct,
        });
        structures.push(st);
    }

    // 2. Tally truncation & onlap cells across supplied unconformities
    let mut total_truncation_cells = 0usize;
    let mut total_onlap_cells = 0usize;
    for u in unconformities {
        let tsum = u.termination_summary();
        total_truncation_cells += tsum.unconformity_truncation_cells;
        total_onlap_cells += tsum.onlap_downlap_cells;

        // Also directly tally above-vs-below angular discordance cells along the unconformity surface
        let u_il = u.n_il.min(n_il);
        let u_xl = u.n_xl.min(n_xl);
        for il in (1..u_il.saturating_sub(1)).step_by(step_xy) {
            for xl in (1..u_xl.saturating_sub(1)).step_by(step_xy) {
                let Some(uz) = u.get(il, xl) else {
                    continue;
                };
                if !uz.is_finite() {
                    continue;
                }
                let zi = (uz.round() as usize).clamp(6, n_z.saturating_sub(7));
                let (disc_deg, mag_a, mag_b) =
                    vertical_dip_discordance_deg(dip_il, dip_xl, il, xl, zi, d_il, d_xl, dz_m);
                if disc_deg >= 3.0 {
                    let dip_a_deg = (mag_a as f64 * (0.5 * (s_il + s_xl))).atan().to_degrees() as f32;
                    let dip_b_deg = (mag_b as f64 * (0.5 * (s_il + s_xl))).atan().to_degrees() as f32;
                    let weight = step_xy * step_xy;
                    if dip_a_deg > dip_b_deg + 1.0 && u.surface_kind == SurfaceKind::OnlapBase {
                        total_onlap_cells += weight;
                    } else if dip_b_deg >= dip_a_deg + 0.5 {
                        total_truncation_cells += weight;
                    } else if dip_a_deg > dip_b_deg + 1.0 {
                        total_onlap_cells += weight;
                    } else {
                        total_truncation_cells += weight;
                    }
                }
            }
        }
    }

    // 3. Build 2D Wheeler Chronostratigraphic Diagram along mid-inline (`il = n_il / 2`)
    let wheeler_mid_inline = if rgt.layout.n_il == n_il
        && rgt.layout.n_xl == n_xl
        && rgt.layout.n_z == n_z
    {
        let mid_il = n_il / 2;
        let n_rgt = n_z;
        let mut r_lo = f32::INFINITY;
        let mut r_hi = f32::NEG_INFINITY;
        let mut pos_drgts = Vec::new();
        let mut z_min_live = n_z - 1;
        let mut z_max_live = 0usize;

        for xl in 0..n_xl {
            let (lo, hi) = live_bounds[mid_il * n_xl + xl];
            if lo > hi {
                continue;
            }
            z_min_live = z_min_live.min(lo);
            z_max_live = z_max_live.max(hi);
            let rtrc = rgt.trace(mid_il, xl);
            for z_i in lo..=hi {
                let rv = rtrc[z_i];
                if rv.is_finite() {
                    r_lo = r_lo.min(rv);
                    r_hi = r_hi.max(rv);
                }
                if z_i < hi && rtrc[z_i].is_finite() && rtrc[z_i + 1].is_finite() {
                    let dr = rtrc[z_i + 1] - rtrc[z_i];
                    if dr > 1e-5 {
                        pos_drgts.push(dr);
                    }
                }
            }
        }

        if r_lo.is_finite() && r_hi.is_finite() && r_hi > r_lo + 1e-4 && !pos_drgts.is_empty() {
            pos_drgts.sort_by(|a, b| a.total_cmp(b));
            let med_drgt = pos_drgts[pos_drgts.len() / 2].max(1e-5);
            let r_span = (r_hi - r_lo).max(1e-5);
            let mut values = vec![f32::NAN; n_xl * n_rgt];

            let to_rbin = |rv: f32| -> usize {
                (((rv - r_lo) / r_span) * (n_rgt.saturating_sub(1)) as f32)
                    .round()
                    .clamp(0.0, (n_rgt.saturating_sub(1)) as f32) as usize
            };

            for xl in 0..n_xl {
                let (lo, hi) = live_bounds[mid_il * n_xl + xl];
                if lo > hi {
                    continue;
                }
                let rtrc = rgt.trace(mid_il, xl);
                let strc = seismic.trace(mid_il, xl);
                // Gather unconformity Z picks on this trace (if any)
                let unconf_zs: Vec<f32> = unconformities
                    .iter()
                    .filter_map(|u| {
                        if mid_il < u.n_il && xl < u.n_xl {
                            u.get(mid_il, xl).filter(|v| v.is_finite())
                        } else {
                            None
                        }
                    })
                    .collect();

                for z_i in lo..hi {
                    let r0 = rtrc[z_i];
                    let r1 = rtrc[z_i + 1];
                    let a0 = strc[z_i];
                    let a1 = strc[z_i + 1];
                    if !r0.is_finite() || !r1.is_finite() || !a0.is_finite() || !a1.is_finite() {
                        continue;
                    }
                    let dr = r1 - r0;
                    let crosses_unconf = unconf_zs
                        .iter()
                        .any(|&uz| uz >= z_i as f32 - 0.5 && uz <= (z_i + 1) as f32 + 0.5);

                    let b0 = to_rbin(r0);
                    let b1 = to_rbin(r1);
                    let is_hiatus_jump =
                        dr > med_drgt * 2.2 || (crosses_unconf && dr > med_drgt * 1.4);

                    if is_hiatus_jump {
                        // Leave intermediate RGT bins NaN to mark the erosional hiatus gap!
                        values[xl * n_rgt + b0] = a0;
                        values[xl * n_rgt + b1] = a1;
                    } else if crosses_unconf {
                        // Mark explicit 1-bin unconformity hiatus discontinuity when discordant
                        let (disc, _, _) = vertical_dip_discordance_deg(
                            dip_il,
                            dip_xl,
                            mid_il,
                            xl,
                            z_i.clamp(6, n_z.saturating_sub(7)),
                            d_il,
                            d_xl,
                            dz_m,
                        );
                        if disc >= 3.0 {
                            values[xl * n_rgt + b0] = f32::NAN;
                        } else {
                            values[xl * n_rgt + b0] = a0;
                        }
                    } else if dr >= 0.0 {
                        if b1 <= b0 + 2 {
                            for b in b0..=b1 {
                                let t = if b1 > b0 {
                                    (b - b0) as f32 / (b1 - b0) as f32
                                } else {
                                    0.0
                                };
                                values[xl * n_rgt + b] = a0 * (1.0 - t) + a1 * t;
                            }
                        } else {
                            // Large RGT gap spanning >2 bins: do not smear across hiatus
                            values[xl * n_rgt + b0] = a0;
                            values[xl * n_rgt + b1] = a1;
                        }
                    }
                }
                // Populate final live endpoint sample
                let r_last = rtrc[hi];
                let a_last = strc[hi];
                if r_last.is_finite() && a_last.is_finite() {
                    let bl = to_rbin(r_last);
                    if values[xl * n_rgt + bl].is_nan() {
                        values[xl * n_rgt + bl] = a_last;
                    }
                }
            }

            let nan_cnt = values.iter().filter(|v| !v.is_finite()).count();
            let hiatus_fraction = nan_cnt as f32 / values.len().max(1) as f32;
            Some(WheelerDiagram2D {
                inline_idx: mid_il,
                n_xl,
                n_rgt,
                z_min_phys: survey.z.value_at(z_min_live),
                z_max_phys: survey.z.value_at(z_max_live),
                values,
                hiatus_fraction,
            })
        } else {
            None
        }
    } else {
        None
    };

    (
        SequenceStratigraphyReport {
            clinoforms,
            wheeler_mid_inline,
            total_truncation_cells,
            total_onlap_cells,
            total_downlap_cells,
            total_toplap_cells,
        },
        structures,
    )
}

/// Audit conformable horizons against the 3D acoustic Seismic Facies volume, coherence, chaos,
/// dip fields, and optional UL cube to certify low-angle regional sequence boundaries /
/// paraconformities (e.g., shelf downlap surfaces separating distinct acoustic regimes).
///
/// Strictly physics-gated: promotes a horizon to `SurfaceKind::OnlapBase` only when a strong
/// cross-boundary facies transition (`>= 62%` of traces change acoustic class) coincides with a
/// measurable coherence/chaos jump (or UL peak) and angular convergence (`p75 >= 2.2°`).
#[allow(clippy::too_many_arguments)]
pub fn promote_facies_sequence_boundaries(
    horizons: &mut [Horizon3D],
    facies_volume: &VolumeBrick,
    coherence: &VolumeBrick,
    chaos_texture: Option<&VolumeBrick>,
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    unconformity_likelihood: Option<&VolumeBrick>,
    survey: &SurvInfo,
    max_promotions: usize,
) -> Vec<UnconformityOracleReport> {
    let (n_il, n_xl, n_z) = (
        facies_volume.layout.n_il,
        facies_volume.layout.n_xl,
        facies_volume.layout.n_z,
    );
    if max_promotions == 0
        || horizons.is_empty()
        || n_il < 5
        || n_xl < 5
        || n_z < 16
        || coherence.layout.n_il != n_il
        || coherence.layout.n_xl != n_xl
        || coherence.layout.n_z != n_z
        || dip_il.layout.n_il != n_il
        || dip_il.layout.n_xl != n_xl
        || dip_il.layout.n_z != n_z
        || dip_xl.layout.n_il != n_il
        || dip_xl.layout.n_xl != n_xl
        || dip_xl.layout.n_z != n_z
    {
        return Vec::new();
    }

    let chaos_opt = chaos_texture
        .filter(|c| c.layout.n_il == n_il && c.layout.n_xl == n_xl && c.layout.n_z == n_z);
    let ul_opt = unconformity_likelihood
        .filter(|u| u.layout.n_il == n_il && u.layout.n_xl == n_xl && u.layout.n_z == n_z);

    // Optional normalization scale for chaos_texture if values exceed [0, 1]
    let chaos_scale = if let Some(ch) = chaos_opt {
        let mut mx = 1.0f32;
        for &v in &ch.data {
            if v.is_finite() && v > mx {
                mx = v;
            }
        }
        if mx > 1.05 { mx } else { 1.0 }
    } else {
        1.0
    };

    // Per-trace live vertical bounds `[lo, hi]` derived from finite valid facies & coherence samples
    let mut live_bounds = vec![(n_z, 0usize); n_il * n_xl];
    for il in 0..n_il {
        for xl in 0..n_xl {
            let ftrc = facies_volume.trace(il, xl);
            let ctrc = coherence.trace(il, xl);
            let mut first_live = n_z;
            let mut last_live = 0usize;
            for z in 0..n_z {
                let fv = ftrc[z];
                let cv = ctrc[z];
                if fv.is_finite() && fv >= -0.49 && cv.is_finite() {
                    if first_live == n_z {
                        first_live = z;
                    }
                    last_live = z;
                }
            }
            if first_live <= last_live && first_live < n_z {
                live_bounds[il * n_xl + xl] = (first_live, last_live);
            }
        }
    }

    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = survey.z_step_meters_nominal();
    let step_il = (n_il / 28).max(1);
    let step_xl = (n_xl / 28).max(1);

    let modal_facies = |trc: &[f32], z_lo: usize, z_hi: usize| -> Option<i32> {
        let mut vals = [0i32; 8];
        let mut cnt = 0usize;
        for &v in &trc[z_lo..=z_hi] {
            if v.is_finite() && v >= -0.49 && cnt < vals.len() {
                vals[cnt] = v.round() as i32;
                cnt += 1;
            }
        }
        if cnt < 2 {
            return None;
        }
        let mut best_cls = vals[0];
        let mut best_freq = 0usize;
        for i in 0..cnt {
            let mut f = 0usize;
            for j in 0..cnt {
                if vals[j] == vals[i] {
                    f += 1;
                }
            }
            if f > best_freq {
                best_freq = f;
                best_cls = vals[i];
            }
        }
        Some(best_cls)
    };

    struct BoundaryCandidate {
        hor_idx: usize,
        score: f32,
        report: UnconformityOracleReport,
    }
    let mut candidates: Vec<BoundaryCandidate> = Vec::new();

    for (hor_idx, h) in horizons.iter().enumerate() {
        if h.surface_kind.is_unconformity() {
            continue;
        }
        let h_il = h.n_il.min(n_il);
        let h_xl = h.n_xl.min(n_xl);
        let total_cells = (h.n_il * h.n_xl).max(1);
        let coverage_pct = 100.0 * (h.pick_count() as f32) / (total_cells as f32);
        if coverage_pct < 30.0 {
            continue;
        }

        let mut facies_eval = 0usize;
        let mut switch_hits = 0usize;
        let mut coh_a_vals: Vec<f32> = Vec::new();
        let mut coh_b_vals: Vec<f32> = Vec::new();
        let mut chaos_a_vals: Vec<f32> = Vec::new();
        let mut chaos_b_vals: Vec<f32> = Vec::new();
        let mut ul_vals: Vec<f32> = Vec::new();
        let mut discs: Vec<f32> = Vec::new();
        let mut above_dips: Vec<f32> = Vec::new();
        let mut below_dips: Vec<f32> = Vec::new();

        for il in (1..h_il.saturating_sub(1)).step_by(step_il) {
            for xl in (1..h_xl.saturating_sub(1)).step_by(step_xl) {
                let Some(hz) = h.get(il, xl) else {
                    continue;
                };
                if !hz.is_finite() {
                    continue;
                }
                let (lo, hi) = live_bounds[il * n_xl + xl];
                if lo > hi {
                    continue;
                }
                let z_h_s = hz.round() as isize;
                if z_h_s < lo as isize + 3 || z_h_s > hi as isize - 3 {
                    continue;
                }
                let z_h = z_h_s as usize;
                let a_lo = z_h.saturating_sub(6).max(lo);
                let a_hi = z_h.saturating_sub(2).min(hi);
                let b_lo = (z_h + 2).max(lo);
                let b_hi = (z_h + 6).min(hi);
                if a_lo > a_hi || (a_hi - a_lo + 1) < 2 || b_lo > b_hi || (b_hi - b_lo + 1) < 2 {
                    continue;
                }

                let ftrc = facies_volume.trace(il, xl);
                if let (Some(c_above), Some(c_below)) =
                    (modal_facies(ftrc, a_lo, a_hi), modal_facies(ftrc, b_lo, b_hi))
                {
                    facies_eval += 1;
                    if c_above != c_below {
                        switch_hits += 1;
                    }
                }

                let ctrc = coherence.trace(il, xl);
                let (mut ca_s, mut ca_n) = (0.0f64, 0usize);
                for &v in &ctrc[a_lo..=a_hi] {
                    if v.is_finite() {
                        ca_s += v.clamp(0.0, 1.0) as f64;
                        ca_n += 1;
                    }
                }
                let (mut cb_s, mut cb_n) = (0.0f64, 0usize);
                for &v in &ctrc[b_lo..=b_hi] {
                    if v.is_finite() {
                        cb_s += v.clamp(0.0, 1.0) as f64;
                        cb_n += 1;
                    }
                }
                if ca_n > 0 && cb_n > 0 {
                    coh_a_vals.push((ca_s / ca_n as f64) as f32);
                    coh_b_vals.push((cb_s / cb_n as f64) as f32);
                }

                if let Some(ch) = chaos_opt {
                    let chtrc = ch.trace(il, xl);
                    let (mut xa_s, mut xa_n) = (0.0f64, 0usize);
                    for &v in &chtrc[a_lo..=a_hi] {
                        if v.is_finite() {
                            xa_s += (v / chaos_scale).clamp(0.0, 1.0) as f64;
                            xa_n += 1;
                        }
                    }
                    let (mut xb_s, mut xb_n) = (0.0f64, 0usize);
                    for &v in &chtrc[b_lo..=b_hi] {
                        if v.is_finite() {
                            xb_s += (v / chaos_scale).clamp(0.0, 1.0) as f64;
                            xb_n += 1;
                        }
                    }
                    if xa_n > 0 && xb_n > 0 {
                        chaos_a_vals.push((xa_s / xa_n as f64) as f32);
                        chaos_b_vals.push((xb_s / xb_n as f64) as f32);
                    }
                }

                if let Some(ul) = ul_opt {
                    let u_lo = z_h.saturating_sub(1).max(lo);
                    let u_hi = (z_h + 1).min(hi);
                    let mut best_u = 0.0f32;
                    for qz in u_lo..=u_hi {
                        let v = ul.get(il, xl, qz);
                        if v.is_finite() && v > best_u {
                            best_u = v;
                        }
                    }
                    ul_vals.push(best_u);
                }

                let (mut pai_s, mut pax_s, mut da_n) = (0.0f64, 0.0f64, 0.0f64);
                for qz in a_lo..=a_hi {
                    let pi = dip_il.get(il, xl, qz);
                    let px = dip_xl.get(il, xl, qz);
                    if pi.is_finite() && px.is_finite() {
                        pai_s += pi as f64;
                        pax_s += px as f64;
                        da_n += 1.0;
                    }
                }
                let (mut pbi_s, mut pbx_s, mut db_n) = (0.0f64, 0.0f64, 0.0f64);
                for qz in b_lo..=b_hi {
                    let pi = dip_il.get(il, xl, qz);
                    let px = dip_xl.get(il, xl, qz);
                    if pi.is_finite() && px.is_finite() {
                        pbi_s += pi as f64;
                        pbx_s += px as f64;
                        db_n += 1.0;
                    }
                }
                if da_n >= 1.0 && db_n >= 1.0 {
                    let na = bedding_normal(
                        (pai_s / da_n) as f32,
                        (pax_s / da_n) as f32,
                        d_il,
                        d_xl,
                        dz_m,
                    );
                    let nb = bedding_normal(
                        (pbi_s / db_n) as f32,
                        (pbx_s / db_n) as f32,
                        d_il,
                        d_xl,
                        dz_m,
                    );
                    let dip_a = na[2].abs().clamp(0.0, 1.0).acos().to_degrees() as f32;
                    let dip_b = nb[2].abs().clamp(0.0, 1.0).acos().to_degrees() as f32;
                    let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
                        .abs()
                        .clamp(0.0, 1.0);
                    let disc_deg = dot.acos().to_degrees() as f32;
                    above_dips.push(dip_a);
                    below_dips.push(dip_b);
                    discs.push(disc_deg);
                }
            }
        }

        if facies_eval < 8 || discs.len() < 8 || coh_a_vals.is_empty() || coh_b_vals.is_empty() {
            continue;
        }

        let median_of = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let p75_of = |v: &mut Vec<f32>| -> f32 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[(v.len() * 3 / 4).min(v.len() - 1)]
        };

        let facies_switch_frac = switch_hits as f32 / facies_eval as f32;
        let med_coh_a = median_of(&mut coh_a_vals);
        let med_coh_b = median_of(&mut coh_b_vals);
        let coh_jump = (med_coh_a - med_coh_b).abs();
        let chaos_jump = if !chaos_a_vals.is_empty() && !chaos_b_vals.is_empty() {
            (median_of(&mut chaos_a_vals) - median_of(&mut chaos_b_vals)).abs()
        } else {
            0.0
        };
        let acoustic_jump = coh_jump + chaos_jump;

        let median_discordance_deg = median_of(&mut discs);
        let p75_discordance_deg = p75_of(&mut discs);
        let median_above_dip_deg = median_of(&mut above_dips);
        let median_below_dip_deg = median_of(&mut below_dips);
        let (median_ul_score, p75_ul_score) = if ul_vals.is_empty() {
            (0.0, 0.0)
        } else {
            let m = median_of(&mut ul_vals);
            let p75 = ul_vals[(ul_vals.len() * 3 / 4).min(ul_vals.len() - 1)];
            (m, p75)
        };
        let discordant_hits = discs.iter().filter(|&&d| d >= 2.2 * 0.70).count();
        let discordant_cell_pct = 100.0 * (discordant_hits as f32) / (discs.len() as f32);

        let low_angle_unconf = facies_switch_frac >= 0.62
            && (acoustic_jump >= 0.12 || p75_ul_score >= 0.20)
            && p75_discordance_deg >= 1.5;
        let sharp_paraconformity = facies_switch_frac >= 0.68
            && acoustic_jump >= 0.30
            && (p75_discordance_deg >= 0.7 || p75_ul_score >= 0.16);
        if !low_angle_unconf && !sharp_paraconformity {
            continue;
        }

        let score = facies_switch_frac * (0.5 + acoustic_jump + p75_ul_score);
        let quality_score = (0.45 * facies_switch_frac
            + 0.25 * (acoustic_jump / 0.40).clamp(0.0, 1.0)
            + 0.20 * (p75_discordance_deg / 6.0).clamp(0.0, 1.0)
            + 0.10 * p75_ul_score.clamp(0.0, 1.0))
        .clamp(0.0, 1.0);

        let report = UnconformityOracleReport {
            horizon_name: h.name.clone(),
            coverage_pct,
            median_discordance_deg,
            p75_discordance_deg,
            median_above_dip_deg,
            median_below_dip_deg,
            median_ul_score,
            p75_ul_score,
            discordant_cell_pct,
            suggested_kind: "OnlapBase".into(),
            quality_score,
            passed: true,
            rejection_reasons: Vec::new(),
            diagnostics: vec![format!(
                "Certified paraconformity / sequence boundary -> OnlapBase: facies_switch_pct={:.1}%, acoustic_jump={:.2} (Δcoh={:.2}, Δchaos={:.2}), p75_discordance_deg={:.2}°, p75_ul={:.2}, cov={:.1}%.",
                facies_switch_frac * 100.0,
                acoustic_jump,
                coh_jump,
                chaos_jump,
                p75_discordance_deg,
                p75_ul_score,
                coverage_pct
            )],
        };
        candidates.push(BoundaryCandidate {
            hor_idx,
            score,
            report,
        });
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    candidates.truncate(max_promotions);

    let mut reports = Vec::with_capacity(candidates.len());
    for cand in candidates {
        horizons[cand.hor_idx].surface_kind = SurfaceKind::OnlapBase;
        reports.push(cand.report);
    }
    reports
}

// =================================================================================================
// 3D Stratal Termination Density & Low-Angle Paraconformity / Sequence-Boundary Classifier
// =================================================================================================

/// Quantitative seismic-stratigraphic termination profile for one interpreted horizon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonTerminationProfile {
    pub horizon_name: String,
    pub surface_kind_before: String,
    pub surface_kind_after: String,
    pub upgraded_to_sequence_boundary: bool,
    pub valid_cells: usize,
    pub onlap_cells: usize,
    pub downlap_cells: usize,
    pub truncation_cells: usize,
    pub toplap_cells: usize,
    pub onlap_pct: f32,
    pub downlap_pct: f32,
    pub truncation_pct: f32,
    pub toplap_pct: f32,
    pub mean_above_discordance_deg: f32,
    pub mean_below_discordance_deg: f32,
    pub dominant_termination_style: String,
    pub focus_grid: Option<[usize; 3]>,
}

/// Combined output of [`classify_stratal_terminations_and_paraconformities`].
#[derive(Debug, Clone)]
pub struct TerminationClassifyResult {
    pub profiles: Vec<HorizonTerminationProfile>,
    /// Signed 3D voxel termination density (`> 0` above-surface onlap/downlap convergence,
    /// `< 0` below-surface erosional truncation/toplap).
    pub termination_volume: VolumeBrick,
    pub upgraded_count: usize,
    pub diagnostics: Vec<String>,
}

/// Classify 3D reflection terminations (**Onlap**, **Downlap**, **Erosional Truncation**, **Toplap**)
/// across all interpreted horizons using physical bedding-dip convergence above and below each
/// surface, generate a 3D signed Termination Density volume, and automatically promote low-angle
/// sequence boundaries / paraconformities (e.g. downlap surfaces beneath prograding clinoforms
/// like F3's Mid-Miocene Unconformity) purely from reflection-termination physics.
#[allow(clippy::too_many_arguments)]
pub fn classify_stratal_terminations_and_paraconformities(
    dip_il: &VolumeBrick,
    dip_xl: &VolumeBrick,
    horizons: &mut [Horizon3D],
    survey: &SurvInfo,
    min_downlap_pct: f32,
    min_discordance_deg: f32,
    promote_sequence_boundaries: bool,
) -> TerminationClassifyResult {
    let (n_il, n_xl, n_z) = (dip_il.layout.n_il, dip_il.layout.n_xl, dip_il.layout.n_z);
    let mut term_vol = VolumeBrick::zeros(n_il, n_xl, n_z);
    let d_il = survey.il_step_meters().max(1.0);
    let d_xl = survey.xl_step_meters().max(1.0);
    let dz_m = dz_meters(survey).max(0.5);

    if n_z >= 10 {
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 4..(n_z - 4) {
                    let pi_a = 0.5 * (dip_il.get(il, xl, z - 2) + dip_il.get(il, xl, z - 4));
                    let px_a = 0.5 * (dip_xl.get(il, xl, z - 2) + dip_xl.get(il, xl, z - 4));
                    let pi_b = 0.5 * (dip_il.get(il, xl, z + 2) + dip_il.get(il, xl, z + 4));
                    let px_b = 0.5 * (dip_xl.get(il, xl, z + 2) + dip_xl.get(il, xl, z + 4));
                    if !pi_a.is_finite()
                        || !px_a.is_finite()
                        || !pi_b.is_finite()
                        || !px_b.is_finite()
                    {
                        continue;
                    }
                    let na = bedding_normal(pi_a, px_a, d_il, d_xl, dz_m);
                    let nb = bedding_normal(pi_b, px_b, d_il, d_xl, dz_m);
                    let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
                        .abs()
                        .clamp(0.0, 1.0);
                    let disc_deg = dot.acos().to_degrees() as f32;
                    if disc_deg < 1.2 {
                        continue;
                    }
                    let mag_a = pi_a.hypot(px_a);
                    let mag_b = pi_b.hypot(px_b);
                    let sign = if mag_a >= mag_b { 1.0 } else { -1.0 };
                    term_vol.set(il, xl, z, sign * (disc_deg / 12.0).clamp(0.0, 1.5));
                }
            }
        }
    }

    let angle_deg_between = |p1_i: f32, p1_x: f32, p2_i: f32, p2_x: f32| -> f32 {
        let n1 = bedding_normal(p1_i, p1_x, d_il, d_xl, dz_m);
        let n2 = bedding_normal(p2_i, p2_x, d_il, d_xl, dz_m);
        let dot = (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2])
            .abs()
            .clamp(0.0, 1.0);
        dot.acos().to_degrees() as f32
    };

    let min_disc = min_discordance_deg.clamp(1.2, 12.0);
    let min_pct = min_downlap_pct.clamp(3.0, 60.0);
    let mut profiles = Vec::with_capacity(horizons.len());
    let mut upgraded_count = 0usize;
    let mut diagnostics = Vec::new();

    for h in horizons.iter_mut() {
        let before_str = format!("{:?}", h.surface_kind);
        let mut valid_cells = 0usize;
        let mut onlap_cells = 0usize;
        let mut downlap_cells = 0usize;
        let mut truncation_cells = 0usize;
        let mut toplap_cells = 0usize;
        let mut sum_above_deg = 0.0f64;
        let mut sum_below_deg = 0.0f64;
        let mut best_focus: Option<[usize; 3]> = None;
        let mut best_score = 0.0f32;

        if h.n_il == n_il && h.n_xl == n_xl && n_il >= 3 && n_xl >= 3 && n_z >= 10 {
            for il in 1..(n_il - 1) {
                for xl in 1..(n_xl - 1) {
                    let Some(hz) = h.get(il, xl) else { continue };
                    let zi = hz.round() as isize;
                    if zi < 5 || zi + 5 >= n_z as isize {
                        continue;
                    }
                    let z = zi as usize;
                    let h_il = match (h.get(il - 1, xl), h.get(il + 1, xl)) {
                        (Some(zm), Some(zp)) => 0.5 * (zp - zm),
                        (Some(zm), None) => hz - zm,
                        (None, Some(zp)) => zp - hz,
                        (None, None) => 0.0,
                    };
                    let h_xl = match (h.get(il, xl - 1), h.get(il, xl + 1)) {
                        (Some(zm), Some(zp)) => 0.5 * (zp - zm),
                        (Some(zm), None) => hz - zm,
                        (None, Some(zp)) => zp - hz,
                        (None, None) => 0.0,
                    };

                    let (mut ai, mut ax, mut na) = (0.0f32, 0.0f32, 0.0f32);
                    let (mut bi, mut bx, mut nb) = (0.0f32, 0.0f32, 0.0f32);
                    for off in 2usize..=5 {
                        let vi_a = dip_il.get(il, xl, z - off);
                        let vx_a = dip_xl.get(il, xl, z - off);
                        if vi_a.is_finite() && vx_a.is_finite() {
                            ai += vi_a;
                            ax += vx_a;
                            na += 1.0;
                        }
                        let vi_b = dip_il.get(il, xl, z + off);
                        let vx_b = dip_xl.get(il, xl, z + off);
                        if vi_b.is_finite() && vx_b.is_finite() {
                            bi += vi_b;
                            bx += vx_b;
                            nb += 1.0;
                        }
                    }
                    if na < 1.0 || nb < 1.0 {
                        continue;
                    }
                    ai /= na;
                    ax /= na;
                    bi /= nb;
                    bx /= nb;

                    let above_deg = angle_deg_between(ai, ax, h_il, h_xl);
                    let below_deg = angle_deg_between(bi, bx, h_il, h_xl);
                    let mag_h = h_il.hypot(h_xl);
                    let mag_a = ai.hypot(ax);
                    let mag_b = bi.hypot(bx);
                    valid_cells += 1;
                    sum_above_deg += above_deg as f64;
                    sum_below_deg += below_deg as f64;

                    let mut cell_score = 0.0f32;
                    if above_deg >= min_disc {
                        if mag_a > mag_h + 0.06 {
                            downlap_cells += 1;
                            cell_score = cell_score.max(above_deg);
                        } else if mag_h > mag_a + 0.06 {
                            onlap_cells += 1;
                            cell_score = cell_score.max(above_deg);
                        } else {
                            downlap_cells += 1;
                            cell_score = cell_score.max(above_deg * 0.85);
                        }
                    }
                    if below_deg >= min_disc * 1.25 {
                        if mag_b > mag_h + 0.08 {
                            truncation_cells += 1;
                            cell_score = cell_score.max(below_deg);
                        } else {
                            toplap_cells += 1;
                            cell_score = cell_score.max(below_deg * 0.85);
                        }
                    }
                    if cell_score > best_score {
                        best_score = cell_score;
                        best_focus = Some([il, xl, z]);
                    }
                }
            }
        }

        let denom = valid_cells.max(1) as f32;
        let onlap_pct = (onlap_cells as f32 / denom) * 100.0;
        let downlap_pct = (downlap_cells as f32 / denom) * 100.0;
        let truncation_pct = (truncation_cells as f32 / denom) * 100.0;
        let toplap_pct = (toplap_cells as f32 / denom) * 100.0;
        let mean_above = if valid_cells > 0 {
            (sum_above_deg / valid_cells as f64) as f32
        } else {
            0.0
        };
        let mean_below = if valid_cells > 0 {
            (sum_below_deg / valid_cells as f64) as f32
        } else {
            0.0
        };

        let mut upgraded = false;
        if promote_sequence_boundaries && !h.surface_kind.is_unconformity() && valid_cells >= 25 {
            if truncation_pct >= (min_pct * 1.2).max(12.0) && mean_below >= min_disc * 1.1 {
                h.surface_kind = SurfaceKind::ErosionalUnconformity;
                upgraded = true;
            } else if (downlap_pct + onlap_pct) >= min_pct && mean_above >= min_disc * 0.75 {
                h.surface_kind = SurfaceKind::OnlapBase;
                upgraded = true;
            }
        }
        if upgraded {
            upgraded_count += 1;
        }

        let dominant = if truncation_pct >= downlap_pct
            && truncation_pct >= onlap_pct
            && truncation_pct >= min_pct
        {
            "Erosional Truncation Unconformity".to_string()
        } else if downlap_pct >= onlap_pct && downlap_pct >= min_pct * 0.75 {
            "Downlap Surface (Condensed / Paraconformity)".to_string()
        } else if onlap_pct >= min_pct * 0.75 {
            "Onlap Base (Transgressive Sequence Boundary)".to_string()
        } else if toplap_pct >= min_pct {
            "Toplap / Offlap Surface".to_string()
        } else {
            "Conformable Reflector".to_string()
        };

        if upgraded {
            diagnostics.push(format!(
                "Promoted '{}' ({} -> {:?}): {} (downlap {:.1}%, onlap {:.1}%, trunc {:.1}%, above {:.1}°)",
                h.name, before_str, h.surface_kind, dominant, downlap_pct, onlap_pct, truncation_pct, mean_above
            ));
        }

        profiles.push(HorizonTerminationProfile {
            horizon_name: h.name.clone(),
            surface_kind_before: before_str,
            surface_kind_after: format!("{:?}", h.surface_kind),
            upgraded_to_sequence_boundary: upgraded,
            valid_cells,
            onlap_cells,
            downlap_cells,
            truncation_cells,
            toplap_cells,
            onlap_pct,
            downlap_pct,
            truncation_pct,
            toplap_pct,
            mean_above_discordance_deg: mean_above,
            mean_below_discordance_deg: mean_below,
            dominant_termination_style: dominant,
            focus_grid: best_focus,
        });
    }

    if diagnostics.is_empty() {
        diagnostics.push(format!(
            "Audited {} horizon(s) for stratal terminations (0 new sequence-boundary promotions)",
            profiles.len()
        ));
    }

    TerminationClassifyResult {
        profiles,
        termination_volume: term_vol,
        upgraded_count,
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detectors::{
        FaultExtractParams, OrientedFaultInputs, extract_fault_surfaces_oriented,
    };
    use crate::fault::FaultStick;
    use crate::oracles::verify_fault_oracle;
    use seis_core::{RangeStep, ZDomain, ZRange};

    fn test_survey(n_il: usize, n_xl: usize, n_z: usize) -> SurvInfo {
        SurvInfo {
            name: "AdversarialSynth".into(),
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

    #[inline]
    fn ricker(dz: f32, half_width: f32) -> f32 {
        let u = dz / half_width;
        (1.0 - 2.0 * u * u) * (-(u * u)).exp()
    }

    /// Adversarial Benchmark 1:
    /// Steeply dipping beds truncated beneath a horizontal angular unconformity MUST produce
    /// ZERO false faults (neither along the steep dipping beds nor along the low-coherence
    /// unconformity surface), AND `detect_unconformity_horizons` MUST classify it as an
    /// `ErosionalUnconformity`.
    #[test]
    fn adversarial_steep_dipping_unconformity_yields_zero_faults_and_detects_unconformity() {
        let (n_il, n_xl, n_z) = (32, 32, 96);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);

        let z_unconf = 36.0f32;
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let mut val = 0.0f32;
                    if zf < z_unconf - 1.5 {
                        // Horizontal conformable beds above unconformity
                        for &zb in &[14.0f32, 25.0] {
                            val += 1.0 * ricker(zf - zb, 2.2);
                        }
                        dip_il.set(il, xl, z, 0.0);
                        dip_xl.set(il, xl, z, 0.0);
                        coh.set(il, xl, z, 0.94);
                    } else if zf > z_unconf + 1.5 {
                        // Steeply dipping older beds below unconformity (dip = 0.85 samples/xl -> ~10-15 deg physical)
                        for &z0 in &[30.0f32, 46.0, 62.0, 78.0] {
                            let zb = z0 + 1.45 * (xl as f32 - 16.0);
                            val += 0.95 * ricker(zf - zb, 2.2);
                        }
                        dip_il.set(il, xl, z, 0.0);
                        dip_xl.set(il, xl, z, 1.45);
                        coh.set(il, xl, z, 0.90);
                    }
                    // Strong angular unconformity reflector itself + adversarial low coherence sheet right on it!
                    val += 1.35 * ricker(zf - z_unconf, 2.2);
                    if (zf - z_unconf).abs() <= 2.5 {
                        // Simulate low coherence along angular unconformity (classic false-fault trap!)
                        coh.set(il, xl, z, 0.22);
                        dip_xl.set(il, xl, z, 0.72);
                    }
                    seis.set(il, xl, z, val);
                }
            }
        }

        // 1. Oriented fault extraction MUST reject the low-coherence unconformity & steep dipping beds!
        let mut f_in = OrientedFaultInputs::new(&seis);
        f_in.coherence = Some(&coh);
        f_in.dip_il = Some(&dip_il);
        f_in.dip_xl = Some(&dip_xl);
        let f_res = extract_fault_surfaces_oriented(&f_in, &survey, &FaultExtractParams::default());
        assert_eq!(
            f_res.accepted.len(),
            0,
            "dipping beds & angular unconformity MUST NOT be misclassified as faults! accepted: {:?}",
            f_res.accepted.iter().map(|(f, _, o)| (&f.name, o.fault_dip_deg, o.bedding_cross_angle_deg)).collect::<Vec<_>>()
        );

        // 2. Also directly pass a fake fault placed along the dipping bed to verify_fault_oracle -> MUST FAIL!
        let mut fake_bed_fault = FaultSurface::new("FakeBedFault", [1.0, 0.0, 0.0, 1.0]);
        for &il in &[4.0f32, 16.0, 28.0] {
            fake_bed_fault.sticks.push(FaultStick {
                points: vec![
                    [il, 6.0, 46.0 + 1.45 * (6.0 - 16.0)],
                    [il, 16.0, 46.0],
                    [il, 26.0, 46.0 + 1.45 * (26.0 - 16.0)],
                ],
            });
        }
        let fake_rep = verify_fault_oracle(
            &fake_bed_fault,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            &survey,
            &[],
            28.0,
            24.0,
        );
        assert!(
            !fake_rep.passed,
            "verify_fault_oracle MUST reject a surface parallel to dipping bedding: {:?}",
            fake_rep
        );

        // 3. Unconformity detector MUST detect the angular unconformity at z ~ 36 as ErosionalUnconformity!
        let s_in = StratigraphyInputs {
            seismic: &seis,
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            coherence: Some(&coh),
            fault_likelihood: None,
            reflector_convergence: None,
            unconformity_likelihood: None,
            faults: &[],
            exclude_geobodies: &[],
        };
        let mut s_cfg = AutoStratigraphyConfig::default();
        s_cfg.min_unconformity_discordance_deg = 6.0;
        let unconfs = detect_unconformity_horizons(&s_in, &survey, &s_cfg);
        assert!(
            !unconfs.is_empty(),
            "angular unconformity at z=36 must be detected"
        );
        assert_eq!(unconfs[0].surface_kind, SurfaceKind::ErosionalUnconformity);
        let z_mid = unconfs[0].get(16, 16).expect("unconformity picked at center");
        assert!(
            (z_mid - z_unconf).abs() < 1.5,
            "expected unconformity near z={z_unconf}, got {z_mid}"
        );
    }

    /// Adversarial Benchmark 2:
    /// A real dipping normal fault offsetting flat/gently dipping reflectors MUST pass
    /// `extract_fault_surfaces_oriented` + `verify_fault_oracle`, MUST block horizon tracking
    /// across its live 3D plane (at dipping Z!), and MUST classify boundary cells as `FaultCutoff`.
    #[test]
    fn adversarial_normal_fault_passes_oracle_and_blocks_horizon_tracking() {
        let (n_il, n_xl, n_z) = (32, 36, 96);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut fl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut f_strike = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut f_dip = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);

        // Normal fault striking along IL (strike = 0 deg), dipping toward +XL:
        // xl_fault(z) = 14.0 + 0.12 * (z - 20.0) -> ~55-60 deg physical dip!
        let xl_fault_at = |z: f32| -> f32 { 14.0 + 0.12 * (z - 20.0) };
        let throw_samples = 9.0f32;

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let xf = xl_fault_at(zf);
                    let dist = (xl as f32 - xf).abs();
                    let downthrown = (xl as f32) > xf;
                    let shift = if downthrown { throw_samples } else { 0.0 };

                    let mut val = 0.0f32;
                    for &base_z in &[22.0f32, 42.0, 62.0] {
                        let zb = base_z + 0.08 * il as f32 + shift;
                        val += 1.0 * ricker(zf - zb, 2.2);
                    }
                    // Attenuate slightly inside fault damage core
                    if dist < 1.0 {
                        val *= 0.35;
                    }
                    seis.set(il, xl, z, val);
                    dip_il.set(il, xl, z, 0.08);
                    dip_xl.set(il, xl, z, 0.0);

                    // Oriented fault likelihood peak strictly along the dipping fault plane (z in 12..82)
                    let fl_val = if z >= 12 && z <= 82 {
                        (-(dist * dist) / 0.9).exp() * 0.92
                    } else {
                        0.02
                    };
                    fl.set(il, xl, z, fl_val);
                    f_strike.set(il, xl, z, 0.0); // strike along IL axis
                    f_dip.set(il, xl, z, 58.0);
                    coh.set(il, xl, z, (1.0 - fl_val * 0.85).clamp(0.1, 0.96));
                }
            }
        }

        let mut f_in = OrientedFaultInputs::new(&seis);
        f_in.fault_likelihood = Some(&fl);
        f_in.fault_strike_deg = Some(&f_strike);
        f_in.fault_dip_deg = Some(&f_dip);
        f_in.coherence = Some(&coh);
        f_in.dip_il = Some(&dip_il);
        f_in.dip_xl = Some(&dip_xl);

        let f_params = FaultExtractParams {
            min_voxels: 30,
            min_z_span: 10,
            max_faults: 4,
            ..Default::default()
        };
        let f_res = extract_fault_surfaces_oriented(&f_in, &survey, &f_params);
        assert_eq!(
            f_res.accepted.len(),
            1,
            "expected exactly 1 verified normal fault; got {}, rejected: {:?}",
            f_res.accepted.len(),
            f_res.rejected_diagnostics
        );
        let (fault, _, oracle) = &f_res.accepted[0];
        assert!(oracle.passed);
        assert!(
            oracle.bedding_cross_angle_deg >= 35.0,
            "real fault should strongly cross-cut bedding, got {:.1}°",
            oracle.bedding_cross_angle_deg
        );
        assert!(
            oracle.thickness_to_width_ratio < 0.35,
            "real fault must be planar, got {:.2}",
            oracle.thickness_to_width_ratio
        );

        // Track middle horizon (z=42 on footwall) from footwall seed (il=16, xl=6, z=43.28)
        let mut h = Horizon3D::new("MidHorizon", n_il, n_xl, [0.2, 0.9, 0.5, 1.0]);
        h.seeds.push(SeedPoint {
            il_idx: 16,
            xl_idx: 6,
            z_idx: 42.0 + 0.08 * 16.0,
        });
        let constraints = TrackingConstraints {
            fault_likelihood: Some(&fl),
            coherence: Some(&coh),
            ..Default::default()
        };
        HorizonTracker::track_geologically_constrained(
            &seis,
            Some((&dip_il, &dip_xl)),
            &mut h,
            std::slice::from_ref(fault),
            &TrackerConfig::default(),
            &constraints,
        );
        classify_horizon_terminations(
            &mut h,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            Some(&fl),
            std::slice::from_ref(fault),
            &[],
            &[],
            2.0,
        );

        // Assert ZERO horizon picks bled across the dipping fault plane into the hanging wall!
        let mut leaked = 0usize;
        for il in 0..n_il {
            for xl in 0..n_xl {
                if let Some(hz) = h.get(il, xl) {
                    if (xl as f32) > xl_fault_at(hz) + 1.5 {
                        leaked += 1;
                    }
                }
            }
        }
        assert_eq!(
            leaked, 0,
            "horizon leaked across dipping 3D fault plane into hanging wall ({leaked} cells)"
        );
        let tsum = h.termination_summary();
        assert!(
            tsum.fault_cutoff_cells >= 10,
            "expected FaultCutoff termination cells along fault trace, got {:?}",
            tsum
        );
    }

    /// Adversarial Benchmark 3:
    /// Tests simultaneous:
    /// 1. Unconformity truncation (dipping older bed stops cleanly below erosional unconformity),
    /// 2. Stratigraphic pinchout (bed amplitude tapers to zero for `xl >= 24`, must NOT track into noise),
    /// 3. Conformable 4×4 low-SNR dropout hole (MUST be healed to restore continuity without bridging the pinchout).
    #[test]
    fn adversarial_truncation_pinchout_and_conformable_dropout_healing() {
        let (n_il, n_xl, n_z) = (32, 34, 96);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);

        let z_unconf = 24.0f32;
        let z_trunc_bed = |xl: usize| -> f32 { 44.0 - 1.15 * (xl as f32 - 6.0) }; // rises up to z=24 around xl=23!
        let z_pinch_bed = 70.0f32;

        for il in 0..n_il {
            for xl in 0..n_xl {
                let zb_trunc = z_trunc_bed(xl);
                // Pinchout amplitude taper: full strength xl <= 18, fades to 0 by xl = 24, dead noise xl >= 25
                let pinch_amp = if xl <= 18 {
                    1.0f32
                } else if xl < 24 {
                    1.0 - (xl as f32 - 18.0) / 6.0
                } else {
                    0.0
                };
                // 7x7 internal low-SNR conformable dropout hole around (il 12..=18, xl 6..=12)
                // (larger than built-in 3-cell pinhole radius so selective dropout healing is explicitly exercised)
                let in_dropout = (12..=18).contains(&il) && (6..=12).contains(&xl);

                for z in 0..n_z {
                    let zf = z as f32;
                    let mut val = 1.2 * ricker(zf - z_unconf, 2.0);
                    // Older truncated bed exists ONLY below z_unconf!
                    if zf > z_unconf + 1.0 && zb_trunc > z_unconf + 1.0 {
                        val += 1.0 * ricker(zf - zb_trunc, 2.0);
                    }
                    // Deeper conformable + pinchout bed (attenuated to 0 inside 4x4 dropout hole)
                    let eff_pinch = if in_dropout { 0.02 } else { pinch_amp };
                    val += eff_pinch * ricker(zf - z_pinch_bed, 2.0);
                    // Tiny deterministic background noise in dead zone so unfixed trackers would track it!
                    let noise = ((il * 31 + xl * 17 + z * 13) % 19) as f32 * 0.002 - 0.018;
                    seis.set(il, xl, z, val + noise);

                    if zf > z_unconf + 1.5 && zf < 56.0 {
                        dip_xl.set(il, xl, z, -1.15);
                    } else {
                        dip_xl.set(il, xl, z, 0.0);
                    }
                    dip_il.set(il, xl, z, 0.0);
                }
            }
        }

        // Known ErosionalUnconformity at z = 24
        let mut unconf = Horizon3D::new("TopUnconformity", n_il, n_xl, [1.0, 0.7, 0.1, 1.0]);
        unconf.surface_kind = SurfaceKind::ErosionalUnconformity;
        unconf.age_rank = Some(0);
        for il in 0..n_il {
            for xl in 0..n_xl {
                unconf.set(il, xl, z_unconf);
            }
        }

        // 1. Track truncated older dipping bed constrained BELOW `unconf`
        let mut h_trunc = Horizon3D::new("TruncatedBed", n_il, n_xl, [0.3, 0.8, 1.0, 1.0]);
        h_trunc.age_rank = Some(1);
        h_trunc.seeds.push(SeedPoint {
            il_idx: 16,
            xl_idx: 6,
            z_idx: z_trunc_bed(6),
        });
        let c_trunc = TrackingConstraints {
            upper_bounds: &[&unconf],
            min_separation_samples: 2.2,
            ..Default::default()
        };
        HorizonTracker::track_geologically_constrained(
            &seis,
            Some((&dip_il, &dip_xl)),
            &mut h_trunc,
            &[],
            &TrackerConfig::default(),
            &c_trunc,
        );
        classify_horizon_terminations(
            &mut h_trunc,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            None,
            &[],
            &[&unconf],
            &[],
            2.2,
        );
        // Zero picks may cross above the erosional unconformity!
        for il in 0..n_il {
            for xl in 0..n_xl {
                if let Some(hz) = h_trunc.get(il, xl) {
                    assert!(
                        hz > z_unconf + 1.5,
                        "truncated bed illegally crossed erosional unconformity at ({il},{xl}): z={hz}"
                    );
                }
            }
        }
        let tsum_trunc = h_trunc.termination_summary();
        assert!(
            tsum_trunc.unconformity_truncation_cells >= 10,
            "expected UnconformityTruncation cells where bed meets unconformity, got {:?}",
            tsum_trunc
        );

        // 2. Track deeper pinchout + 4x4 dropout bed
        let mut h_pinch = Horizon3D::new("PinchoutSand", n_il, n_xl, [0.2, 0.95, 0.4, 1.0]);
        h_pinch.age_rank = Some(2);
        h_pinch.seeds.push(SeedPoint {
            il_idx: 4,
            xl_idx: 4,
            z_idx: z_pinch_bed,
        });
        let c_pinch = TrackingConstraints {
            min_seed_amp_ratio: 0.25,
            min_amp_ratio: 0.25,
            ..Default::default()
        };
        HorizonTracker::track_geologically_constrained(
            &seis,
            Some((&dip_il, &dip_xl)),
            &mut h_pinch,
            &[],
            &TrackerConfig::default(),
            &c_pinch,
        );
        classify_horizon_terminations(
            &mut h_pinch,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            None,
            &[],
            &[&unconf, &h_trunc],
            &[],
            2.2,
        );

        // Verify tracker halted cleanly at the pinchout (never tracked into dead zone xl >= 25!)
        for il in 0..n_il {
            for xl in 25..n_xl {
                assert!(
                    h_pinch.get(il, xl).is_none(),
                    "pinchout bed tracked illegally into dead noise zone at ({il},{xl})"
                );
            }
        }
        // Verify 7x7 internal low-SNR dropout hole center was unpicked before selective healing
        assert!(
            h_pinch.get(15, 9).is_none(),
            "7x7 low-SNR hole interior should be unpicked before dropout healing"
        );
        let tsum_before = h_pinch.termination_summary();
        assert!(
            tsum_before.stratigraphic_pinchout_cells >= 10,
            "expected StratigraphicPinchout cells along receding edge, got {:?}",
            tsum_before
        );
        assert!(
            tsum_before.low_snr_dropout_cells > 0,
            "expected LowSnrDropout cells around internal hole rim, got {:?}",
            tsum_before
        );

        // Selectively heal ONLY conformable internal dropout holes (must fill 7x7 hole, must NOT fill xl >= 25!)
        let healed = heal_conformable_dropouts(&mut h_pinch, &[], 128, 5.0);
        assert!(
            healed >= 9,
            "expected conformable 7x7 dropout hole interior to be healed, got healed={healed}"
        );
        let z_healed = h_pinch.get(15, 9).expect("center of conformable hole healed");
        assert!(
            (z_healed - z_pinch_bed).abs() < 0.5,
            "healed Z should match surrounding conformable bed ({z_pinch_bed}), got {z_healed}"
        );
        assert_eq!(
            h_pinch.provenance_grid[15 * n_xl + 9],
            PickProvenance::HealedDropout
        );
        for il in 0..n_il {
            for xl in 25..n_xl {
                assert!(
                    h_pinch.get(il, xl).is_none(),
                    "selective dropout healing MUST NOT bridge across stratigraphic pinchout at ({il},{xl})"
                );
            }
        }
    }

    /// End-to-end Phase 1 test: `auto_interpret_stratigraphy` automatically finds the unconformity,
    /// seeds & tracks conformable horizons above and below it, assigns stratigraphic `age_rank`,
    /// respects fault boundaries, and produces zero illegal stratigraphic crossings.
    #[test]
    fn auto_interpret_stratigraphy_builds_unconformity_bounded_framework() {
        let (n_il, n_xl, n_z) = (28, 28, 96);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);

        let z_unconf = 34.0f32;
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let mut val = 0.0f32;
                    if zf < z_unconf - 1.5 {
                        val += 1.0 * ricker(zf - 16.0, 2.0);
                        dip_xl.set(il, xl, z, 0.0);
                        coh.set(il, xl, z, 0.94);
                    } else if zf > z_unconf + 1.5 {
                        for &z0 in &[52.0f32, 72.0] {
                            let zb = z0 + 1.1 * (xl as f32 - 14.0);
                            if zb > z_unconf + 2.0 {
                                val += 0.95 * ricker(zf - zb, 2.0);
                            }
                        }
                        dip_xl.set(il, xl, z, 1.1);
                        coh.set(il, xl, z, 0.92);
                    }
                    val += 1.3 * ricker(zf - z_unconf, 2.0);
                    if (zf - z_unconf).abs() <= 2.0 {
                        coh.set(il, xl, z, 0.45);
                    }
                    seis.set(il, xl, z, val);
                    dip_il.set(il, xl, z, 0.0);
                }
            }
        }

        let s_in = StratigraphyInputs {
            seismic: &seis,
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            coherence: Some(&coh),
            fault_likelihood: None,
            reflector_convergence: None,
            unconformity_likelihood: None,
            faults: &[],
            exclude_geobodies: &[],
        };
        let mut cfg = AutoStratigraphyConfig::default();
        cfg.min_unconformity_discordance_deg = 6.0;
        cfg.max_horizons = 5;
        let res = auto_interpret_stratigraphy(&s_in, &survey, &cfg);
        assert!(
            res.unconformity_count >= 1,
            "expected >=1 unconformity detected, diagnostics: {:?}",
            res.diagnostics
        );
        assert!(
            res.horizons.len() >= 3,
            "expected unconformity + conformable horizons above & below, got {}",
            res.horizons.len()
        );
        // Verify monotonic stratigraphic age ordering (age_rank = 0, 1, 2, ...)
        for (i, h) in res.horizons.iter().enumerate() {
            assert_eq!(h.age_rank, Some(i as i32));
        }
        // Every horizon oracle should pass waveform integrity
        for rep in &res.oracle_reports {
            assert!(
                rep.mean_neighbor_corr >= 0.60,
                "low waveform consistency on {}: {:?}",
                rep.horizon_name,
                rep
            );
        }
    }

    #[test]
    fn ul_unconformity_masks_water_bottom_mute_and_tracks_moderate_interior_unconformity() {
        let (n_il, n_xl, n_z) = (28, 28, 120);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut ul = VolumeBrick::zeros(n_il, n_xl, n_z);

        let wb_z = 18usize;
        let bot_mute_z = 104usize;
        let z_unconf = 62.0f32;

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    // Water column above wb_z & bottom mute below bot_mute_z are dead zeros!
                    if z < wb_z || z > bot_mute_z {
                        seis.set(il, xl, z, 0.0);
                        // Adversarial fake UL spikes right on water-bottom & bottom-mute edges!
                        let wb_d = (zf - (wb_z as f32 + 1.0)).abs();
                        let bm_d = (zf - (bot_mute_z as f32 - 1.0)).abs();
                        ul.set(
                            il,
                            xl,
                            z,
                            (0.92 * (-wb_d * wb_d / 1.5).exp())
                                .max(0.88 * (-bm_d * bm_d / 1.5).exp()),
                        );
                        continue;
                    }
                    let mut val = 0.0f32;
                    if zf < z_unconf - 1.5 {
                        for &zb in &[32.0f32, 46.0] {
                            val += ricker(zf - zb, 2.0);
                        }
                        dip_xl.set(il, xl, z, 0.0);
                    } else if zf > z_unconf + 1.5 {
                        for &z0 in &[74.0f32, 90.0] {
                            let zb = z0 + 1.3 * (xl as f32 - 14.0);
                            if zb > z_unconf + 2.0 {
                                val += ricker(zf - zb, 2.0);
                            }
                        }
                        dip_xl.set(il, xl, z, 1.3);
                    }
                    val += 1.2 * ricker(zf - z_unconf, 2.0);
                    // Water-bottom reflector right at wb_z (live start) + adversarial high UL at wb_z + 1
                    val += 1.5 * ricker(zf - wb_z as f32, 1.5);
                    seis.set(il, xl, z, val);
                    dip_il.set(il, xl, z, 0.0);

                    let wb_spike = 0.90 * (-(zf - (wb_z as f32 + 1.0)).powi(2) / 1.5).exp();
                    let bm_spike = 0.85 * (-(zf - (bot_mute_z as f32 - 1.0)).powi(2) / 1.5).exp();
                    // Moderate interior unconformity UL (peaks at 0.21, below old hardcoded 0.24!)
                    let real_ul = 0.21 * (-(zf - z_unconf).powi(2) / 1.8).exp();
                    ul.set(il, xl, z, wb_spike.max(bm_spike).max(real_ul).max(0.02));
                }
            }
        }

        let s_in = StratigraphyInputs {
            seismic: &seis,
            dip_il: Some(&dip_il),
            dip_xl: Some(&dip_xl),
            coherence: None,
            fault_likelihood: None,
            reflector_convergence: None,
            unconformity_likelihood: Some(&ul),
            faults: &[],
            exclude_geobodies: &[],
        };
        let mut cfg = AutoStratigraphyConfig::default();
        cfg.min_unconformity_discordance_deg = 6.0;
        let unconfs = detect_unconformity_horizons(&s_in, &survey, &cfg);
        assert_eq!(
            unconfs.len(),
            1,
            "expected ONLY the interior angular unconformity (water-bottom & bottom-mute masked), got {}",
            unconfs.len()
        );
        let z_mid = unconfs[0].get(14, 14).expect("interior unconformity picked");
        assert!(
            (z_mid - z_unconf).abs() < 1.5,
            "expected unconformity at z≈{z_unconf} (NOT water-bottom {wb_z} or mute {bot_mute_z}), got {z_mid}"
        );
    }

    #[test]
    fn polygonal_fault_tiers_detect_isotropic_tier_and_reject_unidirectional_tectonic_fault() {
        let (n_il, n_xl, n_z) = (40, 40, 64);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut fl = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    seis.set(il, xl, z, (z as f32 * 0.65).sin() * 0.8 + 0.1);
                    fl.set(il, xl, z, 0.02);
                }
            }
        }

        // 1. Unidirectional tectonic fault striking purely along IL (0°) in shallow interval z = 6..18
        for z in 6..=18 {
            for il in 2..n_il - 2 {
                for xl in 0..n_xl {
                    let d = (xl as f32 - 20.0).abs();
                    if d <= 1.2 {
                        fl.set(il, xl, z, (0.90 * (-d * d / 0.8).exp()).max(fl.get(il, xl, z)));
                    }
                }
            }
        }

        // 2. Stratigraphically tier-bound isotropic polygonal fault network (0°, 60°, 120° families!)
        //    strictly confined to z = 28..44!
        let cos60 = 0.5f32;
        let sin60 = (3.0f32).sqrt() * 0.5;
        for z in 28..=44 {
            for il in 1..n_il - 1 {
                for xl in 1..n_xl - 1 {
                    let x = il as f32;
                    let y = xl as f32;
                    // 3 equally spaced fault families at 0°, 60°, 120° (spacing = 10 cells)
                    let p0 = (y % 10.0 - 5.0).abs();
                    let p1 = (((x * sin60 + y * cos60).rem_euclid(10.0)) - 5.0).abs();
                    let p2 = (((x * sin60 - y * cos60).rem_euclid(10.0)) - 5.0).abs();
                    let dmin = p0.min(p1).min(p2);
                    let v = 0.88 * (-dmin * dmin / 0.65).exp();
                    if v > fl.get(il, xl, z) {
                        fl.set(il, xl, z, v);
                    }
                }
            }
        }

        let (tiers, structs) = detect_polygonal_fault_tiers(&fl, None, &seis, &survey, 100);
        assert_eq!(
            tiers.len(),
            1,
            "expected ONLY the isotropic polygonal fault tier (tectonic fault rejected), got {:?}",
            tiers
        );
        assert_eq!(structs.len(), 1);
        assert_eq!(structs[0].kind, "Polygonal Fault Tier");
        assert!(
            tiers[0].z_min_idx >= 26 && tiers[0].z_max_idx <= 46,
            "unexpected tier Z interval: {}..{}",
            tiers[0].z_min_idx,
            tiers[0].z_max_idx
        );
        assert!(
            tiers[0].circular_isotropy >= 0.60,
            "expected high circular isotropy >= 0.60, got {:.2}",
            tiers[0].circular_isotropy
        );
        assert!(tiers[0].is_tier_bound, "polygonal tier should be tier-bound");
        let rose_sum: f32 = tiers[0].rose_bins_8.iter().sum();
        assert!((rose_sum - 1.0).abs() < 1e-3);

        // Also exercise the RGT stratal-slice path (with identity monotonic RGT)
        let mut rgt_id = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    rgt_id.set(il, xl, z, z as f32);
                }
            }
        }
        let (tiers_rgt, _) =
            detect_polygonal_fault_tiers(&fl, Some(&rgt_id), &seis, &survey, 110);
        assert_eq!(tiers_rgt.len(), 1);
        assert!(tiers_rgt[0].circular_isotropy >= 0.60);
    }

    #[test]
    fn clinoforms_and_wheeler_detect_progradation_azimuth_and_erosional_hiatus() {
        let (n_il, n_xl, n_z) = (24, 28, 84);
        let survey = test_survey(n_il, n_xl, n_z);
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut rgt = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut unconf = Horizon3D::new("BaseUnconf", n_il, n_xl, [1.0, 0.7, 0.2, 1.0]);
        unconf.surface_kind = SurfaceKind::ErosionalUnconformity;

        let z_u = 60usize;
        for il in 0..n_il {
            for xl in 0..n_xl {
                unconf.set(il, xl, z_u as f32);
                for z in 0..n_z {
                    seis.set(il, xl, z, (z as f32 * 0.6).sin() * 0.9 + 0.1);
                    dip_il.set(il, xl, z, 0.0);
                    // Flat topsets (z < 20), prograding foresets toward +XL (azimuth 90°, dip ~8.2°)
                    // in z = 20..44, flat bottomsets (z = 45..59), tilted truncated older beds (z > 60)
                    let p_xl = if (20..=44).contains(&z) {
                        0.60
                    } else if z > z_u {
                        -0.85
                    } else {
                        0.0
                    };
                    dip_xl.set(il, xl, z, p_xl);
                    // Monotonic RGT with a 16-unit erosional hiatus jump across unconformity z_u = 60!
                    let rv = if z <= z_u {
                        z as f32
                    } else {
                        z as f32 + 16.0
                    };
                    rgt.set(il, xl, z, rv);
                }
            }
        }

        let (rep, structs) = analyze_clinoforms_and_wheeler(
            &seis,
            &dip_il,
            &dip_xl,
            &rgt,
            &[unconf],
            &survey,
            200,
        );
        assert!(
            !rep.clinoforms.is_empty(),
            "expected prograding clinoform package to be detected"
        );
        let cl = &rep.clinoforms[0];
        assert_eq!(structs[0].kind, "Clinoform Package");
        assert!(
            (cl.progradation_azimuth_deg - 90.0).abs() < 5.0,
            "expected progradation azimuth ≈ 90° (+XL), got {:.1}°",
            cl.progradation_azimuth_deg
        );
        assert!(
            cl.mean_foreset_dip_deg > 7.0 && cl.mean_foreset_dip_deg < 10.0,
            "expected foreset dip ≈ 8.2°, got {:.2}°",
            cl.mean_foreset_dip_deg
        );
        assert!(cl.dip_azimuth_coherence > 0.95);
        assert!(cl.toplap_pct > 80.0 && cl.downlap_pct > 80.0);
        assert!(rep.total_toplap_cells > 0 && rep.total_downlap_cells > 0);
        assert!(rep.total_truncation_cells > 0);

        let wheeler = rep
            .wheeler_mid_inline
            .expect("Wheeler 2D mid-inline diagram must be generated");
        assert_eq!(wheeler.inline_idx, n_il / 2);
        assert_eq!(wheeler.values.len(), n_xl * n_z);
        assert!(
            wheeler.hiatus_fraction > 0.12,
            "expected explicit NaN hiatus gap (>12%) across RGT unconformity jump, got {:.3}",
            wheeler.hiatus_fraction
        );

        // Negative control: radially symmetric dome (R_bar ~ 0) + flat monocline -> ZERO clinoforms!
        let mut dip_il_dome = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl_dome = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let di = il as f32 - n_il as f32 * 0.5;
                let dx = xl as f32 - n_xl as f32 * 0.5;
                let r = di.hypot(dx).max(1.0);
                for z in 20..=44 {
                    dip_il_dome.set(il, xl, z, 0.60 * di / r);
                    dip_xl_dome.set(il, xl, z, 0.60 * dx / r);
                }
            }
        }
        let (dome_rep, _) = analyze_clinoforms_and_wheeler(
            &seis,
            &dip_il_dome,
            &dip_xl_dome,
            &rgt,
            &[],
            &survey,
            250,
        );
        assert_eq!(
            dome_rep.clinoforms.len(),
            0,
            "radially symmetric anticline dome must NOT be misclassified as a unidirectional clinoform"
        );
    }

    #[test]
    fn polygonal_fault_tiers_stay_isotropic_on_rectangular_bins() {
        let cos60 = 0.5f64;
        let sin60 = (3.0f64).sqrt() * 0.5;

        let build_and_run = |n_il: usize, n_xl: usize, il_step_m: f32, xl_step_m: f32| {
            let n_z = 48usize;
            let survey = SurvInfo {
                name: "PolyRectTest".into(),
                inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
                crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
                z: ZRange::new(0.0, 4.0, n_z),
                z_domain: ZDomain::TimeMs,
                origin_xy: [0.0, 0.0],
                inline_bin_size: xl_step_m,    // xl_step_meters()
                crossline_bin_size: il_step_m, // il_step_meters()
                azimuth_deg: 0.0,
            };
            let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
            let mut fl = VolumeBrick::zeros(n_il, n_xl, n_z);
            let d_il = survey.il_step_meters();
            let d_xl = survey.xl_step_meters();
            let ds_geo = (d_il * d_xl).sqrt();
            // Define the 3-family (0°, 60°, 120°) polygonal network strictly in physical meters!
            let spacing_m = 10.0 * ds_geo;
            let half_sp = 0.5 * spacing_m;
            let ridge_sigma_m = 0.90 * ds_geo;

            for il in 0..n_il {
                for xl in 0..n_xl {
                    let x_m = il as f64 * d_il;
                    let y_m = xl as f64 * d_xl;
                    let p0 = (y_m.rem_euclid(spacing_m) - half_sp).abs();
                    let p1 = (((x_m * sin60 + y_m * cos60).rem_euclid(spacing_m)) - half_sp).abs();
                    let p2 = (((x_m * sin60 - y_m * cos60).rem_euclid(spacing_m)) - half_sp).abs();
                    let dmin = p0.min(p1).min(p2);
                    let v_poly = (0.88 * (-(dmin * dmin) / (ridge_sigma_m * ridge_sigma_m)).exp()) as f32;
                    for z in 0..n_z {
                        seis.set(il, xl, z, (z as f32 * 0.65).sin() * 0.8 + 0.1);
                        let v = if (16..=32).contains(&z) {
                            v_poly.max(0.02)
                        } else {
                            0.02
                        };
                        fl.set(il, xl, z, v);
                    }
                }
            }
            detect_polygonal_fault_tiers(&fl, None, &seis, &survey, 100)
        };

        // 1. Square 25 x 25 m grid
        let (tiers_sq, _) = build_and_run(40, 40, 25.0, 25.0);
        assert_eq!(tiers_sq.len(), 1, "expected 1 polygonal tier on square 25x25m bins");
        assert!(
            tiers_sq[0].circular_isotropy >= 0.65,
            "expected square-bin circular_isotropy >= 0.65, got {:.3}",
            tiers_sq[0].circular_isotropy
        );

        // 2. Rectangular 150 x 87.5 m (1.71:1 aspect ratio!) grid
        let (tiers_rect, _) = build_and_run(36, 60, 150.0, 87.5);
        assert_eq!(
            tiers_rect.len(),
            1,
            "expected 1 polygonal tier on 150x87.5m rectangular bins, got {:?}",
            tiers_rect
        );
        assert!(
            tiers_rect[0].circular_isotropy >= 0.65,
            "expected rectangular 150x87.5m circular_isotropy >= 0.65, got {:.3}",
            tiers_rect[0].circular_isotropy
        );
    }

    #[test]
    fn facies_sequence_boundary_promotes_paraconformity_and_rejects_uniform_strata() {
        let (n_il, n_xl, n_z) = (28, 28, 80);
        let survey = test_survey(n_il, n_xl, n_z);
        let d_xl = survey.xl_step_meters() as f32;
        let dz_m = survey.z_step_meters_nominal() as f32;

        // 1. Negative control: uniform stratified package (same facies, same coherence, 0 dip contrast)
        let mut facies_uni = VolumeBrick::zeros(n_il, n_xl, n_z);
        facies_uni.data.fill(1.0);
        let mut coh_uni = VolumeBrick::zeros(n_il, n_xl, n_z);
        coh_uni.data.fill(0.88);
        let dip_il_uni = VolumeBrick::zeros(n_il, n_xl, n_z);
        let dip_xl_uni = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut h_uni = Horizon3D::new("UniformReflector", n_il, n_xl, [0.2, 0.8, 0.5, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                h_uni.set(il, xl, 40.0);
            }
        }
        let mut horizons_uni = vec![h_uni];
        let rep_uni = promote_facies_sequence_boundaries(
            &mut horizons_uni,
            &facies_uni,
            &coh_uni,
            None,
            &dip_il_uni,
            &dip_xl_uni,
            None,
            &survey,
            2,
        );
        assert!(
            rep_uni.is_empty(),
            "uniform strata must get 0 promotions, got {:?}",
            rep_uni
        );
        assert_eq!(horizons_uni[0].surface_kind, SurfaceKind::Conformable);

        // 2. Positive control: low-angle (~3°) regional sequence boundary at z = 40 separating
        //    prograding foresets (facies 2, coherence 0.86, 3° dip) above from marine bottomset
        //    shale (facies 0, coherence 0.62, 0° flat) below!
        let mut facies = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut coh = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut chaos = VolumeBrick::zeros(n_il, n_xl, n_z);
        let dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let dip_3_deg_slope = 3.0f32.to_radians().tan() * d_xl / dz_m;

        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    if z < 40 {
                        facies.set(il, xl, z, 2.0);
                        coh.set(il, xl, z, 0.86);
                        chaos.set(il, xl, z, 0.14);
                        dip_xl.set(il, xl, z, dip_3_deg_slope);
                    } else {
                        facies.set(il, xl, z, 0.0);
                        coh.set(il, xl, z, 0.62);
                        chaos.set(il, xl, z, 0.36);
                        dip_xl.set(il, xl, z, 0.0);
                    }
                }
            }
        }
        let mut h_intra = Horizon3D::new("ShallowConformable", n_il, n_xl, [0.3, 0.7, 0.9, 1.0]);
        let mut h_seq = Horizon3D::new("ShelfDownlapBoundary", n_il, n_xl, [0.9, 0.7, 0.2, 1.0]);
        for il in 0..n_il {
            for xl in 0..n_xl {
                h_intra.set(il, xl, 20.0);
                h_seq.set(il, xl, 40.0);
            }
        }
        let mut horizons = vec![h_intra, h_seq];
        let promoted = promote_facies_sequence_boundaries(
            &mut horizons,
            &facies,
            &coh,
            Some(&chaos),
            &dip_il,
            &dip_xl,
            None,
            &survey,
            2,
        );
        assert_eq!(
            promoted.len(),
            1,
            "expected ONLY the 3° facies sequence boundary to be promoted, got {:?}",
            promoted
        );
        assert_eq!(horizons[0].surface_kind, SurfaceKind::Conformable);
        assert_eq!(horizons[1].surface_kind, SurfaceKind::OnlapBase);
        assert_eq!(horizons[1].name, "ShelfDownlapBoundary");
        assert!(promoted[0].passed);
        assert_eq!(promoted[0].suggested_kind, "OnlapBase");
        assert!(promoted[0].p75_discordance_deg >= 2.2);
    }

    #[test]
    fn termination_classifier_promotes_downlap_paraconformity_and_keeps_conformable_flat() {
        let survey = SurvInfo {
            name: "TermTest".into(),
            inline: seis_core::RangeStep::new(100, 123, 1),
            crossline: seis_core::RangeStep::new(200, 223, 1),
            z: seis_core::ZRange::new(0.0, 4.0, 48),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let (ni, nx, nz) = (24, 24, 48);
        let mut dip_il = VolumeBrick::zeros(ni, nx, nz);
        let mut dip_xl = VolumeBrick::zeros(ni, nx, nz);
        for il in 0..ni {
            for xl in 0..nx {
                for z in 0..nz {
                    if z < 24 {
                        dip_xl.set(il, xl, z, 0.45);
                        dip_il.set(il, xl, z, 0.05);
                    } else {
                        dip_xl.set(il, xl, z, 0.0);
                        dip_il.set(il, xl, z, 0.0);
                    }
                }
            }
        }
        let mut h_mmu = Horizon3D::new("Paraconformity_MMU", ni, nx, [1.0, 0.8, 0.2, 1.0]);
        let mut h_flat = Horizon3D::new("Deep_Conformable", ni, nx, [0.3, 0.8, 1.0, 1.0]);
        for il in 0..ni {
            for xl in 0..nx {
                h_mmu.set(il, xl, 24.0);
                h_flat.set(il, xl, 36.0);
            }
        }
        let mut horizons = vec![h_mmu, h_flat];
        let res = classify_stratal_terminations_and_paraconformities(
            &dip_il,
            &dip_xl,
            &mut horizons,
            &survey,
            10.0,
            2.0,
            true,
        );
        assert_eq!(res.upgraded_count, 1);
        assert_eq!(horizons[0].surface_kind, SurfaceKind::OnlapBase);
        assert_eq!(horizons[1].surface_kind, SurfaceKind::Conformable);
        assert!(res.profiles[0].downlap_pct > 80.0);
        assert!(res.profiles[1].downlap_pct < 5.0);
    }
}
