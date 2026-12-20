//! Unconformity-first stratigraphic interpretation, horizon termination classification,
//! and selective conformable-only dropout healing.
//!
//! Ensures interpreted horizons stay continuous across conformable intervals and break ONLY
//! at classified geological terminations (`FaultCutoff`, `UnconformityTruncation`,
//! `OnlapDownlap`, `StratigraphicPinchout`, `BodyContact`, `SurveyEdge`, `LowSnrDropout`).

use std::collections::VecDeque;

use seis_core::{SurvInfo, VolumeBrick, ZDomain};
use serde::{Deserialize, Serialize};

use crate::fault::{DynamicFaultBarrier3D, FaultSurface};
use crate::geobody::Geobody3D;
use crate::horizon::{
    GeobodyOccupancyGrid, Horizon3D, HorizonTracker, PickProvenance, SeedPoint, SurfaceKind,
    TerminationKind, TrackEvent, TrackerConfig, TrackingConstraints, make_surface_biharmonic,
};
use crate::oracles::{HorizonOracleReport, verify_horizon_oracle};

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
    match survey.z_domain {
        ZDomain::DepthMeters => survey.z.step as f64,
        ZDomain::DepthFeet => survey.z.step as f64 * 0.3048,
        ZDomain::TimeMs => survey.z.step as f64,
    }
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

/// Detect angular unconformity surfaces (`ErosionalUnconformity` / `OnlapBase`) using vertical
/// bedding dip discordance + optional `ReflectorConvergence` + laterally persistent reflector peaks.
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
    let (Some(dil), Some(dxl)) = (inputs.dip_il, inputs.dip_xl) else {
        return Vec::new();
    };

    let d_il = (survey.inline_bin_size as f64).max(1.0);
    let d_xl = (survey.crossline_bin_size as f64).max(1.0);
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
        if cov_pct < cfg.min_coverage_pct.max(15.0) {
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
        if med_disc < cfg.min_unconformity_discordance_deg {
            continue;
        }
        let med_a = above_dips[above_dips.len() / 2];
        let med_b = below_dips[below_dips.len() / 2];
        let med_z = z_vals[z_vals.len() / 2];
        h.surface_kind = if med_b > med_a + 0.05 {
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
}
