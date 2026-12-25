use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use seis_core::{SurvInfo, TrcKeyZSampling, VolumeBrick};
use seis_io::{BrickedVolume, BrickedVolumeWriter, VolumeStore};
use serde::{Deserialize, Serialize};

use crate::horizon::Horizon3D;
use crate::horizon_ops::HorizonAttributeMap;
use crate::well::WellBore;

/// Explicit Time–Depth calibration table (`MD / TVDSS` <-> `TWT ms`) for a wellbore.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeDepthTable {
    pub depth_m: Vec<f32>,
    pub twt_ms: Vec<f32>,
}

impl TimeDepthTable {
    /// Constant-velocity linear Time–Depth relation (`v_mps` in m/s).
    pub fn constant_velocity(z_start_m: f32, z_end_m: f32, v_mps: f32) -> Self {
        let v = v_mps.max(500.0);
        Self {
            depth_m: vec![z_start_m, z_end_m],
            twt_ms: vec![(2.0 * z_start_m / v) * 1000.0, (2.0 * z_end_m / v) * 1000.0],
        }
    }

    pub fn depth_to_twt_ms(&self, depth_m: f32) -> f32 {
        interp_monotonic(&self.depth_m, &self.twt_ms, depth_m)
    }

    pub fn twt_ms_to_depth_m(&self, twt_ms: f32) -> f32 {
        interp_monotonic(&self.twt_ms, &self.depth_m, twt_ms)
    }
}

fn interp_monotonic(xs: &[f32], ys: &[f32], x: f32) -> f32 {
    if xs.is_empty() || ys.is_empty() {
        return x;
    }
    if xs.len() == 1 {
        return ys[0];
    }
    if x <= xs[0] {
        let slope = (ys[1] - ys[0]) / (xs[1] - xs[0]).max(1e-6);
        return ys[0] + slope * (x - xs[0]);
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        let slope = (ys[last] - ys[last - 1]) / (xs[last] - xs[last - 1]).max(1e-6);
        return ys[last] + slope * (x - xs[last]);
    }
    for i in 0..last {
        if x >= xs[i] && x <= xs[i + 1] {
            let f = (x - xs[i]) / (xs[i + 1] - xs[i]).max(1e-6);
            return ys[i] * (1.0 - f) + ys[i + 1] * f;
        }
    }
    ys[last]
}

/// Well-marker mistie reported by the Horizon Integrity Oracle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellMarkerMistie {
    pub well_name: String,
    pub marker_name: String,
    pub horizon_z: f32,
    pub marker_z: f32,
    pub mistie_z: f32,
}

/// Quantitative Horizon Integrity Oracle report (geoscience "unit test" for interpreted surfaces).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonOracleReport {
    pub horizon_name: String,
    #[serde(default)]
    pub surface_kind: crate::horizon::SurfaceKind,
    pub pick_count: usize,
    pub coverage_pct: f32,
    pub mean_neighbor_corr: f32,
    pub p10_neighbor_corr: f32,
    pub p95_step_dz_samples: f32,
    pub stratigraphic_crossings: Vec<(String, usize)>,
    pub well_misties: Vec<WellMarkerMistie>,
    #[serde(default)]
    pub termination_summary: crate::horizon::TerminationSummary,
    pub quality_score: f32,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

/// Quantitative Well-to-Seismic Tie Oracle report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellTieReport {
    pub well_name: String,
    pub wavelet_hz: f32,
    pub zero_lag_corr: f32,
    pub best_corr: f32,
    pub best_lag_samples: isize,
    pub best_lag_z_units: f32,
    pub polarity_reversed: bool,
    pub samples_used: usize,
    pub synthetic_trace: Vec<f32>,
    pub seismic_trace: Vec<f32>,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

/// Quantitative RGT / 3D Flattening Oracle report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RgtOracleReport {
    pub monotonicity_violation_pct: f32,
    pub horizon_flatness_std_z: Vec<(String, f32)>,
    pub quality_score: f32,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

#[inline]
fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n < 3 {
        return 0.0;
    }
    let mut mean_a = 0.0f64;
    let mut mean_b = 0.0f64;
    for i in 0..n {
        mean_a += a[i] as f64;
        mean_b += b[i] as f64;
    }
    mean_a /= n as f64;
    mean_b /= n as f64;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for i in 0..n {
        let xa = a[i] as f64 - mean_a;
        let xb = b[i] as f64 - mean_b;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Run the **Horizon Integrity Oracle**: checks spatial coverage, neighbor waveform consistency
/// (cycle-skip detection), local roughness, stratigraphic crossings, and well-marker misties.
pub fn verify_horizon_oracle(
    horizon: &Horizon3D,
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    wells: &[WellBore],
    other_horizons: &[Horizon3D],
) -> HorizonOracleReport {
    let n_il = horizon.n_il.min(seismic.layout.n_il);
    let n_xl = horizon.n_xl.min(seismic.layout.n_xl);
    let n_z = seismic.layout.n_z;
    let total_cells = (n_il * n_xl).max(1);
    let pick_count = horizon.pick_count();
    let coverage_pct = (pick_count as f32 / total_cells as f32) * 100.0;

    let hw = 5usize;
    let mut corrs: Vec<f32> = Vec::new();
    let mut dzs: Vec<f32> = Vec::new();
    let mut wa = vec![0.0f32; 2 * hw + 1];
    let mut wb = vec![0.0f32; 2 * hw + 1];

    // Subsample densely if grid is large so oracle runs in < 5ms
    let stride = ((n_il * n_xl) / 4096).max(1).isqrt().max(1);
    for il in (0..n_il).step_by(stride) {
        for xl in (0..n_xl).step_by(stride) {
            let Some(z0) = horizon.get(il, xl) else {
                continue;
            };
            let zc0 = z0.round().clamp(0.0, (n_z - 1) as f32) as usize;
            let t0 = seismic.trace(il, xl);
            for (ni, nx) in [(il + 1, xl), (il, xl + 1)] {
                if ni >= n_il || nx >= n_xl {
                    continue;
                }
                let Some(z1) = horizon.get(ni, nx) else {
                    continue;
                };
                dzs.push((z1 - z0).abs());
                let zc1 = z1.round().clamp(0.0, (n_z - 1) as f32) as usize;
                let t1 = seismic.trace(ni, nx);
                for k in 0..(2 * hw + 1) {
                    let off = k as isize - hw as isize;
                    let i0 = (zc0 as isize + off).clamp(0, (n_z - 1) as isize) as usize;
                    let i1 = (zc1 as isize + off).clamp(0, (n_z - 1) as isize) as usize;
                    wa[k] = t0[i0];
                    wb[k] = t1[i1];
                }
                corrs.push(pearson_corr(&wa, &wb));
            }
        }
    }

    let (mean_corr, p10_corr) = if corrs.is_empty() {
        (0.0, 0.0)
    } else {
        let mean = corrs.iter().sum::<f32>() / corrs.len() as f32;
        corrs.sort_by(|a, b| a.total_cmp(b));
        let p10 = corrs[(corrs.len() as f32 * 0.10) as usize];
        (mean, p10)
    };

    let p95_dz = if dzs.is_empty() {
        0.0
    } else {
        dzs.sort_by(|a, b| a.total_cmp(b));
        dzs[((dzs.len() - 1) as f32 * 0.95) as usize]
    };

    // Stratigraphic crossing checks against other horizons:
    // Prefer explicit `age_rank`; else determine ordering ONLY across overlapping traces (fixes
    // false positives on dipping horizons spanning overlapping global Z ranges).
    let mut stratigraphic_crossings = Vec::new();
    for other in other_horizons {
        if other.name == horizon.name || other.pick_count() == 0 {
            continue;
        }
        let mut overlap_diffs: Vec<f32> = Vec::new();
        for il in 0..n_il.min(other.n_il) {
            for xl in 0..n_xl.min(other.n_xl) {
                if let (Some(za), Some(zb)) = (horizon.get(il, xl), other.get(il, xl)) {
                    overlap_diffs.push(za - zb);
                }
            }
        }
        if overlap_diffs.is_empty() {
            continue;
        }
        let expect_above = match (horizon.age_rank, other.age_rank) {
            (Some(a), Some(b)) if a != b => a < b,
            _ => {
                overlap_diffs.sort_by(|a, b| a.total_cmp(b));
                overlap_diffs[overlap_diffs.len() / 2] < 0.0
            }
        };
        // Small 0.5-sample sub-sample snap tolerance prevents false positives at exact pinchout/onlap contacts
        let tol = if horizon.surface_kind.is_unconformity() || other.surface_kind.is_unconformity() {
            0.5
        } else {
            0.25
        };
        let mut cross = 0usize;
        for il in 0..n_il.min(other.n_il) {
            for xl in 0..n_xl.min(other.n_xl) {
                if let (Some(za), Some(zb)) = (horizon.get(il, xl), other.get(il, xl))
                    && ((expect_above && za > zb + tol) || (!expect_above && za < zb - tol))
                {
                    cross += 1;
                }
            }
        }
        if cross > 0 {
            stratigraphic_crossings.push((other.name.clone(), cross));
        }
    }

    // Deviated well-trajectory marker misties: interpolate wellbore (il, xl) at each marker Z!
    let mut well_misties = Vec::new();
    for w in wells {
        if w.trajectory.is_empty() {
            continue;
        }
        let mut best_mistie: Option<WellMarkerMistie> = None;
        for m in &w.markers {
            let m_z_idx = (m.z_value - survey.z.start) / survey.z.step.max(1e-5);
            // Interpolate deviated well trajectory (il, xl) at `m_z_idx`
            let (il_f, xl_f) = interpolate_well_xy_at_z(&w.trajectory, m_z_idx);
            let il = il_f.round().clamp(0.0, (n_il - 1) as f32) as usize;
            let xl = xl_f.round().clamp(0.0, (n_xl - 1) as f32) as usize;
            let Some(hz_idx) = horizon.get(il, xl) else {
                continue;
            };
            let hz_val = survey.z.start + hz_idx * survey.z.step;
            let cand = WellMarkerMistie {
                well_name: w.name.clone(),
                marker_name: m.name.clone(),
                horizon_z: hz_val,
                marker_z: m.z_value,
                mistie_z: hz_val - m.z_value,
            };
            if best_mistie
                .as_ref()
                .is_none_or(|b| cand.mistie_z.abs() < b.mistie_z.abs())
            {
                best_mistie = Some(cand);
            }
        }
        if let Some(bm) = best_mistie {
            well_misties.push(bm);
        }
    }

    let termination_summary = horizon.termination_summary();
    let mut diagnostics = Vec::new();
    let mut score = 0.0f32;
    score += (coverage_pct / 100.0).clamp(0.0, 1.0) * 0.25;
    score += mean_corr.clamp(0.0, 1.0) * 0.45;
    score += (1.0 - (p95_dz / 6.0).clamp(0.0, 1.0)) * 0.20;
    let total_cross: usize = stratigraphic_crossings.iter().map(|(_, c)| *c).sum();
    if total_cross == 0 {
        score += 0.10;
    } else {
        diagnostics.push(format!(
            "Stratigraphic crossing detected ({total_cross} traces cross another horizon)"
        ));
    }
    if mean_corr < 0.65 {
        diagnostics.push(format!(
            "Low waveform consistency (mean r={mean_corr:.2}); possible cycle-skip"
        ));
    }
    if p95_dz > 3.5 {
        diagnostics.push(format!(
            "High surface roughness (p95 |dz|={p95_dz:.1} samples)"
        ));
    }
    if diagnostics.is_empty() {
        diagnostics.push("Horizon passes waveform, smoothness, and stratigraphic checks".into());
    }

    let passed = pick_count > 0 && mean_corr >= 0.55 && total_cross == 0;
    HorizonOracleReport {
        horizon_name: horizon.name.clone(),
        surface_kind: horizon.surface_kind,
        pick_count,
        coverage_pct,
        mean_neighbor_corr: mean_corr,
        p10_neighbor_corr: p10_corr,
        p95_step_dz_samples: p95_dz,
        stratigraphic_crossings,
        well_misties,
        termination_summary,
        quality_score: score.clamp(0.0, 1.0),
        passed,
        diagnostics,
    }
}

/// Linearly interpolate deviated wellbore `(il, xl)` coordinates at a target Z sample index.
fn interpolate_well_xy_at_z(trajectory: &[[f32; 3]], z_idx: f32) -> (f32, f32) {
    if trajectory.len() == 1 {
        return (trajectory[0][0], trajectory[0][1]);
    }
    for w in trajectory.windows(2) {
        let z0 = w[0][2];
        let z1 = w[1][2];
        let lo = z0.min(z1);
        let hi = z0.max(z1);
        if z_idx >= lo && z_idx <= hi {
            let dz = (z1 - z0).abs();
            let t = if dz > 1e-5 { (z_idx - z0) / (z1 - z0) } else { 0.0 };
            let t = t.clamp(0.0, 1.0);
            return (
                w[0][0] + (w[1][0] - w[0][0]) * t,
                w[0][1] + (w[1][1] - w[0][1]) * t,
            );
        }
    }
    // Outside trajectory span: clamp to nearest endpoint
    let first = trajectory.first().unwrap();
    let last = trajectory.last().unwrap();
    if (z_idx - first[2]).abs() <= (z_idx - last[2]).abs() {
        (first[0], first[1])
    } else {
        (last[0], last[1])
    }
}

/// Run the **Quantitative Well-to-Seismic Tie Oracle**:
/// computes Acoustic Impedance (`Vp * RHOB`) -> Reflectivity -> Ricker Synthetic Seismogram,
/// extracts real seismic along the wellbore, and scans lag shifts for optimal tie correlation.
pub fn compute_well_tie_oracle(
    well: &WellBore,
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    wavelet_hz: f32,
) -> WellTieReport {
    let n_z = survey.n_z();
    if well.trajectory.is_empty() || well.z_values.is_empty() || n_z < 8 {
        return WellTieReport {
            well_name: well.name.clone(),
            wavelet_hz,
            zero_lag_corr: 0.0,
            best_corr: 0.0,
            best_lag_samples: 0,
            best_lag_z_units: 0.0,
            polarity_reversed: false,
            samples_used: 0,
            synthetic_trace: Vec::new(),
            seismic_trace: Vec::new(),
            passed: false,
            diagnostics: vec!["Insufficient well trajectory or log samples".into()],
        };
    }

    // Locate sonic/velocity and density curves (or fall back gracefully to GR/first curve)
    let find_curve = |keys: &[&str]| -> Option<&[f32]> {
        well.logs
            .iter()
            .find(|c| {
                let u = c.name.to_ascii_uppercase();
                keys.iter().any(|k| u.contains(k))
            })
            .map(|c| c.values.as_slice())
    };
    let dt_curve = find_curve(&["DT", "SONIC", "AC", "SLOW"]);
    let vp_curve = find_curve(&["VP", "VEL"]);
    let rhob_curve = find_curve(&["RHOB", "RHO", "DEN"]);
    let fallback = well.logs.first().map(|c| c.values.as_slice());

    // Resample AI and real seismic onto survey Z grid where the well overlaps
    let mut ai = vec![f32::NAN; n_z];
    let mut seis = vec![0.0f32; n_z];
    let mut valid_range: Option<(usize, usize)> = None;

    let max_il_f = seismic.layout.n_il.saturating_sub(1) as f32;
    let max_xl_f = seismic.layout.n_xl.saturating_sub(1) as f32;

    for z_idx in 0..n_z {
        let z_val = survey.z.value_at(z_idx);

        // Find nearest log/trajectory sample in well.z_values via binary search
        let pp = well.z_values.partition_point(|&zv| zv < z_val);
        let pos = if pp == 0 {
            0
        } else if pp >= well.z_values.len() {
            well.z_values.len() - 1
        } else if (z_val - well.z_values[pp - 1]).abs() <= (well.z_values[pp] - z_val).abs() {
            pp - 1
        } else {
            pp
        };

        // Interpolate (il, xl) along the actual wellbore trajectory rather than a straight top->bot chord!
        let (il_f, xl_f) = if well.trajectory.len() == well.z_values.len() && well.trajectory.len() >= 2
        {
            if pp == 0 {
                (well.trajectory[0][0], well.trajectory[0][1])
            } else if pp >= well.trajectory.len() {
                let last = well.trajectory[well.trajectory.len() - 1];
                (last[0], last[1])
            } else {
                let z0 = well.z_values[pp - 1];
                let z1 = well.z_values[pp];
                let frac = ((z_val - z0) / (z1 - z0).abs().max(1e-6)).clamp(0.0, 1.0);
                let p0 = well.trajectory[pp - 1];
                let p1 = well.trajectory[pp];
                (
                    p0[0] + frac * (p1[0] - p0[0]),
                    p0[1] + frac * (p1[1] - p0[1]),
                )
            }
        } else {
            let t_idx = pos.min(well.trajectory.len() - 1);
            (well.trajectory[t_idx][0], well.trajectory[t_idx][1])
        };
        let il = il_f.round().clamp(0.0, max_il_f) as usize;
        let xl = xl_f.round().clamp(0.0, max_xl_f) as usize;
        seis[z_idx] = seismic.get(il, xl, z_idx);

        if (well.z_values[pos] - z_val).abs() <= survey.z.step * 2.5 {
            let vp = if let Some(vp_c) = vp_curve {
                vp_c.get(pos).copied().filter(|v| v.is_finite() && *v > 100.0)
            } else if let Some(dt_c) = dt_curve {
                dt_c.get(pos)
                    .copied()
                    .filter(|v| v.is_finite() && *v > 20.0)
                    .map(|dt| 304_800.0 / dt) // us/ft -> m/s
            } else {
                None
            };
            let rho = rhob_curve
                .and_then(|r| r.get(pos).copied())
                .filter(|v| v.is_finite() && *v > 0.5);

            let ai_val = match (vp, rho) {
                (Some(v), Some(r)) => Some(v * r),
                (Some(v), None) => Some(v * 2.25),
                (None, Some(r)) => Some(2500.0 * r),
                (None, None) => fallback
                    .and_then(|f| f.get(pos).copied())
                    .filter(|v| v.is_finite())
                    .map(|v| 5000.0 + v * 20.0),
            };
            if let Some(aiv) = ai_val {
                ai[z_idx] = aiv;
                valid_range = Some(match valid_range {
                    None => (z_idx, z_idx),
                    Some((lo, hi)) => (lo.min(z_idx), hi.max(z_idx)),
                });
            }
        }
    }

    let Some((z_lo, z_hi)) = valid_range else {
        return WellTieReport {
            well_name: well.name.clone(),
            wavelet_hz,
            zero_lag_corr: 0.0,
            best_corr: 0.0,
            best_lag_samples: 0,
            best_lag_z_units: 0.0,
            polarity_reversed: false,
            samples_used: 0,
            synthetic_trace: Vec::new(),
            seismic_trace: Vec::new(),
            passed: false,
            diagnostics: vec!["Well logs do not overlap survey Z range".into()],
        };
    };

    // Fill minor internal gaps in AI linearly
    let mut last_valid = ai[z_lo];
    for v in &mut ai[z_lo..=z_hi] {
        if v.is_finite() {
            last_valid = *v;
        } else {
            *v = last_valid;
        }
    }

    // Reflection coefficients
    let mut rc = vec![0.0f32; n_z];
    for z in (z_lo + 1)..=z_hi {
        let a0 = ai[z - 1];
        let a1 = ai[z];
        let denom = a0 + a1;
        if denom.abs() > 1e-6 {
            rc[z] = (a1 - a0) / denom;
        }
    }

    // Zero-phase Ricker wavelet using the survey's actual temporal sample interval `dt_s`
    let dt_s = match survey.z_domain {
        seis_core::ZDomain::TimeMs => (survey.z.step * 0.001).clamp(1e-4, 0.05),
        _ => 0.004,
    };
    let nyquist = 0.5 / dt_s;
    let f0 = wavelet_hz.clamp(5.0, (nyquist * 0.92).max(10.0));
    let hw = ((2.0 / (f0 * dt_s)).ceil() as isize).clamp(12, 64);
    let mut wavelet = Vec::with_capacity((2 * hw + 1) as usize);
    for k in -hw..=hw {
        let t = k as f32 * dt_s;
        let u = std::f32::consts::PI * f0 * t;
        let u2 = u * u;
        wavelet.push((1.0 - 2.0 * u2) * (-u2).exp());
    }

    // Convolve RC with Ricker wavelet
    let mut synth = vec![0.0f32; n_z];
    for z in z_lo..=z_hi {
        let mut acc = 0.0f32;
        for (wi, &w) in wavelet.iter().enumerate() {
            let k = wi as isize - hw;
            let src = z as isize - k;
            if src >= z_lo as isize && src <= z_hi as isize {
                acc += rc[src as usize] * w;
            }
        }
        synth[z] = acc;
    }

    // Evaluate zero-lag and optimal lag correlation over [-10, +10] samples
    let max_lag = 10isize;
    let eval_lag = |lag: isize| -> f32 {
        let mut a_buf = Vec::new();
        let mut b_buf = Vec::new();
        for z in z_lo..=z_hi {
            let sz = z as isize + lag;
            if sz >= z_lo as isize && sz <= z_hi as isize {
                a_buf.push(synth[z]);
                b_buf.push(seis[sz as usize]);
            }
        }
        pearson_corr(&a_buf, &b_buf)
    };

    let zero_lag_corr = eval_lag(0);
    let mut best_abs_corr = zero_lag_corr.abs();
    let mut best_signed_corr = zero_lag_corr;
    let mut best_lag = 0isize;

    for lag in -max_lag..=max_lag {
        let r = eval_lag(lag);
        if r.abs() > best_abs_corr {
            best_abs_corr = r.abs();
            best_signed_corr = r;
            best_lag = lag;
        }
    }

    let polarity_reversed = best_signed_corr < 0.0;
    let best_lag_z = best_lag as f32 * survey.z.step;
    let samples_used = z_hi - z_lo + 1;
    let mut diagnostics = Vec::new();
    if best_abs_corr < 0.30 {
        diagnostics.push(format!(
            "Weak synthetic-to-seismic tie (|r|={best_abs_corr:.2}); verify T-D curve or wavelet phase"
        ));
    } else {
        diagnostics.push(format!(
            "Tie |r|={best_abs_corr:.2} at lag {best_lag:+} samp ({best_lag_z:+.1} {})",
            survey.z_domain.unit_label()
        ));
    }
    if polarity_reversed {
        diagnostics.push("Inverted polarity gives stronger correlation (consider 180° phase flip)".into());
    }

    WellTieReport {
        well_name: well.name.clone(),
        wavelet_hz: f0,
        zero_lag_corr,
        best_corr: best_abs_corr,
        best_lag_samples: best_lag,
        best_lag_z_units: best_lag_z,
        polarity_reversed,
        samples_used,
        synthetic_trace: synth,
        seismic_trace: seis,
        passed: best_abs_corr >= 0.30,
        diagnostics,
    }
}

fn finalize_rgt_oracle_report(
    total_steps: usize,
    violations: usize,
    horizon_flatness_std_z: Vec<(String, f32)>,
    survey: &SurvInfo,
) -> RgtOracleReport {
    let violation_pct = (violations as f32 / total_steps.max(1) as f32) * 100.0;
    let z_span = (survey.z.stop() - survey.z.start).abs().max(1.0);
    let mean_flat_ratio = if horizon_flatness_std_z.is_empty() {
        0.0
    } else {
        horizon_flatness_std_z
            .iter()
            .map(|(_, s)| *s / z_span)
            .sum::<f32>()
            / horizon_flatness_std_z.len() as f32
    };
    let quality_score = ((1.0 - violation_pct / 20.0).clamp(0.0, 1.0) * 0.6
        + (1.0 - mean_flat_ratio * 10.0).clamp(0.0, 1.0) * 0.4)
        .clamp(0.0, 1.0);

    let mut diagnostics = Vec::new();
    if violation_pct > 2.0 {
        diagnostics.push(format!(
            "RGT has {violation_pct:.1}% non-monotonic inversions (dRGT/dz <= 0)"
        ));
    } else {
        diagnostics.push(format!(
            "RGT monotonicity OK ({violation_pct:.2}% inversions)"
        ));
    }
    RgtOracleReport {
        monotonicity_violation_pct: violation_pct,
        horizon_flatness_std_z,
        quality_score,
        passed: violation_pct <= 5.0,
        diagnostics,
    }
}

/// Run the **RGT / Flattening Verification Oracle**:
/// verifies vertical monotonicity (`dRGT/dz > 0`) and measures residual non-flatness of horizons in RGT space.
pub fn verify_rgt_oracle(
    rgt: &VolumeBrick,
    horizons: &[Horizon3D],
    survey: &SurvInfo,
) -> RgtOracleReport {
    let n_il = rgt.layout.n_il;
    let n_xl = rgt.layout.n_xl;
    let n_z = rgt.layout.n_z;

    let mut total_steps = 0usize;
    let mut violations = 0usize;
    for il in 0..n_il {
        for xl in 0..n_xl {
            let trc = rgt.trace(il, xl);
            for z in 0..n_z.saturating_sub(1) {
                total_steps += 1;
                if trc[z + 1] <= trc[z] {
                    violations += 1;
                }
            }
        }
    }

    let mut horizon_flatness_std_z = Vec::new();
    for h in horizons {
        if h.pick_count() < 10 {
            continue;
        }
        let mut rgt_vals = Vec::new();
        for il in 0..h.n_il.min(n_il) {
            for xl in 0..h.n_xl.min(n_xl) {
                if let Some(zf) = h.get(il, xl) {
                    let z0 = zf.floor().clamp(0.0, (n_z - 1) as f32) as usize;
                    let z1 = (z0 + 1).min(n_z - 1);
                    let f = zf - z0 as f32;
                    let trc = rgt.trace(il, xl);
                    rgt_vals.push(trc[z0] * (1.0 - f) + trc[z1] * f);
                }
            }
        }
        if rgt_vals.len() >= 2 {
            let mean = rgt_vals.iter().sum::<f32>() / rgt_vals.len() as f32;
            let var = rgt_vals
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / rgt_vals.len() as f32;
            horizon_flatness_std_z.push((h.name.clone(), var.sqrt()));
        }
    }

    finalize_rgt_oracle_report(total_steps, violations, horizon_flatness_std_z, survey)
}

/// Out-of-core brick-column streaming RGT Verification Oracle for multi-GB volumes.
///
/// Reads `64×64×n_z` trace slabs instead of allocating the full RGT volume in RAM, supports
/// cooperative cancellation, and reports `0..=100%` progress.
pub fn verify_rgt_oracle_store(
    rgt_store: &dyn VolumeStore,
    horizons: &[Horizon3D],
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<RgtOracleReport, String> {
    let survey = rgt_store.survey().clone();
    let n_il = survey.n_il();
    let n_xl = survey.n_xl();
    let n_z = survey.n_z();
    let col_dim = 64usize;
    let bi_n = n_il.div_ceil(col_dim).max(1);
    let bx_n = n_xl.div_ceil(col_dim).max(1);
    let total_cols = bi_n * bx_n;

    let active_horizons: Vec<&Horizon3D> = horizons
        .iter()
        .filter(|h| h.pick_count() >= 10)
        .collect();
    let mut hor_rgt_vals: Vec<Vec<f32>> = vec![Vec::new(); active_horizons.len()];
    let mut total_steps = 0usize;
    let mut violations = 0usize;
    let mut done_cols = 0usize;

    if let Some(p) = progress_pct {
        p.store(0, Ordering::Relaxed);
    }

    for bi in 0..bi_n {
        let il_start = bi * col_dim;
        let il_end = (il_start + col_dim).min(n_il);
        for bx in 0..bx_n {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            let xl_start = bx * col_dim;
            let xl_end = (xl_start + col_dim).min(n_xl);
            let req = TrcKeyZSampling {
                il_start,
                il_end,
                xl_start,
                xl_end,
                z_start: 0,
                z_end: n_z,
            };
            let slab = rgt_store.read_brick(req);
            let ni = il_end - il_start;
            let nx = xl_end - xl_start;
            for li in 0..ni {
                let il = il_start + li;
                for lx in 0..nx {
                    let xl = xl_start + lx;
                    let trc = slab.trace(li, lx);
                    for z in 0..n_z.saturating_sub(1) {
                        total_steps += 1;
                        if trc[z + 1] <= trc[z] {
                            violations += 1;
                        }
                    }
                    for (hi, h) in active_horizons.iter().enumerate() {
                        if il < h.n_il
                            && xl < h.n_xl
                            && let Some(zf) = h.get(il, xl)
                        {
                            let z0 = zf.floor().clamp(0.0, (n_z - 1) as f32) as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            hor_rgt_vals[hi].push(trc[z0] * (1.0 - f) + trc[z1] * f);
                        }
                    }
                }
            }
            done_cols += 1;
            if let Some(p) = progress_pct {
                let pct = ((done_cols.saturating_mul(100)) / total_cols.max(1)).min(100) as u32;
                p.store(pct, Ordering::Relaxed);
            }
        }
    }

    let mut horizon_flatness_std_z = Vec::new();
    for (h, rgt_vals) in active_horizons.iter().zip(hor_rgt_vals.into_iter()) {
        if rgt_vals.len() >= 2 {
            let mean = rgt_vals.iter().sum::<f32>() / rgt_vals.len() as f32;
            let var = rgt_vals
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / rgt_vals.len() as f32;
            horizon_flatness_std_z.push((h.name.clone(), var.sqrt()));
        }
    }
    if let Some(p) = progress_pct {
        p.store(100, Ordering::Relaxed);
    }

    Ok(finalize_rgt_oracle_report(
        total_steps,
        violations,
        horizon_flatness_std_z,
        &survey,
    ))
}

/// Output of out-of-core streaming Horizon-guided Flattening & RGT construction.
pub struct BrickedHorizonRgtResult {
    pub reference_horizon: String,
    pub flattened: BrickedVolume,
    pub rgt: BrickedVolume,
    pub report: RgtOracleReport,
}

fn slice_col_sub_brick(col: &VolumeBrick, z_start: usize, n_z: usize) -> VolumeBrick {
    let ni = col.layout.n_il;
    let nx = col.layout.n_xl;
    let mut out = VolumeBrick::zeros(ni, nx, n_z);
    for i in 0..ni {
        for x in 0..nx {
            let src = col.trace(i, x);
            out.trace_mut(i, x).copy_from_slice(&src[z_start..z_start + n_z]);
        }
    }
    out
}

/// Out-of-core brick-column streaming Horizon-guided Flattening + monotonic RGT volume builder.
///
/// Processes one `(brick_dim × brick_dim × n_z)` slab at a time directly into two `.sbrk` files
/// (`flattened` and `rgt`) while computing the exact [`RgtOracleReport`] inline — keeping peak
/// memory bounded to ~3 slabs regardless of survey size, with cooperative cancellation and live
/// `0..=100%` progress.
#[allow(clippy::too_many_arguments)]
pub fn build_horizon_rgt_to_sbrk(
    store: &dyn VolumeStore,
    reference_horizon: &Horizon3D,
    all_horizons: &[Horizon3D],
    flat_out_path: impl AsRef<Path>,
    rgt_out_path: impl AsRef<Path>,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<BrickedHorizonRgtResult, String> {
    let survey = store.survey().clone();
    let n_il = survey.n_il();
    let n_xl = survey.n_xl();
    let n_z = survey.n_z();
    if n_il == 0 || n_xl == 0 || n_z == 0 {
        return Err("Survey volume has zero dimension".into());
    }
    if let Some(p) = progress_pct {
        p.store(0, Ordering::Relaxed);
    }

    let ref_hor = reference_horizon.smoothed_filled(3, true);
    let mut mean_z = 0.0f64;
    let mut cnt = 0usize;
    for &v in &ref_hor.z_grid {
        if v.is_finite() {
            mean_z += v as f64;
            cnt += 1;
        }
    }
    let ref_z0 = if cnt > 0 {
        (mean_z / cnt as f64) as f32
    } else {
        (n_z / 2) as f32
    };

    let mut w_flat = BrickedVolumeWriter::create(flat_out_path, survey.clone(), brick_dim)
        .map_err(|e| e.to_string())?;
    let mut w_rgt = match BrickedVolumeWriter::create(rgt_out_path, survey.clone(), brick_dim) {
        Ok(w) => w,
        Err(e) => {
            w_flat.abort();
            return Err(e.to_string());
        }
    };

    let (bi_n, bx_n, bz_n) = w_flat.brick_counts();
    let total_bricks = w_flat.total_bricks().max(1);
    let mut done_bricks = 0usize;

    let active_horizons: Vec<&Horizon3D> = all_horizons
        .iter()
        .filter(|h| h.pick_count() >= 10)
        .collect();
    let mut hor_rgt_vals: Vec<Vec<f32>> = vec![Vec::new(); active_horizons.len()];
    let mut total_steps = 0usize;
    let mut violations = 0usize;

    for bi in 0..bi_n {
        for bx in 0..bx_n {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                w_flat.abort();
                w_rgt.abort();
                return Err("Cancelled".into());
            }
            let first = w_flat.brick_sampling(bi, bx, 0);
            let col_req = TrcKeyZSampling {
                il_start: first.il_start,
                il_end: first.il_end,
                xl_start: first.xl_start,
                xl_end: first.xl_end,
                z_start: 0,
                z_end: n_z,
            };
            let in_col = store.read_brick(col_req);
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                w_flat.abort();
                w_rgt.abort();
                return Err("Cancelled".into());
            }

            let ni = col_req.n_il();
            let nx = col_req.n_xl();
            let mut flat_col = VolumeBrick::zeros(ni, nx, n_z);
            let mut rgt_col = VolumeBrick::zeros(ni, nx, n_z);
            let z_max_f = (n_z - 1) as f32;

            for li in 0..ni {
                let il = col_req.il_start + li;
                for lx in 0..nx {
                    let xl = col_req.xl_start + lx;
                    let shift = ref_hor.get(il, xl).unwrap_or(ref_z0) - ref_z0;
                    let src_trc = in_col.trace(li, lx);
                    let flat_trc = flat_col.trace_mut(li, lx);
                    let rgt_trc = rgt_col.trace_mut(li, lx);
                    for z in 0..n_z {
                        rgt_trc[z] = survey.z.start + (z as f32 - shift) * survey.z.step;
                        let zf = (z as f32 + shift).clamp(0.0, z_max_f);
                        let z0 = zf.floor() as usize;
                        let z1 = (z0 + 1).min(n_z - 1);
                        let f = zf - z0 as f32;
                        flat_trc[z] = src_trc[z0] * (1.0 - f) + src_trc[z1] * f;
                    }
                    for z in 0..n_z.saturating_sub(1) {
                        total_steps += 1;
                        if rgt_trc[z + 1] <= rgt_trc[z] {
                            violations += 1;
                        }
                    }
                    for (hi, h) in active_horizons.iter().enumerate() {
                        if il < h.n_il
                            && xl < h.n_xl
                            && let Some(zf) = h.get(il, xl)
                        {
                            let z0 = zf.floor().clamp(0.0, z_max_f) as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            hor_rgt_vals[hi].push(rgt_trc[z0] * (1.0 - f) + rgt_trc[z1] * f);
                        }
                    }
                }
            }

            for bz in 0..bz_n {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    w_flat.abort();
                    w_rgt.abort();
                    return Err("Cancelled".into());
                }
                let samp = w_flat.brick_sampling(bi, bx, bz);
                let flat_sub = slice_col_sub_brick(&flat_col, samp.z_start, samp.n_z());
                let rgt_sub = slice_col_sub_brick(&rgt_col, samp.z_start, samp.n_z());
                if let Err(e) = w_flat.write_brick(bi, bx, bz, &flat_sub) {
                    w_flat.abort();
                    w_rgt.abort();
                    return Err(e.to_string());
                }
                if let Err(e) = w_rgt.write_brick(bi, bx, bz, &rgt_sub) {
                    w_flat.abort();
                    w_rgt.abort();
                    return Err(e.to_string());
                }
                done_bricks += 1;
                if let Some(p) = progress_pct {
                    let pct = ((done_bricks.saturating_mul(75)) / total_bricks).min(75) as u32;
                    p.store(pct, Ordering::Relaxed);
                }
            }
        }
    }

    let flattened = match w_flat.finish_with_progress(cancel, progress_pct, 75, 88) {
        Ok(bv) => bv,
        Err(e) => {
            w_rgt.abort();
            return Err(e.to_string());
        }
    };
    let rgt = w_rgt
        .finish_with_progress(cancel, progress_pct, 88, 100)
        .map_err(|e| e.to_string())?;

    let mut horizon_flatness_std_z = Vec::new();
    for (h, rgt_vals) in active_horizons.iter().zip(hor_rgt_vals.into_iter()) {
        if rgt_vals.len() >= 2 {
            let mean = rgt_vals.iter().sum::<f32>() / rgt_vals.len() as f32;
            let var = rgt_vals
                .iter()
                .map(|v| (v - mean) * (v - mean))
                .sum::<f32>()
                / rgt_vals.len() as f32;
            horizon_flatness_std_z.push((h.name.clone(), var.sqrt()));
        }
    }
    let report = finalize_rgt_oracle_report(total_steps, violations, horizon_flatness_std_z, &survey);

    Ok(BrickedHorizonRgtResult {
        reference_horizon: ref_hor.name,
        flattened,
        rgt,
        report,
    })
}

/// Seismic channel/thin-bed facies classification from frequency-dependent forward modeling
/// (calibrated to internal impedance contrast visibility).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeismicFaciesType {
    /// Porous thin-bed interval resolves as a full internal peak-trough cycle inside the channel.
    TypeAPorousResolvable,
    /// Porous interval is below full tuning resolution, producing a dimmed thin-bed response.
    TypeBPorousDimmedThin,
    /// Tight / acoustically transparent interval with minimal internal reflectivity contrast.
    TypeCTightTransparent,
}

impl SeismicFaciesType {
    pub fn label(self) -> &'static str {
        match self {
            Self::TypeAPorousResolvable => "Type A (Porous, Resolvable)",
            Self::TypeBPorousDimmedThin => "Type B (Porous, Dimmed Thin-Bed)",
            Self::TypeCTightTransparent => "Type C (Tight / Unresolved)",
        }
    }
}

/// One frequency step inside a 1D synthetic forward-modeling sweep at a well.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrequencySweepStep {
    pub freq_hz: f32,
    pub best_abs_corr: f32,
    pub zero_lag_corr: f32,
    pub window_peak_amp: f32,
    pub internal_zero_crossings: usize,
    pub facies_type: SeismicFaciesType,
}

/// 1D Frequency-Sweep Forward Modeling report (convolves well reflectivity across a sweep of
/// Ricker wavelets to establish tuning frequency and Type A/B/C resolvability limits).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrequencySweepReport {
    pub well_name: String,
    pub freq_min_hz: f32,
    pub freq_max_hz: f32,
    pub step_hz: f32,
    pub optimal_tie_freq_hz: f32,
    pub optimal_tie_corr: f32,
    pub tuning_peak_freq_hz: f32,
    pub min_type_a_freq_hz: Option<f32>,
    pub steps: Vec<FrequencySweepStep>,
    pub diagnostics: Vec<String>,
}

/// Run a 1D frequency-sweep synthetic forward model at `well` over `[freq_min_hz..=freq_max_hz]`
/// (incrementing by `step_hz`). Identifies the optimal well-tie wavelet frequency, peak thin-bed
/// tuning frequency, and the minimum frequency required to resolve Type A internal porosity cycles.
pub fn run_frequency_sweep_forward_model(
    well: &WellBore,
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    freq_min_hz: f32,
    freq_max_hz: f32,
    step_hz: f32,
    window_center_z: Option<usize>,
    window_half_samples: usize,
) -> FrequencySweepReport {
    let f_lo = freq_min_hz.clamp(5.0, 110.0);
    let f_hi = freq_max_hz.clamp(f_lo, 125.0);
    let df = step_hz.clamp(0.5, 20.0);
    let n_z = seismic.layout.n_z;
    let hw = window_half_samples.max(2);
    let center = window_center_z
        .unwrap_or(n_z / 2)
        .min(n_z.saturating_sub(1));
    let w_lo = center.saturating_sub(hw);
    let w_hi = (center + hw).min(n_z.saturating_sub(1));

    let mut steps = Vec::new();
    let mut f = f_lo;
    while f <= f_hi + 1e-3 {
        let tie = compute_well_tie_oracle(well, seismic, survey, f);
        let synth = &tie.synthetic_trace;
        let mut peak_amp = 0.0f32;
        let mut crossings = 0usize;
        if w_hi > w_lo && w_hi < synth.len() {
            for z in w_lo..=w_hi {
                peak_amp = peak_amp.max(synth[z].abs());
                if z > w_lo && ((synth[z - 1] >= 0.0 && synth[z] < 0.0)
                    || (synth[z - 1] < 0.0 && synth[z] >= 0.0))
                {
                    crossings += 1;
                }
            }
        }
        // Global synthetic scale to classify relative internal contrast strength
        let global_peak = synth
            .iter()
            .copied()
            .fold(0.0f32, |a, v| a.max(v.abs()))
            .max(1e-6);
        let rel_amp = peak_amp / global_peak;

        let facies_type = if crossings >= 2 && rel_amp >= 0.45 {
            SeismicFaciesType::TypeAPorousResolvable
        } else if crossings >= 1 && rel_amp >= 0.18 {
            SeismicFaciesType::TypeBPorousDimmedThin
        } else {
            SeismicFaciesType::TypeCTightTransparent
        };

        steps.push(FrequencySweepStep {
            freq_hz: f,
            best_abs_corr: tie.best_corr,
            zero_lag_corr: tie.zero_lag_corr,
            window_peak_amp: peak_amp,
            internal_zero_crossings: crossings,
            facies_type,
        });
        f += df;
    }

    let mut optimal_tie_freq_hz = f_lo;
    let mut optimal_tie_corr = -1.0f32;
    let mut tuning_peak_freq_hz = f_lo;
    let mut tuning_peak_amp = -1.0f32;
    let mut min_type_a_freq_hz = None;

    for st in &steps {
        if st.best_abs_corr > optimal_tie_corr {
            optimal_tie_corr = st.best_abs_corr;
            optimal_tie_freq_hz = st.freq_hz;
        }
        if st.window_peak_amp > tuning_peak_amp {
            tuning_peak_amp = st.window_peak_amp;
            tuning_peak_freq_hz = st.freq_hz;
        }
        if min_type_a_freq_hz.is_none()
            && st.facies_type == SeismicFaciesType::TypeAPorousResolvable
        {
            min_type_a_freq_hz = Some(st.freq_hz);
        }
    }

    let mut diagnostics = vec![
        format!(
            "Optimal well-tie wavelet: {optimal_tie_freq_hz:.1} Hz (|r| = {optimal_tie_corr:.3})"
        ),
        format!("Peak thin-bed tuning response at {tuning_peak_freq_hz:.1} Hz"),
    ];
    if let Some(fa) = min_type_a_freq_hz {
        diagnostics.push(format!(
            "Type A internal cycle resolves at >= {fa:.1} Hz (below this, channel dims to Type B/C)"
        ));
    } else {
        diagnostics.push(
            "Target interval remains Type B/C across sweep — reservoir is below full tuning resolution"
                .into(),
        );
    }

    FrequencySweepReport {
        well_name: well.name.clone(),
        freq_min_hz: f_lo,
        freq_max_hz: f_hi,
        step_hz: df,
        optimal_tie_freq_hz,
        optimal_tie_corr: optimal_tie_corr.max(0.0),
        tuning_peak_freq_hz,
        min_type_a_freq_hz,
        steps,
        diagnostics,
    }
}

/// Flagged collinear pair discovered by the Attribute Redundancy QC Stop-Gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributeRedundancyPair {
    pub attr_a: String,
    pub attr_b: String,
    pub pearson_r: f32,
    pub sample_count: usize,
}

/// Parameter / neighboring-slice stability check verifying that an anomaly survives
/// small stratigraphic or frequency perturbations before ML training or prospect ranking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributeStabilityCheck {
    pub label: String,
    pub corr_minus: f32,
    pub corr_plus: f32,
    pub min_corr: f32,
    pub stable: bool,
    pub diagnostic: String,
}

/// Pre-ML Attribute Quality Control Stop-Gate report (redundancy pruning + independence check).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttributeQcStopGateReport {
    pub corr_threshold: f32,
    pub attribute_names: Vec<String>,
    /// Row-major `N x N` pairwise Pearson correlation matrix.
    pub correlation_matrix: Vec<f32>,
    pub redundant_pairs: Vec<AttributeRedundancyPair>,
    pub retained_attributes: Vec<String>,
    pub pruned_redundant_attributes: Vec<String>,
    pub stability: Option<AttributeStabilityCheck>,
    pub passed: bool,
    pub diagnostics: Vec<String>,
}

fn map_pearson_corr(a: &HorizonAttributeMap, b: &HorizonAttributeMap) -> (f32, usize) {
    let n = a.values.len().min(b.values.len());
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..n {
        let va = a.values[i];
        let vb = b.values[i];
        if va.is_finite() && vb.is_finite() {
            xs.push(va);
            ys.push(vb);
        }
    }
    (pearson_corr(&xs, &ys), xs.len())
}

/// Evaluate pairwise attribute collinearity across extracted maps and produce a pruned
/// independent feature list before machine learning or multi-attribute classification.
pub fn evaluate_attribute_qc_stop_gate(
    maps: &[(&str, &HorizonAttributeMap)],
    corr_threshold: f32,
    stability: Option<AttributeStabilityCheck>,
) -> AttributeQcStopGateReport {
    let thresh = corr_threshold.clamp(0.5, 0.999);
    let n = maps.len();
    let attribute_names: Vec<String> = maps.iter().map(|(name, _)| (*name).to_string()).collect();
    let mut correlation_matrix = vec![0.0f32; n * n];
    let mut valid_counts = vec![0usize; n * n];
    let mut redundant_pairs = Vec::new();

    for i in 0..n {
        correlation_matrix[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let (r, cnt) = map_pearson_corr(maps[i].1, maps[j].1);
            correlation_matrix[i * n + j] = r;
            correlation_matrix[j * n + i] = r;
            valid_counts[i * n + j] = cnt;
            valid_counts[j * n + i] = cnt;
            if cnt >= 5 && r.abs() >= thresh {
                redundant_pairs.push(AttributeRedundancyPair {
                    attr_a: attribute_names[i].clone(),
                    attr_b: attribute_names[j].clone(),
                    pearson_r: r,
                    sample_count: cnt,
                });
            }
        }
    }

    // Greedy pruning: keep the first attribute of each collinear cluster; prune later duplicates
    // using the exact same `cnt >= 5 && |r| >= thresh` criterion as `redundant_pairs`.
    let mut retained_idx: Vec<usize> = Vec::new();
    let mut pruned_redundant_attributes = Vec::new();
    for i in 0..n {
        let is_dup = retained_idx
            .iter()
            .any(|&kept| valid_counts[kept * n + i] >= 5 && correlation_matrix[kept * n + i].abs() >= thresh);
        if is_dup {
            pruned_redundant_attributes.push(attribute_names[i].clone());
        } else {
            retained_idx.push(i);
        }
    }
    let retained_attributes: Vec<String> = retained_idx
        .iter()
        .map(|&i| attribute_names[i].clone())
        .collect();

    let mut diagnostics = Vec::new();
    if redundant_pairs.is_empty() {
        diagnostics.push(format!(
            "All {n} candidate attributes are mutually independent (|r| < {thresh:.2})"
        ));
    } else {
        diagnostics.push(format!(
            "Flagged {} redundant pair(s) with |r| >= {thresh:.2}; pruned {} duplicate(s) -> retained {} independent attributes",
            redundant_pairs.len(),
            pruned_redundant_attributes.len(),
            retained_attributes.len()
        ));
    }

    let stable_ok = stability.as_ref().is_none_or(|s| s.stable);
    if let Some(st) = &stability {
        diagnostics.push(st.diagnostic.clone());
    }
    let passed = retained_attributes.len() >= 2 && stable_ok;

    AttributeQcStopGateReport {
        corr_threshold: thresh,
        attribute_names,
        correlation_matrix,
        redundant_pairs,
        retained_attributes,
        pruned_redundant_attributes,
        stability,
        passed,
        diagnostics,
    }
}

/// Verify that an attribute map stays consistent across neighboring slices or slight
/// frequency shifts (e.g. `f - 2 Hz` and `f + 2 Hz`), rejecting parameter-unstable artifacts.
pub fn verify_slice_parameter_stability(
    label: impl Into<String>,
    center: &HorizonAttributeMap,
    minus_neighbor: &HorizonAttributeMap,
    plus_neighbor: &HorizonAttributeMap,
    min_corr: f32,
) -> AttributeStabilityCheck {
    let label = label.into();
    let (corr_minus, _) = map_pearson_corr(center, minus_neighbor);
    let (corr_plus, _) = map_pearson_corr(center, plus_neighbor);
    let stable = corr_minus >= min_corr && corr_plus >= min_corr;
    let diagnostic = if stable {
        format!(
            "Stability PASS ({label}): r(-)={corr_minus:.2}, r(+)={corr_plus:.2} >= {min_corr:.2}"
        )
    } else {
        format!(
            "Stability STOP ({label}): r(-)={corr_minus:.2}, r(+)={corr_plus:.2} < {min_corr:.2} — anomaly may be parameter-sensitive noise"
        )
    };
    AttributeStabilityCheck {
        label,
        corr_minus,
        corr_plus,
        min_corr,
        stable,
        diagnostic,
    }
}

/// Kinematic check summary for one `(fault, horizon)` intersection inside [`FaultOracleReport`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultHorizonKinematicCheck {
    pub horizon_name: String,
    pub fault_style: String,
    pub mean_throw_z: f32,
    pub mean_heave_m: f32,
    pub trace_length_m: f32,
}

/// Quantitative Fault Integrity & Fault-vs-Bedding Discrimination Oracle report.
///
/// Prevents dipping reflectors, angular unconformities, channel edges, and volumetric noise/salt
/// blobs from being misclassified as faults by enforcing:
/// 1. 3D sheet planarity (`thickness_to_width_ratio = sqrt(λ3 / λ2)`),
/// 2. Minimum apparent fault dip angle,
/// 3. Cross-cutting angle against undisturbed local host bedding on BOTH fault blocks,
/// 4. Dip-compensated cross-fault seismic waveform break / measurable reflector throw,
/// 5. Multi-horizon kinematic consistency when horizons intersect the fault.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultOracleReport {
    pub fault_name: String,
    pub stick_count: usize,
    pub z_span_samples: f32,
    pub fault_strike_deg: f32,
    pub fault_dip_deg: f32,
    /// Geometry- and stride-invariant physical plane thickness-to-width ratio (`sigma_normal / sigma_width_minor`;
    /// `< 0.35` = crisp planar/curviplanar sheet; `> 0.50` = volumetric blob).
    pub thickness_to_width_ratio: f32,
    /// Median cross-cutting angle (degrees) between fault normal and local host bedding normal.
    pub bedding_cross_angle_deg: f32,
    /// Minimum of Side-A and Side-B median cross-cutting angles (catches angular unconformities parallel to one side!).
    pub min_side_bedding_angle_deg: f32,
    /// Median along-block trace correlation (confirms structured stratigraphy exists near the fault).
    pub along_block_corr: f32,
    /// Median dip-compensated cross-fault correlation at zero fault throw.
    pub across_fault_corr: f32,
    /// Estimated vertical throw in samples from lagged cross-fault correlation.
    pub estimated_throw_samples: f32,
    /// True when `survey.z_domain == TimeMs` (apparent dip uses nominal 2000 m/s conversion).
    pub time_domain_dip_caveat: bool,
    pub horizon_checks: Vec<FaultHorizonKinematicCheck>,
    pub consistent_kinematics: bool,
    pub quality_score: f32,
    pub passed: bool,
    pub rejection_reasons: Vec<String>,
    pub diagnostics: Vec<String>,
}

/// Exact 3x3 symmetric Jacobi eigendecomposition returning `(eigenvalues_desc, eigenvectors_cols)`.
fn eigen_sym_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let c = theta.cos();
        let s = theta.sin();
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let vals = [a[order[0]][order[0]], a[order[1]][order[1]], a[order[2]][order[2]]];
    let vecs = [
        [v[0][order[0]], v[1][order[0]], v[2][order[0]]],
        [v[0][order[1]], v[1][order[1]], v[2][order[1]]],
        [v[0][order[2]], v[1][order[2]], v[2][order[2]]],
    ];
    (vals, vecs)
}

/// Estimate local bedding slope `(dz/d_il, dz/d_xl)` directly from seismic gradients when
/// precomputed GST dip volumes are not passed to [`verify_fault_oracle`].
fn local_seismic_bedding_dip(seismic: &VolumeBrick, il: usize, xl: usize, z: usize) -> (f32, f32) {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    if il == 0 || il + 1 >= n_il || xl == 0 || xl + 1 >= n_xl || z < 2 || z + 2 >= n_z {
        return (0.0, 0.0);
    }
    let mut j_iz = 0.0f64;
    let mut j_xz = 0.0f64;
    let mut j_zz = 0.0f64;
    let i0 = il.saturating_sub(1).max(1);
    let i1 = (il + 1).min(n_il - 2);
    let x0 = xl.saturating_sub(1).max(1);
    let x1 = (xl + 1).min(n_xl - 2);
    let z0 = z.saturating_sub(2).max(1);
    let z1 = (z + 2).min(n_z - 2);
    for qi in i0..=i1 {
        for qx in x0..=x1 {
            for qz in z0..=z1 {
                let gi = 0.5 * (seismic.get(qi + 1, qx, qz) - seismic.get(qi - 1, qx, qz)) as f64;
                let gx = 0.5 * (seismic.get(qi, qx + 1, qz) - seismic.get(qi, qx - 1, qz)) as f64;
                let gz = 0.5 * (seismic.get(qi, qx, qz + 1) - seismic.get(qi, qx, qz - 1)) as f64;
                j_iz += gi * gz;
                j_xz += gx * gz;
                j_zz += gz * gz;
            }
        }
    }
    if j_zz < 1e-10 {
        (0.0, 0.0)
    } else {
        let p_il = (-j_iz / j_zz).clamp(-3.5, 3.5) as f32;
        let p_xl = (-j_xz / j_zz).clamp(-3.5, 3.5) as f32;
        (p_il, p_xl)
    }
}

#[inline]
fn sample_trace_linear_oracle(trc: &[f32], z: f32) -> f32 {
    let z = z.clamp(0.0, (trc.len() - 1) as f32);
    let i0 = z.floor() as usize;
    let i1 = (i0 + 1).min(trc.len() - 1);
    let f = z - i0 as f32;
    trc[i0] * (1.0 - f) + trc[i1] * f
}

/// Pure-geometry 3D voxel-space PCA thickness-to-width ratio (`sqrt(lambda_min / lambda_mid)`).
///
/// Prefer [`fault_physical_planarity_ratio`] for geometry- and stride-invariant planarity across
/// rectangular bins and strided reconnaissance volumes.
pub fn fault_voxel_planarity_ratio(fault: &crate::fault::FaultSurface) -> f32 {
    let pts: Vec<[f32; 3]> = if let Some(mesh) = fault.build_grid_mesh(6, 16) {
        mesh.points
    } else {
        fault
            .sticks
            .iter()
            .flat_map(|s| s.points.iter().copied())
            .collect()
    };
    if pts.len() < 4 {
        return 1.0;
    }
    let nf = pts.len() as f64;
    let mut mean_vox = [0.0f64; 3];
    for p in &pts {
        mean_vox[0] += p[0] as f64;
        mean_vox[1] += p[1] as f64;
        mean_vox[2] += p[2] as f64;
    }
    mean_vox[0] /= nf;
    mean_vox[1] /= nf;
    mean_vox[2] /= nf;
    let mut cov_vox = [[0.0f64; 3]; 3];
    for p in &pts {
        let q = [
            p[0] as f64 - mean_vox[0],
            p[1] as f64 - mean_vox[1],
            p[2] as f64 - mean_vox[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                cov_vox[r][c] += q[r] * q[c];
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            cov_vox[r][c] /= nf.max(1.0);
        }
    }
    let (evals_vox, _) = eigen_sym_3x3(cov_vox);
    (evals_vox[2].max(0.0) / evals_vox[1].max(1e-9)).sqrt() as f32
}

/// Compute physical plane thickness-to-width ratio (`sigma_normal / sigma_width_minor`) by
/// projecting centered physical meter offsets onto covariant normal `n_phys` vs. its orthogonal
/// tangent plane.
fn fault_physical_planarity_from_pts(
    pts: &[[f32; 3]],
    mean_vox: [f64; 3],
    n_phys: [f64; 3],
    d_il: f64,
    d_xl: f64,
    dz_m: f64,
) -> f32 {
    if pts.len() < 4 {
        return 1.0;
    }
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let normalize = |v: [f64; 3]| -> [f64; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let ref_axis = if n_phys[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = normalize(cross(n_phys, ref_axis));
    let t2 = normalize(cross(n_phys, t1));

    let nf = pts.len() as f64;
    let mut var_n = 0.0f64;
    let mut c11 = 0.0f64;
    let mut c22 = 0.0f64;
    let mut c12 = 0.0f64;
    for p in pts {
        let q_m = [
            (p[0] as f64 - mean_vox[0]) * d_il,
            (p[1] as f64 - mean_vox[1]) * d_xl,
            (p[2] as f64 - mean_vox[2]) * dz_m,
        ];
        let pn = q_m[0] * n_phys[0] + q_m[1] * n_phys[1] + q_m[2] * n_phys[2];
        let p1 = q_m[0] * t1[0] + q_m[1] * t1[1] + q_m[2] * t1[2];
        let p2 = q_m[0] * t2[0] + q_m[1] * t2[1] + q_m[2] * t2[2];
        var_n += pn * pn;
        c11 += p1 * p1;
        c22 += p2 * p2;
        c12 += p1 * p2;
    }
    var_n /= nf;
    c11 /= nf;
    c22 /= nf;
    c12 /= nf;

    let var_w = (0.5 * ((c11 + c22) - (c11 - c22).hypot(2.0 * c12))).max(1e-6);
    (var_n.max(0.0) / var_w.max(1e-9)).sqrt() as f32
}

/// Geometry- and stride-invariant physical plane thickness-to-width ratio (`sigma_normal / sigma_width_minor`).
/// Uses the covariant voxel-PCA normal `n_phys` (immune to anisotropic axis swap) and projects
/// centered physical meter offsets onto `n_phys` vs. the orthogonal tangent plane.
pub fn fault_physical_planarity_ratio(fault: &crate::fault::FaultSurface, survey: &SurvInfo) -> f32 {
    let pts: Vec<[f32; 3]> = if let Some(mesh) = fault.build_grid_mesh(6, 16) {
        mesh.points
    } else {
        fault
            .sticks
            .iter()
            .flat_map(|s| s.points.iter().copied())
            .collect()
    };
    if pts.len() < 4 {
        return 1.0;
    }
    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = survey.z_step_meters_nominal();

    let nf = pts.len() as f64;
    let mut mean_vox = [0.0f64; 3];
    for p in &pts {
        mean_vox[0] += p[0] as f64;
        mean_vox[1] += p[1] as f64;
        mean_vox[2] += p[2] as f64;
    }
    mean_vox[0] /= nf;
    mean_vox[1] /= nf;
    mean_vox[2] /= nf;

    let mut cov_vox = [[0.0f64; 3]; 3];
    for p in &pts {
        let q = [
            p[0] as f64 - mean_vox[0],
            p[1] as f64 - mean_vox[1],
            p[2] as f64 - mean_vox[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                cov_vox[r][c] += q[r] * q[c];
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            cov_vox[r][c] /= nf.max(1.0);
        }
    }
    let (_, evecs_vox) = eigen_sym_3x3(cov_vox);
    let n_vox = evecs_vox[2];
    let n_phys_raw = [n_vox[0] / d_il, n_vox[1] / d_xl, n_vox[2] / dz_m];
    let n_len = (n_phys_raw[0] * n_phys_raw[0]
        + n_phys_raw[1] * n_phys_raw[1]
        + n_phys_raw[2] * n_phys_raw[2])
        .sqrt()
        .max(1e-12);
    let n_phys = [
        n_phys_raw[0] / n_len,
        n_phys_raw[1] / n_len,
        n_phys_raw[2] / n_len,
    ];
    fault_physical_planarity_from_pts(&pts, mean_vox, n_phys, d_il, d_xl, dz_m)
}

/// Run the **Fault Integrity & Fault-vs-Bedding Oracle** on an interpreted [`FaultSurface`].
///
/// Rejects dipping beds, angular unconformities, and volumetric noise/salt blobs that do not
/// form a thin, steeply cross-cutting discontinuity with measurable reflector offset.
#[allow(clippy::too_many_arguments)]
pub fn verify_fault_oracle(
    fault: &crate::fault::FaultSurface,
    seismic: &VolumeBrick,
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    survey: &SurvInfo,
    horizons: &[Horizon3D],
    min_dip_deg: f32,
    min_bedding_cross_angle_deg: f32,
) -> FaultOracleReport {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = survey.z_step_meters_nominal();
    let time_caveat = matches!(survey.z_domain, seis_core::ZDomain::TimeMs);

    let pts: Vec<[f32; 3]> = if let Some(mesh) = fault.build_grid_mesh(6, 16) {
        mesh.points
    } else {
        fault
            .sticks
            .iter()
            .flat_map(|s| s.points.iter().copied())
            .collect()
    };

    if pts.len() < 4 || n_il < 5 || n_xl < 5 || n_z < 8 {
        return FaultOracleReport {
            fault_name: fault.name.clone(),
            stick_count: fault.sticks.len(),
            z_span_samples: 0.0,
            fault_strike_deg: 0.0,
            fault_dip_deg: 0.0,
            thickness_to_width_ratio: 1.0,
            bedding_cross_angle_deg: 0.0,
            min_side_bedding_angle_deg: 0.0,
            along_block_corr: 0.0,
            across_fault_corr: 1.0,
            estimated_throw_samples: 0.0,
            time_domain_dip_caveat: time_caveat,
            horizon_checks: Vec::new(),
            consistent_kinematics: true,
            quality_score: 0.0,
            passed: false,
            rejection_reasons: vec!["Insufficient fault geometry points (< 4).".into()],
            diagnostics: vec!["Insufficient fault geometry points.".into()],
        };
    }

    // 1. 3D voxel-space PCA -> isotropic grid quantization noise -> covariant physical plane normal!
    // Running PCA in voxel coordinates prevents severe grid anisotropy (e.g. 200m x 175m x 12ms
    // strided recon grids) from swapping the smallest eigenvector to Z and misreporting steep
    // faults as flat bedding.
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut mean_vox = [0.0f64; 3];
    for p in &pts {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
        mean_vox[0] += p[0] as f64;
        mean_vox[1] += p[1] as f64;
        mean_vox[2] += p[2] as f64;
    }
    let nf = pts.len() as f64;
    mean_vox[0] /= nf;
    mean_vox[1] /= nf;
    mean_vox[2] /= nf;

    let mut cov_vox = [[0.0f64; 3]; 3];
    for p in &pts {
        let q = [
            p[0] as f64 - mean_vox[0],
            p[1] as f64 - mean_vox[1],
            p[2] as f64 - mean_vox[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                cov_vox[r][c] += q[r] * q[c];
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            cov_vox[r][c] /= nf.max(1.0);
        }
    }

    let (_, evecs_vox) = eigen_sym_3x3(cov_vox);

    // Smallest eigenvector is the voxel-space plane normal (covector); transform covariantly
    // into physical meters via inverse spacing `[1/d_il, 1/d_xl, 1/dz_m]`.
    let n_vox = evecs_vox[2];
    let n_phys_raw = [n_vox[0] / d_il, n_vox[1] / d_xl, n_vox[2] / dz_m];
    let n_len = (n_phys_raw[0] * n_phys_raw[0]
        + n_phys_raw[1] * n_phys_raw[1]
        + n_phys_raw[2] * n_phys_raw[2])
        .sqrt()
        .max(1e-12);
    let n_fault = [
        n_phys_raw[0] / n_len,
        n_phys_raw[1] / n_len,
        n_phys_raw[2] / n_len,
    ];
    let thickness_to_width_ratio =
        fault_physical_planarity_from_pts(&pts, mean_vox, n_fault, d_il, d_xl, dz_m);
    let fault_dip_deg = n_fault[2].abs().clamp(0.0, 1.0).acos().to_degrees() as f32;

    // Horizontal normal & strike step directions in GRID INDEX SPACE (from `n_vox[0..2]`) so
    // stepping ±2..3 traces along `nh` moves perpendicular to the fault trace in grid indices
    // and stepping along `sh` stays parallel to the fault trace on the same fault block.
    let h_vox_len = n_vox[0].hypot(n_vox[1]);
    let (nh_il, nh_xl, sh_il, sh_xl) = if h_vox_len > 1e-5 {
        let ni = (n_vox[0] / h_vox_len) as f32;
        let nx = (n_vox[1] / h_vox_len) as f32;
        (ni, nx, -nx, ni)
    } else {
        (1.0f32, 0.0f32, 0.0f32, 1.0f32)
    };

    // Physical strike azimuth uses the physical horizontal strike vector `(-n_fault[1], n_fault[0])`.
    let h_phys_len = n_fault[0].hypot(n_fault[1]);
    let fault_strike_deg = if h_phys_len > 1e-5 {
        let sp_il = -n_fault[1] / h_phys_len;
        let sp_xl = n_fault[0] / h_phys_len;
        (sp_xl.atan2(sp_il).to_degrees() + survey.azimuth_deg as f64).rem_euclid(180.0) as f32
    } else {
        (90.0 + survey.azimuth_deg as f64).rem_euclid(180.0) as f32
    };

    // 2. Sample flanking host bedding dips & dip-compensated cross-fault seismic break
    let stride = (pts.len() / 48).max(1);
    let mut side_a_angles: Vec<f32> = Vec::new();
    let mut side_b_angles: Vec<f32> = Vec::new();
    let mut along_corrs: Vec<f32> = Vec::new();
    let mut across_corrs: Vec<f32> = Vec::new();
    let mut best_lags: Vec<f32> = Vec::new();
    let mut lag_gains: Vec<f32> = Vec::new();
    let mut win_a = [0.0f32; 17];
    let mut win_b = [0.0f32; 17];
    let mut win_s = [0.0f32; 17];

    for p in pts.iter().step_by(stride) {
        let zc = p[2].clamp(8.0, (n_z.saturating_sub(9)) as f32);
        let z_i = zc.round() as usize;

        // Evaluate undisturbed host bedding angle on Side A and Side B (step 3 traces, fallback 2 traces)
        let mut flank_dip_a: Option<(f32, f32)> = None;
        let mut flank_dip_b: Option<(f32, f32)> = None;
        for &(sign, is_a) in &[(1.0f32, true), (-1.0f32, false)] {
            let mut picked_ij: Option<(usize, usize)> = None;
            for &step in &[3.0f32, 2.0f32] {
                let qi = (p[0] + sign * step * nh_il).round() as isize;
                let qx = (p[1] + sign * step * nh_xl).round() as isize;
                if qi >= 1 && qx >= 1 && qi < n_il as isize - 1 && qx < n_xl as isize - 1 {
                    picked_ij = Some((qi as usize, qx as usize));
                    break;
                }
            }
            let Some((qi, qx)) = picked_ij else {
                continue;
            };
            let (pi, px) = if let (Some(dil), Some(dxl)) = (dip_il, dip_xl) {
                (dil.get(qi, qx, z_i), dxl.get(qi, qx, z_i))
            } else {
                local_seismic_bedding_dip(seismic, qi, qx, z_i)
            };
            if !pi.is_finite() || !px.is_finite() {
                continue;
            }
            let bx = pi as f64 * dz_m / d_il;
            let by = px as f64 * dz_m / d_xl;
            let bz = -1.0f64;
            let blen = (bx * bx + by * by + bz * bz).sqrt().max(1e-12);
            let n_bed = [bx / blen, by / blen, bz / blen];
            let dot = (n_fault[0] * n_bed[0] + n_fault[1] * n_bed[1] + n_fault[2] * n_bed[2])
                .abs()
                .clamp(0.0, 1.0);
            let angle_deg = dot.acos().to_degrees() as f32;
            if is_a {
                side_a_angles.push(angle_deg);
                flank_dip_a = Some((pi, px));
            } else {
                side_b_angles.push(angle_deg);
                flank_dip_b = Some((pi, px));
            }
        }

        // Dip-compensated cross-fault seismic waveform correlation (steps ±3 traces, fallback ±2 traces)
        let mut ab_pair: Option<(isize, isize, isize, isize)> = None;
        for &step in &[3.0f32, 2.0f32] {
            let ai = (p[0] + step * nh_il).round() as isize;
            let ax = (p[1] + step * nh_xl).round() as isize;
            let bi = (p[0] - step * nh_il).round() as isize;
            let bx = (p[1] - step * nh_xl).round() as isize;
            if ai >= 0
                && ax >= 0
                && bi >= 0
                && bx >= 0
                && (ai as usize) < n_il
                && (ax as usize) < n_xl
                && (bi as usize) < n_il
                && (bx as usize) < n_xl
            {
                ab_pair = Some((ai, ax, bi, bx));
                break;
            }
        }
        if let Some((ai, ax, bi, bx)) = ab_pair {
            let si = (ai as f32 + 2.0 * sh_il).round() as isize;
            let sx = (ax as f32 + 2.0 * sh_xl).round() as isize;
            let trc_a = seismic.trace(ai as usize, ax as usize);
            let trc_b = seismic.trace(bi as usize, bx as usize);

            // Dip-predicted shift between B and A if the bed were completely continuous (zero fault throw)
            let (p_il_avg, p_xl_avg) = match (flank_dip_a, flank_dip_b) {
                (Some((a1, a2)), Some((b1, b2))) => (0.5 * (a1 + b1), 0.5 * (a2 + b2)),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => (0.0, 0.0),
            };
            let d_il_ab = (bi - ai) as f32;
            let d_xl_ab = (bx - ax) as f32;
            let z_b_expected = (zc + p_il_avg * d_il_ab + p_xl_avg * d_xl_ab)
                .clamp(8.0, (n_z.saturating_sub(9)) as f32);

            let mut rms_a = 0.0f32;
            let mut rms_b = 0.0f32;
            for k in 0..17 {
                let off = k as f32 - 8.0;
                win_a[k] = sample_trace_linear_oracle(trc_a, zc + off);
                win_b[k] = sample_trace_linear_oracle(trc_b, z_b_expected + off);
                rms_a += win_a[k] * win_a[k];
                rms_b += win_b[k] * win_b[k];
            }
            // Skip dead-zero water-column / mute boundary trace pairs!
            if rms_a > 1e-8 && rms_b > 1e-8 {
                let r_zero_throw = pearson_corr(&win_a, &win_b);
                across_corrs.push(r_zero_throw);

                // Along-block reference correlation (dip-compensated along strike on side A)
                if si >= 0 && sx >= 0 && (si as usize) < n_il && (sx as usize) < n_xl {
                    let trc_s = seismic.trace(si as usize, sx as usize);
                    let z_s_exp = (zc + p_il_avg * (si - ai) as f32 + p_xl_avg * (sx - ax) as f32)
                        .clamp(8.0, (n_z.saturating_sub(9)) as f32);
                    let mut rms_s = 0.0f32;
                    for k in 0..17 {
                        let off = k as f32 - 8.0;
                        win_s[k] = sample_trace_linear_oracle(trc_s, z_s_exp + off);
                        rms_s += win_s[k] * win_s[k];
                    }
                    if rms_s > 1e-8 {
                        along_corrs.push(pearson_corr(&win_a, &win_s));
                    }
                }

                // Search non-zero vertical throw lags [-12..+12] around dip-expected Z
                let mut best_r = r_zero_throw;
                let mut best_lag = 0isize;
                for lag in -12isize..=12 {
                    if lag == 0 {
                        continue;
                    }
                    let zb_l = z_b_expected + lag as f32;
                    if zb_l < 8.0 || zb_l > (n_z.saturating_sub(9)) as f32 {
                        continue;
                    }
                    for k in 0..17 {
                        win_b[k] = sample_trace_linear_oracle(trc_b, zb_l + (k as f32 - 8.0));
                    }
                    let r = pearson_corr(&win_a, &win_b);
                    if r > best_r {
                        best_r = r;
                        best_lag = lag;
                    }
                }
                best_lags.push(best_lag.abs() as f32);
                lag_gains.push((best_r - r_zero_throw).max(0.0));
            }
        }
    }

    let median_f32 = |v: &mut Vec<f32>, default: f32| -> f32 {
        if v.is_empty() {
            return default;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    let has_both_bedding_sides = !side_a_angles.is_empty() && !side_b_angles.is_empty();
    let has_measured_waveform = across_corrs.len() >= 2;
    let mut both_angles = side_a_angles.clone();
    both_angles.extend_from_slice(&side_b_angles);
    let med_a = median_f32(&mut side_a_angles, fault_dip_deg);
    let med_b = median_f32(&mut side_b_angles, fault_dip_deg);
    let bedding_cross_angle_deg = median_f32(&mut both_angles, fault_dip_deg);
    let min_side_bedding_angle_deg = med_a.min(med_b);
    let along_block_corr = median_f32(&mut along_corrs, if has_measured_waveform { 0.65 } else { 0.0 });
    let across_fault_corr = median_f32(&mut across_corrs, 1.0);
    let estimated_throw_samples = median_f32(&mut best_lags, 0.0);
    let med_lag_gain = median_f32(&mut lag_gains, 0.0);
    let z_span_samples = (z_max - z_min).max(0.0);

    // 3. Multi-horizon kinematic consistency check
    let mut horizon_checks = Vec::new();
    let mut normal_cnt = 0usize;
    let mut reverse_cnt = 0usize;
    for h in horizons {
        if let Some(cut) = crate::fault::intersect_fault_with_horizon(fault, h, survey) {
            if cut.fault_style == "normal" {
                normal_cnt += 1;
            } else if cut.fault_style == "reverse" {
                reverse_cnt += 1;
            }
            horizon_checks.push(FaultHorizonKinematicCheck {
                horizon_name: h.name.clone(),
                fault_style: cut.fault_style,
                mean_throw_z: cut.mean_throw_z,
                mean_heave_m: cut.mean_heave_m,
                trace_length_m: cut.trace_length_m,
            });
        }
    }
    let consistent_kinematics = !(normal_cnt > 0 && reverse_cnt > 0);

    // 4. Hard Fault-vs-Bedding & Planarity Gates
    let mut rejection_reasons = Vec::new();
    let mut diagnostics = Vec::new();

    let min_dip = min_dip_deg.clamp(15.0, 80.0);
    let min_cross = min_bedding_cross_angle_deg.clamp(10.0, 70.0);
    let min_side_cross = (min_cross * 0.75).max(14.0);

    if thickness_to_width_ratio > 0.40 {
        rejection_reasons.push(format!(
            "Volumetric/non-planar cluster (thickness/width = {:.2} > 0.40); resembles chaotic blob/salt rather than a fault sheet.",
            thickness_to_width_ratio
        ));
    }
    if z_span_samples < 4.0 {
        rejection_reasons.push(format!(
            "Insufficient vertical persistence ({:.1} samples < 4.0).",
            z_span_samples
        ));
    }
    if fault_dip_deg < min_dip {
        rejection_reasons.push(format!(
            "Apparent dip {:.1}° < minimum fault dip {:.1}° (resembles bedding/unconformity).",
            fault_dip_deg, min_dip
        ));
    }
    if bedding_cross_angle_deg < min_cross {
        rejection_reasons.push(format!(
            "Sub-parallel to host bedding (cross-cut angle {:.1}° < {:.1}°); likely dipping reflector or unconformity, not a fault.",
            bedding_cross_angle_deg, min_cross
        ));
    } else if min_side_bedding_angle_deg < min_side_cross {
        rejection_reasons.push(format!(
            "Parallel to strata on one side (min side angle {:.1}° < {:.1}°); characteristic of an angular unconformity rather than a fault.",
            min_side_bedding_angle_deg, min_side_cross
        ));
    }

    let corr_drop = if has_measured_waveform {
        along_block_corr - across_fault_corr
    } else {
        0.0
    };
    if !has_both_bedding_sides || !has_measured_waveform {
        rejection_reasons.push(
            "Insufficient interior live flanking traces on both sides of candidate plane (survey-edge or mute-boundary artifact)."
                .into(),
        );
    } else {
        let has_waveform_break =
            corr_drop >= 0.10 || (estimated_throw_samples >= 1.5 && med_lag_gain >= 0.08) || across_fault_corr < 0.72;
        if !has_waveform_break {
            rejection_reasons.push(format!(
                "No dip-compensated reflector break across plane (along r={:.2}, across r={:.2}, est throw={:.1} samp).",
                along_block_corr, across_fault_corr, estimated_throw_samples
            ));
        }
    }

    if !consistent_kinematics {
        diagnostics.push(format!(
            "Mixed throw kinematics across horizons ({normal_cnt} normal vs {reverse_cnt} reverse); verify structural inversion or fault-block correlation."
        ));
    }
    if time_caveat {
        diagnostics.push(
            "TimeMs domain without velocity model: apparent dip uses nominal 3000 m/s (1.5 m/ms)."
                .into(),
        );
    }
    if rejection_reasons.is_empty() {
        diagnostics.push(format!(
            "Verified fault sheet (dip {:.0}°, strike {:.0}°, bedding cross-cut {:.0}°, planarity {:.2}, est throw {:.1} samp).",
            fault_dip_deg,
            fault_strike_deg,
            bedding_cross_angle_deg,
            thickness_to_width_ratio,
            estimated_throw_samples
        ));
    } else {
        diagnostics.extend(rejection_reasons.iter().cloned());
    }

    let passed = rejection_reasons.is_empty();
    let planarity_sc = (1.0 - thickness_to_width_ratio / 0.45).clamp(0.0, 1.0);
    let cross_sc = (bedding_cross_angle_deg / 60.0).clamp(0.0, 1.0);
    let break_sc = ((corr_drop / 0.35).max(med_lag_gain / 0.30)).clamp(0.0, 1.0);
    let kin_sc = if consistent_kinematics { 1.0 } else { 0.5 };
    let quality_score = (0.30 * planarity_sc + 0.35 * cross_sc + 0.25 * break_sc + 0.10 * kin_sc)
        .clamp(0.0, 1.0);

    FaultOracleReport {
        fault_name: fault.name.clone(),
        stick_count: fault.sticks.len(),
        z_span_samples,
        fault_strike_deg,
        fault_dip_deg,
        thickness_to_width_ratio,
        bedding_cross_angle_deg,
        min_side_bedding_angle_deg,
        along_block_corr,
        across_fault_corr,
        estimated_throw_samples,
        time_domain_dip_caveat: time_caveat,
        horizon_checks,
        consistent_kinematics,
        quality_score,
        passed,
        rejection_reasons,
        diagnostics,
    }
}

/// Cross-fault horizon block correlation entry checking that footwall and hanging-wall picks
/// assigned to the same horizon exhibit matching seismic waveforms across the fault cutoff.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossFaultHorizonCorrelation {
    pub fault_name: String,
    pub horizon_name: String,
    pub fault_style: String,
    pub mean_throw_z: f32,
    pub mean_heave_m: f32,
    pub cross_block_waveform_corr: f32,
    pub consistent: bool,
}

/// Quantitative oracle report verifying whether a candidate unconformity surface truly
/// separates discordant dipping stratigraphic packages (rather than a conformable reflector
/// or noise bump).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnconformityOracleReport {
    pub horizon_name: String,
    pub coverage_pct: f32,
    pub median_discordance_deg: f32,
    pub p75_discordance_deg: f32,
    pub median_above_dip_deg: f32,
    pub median_below_dip_deg: f32,
    pub median_ul_score: f32,
    #[serde(default)]
    pub p75_ul_score: f32,
    pub discordant_cell_pct: f32,
    pub suggested_kind: String,
    pub quality_score: f32,
    pub passed: bool,
    pub rejection_reasons: Vec<String>,
    pub diagnostics: Vec<String>,
}

/// Verify a candidate unconformity surface using strictly one-sided above vs. below physical
/// bedding normals (plus optional Wu & Hale 2015 `unconformity_likelihood` cube).
#[allow(clippy::too_many_arguments)]
pub fn verify_unconformity_oracle(
    horizon: &Horizon3D,
    seismic: &VolumeBrick,
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    unconformity_likelihood: Option<&VolumeBrick>,
    survey: &SurvInfo,
    min_discordance_deg: f32,
) -> UnconformityOracleReport {
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let total_cells = (horizon.n_il * horizon.n_xl).max(1);
    let coverage_pct = 100.0 * (horizon.pick_count() as f32) / (total_cells as f32);

    if n_il < 5 || n_xl < 5 || n_z < 16 || horizon.pick_count() < 8 {
        return UnconformityOracleReport {
            horizon_name: horizon.name.clone(),
            coverage_pct,
            median_discordance_deg: 0.0,
            p75_discordance_deg: 0.0,
            median_above_dip_deg: 0.0,
            median_below_dip_deg: 0.0,
            median_ul_score: 0.0,
            p75_ul_score: 0.0,
            discordant_cell_pct: 0.0,
            suggested_kind: "Conformable".into(),
            quality_score: 0.0,
            passed: false,
            rejection_reasons: vec!["Insufficient volume size or unconformity pick coverage.".into()],
            diagnostics: vec!["Insufficient data for unconformity oracle.".into()],
        };
    }

    let d_il = survey.il_step_meters();
    let d_xl = survey.xl_step_meters();
    let dz_m = survey.z_step_meters_nominal();
    let s_il = dz_m / d_il;
    let s_xl = dz_m / d_xl;

    let step_il = (n_il / 24).max(1);
    let step_xl = (n_xl / 24).max(1);
    let mut discs = Vec::new();
    let mut above_dips = Vec::new();
    let mut below_dips = Vec::new();
    let mut ul_scores = Vec::new();
    let mut discordant_hits = 0usize;

    for il in (2..n_il.saturating_sub(2)).step_by(step_il) {
        for xl in (2..n_xl.saturating_sub(2)).step_by(step_xl) {
            let Some(hz) = horizon.get(il, xl) else {
                continue;
            };
            if !hz.is_finite() {
                continue;
            }
            let zi = (hz.round() as usize).clamp(6, n_z.saturating_sub(7));
            let (mut ai_s, mut ax_s, mut ca) = (0.0f64, 0.0f64, 0.0f64);
            let (mut bi_s, mut bx_s, mut cb) = (0.0f64, 0.0f64, 0.0f64);
            for off in 2usize..=5 {
                let za = zi - off;
                let zb = zi + off;
                let (pai, pax) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (di.get(il, xl, za), dx.get(il, xl, za))
                } else {
                    local_seismic_bedding_dip(seismic, il, xl, za)
                };
                if pai.is_finite() && pax.is_finite() {
                    ai_s += pai as f64;
                    ax_s += pax as f64;
                    ca += 1.0;
                }
                let (pbi, pbx) = if let (Some(di), Some(dx)) = (dip_il, dip_xl) {
                    (di.get(il, xl, zb), dx.get(il, xl, zb))
                } else {
                    local_seismic_bedding_dip(seismic, il, xl, zb)
                };
                if pbi.is_finite() && pbx.is_finite() {
                    bi_s += pbi as f64;
                    bx_s += pbx as f64;
                    cb += 1.0;
                }
            }
            if ca < 1.0 || cb < 1.0 {
                continue;
            }
            let (pai, pax) = (ai_s / ca, ax_s / ca);
            let (pbi, pbx) = (bi_s / cb, bx_s / cb);

            let na_x = pai * s_il;
            let na_y = pax * s_xl;
            let na_l = (na_x * na_x + na_y * na_y + 1.0).sqrt();
            let na = [na_x / na_l, na_y / na_l, -1.0 / na_l];
            let dip_a_deg = (1.0 / na_l).clamp(0.0, 1.0).acos().to_degrees() as f32;

            let nb_x = pbi * s_il;
            let nb_y = pbx * s_xl;
            let nb_l = (nb_x * nb_x + nb_y * nb_y + 1.0).sqrt();
            let nb = [nb_x / nb_l, nb_y / nb_l, -1.0 / nb_l];
            let dip_b_deg = (1.0 / nb_l).clamp(0.0, 1.0).acos().to_degrees() as f32;

            let dot = (na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2])
                .abs()
                .clamp(0.0, 1.0);
            let disc_deg = dot.acos().to_degrees() as f32;
            discs.push(disc_deg);
            above_dips.push(dip_a_deg);
            below_dips.push(dip_b_deg);
            if disc_deg >= min_discordance_deg * 0.70 {
                discordant_hits += 1;
            }

            if let Some(ul) = unconformity_likelihood {
                let mut best_u = 0.0f32;
                for dz in -1isize..=1 {
                    let qz = (zi as isize + dz).clamp(0, n_z as isize - 1) as usize;
                    let v = ul.get(il, xl, qz);
                    if v.is_finite() && v > best_u {
                        best_u = v;
                    }
                }
                ul_scores.push(best_u);
            }
        }
    }

    if discs.len() < 4 {
        return UnconformityOracleReport {
            horizon_name: horizon.name.clone(),
            coverage_pct,
            median_discordance_deg: 0.0,
            p75_discordance_deg: 0.0,
            median_above_dip_deg: 0.0,
            median_below_dip_deg: 0.0,
            median_ul_score: 0.0,
            p75_ul_score: 0.0,
            discordant_cell_pct: 0.0,
            suggested_kind: "Conformable".into(),
            quality_score: 0.0,
            passed: false,
            rejection_reasons: vec!["Insufficient interior picked cells for unconformity audit.".into()],
            diagnostics: vec!["Too few interior cells.".into()],
        };
    }

    discs.sort_by(|a, b| a.total_cmp(b));
    above_dips.sort_by(|a, b| a.total_cmp(b));
    below_dips.sort_by(|a, b| a.total_cmp(b));
    ul_scores.sort_by(|a, b| a.total_cmp(b));

    let median_discordance_deg = discs[discs.len() / 2];
    let p75_discordance_deg = discs[(discs.len() * 3 / 4).min(discs.len() - 1)];
    let median_above_dip_deg = above_dips[above_dips.len() / 2];
    let median_below_dip_deg = below_dips[below_dips.len() / 2];
    let p75_above_dip_deg = above_dips[(above_dips.len() * 3 / 4).min(above_dips.len() - 1)];
    let p75_below_dip_deg = below_dips[(below_dips.len() * 3 / 4).min(below_dips.len() - 1)];
    let median_ul_score = if ul_scores.is_empty() {
        0.0
    } else {
        ul_scores[ul_scores.len() / 2]
    };
    let p75_ul_score = if ul_scores.is_empty() {
        0.0
    } else {
        ul_scores[(ul_scores.len() * 3 / 4).min(ul_scores.len() - 1)]
    };
    let discordant_cell_pct = 100.0 * (discordant_hits as f32) / (discs.len() as f32);

    let mut rejection_reasons = Vec::new();
    let min_disc = min_discordance_deg.clamp(2.5, 45.0);
    if coverage_pct < 10.0 {
        rejection_reasons.push(format!(
            "Coverage {:.1}% < 10.0% minimum for a regional unconformity surface.",
            coverage_pct
        ));
    }
    let ul_supports = unconformity_likelihood.is_some() && median_ul_score >= 0.28;
    let global_passes =
        (median_discordance_deg >= min_disc && discordant_cell_pct >= 40.0) || ul_supports;
    let localized_passes = p75_discordance_deg >= min_disc * 1.15
        && discordant_cell_pct >= 22.0
        && (unconformity_likelihood.is_none() || p75_ul_score >= 0.24);
    if !global_passes && !localized_passes {
        if median_discordance_deg < min_disc && p75_discordance_deg < min_disc * 1.15 {
            rejection_reasons.push(format!(
                "Above-vs-below dip discordance too low (med {:.1}° < {:.1}°, p75 {:.1}° < {:.1}°; resembles a conformable reflector).",
                median_discordance_deg,
                min_disc,
                p75_discordance_deg,
                min_disc * 1.15
            ));
        }
        if discordant_cell_pct < 22.0
            || (median_discordance_deg >= min_disc && discordant_cell_pct < 40.0)
        {
            rejection_reasons.push(format!(
                "Only {:.0}% of sampled cells exhibit angular discordance (need >= 40% globally or >= 22% with p75 >= {:.1}°).",
                discordant_cell_pct,
                min_disc * 1.15
            ));
        }
        if unconformity_likelihood.is_some()
            && median_ul_score < 0.28
            && p75_ul_score < 0.24
            && rejection_reasons.is_empty()
        {
            rejection_reasons.push(format!(
                "Unconformity likelihood too weak (med {:.2}, p75 {:.2} < 0.24).",
                median_ul_score, p75_ul_score
            ));
        }
        if rejection_reasons.is_empty() {
            rejection_reasons.push(format!(
                "Failed global (med {:.1}°, {:.0}% cells) and localized (p75 {:.1}°, p75 UL {:.2}) unconformity criteria.",
                median_discordance_deg, discordant_cell_pct, p75_discordance_deg, p75_ul_score
            ));
        }
    }

    let passed = rejection_reasons.is_empty();
    let suggested_kind = if !passed {
        "Conformable".to_string()
    } else if median_below_dip_deg >= median_above_dip_deg + 1.2
        || (!global_passes && p75_below_dip_deg >= p75_above_dip_deg + 1.2)
    {
        "ErosionalUnconformity".to_string()
    } else if median_above_dip_deg >= median_below_dip_deg + 1.2
        || (!global_passes && p75_above_dip_deg >= p75_below_dip_deg + 1.2)
    {
        "OnlapBase".to_string()
    } else {
        "ErosionalUnconformity".to_string()
    };

    let eff_disc = if global_passes {
        median_discordance_deg
    } else {
        median_discordance_deg.max(p75_discordance_deg * 0.78)
    };
    let eff_ul = if global_passes {
        median_ul_score
    } else {
        median_ul_score.max(p75_ul_score * 0.85)
    };
    let disc_sc = (eff_disc / (min_disc * 2.5)).clamp(0.0, 1.0);
    let cov_sc = (coverage_pct / 75.0).clamp(0.0, 1.0);
    let frac_sc = (discordant_cell_pct / 85.0).clamp(0.0, 1.0);
    let ul_sc = if unconformity_likelihood.is_some() {
        eff_ul.clamp(0.0, 1.0)
    } else {
        disc_sc
    };
    let quality_score = (0.35 * disc_sc + 0.25 * frac_sc + 0.25 * ul_sc + 0.15 * cov_sc)
        .clamp(0.0, 1.0);

    let mut diagnostics = Vec::new();
    if passed {
        let mode_note = if global_passes {
            "regional"
        } else {
            "localized angular truncation"
        };
        diagnostics.push(format!(
            "Verified {} ({mode_note}: med {:.1}°, p75 {:.1}°, above dip {:.1}° vs below dip {:.1}°, {:.0}% discordant cells, UL med={:.2}/p75={:.2}, cov={:.1}%).",
            suggested_kind,
            median_discordance_deg,
            p75_discordance_deg,
            median_above_dip_deg,
            median_below_dip_deg,
            discordant_cell_pct,
            median_ul_score,
            p75_ul_score,
            coverage_pct
        ));
    } else {
        diagnostics.extend(rejection_reasons.iter().cloned());
    }

    UnconformityOracleReport {
        horizon_name: horizon.name.clone(),
        coverage_pct,
        median_discordance_deg,
        p75_discordance_deg,
        median_above_dip_deg,
        median_below_dip_deg,
        median_ul_score,
        p75_ul_score,
        discordant_cell_pct,
        suggested_kind,
        quality_score,
        passed,
        rejection_reasons,
        diagnostics,
    }
}

/// Quantitative oracle report certifying whether a detected channel system & closed bank
/// polygon exhibit genuine bank-to-overbank attribute contrast, realistic geomorphology, and
/// freedom from inline/crossline acquisition footprint striping.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelOracleReport {
    pub channel_name: String,
    pub inside_mean_energy: f32,
    pub overbank_mean_energy: f32,
    pub bank_contrast_ratio: f32,
    pub aspect_ratio: f32,
    pub sinuosity: f32,
    pub azimuth_deg: f32,
    pub footprint_suspect: bool,
    pub closed_margin_vertices: usize,
    pub quality_score: f32,
    pub passed: bool,
    pub rejection_reasons: Vec<String>,
    pub diagnostics: Vec<String>,
}

/// Verify an extracted channel geobody + closed bank margin polygon on the flattened (or native)
/// attribute cube (`energy_vol`, e.g. Sweetness / RMS Envelope / Vesselness).
#[allow(clippy::too_many_arguments)]
pub fn verify_channel_oracle(
    channel_name: &str,
    geobody: &crate::geobody::Geobody3D,
    margin_polygon: &crate::polygon::Polygon3D,
    energy_vol: &VolumeBrick,
    aspect_ratio: f32,
    sinuosity: f32,
    azimuth_deg: f32,
) -> ChannelOracleReport {
    let (n_il, n_xl, n_z) = (
        energy_vol.layout.n_il,
        energy_vol.layout.n_xl,
        energy_vol.layout.n_z,
    );
    if geobody.voxels.is_empty() || n_il < 4 || n_xl < 4 || n_z < 2 {
        return ChannelOracleReport {
            channel_name: channel_name.to_string(),
            inside_mean_energy: 0.0,
            overbank_mean_energy: 0.0,
            bank_contrast_ratio: 1.0,
            aspect_ratio,
            sinuosity,
            azimuth_deg,
            footprint_suspect: false,
            closed_margin_vertices: margin_polygon.vertices.len(),
            quality_score: 0.0,
            passed: false,
            rejection_reasons: vec!["Empty channel geobody or volume.".into()],
            diagnostics: vec!["Insufficient channel voxels.".into()],
        };
    }

    // Build 2D footprint map `(il, xl) -> mean_z` for interior vs overbank halo comparison
    let mut inside_cells: std::collections::HashMap<(usize, usize), (f32, usize)> =
        std::collections::HashMap::new();
    let mut in_sum = 0.0f64;
    let mut in_cnt = 0usize;
    for [vi, vx, vz] in &geobody.voxels {
        let (il, xl, z) = (vi as usize, vx as usize, vz as usize);
        if il < n_il && xl < n_xl && z < n_z {
            let v = energy_vol.get(il, xl, z);
            if v.is_finite() {
                in_sum += v.abs() as f64;
                in_cnt += 1;
            }
            let e = inside_cells.entry((il, xl)).or_insert((0.0, 0));
            e.0 += z as f32;
            e.1 += 1;
        }
    }

    // Sample overbank halo 2..=4 traces outside channel banks at the exact same stratal Z!
    let mut halo_seen: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    let mut out_sum = 0.0f64;
    let mut out_cnt = 0usize;
    for (&(il, xl), &(z_sum, z_c)) in &inside_cells {
        let zm = ((z_sum / z_c.max(1) as f32).round() as usize).min(n_z - 1);
        for di in -4isize..=4 {
            for dx in -4isize..=4 {
                let d2 = di * di + dx * dx;
                if !(4..=16).contains(&d2) {
                    continue;
                }
                let ni = il as isize + di;
                let nx = xl as isize + dx;
                if ni < 0 || nx < 0 || (ni as usize) >= n_il || (nx as usize) >= n_xl {
                    continue;
                }
                let key = (ni as usize, nx as usize);
                if inside_cells.contains_key(&key) || !halo_seen.insert(key) {
                    continue;
                }
                let v = energy_vol.get(key.0, key.1, zm);
                if v.is_finite() {
                    out_sum += v.abs() as f64;
                    out_cnt += 1;
                }
            }
        }
    }

    let inside_mean = (in_sum / in_cnt.max(1) as f64) as f32;
    let overbank_mean = (out_sum / out_cnt.max(1) as f64) as f32;
    let contrast = if overbank_mean > 1e-6 {
        inside_mean / overbank_mean
    } else if inside_mean > 1e-6 {
        2.5
    } else {
        1.0
    };

    // Footprint suspect: dead-straight (sinuosity < 1.03) locked strictly to 0° or 90° (±3.5°)
    let az_mod = azimuth_deg.rem_euclid(180.0);
    let near_axis = az_mod <= 3.5 || (180.0 - az_mod) <= 3.5 || (az_mod - 90.0).abs() <= 3.5;
    let footprint_suspect = near_axis && sinuosity < 1.03;

    let mut rejection_reasons = Vec::new();
    if contrast < 1.18 {
        rejection_reasons.push(format!(
            "Weak bank-to-overbank contrast ({contrast:.2}x < 1.18x); resembles flat sheet noise."
        ));
    }
    if aspect_ratio < 1.8 {
        rejection_reasons.push(format!(
            "Low planform elongation (aspect {aspect_ratio:.2}:1 < 1.8:1); resembles circular mound/blob."
        ));
    }
    if !margin_polygon.closed || margin_polygon.vertices.len() < 4 {
        rejection_reasons.push("Closed channel bank margin polygon has < 4 vertices.".into());
    }
    if footprint_suspect {
        rejection_reasons.push(format!(
            "Straight axis-aligned trend (az={az_mod:.1}°, sinuosity={sinuosity:.2}); suspected acquisition footprint."
        ));
    }

    let passed = rejection_reasons.is_empty();
    let c_sc = ((contrast - 1.0) / 1.5).clamp(0.0, 1.0);
    let a_sc = ((aspect_ratio - 1.5) / 4.0).clamp(0.0, 1.0);
    let s_sc = ((sinuosity - 1.0) / 0.5).clamp(0.0, 1.0);
    let fp_pen = if footprint_suspect { 0.35 } else { 0.0 };
    let quality_score = (0.45 * c_sc + 0.35 * a_sc + 0.20 * s_sc - fp_pen).clamp(0.0, 1.0);

    let diagnostics = if passed {
        vec![format!(
            "Verified channel '{}' (bank contrast {:.2}x, aspect {:.1}:1, sinuosity {:.2}, az {:.0}°, {} margin vertices).",
            channel_name,
            contrast,
            aspect_ratio,
            sinuosity,
            az_mod,
            margin_polygon.vertices.len()
        )]
    } else {
        rejection_reasons.clone()
    };

    ChannelOracleReport {
        channel_name: channel_name.to_string(),
        inside_mean_energy: inside_mean,
        overbank_mean_energy: overbank_mean,
        bank_contrast_ratio: contrast,
        aspect_ratio,
        sinuosity,
        azimuth_deg: az_mod,
        footprint_suspect,
        closed_margin_vertices: margin_polygon.vertices.len(),
        quality_score,
        passed,
        rejection_reasons,
        diagnostics,
    }
}

/// Global Structural & Stratigraphic Framework Oracle report cross-validating all faults,
/// all horizons, all fault-horizon cutoffs, cross-fault waveform ties, and age ordering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratigraphicFrameworkOracleReport {
    pub fault_reports: Vec<FaultOracleReport>,
    pub horizon_reports: Vec<HorizonOracleReport>,
    pub cross_fault_correlations: Vec<CrossFaultHorizonCorrelation>,
    pub faults_passed: usize,
    pub faults_total: usize,
    pub horizons_passed: usize,
    pub horizons_total: usize,
    pub framework_score: f32,
    pub passed: bool,
    pub contradictions: Vec<String>,
    pub warnings: Vec<String>,
}

/// Run the global **Structural & Stratigraphic Framework Consistency Oracle** across all
/// interpreted faults, horizons, and wells.
#[allow(clippy::too_many_arguments)]
pub fn verify_stratigraphic_framework_oracle(
    faults: &[crate::fault::FaultSurface],
    horizons: &[Horizon3D],
    seismic: &VolumeBrick,
    dip_il: Option<&VolumeBrick>,
    dip_xl: Option<&VolumeBrick>,
    survey: &SurvInfo,
    wells: &[WellBore],
) -> StratigraphicFrameworkOracleReport {
    let mut fault_reports = Vec::with_capacity(faults.len());
    let mut contradictions = Vec::new();
    let mut warnings = Vec::new();

    for flt in faults {
        let rep = verify_fault_oracle(flt, seismic, dip_il, dip_xl, survey, horizons, 28.0, 22.0);
        if !rep.passed {
            contradictions.push(format!(
                "Fault '{}' failed bedding-separation / integrity oracle: {}",
                flt.name,
                rep.rejection_reasons.join("; ")
            ));
        }
        if !rep.consistent_kinematics {
            warnings.push(format!(
                "Fault '{}' shows mixed normal/reverse throw across intersected horizons — verify inversion vs mis-correlation.",
                flt.name
            ));
        }
        fault_reports.push(rep);
    }

    let mut horizon_reports = Vec::with_capacity(horizons.len());
    for (i, h) in horizons.iter().enumerate() {
        let others: Vec<Horizon3D> = horizons
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, o)| o.clone())
            .collect();
        let rep = verify_horizon_oracle(h, seismic, survey, wells, &others);
        if !rep.stratigraphic_crossings.is_empty() {
            contradictions.push(format!(
                "Horizon '{}' crosses other surface(s): {:?}",
                h.name, rep.stratigraphic_crossings
            ));
        }
        if !rep.passed {
            warnings.push(format!(
                "Horizon '{}' failed integrity oracle (r={:.2}, cov={:.1}%).",
                h.name, rep.mean_neighbor_corr, rep.coverage_pct
            ));
        }
        horizon_reports.push(rep);
    }

    // Cross-fault horizon waveform correlation across every (fault, horizon) cutoff
    let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
    let mut cross_fault_correlations = Vec::new();
    let mut wf = [0.0f32; 13];
    let mut wh = [0.0f32; 13];

    for flt in faults {
        for h in horizons {
            if let Some(cut) = crate::fault::intersect_fault_with_horizon(flt, h, survey) {
                let mut pair_corrs = Vec::new();
                let n_pairs = cut.footwall_cutoff.len().min(cut.hangingwall_cutoff.len());
                for k in 0..n_pairs {
                    let fw = cut.footwall_cutoff[k];
                    let hw = cut.hangingwall_cutoff[k];
                    let fi = (fw[0].round() as isize).clamp(0, n_il as isize - 1) as usize;
                    let fx = (fw[1].round() as isize).clamp(0, n_xl as isize - 1) as usize;
                    let hi = (hw[0].round() as isize).clamp(0, n_il as isize - 1) as usize;
                    let hx = (hw[1].round() as isize).clamp(0, n_xl as isize - 1) as usize;
                    if fw[2] < 6.0
                        || fw[2] > (n_z.saturating_sub(7)) as f32
                        || hw[2] < 6.0
                        || hw[2] > (n_z.saturating_sub(7)) as f32
                    {
                        continue;
                    }
                    let tf = seismic.trace(fi, fx);
                    let th = seismic.trace(hi, hx);
                    for s in 0..13 {
                        let off = s as f32 - 6.0;
                        wf[s] = sample_trace_linear_oracle(tf, fw[2] + off);
                        wh[s] = sample_trace_linear_oracle(th, hw[2] + off);
                    }
                    pair_corrs.push(pearson_corr(&wf, &wh));
                }
                let med_r = if pair_corrs.is_empty() {
                    1.0
                } else {
                    pair_corrs.sort_by(|a, b| a.total_cmp(b));
                    pair_corrs[pair_corrs.len() / 2]
                };
                let consistent = med_r >= 0.45;
                if !consistent && !pair_corrs.is_empty() {
                    warnings.push(format!(
                        "Low cross-fault waveform tie (r={med_r:.2}) for horizon '{}' across fault '{}' (throw {:.1} {}) — check hanging-wall correlation.",
                        h.name,
                        flt.name,
                        cut.mean_throw_z,
                        survey.z_domain.unit_label()
                    ));
                }
                cross_fault_correlations.push(CrossFaultHorizonCorrelation {
                    fault_name: flt.name.clone(),
                    horizon_name: h.name.clone(),
                    fault_style: cut.fault_style,
                    mean_throw_z: cut.mean_throw_z,
                    mean_heave_m: cut.mean_heave_m,
                    cross_block_waveform_corr: med_r,
                    consistent,
                });
            }
        }
    }

    let faults_passed = fault_reports.iter().filter(|r| r.passed).count();
    let horizons_passed = horizon_reports.iter().filter(|r| r.passed).count();
    let f_score = if fault_reports.is_empty() {
        1.0
    } else {
        fault_reports.iter().map(|r| r.quality_score).sum::<f32>() / fault_reports.len() as f32
    };
    let h_score = if horizon_reports.is_empty() {
        1.0
    } else {
        horizon_reports.iter().map(|r| r.quality_score).sum::<f32>() / horizon_reports.len() as f32
    };
    let cut_score = if cross_fault_correlations.is_empty() {
        1.0
    } else {
        cross_fault_correlations
            .iter()
            .map(|c| c.cross_block_waveform_corr.clamp(0.0, 1.0))
            .sum::<f32>()
            / cross_fault_correlations.len() as f32
    };
    let framework_score = (0.40 * h_score + 0.35 * f_score + 0.25 * cut_score
        - (contradictions.len() as f32 * 0.15))
        .clamp(0.0, 1.0);
    let passed = contradictions.is_empty()
        && faults_passed == fault_reports.len()
        && horizons_passed == horizon_reports.len();

    StratigraphicFrameworkOracleReport {
        fault_reports,
        horizon_reports,
        cross_fault_correlations,
        faults_passed,
        faults_total: faults.len(),
        horizons_passed,
        horizons_total: horizons.len(),
        framework_score,
        passed,
        contradictions,
        warnings,
    }
}

// =================================================================================================
// Automated Visual & Geometric Critique Suite (VLM-Ready Flaw Detector + Surgical Fix Proposals)
// =================================================================================================

/// Per-horizon geometric smoothness & cycle-skip spike audit metric.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HorizonRoughnessMetric {
    pub horizon_name: String,
    pub pick_count: usize,
    pub mean_abs_laplacian_samples: f32,
    pub p95_abs_step_samples: f32,
    pub cycle_jump_spike_cells: usize,
    pub staircase_index: f32,
}

/// Actionable surgical repair proposal emitted by [`run_visual_critique_audit`], ready for either
/// autonomous agent execution or human/VLM visual verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurgicalFixProposal {
    pub flaw_kind: String,
    pub severity: String,
    pub object_name: String,
    pub description: String,
    pub focus_grid: [usize; 3],
    pub roi_bounds: Option<[usize; 6]>,
    pub recommended_tool: String,
    pub recommended_args: serde_json::Value,
}

/// Structured visual-geometric interpretation critique report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualCritiqueReport {
    pub visual_quality_score: f32,
    pub passed: bool,
    pub flaw_count: usize,
    pub high_severity_count: usize,
    pub horizon_metrics: Vec<HorizonRoughnessMetric>,
    pub proposals: Vec<SurgicalFixProposal>,
    pub primary_hotspot: Option<[usize; 3]>,
    pub vlm_prompt_context: String,
}

/// Audit interpreted horizons, faults, polygons, and geobodies for subtle visual/geometric flaws
/// missed by global scalar metrics (horizon staircases, localized cycle-jump spikes away from
/// faults, detached tiny fault fragments, unclosed/degenerate polygons) and emit ready-to-run
/// [`SurgicalFixProposal`] actions + a structured VLM visual critique context brief.
pub fn run_visual_critique_audit(
    horizons: &[Horizon3D],
    faults: &[crate::fault::FaultSurface],
    polygons: &[crate::polygon::Polygon3D],
    geobodies: &[crate::geobody::Geobody3D],
    survey: &SurvInfo,
) -> VisualCritiqueReport {
    let (n_il, n_xl, n_z) = (survey.n_il().max(1), survey.n_xl().max(1), survey.n_z().max(1));
    let mut horizon_metrics = Vec::with_capacity(horizons.len());
    let mut proposals = Vec::new();
    let mut penalties = 0.0f32;

    // Build a quick 2D fault proximity mask (radius 2 cells) so genuine fault throws are NEVER
    // misflagged as horizon cycle-skip spikes!
    let mut near_fault = vec![false; n_il * n_xl];
    for flt in faults {
        for st in &flt.sticks {
            for pt in &st.points {
                let ci = (pt[0].round() as isize).clamp(0, n_il as isize - 1);
                let cx = (pt[1].round() as isize).clamp(0, n_xl as isize - 1);
                for di in -2isize..=2 {
                    for dx in -2isize..=2 {
                        let ii = (ci + di).clamp(0, n_il as isize - 1) as usize;
                        let xx = (cx + dx).clamp(0, n_xl as isize - 1) as usize;
                        near_fault[ii * n_xl + xx] = true;
                    }
                }
            }
        }
    }

    for h in horizons {
        let picks = h.pick_count();
        if picks < 16 || h.n_il < 4 || h.n_xl < 4 {
            continue;
        }
        let mut laps: Vec<f32> = Vec::with_capacity(picks);
        let mut steps: Vec<f32> = Vec::with_capacity(picks);
        let mut spike_coords: Vec<(usize, usize, usize, f32)> = Vec::new();
        let mut sum_lap = 0.0f64;

        let margin_i = if h.n_il >= 16 { 3 } else { 1 };
        let margin_x = if h.n_xl >= 16 { 3 } else { 1 };
        for il in margin_i..(h.n_il - margin_i) {
            for xl in margin_x..(h.n_xl - margin_x) {
                let Some(z0) = h.get(il, xl) else { continue };
                let (Some(zm_i), Some(zp_i), Some(zm_x), Some(zp_x)) = (
                    h.get(il - 1, xl),
                    h.get(il + 1, xl),
                    h.get(il, xl - 1),
                    h.get(il, xl + 1),
                ) else {
                    continue;
                };
                if il < n_il && xl < n_xl && near_fault[il * n_xl + xl] {
                    continue;
                }
                let nb_mean = 0.25 * (zm_i + zp_i + zm_x + zp_x);
                let lap = (z0 - nb_mean).abs();
                let max_step = (z0 - zm_i)
                    .abs()
                    .max((z0 - zp_i).abs())
                    .max((z0 - zm_x).abs())
                    .max((z0 - zp_x).abs());
                laps.push(lap);
                steps.push(max_step);
                sum_lap += lap as f64;
                if lap > 2.25 {
                    spike_coords.push((il, xl, z0.round().clamp(0.0, (n_z - 1) as f32) as usize, lap));
                }
            }
        }

        let mean_lap = if !laps.is_empty() {
            (sum_lap / laps.len() as f64) as f32
        } else {
            0.0
        };
        let p95_step = if !steps.is_empty() {
            steps.sort_by(|a, b| a.total_cmp(b));
            steps[((steps.len() as f32 * 0.95) as usize).min(steps.len() - 1)]
        } else {
            0.0
        };
        // Adaptive spike check: also catch isolated > max(2.25, 5*mean_lap) spikes
        let spike_thr = (mean_lap * 5.0).max(2.25);
        spike_coords.retain(|s| s.3 >= spike_thr);
        let spike_cells = spike_coords.len();
        let staircase_index = (mean_lap * 2.5 + (p95_step - 1.5).max(0.0) * 0.35).clamp(0.0, 10.0);

        if !spike_coords.is_empty() {
            // Cluster around worst spike for tight surgical ROI re-tracking proposal
            spike_coords.sort_by(|a, b| b.3.total_cmp(&a.3));
            let (wi, wx, wz, worst_lap) = spike_coords[0];
            let pad_i = (h.n_il / 10).clamp(6, 24);
            let pad_x = (h.n_xl / 10).clamp(6, 24);
            let il_min = wi.saturating_sub(pad_i);
            let il_max = (wi + pad_i).min(h.n_il - 1);
            let xl_min = wx.saturating_sub(pad_x);
            let xl_max = (wx + pad_x).min(h.n_xl - 1);
            let severity = if worst_lap >= 4.0 || spike_cells >= 20 {
                penalties += 12.0;
                "high"
            } else {
                penalties += 6.0;
                "medium"
            };
            proposals.push(SurgicalFixProposal {
                flaw_kind: "cycle_jump_spike".into(),
                severity: severity.into(),
                object_name: h.name.clone(),
                description: format!(
                    "Detected {} localized cycle-jump spike cell(s) away from faults on '{}' (peak |∇²z|={:.1} samp at IL {}, XL {})",
                    spike_cells,
                    h.name,
                    worst_lap,
                    survey.inline.value_at(wi),
                    survey.crossline.value_at(wx)
                ),
                focus_grid: [wi, wx, wz],
                roi_bounds: Some([
                    il_min,
                    il_max,
                    xl_min,
                    xl_max,
                    wz.saturating_sub(12),
                    (wz + 12).min(n_z - 1),
                ]),
                recommended_tool: "seistect_retrack_horizon_roi".into(),
                recommended_args: serde_json::json!({
                    "horizon_name": h.name,
                    "il_min": il_min,
                    "il_max": il_max,
                    "xl_min": xl_min,
                    "xl_max": xl_max,
                    "respect_faults": true,
                    "feather_border": 3
                }),
            });
        } else if staircase_index >= 1.35 {
            penalties += 7.0;
            let ci = h.n_il / 2;
            let cx = h.n_xl / 2;
            let cz = h.get(ci, cx).unwrap_or((n_z / 2) as f32).round() as usize;
            proposals.push(SurgicalFixProposal {
                flaw_kind: "horizon_staircase".into(),
                severity: "medium".into(),
                object_name: h.name.clone(),
                description: format!(
                    "Elevated staircase roughness on '{}' (staircase_index={:.2}, mean |∇²z|={:.2} samp) — fault-aware smoothing recommended",
                    h.name, staircase_index, mean_lap
                ),
                focus_grid: [ci, cx, cz.min(n_z - 1)],
                roi_bounds: None,
                recommended_tool: "seistect_run_operator".into(),
                recommended_args: serde_json::json!({
                    "operator_id": "seis.surface.fault_smooth",
                    "horizon_name": h.name,
                    "params": { "iterations": 16, "alpha": 0.25 }
                }),
            });
        }

        horizon_metrics.push(HorizonRoughnessMetric {
            horizon_name: h.name.clone(),
            pick_count: picks,
            mean_abs_laplacian_samples: mean_lap,
            p95_abs_step_samples: p95_step,
            cycle_jump_spike_cells: spike_cells,
            staircase_index,
        });
    }

    // Audit faults for tiny detached/orphan fragments (< 2 sticks or < 4 total picks)
    for flt in faults {
        let total_pts: usize = flt.sticks.iter().map(|s| s.points.len()).sum();
        if flt.sticks.len() < 2 || total_pts < 4 {
            penalties += 5.0;
            let focus = flt
                .sticks
                .first()
                .and_then(|s| s.points.first())
                .map(|p| {
                    [
                        (p[0].round() as usize).min(n_il - 1),
                        (p[1].round() as usize).min(n_xl - 1),
                        (p[2].round() as usize).min(n_z - 1),
                    ]
                })
                .unwrap_or([n_il / 2, n_xl / 2, n_z / 2]);
            proposals.push(SurgicalFixProposal {
                flaw_kind: "orphan_fault_fragment".into(),
                severity: "low".into(),
                object_name: flt.name.clone(),
                description: format!(
                    "Fault '{}' has only {} stick(s) / {} point(s) — verify whether real fault tip or noise fragment",
                    flt.name,
                    flt.sticks.len(),
                    total_pts
                ),
                focus_grid: focus,
                roi_bounds: None,
                recommended_tool: "seistect_highlight_structures".into(),
                recommended_args: serde_json::json!({
                    "structure_names": [flt.name],
                    "focus": true
                }),
            });
        }
    }

    // Audit polygons for unclosed channel margins or degenerate < 3 vertex polygons
    // (open channel centerlines / thalwegs are intentionally open polylines!)
    for poly in polygons {
        let name_lc = poly.name.to_ascii_lowercase();
        let is_centerline = name_lc.contains("thalweg")
            || name_lc.contains("axis")
            || name_lc.contains("centerline");
        if poly.vertices.len() < 3
            || (!poly.closed
                && !is_centerline
                && poly.category.to_ascii_lowercase().contains("channel"))
        {
            penalties += 6.0;
            let focus = poly
                .vertices
                .first()
                .map(|p| {
                    [
                        (p[0].round() as usize).min(n_il - 1),
                        (p[1].round() as usize).min(n_xl - 1),
                        (p[2].round() as usize).min(n_z - 1),
                    ]
                })
                .unwrap_or([n_il / 2, n_xl / 2, n_z / 2]);
            proposals.push(SurgicalFixProposal {
                flaw_kind: "degenerate_or_open_polygon".into(),
                severity: "medium".into(),
                object_name: poly.name.clone(),
                description: format!(
                    "Polygon '{}' ({}, {} vertices, closed={}) is open or degenerate",
                    poly.name,
                    poly.category,
                    poly.vertices.len(),
                    poly.closed
                ),
                focus_grid: focus,
                roi_bounds: None,
                recommended_tool: "seistect_manage_polygon".into(),
                recommended_args: serde_json::json!({
                    "action": "close",
                    "name": poly.name
                }),
            });
        }
    }

    let high_severity_count = proposals.iter().filter(|p| p.severity == "high").count();
    let visual_quality_score = (100.0 - penalties).clamp(0.0, 100.0);
    let passed = high_severity_count == 0 && visual_quality_score >= 70.0;
    let primary_hotspot = proposals
        .iter()
        .find(|p| p.severity == "high")
        .or_else(|| proposals.first())
        .map(|p| p.focus_grid);

    let vlm_prompt_context = format!(
        "Visual Critique Dossier for '{}' ({}x{}x{}): {} horizons, {} faults, {} polygons, {} geobodies. \
         Geometric Visual Score = {:.1}/100 ({} flaw(s), {} high-severity). \
         Inspect the attached 2x2 contact sheet (Inline hotspot, Crossline hotspot, 3D Clean, 3D Structural) \
         for staircase horizons, cycle skips, detached fault tips, or geobody leakage, then execute any confirmed surgical fixes.",
        survey.name,
        n_il,
        n_xl,
        n_z,
        horizons.len(),
        faults.len(),
        polygons.len(),
        geobodies.len(),
        visual_quality_score,
        proposals.len(),
        high_severity_count
    );

    VisualCritiqueReport {
        visual_quality_score,
        passed,
        flaw_count: proposals.len(),
        high_severity_count,
        horizon_metrics,
        proposals,
        primary_hotspot,
        vlm_prompt_context,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::well::generate_synthetic_well;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn visual_critique_audit_pinpoints_cycle_jump_spike_with_surgical_retrack_proposal() {
        let survey = SurvInfo {
            name: "CritiqueTest".into(),
            inline: RangeStep::new(100, 131, 1),
            crossline: RangeStep::new(200, 231, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut h = Horizon3D::new("Target_Horizon", 32, 32, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..32 {
            for xl in 0..32 {
                h.set(il, xl, 30.0 + 0.05 * il as f32);
            }
        }
        // Inject a localized 6-sample cycle-skip spike at (16, 18)
        h.set(16, 18, 37.0);
        let rep = run_visual_critique_audit(&[h], &[], &[], &[], &survey);
        assert_eq!(rep.high_severity_count, 1);
        assert!(!rep.passed);
        assert_eq!(rep.proposals[0].flaw_kind, "cycle_jump_spike");
        assert_eq!(rep.proposals[0].recommended_tool, "seistect_retrack_horizon_roi");
        assert_eq!(rep.proposals[0].focus_grid[0], 16);
        assert_eq!(rep.proposals[0].focus_grid[1], 18);
    }

    #[test]
    fn oracles_verify_horizon_well_tie_and_rgt() {
        let survey = SurvInfo {
            name: "OracleTest".into(),
            inline: RangeStep::new(100, 111, 1),
            crossline: RangeStep::new(200, 211, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut seis = VolumeBrick::zeros(12, 12, 64);
        let mut rgt = VolumeBrick::zeros(12, 12, 64);
        let mut h = Horizon3D::new("Top", 12, 12, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..12 {
            for xl in 0..12 {
                let z0 = 24.0 + 0.2 * il as f32;
                h.set(il, xl, z0);
                for z in 0..64 {
                    let dz = z as f32 - z0;
                    seis.set(il, xl, z, (dz * 0.6).cos() * (-(dz * dz) / 40.0).exp());
                    rgt.set(il, xl, z, (z as f32 - 0.2 * il as f32) * 4.0);
                }
            }
        }
        let well = generate_synthetic_well(&survey);
        let h_rep = verify_horizon_oracle(&h, &seis, &survey, &[well.clone()], &[]);
        assert!(h_rep.passed, "clean planar horizon should pass: {:?}", h_rep);
        assert!(h_rep.mean_neighbor_corr > 0.9);
        assert_eq!(h_rep.well_misties.len(), 1);

        let rgt_rep = verify_rgt_oracle(&rgt, &[h], &survey);
        assert!(rgt_rep.passed);
        assert!(rgt_rep.monotonicity_violation_pct < 0.01);
        assert!(rgt_rep.horizon_flatness_std_z[0].1 < 0.5);

        let td = TimeDepthTable::constant_velocity(0.0, 2000.0, 2000.0);
        assert!((td.depth_to_twt_ms(1000.0) - 1000.0).abs() < 1e-3);
        assert!((td.twt_ms_to_depth_m(1000.0) - 1000.0).abs() < 1e-3);

        let tie = compute_well_tie_oracle(&well, &seis, &survey, 28.0);
        assert!(tie.samples_used > 20);
        assert_eq!(tie.synthetic_trace.len(), 64);

        // Verify 1D frequency-sweep forward modeling
        let sweep = run_frequency_sweep_forward_model(&well, &seis, &survey, 15.0, 45.0, 5.0, Some(24), 8);
        assert_eq!(sweep.steps.len(), 7);
        assert!(sweep.optimal_tie_freq_hz >= 15.0 && sweep.optimal_tie_freq_hz <= 45.0);

        // Verify QC Stop-Gate catches collinear attributes (r ~ 1.0) & checks stability
        let m1 = HorizonAttributeMap::from_grid(
            "RMS",
            "amp",
            4,
            4,
            (0..16).map(|i| i as f32 * 0.5 + 1.0).collect(),
            false,
        );
        let m2 = HorizonAttributeMap::from_grid(
            "RI_dup",
            "amp",
            4,
            4,
            (0..16).map(|i| i as f32 * 1.0 + 2.0).collect(),
            false,
        );
        let m3 = HorizonAttributeMap::from_grid(
            "Curv",
            "k",
            4,
            4,
            (0..16).map(|i| ((i as f32) * 1.3).sin()).collect(),
            true,
        );
        let stab = verify_slice_parameter_stability("GSD ±2 Hz", &m1, &m2, &m1, 0.75);
        assert!(stab.stable);
        let gate = evaluate_attribute_qc_stop_gate(&[("RMS", &m1), ("RI_dup", &m2), ("Curv", &m3)], 0.90, Some(stab));
        assert!(gate.passed);
        assert_eq!(gate.redundant_pairs.len(), 1);
        assert_eq!(gate.pruned_redundant_attributes, vec!["RI_dup"]);
        assert_eq!(gate.retained_attributes, vec!["RMS", "Curv"]);
    }

    #[test]
    fn streaming_horizon_rgt_and_store_oracle_match_in_memory() {
        let survey = SurvInfo {
            name: "StreamRgtTest".into(),
            inline: RangeStep::new(100, 123, 1),
            crossline: RangeStep::new(200, 219, 1),
            z: ZRange::new(0.0, 4.0, 48),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut seis = VolumeBrick::zeros(24, 20, 48);
        let mut h = Horizon3D::new("TopSand", 24, 20, [1.0, 0.8, 0.2, 1.0]);
        for il in 0..24 {
            for xl in 0..20 {
                let hz = 20.0 + 0.15 * il as f32 - 0.1 * xl as f32;
                h.set(il, xl, hz);
                for z in 0..48 {
                    let dz = z as f32 - hz;
                    seis.set(il, xl, z, (-0.15 * dz * dz).exp());
                }
            }
        }
        let store = seis_io::InMemoryVolume::new(survey.clone(), seis);
        let base = std::env::temp_dir().join(format!("seistect_rgt_stream_{}", std::process::id()));
        let flat_path = base.with_extension("flat.sbrk");
        let rgt_path = base.with_extension("rgt.sbrk");
        let prog = AtomicU32::new(0);
        let cancel = AtomicBool::new(false);

        let res = build_horizon_rgt_to_sbrk(
            &store,
            &h,
            &[h.clone()],
            &flat_path,
            &rgt_path,
            16,
            Some(&cancel),
            Some(&prog),
        )
        .expect("streaming build_horizon_rgt_to_sbrk");
        assert_eq!(prog.load(Ordering::Relaxed), 100);
        assert!(res.report.passed);
        assert!(res.report.monotonicity_violation_pct < 0.01);

        let rgt_full = res.rgt.read_brick(survey.full_sampling());
        let in_mem_rep = verify_rgt_oracle(&rgt_full, &[h.clone()], &survey);
        assert!(
            (res.report.quality_score - in_mem_rep.quality_score).abs() < 1e-4,
            "inline vs in-memory oracle mismatch"
        );

        let prog2 = AtomicU32::new(0);
        let store_rep =
            verify_rgt_oracle_store(&res.rgt, &[h.clone()], Some(&cancel), Some(&prog2))
                .expect("streaming verify_rgt_oracle_store");
        assert_eq!(prog2.load(Ordering::Relaxed), 100);
        assert!(
            (store_rep.quality_score - in_mem_rep.quality_score).abs() < 1e-4,
            "store vs in-memory oracle mismatch"
        );

        // Verify cancellation aborts cleanly without leaving temp files behind
        let cancel_now = AtomicBool::new(true);
        let flat_cancel = base.with_extension("flat_cancel.sbrk");
        let rgt_cancel = base.with_extension("rgt_cancel.sbrk");
        let err = build_horizon_rgt_to_sbrk(
            &store,
            &h,
            &[h.clone()],
            &flat_cancel,
            &rgt_cancel,
            16,
            Some(&cancel_now),
            None,
        );
        assert!(err.is_err());
        assert!(!flat_cancel.exists());
        assert!(!rgt_cancel.exists());

        drop(res);
        let _ = std::fs::remove_file(&flat_path);
        let _ = std::fs::remove_file(&rgt_path);
    }

    #[test]
    fn fault_oracle_covariant_pca_handles_heavily_anisotropic_strided_grid() {
        // Heavily anisotropic Poseidon-like recon grid: d_il=200m, d_xl=175m, dz=12ms (16.7:1 aspect!)
        let (n_il, n_xl, n_z) = (32, 32, 64);
        let survey = SurvInfo {
            name: "AnisoReconTest".into(),
            inline: RangeStep::new(100, 100 + (n_il as i32 - 1) * 8, 8),
            crossline: RangeStep::new(200, 200 + (n_xl as i32 - 1) * 7, 7),
            z: ZRange::new(0.0, 12.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 200.0,
            crossline_bin_size: 175.0,
            azimuth_deg: 0.0,
        };

        // 1. Steep 65° fault striking along IL, dipping in +XL over z_span = 14 samples (z = 22..36).
        // Physical dip = 65° -> d_xl_per_z = (dz_m / tan(65°)) / d_xl.
        let d_xl_m = survey.xl_step_meters() as f32;
        let dz_m = survey.z_step_meters_nominal() as f32;
        let dip_65_slope_xl_per_z = (dz_m / 65.0f32.to_radians().tan()) / d_xl_m;
        let xl_fault_at = |z: f32| -> f32 { 15.0 + dip_65_slope_xl_per_z * (z - 22.0) };

        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let throw_samples = 6.0f32;
        let ricker = |dz: f32| -> f32 {
            let u = dz / 2.0;
            (1.0 - 2.0 * u * u) * (-(u * u)).exp()
        };
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let shift = if (xl as f32) > xl_fault_at(zf) {
                        throw_samples
                    } else {
                        0.0
                    };
                    let mut val = 0.0f32;
                    for &zb in &[18.0f32, 28.0, 38.0, 48.0] {
                        val += ricker(zf - (zb + shift));
                    }
                    seis.set(il, xl, z, val);
                    dip_il.set(il, xl, z, 0.0);
                    dip_xl.set(il, xl, z, 0.0);
                }
            }
        }

        // Build steep 65° fault surface with realistic ±0.35-cell lateral recon jitter across sticks!
        // (Old physical-space PCA swapped the smallest eigenvector to Z here and reported dip ~ 5°!)
        let mut steep_fault = crate::fault::FaultSurface::new("Steep65Fault", [1.0, 0.2, 0.2, 1.0]);
        for (si, &il) in [6.0f32, 11.0, 16.0, 21.0, 26.0].iter().enumerate() {
            let jitter = if si % 2 == 0 { 0.35 } else { -0.35 };
            steep_fault.sticks.push(crate::fault::FaultStick {
                points: vec![
                    [il, xl_fault_at(22.0) + jitter, 22.0],
                    [il, xl_fault_at(29.0) - jitter * 0.3, 29.0],
                    [il, xl_fault_at(36.0) + jitter, 36.0],
                ],
            });
        }
        let steep_rep = verify_fault_oracle(
            &steep_fault,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            &survey,
            &[],
            28.0,
            24.0,
        );
        assert!(
            steep_rep.passed,
            "65° fault on anisotropic 200x175x12 grid MUST pass fault oracle: {:?}",
            steep_rep
        );
        assert!(
            (steep_rep.fault_dip_deg - 65.0).abs() < 8.0,
            "expected fault_dip_deg ≈ 65° (NOT ~5° axis-swap!), got {:.1}°",
            steep_rep.fault_dip_deg
        );

        // 2. 10° dipping reflector on the EXACT SAME heavily anisotropic grid MUST STILL be rejected!
        // Physical dip = 10° -> dz_per_xl = tan(10°) * d_xl / dz_m.
        let dz_per_xl_10 = 10.0f32.to_radians().tan() * d_xl_m / dz_m;
        let mut seis_bed = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl_bed = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    let zf = z as f32;
                    let mut val = 0.0f32;
                    for &z0 in &[16.0f32, 30.0, 44.0] {
                        let zb = z0 + dz_per_xl_10 * (xl as f32 - 16.0);
                        val += ricker(zf - zb);
                    }
                    seis_bed.set(il, xl, z, val);
                    dip_xl_bed.set(il, xl, z, dz_per_xl_10);
                }
            }
        }
        let mut bed_fault = crate::fault::FaultSurface::new("DippingBed10", [1.0, 0.5, 0.0, 1.0]);
        for &il in &[6.0f32, 14.0, 22.0, 28.0] {
            bed_fault.sticks.push(crate::fault::FaultStick {
                points: vec![
                    [il, 11.0, 30.0 + dz_per_xl_10 * (11.0 - 16.0)],
                    [il, 16.0, 30.0],
                    [il, 21.0, 30.0 + dz_per_xl_10 * (21.0 - 16.0)],
                ],
            });
        }
        let bed_rep = verify_fault_oracle(
            &bed_fault,
            &seis_bed,
            Some(&dip_il),
            Some(&dip_xl_bed),
            &survey,
            &[],
            28.0,
            24.0,
        );
        assert!(
            !bed_rep.passed,
            "10° dipping reflector on anisotropic grid MUST be rejected: {:?}",
            bed_rep
        );
        assert!(
            (bed_rep.fault_dip_deg - 10.0).abs() < 2.0,
            "expected dipping reflector dip ≈ 10°, got {:.1}°",
            bed_rep.fault_dip_deg
        );
    }

    #[test]
    fn unconformity_oracle_accepts_localized_25pct_angular_truncation_in_time_ms() {
        let (n_il, n_xl, n_z) = (28, 28, 80);
        let survey = SurvInfo {
            name: "LocalizedUnconfTest".into(),
            inline: RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: ZRange::new(0.0, 4.0, n_z),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut seis = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_il = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut dip_xl = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut ul = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut unconf = Horizon3D::new("LocalizedUnconf", n_il, n_xl, [1.0, 0.7, 0.2, 1.0]);
        let mut flat_h = Horizon3D::new("ConformableFlat", n_il, n_xl, [0.2, 0.8, 0.5, 1.0]);

        let z_u = 36usize;
        // Localized tilted anticline/fault-block covering ~27% of interior traces (xl in 19..26)
        // With TimeMs 1.5 m/ms scaling (dz_m = 6.0 m, d_xl = 25.0 m):
        // p_xl = 0.65 -> physical dip = atan(0.65 * 6 / 25) = 8.87 deg (vs 5.94 deg with old 1.0 scaling!)
        for il in 0..n_il {
            for xl in 0..n_xl {
                unconf.set(il, xl, z_u as f32);
                flat_h.set(il, xl, 16.0);
                let in_anticline = (19..=25).contains(&xl);
                for z in 0..n_z {
                    seis.set(il, xl, z, (z as f32 * 0.6).sin());
                    dip_il.set(il, xl, z, 0.0);
                    if z > z_u && in_anticline {
                        dip_xl.set(il, xl, z, 0.65);
                    } else {
                        dip_xl.set(il, xl, z, 0.0);
                    }
                    if in_anticline && z.abs_diff(z_u) <= 1 {
                        ul.set(il, xl, z, 0.42);
                    } else {
                        ul.set(il, xl, z, 0.04);
                    }
                }
            }
        }

        let rep = verify_unconformity_oracle(
            &unconf,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            Some(&ul),
            &survey,
            6.5,
        );
        assert!(
            rep.passed,
            "localized ~27% angular truncation should pass unconformity oracle: {:?}",
            rep
        );
        assert!(
            rep.median_discordance_deg < 2.0,
            "median should reflect correlative conformity elsewhere, got {:.2}°",
            rep.median_discordance_deg
        );
        assert!(
            rep.p75_discordance_deg > 8.0,
            "p75 discordance should reflect TimeMs 1.5x scaling (~8.9°), got {:.2}°",
            rep.p75_discordance_deg
        );
        assert!(
            rep.p75_ul_score >= 0.24 && rep.discordant_cell_pct >= 22.0,
            "expected localized UL & discordant cell support: {:?}",
            rep
        );
        assert_eq!(rep.suggested_kind, "ErosionalUnconformity");

        // Negative control: flat conformable horizon MUST still fail!
        let flat_rep = verify_unconformity_oracle(
            &flat_h,
            &seis,
            Some(&dip_il),
            Some(&dip_xl),
            Some(&ul),
            &survey,
            6.5,
        );
        assert!(
            !flat_rep.passed,
            "flat conformable horizon MUST fail unconformity oracle: {:?}",
            flat_rep
        );
    }

    #[test]
    fn fault_physical_planarity_is_invariant_across_anisotropic_strides_and_rectangular_bins() {
        let full_survey = SurvInfo {
            name: "RectMarineFull".into(),
            inline: RangeStep::new(1000, 1511, 1),
            crossline: RangeStep::new(2000, 2511, 1),
            z: ZRange::new(0.0, 4.0, 600),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 12.50,    // xl_step_meters = 12.50 m
            crossline_bin_size: 18.75, // il_step_meters = 18.75 m
            azimuth_deg: 25.0,
        };
        let d_il = full_survey.il_step_meters() as f32;
        let d_xl = full_survey.xl_step_meters() as f32;
        let dz_m = full_survey.z_step_meters_nominal() as f32;

        // Build a physically defined dipping fault plane (dip ~60°, oblique strike) with a subtle
        // physical listric curvature (non-zero planarity ~0.04) defined purely in physical meters.
        let make_fault_on = |strides: [usize; 3]| -> (crate::fault::FaultSurface, SurvInfo) {
            let s = full_survey.strided(strides);
            let s_il = strides[0] as f32;
            let s_xl = strides[1] as f32;
            let s_z = strides[2] as f32;
            let mut flt = crate::fault::FaultSurface::new("PlanarOblique", [1.0, 0.2, 0.2, 1.0]);
            for si in 0..6 {
                let u_m = 600.0 + si as f32 * 480.0; // strike span ~2400 m
                let mut pts = Vec::new();
                for zk in 0..5 {
                    let z_m = 480.0 + zk as f32 * 240.0; // vertical span 960 m
                    let v_norm_m = 1400.0 + (z_m - 480.0) / 60.0f32.to_radians().tan();
                    // Rotate oblique strike 30 deg in physical meters
                    let cos30 = 30.0f32.to_radians().cos();
                    let sin30 = 30.0f32.to_radians().sin();
                    let x_il_m = u_m * cos30 - v_norm_m * sin30;
                    let x_xl_m = u_m * sin30 + v_norm_m * cos30;
                    let il_full = x_il_m / d_il;
                    let xl_full = x_xl_m / d_xl;
                    let z_full = z_m / dz_m;
                    pts.push([il_full / s_il, xl_full / s_xl, z_full / s_z]);
                }
                flt.sticks.push(crate::fault::FaultStick { points: pts });
            }
            (flt, s)
        };

        let (flt_full, s_full) = make_fault_on([1, 1, 1]);
        let (flt_873, s_873) = make_fault_on([8, 7, 3]);
        let (flt_351, s_351) = make_fault_on([3, 5, 1]);

        let r_full = fault_physical_planarity_ratio(&flt_full, &s_full);
        let r_873 = fault_physical_planarity_ratio(&flt_873, &s_873);
        let r_351 = fault_physical_planarity_ratio(&flt_351, &s_351);

        assert!(
            r_full < 0.01 && r_873 < 0.01 && r_351 < 0.01,
            "planar fault must have near-zero physical planarity ratio: full={r_full}, [8,7,3]={r_873}, [3,5,1]={r_351}"
        );
        assert!(
            (r_full - r_873).abs() < 1e-3,
            "planarity drifted between full-res ({r_full}) and [8,7,3] ({r_873})"
        );
        assert!(
            (r_full - r_351).abs() < 1e-3,
            "planarity drifted between full-res ({r_full}) and [3,5,1] ({r_351})"
        );

        // Also test a curved listric fault with finite non-zero physical curvature (~0.06)
        let make_curved_on = |strides: [usize; 3]| -> (crate::fault::FaultSurface, SurvInfo) {
            let s = full_survey.strided(strides);
            let s_il = strides[0] as f32;
            let s_xl = strides[1] as f32;
            let s_z = strides[2] as f32;
            let mut flt = crate::fault::FaultSurface::new("ListricCurved", [1.0, 0.3, 0.2, 1.0]);
            for si in 0..6 {
                let il_m = 600.0 + si as f32 * 450.0;
                let mut pts = Vec::new();
                for zk in 0..5 {
                    let frac = zk as f32 / 4.0; // 0..1
                    let z_m = 480.0 + frac * 960.0;
                    // Smooth listric parabolic curvature: 60 m mid-depth sag
                    let xl_m = 1600.0 + 480.0 * frac + 90.0 * (frac - 0.5).powi(2);
                    pts.push([(il_m / d_il) / s_il, (xl_m / d_xl) / s_xl, (z_m / dz_m) / s_z]);
                }
                flt.sticks.push(crate::fault::FaultStick { points: pts });
            }
            (flt, s)
        };
        let (c_full, cs_full) = make_curved_on([1, 1, 1]);
        let (c_873, cs_873) = make_curved_on([8, 7, 3]);
        let (c_351, cs_351) = make_curved_on([3, 5, 1]);
        let rc_full = fault_physical_planarity_ratio(&c_full, &cs_full);
        let rc_873 = fault_physical_planarity_ratio(&c_873, &cs_873);
        let rc_351 = fault_physical_planarity_ratio(&c_351, &cs_351);
        assert!(
            rc_full > 0.02 && rc_full < 0.20,
            "expected finite listric planarity ratio, got {rc_full}"
        );
        assert!(
            (rc_full - rc_873).abs() < 1e-3 && (rc_full - rc_351).abs() < 1e-3,
            "curved listric planarity must remain invariant across strides: full={rc_full:.5}, [8,7,3]={rc_873:.5}, [3,5,1]={rc_351:.5}"
        );
    }
}
