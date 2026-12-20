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
    /// `sqrt(λ3 / λ2)` from 3D physical PCA (`< 0.35` = crisp planar/curviplanar sheet; `> 0.50` = volumetric blob).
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
    let d_il = (survey.inline_bin_size as f64).max(1.0);
    let d_xl = (survey.crossline_bin_size as f64).max(1.0);
    let (dz_m, time_caveat) = match survey.z_domain {
        seis_core::ZDomain::DepthMeters => (survey.z.step as f64, false),
        seis_core::ZDomain::DepthFeet => (survey.z.step as f64 * 0.3048, false),
        seis_core::ZDomain::TimeMs => (survey.z.step as f64, true), // nominal 2000 m/s (1 ms TWT = 1 m)
    };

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

    // 1. 3D physical PCA -> sheet planarity & plane normal
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut mean = [0.0f64; 3];
    for p in &pts {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
        mean[0] += p[0] as f64 * d_il;
        mean[1] += p[1] as f64 * d_xl;
        mean[2] += p[2] as f64 * dz_m;
    }
    let nf = pts.len() as f64;
    mean[0] /= nf;
    mean[1] /= nf;
    mean[2] /= nf;

    let mut cov = [[0.0f64; 3]; 3];
    for p in &pts {
        let q = [
            p[0] as f64 * d_il - mean[0],
            p[1] as f64 * d_xl - mean[1],
            p[2] as f64 * dz_m - mean[2],
        ];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += q[r] * q[c];
            }
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            cov[r][c] /= nf.max(1.0);
        }
    }

    let (evals, evecs) = eigen_sym_3x3(cov);
    let l2 = evals[1].max(1e-9);
    let l3 = evals[2].max(0.0);
    let thickness_to_width_ratio = (l3 / l2).sqrt() as f32;

    // Smallest eigenvector is the physical normal to the fault plane
    let mut n_fault = evecs[2];
    let n_len = (n_fault[0] * n_fault[0] + n_fault[1] * n_fault[1] + n_fault[2] * n_fault[2])
        .sqrt()
        .max(1e-12);
    n_fault = [n_fault[0] / n_len, n_fault[1] / n_len, n_fault[2] / n_len];
    let fault_dip_deg = n_fault[2].abs().clamp(0.0, 1.0).acos().to_degrees() as f32;

    // Horizontal normal & strike direction in grid space
    let h_len = n_fault[0].hypot(n_fault[1]);
    let (nh_il, nh_xl, sh_il, sh_xl) = if h_len > 1e-5 {
        let ni = (n_fault[0] / h_len) as f32;
        let nx = (n_fault[1] / h_len) as f32;
        (ni, nx, -nx, ni)
    } else {
        (1.0f32, 0.0f32, 0.0f32, 1.0f32)
    };
    let fault_strike_deg = ((sh_xl as f64).atan2(sh_il as f64).to_degrees()
        + survey.azimuth_deg as f64)
        .rem_euclid(180.0) as f32;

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
            "TimeMs domain without velocity model: apparent dip uses nominal 2000 m/s (1 ms = 1 m)."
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::well::generate_synthetic_well;
    use seis_core::{RangeStep, ZDomain, ZRange};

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
}
