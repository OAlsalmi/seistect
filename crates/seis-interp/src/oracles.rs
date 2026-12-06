use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::horizon::Horizon3D;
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
    pub pick_count: usize,
    pub coverage_pct: f32,
    pub mean_neighbor_corr: f32,
    pub p10_neighbor_corr: f32,
    pub p95_step_dz_samples: f32,
    pub stratigraphic_crossings: Vec<(String, usize)>,
    pub well_misties: Vec<WellMarkerMistie>,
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

    // Stratigraphic crossing checks against other horizons (compare mean Z ordering)
    let mut stratigraphic_crossings = Vec::new();
    let mean_z_self = {
        let mut s = 0.0f64;
        let mut c = 0usize;
        for &v in &horizon.z_grid {
            if v.is_finite() {
                s += v as f64;
                c += 1;
            }
        }
        if c > 0 { (s / c as f64) as f32 } else { 0.0 }
    };

    for other in other_horizons {
        if other.name == horizon.name || other.pick_count() == 0 {
            continue;
        }
        let mut s = 0.0f64;
        let mut c = 0usize;
        for &v in &other.z_grid {
            if v.is_finite() {
                s += v as f64;
                c += 1;
            }
        }
        let mean_z_other = (s / c.max(1) as f64) as f32;
        let expect_above = mean_z_self < mean_z_other;
        let mut cross = 0usize;
        for il in 0..n_il.min(other.n_il) {
            for xl in 0..n_xl.min(other.n_xl) {
                if let (Some(za), Some(zb)) = (horizon.get(il, xl), other.get(il, xl))
                    && ((expect_above && za > zb) || (!expect_above && za < zb))
                {
                    cross += 1;
                }
            }
        }
        if cross > 0 {
            stratigraphic_crossings.push((other.name.clone(), cross));
        }
    }

    // Well-marker misties
    let mut well_misties = Vec::new();
    for w in wells {
        let Some(&top) = w.trajectory.first() else {
            continue;
        };
        let il = top[0].round().clamp(0.0, (n_il - 1) as f32) as usize;
        let xl = top[1].round().clamp(0.0, (n_xl - 1) as f32) as usize;
        let Some(hz_idx) = horizon.get(il, xl) else {
            continue;
        };
        let hz_val = survey.z.start + hz_idx * survey.z.step;
        if let Some(best_m) = w
            .markers
            .iter()
            .min_by(|a, b| (a.z_value - hz_val).abs().total_cmp(&(b.z_value - hz_val).abs()))
        {
            well_misties.push(WellMarkerMistie {
                well_name: w.name.clone(),
                marker_name: best_m.name.clone(),
                horizon_z: hz_val,
                marker_z: best_m.z_value,
                mistie_z: hz_val - best_m.z_value,
            });
        }
    }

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
        pick_count,
        coverage_pct,
        mean_neighbor_corr: mean_corr,
        p10_neighbor_corr: p10_corr,
        p95_step_dz_samples: p95_dz,
        stratigraphic_crossings,
        well_misties,
        quality_score: score.clamp(0.0, 1.0),
        passed,
        diagnostics,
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

    let top = well.trajectory[0];
    let bot = *well.trajectory.last().unwrap_or(&top);

    for z_idx in 0..n_z {
        let z_val = survey.z.value_at(z_idx);
        let t_frac = z_idx as f32 / (n_z.saturating_sub(1).max(1) as f32);
        let il = (top[0] + t_frac * (bot[0] - top[0]))
            .round()
            .clamp(0.0, (seismic.layout.n_il - 1) as f32) as usize;
        let xl = (top[1] + t_frac * (bot[1] - top[1]))
            .round()
            .clamp(0.0, (seismic.layout.n_xl - 1) as f32) as usize;
        seis[z_idx] = seismic.get(il, xl, z_idx);

        // Find nearest log sample in well.z_values
        let pos = well
            .z_values
            .partition_point(|&zv| zv < z_val)
            .min(well.z_values.len() - 1);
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

    // Zero-phase Ricker wavelet (dt = 0.004 s nominal)
    let dt_s = 0.004f32;
    let f0 = wavelet_hz.clamp(8.0, 80.0);
    let hw = 16isize;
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
    let violation_pct = (violations as f32 / total_steps.max(1) as f32) * 100.0;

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
    }
}
