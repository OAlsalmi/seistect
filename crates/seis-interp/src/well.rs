use seis_core::SurvInfo;
use serde::{Deserialize, Serialize};

use crate::horizon::Horizon3D;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellMarker {
    pub name: String,
    pub z_value: f32,
    pub color: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellLogCurve {
    pub name: String,
    pub unit: String,
    pub values: Vec<f32>,
}

/// 3D wellbore trajectory + wireline log curves + stratigraphic markers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellBore {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    /// Path points in survey grid coordinates `(il_f, xl_f, z_idx_f)`.
    pub trajectory: Vec<[f32; 3]>,
    /// Depth or TWT values matching each log sample.
    pub z_values: Vec<f32>,
    pub logs: Vec<WellLogCurve>,
    pub markers: Vec<WellMarker>,
}

impl WellBore {
    /// Export this wellbore's curves as a standard CWLS LAS 2.0 file.
    pub fn export_las_2_0(&self, survey: &SurvInfo) -> String {
        let z_unit = survey.z_domain.unit_label();
        let strt = self.z_values.first().copied().unwrap_or(survey.z.start);
        let stop = self.z_values.last().copied().unwrap_or(survey.z.stop());
        let step = if self.z_values.len() >= 2 {
            self.z_values[1] - self.z_values[0]
        } else {
            survey.z.step
        };

        let mut out = String::new();
        out.push_str("~Version Information\n");
        out.push_str(" VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0\n");
        out.push_str(" WRAP.                   NO : ONE LINE PER DEPTH STEP\n");
        out.push_str("~Well Information\n");
        out.push_str(&format!(" STRT.{z_unit:<10} {strt:>10.3} : START DEPTH/TIME\n"));
        out.push_str(&format!(" STOP.{z_unit:<10} {stop:>10.3} : STOP DEPTH/TIME\n"));
        out.push_str(&format!(" STEP.{z_unit:<10} {step:>10.3} : STEP\n"));
        out.push_str(" NULL.             -999.25 : NULL VALUE\n");
        out.push_str(&format!(" WELL. {} : WELL NAME\n", self.name));
        out.push_str("~Curve Information\n");
        out.push_str(&format!(" DEPT.{z_unit:<10}            : 1 Depth / TWT\n"));
        for (i, log) in self.logs.iter().enumerate() {
            out.push_str(&format!(
                " {:<4}.{:<10}            : {} {}\n",
                log.name,
                log.unit,
                i + 2,
                log.name
            ));
        }
        out.push_str("~Ascii\n");
        for (row, &zv) in self.z_values.iter().enumerate() {
            out.push_str(&format!(" {zv:>10.3}"));
            for log in &self.logs {
                let v = log.values.get(row).copied().unwrap_or(f32::NAN);
                if v.is_finite() {
                    out.push_str(&format!(" {v:>10.4}"));
                } else {
                    out.push_str("    -999.25");
                }
            }
            out.push('\n');
        }
        out
    }
}

/// Generates a synthetic deviated exploration well drilling through the Synthetic Basin anticline crest.
pub fn generate_synthetic_well(survey: &SurvInfo) -> WellBore {
    let n_z = survey.n_z();
    let n_il = survey.n_il() as f32;
    let n_xl = survey.n_xl() as f32;

    let top_il = n_il * 0.34;
    let top_xl = n_xl * 0.42;

    let mut trajectory = Vec::with_capacity(n_z);
    let mut z_values = Vec::with_capacity(n_z);
    let mut gr = Vec::with_capacity(n_z);
    let mut dt = Vec::with_capacity(n_z);
    let mut rhob = Vec::with_capacity(n_z);

    for z in 0..n_z {
        let f = z as f32 / (n_z.saturating_sub(1).max(1) as f32);
        // Gentle directional deviation toward anticline crest (0.38, 0.45)
        let kick = ((f - 0.15).max(0.0) / 0.85).powf(1.4);
        let il = top_il + kick * (n_il * 0.055);
        let xl = top_xl + kick * (n_xl * 0.045);
        trajectory.push([il, xl, z as f32]);
        z_values.push(survey.z.value_at(z));

        // Synthetic petrophysical signature: low GR + low RHOB + high DT in gas sand (~0.35..0.42)
        let in_gas_sand = (-((f - 0.375) / 0.028).powi(2)).exp();
        let in_limestone = (-((f - 0.68) / 0.035).powi(2)).exp();
        let wiggle = (f * 65.0).sin() * 6.0 + (f * 137.0).cos() * 3.5;

        let gr_val = (88.0 - 58.0 * in_gas_sand - 45.0 * in_limestone + wiggle).clamp(15.0, 140.0);
        let dt_val = (92.0 - 20.0 * f + 24.0 * in_gas_sand - 18.0 * in_limestone + wiggle * 0.35)
            .clamp(50.0, 140.0);
        let rhob_val = (2.15 + 0.35 * f - 0.32 * in_gas_sand + 0.18 * in_limestone + wiggle * 0.005)
            .clamp(1.8, 2.85);

        gr.push(gr_val);
        dt.push(dt_val);
        rhob.push(rhob_val);
    }

    let z_max = survey.z.stop();
    let markers = vec![
        WellMarker {
            name: "Seabed".into(),
            z_value: z_max * 0.11,
            color: [0.4, 0.8, 1.0, 1.0],
        },
        WellMarker {
            name: "Top Seal".into(),
            z_value: z_max * 0.30,
            color: [0.6, 0.9, 0.5, 1.0],
        },
        WellMarker {
            name: "Gas Reservoir Top".into(),
            z_value: z_max * 0.365,
            color: [1.0, 0.35, 0.25, 1.0],
        },
        WellMarker {
            name: "Channel Base".into(),
            z_value: z_max * 0.52,
            color: [1.0, 0.85, 0.25, 1.0],
        },
        WellMarker {
            name: "Acoustic Basement".into(),
            z_value: z_max * 0.88,
            color: [0.85, 0.55, 1.0, 1.0],
        },
    ];

    WellBore {
        name: "EXP-1 (Anticline Crest)".into(),
        color: [1.0, 0.92, 0.22, 1.0],
        visible: true,
        trajectory,
        z_values,
        logs: vec![
            WellLogCurve {
                name: "GR".into(),
                unit: "API".into(),
                values: gr,
            },
            WellLogCurve {
                name: "DT".into(),
                unit: "us/ft".into(),
                values: dt,
            },
            WellLogCurve {
                name: "RHOB".into(),
                unit: "g/cc".into(),
                values: rhob,
            },
        ],
        markers,
    }
}

/// Generates a second synthetic appraisal well (`APP-2`) targeting the meandering fluvial channel flank.
pub fn generate_synthetic_wells(survey: &SurvInfo) -> Vec<WellBore> {
    let primary = generate_synthetic_well(survey);
    let n_z = survey.n_z();
    let n_il = survey.n_il() as f32;
    let n_xl = survey.n_xl() as f32;

    let top_il = n_il * 0.56;
    let top_xl = n_xl * 0.66;

    let mut trajectory = Vec::with_capacity(n_z);
    let mut z_values = Vec::with_capacity(n_z);
    let mut gr = Vec::with_capacity(n_z);
    let mut dt = Vec::with_capacity(n_z);
    let mut rhob = Vec::with_capacity(n_z);

    for z in 0..n_z {
        let f = z as f32 / (n_z.saturating_sub(1).max(1) as f32);
        let il = top_il + f * (n_il * 0.02);
        let xl = top_xl - f * (n_xl * 0.03);
        trajectory.push([il, xl, z as f32]);
        z_values.push(survey.z.value_at(z));

        // Strong clean channel sand anomaly around f = 0.535
        let in_channel = (-((f - 0.535) / 0.024).powi(2)).exp();
        let in_carb = (-((f - 0.76) / 0.030).powi(2)).exp();
        let wiggle = (f * 78.0).cos() * 5.5 + (f * 151.0).sin() * 3.0;

        gr.push((92.0 - 64.0 * in_channel - 42.0 * in_carb + wiggle).clamp(16.0, 140.0));
        dt.push((90.0 - 18.0 * f + 19.0 * in_channel - 16.0 * in_carb + wiggle * 0.3).clamp(50.0, 140.0));
        rhob.push((2.18 + 0.32 * f - 0.24 * in_channel + 0.19 * in_carb + wiggle * 0.004).clamp(1.85, 2.85));
    }

    let z_max = survey.z.stop();
    let appraisal = WellBore {
        name: "APP-2 (Channel Flank)".into(),
        color: [0.35, 0.92, 1.0, 1.0],
        visible: true,
        trajectory,
        z_values,
        logs: vec![
            WellLogCurve {
                name: "GR".into(),
                unit: "API".into(),
                values: gr,
            },
            WellLogCurve {
                name: "DT".into(),
                unit: "us/ft".into(),
                values: dt,
            },
            WellLogCurve {
                name: "RHOB".into(),
                unit: "g/cc".into(),
                values: rhob,
            },
        ],
        markers: vec![
            WellMarker {
                name: "Seabed".into(),
                z_value: z_max * 0.12,
                color: [0.4, 0.8, 1.0, 1.0],
            },
            WellMarker {
                name: "Channel Sand Top".into(),
                z_value: z_max * 0.525,
                color: [0.25, 0.95, 0.72, 1.0],
            },
            WellMarker {
                name: "Deep Carbonate".into(),
                z_value: z_max * 0.76,
                color: [0.75, 0.65, 1.0, 1.0],
            },
        ],
    };

    vec![primary, appraisal]
}

/// Minimal pure-Rust LAS 2.0 wireline well-log parser.
pub fn parse_las_2_0(
    content: &str,
    fallback_name: &str,
    il_idx: f32,
    xl_idx: f32,
    survey: &SurvInfo,
) -> Result<WellBore, String> {
    let mut section = "";
    let mut well_name = fallback_name.to_string();
    let mut null_val = -999.25f32;
    let mut wrap_mode = false;
    let mut curve_defs: Vec<(String, String)> = Vec::new();
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut wrap_buf: Vec<f32> = Vec::new();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('~') {
            section = match rest.chars().next().map(|c| c.to_ascii_uppercase()) {
                Some('V') => "V",
                Some('W') => "W",
                Some('C') => "C",
                Some('A') => "A",
                _ => "",
            };
            continue;
        }

        match section {
            "V" => {
                if let Some((mnem, val)) = parse_las_kv(line)
                    && mnem.eq_ignore_ascii_case("WRAP")
                {
                    wrap_mode = val.eq_ignore_ascii_case("YES");
                }
            }
            "W" => {
                if let Some((mnem, val)) = parse_las_kv(line) {
                    if mnem.eq_ignore_ascii_case("WELL") && !val.is_empty() {
                        well_name = val.to_string();
                    } else if mnem.eq_ignore_ascii_case("NULL")
                        && let Ok(v) = val.parse::<f32>()
                    {
                        null_val = v;
                    }
                }
            }
            "C" => {
                if let Some((mnem, unit)) = parse_las_curve_def(line) {
                    curve_defs.push((mnem, unit));
                }
            }
            "A" => {
                let nums: Vec<f32> = line
                    .split_whitespace()
                    .filter_map(|t| t.parse::<f32>().ok())
                    .collect();
                if wrap_mode && curve_defs.len() >= 2 {
                    wrap_buf.extend(nums);
                    let n_c = curve_defs.len();
                    while wrap_buf.len() >= n_c {
                        let row: Vec<f32> = wrap_buf.drain(..n_c).collect();
                        rows.push(row);
                    }
                } else if nums.len() >= 2 {
                    rows.push(nums);
                }
            }
            _ => {}
        }
    }

    if curve_defs.len() < 2 || rows.is_empty() {
        return Err("LAS file missing ~Curve definitions or ~Ascii data rows".into());
    }

    let n_curves = curve_defs.len();
    let z_start = survey.z.start;
    let z_stop = survey.z.stop();
    let z_step = survey.z.step.max(1e-6);

    // Filter to the survey's Z window when real high-res LAS files extend far above/below the cube
    // (fallback to all rows if the LAS depth range doesn't overlap the survey).
    let in_window: Vec<&Vec<f32>> = rows
        .iter()
        .filter(|r| r.len() >= n_curves && r[0] >= z_start - 10.0 && r[0] <= z_stop + 10.0)
        .collect();
    let mut selected_rows: Vec<&Vec<f32>> = if in_window.len() >= 8 {
        in_window
    } else {
        rows.iter().filter(|r| r.len() >= n_curves).collect()
    };
    if selected_rows.is_empty() {
        return Err("LAS ~Ascii rows have fewer columns than ~Curve definitions".into());
    }
    // Ensure depth/TWT rows are monotonically ascending (handles negative STEP in LAS 2.0).
    if selected_rows.len() >= 2 && selected_rows[0][0] > selected_rows[selected_rows.len() - 1][0] {
        selected_rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    }

    // Keep crisp petrophysical resolution (<= 640 samples) so 10,000-row 0.15m LAS files
    // render instantaneously in both 3D well tubes and vertical Log View.
    let stride = (selected_rows.len() / 640).max(1);
    let sampled_len = selected_rows.len().div_ceil(stride);

    let mut z_values = Vec::with_capacity(sampled_len);
    let mut trajectory = Vec::with_capacity(sampled_len);
    let mut logs: Vec<WellLogCurve> = curve_defs[1..]
        .iter()
        .map(|(n, u)| WellLogCurve {
            name: n.clone(),
            unit: u.clone(),
            values: Vec::with_capacity(sampled_len),
        })
        .collect();

    for row in selected_rows.into_iter().step_by(stride) {
        let z_val = row[0];
        z_values.push(z_val);
        let z_idx =
            ((z_val - z_start) / z_step).clamp(0.0, (survey.n_z().saturating_sub(1)) as f32);
        trajectory.push([il_idx, xl_idx, z_idx]);
        for c in 1..n_curves {
            let v = row[c];
            let clean = if (v - null_val).abs() < 1e-2 || !v.is_finite() {
                f32::NAN
            } else {
                v
            };
            logs[c - 1].values.push(clean);
        }
    }

    // Prioritize classic petrophysical curves first (GR, DT, RHOB, PHIE, AI) so Log View shows
    // the most informative tracks immediately.
    let curve_priority = |name: &str| -> usize {
        let u = name.to_ascii_uppercase();
        if u == "GR" || u.contains("GAMMA") {
            0
        } else if u == "DT" || u.contains("SONIC") {
            1
        } else if u == "RHOB" || u.contains("DENS") {
            2
        } else if u == "PHIE" || u.contains("POR") || u == "NPHI" {
            3
        } else if u == "AI" {
            4
        } else {
            10
        }
    };
    logs.sort_by_key(|c| curve_priority(&c.name));

    Ok(WellBore {
        name: well_name,
        color: [0.35, 0.95, 1.0, 1.0],
        visible: true,
        trajectory,
        z_values,
        logs,
        markers: Vec::new(),
    })
}

/// Parse tab/whitespace-delimited stratigraphic formation markers (`depth_or_twt  Marker Name`)
/// filtered to the active survey Z interval.
pub fn parse_well_markers_txt(content: &str, survey: &SurvInfo) -> Vec<WellMarker> {
    let palette: [[f32; 4]; 6] = [
        [1.0, 0.42, 0.32, 1.0],
        [1.0, 0.82, 0.25, 1.0],
        [0.32, 0.92, 0.68, 1.0],
        [0.38, 0.78, 1.0, 1.0],
        [0.82, 0.55, 1.0, 1.0],
        [0.98, 0.55, 0.78, 1.0],
    ];
    let z_lo = survey.z.start;
    let z_hi = survey.z.stop();
    let mut out = Vec::new();
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut split = line.splitn(2, |c: char| c == '\t' || c.is_whitespace());
        let Some(z_tok) = split.next() else {
            continue;
        };
        let Some(name_tok) = split.next() else {
            continue;
        };
        let Ok(z_val) = z_tok.trim().parse::<f32>() else {
            continue;
        };
        let name = name_tok.trim();
        if name.is_empty() || z_val < z_lo || z_val > z_hi {
            continue;
        }
        let col = palette[out.len() % palette.len()];
        out.push(WellMarker {
            name: name.to_string(),
            z_value: z_val,
            color: col,
        });
    }
    out
}

fn parse_las_kv(line: &str) -> Option<(&str, &str)> {
    let dot = line.find('.')?;
    let colon = line.rfind(':')?;
    if colon <= dot {
        return None;
    }
    let mnem = line[..dot].trim();
    // Per LAS 2.0 spec, the optional unit appears immediately after `.` with no leading space.
    // If whitespace immediately follows `.`, the unit is empty and the entire trimmed text is the value.
    let after_dot = &line[dot + 1..colon];
    let val = if after_dot.starts_with(char::is_whitespace) || after_dot.is_empty() {
        after_dot.trim()
    } else {
        after_dot
            .split_once(char::is_whitespace)
            .map(|(_, v)| v.trim())
            .unwrap_or("")
    };
    Some((mnem, val))
}

fn parse_las_curve_def(line: &str) -> Option<(String, String)> {
    let dot = line.find('.')?;
    let mnem = line[..dot].trim().to_string();
    let rest = line[dot + 1..].trim();
    let unit = rest
        .split(|c: char| c.is_whitespace() || c == ':')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    Some((mnem, unit))
}

/// Matched formation marker tie between a wellbore pick and an interpreted 3D horizon.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellMarkerHorizonTie {
    pub well_name: String,
    pub marker_name: String,
    pub marker_z_phys: f32,
    pub horizon_name: String,
    pub horizon_z_phys: f32,
    pub residual_phys: f32, // horizon_z - marker_z
}

/// Summary calibration report matching all in-window well formation markers to horizons.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WellHorizonTieReport {
    pub ties: Vec<WellMarkerHorizonTie>,
    pub matched_markers: usize,
    pub total_in_window_markers: usize,
    pub mean_abs_residual_phys: f32,
    pub rmse_phys: f32,
}

fn interpolate_trajectory_il_xl_at_z(trajectory: &[[f32; 3]], z_idx: f32) -> (f32, f32) {
    if trajectory.len() == 1 {
        return (trajectory[0][0], trajectory[0][1]);
    }
    for w in trajectory.windows(2) {
        let z0 = w[0][2];
        let z1 = w[1][2];
        let lo = z0.min(z1);
        let hi = z0.max(z1);
        if z_idx >= lo && z_idx <= hi {
            let dz = z1 - z0;
            let t = if dz.abs() > 1e-5 {
                ((z_idx - z0) / dz).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return (
                w[0][0] + (w[1][0] - w[0][0]) * t,
                w[0][1] + (w[1][1] - w[0][1]) * t,
            );
        }
    }
    let first = trajectory[0];
    let last = trajectory[trajectory.len() - 1];
    if (z_idx - first[2]).abs() <= (z_idx - last[2]).abs() {
        (first[0], first[1])
    } else {
        (last[0], last[1])
    }
}

fn sample_horizon_bilinear(h: &Horizon3D, il_f: f32, xl_f: f32) -> Option<f32> {
    if h.n_il == 0 || h.n_xl == 0 || !il_f.is_finite() || !xl_f.is_finite() {
        return None;
    }
    let max_il = (h.n_il - 1) as f32;
    let max_xl = (h.n_xl - 1) as f32;
    if il_f < -0.5 || xl_f < -0.5 || il_f > max_il + 0.5 || xl_f > max_xl + 0.5 {
        return None;
    }
    let il_c = il_f.clamp(0.0, max_il);
    let xl_c = xl_f.clamp(0.0, max_xl);
    let i0 = il_c.floor() as usize;
    let x0 = xl_c.floor() as usize;
    let i1 = (i0 + 1).min(h.n_il - 1);
    let x1 = (x0 + 1).min(h.n_xl - 1);
    let fi = il_c - i0 as f32;
    let fx = xl_c - x0 as f32;

    let corners = [
        (i0, x0, (1.0 - fi) * (1.0 - fx)),
        (i1, x0, fi * (1.0 - fx)),
        (i0, x1, (1.0 - fi) * fx),
        (i1, x1, fi * fx),
    ];
    let mut z_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    for (ci, cx, w) in corners {
        if w <= 0.0 {
            continue;
        }
        if let Some(z) = h.get(ci, cx) {
            z_sum += (z as f64) * (w as f64);
            w_sum += w as f64;
        }
    }
    if w_sum > 1e-6 {
        Some((z_sum / w_sum) as f32)
    } else {
        None
    }
}

/// Evaluate every horizon at each well's trajectory `(il_idx, xl_idx)` using bilinear interpolation
/// of finite 2×2 picks, match every in-window formation marker to the nearest horizon within
/// `max_residual_phys`, and compute exact MAE and RMSE calibration residuals.
pub fn tie_horizons_to_wells(
    horizons: &[Horizon3D],
    wells: &[WellBore],
    survey: &SurvInfo,
    max_residual_phys: f32,
) -> WellHorizonTieReport {
    let z_a = survey.z.start;
    let z_b = survey.z.stop();
    let z_lo = z_a.min(z_b);
    let z_hi = z_a.max(z_b);
    let z_step = survey.z.step.max(1e-6);
    let max_res = max_residual_phys.abs();

    let mut ties = Vec::new();
    let mut total_in_window_markers = 0usize;

    for well in wells {
        if well.trajectory.is_empty() {
            continue;
        }
        for marker in &well.markers {
            if !marker.z_value.is_finite() || marker.z_value < z_lo || marker.z_value > z_hi {
                continue;
            }
            total_in_window_markers += 1;

            let m_z_idx = (marker.z_value - survey.z.start) / z_step;
            let (il_f, xl_f) = interpolate_trajectory_il_xl_at_z(&well.trajectory, m_z_idx);

            let mut best: Option<WellMarkerHorizonTie> = None;
            for h in horizons {
                let Some(hz_idx) = sample_horizon_bilinear(h, il_f, xl_f) else {
                    continue;
                };
                let horizon_z_phys = survey.z.start + hz_idx * z_step;
                let residual_phys = horizon_z_phys - marker.z_value;
                if residual_phys.abs() <= max_res
                    && best
                        .as_ref()
                        .is_none_or(|b| residual_phys.abs() < b.residual_phys.abs())
                {
                    best = Some(WellMarkerHorizonTie {
                        well_name: well.name.clone(),
                        marker_name: marker.name.clone(),
                        marker_z_phys: marker.z_value,
                        horizon_name: h.name.clone(),
                        horizon_z_phys,
                        residual_phys,
                    });
                }
            }
            if let Some(tie) = best {
                ties.push(tie);
            }
        }
    }

    let matched_markers = ties.len();
    let (mean_abs_residual_phys, rmse_phys) = if matched_markers > 0 {
        let sum_abs: f64 = ties.iter().map(|t| t.residual_phys.abs() as f64).sum();
        let sum_sq: f64 = ties.iter().map(|t| (t.residual_phys as f64).powi(2)).sum();
        (
            (sum_abs / matched_markers as f64) as f32,
            (sum_sq / matched_markers as f64).sqrt() as f32,
        )
    } else {
        (0.0, 0.0)
    };

    WellHorizonTieReport {
        ties,
        matched_markers,
        total_in_window_markers,
        mean_abs_residual_phys,
        rmse_phys,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn las_2_0_parser_reads_curves_and_nulls() {
        let las = "\
~Version Information
 VERS. 2.0 : CWLS LOG ASCII STANDARD
~Well Information
 WELL. TEST-WELL-1 : WELL NAME
 NULL. -999.25 : NULL VALUE
~Curve Information
 DEPT.ms : TWT
 GR.API : Gamma Ray
 DT.us/ft : Sonic
~Ascii
 100.0  65.2  85.0
 104.0 -999.25 84.1
 108.0  42.0  91.5
";
        let survey = SurvInfo {
            name: "S".into(),
            inline: RangeStep::new(1, 10, 1),
            crossline: RangeStep::new(1, 10, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let well = parse_las_2_0(las, "fallback", 5.0, 5.0, &survey).expect("valid LAS");
        assert_eq!(well.name, "TEST-WELL-1");
        assert_eq!(well.logs.len(), 2);
        assert_eq!(well.logs[0].name, "GR");
        assert!(well.logs[0].values[1].is_nan());
        assert!((well.logs[1].values[2] - 91.5).abs() < 1e-4);

        // Round-trip export_las_2_0 -> parse_las_2_0
        let exported = well.export_las_2_0(&survey);
        let reloaded = parse_las_2_0(&exported, "reloaded", 5.0, 5.0, &survey).expect("roundtrip");
        assert_eq!(reloaded.name, well.name);
        assert_eq!(reloaded.logs.len(), 2);
        assert!(reloaded.logs[0].values[1].is_nan());
        assert!((reloaded.logs[1].values[2] - 91.5).abs() < 1e-3);
    }

    #[test]
    fn las_2_0_handles_spaced_well_names_wrap_mode_and_descending_depths() {
        let las = "\
~Version Information
 VERS. 2.0 : CWLS LOG ASCII STANDARD
 WRAP. YES : MULTIPLE LINES PER DEPTH STEP
~Well Information
 WELL.  NORTH SEA EXP 42 : WELL NAME
 NULL.  -999.25 : NULL VALUE
~Curve Information
 DEPT.ms : TWT
 GR.API : Gamma Ray
 DT.us/ft : Sonic
~Ascii
 108.0
 42.0  91.5
 104.0
 -999.25 84.1
 100.0
 65.2  85.0
";
        let survey = SurvInfo {
            name: "S".into(),
            inline: RangeStep::new(1, 10, 1),
            crossline: RangeStep::new(1, 10, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let well = parse_las_2_0(las, "fallback", 5.0, 5.0, &survey).expect("valid wrapped LAS");
        assert_eq!(well.name, "NORTH SEA EXP 42");
        // Sorted ascending from descending input!
        assert_eq!(well.z_values, vec![100.0, 104.0, 108.0]);
        assert!((well.logs[0].values[0] - 65.2).abs() < 1e-3);
        assert!(well.logs[0].values[1].is_nan());
        assert!((well.logs[0].values[2] - 42.0).abs() < 1e-3);
    }

    #[test]
    fn tie_horizons_to_wells_bilinearly_interpolates_and_computes_mae_rmse() {
        let survey = SurvInfo {
            name: "WellTieTest".into(),
            inline: RangeStep::new(100, 119, 1),
            crossline: RangeStep::new(200, 219, 1),
            z: ZRange::new(1000.0, 4.0, 100), // 1000..1396 ms
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };

        // Planar dipping horizons:
        // H1(il, xl) = 20.0 + 0.5 * il + 0.25 * xl
        // H2(il, xl) = 60.0 + 0.25 * il
        let mut h1 = Horizon3D::new("TopReservoir", 20, 20, [0.2, 0.9, 0.4, 1.0]);
        let mut h2 = Horizon3D::new("BaseReservoir", 20, 20, [0.3, 0.6, 1.0, 1.0]);
        for il in 0..20 {
            for xl in 0..20 {
                h1.set(il, xl, 20.0 + 0.5 * il as f32 + 0.25 * xl as f32);
                h2.set(il, xl, 60.0 + 0.25 * il as f32);
            }
        }

        // Deviated well crossing fractional grid coordinates:
        // At z_idx = 25.0 (1100 ms): il = 5.5, xl = 8.0 -> H1_idx = 20 + 2.75 + 2.0 = 24.75 -> 1099.0 ms (res = -1.0 ms)
        // At z_idx = 62.0 (1248 ms): il = 12.0, xl = 10.0 -> H2_idx = 60 + 3.0 = 63.0 -> 1252.0 ms (res = +4.0 ms)
        // Plus one in-window unmatched marker at 1350 ms (no horizon within 10 ms),
        // and one out-of-window marker at 1600 ms (must NOT count in total_in_window_markers!).
        let well = WellBore {
            name: "DEV-1".into(),
            color: [1.0, 0.9, 0.2, 1.0],
            visible: true,
            trajectory: vec![
                [5.5, 8.0, 25.0],
                [12.0, 10.0, 62.0],
                [14.0, 11.0, 90.0],
            ],
            z_values: vec![1100.0, 1248.0, 1360.0],
            logs: Vec::new(),
            markers: vec![
                WellMarker {
                    name: "M_Top".into(),
                    z_value: 1100.0,
                    color: [1.0, 0.0, 0.0, 1.0],
                },
                WellMarker {
                    name: "M_Base".into(),
                    z_value: 1248.0,
                    color: [0.0, 1.0, 0.0, 1.0],
                },
                WellMarker {
                    name: "M_DeepUnmatched".into(),
                    z_value: 1350.0,
                    color: [0.0, 0.0, 1.0, 1.0],
                },
                WellMarker {
                    name: "M_OutOfWindow".into(),
                    z_value: 1600.0,
                    color: [0.5, 0.5, 0.5, 1.0],
                },
            ],
        };

        let rep = tie_horizons_to_wells(&[h1, h2], &[well], &survey, 10.0);
        assert_eq!(rep.total_in_window_markers, 3);
        assert_eq!(rep.matched_markers, 2);
        assert_eq!(rep.ties[0].horizon_name, "TopReservoir");
        assert!((rep.ties[0].residual_phys - (-1.0)).abs() < 1e-3);
        assert_eq!(rep.ties[1].horizon_name, "BaseReservoir");
        assert!((rep.ties[1].residual_phys - 4.0).abs() < 1e-3);
        assert!((rep.mean_abs_residual_phys - 2.5).abs() < 1e-3);
        let expected_rmse = ((1.0f32 + 16.0) / 2.0).sqrt();
        assert!((rep.rmse_phys - expected_rmse).abs() < 1e-3);
    }
}
