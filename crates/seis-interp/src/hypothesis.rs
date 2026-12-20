use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::geobody::{Geobody3D, extract_geobodies};
use crate::horizon::Horizon3D;
use crate::oracles::{compute_well_tie_oracle, verify_horizon_oracle};
use crate::well::WellBore;

/// Human-in-the-loop staging review status ("PR review for geology").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FindingStatus {
    Proposed,
    Accepted,
    Rejected,
}

impl FindingStatus {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Proposed => "PROPOSED",
            Self::Accepted => "ACCEPTED",
            Self::Rejected => "REJECTED",
        }
    }

    pub fn accent_hex(self) -> u32 {
        match self {
            Self::Proposed => 0xf59e0b,
            Self::Accepted => 0x34d399,
            Self::Rejected => 0xf43f5e,
        }
    }
}

/// Quantitative, oracle, or visual evidence item linked to a structure, story beat, or hypothesis.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub kind: String,
    pub summary: String,
    pub metric_value: Option<f32>,
    pub artifact_path: Option<String>,
    /// Explicit oracle pass/fail status when produced by a physical verification check.
    #[serde(default)]
    pub passed: Option<bool>,
    /// Optional provenance log sequence ID (`ProvenanceEntry.seq`) tracing the command that produced this evidence.
    #[serde(default)]
    pub provenance_seq: Option<u64>,
    /// Origin tag: `"oracle"`, `"visual_probe"`, `"detector"`, `"agent"`, or `"manual"`.
    #[serde(default)]
    pub source: String,
}

impl EvidenceItem {
    pub fn oracle(
        kind: impl Into<String>,
        summary: impl Into<String>,
        metric_value: Option<f32>,
        passed: bool,
    ) -> Self {
        Self {
            kind: kind.into(),
            summary: summary.into(),
            metric_value,
            artifact_path: None,
            passed: Some(passed),
            provenance_seq: None,
            source: "oracle".into(),
        }
    }

    pub fn detector(
        kind: impl Into<String>,
        summary: impl Into<String>,
        metric_value: Option<f32>,
    ) -> Self {
        Self {
            kind: kind.into(),
            summary: summary.into(),
            metric_value,
            artifact_path: None,
            passed: None,
            provenance_seq: None,
            source: "detector".into(),
        }
    }
}

/// First-class Scientific Hypothesis / Finding stored in the SeisTect Object Tree
/// with spatial ROI, linked subsurface objects, quantitative oracle evidence, and provenance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeologicalHypothesis {
    pub id: usize,
    pub title: String,
    pub classification: String,
    pub claim: String,
    pub status: FindingStatus,
    /// Calibrated confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Spatial bounding box `[il, xl, z]` in grid indices.
    pub roi_min: [usize; 3],
    pub roi_max: [usize; 3],
    /// Centroid `[il, xl, z]` for instant 1-click camera/slice navigation.
    pub focus_grid: [usize; 3],
    pub linked_objects: Vec<String>,
    pub evidence: Vec<EvidenceItem>,
    pub provenance: String,
}

/// Result of running SeisTect's built-in autonomous discovery pipeline.
#[derive(Debug, Clone)]
pub struct DiscoveryScanResult {
    pub hypotheses: Vec<GeologicalHypothesis>,
    pub geobodies: Vec<Geobody3D>,
}

/// Autonomous multi-domain geological discovery scan:
/// 1. Extracts ranked 3D amplitude anomalies (bright spots / channels) as `Geobody3D` objects.
/// 2. Cross-checks each geobody's depth interval against nearby well logs (`GR`/`RHOB`/`DT`)
///    to score hydrocarbon/sand plausibility.
/// 3. Runs Horizon Integrity Oracles & Quantitative Well-Tie Oracles.
/// 4. Emits staged `FindingStatus::Proposed` hypotheses for human review (Accept / Reject).
pub fn run_autonomous_discovery_scan(
    seismic: &VolumeBrick,
    survey: &SurvInfo,
    horizons: &[Horizon3D],
    wells: &[WellBore],
) -> DiscoveryScanResult {
    let mut hypotheses = Vec::new();
    let mut next_id = 1usize;

    if seismic.data.is_empty()
        || seismic.layout.n_il == 0
        || seismic.layout.n_xl == 0
        || seismic.layout.n_z == 0
    {
        return DiscoveryScanResult {
            hypotheses,
            geobodies: Vec::new(),
        };
    }

    // Estimate volume RMS for adaptive anomaly threshold
    let total = seismic.data.len();
    let stride = (total / 100_000).max(1);
    let mut ss = 0.0f64;
    let mut cnt = 0usize;
    for i in (0..total).step_by(stride) {
        let v = seismic.data[i];
        if v.is_finite() {
            ss += (v as f64) * (v as f64);
            cnt += 1;
        }
    }
    let rms = (ss / cnt.max(1) as f64).sqrt() as f32;
    let thr = (rms * 2.5).max(1e-4);

    let geobodies = extract_geobodies(
        seismic,
        survey,
        thr,
        true,
        15,
        6,
        format!("Autonomous Bright-Spot Scan (|amp| >= 2.5σ = {thr:.2})"),
    );

    // 1. Emit Proposed Bright-Spot / Anomaly Hypotheses for top geobodies
    for gb in geobodies.iter().take(3) {
        let ci = gb.centroid_grid[0].round() as usize;
        let cx = gb.centroid_grid[1].round() as usize;
        let cz = gb.centroid_grid[2].round() as usize;
        let z_min_phys = survey.z.value_at(gb.bbox_min[2]);
        let z_max_phys = survey.z.value_at(gb.bbox_max[2]);
        let unit = survey.z_domain.unit_label();

        let mut evidence = vec![EvidenceItem::detector(
            "Geobody",
            format!(
                "{} voxels · GRV {:.2}M m³ · SNR {:.2}x · Peak {:.2}",
                gb.voxel_count(),
                gb.gross_rock_volume_m3 / 1e6,
                gb.snr,
                gb.peak_value
            ),
            Some(gb.snr),
        )];
        let mut linked = vec![gb.name.clone()];
        let mut conf = (0.45 + (gb.snr - 2.0).clamp(0.0, 3.0) * 0.12).clamp(0.35, 0.92);

        // Cross-check nearest well petrophysics at this Z interval (low GR / low RHOB -> sand/gas)
        if let Some(nearest_well) = wells.iter().min_by(|a, b| {
            let da = a
                .trajectory
                .first()
                .map(|p| (p[0] - gb.centroid_grid[0]).powi(2) + (p[1] - gb.centroid_grid[1]).powi(2))
                .unwrap_or(f32::INFINITY);
            let db = b
                .trajectory
                .first()
                .map(|p| (p[0] - gb.centroid_grid[0]).powi(2) + (p[1] - gb.centroid_grid[1]).powi(2))
                .unwrap_or(f32::INFINITY);
            da.total_cmp(&db)
        }) {
            if let Some(gr_log) = nearest_well
                .logs
                .iter()
                .find(|l| l.name.eq_ignore_ascii_case("GR"))
            {
                let mut gr_vals = Vec::new();
                for (k, &zv) in nearest_well.z_values.iter().enumerate() {
                    if zv >= z_min_phys - 20.0
                        && zv <= z_max_phys + 20.0
                        && let Some(&gv) = gr_log.values.get(k)
                        && gv.is_finite()
                    {
                        gr_vals.push(gv);
                    }
                }
                if !gr_vals.is_empty() {
                    let mean_gr = gr_vals.iter().sum::<f32>() / gr_vals.len() as f32;
                    let is_clean_sand = mean_gr < 65.0;
                    if is_clean_sand {
                        conf = (conf + 0.08).min(0.96);
                    }
                    evidence.push(EvidenceItem::detector(
                        "WellLog",
                        format!(
                            "Nearest well '{}' GR={mean_gr:.1} API across Z=[{z_min_phys:.0}..{z_max_phys:.0} {unit}] ({})",
                            nearest_well.name,
                            if is_clean_sand { "clean sand signature" } else { "shaly/mixed lithology" }
                        ),
                        Some(mean_gr),
                    ));
                    linked.push(nearest_well.name.clone());
                }
            }
        }

        hypotheses.push(GeologicalHypothesis {
            id: next_id,
            title: format!(
                "Bright-Spot Anomaly #{} (Z {:.0}-{:.0} {unit})",
                next_id, z_min_phys, z_max_phys
            ),
            classification: "Amplitude Anomaly / DHI".into(),
            claim: format!(
                "Coherent 3D high-amplitude body ({} vox, {:.2}M m³, SNR {:.1}x) centered at IL {}, XL {}, Z {:.0} {unit}.",
                gb.voxel_count(),
                gb.gross_rock_volume_m3 / 1e6,
                gb.snr,
                survey.inline.value_at(ci),
                survey.crossline.value_at(cx),
                survey.z.value_at(cz),
            ),
            status: FindingStatus::Proposed,
            confidence: conf,
            roi_min: gb.bbox_min,
            roi_max: gb.bbox_max,
            focus_grid: [ci, cx, cz],
            linked_objects: linked,
            evidence,
            provenance: "Autonomous Discovery Scan -> 3D Geobody + Well Petrophysics".into(),
        });
        next_id += 1;
    }

    // 2. Horizon Integrity Oracle Findings
    for h in horizons {
        if h.pick_count() == 0 {
            continue;
        }
        let rep = verify_horizon_oracle(h, seismic, survey, wells, horizons);
        let (ci, cx, cz) = h
            .seeds
            .first()
            .map(|s| (s.il_idx, s.xl_idx, s.z_idx.round() as usize))
            .unwrap_or((survey.n_il() / 2, survey.n_xl() / 2, survey.n_z() / 2));
        let title = if rep.passed {
            format!("Verified Horizon: {}", h.name)
        } else {
            format!("Horizon QC Alert: {}", h.name)
        };
        let mut ev = vec![EvidenceItem::oracle(
            "Oracle",
            format!(
                "Quality {:.0}% · Corr {:.2} · Coverage {:.1}% · p95 |dz|={:.1} samp",
                rep.quality_score * 100.0,
                rep.mean_neighbor_corr,
                rep.coverage_pct,
                rep.p95_step_dz_samples
            ),
            Some(rep.quality_score),
            rep.passed,
        )];
        if let Some(m) = rep.well_misties.first() {
            ev.push(EvidenceItem::oracle(
                "WellMistie",
                format!(
                    "{} '{}' mistie {:+.1} {}",
                    m.well_name,
                    m.marker_name,
                    m.mistie_z,
                    survey.z_domain.unit_label()
                ),
                Some(m.mistie_z),
                m.mistie_z.abs() <= survey.z.step * 4.0,
            ));
        }
        hypotheses.push(GeologicalHypothesis {
            id: next_id,
            title,
            classification: "Horizon Integrity Oracle".into(),
            claim: rep.diagnostics.join(" | "),
            status: FindingStatus::Proposed,
            confidence: rep.quality_score,
            roi_min: [0, 0, cz.saturating_sub(8)],
            roi_max: [
                survey.n_il().saturating_sub(1),
                survey.n_xl().saturating_sub(1),
                (cz + 8).min(survey.n_z().saturating_sub(1)),
            ],
            focus_grid: [ci, cx, cz],
            linked_objects: vec![h.name.clone()],
            evidence: ev,
            provenance: "Autonomous Discovery Scan -> verify_horizon_oracle".into(),
        });
        next_id += 1;
    }

    // 3. Well-Tie Calibration Finding for first well
    if let Some(w) = wells.first() {
        let tie = compute_well_tie_oracle(w, seismic, survey, 28.0);
        if tie.samples_used > 0 {
            let top = w.trajectory.first().copied().unwrap_or([0.0, 0.0, 0.0]);
            let ci = top[0].round().clamp(0.0, (survey.n_il() - 1) as f32) as usize;
            let cx = top[1].round().clamp(0.0, (survey.n_xl() - 1) as f32) as usize;
            let cz = survey.n_z() / 2;
            hypotheses.push(GeologicalHypothesis {
                id: next_id,
                title: format!("Well-Tie Calibration: {}", w.name),
                classification: "Well-to-Seismic Tie".into(),
                claim: tie.diagnostics.join(" | "),
                status: FindingStatus::Proposed,
                confidence: tie.best_corr.clamp(0.15, 0.99),
                roi_min: [ci.saturating_sub(4), cx.saturating_sub(4), 0],
                roi_max: [
                    (ci + 4).min(survey.n_il().saturating_sub(1)),
                    (cx + 4).min(survey.n_xl().saturating_sub(1)),
                    survey.n_z().saturating_sub(1),
                ],
                focus_grid: [ci, cx, cz],
                linked_objects: vec![w.name.clone()],
                evidence: vec![EvidenceItem::oracle(
                    "WellTieOracle",
                    format!(
                        "28Hz Ricker |r|={:.2} (zero-lag {:.2}) · opt lag {:+} samp · polarity={}",
                        tie.best_corr,
                        tie.zero_lag_corr,
                        tie.best_lag_samples,
                        if tie.polarity_reversed { "REV" } else { "NORM" }
                    ),
                    Some(tie.best_corr),
                    tie.passed,
                )],
                provenance: "Autonomous Discovery Scan -> compute_well_tie_oracle".into(),
            });
        }
    }

    DiscoveryScanResult {
        hypotheses,
        geobodies,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::well::generate_synthetic_well;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn autonomous_discovery_scan_emits_proposed_hypotheses_with_evidence() {
        let survey = SurvInfo {
            name: "DiscoveryTest".into(),
            inline: RangeStep::new(100, 115, 1),
            crossline: RangeStep::new(200, 215, 1),
            z: ZRange::new(1000.0, 4.0, 40),
            z_domain: ZDomain::DepthMeters,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = VolumeBrick::zeros(16, 16, 40);
        for il in 0..16 {
            for xl in 0..16 {
                for z in 0..40 {
                    brick.set(il, xl, z, (z as f32 * 0.4).sin() * 0.3);
                }
            }
        }
        // Inject a strong bright spot (4x4x4 = 64 voxels)
        for il in 5..9 {
            for xl in 5..9 {
                for z in 14..18 {
                    brick.set(il, xl, z, 3.5);
                }
            }
        }
        let well = generate_synthetic_well(&survey);
        let res = run_autonomous_discovery_scan(&brick, &survey, &[], &[well]);
        assert!(!res.geobodies.is_empty());
        assert!(!res.hypotheses.is_empty());
        assert_eq!(res.hypotheses[0].status, FindingStatus::Proposed);
        assert!(!res.hypotheses[0].evidence.is_empty());
    }
}
