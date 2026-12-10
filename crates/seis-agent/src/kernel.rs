use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use seis_attrib::{
    AttributeDag, AttributeEngine, AttributeKind, DipConfig, GsdMode, compute_amplitude_spectrum,
    compute_gsd_rgb, compute_structure_tensor_dip, tuning_thickness_ms,
};
use seis_core::{SliceAxis, TrcKeyZSampling};
use seis_interp::{
    FaultSurface, FindingStatus, Geobody3D, GeologicalHypothesis, Horizon3D, HorizonAttrMode,
    HorizonTracker, PointSet3D, SeedPoint, TrackerConfig, WellBore, compute_well_tie_oracle,
    evaluate_attribute_qc_stop_gate, extract_geobodies, extract_horizon_attribute,
    extract_horizon_rgb_probe, extract_stratal_rgb_probe, generate_synthetic_pointsets,
    generate_synthetic_wells, parse_las_2_0, parse_well_markers_txt, run_autonomous_discovery_scan,
    run_frequency_sweep_forward_model, verify_horizon_oracle, verify_rgt_oracle,
    verify_slice_parameter_stability,
};
use seis_io::{
    BrickedVolume, InMemoryVolume, SyntheticConfig, VolumeId, VolumeRegistry, VolumeRole,
    VolumeStore, generate_synthetic_volume,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::probes::{
    render_crossplot_probe_png, render_horizon_map_probe_png, render_section_probe_png,
    render_well_composite_probe_png,
};

/// Replayable provenance entry recording every human or autonomous-agent action.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceEntry {
    pub seq: u64,
    pub actor: String,
    pub command_name: String,
    pub summary: String,
    pub elapsed_ms: f32,
}

/// Structured ROI statistics returned to autonomous agents without dumping raw volume bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoiStats {
    pub volume_name: String,
    pub il_range: [usize; 2],
    pub xl_range: [usize; 2],
    pub z_range: [usize; 2],
    pub sample_count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub rms: f32,
    pub p95_abs: f32,
}

/// Typed, serializable command protocol driving the headless `WorkspaceKernel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum AgentCommand {
    ListWorkspace,
    StatsRoi {
        volume_id: Option<usize>,
        il_range: [usize; 2],
        xl_range: [usize; 2],
        z_range: [usize; 2],
    },
    SampleAlongWell {
        well_name: String,
        volume_id: Option<usize>,
    },
    ComputeDipVolumes,
    ComputeSweetnessDag,
    SeedAndTrackHorizon {
        name: String,
        seed_il: usize,
        seed_xl: usize,
        seed_z: f32,
        min_correlation: f32,
    },
    ExtractHorizonAttribute {
        horizon_name: String,
        mode: String,
        half_window: usize,
    },
    ExtractGeobodies {
        volume_id: Option<usize>,
        threshold_sigma: f32,
        min_voxels: usize,
        max_bodies: usize,
    },
    VerifyHorizonOracle {
        horizon_name: String,
    },
    VerifyWellTieOracle {
        well_name: String,
        wavelet_hz: f32,
    },
    VerifyRgtOracle,
    RunSpectrumQc,
    RunGsdRgbProbe {
        freq_r_hz: f32,
        freq_g_hz: f32,
        freq_b_hz: f32,
        cycles: f32,
        phase_deg: f32,
        correlation: bool,
        horizon_name: Option<String>,
        base_horizon_name: Option<String>,
        stratal_alpha: f32,
        half_window: usize,
    },
    RunFrequencyForwardModel {
        well_name: String,
        freq_min_hz: f32,
        freq_max_hz: f32,
        step_hz: f32,
    },
    CheckAttributeQcGate {
        horizon_name: String,
        corr_threshold: f32,
        gsd_freq_hz: f32,
    },
    RenderVisualProbe {
        kind: String,
        index: usize,
        output_path: String,
        volume_id: Option<usize>,
        horizon_name: Option<String>,
        x_curve: Option<String>,
        y_curve: Option<String>,
    },
    RunDiscoveryScan,
    ListHypotheses,
    ReviewHypothesis {
        hypothesis_id: usize,
        accept: bool,
    },
    GetProvenanceLog,
    // Live Desktop Co-Presence UI Commands (gracefully report headless metadata when no GUI is attached)
    FocusGrid {
        il_idx: usize,
        xl_idx: usize,
        z_idx: usize,
    },
    SetCamera {
        yaw_deg: Option<f32>,
        pitch_deg: Option<f32>,
        distance: Option<f32>,
        reset: bool,
    },
    OpenVizWindow {
        kind: String,
        tile_2up: Option<bool>,
        axis: Option<String>,
        map_mode: Option<String>,
    },
    SelectVolume {
        volume_id: usize,
    },
    CaptureLiveViewport {
        output_path: String,
    },
    GetLiveUiState,
}

impl AgentCommand {
    /// Returns `true` for commands that mutate workspace state or drive the live desktop UI.
    /// Read-only queries, statistical probes, oracles, and visual captures return `false`.
    pub fn is_mutating(&self) -> bool {
        matches!(
            self,
            Self::ComputeDipVolumes
                | Self::ComputeSweetnessDag
                | Self::SeedAndTrackHorizon { .. }
                | Self::ExtractGeobodies { .. }
                | Self::RunDiscoveryScan
                | Self::ReviewHypothesis { .. }
                | Self::FocusGrid { .. }
                | Self::SetCamera { .. }
                | Self::OpenVizWindow { .. }
                | Self::SelectVolume { .. }
        )
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::ListWorkspace => "list_workspace",
            Self::StatsRoi { .. } => "stats_roi",
            Self::SampleAlongWell { .. } => "sample_along_well",
            Self::ComputeDipVolumes => "compute_dip_volumes",
            Self::ComputeSweetnessDag => "compute_sweetness_dag",
            Self::SeedAndTrackHorizon { .. } => "seed_and_track_horizon",
            Self::ExtractHorizonAttribute { .. } => "extract_horizon_attribute",
            Self::ExtractGeobodies { .. } => "extract_geobodies",
            Self::VerifyHorizonOracle { .. } => "verify_horizon_oracle",
            Self::VerifyWellTieOracle { .. } => "verify_well_tie_oracle",
            Self::VerifyRgtOracle => "verify_rgt_oracle",
            Self::RunSpectrumQc => "run_spectrum_qc",
            Self::RunGsdRgbProbe { .. } => "run_gsd_rgb_probe",
            Self::RunFrequencyForwardModel { .. } => "run_frequency_forward_model",
            Self::CheckAttributeQcGate { .. } => "check_attribute_qc_gate",
            Self::RenderVisualProbe { .. } => "render_visual_probe",
            Self::RunDiscoveryScan => "run_discovery_scan",
            Self::ListHypotheses => "list_hypotheses",
            Self::ReviewHypothesis { .. } => "review_hypothesis",
            Self::GetProvenanceLog => "get_provenance_log",
            Self::FocusGrid { .. } => "focus_grid",
            Self::SetCamera { .. } => "set_camera",
            Self::OpenVizWindow { .. } => "open_viz_window",
            Self::SelectVolume { .. } => "select_volume",
            Self::CaptureLiveViewport { .. } => "capture_live_viewport",
            Self::GetLiveUiState => "get_live_ui_state",
        }
    }
}

/// Dirty flags emitted after executing a domain command so a live GPUI workstation
/// knows exactly which GPU buffers / Object Tree caches need refreshing.
#[derive(Debug, Clone, Copy, Default)]
pub struct MutationFlags {
    pub volumes_changed: bool,
    pub interp_changed: bool,
    pub geobodies_changed: bool,
    pub hypotheses_changed: bool,
}

/// Borrowed mutable view over the core geophysical workspace state shared by both
/// headless `WorkspaceKernel` and live desktop `SeisWorkstation`.
pub struct DomainViewMut<'a> {
    pub volumes: &'a mut VolumeRegistry,
    pub engine: &'a mut AttributeEngine,
    pub horizons: &'a mut Vec<Horizon3D>,
    pub faults: &'a mut Vec<FaultSurface>,
    pub point_sets: &'a mut Vec<PointSet3D>,
    pub wells: &'a mut Vec<WellBore>,
    pub geobodies: &'a mut Vec<Geobody3D>,
    pub hypotheses: &'a mut Vec<GeologicalHypothesis>,
    pub provenance: &'a mut Vec<ProvenanceEntry>,
    pub next_seq: &'a mut u64,
}

/// Headless, transactional SeisTect Workspace Kernel that can be operated natively by
/// autonomous AI agents (via MCP / JSON-RPC) or shared with the GPUI desktop shell.
pub struct WorkspaceKernel {
    pub volumes: VolumeRegistry,
    pub engine: AttributeEngine,
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    pub wells: Vec<WellBore>,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    pub provenance: Vec<ProvenanceEntry>,
    next_seq: u64,
}

impl WorkspaceKernel {
    /// Initialize a headless workspace with Synthetic Basin 3D (fast, self-contained for tests).
    pub fn new_synthetic(cfg: &SyntheticConfig) -> Self {
        let vol = generate_synthetic_volume(cfg);
        let survey = vol.survey().clone();
        let mut hor = Horizon3D::new(
            "Reservoir Top (MPE)",
            survey.n_il(),
            survey.n_xl(),
            [1.0, 0.78, 0.22, 0.96],
        );
        let tcfg = TrackerConfig::default();
        let si = (survey.n_il() as f32 * 0.38) as usize;
        let sx = (survey.n_xl() as f32 * 0.45) as usize;
        let sz = HorizonTracker::snap_seed(vol.brick(), si, sx, survey.n_z() as f32 * 0.355, &tcfg);
        hor.seeds.push(SeedPoint {
            il_idx: si,
            xl_idx: sx,
            z_idx: sz,
        });
        let _ = HorizonTracker::track_from_seeds(vol.brick(), &mut hor, &tcfg);

        let wells = generate_synthetic_wells(&survey);
        let point_sets = generate_synthetic_pointsets(&survey);
        let faults = vec![FaultSurface::new("Normal Fault-1", [0.95, 0.28, 0.72, 0.85])];
        let raw_arc: Arc<dyn VolumeStore> = Arc::new(vol);
        let volumes = VolumeRegistry::new(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            "RAM Cube",
            "Synthetic Basin 3D",
            raw_arc,
        );
        Self {
            volumes,
            engine: AttributeEngine::default(),
            horizons: vec![hor],
            faults,
            point_sets,
            wells,
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            provenance: Vec::new(),
            next_seq: 1,
        }
    }

    /// Load real Netherlands Offshore F3 Block 3D + 4 LAS wells if present under `data/f3`,
    /// otherwise fall back to Synthetic Basin 3D.
    pub fn load_f3_or_synthetic(workspace_root: &Path) -> Self {
        let sbrk = workspace_root.join("data/f3/f3_netherlands_3d.sbrk");
        if let Ok(bv) = BrickedVolume::open(&sbrk) {
            let survey = bv.survey().clone();
            let raw_arc: Arc<dyn VolumeStore> = Arc::new(bv);
            let mut wells = Vec::new();
            let well_specs = [
                ("F02-1", "F02-1_logs.las", "F02-1_markers.txt", 362.0f32, 336.0f32, [1.0, 0.90, 0.22, 1.0]),
                ("F06-1", "F06-1_logs.las", "F06-1_markers.txt", 244.0, 387.0, [0.30, 0.92, 0.82, 1.0]),
                ("F03-4", "F03-4_logs.las", "F03-4_markers.txt", 442.0, 1007.0, [0.98, 0.54, 0.30, 1.0]),
                ("F03-2", "F03-2_logs.las", "F03-2_markers.txt", 648.0, 811.0, [0.78, 0.56, 1.0, 1.0]),
            ];
            let raw_dir = workspace_root.join("data/f3/raw_wells");
            for (name, las_f, mk_f, il_num, xl_num, col) in well_specs {
                let las_p = raw_dir.join(las_f);
                if let Ok(las_txt) = std::fs::read_to_string(&las_p) {
                    let il_f = ((il_num - survey.inline.start as f32) / survey.inline.step as f32)
                        .clamp(0.0, (survey.n_il() - 1) as f32);
                    let xl_f = ((xl_num - survey.crossline.start as f32)
                        / survey.crossline.step as f32)
                        .clamp(0.0, (survey.n_xl() - 1) as f32);
                    if let Ok(mut wb) = parse_las_2_0(&las_txt, name, il_f, xl_f, &survey) {
                        wb.name = name.to_string();
                        wb.color = col;
                        if let Ok(mk_txt) = std::fs::read_to_string(raw_dir.join(mk_f)) {
                            wb.markers = parse_well_markers_txt(&mk_txt, &survey);
                        }
                        wells.push(wb);
                    }
                }
            }
            let volumes = VolumeRegistry::new(
                format!("{} (Raw)", survey.name),
                VolumeRole::SeismicRaw,
                "MMAP 64^3",
                "Netherlands Offshore F3 Block 3D",
                raw_arc,
            );
            let mut k = Self {
                volumes,
                engine: AttributeEngine::default(),
                horizons: Vec::new(),
                faults: Vec::new(),
                point_sets: Vec::new(),
                wells,
                geobodies: Vec::new(),
                hypotheses: Vec::new(),
                provenance: Vec::new(),
                next_seq: 1,
            };
            // Auto-track one clean initial horizon on F3 so oracles work immediately
            let _ = k.execute(
                "System",
                AgentCommand::SeedAndTrackHorizon {
                    name: "FS8 Top Foreset".into(),
                    seed_il: survey.n_il() / 2,
                    seed_xl: survey.n_xl() / 2,
                    seed_z: (survey.n_z() as f32) * 0.45,
                    min_correlation: 0.65,
                },
            );
            return k;
        }
        Self::new_synthetic(&SyntheticConfig::default())
    }

    /// Execute any typed `AgentCommand` in headless mode, recording deterministic provenance.
    pub fn execute(&mut self, actor: &str, cmd: AgentCommand) -> Result<serde_json::Value, String> {
        let mut view = DomainViewMut {
            volumes: &mut self.volumes,
            engine: &mut self.engine,
            horizons: &mut self.horizons,
            faults: &mut self.faults,
            point_sets: &mut self.point_sets,
            wells: &mut self.wells,
            geobodies: &mut self.geobodies,
            hypotheses: &mut self.hypotheses,
            provenance: &mut self.provenance,
            next_seq: &mut self.next_seq,
        };
        let (val, _) = view.execute(actor, cmd, "headless")?;
        Ok(val)
    }
}

impl<'a> DomainViewMut<'a> {
    pub fn record_provenance(
        &mut self,
        actor: &str,
        cmd_name: &str,
        summary: String,
        elapsed_ms: f32,
    ) {
        let seq = *self.next_seq;
        *self.next_seq += 1;
        self.provenance.push(ProvenanceEntry {
            seq,
            actor: actor.to_string(),
            command_name: cmd_name.to_string(),
            summary,
            elapsed_ms,
        });
    }

    /// Execute any domain `AgentCommand`, returning `(json_result, mutation_flags)`.
    pub fn execute(
        &mut self,
        actor: &str,
        cmd: AgentCommand,
        execution_mode: &str,
    ) -> Result<(serde_json::Value, MutationFlags), String> {
        let t0 = Instant::now();
        let mut flags = MutationFlags::default();
        let val = match cmd {
            AgentCommand::ListWorkspace => {
                let s = self.volumes.active_store().survey();
                json!({
                    "execution_mode": execution_mode,
                    "survey": {
                        "name": s.name,
                        "n_il": s.n_il(),
                        "n_xl": s.n_xl(),
                        "n_z": s.n_z(),
                        "inline_range": [s.inline.start, s.inline.stop, s.inline.step],
                        "crossline_range": [s.crossline.start, s.crossline.stop, s.crossline.step],
                        "z_range": [s.z.start, s.z.stop(), s.z.step],
                        "z_domain": s.z_domain.axis_label(),
                    },
                    "active_volume_id": self.volumes.active_id().0,
                    "volumes": self.volumes.entries().iter().map(|e| &e.meta).collect::<Vec<_>>(),
                    "horizons": self.horizons.iter().map(|h| json!({
                        "name": h.name,
                        "pick_count": h.pick_count(),
                        "z_bounds": h.z_bounds(),
                    })).collect::<Vec<_>>(),
                    "wells": self.wells.iter().map(|w| json!({
                        "name": w.name,
                        "curves": w.logs.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
                        "markers": w.markers.len(),
                    })).collect::<Vec<_>>(),
                    "geobodies": self.geobodies.iter().map(|g| json!({
                        "name": g.name,
                        "voxels": g.voxel_count(),
                        "grv_m3": g.gross_rock_volume_m3,
                        "snr": g.snr,
                        "bbox_min": g.bbox_min,
                        "bbox_max": g.bbox_max,
                    })).collect::<Vec<_>>(),
                    "hypotheses_count": self.hypotheses.len(),
                    "provenance_count": self.provenance.len(),
                })
            }

            AgentCommand::StatsRoi {
                volume_id,
                il_range,
                xl_range,
                z_range,
            } => {
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?,
                    None => self.volumes.active(),
                }
                .clone();
                let s = entry.store.survey();
                let il0 = il_range[0].min(s.n_il().saturating_sub(1));
                let il1 = il_range[1].clamp(il0 + 1, s.n_il());
                let xl0 = xl_range[0].min(s.n_xl().saturating_sub(1));
                let xl1 = xl_range[1].clamp(xl0 + 1, s.n_xl());
                let z0 = z_range[0].min(s.n_z().saturating_sub(1));
                let z1 = z_range[1].clamp(z0 + 1, s.n_z());

                let brick = entry.store.read_brick(TrcKeyZSampling {
                    il_start: il0,
                    il_end: il1,
                    xl_start: xl0,
                    xl_end: xl1,
                    z_start: z0,
                    z_end: z1,
                });
                let mut min = f32::INFINITY;
                let mut max = f32::NEG_INFINITY;
                let mut sum = 0.0f64;
                let mut ss = 0.0f64;
                let mut abs_v = Vec::with_capacity(brick.data.len());
                for &v in &brick.data {
                    if v.is_finite() {
                        min = min.min(v);
                        max = max.max(v);
                        sum += v as f64;
                        ss += (v as f64) * (v as f64);
                        abs_v.push(v.abs());
                    }
                }
                let cnt = abs_v.len().max(1);
                abs_v.sort_by(|a, b| a.total_cmp(b));
                let p95 = abs_v[((cnt - 1) as f32 * 0.95) as usize];
                let stats = RoiStats {
                    volume_name: entry.meta.name.clone(),
                    il_range: [il0, il1],
                    xl_range: [xl0, xl1],
                    z_range: [z0, z1],
                    sample_count: abs_v.len(),
                    min,
                    max,
                    mean: (sum / cnt as f64) as f32,
                    rms: (ss / cnt as f64).sqrt() as f32,
                    p95_abs: p95,
                };
                self.record_provenance(
                    actor,
                    "stats_roi",
                    format!("ROI stats on {} ({} samples)", entry.meta.name, stats.sample_count),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                serde_json::to_value(&stats).map_err(|e| e.to_string())?
            }

            AgentCommand::SampleAlongWell {
                well_name,
                volume_id,
            } => {
                let well = self
                    .wells
                    .iter()
                    .find(|w| w.name.eq_ignore_ascii_case(&well_name))
                    .ok_or_else(|| format!("Well '{well_name}' not found"))?
                    .clone();
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?,
                    None => self.volumes.active(),
                }
                .clone();
                let s = entry.store.survey();
                let top = well.trajectory.first().copied().unwrap_or([0.0, 0.0, 0.0]);
                let il = top[0].round().clamp(0.0, (s.n_il() - 1) as f32) as usize;
                let xl = top[1].round().clamp(0.0, (s.n_xl() - 1) as f32) as usize;
                let trc = entry.store.read_trace(il, xl);
                let rms = (trc.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
                    / trc.len().max(1) as f64)
                    .sqrt() as f32;
                let peak = trc.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                json!({
                    "well_name": well.name,
                    "volume_name": entry.meta.name,
                    "il_idx": il,
                    "xl_idx": xl,
                    "n_samples": trc.len(),
                    "seismic_rms": rms,
                    "seismic_peak_abs": peak,
                    "markers": well.markers.iter().map(|m| json!({"name": m.name, "z": m.z_value})).collect::<Vec<_>>(),
                })
            }

            AgentCommand::ComputeDipVolumes => {
                let raw = self.volumes.primary_raw().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let dip = compute_structure_tensor_dip(&brick, &DipConfig::default());
                let il_id = self.volumes.upsert(
                    "Dip Inline (GST)",
                    VolumeRole::DipInline,
                    "RAM GST",
                    "3D Structure Tensor",
                    Arc::new(InMemoryVolume::new(s.clone(), dip.dip_il)),
                );
                let xl_id = self.volumes.upsert(
                    "Dip Crossline (GST)",
                    VolumeRole::DipCrossline,
                    "RAM GST",
                    "3D Structure Tensor",
                    Arc::new(InMemoryVolume::new(s.clone(), dip.dip_xl)),
                );
                let mag_id = self.volumes.upsert(
                    "Dip Magnitude (GST)",
                    VolumeRole::DipMagnitude,
                    "RAM GST",
                    "3D Structure Tensor",
                    Arc::new(InMemoryVolume::new(s.clone(), dip.dip_magnitude)),
                );
                let coh_id = self.volumes.upsert(
                    "Structure Coherence (GST)",
                    VolumeRole::StructureCoherence,
                    "RAM GST",
                    "3D Structure Tensor",
                    Arc::new(InMemoryVolume::new(s, dip.coherence)),
                );
                flags.volumes_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "compute_dip_volumes",
                    format!("Computed 4 GST Dip/Coherence volumes in {ms:.1} ms"),
                    ms,
                );
                json!({
                    "dip_il_id": il_id.0,
                    "dip_xl_id": xl_id.0,
                    "dip_mag_id": mag_id.0,
                    "coherence_id": coh_id.0,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::ComputeSweetnessDag => {
                let raw = self.volumes.primary_raw().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let dag = AttributeDag::preset_sweetness("raw");
                let mut map = HashMap::new();
                map.insert("raw".to_string(), &brick);
                let out = dag.execute(&map, s.z.step, self.engine)?;
                let id = self.volumes.upsert(
                    "Sweetness (DAG)",
                    VolumeRole::Attribute,
                    "RAM DAG",
                    "Envelope / sqrt(|InstFreq|)",
                    Arc::new(InMemoryVolume::new(s, out)),
                );
                flags.volumes_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "compute_sweetness_dag",
                    format!("Computed Sweetness volume (id={}) in {ms:.1} ms", id.0),
                    ms,
                );
                json!({ "volume_id": id.0, "elapsed_ms": ms })
            }

            AgentCommand::SeedAndTrackHorizon {
                name,
                seed_il,
                seed_xl,
                seed_z,
                min_correlation,
            } => {
                let raw = self.volumes.primary_raw().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let cfg = TrackerConfig {
                    min_correlation: min_correlation.clamp(0.3, 0.99),
                    ..Default::default()
                };
                let si = seed_il.min(s.n_il().saturating_sub(1));
                let sx = seed_xl.min(s.n_xl().saturating_sub(1));
                let snapped = HorizonTracker::snap_seed(&brick, si, sx, seed_z, &cfg);
                let mut h = Horizon3D::new(name.clone(), s.n_il(), s.n_xl(), [0.25, 0.92, 0.65, 0.95]);
                h.seeds.push(SeedPoint {
                    il_idx: si,
                    xl_idx: sx,
                    z_idx: snapped,
                });
                let picks = HorizonTracker::track_from_seeds(&brick, &mut h, &cfg);
                let oracle = verify_horizon_oracle(&h, &brick, &s, self.wells, self.horizons);
                if let Some(slot) = self
                    .horizons
                    .iter_mut()
                    .find(|x| x.name.eq_ignore_ascii_case(&name))
                {
                    *slot = h;
                } else {
                    self.horizons.push(h);
                }
                flags.interp_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "seed_and_track_horizon",
                    format!("Tracked '{name}' ({picks} picks, oracle={:.0}%)", oracle.quality_score * 100.0),
                    ms,
                );
                json!({
                    "name": name,
                    "snapped_seed_z": snapped,
                    "pick_count": picks,
                    "oracle": oracle,
                })
            }

            AgentCommand::ExtractHorizonAttribute {
                horizon_name,
                mode,
                half_window,
            } => {
                let h = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?
                    .clone();
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let m = match mode.to_ascii_lowercase().as_str() {
                    "amplitude" | "amp" => HorizonAttrMode::Amplitude,
                    "max_abs" => HorizonAttrMode::MaxAbsWindow { half_window },
                    "mean_pos" => HorizonAttrMode::MeanPositive { half_window },
                    "max_pos" => HorizonAttrMode::MaxPositive { half_window },
                    "min_neg" => HorizonAttrMode::MinNegative { half_window },
                    "reflection_intensity" | "ri" => HorizonAttrMode::ReflectionIntensity {
                        half_window,
                        dt_ms_x10: (s.z.step * 10.0).round().clamp(1.0, 1000.0) as u16,
                    },
                    _ => HorizonAttrMode::RmsWindow { half_window },
                };
                let map = extract_horizon_attribute(&brick, &h, m);
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "extract_horizon_attribute",
                    format!("Extracted {} ({} valid pts)", map.name, map.valid_count),
                    ms,
                );
                json!({
                    "name": map.name,
                    "valid_count": map.valid_count,
                    "min": map.min,
                    "max": map.max,
                    "mean": map.mean,
                })
            }

            AgentCommand::ExtractGeobodies {
                volume_id,
                threshold_sigma,
                min_voxels,
                max_bodies,
            } => {
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?,
                    None => self.volumes.active(),
                }
                .clone();
                let s = entry.store.survey().clone();
                let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
                let use_abs = entry.meta.role.is_symmetric();
                let thr = (entry.meta.stats.rms * threshold_sigma.max(0.5)).max(1e-5);
                let bodies = extract_geobodies(
                    &brick,
                    &s,
                    thr,
                    use_abs,
                    min_voxels.max(5),
                    max_bodies.clamp(1, 20),
                    format!("Agent geobody scan ({} >= {:.2})", entry.meta.name, thr),
                );
                let summaries: Vec<_> = bodies
                    .iter()
                    .map(|g| {
                        json!({
                            "name": g.name,
                            "voxels": g.voxel_count(),
                            "grv_m3": g.gross_rock_volume_m3,
                            "snr": g.snr,
                            "peak": g.peak_value,
                            "centroid_grid": g.centroid_grid,
                            "bbox_min": g.bbox_min,
                            "bbox_max": g.bbox_max,
                        })
                    })
                    .collect();
                *self.geobodies = bodies;
                flags.geobodies_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "extract_geobodies",
                    format!("Extracted {} geobodies at thr={thr:.2}", summaries.len()),
                    ms,
                );
                json!({ "threshold": thr, "geobodies": summaries })
            }

            AgentCommand::VerifyHorizonOracle { horizon_name } => {
                let h = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?;
                let raw = self.volumes.primary_raw();
                let s = raw.store.survey();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(s));
                let rep = verify_horizon_oracle(h, &brick, s, self.wells, self.horizons);
                serde_json::to_value(&rep).map_err(|e| e.to_string())?
            }

            AgentCommand::VerifyWellTieOracle {
                well_name,
                wavelet_hz,
            } => {
                let w = self
                    .wells
                    .iter()
                    .find(|w| w.name.eq_ignore_ascii_case(&well_name))
                    .ok_or_else(|| format!("Well '{well_name}' not found"))?;
                let raw = self.volumes.primary_raw();
                let s = raw.store.survey();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(s));
                let rep = compute_well_tie_oracle(w, &brick, s, wavelet_hz);
                json!({
                    "well_name": rep.well_name,
                    "wavelet_hz": rep.wavelet_hz,
                    "zero_lag_corr": rep.zero_lag_corr,
                    "best_corr": rep.best_corr,
                    "best_lag_samples": rep.best_lag_samples,
                    "best_lag_z_units": rep.best_lag_z_units,
                    "polarity_reversed": rep.polarity_reversed,
                    "samples_used": rep.samples_used,
                    "passed": rep.passed,
                    "diagnostics": rep.diagnostics,
                })
            }

            AgentCommand::VerifyRgtOracle => {
                let rgt = self
                    .volumes
                    .get_by_role(VolumeRole::RelativeGeologicTime)
                    .ok_or_else(|| "No RGT volume registered".to_string())?;
                let s = rgt.store.survey();
                let brick = rgt.store.read_brick(TrcKeyZSampling::full(s));
                let rep = verify_rgt_oracle(&brick, self.horizons, s);
                serde_json::to_value(&rep).map_err(|e| e.to_string())?
            }

            AgentCommand::RunSpectrumQc => {
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let spec = compute_amplitude_spectrum(&brick, s.z.step.max(1.0));
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "run_spectrum_qc",
                    format!(
                        "Dom {:.1} Hz, BW {:.1}-{:.1} Hz ({:.2} oct), DC {:.1}%",
                        spec.dominant_freq_hz,
                        spec.bandwidth_low_hz,
                        spec.bandwidth_high_hz,
                        spec.octave_bandwidth,
                        spec.dc_ratio * 100.0
                    ),
                    ms,
                );
                json!({
                    "volume": raw.meta.name,
                    "dominant_freq_hz": spec.dominant_freq_hz,
                    "bandwidth_low_hz": spec.bandwidth_low_hz,
                    "bandwidth_high_hz": spec.bandwidth_high_hz,
                    "octave_bandwidth": spec.octave_bandwidth,
                    "dc_ratio": spec.dc_ratio,
                    "dc_leakage_warning": spec.dc_ratio > 0.15,
                    "suggested_rgb_spread_hz": spec.suggested_rgb_spread_hz,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::RunGsdRgbProbe {
                freq_r_hz,
                freq_g_hz,
                freq_b_hz,
                cycles,
                phase_deg,
                correlation,
                horizon_name,
                base_horizon_name,
                stratal_alpha,
                half_window,
            } => {
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let mode = if correlation {
                    GsdMode::Correlation
                } else {
                    GsdMode::Convolution
                };
                let freqs = [freq_r_hz, freq_g_hz, freq_b_hz];
                let rgb = compute_gsd_rgb(
                    &brick,
                    s.z.step.max(1.0),
                    freqs,
                    cycles,
                    phase_deg,
                    mode,
                    0.5,
                    self.engine,
                );

                let mean_of = |vals: &[f32]| -> f32 {
                    let mut sum = 0.0f64;
                    let mut cnt = 0usize;
                    for &v in vals {
                        if v.is_finite() {
                            sum += v as f64;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 }
                };

                let probe_json = if let Some(hname) = &horizon_name {
                    let top = self
                        .horizons
                        .iter()
                        .find(|h| h.name.eq_ignore_ascii_case(hname))
                        .ok_or_else(|| format!("Horizon '{hname}' not found"))?;
                    let probe = if let Some(bname) = &base_horizon_name {
                        let base = self
                            .horizons
                            .iter()
                            .find(|h| h.name.eq_ignore_ascii_case(bname))
                            .ok_or_else(|| format!("Base horizon '{bname}' not found"))?;
                        extract_stratal_rgb_probe(
                            &rgb.low_band,
                            &rgb.mid_band,
                            &rgb.high_band,
                            top,
                            base,
                            stratal_alpha,
                            half_window,
                            freqs,
                        )
                    } else {
                        extract_horizon_rgb_probe(
                            &rgb.low_band,
                            &rgb.mid_band,
                            &rgb.high_band,
                            top,
                            half_window,
                            freqs,
                        )
                    };
                    json!({
                        "label": probe.label,
                        "is_stratal": probe.is_stratal,
                        "valid_count": probe.valid_count,
                        "mean_r": mean_of(&probe.r_grid),
                        "mean_g": mean_of(&probe.g_grid),
                        "mean_b": mean_of(&probe.b_grid),
                    })
                } else {
                    json!({
                        "label": "Full 3D GSD RGB Volumes",
                        "mean_r": mean_of(&rgb.low_band.data),
                        "mean_g": mean_of(&rgb.mid_band.data),
                        "mean_b": mean_of(&rgb.high_band.data),
                    })
                };

                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "run_gsd_rgb_probe",
                    format!(
                        "GSD RGB {:.0}/{:.0}/{:.0} Hz ({cycles:.1}c, {phase_deg:+.0}°)",
                        freqs[0], freqs[1], freqs[2]
                    ),
                    ms,
                );
                json!({
                    "freqs_hz": freqs,
                    "tuning_thickness_ms": [
                        tuning_thickness_ms(freqs[0]),
                        tuning_thickness_ms(freqs[1]),
                        tuning_thickness_ms(freqs[2]),
                    ],
                    "cycles": cycles,
                    "phase_deg": phase_deg,
                    "mode": if correlation { "correlation" } else { "convolution" },
                    "probe": probe_json,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::RunFrequencyForwardModel {
                well_name,
                freq_min_hz,
                freq_max_hz,
                step_hz,
            } => {
                let w = self
                    .wells
                    .iter()
                    .find(|w| w.name.eq_ignore_ascii_case(&well_name))
                    .ok_or_else(|| format!("Well '{well_name}' not found"))?;
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let rep = run_frequency_sweep_forward_model(
                    w,
                    &brick,
                    &s,
                    freq_min_hz,
                    freq_max_hz,
                    step_hz,
                    None,
                    10,
                );
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "run_frequency_forward_model",
                    format!(
                        "Well '{}' sweep {:.0}-{:.0} Hz: best tie {:.1} Hz (|r|={:.2}), tuning {:.1} Hz",
                        w.name,
                        rep.freq_min_hz,
                        rep.freq_max_hz,
                        rep.optimal_tie_freq_hz,
                        rep.optimal_tie_corr,
                        rep.tuning_peak_freq_hz
                    ),
                    ms,
                );
                serde_json::to_value(rep).map_err(|e| e.to_string())?
            }

            AgentCommand::CheckAttributeQcGate {
                horizon_name,
                corr_threshold,
                gsd_freq_hz,
            } => {
                let h = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?
                    .clone();
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let dt_ms = s.z.step.max(1.0);
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));

                // Extract multi-family attribute suite on the target horizon
                let m_rms = extract_horizon_attribute(
                    &brick,
                    &h,
                    HorizonAttrMode::RmsWindow { half_window: 3 },
                );
                let m_ri = extract_horizon_attribute(
                    &brick,
                    &h,
                    HorizonAttrMode::ReflectionIntensity {
                        half_window: 3,
                        dt_ms_x10: (dt_ms * 10.0).round().clamp(1.0, 1000.0) as u16,
                    },
                );
                let m_maxp = extract_horizon_attribute(
                    &brick,
                    &h,
                    HorizonAttrMode::MaxPositive { half_window: 3 },
                );
                let m_minn = extract_horizon_attribute(
                    &brick,
                    &h,
                    HorizonAttrMode::MinNegative { half_window: 3 },
                );

                let env_brick = self
                    .engine
                    .compute_full_brick(&brick, &AttributeKind::Envelope, dt_ms)
                    .0;
                let m_env = extract_horizon_attribute(&env_brick, &h, HorizonAttrMode::Amplitude);

                let gsd_c = self
                    .engine
                    .compute_full_brick(
                        &brick,
                        &AttributeKind::Gsd {
                            freq_hz: gsd_freq_hz,
                            cycles: 3.0,
                            phase_deg: 0.0,
                            mode: GsdMode::Correlation,
                            max_filter_len: 0.5,
                        },
                        dt_ms,
                    )
                    .0;
                let gsd_lo = self
                    .engine
                    .compute_full_brick(
                        &brick,
                        &AttributeKind::Gsd {
                            freq_hz: (gsd_freq_hz - 2.0).max(5.0),
                            cycles: 3.0,
                            phase_deg: 0.0,
                            mode: GsdMode::Correlation,
                            max_filter_len: 0.5,
                        },
                        dt_ms,
                    )
                    .0;
                let gsd_hi = self
                    .engine
                    .compute_full_brick(
                        &brick,
                        &AttributeKind::Gsd {
                            freq_hz: (gsd_freq_hz + 2.0).min(120.0),
                            cycles: 3.0,
                            phase_deg: 0.0,
                            mode: GsdMode::Correlation,
                            max_filter_len: 0.5,
                        },
                        dt_ms,
                    )
                    .0;
                let m_gsd = extract_horizon_attribute(&gsd_c, &h, HorizonAttrMode::Amplitude);
                let m_gsd_lo = extract_horizon_attribute(&gsd_lo, &h, HorizonAttrMode::Amplitude);
                let m_gsd_hi = extract_horizon_attribute(&gsd_hi, &h, HorizonAttrMode::Amplitude);

                let sim_brick = self
                    .engine
                    .compute_full_brick(
                        &brick,
                        &AttributeKind::Similarity {
                            il_stepout: 1,
                            xl_stepout: 1,
                            z_half_window: 4,
                        },
                        dt_ms,
                    )
                    .0;
                let m_sim = extract_horizon_attribute(&sim_brick, &h, HorizonAttrMode::Amplitude);

                let stability = verify_slice_parameter_stability(
                    format!("GSD {gsd_freq_hz:.0} Hz ±2 Hz"),
                    &m_gsd,
                    &m_gsd_lo,
                    &m_gsd_hi,
                    0.70,
                );
                let rep = evaluate_attribute_qc_stop_gate(
                    &[
                        ("RMS", &m_rms),
                        ("ReflectionIntensity", &m_ri),
                        ("MaxPositive", &m_maxp),
                        ("MinNegative", &m_minn),
                        ("Envelope", &m_env),
                        ("GSD", &m_gsd),
                        ("Similarity", &m_sim),
                    ],
                    corr_threshold,
                    Some(stability),
                );
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "check_attribute_qc_gate",
                    format!(
                        "QC Stop-Gate on '{}': passed={}, retained {}/{} independent attrs",
                        h.name,
                        rep.passed,
                        rep.retained_attributes.len(),
                        rep.attribute_names.len()
                    ),
                    ms,
                );
                serde_json::to_value(rep).map_err(|e| e.to_string())?
            }

            AgentCommand::RenderVisualProbe {
                kind,
                index,
                output_path,
                volume_id,
                horizon_name,
                x_curve,
                y_curve,
            } => {
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?,
                    None => self.volumes.active(),
                }
                .clone();
                let out_p = Path::new(&output_path);
                let meta = match kind.to_ascii_lowercase().as_str() {
                    "inline" => render_section_probe_png(
                        entry.store.as_ref(),
                        SliceAxis::Inline,
                        index,
                        self.horizons,
                        self.wells,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        out_p,
                    )?,
                    "crossline" => render_section_probe_png(
                        entry.store.as_ref(),
                        SliceAxis::Crossline,
                        index,
                        self.horizons,
                        self.wells,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        out_p,
                    )?,
                    "zslice" => render_section_probe_png(
                        entry.store.as_ref(),
                        SliceAxis::ZSlice,
                        index,
                        self.horizons,
                        self.wells,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        out_p,
                    )?,
                    "horizon_rms" => {
                        let h = if let Some(hn) = horizon_name {
                            self.horizons
                                .iter()
                                .find(|h| h.name.eq_ignore_ascii_case(&hn))
                                .ok_or_else(|| format!("Horizon '{hn}' not found"))?
                        } else {
                            self.horizons
                                .first()
                                .ok_or_else(|| "No horizons available".to_string())?
                        };
                        let s = entry.store.survey();
                        let brick = entry.store.read_brick(TrcKeyZSampling::full(s));
                        let map = extract_horizon_attribute(
                            &brick,
                            h,
                            HorizonAttrMode::RmsWindow { half_window: 4 },
                        );
                        render_horizon_map_probe_png(&map, self.wells, out_p)?
                    }
                    "well_composite" => {
                        render_well_composite_probe_png(entry.store.as_ref(), self.wells, out_p)?
                    }
                    "crossplot" => render_crossplot_probe_png(
                        self.wells,
                        x_curve.as_deref().unwrap_or("GR"),
                        y_curve.as_deref().unwrap_or("RHOB"),
                        out_p,
                    )?,
                    other => return Err(format!("Unknown visual probe kind '{other}'")),
                };
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "render_visual_probe",
                    format!("Rendered {} probe -> {}", meta.kind, meta.path),
                    ms,
                );
                serde_json::to_value(&meta).map_err(|e| e.to_string())?
            }

            AgentCommand::RunDiscoveryScan => {
                let raw = self.volumes.primary_raw().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let scan = run_autonomous_discovery_scan(&brick, &s, self.horizons, self.wells);
                *self.geobodies = scan.geobodies;
                *self.hypotheses = scan.hypotheses;
                flags.geobodies_changed = true;
                flags.hypotheses_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "run_discovery_scan",
                    format!(
                        "Emitted {} proposed hypotheses + {} geobodies in {ms:.0} ms",
                        self.hypotheses.len(),
                        self.geobodies.len()
                    ),
                    ms,
                );
                json!({
                    "hypotheses": &*self.hypotheses,
                    "geobody_count": self.geobodies.len(),
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::ListHypotheses => {
                serde_json::to_value(&*self.hypotheses).map_err(|e| e.to_string())?
            }

            AgentCommand::ReviewHypothesis {
                hypothesis_id,
                accept,
            } => {
                let Some(h) = self.hypotheses.iter_mut().find(|h| h.id == hypothesis_id) else {
                    return Err(format!("Hypothesis #{hypothesis_id} not found"));
                };
                h.status = if accept {
                    FindingStatus::Accepted
                } else {
                    FindingStatus::Rejected
                };
                flags.hypotheses_changed = true;
                let title = h.title.clone();
                let status_str = h.status.badge().to_string();
                self.record_provenance(
                    actor,
                    "review_hypothesis",
                    format!("Hypothesis #{hypothesis_id} ('{title}') -> {status_str}"),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                json!({
                    "hypothesis_id": hypothesis_id,
                    "title": title,
                    "status": status_str,
                })
            }

            AgentCommand::GetProvenanceLog => {
                serde_json::to_value(&*self.provenance).map_err(|e| e.to_string())?
            }

            AgentCommand::SelectVolume { volume_id } => {
                if !self.volumes.set_active(VolumeId(volume_id)) {
                    return Err(format!("VolumeId({volume_id}) not found"));
                }
                flags.volumes_changed = true;
                let meta = self.volumes.active().meta.clone();
                self.record_provenance(
                    actor,
                    "select_volume",
                    format!("Active volume -> {} [{}]", meta.name, meta.role.short_badge()),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                json!({ "active_volume": meta })
            }

            // Headless graceful handlers for desktop-UI-specific commands
            AgentCommand::FocusGrid {
                il_idx,
                xl_idx,
                z_idx,
            } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "il_idx": il_idx,
                "xl_idx": xl_idx,
                "z_idx": z_idx,
                "note": "No live desktop window attached; command recorded in headless mode."
            }),

            AgentCommand::SetCamera {
                yaw_deg,
                pitch_deg,
                distance,
                reset,
            } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "distance": distance,
                "reset": reset,
                "note": "No live desktop window attached."
            }),

            AgentCommand::OpenVizWindow {
                kind,
                tile_2up,
                axis,
                map_mode,
            } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "kind": kind,
                "tile_2up": tile_2up,
                "axis": axis,
                "map_mode": map_mode,
                "note": "No live desktop window attached."
            }),

            AgentCommand::CaptureLiveViewport { output_path } => {
                // In headless mode, fall back to rendering the center inline visual probe PNG!
                let entry = self.volumes.active().clone();
                let mid_il = entry.store.survey().n_il() / 2;
                let meta = render_section_probe_png(
                    entry.store.as_ref(),
                    SliceAxis::Inline,
                    mid_il,
                    self.horizons,
                    self.wells,
                    entry.meta.role.default_colormap(),
                    entry.meta.role.is_symmetric(),
                    Path::new(&output_path),
                )?;
                json!({
                    "execution_mode": execution_mode,
                    "live_gui_capture": false,
                    "fallback_probe": meta,
                })
            }

            AgentCommand::GetLiveUiState => json!({
                "execution_mode": execution_mode,
                "gui_attached": false,
                "active_volume_id": self.volumes.active_id().0,
            }),
        };
        Ok((val, flags))
    }
}
