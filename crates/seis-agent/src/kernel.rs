use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use seis_attrib::{
    AttributeDag, AttributeEngine, AttributeKind, DipConfig, GsdMode, VolumeOpParams,
    compute_amplitude_spectrum, compute_structure_tensor_dip, execute_volume_op,
    resolve_volume_op, tuning_thickness_ms,
};
use seis_core::{SliceAxis, TrcKeyZSampling, VolumeBrick};
use seis_interp::{
    EvidenceItem, FaultExtractParams, FaultSurface, FindingStatus, Geobody3D, GeologicalHypothesis,
    GeologicalStructure, GeologicalSynthesis, GeometryRef, GridAlgorithm, GridInterpMode,
    GridScope, HighlightState, Horizon3D, HorizonAttrMode, HorizonGridConfig, HorizonTracker,
    InterpGridRegion, PointSet3D, Polygon3D, SeedPoint, SeismicTrendInputs, StructureRenderMode,
    StructureScanMode, StructureScanParams, StructureStatus, TrackEvent, TrackerConfig, WellBore,
    canonical_kind_label, compute_isopach, compute_polygon_roi_stats, compute_well_tie_oracle,
    default_color_for_structure_kind, detect_gas_dhi_anomalies, detect_salt_diapirs,
    evaluate_attribute_qc_stop_gate, extract_fault_surfaces, extract_geobodies,
    extract_horizon_attribute, extract_horizon_azimuth_map, extract_horizon_curvature_map,
    extract_horizon_dip_map, extract_horizon_rgb_probe, extract_horizon_structure_map,
    extract_stratal_rgb_probe, generate_synthetic_pointsets, generate_synthetic_wells,
    grid_horizon_seismic_guided, intersect_fault_with_horizon, run_autonomous_discovery_scan,
    run_frequency_sweep_forward_model, seismic_structure_scan, verify_horizon_oracle,
    verify_rgt_oracle, verify_slice_parameter_stability,
};
use seis_io::{
    InMemoryVolume, SyntheticConfig, VolumeId, VolumeRegistry, VolumeRole, VolumeStore,
    generate_synthetic_volume, write_segy_file,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::datasets::try_load_f3_dataset_from;
use crate::probes::{
    CartographicMapStyle, render_arbitrary_line_probe_png, render_cartographic_surface_map_png,
    render_crossplot_probe_png, render_section_probe_annotated_png,
    render_well_composite_probe_png,
};
use crate::undo::{DEFAULT_MAX_UNDO_STEPS, WorkspaceSnapshot, WorkspaceUndoStack};

pub use seis_ops::SafetyTier;

/// Persistent project-scoped geological fact/convention remembered across sessions
/// and automatically injected into the AI copilot's live context summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GeologicalMemoryEntry {
    pub id: u64,
    /// Category tag: `"polarity"`, `"stratigraphy"`, `"structure"`, `"well"`, `"convention"`, `"rejected"`, or `"note"`.
    pub category: String,
    /// Concise, durable geological fact or convention.
    pub fact: String,
    /// Origin (`"user"` or `"agent"`).
    #[serde(default = "default_memory_source")]
    pub source: String,
    /// Optional confidence in `[0.0, 1.0]`.
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub created_unix_ms: u64,
}

fn default_memory_source() -> String {
    "agent".to_string()
}

/// Durable project-scoped geological memory persisted to `agent/geology_memory.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ProjectGeologicalMemory {
    #[serde(default)]
    pub next_id: u64,
    #[serde(default)]
    pub entries: Vec<GeologicalMemoryEntry>,
}

impl ProjectGeologicalMemory {
    pub fn add(
        &mut self,
        category: impl Into<String>,
        fact: impl Into<String>,
        source: impl Into<String>,
        confidence: Option<f32>,
    ) -> GeologicalMemoryEntry {
        let cat = {
            let raw = category.into();
            let t = raw.trim().to_ascii_lowercase();
            if t.is_empty() {
                "note".to_string()
            } else {
                t
            }
        };
        let fact_clean = fact.into().trim().to_string();
        let src = {
            let s = source.into();
            let t = s.trim();
            if t.is_empty() {
                "agent".to_string()
            } else {
                t.to_string()
            }
        };
        let conf = confidence.map(|c| c.clamp(0.0, 1.0));
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        // Deduplicate exact (case-insensitive) facts by updating category/confidence/timestamp in place
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.fact.eq_ignore_ascii_case(&fact_clean))
        {
            existing.category = cat;
            existing.fact = fact_clean;
            existing.source = src;
            if conf.is_some() {
                existing.confidence = conf;
            }
            existing.created_unix_ms = now;
            return existing.clone();
        }

        let max_existing = self.entries.iter().map(|e| e.id).max().unwrap_or(0);
        if self.next_id <= max_existing {
            self.next_id = max_existing + 1;
        }
        let id = self.next_id.max(1);
        self.next_id = id + 1;
        let entry = GeologicalMemoryEntry {
            id,
            category: cat,
            fact: fact_clean,
            source: src,
            confidence: conf,
            created_unix_ms: now,
        };
        self.entries.push(entry.clone());
        entry
    }

    pub fn remove(&mut self, id: u64) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.id != id);
        self.entries.len() < before
    }

    pub fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        n
    }

    /// Format a compact, token-efficient summary block for automatic injection into agent prompts.
    pub fn format_for_prompt(&self, max_entries: usize) -> Option<String> {
        if self.entries.is_empty() || max_entries == 0 {
            return None;
        }
        let mut out = String::from("ProjectGeologicalMemory (durable across sessions):");
        for e in self.entries.iter().rev().take(max_entries).rev() {
            if let Some(c) = e.confidence {
                out.push_str(&format!(
                    "\n- [#{} {}] {} ({}, {:.0}%)",
                    e.id,
                    e.category,
                    e.fact,
                    e.source,
                    c * 100.0
                ));
            } else {
                out.push_str(&format!(
                    "\n- [#{} {}] {} ({})",
                    e.id, e.category, e.fact, e.source
                ));
            }
        }
        Some(out)
    }
}

/// Replayable provenance entry recording every human or autonomous-agent action.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceEntry {
    pub seq: u64,
    #[serde(default)]
    pub timestamp_unix_ms: u64,
    #[serde(default)]
    pub turn_id: Option<u64>,
    pub actor: String,
    pub command_name: String,
    #[serde(default)]
    pub command_json: Option<serde_json::Value>,
    #[serde(default)]
    pub affected_objects: Vec<String>,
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
        #[serde(default)]
        index: usize,
        output_path: String,
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default)]
        horizon_name: Option<String>,
        #[serde(default)]
        x_curve: Option<String>,
        #[serde(default)]
        y_curve: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        view: Option<String>,
        #[serde(default)]
        yaw_deg: Option<f32>,
        #[serde(default)]
        pitch_deg: Option<f32>,
        #[serde(default)]
        distance: Option<f32>,
        #[serde(default)]
        show_slices: Option<bool>,
        #[serde(default)]
        show_horizon_diff: Option<String>,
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
        #[serde(default)]
        horizon_name: Option<String>,
        #[serde(default)]
        shaded_relief: Option<bool>,
        #[serde(default)]
        sun_azimuth_deg: Option<f32>,
        #[serde(default)]
        banded_contours: Option<bool>,
        #[serde(default)]
        map_colormap: Option<String>,
        #[serde(default)]
        contour_style: Option<String>,
        #[serde(default)]
        show_graticule: Option<bool>,
        #[serde(default)]
        show_closures: Option<bool>,
    },
    /// Open or update an arbitrary `A — A'` seismic cross-section along `[il, xl]` waypoints
    /// synchronized with the 2D Surface Map (and optionally render an annotated PNG probe).
    OpenArbitraryLine {
        waypoints: Vec<[f32; 2]>,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        tile_2up: Option<bool>,
        #[serde(default)]
        output_path: Option<String>,
    },
    SelectVolume {
        volume_id: usize,
    },
    ComputeAttributeVolume {
        input_volume_id: Option<usize>,
        operator: String,
        output_name: Option<String>,
        activate: bool,
        half_window: Option<usize>,
        low_hz: Option<f32>,
        high_hz: Option<f32>,
        freq_hz: Option<f32>,
        cycles: Option<f32>,
        phase_deg: Option<f32>,
        correlation: Option<bool>,
        max_filter_len: Option<f32>,
        il_stepout: Option<usize>,
        xl_stepout: Option<usize>,
        radius_xy: Option<usize>,
        smooth_xy: Option<usize>,
        smooth_z: Option<usize>,
        max_dip: Option<f32>,
    },
    ConfigureRgbBlend {
        source_mode: String,
        input_volume_id: Option<usize>,
        freqs_hz: Option<[f32; 3]>,
        cycles: Option<f32>,
        phase_deg: Option<f32>,
        gsd_mode: Option<String>,
        save_gsd_volumes: Option<bool>,
        vol_r_id: Option<usize>,
        vol_g_id: Option<usize>,
        vol_b_id: Option<usize>,
        geometry: String,
        horizon_name: Option<String>,
        top_horizon_name: Option<String>,
        base_horizon_name: Option<String>,
        stratal_alpha: Option<f32>,
        half_window: Option<usize>,
        smooth_horizon: Option<bool>,
        fill_horizon_gaps: Option<bool>,
        scaling_mode: Option<String>,
        clip_pct: Option<f32>,
        log_scale: Option<bool>,
        open_window: bool,
    },
    ManageTabs {
        focus_tab_index: Option<usize>,
        close_tab_index: Option<usize>,
        tile_2up: Option<bool>,
        ribbon_tab: Option<String>,
        inspector_open: Option<bool>,
        drawer_open: Option<bool>,
    },
    SetDisplay {
        colormap: Option<String>,
        clip_min: Option<f32>,
        clip_max: Option<f32>,
        auto_clip: Option<bool>,
        symmetric: Option<bool>,
        reverse: Option<bool>,
        z_exaggeration: Option<f32>,
        overlay_enabled: Option<bool>,
        overlay_colormap: Option<String>,
        overlay_opacity: Option<f32>,
        cloud_enabled: Option<bool>,
        cloud_deadband: Option<f32>,
        cloud_density: Option<f32>,
        #[serde(default)]
        cloud_opacity_mode: Option<String>,
        #[serde(default)]
        cloud_gradient_weight: Option<f32>,
        #[serde(default)]
        cloud_shadow_strength: Option<f32>,
        #[serde(default)]
        cloud_tricubic: Option<bool>,
        #[serde(default)]
        cloud_crop_il: Option<[f32; 2]>,
        #[serde(default)]
        cloud_crop_xl: Option<[f32; 2]>,
        #[serde(default)]
        cloud_crop_z: Option<[f32; 2]>,
        #[serde(default)]
        show_contours: Option<bool>,
        #[serde(default)]
        contour_interval: Option<f32>,
        #[serde(default)]
        shaded_relief: Option<bool>,
        #[serde(default)]
        sun_azimuth_deg: Option<f32>,
        #[serde(default)]
        banded_contours: Option<bool>,
        #[serde(default)]
        map_colormap: Option<String>,
        #[serde(default)]
        contour_style: Option<String>,
        #[serde(default)]
        show_graticule: Option<bool>,
        #[serde(default)]
        show_closures: Option<bool>,
        #[serde(default)]
        swipe_enabled: Option<bool>,
        #[serde(default)]
        swipe_split: Option<f32>,
        #[serde(default)]
        swipe_blink_b: Option<bool>,
        #[serde(default)]
        swipe_compare_mode: Option<String>,
        #[serde(default)]
        swipe_compare_volume_id: Option<usize>,
    },
    SetObjectVisibility {
        show_inline: Option<bool>,
        show_crossline: Option<bool>,
        show_zslice: Option<bool>,
        show_volume_cloud: Option<bool>,
        horizon_name: Option<String>,
        horizon_visible: Option<bool>,
        fault_name: Option<String>,
        fault_visible: Option<bool>,
        well_name: Option<String>,
        well_visible: Option<bool>,
        geobody_id: Option<usize>,
        geobody_visible: Option<bool>,
        pointset_name: Option<String>,
        pointset_visible: Option<bool>,
        polygon_name: Option<String>,
        polygon_visible: Option<bool>,
        pin_well_names: Option<Vec<String>>,
        pin_log_tracks: Option<Vec<String>>,
    },
    ManageHorizon {
        action: String,
        horizon_name: String,
        base_horizon_name: Option<String>,
        smooth_passes: Option<usize>,
        fill_gaps: Option<bool>,
        create_copy: Option<bool>,
    },
    AddFaultStick {
        fault_name: String,
        points: Vec<[f32; 3]>,
    },
    AddPointPick {
        pointset_name: String,
        il: f32,
        xl: f32,
        z: f32,
        label: String,
    },
    ManagePolygon {
        action: String,
        name: String,
        category: Option<String>,
        color_hex: Option<String>,
        closed: Option<bool>,
        filled: Option<bool>,
        visible: Option<bool>,
        notes: Option<String>,
        vertices: Option<Vec<[f32; 3]>>,
    },
    StatsPolygon {
        name: String,
        volume_id: Option<usize>,
        z_min: Option<usize>,
        z_max: Option<usize>,
        horizon_name: Option<String>,
        half_window: Option<usize>,
    },
    InterpretGrid {
        horizon_name: String,
        mode: String,
        volume_id: Option<usize>,
        il_min: Option<usize>,
        il_max: Option<usize>,
        xl_min: Option<usize>,
        xl_max: Option<usize>,
        z_min: Option<usize>,
        z_max: Option<usize>,
        il_step: Option<usize>,
        xl_step: Option<usize>,
        polygon_name: Option<String>,
        seeds: Option<Vec<[f32; 3]>>,
        event: Option<String>,
        min_correlation: Option<f32>,
        max_dip: Option<usize>,
        dip_guided: Option<bool>,
        snap_after_interpolate: Option<bool>,
        smooth_passes: Option<usize>,
        show_grid_box: Option<bool>,
    },
    SetCrossplot {
        x_curve: Option<String>,
        y_curve: Option<String>,
        brush: Option<[f32; 4]>,
        clear_brush: Option<bool>,
        open_window: Option<bool>,
    },
    BuildHorizonRgt {
        horizon_name: Option<String>,
        open_wheeler: Option<bool>,
    },
    /// Transform interpretation objects (horizons, faults, geobodies, polygons, point sets,
    /// structures) and/or a flattened volume between Flattened (Wheeler) space and Original space
    /// using the workspace's RGT / shift volume.
    TransformRgtDomain {
        /// `"flattened_to_original"` (default) or `"original_to_flattened"`.
        direction: Option<String>,
        /// Optional `"all"` (default) or comma-separated subset of
        /// `"horizons,faults,geobodies,polygons,point_sets,structures"`.
        object_types: Option<String>,
        /// Optional comma-separated object names (empty = all matching).
        object_names: Option<String>,
        /// Optional volume name to unflatten via `seis.rgt.unflatten_volume`.
        volume_name: Option<String>,
        /// Optional explicit RGT volume name (defaults to `VolumeRole::RelativeGeologicTime`).
        rgt_volume_name: Option<String>,
        /// `"auto"` (default), `"sample_index"`, or `"physical_z"`.
        rgt_units: Option<String>,
        /// Keep originals and create `"<name> (Original)"` / `"<name> (Flattened)"` copies.
        create_copy: Option<bool>,
    },
    ExportArtifact {
        kind: String,
        output_path: String,
        volume_id: Option<usize>,
        horizon_name: Option<String>,
        pointset_name: Option<String>,
        polygon_name: Option<String>,
    },
    ManageSlices {
        action: String,
        axis: Option<String>,
        index: Option<usize>,
        slice_id: Option<u64>,
        volume_id: Option<usize>,
        attribute: Option<String>,
        colormap: Option<String>,
        name: Option<String>,
        visible: Option<bool>,
    },
    CaptureLiveViewport {
        output_path: String,
    },
    GetLiveUiState,
    SaveProject {
        directory: Option<String>,
    },
    /// Manage durable project-scoped geological memory (polarity, verified markers, conventions,
    /// rejected false positives) persisted in `agent/geology_memory.json` and auto-injected into chat.
    ManageMemory {
        action: String,
        #[serde(default)]
        id: Option<u64>,
        #[serde(default)]
        category: Option<String>,
        #[serde(default)]
        fact: Option<String>,
        #[serde(default)]
        confidence: Option<f32>,
        #[serde(default)]
        source: Option<String>,
    },
    /// Create, update, link geometries, review, delete, or synthesize ANY geological structure
    /// (fault, salt diapir, gas show, horizon, channel, closure, reef, custom tag) on one canvas.
    ManageStructures {
        action: String,
        id: Option<usize>,
        name: Option<String>,
        kind: Option<String>,
        color_hex: Option<String>,
        status: Option<String>,
        visible: Option<bool>,
        opacity: Option<f32>,
        render_mode: Option<String>,
        confidence: Option<f32>,
        summary: Option<String>,
        conclusion: Option<String>,
        roi_min: Option<[usize; 3]>,
        roi_max: Option<[usize; 3]>,
        focus_grid: Option<[usize; 3]>,
        horizon_name: Option<String>,
        fault_name: Option<String>,
        geobody_name: Option<String>,
        polygon_name: Option<String>,
        pointset_name: Option<String>,
        related_structures: Option<Vec<String>>,
        evidence_summary: Option<String>,
        evidence_metric: Option<f32>,
        #[serde(default)]
        evidence_artifact_path: Option<String>,
        #[serde(default)]
        evidence_passed: Option<bool>,
        #[serde(default)]
        evidence_source: Option<String>,
        structural_style: Option<String>,
        fluid_and_dhi_notes: Option<String>,
        uncertainties: Option<Vec<String>>,
        recommended_next_steps: Option<Vec<String>>,
    },
    /// Author, inspect, or refine the interactive multi-chapter [`GeologicalStory`] and navigable Story Beats.
    ManageStory {
        action: String,
        title: Option<String>,
        executive_summary: Option<String>,
        data_quality_caveats: Option<Vec<String>>,
        chapter_id: Option<String>,
        chapter_heading: Option<String>,
        chapter_category: Option<String>,
        chapter_narrative: Option<String>,
        beat_id: Option<String>,
        beat_title: Option<String>,
        beat_claim: Option<String>,
        beat_confidence: Option<f32>,
        beat_oracle_verified: Option<bool>,
        beat_focus_grid: Option<[usize; 3]>,
        beat_slice_axis: Option<String>,
        beat_linked_structures: Option<Vec<String>>,
        beat_probe_path: Option<String>,
        beat_alternatives: Option<Vec<String>>,
    },
    /// Run the global Structural & Stratigraphic Framework Consistency Oracle across all faults,
    /// horizons, cutoffs, cross-fault waveform ties, and wells.
    VerifyFramework,
    /// Spotlight 1+ geological structures or an entire category on the unified 3D/2D canvas
    /// (dimming non-spotlighted objects) and optionally fly slices/camera to its centroid.
    HighlightStructures {
        structure_ids: Option<Vec<usize>>,
        structure_names: Option<Vec<String>>,
        category: Option<String>,
        clear: Option<bool>,
        show_labels: Option<bool>,
        focus: Option<bool>,
    },
    /// Multi-attribute 3D seismic-only structure scanner extracting ranked 3D bodies & structures
    /// (bright spots, low-coherence salt diapirs/chimneys, high-sweetness gas shows, fault zones)
    /// optionally constrained to an ROI box and/or a user-sketched 2D polygon footprint.
    SeismicStructureScan {
        volume_id: Option<usize>,
        structure_kind: String,
        name_prefix: Option<String>,
        mode: String,
        sigma: Option<f32>,
        min_val: Option<f32>,
        max_val: Option<f32>,
        min_voxels: Option<usize>,
        max_bodies: Option<usize>,
        roi_min: Option<[usize; 3]>,
        roi_max: Option<[usize; 3]>,
        polygon_name: Option<String>,
        replace_existing: Option<bool>,
    },
    /// Quantitative data queries: trace samples, 2D amplitude patch, horizon Z grid/transect,
    /// or LAS well-log curves so agents reason over real numbers instead of guessing from PNGs.
    QuerySeismic {
        mode: String,
        volume_id: Option<usize>,
        il_idx: Option<usize>,
        xl_idx: Option<usize>,
        z_min: Option<usize>,
        z_max: Option<usize>,
        axis: Option<String>,
        slice_idx: Option<usize>,
        u_min: Option<usize>,
        u_max: Option<usize>,
        v_min: Option<usize>,
        v_max: Option<usize>,
        stride: Option<usize>,
        horizon_name: Option<String>,
        well_name: Option<String>,
        curves: Option<Vec<String>>,
    },
    /// Undo or redo reversible interpretation/structure transactions (including entire agent turns).
    UndoTurn {
        action: String,
        turn_id: Option<u64>,
    },
    /// Automatically extract editable 3D FaultSurface sticks & meshes from a coherence/discontinuity volume.
    ExtractFaults {
        volume_id: Option<usize>,
        threshold: Option<f32>,
        low_is_fault: Option<bool>,
        sigma: Option<f32>,
        min_voxels: Option<usize>,
        min_z_span: Option<usize>,
        max_faults: Option<usize>,
    },
    /// Detect 4-way and fault-bounded structural closures + spill points on an interpreted horizon.
    FindClosures {
        horizon_name: Option<String>,
        min_relief_samples: Option<f32>,
        min_cells: Option<usize>,
        max_closures: Option<usize>,
    },
    /// Specialized multi-attribute Salt Diapir and/or Gas DHI bright-spot detector.
    DetectSaltAndDhi {
        mode: String,
        sigma: Option<f32>,
        min_voxels: Option<usize>,
        max_bodies: Option<usize>,
    },
    /// Falsification-gated 3D fluvial / submarine channel & incised-valley detector (Sweetness +
    /// Most-Negative Curvature + Coherence) emitting 3D geobodies, thalweg centerlines, sinuosity & GRV.
    DetectChannels {
        #[serde(default)]
        sigma_threshold: Option<f32>,
        #[serde(default)]
        min_voxels: Option<usize>,
        #[serde(default)]
        max_channels: Option<usize>,
        #[serde(default)]
        min_aspect_ratio: Option<f32>,
        #[serde(default)]
        persist_attributes: Option<bool>,
    },
    /// Autonomous end-to-end "Interpret Full Survey" pipeline (Spectrum QC -> Attributes ->
    /// Faults + Stratigraphic Surfaces + 3D Channels + Salt Diapirs + Gas DHIs + Closures +
    /// Well-Top Auto-Tie -> Geological Synthesis & Story).
    InterpretFullSurvey {
        #[serde(default)]
        include_attributes: Option<bool>,
        #[serde(default)]
        include_surfaces: Option<bool>,
        #[serde(default)]
        include_faults: Option<bool>,
        #[serde(default)]
        include_channels: Option<bool>,
        #[serde(default)]
        include_salt_dhi: Option<bool>,
        #[serde(default)]
        include_closures: Option<bool>,
        max_faults: Option<usize>,
        #[serde(default)]
        max_horizons: Option<usize>,
        #[serde(default)]
        max_channels: Option<usize>,
        max_bodies: Option<usize>,
        max_closures: Option<usize>,
    },
    /// OpendTect/Petrel-grade fault-aware horizon gridding & interpolation (Minimum Curvature,
    /// Delaunay TIN, or Fault-Aware IDW) with scope/hole-size/fault-barrier controls.
    GridHorizon {
        horizon_name: String,
        algorithm: Option<String>,
        scope: Option<String>,
        max_hole_size: Option<usize>,
        max_search_radius: Option<f32>,
        tension: Option<f32>,
        idw_power: Option<f32>,
        respect_faults: Option<bool>,
        max_fault_tear: Option<f32>,
        polygon_name: Option<String>,
        despike_before: Option<bool>,
        smooth_passes: Option<usize>,
        follow_seismic_trend: Option<bool>,
        snap_to_seismic: Option<bool>,
        min_reflector_corr: Option<f32>,
        event: Option<String>,
        create_copy: Option<bool>,
    },
    /// Compute exact 3D Fault-Plane × Horizon cutoffs, footwall/hanging-wall traces, throw, heave,
    /// dip/strike kinematics, and optionally materialize closed Fault Heave Polygons.
    ComputeFaultHorizonCutoffs {
        horizon_name: String,
        fault_name: Option<String>,
        save_heave_polygons: Option<bool>,
    },
    /// Export a self-contained HTML + Markdown geological interpretation report (with viewport PNGs).
    ExportReport {
        output_dir: Option<String>,
        title: Option<String>,
    },
    /// Discover all registered Rust, wgpu, and hot-loaded Mojo ABI v3/v1 operators + JSON schemas.
    ListOperators {
        category: Option<String>,
        backend: Option<String>,
    },
    /// Execute ANY registered operator (Rust CPU, wgpu GPU, or hot-loaded Mojo ABI v3/v1)
    /// through the unified `RuntimeCatalog` + `JobManager` pipeline with cancel & progress bar.
    RunOperator {
        operator_id: String,
        inputs: Option<serde_json::Value>,
        params: Option<serde_json::Value>,
        output_name: Option<String>,
        activate: bool,
        backend_policy: Option<String>,
    },
    /// Author, compile, crash-sandbox-verify, hot-mount, preview, and optionally run an arbitrary
    /// Pure-Mojo ABI v3 seismic/surface kernel on the active survey without clobbering core plugins.
    MojoCompileAndRun {
        source: String,
        #[serde(default)]
        scaffold: Option<seis_ops::MojoKernelScaffold>,
        /// `"compile_and_verify"` | `"preview_slice"` | `"run_full"` (default `"preview_slice"`).
        #[serde(default = "default_mojo_action")]
        action: String,
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default)]
        horizon_name: Option<String>,
        #[serde(default)]
        params: Option<serde_json::Value>,
        #[serde(default)]
        output_name: Option<String>,
        #[serde(default)]
        activate: bool,
        #[serde(default)]
        preview_axis: Option<String>,
        #[serde(default)]
        preview_index: Option<usize>,
        #[serde(default)]
        preview_output_path: Option<String>,
        #[serde(default = "default_true_flag")]
        save_to_project: bool,
        #[serde(default)]
        skip_sandbox: bool,
    },
    /// Execute a tile-fused multi-kernel `OperatorDag` (mixing Rust, wgpu, built-in Mojo, and
    /// freshly compiled agent Mojo kernels) in a single bounded-memory streaming pass or fast slice preview.
    RunOperatorDag {
        name: String,
        nodes: Vec<serde_json::Value>,
        output_node: usize,
        #[serde(default)]
        volume_bindings: Option<serde_json::Value>,
        #[serde(default)]
        output_name: Option<String>,
        #[serde(default)]
        activate: bool,
        #[serde(default)]
        backend_policy: Option<String>,
        #[serde(default)]
        preview_only: bool,
        #[serde(default)]
        preview_axis: Option<String>,
        #[serde(default)]
        preview_index: Option<usize>,
        #[serde(default)]
        preview_output_path: Option<String>,
    },
    /// Kernel-to-Interpretation bridge: extract connected 3D Geobodies, closed perimeter polygons,
    /// GeologicalStructures, and a GeologicalHypothesis from ANY computed attribute / DAG / custom Mojo volume.
    ExtractFromVolume {
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default = "default_extract_mode")]
        mode: String,
        #[serde(default = "default_extract_thr")]
        threshold: f32,
        #[serde(default = "default_extract_min_vox")]
        min_voxels: usize,
        #[serde(default = "default_extract_max_bodies")]
        max_bodies: usize,
        #[serde(default = "default_extract_class")]
        classification: String,
        #[serde(default)]
        name_prefix: Option<String>,
        #[serde(default = "default_true_flag")]
        create_polygons: bool,
        #[serde(default = "default_true_flag")]
        create_hypothesis: bool,
    },
    /// Bounded-memory pre-interpretation Seismic Data Health & Conditioning Diagnostic.
    DataHealthScan {
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default)]
        auto_condition: bool,
        #[serde(default)]
        activate: bool,
    },
    /// Localized surgical horizon re-tracking strictly inside a bounding box or polygon ROI.
    RetrackHorizonRoi {
        horizon_name: String,
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default)]
        il_min: usize,
        #[serde(default)]
        il_max: usize,
        #[serde(default)]
        xl_min: usize,
        #[serde(default)]
        xl_max: usize,
        #[serde(default)]
        polygon_name: Option<String>,
        #[serde(default)]
        seed: Option<[f32; 3]>,
        #[serde(default = "default_retrack_event")]
        event: String,
        #[serde(default = "default_retrack_corr")]
        min_correlation: f32,
        #[serde(default = "default_retrack_dip")]
        max_dip_samples: usize,
        #[serde(default = "default_true_flag")]
        respect_faults: bool,
        #[serde(default = "default_retrack_feather")]
        feather_border: usize,
    },
    /// 3D Narrow-Band Core-to-Envelope Active-Contour Geobody Flank Refinement.
    RefineGeobodyActiveContour {
        #[serde(default)]
        geobody_name: Option<String>,
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default = "default_ac_iters")]
        max_iters: usize,
        #[serde(default = "default_ac_exp")]
        max_expansion_ratio: f32,
        #[serde(default = "default_true_flag")]
        respect_ceiling: bool,
        #[serde(default = "default_ac_coh")]
        max_flank_coherence: f32,
    },
    /// Geological Scenario Branching ("Git for Subsurface Models"): fork, switch, compare
    /// (with Framework Oracle diff & 2-Up 2D/3D side-by-side comparison PNG), merge, or delete
    /// alternative subsurface interpretations sharing immutable `.sbrk` volumes in O(1).
    ManageScenarios {
        /// `"list"` | `"create"` | `"switch"` | `"compare"` | `"merge"` | `"delete"`.
        action: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        from_branch: Option<String>,
        #[serde(default)]
        compare_with: Option<String>,
        #[serde(default)]
        merge_kinds: Vec<String>,
        #[serde(default = "default_true_flag")]
        switch: bool,
        /// Optional comparison render mode: `"2d_inline"` | `"2d_crossline"` | `"3d_scene"`.
        #[serde(default)]
        compare_mode: Option<String>,
        #[serde(default)]
        slice_index: Option<usize>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        view: Option<String>,
        #[serde(default)]
        output_path: Option<String>,
    },
    /// Freeze the session's replayable interpretation provenance + saved Pure-Mojo kernels into
    /// a deterministic, survey-portable JSON Playbook.
    ExportPlaybook {
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        description: Option<String>,
        output_path: String,
        #[serde(default = "default_true_flag")]
        include_mojo_kernels: bool,
    },
    /// Replay a deterministic Interpretation Playbook (auto-compiling & sandbox-verifying any
    /// bundled Mojo kernels and executing every recorded step on the active survey).
    RunPlaybook {
        #[serde(default)]
        playbook_path: Option<String>,
        #[serde(default)]
        playbook_json: Option<serde_json::Value>,
    },
    /// Interactive Well-Tie & Synthetic Seismogram Studio (wavelet extraction, joint bulk+phase
    /// optimization, strain-bounded stretch/squeeze, optional T-D calibration & multi-track PNG).
    WellTieStudio {
        #[serde(default)]
        well_name: Option<String>,
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default = "default_wavelet_mode")]
        wavelet_mode: String,
        #[serde(default = "default_wavelet_hz")]
        wavelet_hz: f32,
        #[serde(default = "default_bulk_lag")]
        max_bulk_shift_samples: isize,
        #[serde(default = "default_true_flag")]
        optimize_phase: bool,
        #[serde(default = "default_true_flag")]
        enable_stretch_squeeze: bool,
        #[serde(default = "default_max_stretch")]
        max_stretch_pct: f32,
        #[serde(default)]
        apply_calibration: bool,
        #[serde(default)]
        output_path: Option<String>,
    },
    /// Multi-Angle Stack Shuey 2-Term AVO Inversion (`Near`, optional `Mid`, `Far`) computing
    /// Intercept (I), Gradient (G), auto-calibrated Fluid Factor (FF), Scaled Poisson, AVO Class
    /// I-IV volumes, and an I-vs-G Crossplot + Fluid Factor diagnostic PNG.
    ComputeAvo {
        #[serde(default)]
        near_volume_id: Option<usize>,
        #[serde(default)]
        mid_volume_id: Option<usize>,
        #[serde(default)]
        far_volume_id: Option<usize>,
        #[serde(default = "default_theta_near")]
        theta_near_deg: f32,
        #[serde(default)]
        theta_mid_deg: Option<f32>,
        #[serde(default = "default_theta_far")]
        theta_far_deg: f32,
        #[serde(default = "default_ff_sigma")]
        fluid_factor_sigma: f32,
        #[serde(default)]
        synthesize_if_missing: bool,
        #[serde(default)]
        name_prefix: Option<String>,
        #[serde(default)]
        activate: bool,
        #[serde(default)]
        output_path: Option<String>,
    },
    /// 3D Stratal Termination Density & Low-Angle Paraconformity / Sequence-Boundary Classifier
    /// (`Onlap`, `Downlap`, `Truncation`, `Toplap`) + stacked Structural/Wheeler PNG probe.
    ClassifyTerminations {
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default = "default_min_dl_pct")]
        min_downlap_pct: f32,
        #[serde(default = "default_min_disc_deg")]
        min_discordance_deg: f32,
        #[serde(default = "default_true_flag")]
        promote_sequence_boundaries: bool,
        #[serde(default)]
        emit_volume: bool,
        #[serde(default)]
        slice_axis: Option<String>,
        #[serde(default)]
        slice_index: Option<usize>,
        #[serde(default)]
        output_path: Option<String>,
    },
    /// Automated Visual & Geometric Interpretation Critique Suite: audits horizons/faults/polygons
    /// for staircases, cycle-jump spikes, orphan faults & degenerate polygons, renders a 2x2
    /// diagnostic contact sheet PNG, and emits ready-to-run surgical repair proposals + VLM context.
    VisualCritique {
        #[serde(default)]
        volume_id: Option<usize>,
        #[serde(default)]
        output_path: Option<String>,
    },
}

fn default_min_dl_pct() -> f32 {
    10.0
}
fn default_min_disc_deg() -> f32 {
    2.2
}

fn default_wavelet_mode() -> String {
    "statistical".into()
}
fn default_wavelet_hz() -> f32 {
    28.0
}
fn default_bulk_lag() -> isize {
    16
}
fn default_max_stretch() -> f32 {
    12.0
}
fn default_theta_near() -> f32 {
    10.0
}
fn default_theta_far() -> f32 {
    35.0
}
fn default_ff_sigma() -> f32 {
    2.0
}

fn default_retrack_event() -> String {
    "peak".into()
}
fn default_retrack_corr() -> f32 {
    0.55
}
fn default_retrack_dip() -> usize {
    4
}
fn default_retrack_feather() -> usize {
    2
}
fn default_ac_iters() -> usize {
    10
}
fn default_ac_exp() -> f32 {
    3.2
}
fn default_ac_coh() -> f32 {
    0.42
}

fn default_mojo_action() -> String {
    "preview_slice".into()
}
fn default_true_flag() -> bool {
    true
}
fn default_extract_mode() -> String {
    "high_sigma".into()
}
fn default_extract_thr() -> f32 {
    2.0
}
fn default_extract_min_vox() -> usize {
    25
}
fn default_extract_max_bodies() -> usize {
    6
}
fn default_extract_class() -> String {
    "Custom Anomaly".into()
}

impl AgentCommand {
    /// 4-tier safety classification distinguishing pure reads, harmless UI navigation/spotlighting,
    /// reversible interpretation edits, and destructive/disk operations.
    pub fn safety_tier(&self) -> SafetyTier {
        match self {
            Self::ListWorkspace
            | Self::StatsRoi { .. }
            | Self::StatsPolygon { .. }
            | Self::SampleAlongWell { .. }
            | Self::ExtractHorizonAttribute { .. }
            | Self::VerifyHorizonOracle { .. }
            | Self::VerifyWellTieOracle { .. }
            | Self::VerifyRgtOracle
            | Self::RunSpectrumQc
            | Self::RunGsdRgbProbe { .. }
            | Self::RunFrequencyForwardModel { .. }
            | Self::CheckAttributeQcGate { .. }
            | Self::RenderVisualProbe { .. }
            | Self::ListHypotheses
            | Self::GetProvenanceLog
            | Self::CaptureLiveViewport { .. }
            | Self::GetLiveUiState
            | Self::QuerySeismic { .. }
            | Self::ListOperators { .. }
            | Self::VerifyFramework => SafetyTier::ReadOnly,

            Self::FocusGrid { .. }
            | Self::SetCamera { .. }
            | Self::OpenVizWindow { .. }
            | Self::OpenArbitraryLine { .. }
            | Self::SelectVolume { .. }
            | Self::ConfigureRgbBlend { .. }
            | Self::ManageTabs { .. }
            | Self::SetDisplay { .. }
            | Self::SetObjectVisibility { .. }
            | Self::SetCrossplot { .. }
            | Self::HighlightStructures { .. } => SafetyTier::UiNavigation,

            Self::ManageSlices { action, .. } => {
                if action.eq_ignore_ascii_case("list") {
                    SafetyTier::ReadOnly
                } else {
                    SafetyTier::UiNavigation
                }
            }
            Self::ManageHorizon { action, .. } => match action.to_ascii_lowercase().as_str() {
                "isopach" => SafetyTier::ReadOnly,
                "select" => SafetyTier::UiNavigation,
                "delete" => SafetyTier::DestructiveOrDisk,
                _ => SafetyTier::InterpretationEdit,
            },
            Self::ManagePolygon { action, .. } => match action.to_ascii_lowercase().as_str() {
                "list" => SafetyTier::ReadOnly,
                "delete" => SafetyTier::DestructiveOrDisk,
                _ => SafetyTier::InterpretationEdit,
            },
            Self::ManageStructures { action, .. } => match action.to_ascii_lowercase().as_str() {
                "list" => SafetyTier::ReadOnly,
                "delete" => SafetyTier::DestructiveOrDisk,
                _ => SafetyTier::InterpretationEdit,
            },
            Self::ManageStory { action, .. } => match action.to_ascii_lowercase().as_str() {
                "get" | "list" => SafetyTier::ReadOnly,
                _ => SafetyTier::InterpretationEdit,
            },
            Self::ManageMemory { action, .. } => match action.to_ascii_lowercase().as_str() {
                "list" | "get" => SafetyTier::ReadOnly,
                _ => SafetyTier::InterpretationEdit,
            },
            Self::UndoTurn { action, .. } => {
                if action.eq_ignore_ascii_case("status") {
                    SafetyTier::ReadOnly
                } else {
                    SafetyTier::InterpretationEdit
                }
            }

            Self::ComputeFaultHorizonCutoffs {
                save_heave_polygons,
                ..
            } => {
                if *save_heave_polygons == Some(true) {
                    SafetyTier::InterpretationEdit
                } else {
                    SafetyTier::ReadOnly
                }
            }

            Self::ExportArtifact { .. }
            | Self::SaveProject { .. }
            | Self::ExportReport { .. } => SafetyTier::DestructiveOrDisk,

            Self::DataHealthScan { auto_condition, .. } => {
                if *auto_condition {
                    SafetyTier::InterpretationEdit
                } else {
                    SafetyTier::ReadOnly
                }
            }
            Self::ComputeDipVolumes
            | Self::ComputeSweetnessDag
            | Self::ComputeAttributeVolume { .. }
            | Self::SeedAndTrackHorizon { .. }
            | Self::InterpretGrid { .. }
            | Self::GridHorizon { .. }
            | Self::ExtractGeobodies { .. }
            | Self::RunDiscoveryScan
            | Self::ReviewHypothesis { .. }
            | Self::AddFaultStick { .. }
            | Self::AddPointPick { .. }
            | Self::BuildHorizonRgt { .. }
            | Self::TransformRgtDomain { .. }
            | Self::SeismicStructureScan { .. }
            | Self::ExtractFaults { .. }
            | Self::FindClosures { .. }
            | Self::DetectSaltAndDhi { .. }
            | Self::DetectChannels { .. }
            | Self::InterpretFullSurvey { .. }
            | Self::RunOperator { .. }
            | Self::MojoCompileAndRun { .. }
            | Self::RunOperatorDag { .. }
            | Self::ExtractFromVolume { .. }
            | Self::RetrackHorizonRoi { .. }
            | Self::RefineGeobodyActiveContour { .. }
            | Self::RunPlaybook { .. } => SafetyTier::InterpretationEdit,
            Self::ManageScenarios { action, .. } => {
                if matches!(action.as_str(), "list" | "compare") {
                    SafetyTier::ReadOnly
                } else {
                    SafetyTier::InterpretationEdit
                }
            }
            Self::WellTieStudio { apply_calibration, .. } => {
                if *apply_calibration {
                    SafetyTier::InterpretationEdit
                } else {
                    SafetyTier::ReadOnly
                }
            }
            Self::ComputeAvo { .. } => SafetyTier::InterpretationEdit,
            Self::ClassifyTerminations {
                promote_sequence_boundaries,
                emit_volume,
                ..
            } => {
                if *promote_sequence_boundaries || *emit_volume {
                    SafetyTier::InterpretationEdit
                } else {
                    SafetyTier::ReadOnly
                }
            }
            Self::VisualCritique { .. } => SafetyTier::ReadOnly,
            Self::ExportPlaybook { .. } => SafetyTier::DestructiveOrDisk,
        }
    }

    /// Returns `true` for commands that mutate domain data or write to disk (blocked under RO Lock).
    /// Read-only queries AND harmless `UiNavigation` (camera, slice focus, visual spotlighting)
    /// return `false` so an agent in Ask/RO mode can still visually show findings on the canvas.
    pub fn is_mutating(&self) -> bool {
        matches!(
            self.safety_tier(),
            SafetyTier::InterpretationEdit | SafetyTier::DestructiveOrDisk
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
            Self::OpenArbitraryLine { .. } => "open_arbitrary_line",
            Self::SelectVolume { .. } => "select_volume",
            Self::ComputeAttributeVolume { .. } => "compute_attribute",
            Self::ConfigureRgbBlend { .. } => "configure_rgb_blend",
            Self::ManageTabs { .. } => "manage_tabs",
            Self::SetDisplay { .. } => "set_display",
            Self::SetObjectVisibility { .. } => "set_object_visibility",
            Self::ManageHorizon { .. } => "manage_horizon",
            Self::AddFaultStick { .. } => "add_fault_stick",
            Self::AddPointPick { .. } => "add_point_pick",
            Self::ManagePolygon { .. } => "manage_polygon",
            Self::StatsPolygon { .. } => "stats_polygon",
            Self::InterpretGrid { .. } => "interpret_grid",
            Self::SetCrossplot { .. } => "set_crossplot",
            Self::BuildHorizonRgt { .. } => "build_horizon_rgt",
            Self::TransformRgtDomain { .. } => "transform_rgt_domain",
            Self::ExportArtifact { .. } => "export_artifact",
            Self::ManageSlices { .. } => "manage_slices",
            Self::CaptureLiveViewport { .. } => "capture_live_viewport",
            Self::GetLiveUiState => "get_live_ui_state",
            Self::SaveProject { .. } => "save_project",
            Self::ManageMemory { .. } => "manage_memory",
            Self::ManageStructures { .. } => "manage_structures",
            Self::ManageStory { .. } => "manage_story",
            Self::VerifyFramework => "verify_framework",
            Self::HighlightStructures { .. } => "highlight_structures",
            Self::SeismicStructureScan { .. } => "seismic_structure_scan",
            Self::QuerySeismic { .. } => "query_seismic",
            Self::UndoTurn { .. } => "undo_turn",
            Self::ExtractFaults { .. } => "extract_faults",
            Self::FindClosures { .. } => "find_closures",
            Self::DetectSaltAndDhi { .. } => "detect_salt_and_dhi",
            Self::DetectChannels { .. } => "detect_channels",
            Self::InterpretFullSurvey { .. } => "interpret_full_survey",
            Self::GridHorizon { .. } => "grid_horizon",
            Self::ComputeFaultHorizonCutoffs { .. } => "fault_horizon_cutoffs",
            Self::ExportReport { .. } => "export_report",
            Self::ListOperators { .. } => "list_operators",
            Self::RunOperator { .. } => "run_operator",
            Self::MojoCompileAndRun { .. } => "mojo_compile_and_run",
            Self::RunOperatorDag { .. } => "run_operator_dag",
            Self::ExtractFromVolume { .. } => "extract_from_volume",
            Self::DataHealthScan { .. } => "data_health_scan",
            Self::RetrackHorizonRoi { .. } => "retrack_horizon_roi",
            Self::RefineGeobodyActiveContour { .. } => "refine_geobody_active_contour",
            Self::ManageScenarios { .. } => "manage_scenarios",
            Self::ExportPlaybook { .. } => "export_playbook",
            Self::RunPlaybook { .. } => "run_playbook",
            Self::WellTieStudio { .. } => "well_tie_studio",
            Self::ComputeAvo { .. } => "compute_avo",
            Self::ClassifyTerminations { .. } => "classify_terminations",
            Self::VisualCritique { .. } => "visual_critique",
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
    pub structures_changed: bool,
    pub highlight_changed: bool,
    pub memory_changed: bool,
}

/// Borrowed mutable view over the core geophysical workspace state shared by both
/// headless `WorkspaceKernel` and live desktop `SeisWorkstation`.
pub struct DomainViewMut<'a> {
    pub volumes: &'a mut VolumeRegistry,
    pub engine: &'a mut AttributeEngine,
    pub horizons: &'a mut Vec<Horizon3D>,
    pub faults: &'a mut Vec<FaultSurface>,
    pub point_sets: &'a mut Vec<PointSet3D>,
    pub polygons: &'a mut Vec<Polygon3D>,
    pub wells: &'a mut Vec<WellBore>,
    pub geobodies: &'a mut Vec<Geobody3D>,
    pub hypotheses: &'a mut Vec<GeologicalHypothesis>,
    pub structures: &'a mut Vec<GeologicalStructure>,
    pub synthesis: &'a mut GeologicalSynthesis,
    pub highlight: &'a mut HighlightState,
    pub undo: &'a mut WorkspaceUndoStack,
    pub provenance: &'a mut Vec<ProvenanceEntry>,
    pub geology_memory: &'a mut ProjectGeologicalMemory,
    pub scenarios: &'a mut crate::scenarios::ScenarioStore,
    pub saved_mojo_kernels: &'a mut Vec<crate::scenarios::SavedMojoKernel>,
    pub next_seq: &'a mut u64,
    pub catalog: &'a seis_runtime::RuntimeCatalog,
    pub output_storage: seis_ops::OutputStorage,
}

/// Headless, transactional SeisTect Workspace Kernel that can be operated natively by
/// autonomous AI agents (via MCP / JSON-RPC), the headless CLI verification runner, or shared
/// with the GPUI desktop shell.
pub struct WorkspaceKernel {
    pub volumes: VolumeRegistry,
    pub engine: AttributeEngine,
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    pub polygons: Vec<Polygon3D>,
    pub wells: Vec<WellBore>,
    pub geobodies: Vec<Geobody3D>,
    pub hypotheses: Vec<GeologicalHypothesis>,
    pub structures: Vec<GeologicalStructure>,
    pub synthesis: GeologicalSynthesis,
    pub highlight: HighlightState,
    pub undo: WorkspaceUndoStack,
    pub provenance: Vec<ProvenanceEntry>,
    pub geology_memory: ProjectGeologicalMemory,
    pub scenarios: crate::scenarios::ScenarioStore,
    pub saved_mojo_kernels: Vec<crate::scenarios::SavedMojoKernel>,
    pub catalog: Arc<seis_runtime::RuntimeCatalog>,
    pub mojo_mount: Option<seis_runtime::MojoAutoMountInfo>,
    pub mojo_mount_log: String,
    pub output_storage: seis_ops::OutputStorage,
    pub header_text: String,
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
        let mut st_hor = GeologicalStructure::new(
            1,
            "Reservoir Top (MPE)",
            "Horizon",
            [si, sx, sz.round() as usize],
        );
        st_hor.color = hor.color;
        st_hor.roi_min = [0, 0, (sz.round() as usize).saturating_sub(8)];
        st_hor.roi_max = [
            survey.n_il().saturating_sub(1),
            survey.n_xl().saturating_sub(1),
            ((sz.round() as usize) + 8).min(survey.n_z().saturating_sub(1)),
        ];
        st_hor.attach_member(GeometryRef::Horizon(hor.name.clone()));

        let raw_arc: Arc<dyn VolumeStore> = Arc::new(vol);
        let volumes = VolumeRegistry::new(
            format!("{} (Raw)", survey.name),
            VolumeRole::SeismicRaw,
            "RAM Cube",
            "Synthetic Basin 3D",
            raw_arc,
        );
        let (catalog, mojo_mount, mojo_mount_log) =
            seis_runtime::build_default_catalog_with_mojo(None, None);
        Self {
            volumes,
            engine: AttributeEngine::default(),
            horizons: vec![hor],
            faults,
            point_sets,
            polygons: Vec::new(),
            wells,
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures: vec![st_hor],
            synthesis: GeologicalSynthesis::default(),
            highlight: HighlightState::default(),
            undo: WorkspaceUndoStack::new(DEFAULT_MAX_UNDO_STEPS),
            provenance: Vec::new(),
            geology_memory: ProjectGeologicalMemory::default(),
            scenarios: crate::scenarios::ScenarioStore::new(),
            saved_mojo_kernels: Vec::new(),
            catalog,
            mojo_mount,
            mojo_mount_log,
            output_storage: seis_ops::OutputStorage::InMemory,
            header_text: String::new(),
            next_seq: 1,
        }
    }

    /// Initialize a completely blank workspace from any raw [`VolumeStore`] (0 pre-picked horizons,
    /// 0 faults, 0 structures) — used for cold-start full-survey interpretation and real-volume validation.
    pub fn from_blank_volume(
        name: impl Into<String>,
        storage_label: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> Self {
        Self::from_blank_volume_with_backing(
            name,
            storage_label,
            seis_io::VolumeBacking::Memory,
            store,
        )
    }

    /// Same as [`Self::from_blank_volume`] with explicit [`seis_io::VolumeBacking`] tracking
    /// (preserves on-disk `.sbrk` paths when saving headless projects without re-copying multi-GB bricks).
    pub fn from_blank_volume_with_backing(
        name: impl Into<String>,
        storage_label: impl Into<String>,
        backing: seis_io::VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> Self {
        let volumes = VolumeRegistry::new_with_backing(
            name,
            VolumeRole::SeismicRaw,
            storage_label,
            "Loaded Volume",
            backing,
            store,
        );
        let (catalog, mojo_mount, mojo_mount_log) =
            seis_runtime::build_default_catalog_with_mojo(None, None);
        Self {
            volumes,
            engine: AttributeEngine::default(),
            horizons: Vec::new(),
            faults: Vec::new(),
            point_sets: Vec::new(),
            polygons: Vec::new(),
            wells: Vec::new(),
            geobodies: Vec::new(),
            hypotheses: Vec::new(),
            structures: Vec::new(),
            synthesis: GeologicalSynthesis::default(),
            highlight: HighlightState::default(),
            undo: WorkspaceUndoStack::new(DEFAULT_MAX_UNDO_STEPS),
            provenance: Vec::new(),
            geology_memory: ProjectGeologicalMemory::default(),
            scenarios: crate::scenarios::ScenarioStore::new(),
            saved_mojo_kernels: Vec::new(),
            catalog,
            mojo_mount,
            mojo_mount_log,
            output_storage: seis_ops::OutputStorage::InMemory,
            header_text: String::new(),
            next_seq: 1,
        }
    }

    /// Build a rich combined synthetic 3D survey containing a dipping normal fault, angular
    /// unconformity (>14° discordance), dipping meandering sand channel, periodic acquisition
    /// footprint striping, and exploration well with formation markers — ideal for deterministic
    /// headless verification of every algorithm in SeisTect.
    pub fn build_combined_synthetic(n_il: usize, n_xl: usize, n_z: usize) -> Self {
        let n_il = n_il.max(24);
        let n_xl = n_xl.max(24);
        let n_z = n_z.max(48);
        let survey = seis_core::SurvInfo {
            name: format!("CombinedSynth ({n_il}x{n_xl}x{n_z})"),
            inline: seis_core::RangeStep::new(100, 100 + n_il as i32 - 1, 1),
            crossline: seis_core::RangeStep::new(200, 200 + n_xl as i32 - 1, 1),
            z: seis_core::ZRange::new(400.0, 4.0, n_z),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let ricker = |dz: f32, w: f32| -> f32 {
            let u = dz / w;
            (1.0 - 2.0 * u * u) * (-(u * u)).exp()
        };
        let mut brick = VolumeBrick::zeros(n_il, n_xl, n_z);
        let z_u = (n_z as f32 * 0.515).round();
        let xl_fault_mid = n_xl as f32 * 0.61;
        let xl_ch_base = n_xl as f32 * 0.265;
        let z_r1 = (n_z as f32 * 0.14).round();
        let z_ch_base = (n_z as f32 * 0.28).round();
        let z_r2 = (n_z as f32 * 0.42).round();
        let z_b1 = (n_z as f32 * 0.59).round();
        let z_b2 = (n_z as f32 * 0.78).round();
        for il in 0..n_il {
            let xl_ch = xl_ch_base + 2.4 * ((il as f32 - 3.0) * 0.24).sin();
            let il_off = il as f32 - n_il as f32 * 0.5;
            for xl in 0..n_xl {
                let xlf = xl as f32;
                let fp = 0.42 * (std::f32::consts::TAU * xlf / 4.0).cos();
                for z in 0..n_z {
                    let zf = z as f32;
                    // Steep normal fault (~52° physical dip) oblique to inline acquisition footprint
                    let xl_fault = xl_fault_mid + 0.14 * il_off + 0.12 * (zf - z_u);
                    let throw = if xlf > xl_fault { 5.0 } else { 0.0 };
                    let mut v = if zf < z_u - 1.0 {
                        let zr = zf - (0.05 * xlf + throw);
                        0.95 * ricker(zr - z_r1, 2.0)
                            + 0.90 * ricker(zr - z_r2, 2.0)
                            + 0.35 * (zr * 0.65).sin()
                    } else {
                        let zr = zf - (0.34 * (xlf - 10.0) + throw);
                        0.90 * ricker(zr - z_b1, 2.1)
                            + 0.85 * ricker(zr - z_b2, 2.1)
                            + 0.35 * (zr * 0.65).sin()
                    };
                    v += 0.65 * ricker(zf - z_u, 2.2);
                    if il >= 3 && il + 3 < n_il && (xlf - xl_ch).abs() <= 1.6 {
                        v += -3.6 * ricker(zf - (z_ch_base + 0.05 * xlf), 2.5);
                    }
                    if (xlf - xl_fault).abs() < 0.75 {
                        v *= 0.20;
                    }
                    brick.set(il, xl, z, v + fp);
                }
            }
        }
        let store: Arc<dyn VolumeStore> = Arc::new(InMemoryVolume::new(survey.clone(), brick));
        let mut kernel = Self::from_blank_volume(survey.name.clone(), "RAM CombinedSynth", store);
        kernel.wells.push(WellBore {
            name: "EXP-1".into(),
            color: [0.2, 0.9, 0.4, 1.0],
            visible: true,
            trajectory: (0..n_z).map(|z| [10.0, 10.0, z as f32]).collect(),
            z_values: (0..n_z).map(|z| 400.0 + z as f32 * 4.0).collect(),
            logs: Vec::new(),
            markers: vec![
                seis_interp::WellMarker {
                    name: "Top Upper".into(),
                    z_value: 400.0 + (z_r1 + 0.5) * 4.0,
                    color: [1.0, 0.8, 0.2, 1.0],
                },
                seis_interp::WellMarker {
                    name: "Base Unconformity".into(),
                    z_value: 400.0 + z_u * 4.0,
                    color: [0.9, 0.4, 0.2, 1.0],
                },
            ],
        });
        kernel
    }

    /// Open ANY volume specification for headless execution & verification:
    /// - `"f3"` -> real `data/f3/f3_netherlands_3d.sbrk` (blank cold-start workspace),
    /// - `"f3:wells"` -> real F3 3D + 4 LAS wells + starter context,
    /// - `"f3:wells-clean"` -> real F3 3D + 4 LAS wells ONLY (zero legacy starter horizons/faults),
    /// - `"synthetic"` or `"synthetic:ILxXLxZ"` -> combined multi-domain synthetic 3D survey,
    /// - `<path>.sbrk` -> mmap bricked volume (`BrickedVolume::open`),
    /// - `<path>.sgy` / `<path>.segy` -> bounded-memory streaming import into `.sbrk` cache,
    /// - `<project_dir>` -> SeisTect project directory containing `project.json` + `.sbrk`.
    pub fn load_from_volume_spec(
        spec: &str,
        workspace_root: &Path,
        storage_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let trimmed = spec.trim();
        let lower = trimmed.to_ascii_lowercase();
        let mut kernel = if lower == "synthetic" || lower.starts_with("synthetic:") {
            let (mut ni, mut nx, mut nz) = (36usize, 36usize, 64usize);
            if let Some(dims) = lower.strip_prefix("synthetic:") {
                let parts: Vec<usize> = dims
                    .split(['x', 'X', ','])
                    .filter_map(|p| p.trim().parse::<usize>().ok())
                    .collect();
                if parts.len() == 3 {
                    ni = parts[0];
                    nx = parts[1];
                    nz = parts[2];
                }
            }
            Self::build_combined_synthetic(ni, nx, nz)
        } else if lower == "f3:wells" {
            Self::load_f3_or_synthetic(workspace_root)
        } else if lower == "f3" || lower == "f3:wells-clean" {
            let candidates = [
                workspace_root.join("data/f3/f3_netherlands_3d.sbrk"),
                Path::new("data/f3/f3_netherlands_3d.sbrk").to_path_buf(),
            ];
            let sbrk = candidates
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    format!(
                        "F3 volume not found under {} (expected data/f3/f3_netherlands_3d.sbrk)",
                        workspace_root.display()
                    )
                })?;
            let vol = seis_io::BrickedVolume::open(&sbrk)
                .map_err(|e| format!("Failed to open {}: {e}", sbrk.display()))?;
            let survey = vol.survey().clone();
            let name = format!("{} (Raw)", survey.name);
            let label = vol.storage_badge_label();
            let f3_dir = sbrk.parent().map(Path::to_path_buf);
            let mut k = Self::from_blank_volume_with_backing(
                name,
                label,
                seis_io::VolumeBacking::LinkedBricked { path: sbrk },
                Arc::new(vol),
            );
            if lower == "f3:wells-clean"
                && let Some(dir) = f3_dir
            {
                k.wells = crate::datasets::load_f3_wells_from_dir(&dir, &survey);
            }
            k
        } else {
            let raw_path = Path::new(trimmed);
            let path = if raw_path.exists() {
                raw_path.to_path_buf()
            } else {
                workspace_root.join(raw_path)
            };
            if !path.exists() {
                return Err(format!("Volume path does not exist: {}", path.display()));
            }
            let mut imported_header_text = String::new();
            let resolved_sbrk = if path.is_dir() {
                // Find primary .sbrk in project directory (preferring project.json SeismicRaw entry, else sorted first .sbrk)
                let manifest_raw = path.join("project.json");
                let from_manifest = std::fs::read_to_string(&manifest_raw)
                    .ok()
                    .and_then(|txt| serde_json::from_str::<serde_json::Value>(&txt).ok())
                    .and_then(|v| {
                        if let Some(ht) = v["header_text"].as_str() {
                            imported_header_text = ht.to_string();
                        }
                        v["volumes"].as_array().and_then(|arr| {
                            arr.iter()
                                .find(|e| e["role"].as_str() == Some("SeismicRaw"))
                                .or_else(|| arr.first())
                                .and_then(|e| {
                                    e["backing"]["ProjectBricked"]["rel_path"]
                                        .as_str()
                                        .map(|rel| path.join(rel))
                                        .or_else(|| {
                                            e["backing"]["LinkedBricked"]["path"]
                                                .as_str()
                                                .map(std::path::PathBuf::from)
                                        })
                                })
                        })
                    })
                    .filter(|p| p.is_file());
                if let Some(p) = from_manifest {
                    p
                } else {
                    let vol_dir = path.join("volumes");
                    let scan_dir = if vol_dir.is_dir() { &vol_dir } else { &path };
                    let mut candidates: Vec<std::path::PathBuf> = std::fs::read_dir(scan_dir)
                        .map_err(|e| format!("Failed reading {}: {e}", scan_dir.display()))?
                        .filter_map(|e| e.ok())
                        .map(|e| e.path())
                        .filter(|p| {
                            p.extension()
                                .and_then(|s| s.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("sbrk"))
                        })
                        .collect();
                    candidates.sort();
                    candidates.into_iter().next().ok_or_else(|| {
                        format!("No .sbrk volume found inside {}", scan_dir.display())
                    })?
                }
            } else if path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("sbrk"))
            {
                path.clone()
            } else {
                // Stream-import SEG-Y (.sgy/.segy) into cached/project .sbrk with bounded RAM
                let cache_dir = storage_dir
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| std::env::temp_dir().join("seistect_headless_cache"));
                std::fs::create_dir_all(&cache_dir)
                    .map_err(|e| format!("Failed creating {}: {e}", cache_dir.display()))?;
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("imported_segy");
                let slug = seis_io::sanitize_slug(stem);
                let out_sbrk = cache_dir.join(format!("000_{slug}_v1.sbrk"));
                if !out_sbrk.is_file() {
                    let t_imp = Instant::now();
                    eprintln!(
                        "[headless] Stream-importing SEG-Y '{}' -> '{}' ...",
                        path.display(),
                        out_sbrk.display()
                    );
                    let res = seis_io::import_segy_to_bricked(
                        &path,
                        &out_sbrk,
                        seis_io::SegyHeaderMapping::default(),
                        seis_io::DEFAULT_BRICK_DIM,
                    )
                    .map_err(|e| format!("SEG-Y import failed ({}): {e}", path.display()))?;
                    imported_header_text = res.textual_header;
                    let s = res.volume.survey();
                    eprintln!(
                        "[headless] Imported SEG-Y {}x{}x{} ({} traces, {}) in {:.1}s",
                        s.n_il(),
                        s.n_xl(),
                        s.n_z(),
                        res.trace_count,
                        res.volume.storage_badge_label(),
                        t_imp.elapsed().as_secs_f64()
                    );
                }
                out_sbrk
            };
            let vol = seis_io::BrickedVolume::open(&resolved_sbrk)
                .map_err(|e| format!("Failed opening {}: {e}", resolved_sbrk.display()))?;
            let name = format!("{} (Raw)", vol.survey().name);
            let label = vol.storage_badge_label();
            let mut k = Self::from_blank_volume_with_backing(
                name,
                label,
                seis_io::VolumeBacking::LinkedBricked { path: resolved_sbrk },
                Arc::new(vol),
            );
            k.header_text = imported_header_text;
            k
        };

        // Re-detect Mojo using the explicit workspace_root if not already mounted
        if kernel.mojo_mount.is_none() {
            let (cat, m_info, m_log) =
                seis_runtime::build_default_catalog_with_mojo(None, Some(workspace_root));
            kernel.catalog = cat;
            kernel.mojo_mount = m_info;
            kernel.mojo_mount_log = m_log;
        }
        if let Some(dir) = storage_dir {
            kernel.output_storage = seis_ops::OutputStorage::BrickedDir {
                dir: dir.to_path_buf(),
                brick_dim: seis_io::DEFAULT_BRICK_DIM,
            };
        }
        Ok(kernel)
    }

    /// Build a read-only [`seis_runtime::WorkspaceReadView`] snapshot matching `SeisWorkstation`.
    pub fn workspace_read_view(&self) -> seis_runtime::WorkspaceReadView {
        seis_runtime::WorkspaceReadView::from_registry_and_interp(
            &self.volumes,
            self.horizons.clone(),
            self.faults.clone(),
            self.polygons.clone(),
            self.wells.clone(),
            self.geobodies.clone(),
            0,
            0,
        )
        .with_structures(self.structures.clone())
        .with_point_sets(self.point_sets.clone())
    }

    /// Commit any [`seis_runtime::WorkspaceDelta`] produced by `JobManager` or an `Operator`
    /// atomically into this kernel with Undo checkpointing and provenance logging.
    pub fn apply_workspace_delta(
        &mut self,
        actor: &str,
        mut delta: seis_runtime::WorkspaceDelta,
        activate: bool,
    ) -> (Vec<usize>, MutationFlags, serde_json::Value) {
        let mut flags = MutationFlags::default();
        if delta.needs_undo_snapshot() {
            let snap = WorkspaceSnapshot {
                horizons: self.horizons.clone(),
                faults: self.faults.clone(),
                point_sets: self.point_sets.clone(),
                polygons: self.polygons.clone(),
                geobodies: self.geobodies.clone(),
                hypotheses: self.hypotheses.clone(),
                structures: self.structures.clone(),
                synthesis: self.synthesis.clone(),
            };
            self.undo.push(&delta.operator_label, None, snap);
        }

        let mut vol_ids = Vec::new();
        for out in delta.upsert_volumes.drain(..) {
            let backing = match out.sbrk_path {
                Some(path) => seis_io::VolumeBacking::LinkedBricked { path },
                None => seis_io::VolumeBacking::Memory,
            };
            let id = self.volumes.upsert_with_backing(
                out.name,
                out.role,
                out.storage_label,
                out.provenance,
                backing,
                out.store,
            );
            vol_ids.push(id.0);
            flags.volumes_changed = true;
        }
        if activate && let Some(&first_id) = vol_ids.first() {
            self.volumes.set_active(VolumeId(first_id));
        }
        for mut hor in delta.upsert_horizons.drain(..) {
            if let Some(slot) = self
                .horizons
                .iter_mut()
                .find(|h| h.name.eq_ignore_ascii_case(&hor.name))
            {
                if hor.prev_z_grid.is_none()
                    && slot.n_il == hor.n_il
                    && slot.n_xl == hor.n_xl
                    && !slot.z_grid.is_empty()
                    && slot.z_grid.as_slice() != hor.z_grid.as_slice()
                {
                    hor.prev_z_grid = Some(slot.z_grid.clone());
                }
                *slot = hor;
            } else {
                self.horizons.push(hor);
            }
            flags.interp_changed = true;
        }
        for flt in delta.upsert_faults.drain(..) {
            if let Some(slot) = self
                .faults
                .iter_mut()
                .find(|f| f.name.eq_ignore_ascii_case(&flt.name))
            {
                *slot = flt;
            } else {
                self.faults.push(flt);
            }
            flags.interp_changed = true;
        }
        for poly in delta.upsert_polygons.drain(..) {
            if let Some(slot) = self
                .polygons
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(&poly.name))
            {
                *slot = poly;
            } else {
                self.polygons.push(poly);
            }
            flags.interp_changed = true;
        }
        for ps in delta.upsert_point_sets.drain(..) {
            if let Some(slot) = self
                .point_sets
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(&ps.name))
            {
                *slot = ps;
            } else {
                self.point_sets.push(ps);
            }
            flags.interp_changed = true;
        }
        for well in delta.upsert_wells.drain(..) {
            if let Some(slot) = self
                .wells
                .iter_mut()
                .find(|w| w.name.eq_ignore_ascii_case(&well.name))
            {
                *slot = well;
            } else {
                self.wells.push(well);
            }
            flags.interp_changed = true;
        }
        if let Some(bodies) = delta.replace_geobodies.take() {
            self.geobodies = bodies;
            flags.geobodies_changed = true;
        }
        for gb in delta.upsert_geobodies.drain(..) {
            if let Some(slot) = self
                .geobodies
                .iter_mut()
                .find(|g| g.id == gb.id || g.name.eq_ignore_ascii_case(&gb.name))
            {
                *slot = gb;
            } else {
                self.geobodies.push(gb);
            }
            flags.geobodies_changed = true;
        }
        if let Some(hyps) = delta.replace_hypotheses.take() {
            self.hypotheses = hyps;
            flags.hypotheses_changed = true;
        }
        for hyp in delta.upsert_hypotheses.drain(..) {
            if let Some(slot) = self
                .hypotheses
                .iter_mut()
                .find(|h| h.id == hyp.id || h.title.eq_ignore_ascii_case(&hyp.title))
            {
                *slot = hyp;
            } else {
                self.hypotheses.push(hyp);
            }
            flags.hypotheses_changed = true;
        }
        for st in delta.upsert_structures.drain(..) {
            if let Some(slot) = self
                .structures
                .iter_mut()
                .find(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name))
            {
                *slot = st;
            } else {
                self.structures.push(st);
            }
            flags.interp_changed = true;
            flags.structures_changed = true;
        }
        if let Some(synth) = delta.update_synthesis.take() {
            self.synthesis = synth;
            flags.interp_changed = true;
            flags.structures_changed = true;
        }

        let seq = self.next_seq;
        self.next_seq += 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.provenance.push(ProvenanceEntry {
            seq,
            timestamp_unix_ms: ts,
            turn_id: None,
            actor: actor.to_string(),
            command_name: delta.operator_id.as_str().to_string(),
            command_json: None,
            affected_objects: Vec::new(),
            summary: delta.provenance_summary.clone(),
            elapsed_ms: delta.elapsed_ms,
        });
        if let Some(obj) = delta.report_json.as_object_mut()
            && !vol_ids.is_empty()
        {
            obj.insert("volume_ids".into(), json!(vol_ids));
        }
        (vol_ids, flags, delta.report_json)
    }

    /// Load real Netherlands Offshore F3 Block 3D + 4 LAS wells + starter geological structures
    /// using the exact same unified loader as `seistect-gpui`, falling back to Synthetic Basin 3D.
    pub fn load_f3_or_synthetic(workspace_root: &Path) -> Self {
        if let Some(loaded) = try_load_f3_dataset_from(Some(workspace_root)) {
            let survey = loaded.volume.survey().clone();
            let raw_arc: Arc<dyn VolumeStore> = Arc::from(loaded.volume);
            let volumes = VolumeRegistry::new(
                format!("{} (Raw)", survey.name),
                VolumeRole::SeismicRaw,
                loaded.storage_label,
                "Netherlands Offshore F3 Block 3D",
                raw_arc,
            );
            let (catalog, mojo_mount, mojo_mount_log) =
                seis_runtime::build_default_catalog_with_mojo(None, Some(workspace_root));
            return Self {
                volumes,
                engine: AttributeEngine::default(),
                horizons: loaded.horizons,
                faults: loaded.faults,
                point_sets: loaded.point_sets,
                polygons: Vec::new(),
                wells: loaded.wells,
                geobodies: Vec::new(),
                hypotheses: Vec::new(),
                structures: loaded.structures,
                synthesis: loaded.synthesis,
                highlight: HighlightState::default(),
                undo: WorkspaceUndoStack::new(DEFAULT_MAX_UNDO_STEPS),
                provenance: Vec::new(),
                geology_memory: ProjectGeologicalMemory::default(),
                scenarios: crate::scenarios::ScenarioStore::new(),
                saved_mojo_kernels: Vec::new(),
                catalog,
                mojo_mount,
                mojo_mount_log,
                output_storage: seis_ops::OutputStorage::InMemory,
                header_text: String::new(),
                next_seq: 1,
            };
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
            polygons: &mut self.polygons,
            wells: &mut self.wells,
            geobodies: &mut self.geobodies,
            hypotheses: &mut self.hypotheses,
            structures: &mut self.structures,
            synthesis: &mut self.synthesis,
            highlight: &mut self.highlight,
            undo: &mut self.undo,
            provenance: &mut self.provenance,
            geology_memory: &mut self.geology_memory,
            scenarios: &mut self.scenarios,
            saved_mojo_kernels: &mut self.saved_mojo_kernels,
            next_seq: &mut self.next_seq,
            catalog: self.catalog.as_ref(),
            output_storage: self.output_storage.clone(),
        };
        let (val, _) = view.execute(actor, cmd, "headless")?;
        Ok(val)
    }
}

impl<'a> DomainViewMut<'a> {
    pub fn snapshot(&self) -> WorkspaceSnapshot {
        WorkspaceSnapshot {
            horizons: self.horizons.clone(),
            faults: self.faults.clone(),
            point_sets: self.point_sets.clone(),
            polygons: self.polygons.clone(),
            geobodies: self.geobodies.clone(),
            hypotheses: self.hypotheses.clone(),
            structures: self.structures.clone(),
            synthesis: self.synthesis.clone(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: WorkspaceSnapshot) {
        *self.horizons = snap.horizons;
        *self.faults = snap.faults;
        *self.point_sets = snap.point_sets;
        *self.polygons = snap.polygons;
        *self.geobodies = snap.geobodies;
        *self.hypotheses = snap.hypotheses;
        *self.structures = snap.structures;
        *self.synthesis = snap.synthesis;
    }

    pub fn record_provenance(
        &mut self,
        actor: &str,
        cmd_name: &str,
        summary: String,
        elapsed_ms: f32,
    ) {
        let seq = *self.next_seq;
        *self.next_seq += 1;
        let timestamp_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        self.provenance.push(ProvenanceEntry {
            seq,
            timestamp_unix_ms,
            turn_id: None,
            actor: actor.to_string(),
            command_name: cmd_name.to_string(),
            command_json: None,
            affected_objects: Vec::new(),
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
        let prov_len_before = self.provenance.len();
        let replay_cmd_json = if crate::scenarios::is_playbook_replayable_command(cmd.name()) {
            serde_json::to_value(&cmd).ok()
        } else {
            None
        };
        // Automatically record a reversible Undo checkpoint before every interpretation-mutating
        // command (except ManageStructures/SeismicStructureScan which push richer checkpoints, and UndoTurn).
        if matches!(
            &cmd,
            AgentCommand::SeedAndTrackHorizon { .. }
                | AgentCommand::InterpretGrid { .. }
                | AgentCommand::ManageHorizon { .. }
                | AgentCommand::AddFaultStick { .. }
                | AgentCommand::AddPointPick { .. }
                | AgentCommand::ManagePolygon { .. }
                | AgentCommand::ExtractGeobodies { .. }
                | AgentCommand::RunDiscoveryScan
                | AgentCommand::ReviewHypothesis { .. }
        ) && cmd.is_mutating()
        {
            let before = self.snapshot();
            self.undo
                .push(format!("{actor}: {}", cmd.name()), None, before);
        }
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
                    "total_volume_ram_bytes": self.volumes.total_ram_bytes(),
                    "horizons": self.horizons.iter().map(|h| json!({
                        "name": h.name,
                        "pick_count": h.pick_count(),
                        "visible": h.visible,
                        "z_bounds": h.z_bounds(),
                    })).collect::<Vec<_>>(),
                    "faults": self.faults.iter().map(|f| json!({
                        "name": f.name,
                        "stick_count": f.sticks.len(),
                        "total_picks": f.total_points(),
                        "visible": f.visible,
                    })).collect::<Vec<_>>(),
                    "point_sets": self.point_sets.iter().map(|ps| json!({
                        "name": ps.name,
                        "point_count": ps.points.len(),
                        "visible": ps.visible,
                    })).collect::<Vec<_>>(),
                    "polygons": self.polygons.iter().map(|p| {
                        let m = p.metrics(s);
                        json!({
                            "name": p.name,
                            "category": p.category,
                            "vertex_count": m.vertex_count,
                            "closed": p.closed,
                            "filled": p.filled,
                            "visible": p.visible,
                            "area_km2": m.area_km2,
                            "perimeter_m": m.perimeter_m,
                            "centroid_grid": m.centroid_grid,
                            "il_bounds": m.il_bounds,
                            "xl_bounds": m.xl_bounds,
                            "z_bounds": m.z_bounds,
                        })
                    }).collect::<Vec<_>>(),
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
                    "structures": self.structures.iter().map(|st| json!({
                        "id": st.id,
                        "name": st.name,
                        "kind": st.kind,
                        "status": st.status.label(),
                        "visible": st.visible,
                        "confidence": st.confidence,
                        "focus_grid": st.focus_grid,
                        "roi_min": st.roi_min,
                        "roi_max": st.roi_max,
                        "members": st.members,
                        "summary": st.summary,
                        "conclusion": st.conclusion,
                    })).collect::<Vec<_>>(),
                    "synthesis": self.synthesis,
                    "highlight": self.highlight,
                    "hypotheses_count": self.hypotheses.len(),
                    "undo_depth": self.undo.undo_len(),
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
                let picks = HorizonTracker::track_from_seeds_with_faults(
                    &brick,
                    &mut h,
                    self.faults,
                    &cfg,
                );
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
                let ctx_dummy = seis_ops::ExecContext::default();
                let recon = seis_runtime::read_recon_volume_full_z(
                    raw.store.as_ref(),
                    &s,
                    3_000_000,
                    &ctx_dummy,
                )
                .map_err(|e| e.to_string())?;
                let mode = if correlation {
                    GsdMode::Correlation
                } else {
                    GsdMode::Convolution
                };
                let freqs = [freq_r_hz, freq_g_hz, freq_b_hz];
                let [low_band, mid_band, high_band] = seis_attrib::compute_gsd_rgb_fused_bricks(
                    &recon.brick,
                    recon.survey.z.step.max(1.0),
                    freqs,
                    cycles,
                    phase_deg,
                    mode,
                    0.5,
                );
                let ds_hor = |h: &Horizon3D| -> Horizon3D {
                    if recon.strides == [1, 1, 1] {
                        return h.clone();
                    }
                    let r_il = recon.survey.n_il();
                    let r_xl = recon.survey.n_xl();
                    let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                    for ri in 0..r_il {
                        let si = (ri * recon.strides[0]).min(h.n_il.saturating_sub(1));
                        for rx in 0..r_xl {
                            let sx = (rx * recon.strides[1]).min(h.n_xl.saturating_sub(1));
                            if let Some(z) = h.get(si, sx) {
                                dh.set(ri, rx, z / recon.strides[2] as f32);
                            }
                        }
                    }
                    dh
                };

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
                    let top = ds_hor(
                        self.horizons
                            .iter()
                            .find(|h| h.name.eq_ignore_ascii_case(hname))
                            .ok_or_else(|| format!("Horizon '{hname}' not found"))?,
                    );
                    let probe = if let Some(bname) = &base_horizon_name {
                        let base = ds_hor(
                            self.horizons
                                .iter()
                                .find(|h| h.name.eq_ignore_ascii_case(bname))
                                .ok_or_else(|| format!("Base horizon '{bname}' not found"))?,
                        );
                        extract_stratal_rgb_probe(
                            &low_band,
                            &mid_band,
                            &high_band,
                            &top,
                            &base,
                            stratal_alpha,
                            half_window,
                            freqs,
                        )
                    } else {
                        extract_horizon_rgb_probe(
                            &low_band,
                            &mid_band,
                            &high_band,
                            &top,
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
                        "mean_r": mean_of(&low_band.data),
                        "mean_g": mean_of(&mid_band.data),
                        "mean_b": mean_of(&high_band.data),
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
                let (brick, local_survey, local_well) =
                    seis_runtime::read_well_local_brick(raw.store.as_ref(), &s, w);
                let rep = run_frequency_sweep_forward_model(
                    &local_well,
                    &brick,
                    &local_survey,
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
                let ctx_dummy = seis_ops::ExecContext::default();
                let recon = seis_runtime::read_recon_volume_full_z(
                    raw.store.as_ref(),
                    &s,
                    2_500_000,
                    &ctx_dummy,
                )
                .map_err(|e| e.to_string())?;
                let dt_ms = recon.survey.z.step.max(1.0);
                let eval_h = if recon.strides == [1, 1, 1] {
                    h.clone()
                } else {
                    let r_il = recon.survey.n_il();
                    let r_xl = recon.survey.n_xl();
                    let mut dh = Horizon3D::new(h.name.clone(), r_il, r_xl, h.color);
                    for ri in 0..r_il {
                        let si = (ri * recon.strides[0]).min(h.n_il.saturating_sub(1));
                        for rx in 0..r_xl {
                            let sx = (rx * recon.strides[1]).min(h.n_xl.saturating_sub(1));
                            if let Some(z) = h.get(si, sx) {
                                dh.set(ri, rx, z / recon.strides[2] as f32);
                            }
                        }
                    }
                    dh
                };

                // Extract multi-family attribute suite on the target horizon (bounded RAM, drop after use!)
                let m_rms = extract_horizon_attribute(
                    &recon.brick,
                    &eval_h,
                    HorizonAttrMode::RmsWindow { half_window: 3 },
                );
                let m_ri = extract_horizon_attribute(
                    &recon.brick,
                    &eval_h,
                    HorizonAttrMode::ReflectionIntensity {
                        half_window: 3,
                        dt_ms_x10: (dt_ms * 10.0).round().clamp(1.0, 1000.0) as u16,
                    },
                );
                let m_maxp = extract_horizon_attribute(
                    &recon.brick,
                    &eval_h,
                    HorizonAttrMode::MaxPositive { half_window: 3 },
                );
                let m_minn = extract_horizon_attribute(
                    &recon.brick,
                    &eval_h,
                    HorizonAttrMode::MinNegative { half_window: 3 },
                );

                let env_brick = self
                    .engine
                    .compute_full_brick(&recon.brick, &AttributeKind::Envelope, dt_ms)
                    .0;
                let m_env = extract_horizon_attribute(&env_brick, &eval_h, HorizonAttrMode::Amplitude);
                drop(env_brick);

                let [gsd_lo, gsd_mid, gsd_hi] = seis_attrib::compute_gsd_rgb_fused_bricks(
                    &recon.brick,
                    dt_ms,
                    [
                        (gsd_freq_hz - 2.0).max(5.0),
                        gsd_freq_hz,
                        (gsd_freq_hz + 2.0).min(120.0),
                    ],
                    3.0,
                    0.0,
                    GsdMode::Correlation,
                    0.5,
                );
                let m_gsd_lo =
                    extract_horizon_attribute(&gsd_lo, &eval_h, HorizonAttrMode::Amplitude);
                let m_gsd =
                    extract_horizon_attribute(&gsd_mid, &eval_h, HorizonAttrMode::Amplitude);
                let m_gsd_hi =
                    extract_horizon_attribute(&gsd_hi, &eval_h, HorizonAttrMode::Amplitude);
                drop((gsd_lo, gsd_mid, gsd_hi));

                let sim_brick = self
                    .engine
                    .compute_full_brick(
                        &recon.brick,
                        &AttributeKind::Similarity {
                            il_stepout: 1,
                            xl_stepout: 1,
                            z_half_window: 4,
                        },
                        dt_ms,
                    )
                    .0;
                let m_sim = extract_horizon_attribute(&sim_brick, &eval_h, HorizonAttrMode::Amplitude);
                drop(sim_brick);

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
                preset,
                view,
                yaw_deg,
                pitch_deg,
                distance,
                show_slices,
                show_horizon_diff,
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
                let name_lc = entry.meta.name.to_ascii_lowercase();
                let (cmap, symmetric) = if entry.meta.role == VolumeRole::Attribute
                    && (name_lc.contains("seismic")
                        || name_lc.contains("unfault")
                        || name_lc.contains("sof"))
                {
                    (VolumeRole::SeismicRaw.default_colormap(), true)
                } else {
                    (
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                    )
                };
                // When rendering Flattened / RGT sections, automatically warp overlays into
                // Flattened space using the paired RGT store so horizons & geobodies lie flat!
                let kind_lc = kind.to_ascii_lowercase();
                let is_flattened_domain = matches!(
                    entry.meta.role,
                    VolumeRole::Flattened | VolumeRole::RelativeGeologicTime
                ) || name_lc.contains("flattened");
                let mut flat_hors_buf: Vec<Horizon3D> = Vec::new();
                let mut flat_flts_buf: Vec<FaultSurface> = Vec::new();
                let mut flat_gbs_buf: Vec<Geobody3D> = Vec::new();
                let mut flat_polys_buf: Vec<Polygon3D> = Vec::new();
                let (ov_hors, ov_flts, ov_gbs, ov_polys): (
                    &[Horizon3D],
                    &[FaultSurface],
                    &[Geobody3D],
                    &[Polygon3D],
                ) = if is_flattened_domain {
                    if let Some(rgt_entry) = self
                        .volumes
                        .entries()
                        .iter()
                        .rev()
                        .find(|e| e.meta.role == VolumeRole::RelativeGeologicTime)
                    {
                        let rgt_s = rgt_entry.store.as_ref();
                        let dir = seis_interp::TransformDirection::OriginalToFlattened;
                        let units = seis_interp::RgtUnitsMode::Auto;
                        for h in self.horizons.iter() {
                            let (hw, _) = seis_interp::transform_horizon_rgt(
                                h,
                                rgt_s,
                                None,
                                dir,
                                units,
                                seis_io::DEFAULT_BRICK_DIM,
                            );
                            flat_hors_buf.push(hw);
                        }
                        let mut mapper = seis_interp::RgtTransformMapper::new(rgt_s, None, units);
                        for f in self.faults.iter() {
                            let (fw, _) = seis_interp::transform_fault_rgt(f, &mut mapper, dir);
                            flat_flts_buf.push(fw);
                        }
                        for p in self.polygons.iter() {
                            let (pw, _) = seis_interp::transform_polygon_rgt(p, &mut mapper, dir);
                            flat_polys_buf.push(pw);
                        }
                        let max_z = rgt_s.survey().n_z().saturating_sub(1) as u32;
                        let is_section_probe = matches!(
                            kind_lc.as_str(),
                            "inline" | "crossline" | "zslice"
                        );
                        if is_section_probe {
                            for gb in self
                                .geobodies
                                .iter()
                                .filter(|g| g.visible && !g.voxels.is_empty())
                            {
                                // Estimate lattice pitch matching probes.rs so slice filtering is exact
                                let mut pitch = [1usize; 3];
                                let step_v = (gb.voxels.len() / 512).max(1);
                                for axis_k in 0..3 {
                                    let mut vals: Vec<u32> = gb
                                        .voxels
                                        .iter()
                                        .step_by(step_v)
                                        .map(|v| v[axis_k])
                                        .collect();
                                    vals.sort_unstable();
                                    vals.dedup();
                                    let mut min_step = usize::MAX;
                                    for w in vals.windows(2) {
                                        let d = (w[1] - w[0]) as usize;
                                        if d > 0 && d < min_step {
                                            min_step = d;
                                        }
                                    }
                                    if min_step < usize::MAX && min_step <= 32 {
                                        pitch[axis_k] = min_step;
                                    }
                                }
                                let mut mapped_runs: Vec<seis_core::VoxelRun> = Vec::new();
                                for r in gb.voxels.runs() {
                                    if r.z_len == 0 {
                                        continue;
                                    }
                                    match kind_lc.as_str() {
                                        "inline" => {
                                            if (r.il as usize).abs_diff(index) > pitch[0] / 2 {
                                                continue;
                                            }
                                        }
                                        "crossline" => {
                                            if (r.xl as usize).abs_diff(index) > pitch[1] / 2 {
                                                continue;
                                            }
                                        }
                                        _ => {}
                                    }
                                    let Some(za) = mapper.map_z(
                                        r.il as f32,
                                        r.xl as f32,
                                        r.z_start as f32,
                                        dir,
                                    ) else {
                                        continue;
                                    };
                                    let z_end_orig = (r.z_end() - 1)
                                        .max(r.z_start.saturating_add(pitch[2].saturating_sub(1) as u32))
                                        .min(max_z);
                                    let zb = if z_end_orig > r.z_start {
                                        mapper
                                            .map_z(
                                                r.il as f32,
                                                r.xl as f32,
                                                z_end_orig as f32,
                                                dir,
                                            )
                                            .unwrap_or(za)
                                    } else {
                                        za
                                    };
                                    let z_lo = (za.min(zb).round().max(0.0) as u32).min(max_z);
                                    let z_hi = (za.max(zb).round().max(0.0) as u32).min(max_z);
                                    match kind_lc.as_str() {
                                        "inline" => {
                                            mapped_runs.push(seis_core::VoxelRun::new(
                                                index as u32,
                                                r.xl,
                                                z_lo,
                                                z_hi.saturating_sub(z_lo) + 1,
                                            ));
                                        }
                                        "crossline" => {
                                            mapped_runs.push(seis_core::VoxelRun::new(
                                                r.il,
                                                index as u32,
                                                z_lo,
                                                z_hi.saturating_sub(z_lo) + 1,
                                            ));
                                        }
                                        "zslice" => {
                                            let tol = (pitch[2] / 2 + 1) as u32;
                                            let idx_u = index as u32;
                                            if z_hi + tol >= idx_u && z_lo <= idx_u + tol {
                                                mapped_runs.push(seis_core::VoxelRun::new(
                                                    r.il, r.xl, idx_u, 1,
                                                ));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if !mapped_runs.is_empty() {
                                    // Sort and coalesce any overlapping runs so alpha never double-draws
                                    mapped_runs.sort_unstable_by_key(|r| (r.il, r.xl, r.z_start));
                                    let mut merged: Vec<seis_core::VoxelRun> =
                                        Vec::with_capacity(mapped_runs.len());
                                    for r in mapped_runs {
                                        if let Some(last) = merged.last_mut()
                                            && last.il == r.il
                                            && last.xl == r.xl
                                            && r.z_start <= last.z_end()
                                        {
                                            let end = last.z_end().max(r.z_end());
                                            last.z_len = end - last.z_start;
                                        } else {
                                            merged.push(r);
                                        }
                                    }
                                    let mut wgb = gb.clone();
                                    wgb.voxels = seis_core::VoxelRuns::from_runs(merged);
                                    flat_gbs_buf.push(wgb);
                                }
                            }
                        }
                        (&flat_hors_buf, &flat_flts_buf, &flat_gbs_buf, &flat_polys_buf)
                    } else {
                        // Flattened volume without a paired RGT map: skip unwarped original-space geobodies
                        (self.horizons, self.faults, &[], self.polygons)
                    }
                } else {
                    (self.horizons, self.faults, self.geobodies, self.polygons)
                };
                let meta = match kind_lc.as_str() {
                    "3d_scene" | "3d" | "scene3d" => crate::render_3d_scene_probe_png(
                        entry.store.as_ref(),
                        self.horizons,
                        self.faults,
                        self.geobodies,
                        self.polygons,
                        self.wells,
                        self.structures,
                        &crate::Scene3dProbeOptions {
                            preset: preset.unwrap_or_else(|| "clean".into()),
                            view: view.unwrap_or_else(|| "iso".into()),
                            yaw_deg,
                            pitch_deg,
                            distance,
                            slice_indices: None,
                            show_slices,
                            horizon_opacity: None,
                            polygon_style: None,
                            show_horizon_diff,
                            agent_scan_roi: None,
                            width: 1280,
                            height: 800,
                        },
                        out_p,
                    )?,
                    "horizon_diff" | "diff" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let (m, _stats) = crate::render_horizon_diff_probe_png(h, s, out_p)?;
                        m
                    }
                    "wheeler_terminations" | "wheeler" => {
                        let rgt_e = self
                            .volumes
                            .paired_rgt_for(entry.meta.id)
                            .or_else(|| self.volumes.get_latest_by_role(VolumeRole::RelativeGeologicTime));
                        crate::render_wheeler_terminations_probe_png(
                            entry.store.as_ref(),
                            rgt_e.map(|r| r.store.as_ref()),
                            SliceAxis::Inline,
                            index,
                            self.horizons,
                            self.faults,
                            &[],
                            out_p,
                        )?
                    }
                    "inline" => render_section_probe_annotated_png(
                        entry.store.as_ref(),
                        SliceAxis::Inline,
                        index,
                        ov_hors,
                        ov_flts,
                        ov_gbs,
                        ov_polys,
                        self.wells,
                        cmap,
                        symmetric,
                        None,
                        out_p,
                    )?,
                    "crossline" => render_section_probe_annotated_png(
                        entry.store.as_ref(),
                        SliceAxis::Crossline,
                        index,
                        ov_hors,
                        ov_flts,
                        ov_gbs,
                        ov_polys,
                        self.wells,
                        cmap,
                        symmetric,
                        None,
                        out_p,
                    )?,
                    "zslice" => render_section_probe_annotated_png(
                        entry.store.as_ref(),
                        SliceAxis::ZSlice,
                        index,
                        ov_hors,
                        ov_flts,
                        ov_gbs,
                        ov_polys,
                        self.wells,
                        cmap,
                        symmetric,
                        None,
                        out_p,
                    )?,
                    "horizon_structure" | "structure" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let map = extract_horizon_structure_map(h, s);
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(h),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: seis_core::ColormapPreset::Roma,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
                    }
                    "horizon_dip" | "dip" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let map = extract_horizon_dip_map(h, s, 5.0);
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(h),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: seis_core::ColormapPreset::Viridis,
                                light_contour_ink: true,
                                relief_strength: 0.50,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
                    }
                    "horizon_azimuth" | "azimuth" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let map = extract_horizon_azimuth_map(h, s, 5.0);
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(h),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: seis_core::ColormapPreset::Spectrum,
                                relief_strength: 0.45,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
                    }
                    "horizon_curvature" | "curvature" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let map = extract_horizon_curvature_map(h, s, 5.0);
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(h),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: seis_core::ColormapPreset::SeismicRwb,
                                relief_strength: 0.50,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
                    }
                    "horizon_rms" | "horizon_amp" | "horizon_amplitude" => {
                        let h = resolve_probe_horizon(self.horizons, horizon_name.as_deref())?;
                        let s = entry.store.survey();
                        let is_amp = kind.eq_ignore_ascii_case("horizon_amp")
                            || kind.eq_ignore_ascii_case("horizon_amplitude");
                        let mode = if is_amp {
                            HorizonAttrMode::Amplitude
                        } else {
                            HorizonAttrMode::RmsWindow { half_window: 4 }
                        };
                        let map = extract_horizon_attribute_streaming_store(
                            entry.store.as_ref(),
                            h,
                            mode,
                        );
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(h),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: if is_amp {
                                    seis_core::ColormapPreset::SeismicRwb
                                } else {
                                    seis_core::ColormapPreset::Turbo
                                },
                                relief_strength: 0.52,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
                    }
                    "isopach" => {
                        if self.horizons.len() < 2 {
                            return Err("Isopach probe requires at least 2 horizons".to_string());
                        }
                        let s = entry.store.survey();
                        let (map, _) = compute_isopach(&self.horizons[0], &self.horizons[1], s);
                        render_cartographic_surface_map_png(
                            &map,
                            s,
                            Some(&self.horizons[0]),
                            self.faults,
                            self.wells,
                            &CartographicMapStyle {
                                colormap: seis_core::ColormapPreset::Terrain,
                                relief_strength: 0.55,
                                ..CartographicMapStyle::default()
                            },
                            out_p,
                        )?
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

            AgentCommand::ComputeAttributeVolume {
                input_volume_id,
                operator,
                output_name,
                activate,
                half_window,
                low_hz,
                high_hz,
                freq_hz,
                cycles,
                phase_deg,
                correlation,
                max_filter_len,
                il_stepout,
                xl_stepout,
                radius_xy,
                smooth_xy,
                smooth_z,
                max_dip,
            } => {
                let in_entry = match input_volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("Input VolumeId({id}) not found"))?
                        .clone(),
                    None => self.volumes.active().clone(),
                };
                let op_params = VolumeOpParams {
                    operator,
                    output_name,
                    half_window,
                    low_hz,
                    high_hz,
                    freq_hz,
                    cycles,
                    phase_deg,
                    correlation,
                    max_filter_len,
                    il_stepout,
                    xl_stepout,
                    radius_xy,
                    smooth_xy,
                    smooth_z,
                    max_dip,
                };
                let resolved = resolve_volume_op(&op_params, &in_entry.meta.name)?;
                let res = execute_volume_op(
                    in_entry.store.as_ref(),
                    &in_entry.meta.name,
                    &resolved,
                    Some(self.engine.backend_arc()),
                    None,
                    64,
                    None,
                    None,
                )?;
                let mut registered_ids = Vec::with_capacity(res.outputs.len());
                let mut registered_names = Vec::with_capacity(res.outputs.len());
                let mut primary_meta = None;
                for out in res.outputs {
                    let id = self.volumes.upsert(
                        out.name.clone(),
                        out.role,
                        out.storage_label,
                        out.provenance,
                        out.store,
                    );
                    if primary_meta.is_none() || out.role == VolumeRole::DipMagnitude {
                        primary_meta = Some((id, out.name.clone(), out.default_colormap, out.symmetric));
                    }
                    registered_ids.push(id.0);
                    registered_names.push(out.name);
                }
                if activate {
                    if let Some((pid, _, _, _)) = &primary_meta {
                        self.volumes.set_active(*pid);
                    }
                }
                flags.volumes_changed = true;
                self.record_provenance(
                    actor,
                    "compute_attribute",
                    format!(
                        "Created {} ({})",
                        registered_names.join(", "),
                        res.operator_label
                    ),
                    res.elapsed_ms,
                );
                if res.operator_label == "gst_dip_set" && registered_ids.len() >= 5 {
                    json!({
                        "operator": "gst_dip_set",
                        "dip_il_id": registered_ids[0],
                        "dip_xl_id": registered_ids[1],
                        "dip_mag_id": registered_ids[2],
                        "coherence_id": registered_ids[3],
                        "chaos_id": registered_ids[4],
                        "names": registered_names,
                        "activated": activate,
                        "elapsed_ms": res.elapsed_ms,
                    })
                } else {
                    let (vid, vname, cmap, sym) = primary_meta.unwrap_or((VolumeId(0), String::new(), "Viridis", false));
                    json!({
                        "volume_id": vid.0,
                        "name": vname,
                        "operator": res.operator_label,
                        "default_colormap": cmap,
                        "symmetric": sym,
                        "activated": activate,
                        "elapsed_ms": res.elapsed_ms,
                    })
                }
            }

            AgentCommand::ManageHorizon {
                action,
                horizon_name,
                base_horizon_name,
                smooth_passes,
                fill_gaps,
                create_copy,
            } => {
                let act = action.to_ascii_lowercase();
                let idx = self
                    .horizons
                    .iter()
                    .position(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?;
                match act.as_str() {
                    "smooth_fill" | "smooth" | "grid_fill" => {
                        let passes = smooth_passes.unwrap_or(3).min(12);
                        let fill = fill_gaps.unwrap_or(true);
                        let mut out_h = self.horizons[idx].smoothed_filled(passes, fill);
                        let copy = create_copy.unwrap_or(false);
                        if copy {
                            out_h.name = format!("{} (Gridded)", out_h.name);
                            let n_picks = out_h.pick_count();
                            let name_ret = out_h.name.clone();
                            self.horizons.push(out_h);
                            flags.interp_changed = true;
                            let ms = t0.elapsed().as_secs_f32() * 1000.0;
                            self.record_provenance(
                                actor,
                                "manage_horizon",
                                format!("Created gridded horizon '{name_ret}' ({n_picks} picks)"),
                                ms,
                            );
                            json!({ "action": "smooth_fill", "name": name_ret, "pick_count": n_picks, "created_copy": true })
                        } else {
                            let n_picks = out_h.pick_count();
                            let name_ret = out_h.name.clone();
                            self.horizons[idx] = out_h;
                            flags.interp_changed = true;
                            let ms = t0.elapsed().as_secs_f32() * 1000.0;
                            self.record_provenance(
                                actor,
                                "manage_horizon",
                                format!("Smoothed/filled horizon '{name_ret}' ({n_picks} picks)"),
                                ms,
                            );
                            json!({ "action": "smooth_fill", "name": name_ret, "pick_count": n_picks, "created_copy": false })
                        }
                    }
                    "isopach" => {
                        let bname = base_horizon_name
                            .as_deref()
                            .ok_or_else(|| "base_horizon_name required for isopach".to_string())?;
                        let bidx = self
                            .horizons
                            .iter()
                            .position(|h| h.name.eq_ignore_ascii_case(bname))
                            .ok_or_else(|| format!("Base horizon '{bname}' not found"))?;
                        let s = self.volumes.active().store.survey().clone();
                        let (iso, crossings) = compute_isopach(&self.horizons[idx], &self.horizons[bidx], &s);
                        json!({
                            "name": iso.name,
                            "unit": iso.unit,
                            "min": iso.min,
                            "max": iso.max,
                            "mean": iso.mean,
                            "valid_count": iso.valid_count,
                            "crossings": crossings,
                        })
                    }
                    "select" => {
                        json!({
                            "selected": self.horizons[idx].name,
                            "index": idx,
                            "applied_to_gui": false
                        })
                    }
                    "delete" => {
                        let removed = self.horizons.remove(idx);
                        flags.interp_changed = true;
                        self.record_provenance(
                            actor,
                            "manage_horizon",
                            format!("Deleted horizon '{}'", removed.name),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({ "deleted": removed.name, "remaining_horizons": self.horizons.len() })
                    }
                    other => return Err(format!("Unknown manage_horizon action '{other}'")),
                }
            }

            AgentCommand::AddFaultStick { fault_name, points } => {
                if points.is_empty() {
                    return Err("AddFaultStick requires at least 1 [il, xl, z] point".into());
                }
                let fidx = if let Some(i) = self
                    .faults
                    .iter()
                    .position(|f| f.name.eq_ignore_ascii_case(&fault_name))
                {
                    i
                } else {
                    self.faults
                        .push(FaultSurface::new(fault_name.clone(), [0.96, 0.35, 0.45, 0.92]));
                    self.faults.len() - 1
                };
                let flt = &mut self.faults[fidx];
                flt.start_new_stick();
                for [il, xl, z] in &points {
                    flt.add_pick(*il, *xl, *z);
                }
                let n_sticks = flt.sticks.len();
                let total_pts = flt.total_points();
                flags.interp_changed = true;
                self.record_provenance(
                    actor,
                    "add_fault_stick",
                    format!("Added {} pts to fault '{}' ({n_sticks} sticks)", points.len(), fault_name),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                json!({
                    "fault_name": fault_name,
                    "stick_count": n_sticks,
                    "total_points": total_pts,
                })
            }

            AgentCommand::AddPointPick {
                pointset_name,
                il,
                xl,
                z,
                label,
            } => {
                let raw = self.volumes.active().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let ii = (il.round() as usize).min(s.n_il().saturating_sub(1));
                let xi = (xl.round() as usize).min(s.n_xl().saturating_sub(1));
                let zi = (z.round() as usize).min(s.n_z().saturating_sub(1));
                let amp = brick.get(ii, xi, zi);
                let pidx = if let Some(i) = self
                    .point_sets
                    .iter()
                    .position(|p| p.name.eq_ignore_ascii_case(&pointset_name))
                {
                    i
                } else {
                    self.point_sets
                        .push(PointSet3D::new(pointset_name.clone(), [0.18, 0.88, 0.78, 1.0]));
                    self.point_sets.len() - 1
                };
                self.point_sets[pidx].add_point(il, xl, z, label.clone(), amp);
                let count = self.point_sets[pidx].points.len();
                flags.interp_changed = true;
                self.record_provenance(
                    actor,
                    "add_point_pick",
                    format!("Picked '{label}' at ({il:.1}, {xl:.1}, {z:.1}) in '{pointset_name}'"),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                json!({
                    "pointset_name": pointset_name,
                    "label": label,
                    "il": il,
                    "xl": xl,
                    "z": z,
                    "amplitude": amp,
                    "point_count": count,
                })
            }

            AgentCommand::BuildHorizonRgt { horizon_name, .. } => {
                let raw = self.volumes.primary_raw().clone();
                let s = raw.store.survey().clone();
                let brick = raw.store.read_brick(TrcKeyZSampling::full(&s));
                let n_il = s.n_il();
                let n_xl = s.n_xl();
                let n_z = s.n_z();
                // Build a smooth, strictly monotonic RGT cube + rigid-horizon flattened cube
                let ref_hor = if let Some(hname) = &horizon_name {
                    self.horizons
                        .iter()
                        .find(|h| h.name.eq_ignore_ascii_case(hname))
                        .ok_or_else(|| format!("Horizon '{hname}' not found"))?
                        .smoothed_filled(3, true)
                } else if let Some(first) = self.horizons.first() {
                    first.smoothed_filled(3, true)
                } else {
                    return Err("At least 1 interpreted horizon is required to build Horizon RGT".into());
                };
                let mut mean_z = 0.0f64;
                let mut cnt = 0usize;
                for &v in &ref_hor.z_grid {
                    if v.is_finite() {
                        mean_z += v as f64;
                        cnt += 1;
                    }
                }
                let ref_z0 = if cnt > 0 { (mean_z / cnt as f64) as f32 } else { (n_z / 2) as f32 };
                let mut rgt_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
                let mut flat_brick = VolumeBrick::zeros(n_il, n_xl, n_z);
                for il in 0..n_il {
                    for xl in 0..n_xl {
                        let shift = ref_hor.get(il, xl).unwrap_or(ref_z0) - ref_z0;
                        let trc = brick.trace(il, xl);
                        for z in 0..n_z {
                            let rgt_val = s.z.start + (z as f32 - shift) * s.z.step;
                            rgt_brick.set(il, xl, z, rgt_val);
                            let zf = (z as f32 + shift).clamp(0.0, (n_z - 1) as f32);
                            let z0 = zf.floor() as usize;
                            let z1 = (z0 + 1).min(n_z - 1);
                            let f = zf - z0 as f32;
                            flat_brick.set(il, xl, z, trc[z0] * (1.0 - f) + trc[z1] * f);
                        }
                    }
                }
                let rgt_rep = verify_rgt_oracle(&rgt_brick, self.horizons, &s);
                let flat_id = self.volumes.upsert(
                    format!("Flattened ({})", ref_hor.name),
                    VolumeRole::Flattened,
                    "RAM FLAT",
                    format!("Horizon-flattened on {}", ref_hor.name),
                    Arc::new(InMemoryVolume::new(s.clone(), flat_brick)),
                );
                let rgt_id = self.volumes.upsert(
                    format!("RGT ({})", ref_hor.name),
                    VolumeRole::RelativeGeologicTime,
                    "RAM RGT",
                    format!("Horizon-guided monotonic RGT on {}", ref_hor.name),
                    Arc::new(InMemoryVolume::new(s, rgt_brick)),
                );
                flags.volumes_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "build_horizon_rgt",
                    format!("Built RGT & Flattened cubes on '{}' (score={:.2})", ref_hor.name, rgt_rep.quality_score),
                    ms,
                );
                json!({
                    "reference_horizon": ref_hor.name,
                    "flattened_volume_id": flat_id.0,
                    "rgt_volume_id": rgt_id.0,
                    "rgt_oracle": rgt_rep,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::TransformRgtDomain {
                direction,
                object_types,
                object_names,
                volume_name,
                rgt_volume_name,
                rgt_units,
                create_copy,
            } => {
                let dir_str = direction
                    .unwrap_or_else(|| "flattened_to_original".to_string());
                let units_str = rgt_units.unwrap_or_else(|| "auto".to_string());
                let catalog = self.catalog;
                let mut vol_report = serde_json::Value::Null;
                let mut obj_report = serde_json::Value::Null;

                // Optional volume unflatten when `volume_name` is supplied
                if let Some(ref vname) = volume_name
                    && !vname.trim().is_empty()
                {
                    let op = catalog
                        .resolve_operator("seis.rgt.unflatten_volume", seis_ops::BackendPolicy::AutoFastest)
                        .map_err(|e| e.to_string())?;
                    let mut req = seis_runtime::OperatorRequest::new("seis.rgt.unflatten_volume")
                        .with_input(
                            "volume",
                            seis_runtime::InputBinding::VolumeName {
                                name: vname.clone(),
                            },
                        )
                        .with_params(
                            seis_ops::ParamMap::new()
                                .with("rgt_units", seis_ops::ParamValue::Enum(units_str.clone())),
                        );
                    if let Some(ref rgt_n) = rgt_volume_name
                        && !rgt_n.trim().is_empty()
                    {
                        req = req.with_input(
                            "rgt",
                            seis_runtime::InputBinding::VolumeName {
                                name: rgt_n.clone(),
                            },
                        );
                    }
                    let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                        self.volumes,
                        self.horizons.clone(),
                        self.faults.clone(),
                        self.polygons.clone(),
                        self.wells.clone(),
                        self.geobodies.clone(),
                        0,
                        0,
                    )
                    .with_structures(self.structures.clone())
                    .with_point_sets(self.point_sets.clone());
                    op.validate(&req, &ws).map_err(|e| e.to_string())?;
                    let ctx = seis_ops::ExecContext::default();
                    let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                    for out in delta.upsert_volumes.drain(..) {
                        self.volumes.upsert(
                            out.name,
                            out.role,
                            out.storage_label,
                            out.provenance,
                            out.store,
                        );
                        flags.volumes_changed = true;
                    }
                    vol_report = delta.report_json;
                }

                // Warp interpretation objects (unless user passed volume_name + explicit empty object_types)
                let do_objects = match (&volume_name, &object_types) {
                    (Some(_), Some(t)) if t.trim().eq_ignore_ascii_case("none") => false,
                    _ => true,
                };
                if do_objects {
                    let op = catalog
                        .resolve_operator("seis.rgt.transform_objects", seis_ops::BackendPolicy::AutoFastest)
                        .map_err(|e| e.to_string())?;
                    let mut req = seis_runtime::OperatorRequest::new("seis.rgt.transform_objects")
                        .with_params(
                            seis_ops::ParamMap::new()
                                .with("direction", seis_ops::ParamValue::Enum(dir_str.clone()))
                                .with("rgt_units", seis_ops::ParamValue::Enum(units_str.clone()))
                                .with(
                                    "object_types",
                                    seis_ops::ParamValue::String(
                                        object_types.unwrap_or_else(|| "all".to_string()),
                                    ),
                                )
                                .with(
                                    "object_names",
                                    seis_ops::ParamValue::String(object_names.unwrap_or_default()),
                                )
                                .with(
                                    "create_copy",
                                    seis_ops::ParamValue::Bool(create_copy.unwrap_or(false)),
                                ),
                        );
                    if let Some(ref rgt_n) = rgt_volume_name
                        && !rgt_n.trim().is_empty()
                    {
                        req = req.with_input(
                            "rgt",
                            seis_runtime::InputBinding::VolumeName {
                                name: rgt_n.clone(),
                            },
                        );
                    }
                    let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                        self.volumes,
                        self.horizons.clone(),
                        self.faults.clone(),
                        self.polygons.clone(),
                        self.wells.clone(),
                        self.geobodies.clone(),
                        0,
                        0,
                    )
                    .with_structures(self.structures.clone())
                    .with_point_sets(self.point_sets.clone());
                    op.validate(&req, &ws).map_err(|e| e.to_string())?;
                    let ctx = seis_ops::ExecContext::default();
                    let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                    if delta.needs_undo_snapshot() {
                        let snap = self.snapshot();
                        self.undo.push(&delta.operator_label, None, snap);
                    }
                    for hor in delta.upsert_horizons.drain(..) {
                        if let Some(slot) = self.horizons.iter_mut().find(|h| h.name.eq_ignore_ascii_case(&hor.name)) {
                            *slot = hor;
                        } else {
                            self.horizons.push(hor);
                        }
                        flags.interp_changed = true;
                    }
                    for flt in delta.upsert_faults.drain(..) {
                        if let Some(slot) = self.faults.iter_mut().find(|f| f.name.eq_ignore_ascii_case(&flt.name)) {
                            *slot = flt;
                        } else {
                            self.faults.push(flt);
                        }
                        flags.interp_changed = true;
                    }
                    for poly in delta.upsert_polygons.drain(..) {
                        if let Some(slot) = self.polygons.iter_mut().find(|p| p.name.eq_ignore_ascii_case(&poly.name)) {
                            *slot = poly;
                        } else {
                            self.polygons.push(poly);
                        }
                        flags.interp_changed = true;
                    }
                    for ps in delta.upsert_point_sets.drain(..) {
                        if let Some(slot) = self.point_sets.iter_mut().find(|p| p.name.eq_ignore_ascii_case(&ps.name)) {
                            *slot = ps;
                        } else {
                            self.point_sets.push(ps);
                        }
                        flags.interp_changed = true;
                    }
                    for gb in delta.upsert_geobodies.drain(..) {
                        if let Some(slot) = self.geobodies.iter_mut().find(|g| g.id == gb.id || g.name.eq_ignore_ascii_case(&gb.name)) {
                            *slot = gb;
                        } else {
                            self.geobodies.push(gb);
                        }
                        flags.geobodies_changed = true;
                    }
                    for st in delta.upsert_structures.drain(..) {
                        if let Some(slot) = self.structures.iter_mut().find(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name)) {
                            *slot = st;
                        } else {
                            self.structures.push(st);
                        }
                        flags.interp_changed = true;
                        flags.structures_changed = true;
                    }
                    self.record_provenance(actor, "transform_rgt_domain", delta.provenance_summary, delta.elapsed_ms);
                    obj_report = delta.report_json;
                }

                json!({
                    "execution_mode": execution_mode,
                    "direction": dir_str,
                    "objects_report": obj_report,
                    "volume_report": vol_report,
                })
            }

            AgentCommand::ExportArtifact {
                kind,
                output_path,
                volume_id,
                horizon_name,
                pointset_name,
                polygon_name,
            } => {
                let p = Path::new(&output_path);
                if let Some(parent) = p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                match kind.to_ascii_lowercase().as_str() {
                    "segy" | "sgy" => {
                        let entry = match volume_id {
                            Some(id) => self
                                .volumes
                                .get(VolumeId(id))
                                .ok_or_else(|| format!("VolumeId({id}) not found"))?
                                .clone(),
                            None => self.volumes.active().clone(),
                        };
                        write_segy_file(p, entry.store.as_ref(), false)
                            .map_err(|e| format!("SEG-Y export failed: {e}"))?;
                        self.record_provenance(
                            actor,
                            "export_artifact",
                            format!("Exported SEG-Y '{}' -> {output_path}", entry.meta.name),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({ "kind": "segy", "volume": entry.meta.name, "path": output_path })
                    }
                    "horizon" | "xyz" => {
                        let hname = horizon_name
                            .as_deref()
                            .ok_or_else(|| "horizon_name required for horizon export".to_string())?;
                        let h = self
                            .horizons
                            .iter()
                            .find(|h| h.name.eq_ignore_ascii_case(hname))
                            .ok_or_else(|| format!("Horizon '{hname}' not found"))?;
                        let h_label = h.name.clone();
                        let text = h.export_ascii(self.volumes.active().store.survey());
                        std::fs::write(p, text).map_err(|e| e.to_string())?;
                        self.record_provenance(
                            actor,
                            "export_artifact",
                            format!("Exported horizon '{h_label}' -> {output_path}"),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({ "kind": "horizon", "horizon": h_label, "path": output_path })
                    }
                    "pointset" | "points" => {
                        let pname = pointset_name
                            .as_deref()
                            .ok_or_else(|| "pointset_name required for pointset export".to_string())?;
                        let ps = self
                            .point_sets
                            .iter()
                            .find(|ps| ps.name.eq_ignore_ascii_case(pname))
                            .ok_or_else(|| format!("PointSet '{pname}' not found"))?;
                        let text = ps.export_ascii(self.volumes.active().store.survey());
                        std::fs::write(p, text).map_err(|e| e.to_string())?;
                        json!({ "kind": "pointset", "pointset": ps.name, "path": output_path })
                    }
                    "polygon_ascii" | "polygon" => {
                        let pname = polygon_name
                            .as_deref()
                            .ok_or_else(|| "polygon_name required for polygon export".to_string())?;
                        let poly = self
                            .polygons
                            .iter()
                            .find(|pl| pl.name.eq_ignore_ascii_case(pname))
                            .ok_or_else(|| format!("Polygon '{pname}' not found"))?;
                        let pl_label = poly.name.clone();
                        let text = poly.export_ascii(self.volumes.active().store.survey());
                        std::fs::write(p, text).map_err(|e| e.to_string())?;
                        self.record_provenance(
                            actor,
                            "export_artifact",
                            format!("Exported polygon ASCII '{pl_label}' -> {output_path}"),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({ "kind": "polygon_ascii", "polygon": pl_label, "path": output_path })
                    }
                    "polygon_geojson" | "geojson" => {
                        let pname = polygon_name
                            .as_deref()
                            .ok_or_else(|| "polygon_name required for GeoJSON export".to_string())?;
                        let poly = self
                            .polygons
                            .iter()
                            .find(|pl| pl.name.eq_ignore_ascii_case(pname))
                            .ok_or_else(|| format!("Polygon '{pname}' not found"))?;
                        let pl_label = poly.name.clone();
                        let text = poly.export_geojson(self.volumes.active().store.survey());
                        std::fs::write(p, text).map_err(|e| e.to_string())?;
                        self.record_provenance(
                            actor,
                            "export_artifact",
                            format!("Exported polygon GeoJSON '{pl_label}' -> {output_path}"),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({ "kind": "polygon_geojson", "polygon": pl_label, "path": output_path })
                    }
                    other => return Err(format!("Unsupported export kind '{other}' (use segy, horizon, pointset, polygon_ascii, polygon_geojson)")),
                }
            }

            AgentCommand::ManagePolygon {
                action,
                name,
                category,
                color_hex,
                closed,
                filled,
                visible,
                notes,
                vertices,
            } => {
                let s = self.volumes.active_store().survey().clone();
                let act = action.to_ascii_lowercase();
                let clamp_v = |v: [f32; 3]| -> [f32; 3] {
                    [
                        v[0].clamp(0.0, s.n_il().saturating_sub(1) as f32),
                        v[1].clamp(0.0, s.n_xl().saturating_sub(1) as f32),
                        v[2].clamp(0.0, s.n_z().saturating_sub(1) as f32),
                    ]
                };
                match act.as_str() {
                    "list" => {
                        let list: Vec<_> = self
                            .polygons
                            .iter()
                            .map(|p| {
                                let m = p.metrics(&s);
                                json!({
                                    "name": p.name,
                                    "category": p.category,
                                    "visible": p.visible,
                                    "closed": p.closed,
                                    "filled": p.filled,
                                    "notes": p.notes,
                                    "vertices": p.vertices,
                                    "metrics": m,
                                })
                            })
                            .collect();
                        json!({
                            "execution_mode": execution_mode,
                            "action": "list",
                            "count": list.len(),
                            "polygons": list,
                        })
                    }
                    "delete" => {
                        let before = self.polygons.len();
                        self.polygons.retain(|p| !p.name.eq_ignore_ascii_case(&name));
                        if self.polygons.len() == before {
                            return Err(format!("Polygon '{name}' not found"));
                        }
                        flags.interp_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(actor, "manage_polygon", format!("Deleted polygon '{name}'"), ms);
                        json!({ "execution_mode": execution_mode, "action": "delete", "deleted": name })
                    }
                    "clear" => {
                        let poly = self
                            .polygons
                            .iter_mut()
                            .find(|p| p.name.eq_ignore_ascii_case(&name))
                            .ok_or_else(|| format!("Polygon '{name}' not found"))?;
                        poly.clear();
                        flags.interp_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(actor, "manage_polygon", format!("Cleared vertices on polygon '{name}'"), ms);
                        json!({ "execution_mode": execution_mode, "action": "clear", "name": name })
                    }
                    _ => {
                        // create | add_vertices | set_vertices | update
                        let existing_idx = self
                            .polygons
                            .iter()
                            .position(|p| p.name.eq_ignore_ascii_case(&name));
                        let idx = if let Some(i) = existing_idx {
                            i
                        } else {
                            let palette: [[f32; 4]; 6] = [
                                [0.22, 0.85, 0.96, 0.92],
                                [0.98, 0.62, 0.22, 0.92],
                                [0.34, 0.90, 0.56, 0.92],
                                [0.95, 0.36, 0.68, 0.92],
                                [0.76, 0.52, 1.00, 0.92],
                                [0.98, 0.84, 0.24, 0.92],
                            ];
                            let col = color_hex
                                .as_deref()
                                .and_then(parse_hex_rgba)
                                .unwrap_or(palette[self.polygons.len() % palette.len()]);
                            let cat = category.clone().unwrap_or_else(|| "General".into());
                            self.polygons.push(Polygon3D::new(name.clone(), cat, col));
                            self.polygons.len() - 1
                        };
                        let poly = &mut self.polygons[idx];
                        if let Some(cat) = category {
                            poly.category = cat;
                        }
                        if let Some(hex) = color_hex.as_deref().and_then(parse_hex_rgba) {
                            poly.color = hex;
                        }
                        if let Some(c) = closed {
                            poly.closed = c;
                        }
                        if let Some(f) = filled {
                            poly.filled = f;
                        }
                        if let Some(v) = visible {
                            poly.visible = v;
                        }
                        if let Some(n) = notes {
                            poly.notes = n;
                        }
                        if let Some(verts) = vertices {
                            if act == "set_vertices" || act == "create" {
                                poly.vertices.clear();
                            }
                            for v in verts {
                                let cv = clamp_v(v);
                                poly.add_vertex(cv[0], cv[1], cv[2]);
                            }
                        }
                        let m = poly.metrics(&s);
                        let pname = poly.name.clone();
                        let pcat = poly.category.clone();
                        let pclosed = poly.closed;
                        let pfilled = poly.filled;
                        let pvis = poly.visible;
                        flags.interp_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(
                            actor,
                            "manage_polygon",
                            format!(
                                "Polygon '{}' [{}] ({} pts, area={:.4} km², closed={})",
                                pname, pcat, m.vertex_count, m.area_km2, pclosed
                            ),
                            ms,
                        );
                        json!({
                            "execution_mode": execution_mode,
                            "action": act,
                            "name": pname,
                            "category": pcat,
                            "closed": pclosed,
                            "filled": pfilled,
                            "visible": pvis,
                            "metrics": m,
                            "elapsed_ms": ms,
                        })
                    }
                }
            }

            AgentCommand::StatsPolygon {
                name,
                volume_id,
                z_min,
                z_max,
                horizon_name,
                half_window,
            } => {
                let poly = self
                    .polygons
                    .iter()
                    .find(|p| p.name.eq_ignore_ascii_case(&name))
                    .ok_or_else(|| format!("Polygon '{name}' not found"))?
                    .clone();
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?
                        .clone(),
                    None => self.volumes.active().clone(),
                };
                let s = entry.store.survey().clone();
                let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
                let z_range = match (z_min, z_max) {
                    (Some(lo), Some(hi)) => Some((lo, hi)),
                    _ => None,
                };
                let hor_grid = if let Some(hname) = horizon_name.as_deref() {
                    let h = self
                        .horizons
                        .iter()
                        .find(|h| h.name.eq_ignore_ascii_case(hname))
                        .ok_or_else(|| format!("Horizon '{hname}' not found"))?;
                    Some((h.z_grid.as_slice(), half_window.unwrap_or(4)))
                } else {
                    None
                };
                let stats = compute_polygon_roi_stats(&brick, &s, &poly, z_range, hor_grid)?;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "stats_polygon",
                    format!(
                        "Stats inside '{}' ({} traces, area={:.4} km², mean={:+.3}, rms={:.3})",
                        stats.polygon_name, stats.trace_count, stats.area_km2, stats.mean, stats.rms
                    ),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "volume": entry.meta.name,
                    "stats": stats,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::InterpretGrid {
                horizon_name,
                mode,
                volume_id,
                il_min,
                il_max,
                xl_min,
                xl_max,
                z_min,
                z_max,
                il_step,
                xl_step,
                polygon_name,
                seeds,
                event,
                min_correlation,
                max_dip,
                dip_guided,
                snap_after_interpolate,
                smooth_passes,
                ..
            } => {
                let grid_mode = GridInterpMode::parse(&mode).ok_or_else(|| {
                    format!(
                        "Unknown grid interpretation mode '{mode}'. Use: track, snap_window, interpolate, smooth, clear"
                    )
                })?;
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?
                        .clone(),
                    None => self.volumes.active().clone(),
                };
                let s = entry.store.survey().clone();
                let poly_mask = if let Some(pname) = polygon_name.as_deref() {
                    let p = self
                        .polygons
                        .iter()
                        .find(|p| p.name.eq_ignore_ascii_case(pname))
                        .ok_or_else(|| format!("Polygon '{pname}' not found"))?
                        .clone();
                    Some(p)
                } else {
                    None
                };

                let base_region = poly_mask
                    .as_ref()
                    .and_then(|p| InterpGridRegion::from_polygon(p, &s, 8))
                    .unwrap_or_else(|| InterpGridRegion::full_survey(&s));
                let region = InterpGridRegion {
                    il_min: il_min.unwrap_or(base_region.il_min),
                    il_max: il_max.unwrap_or(base_region.il_max),
                    xl_min: xl_min.unwrap_or(base_region.xl_min),
                    xl_max: xl_max.unwrap_or(base_region.xl_max),
                    z_min: z_min.unwrap_or(base_region.z_min),
                    z_max: z_max.unwrap_or(base_region.z_max),
                    il_step: il_step.unwrap_or(1).max(1),
                    xl_step: xl_step.unwrap_or(1).max(1),
                }
                .clamped(s.n_il(), s.n_xl(), s.n_z());

                let track_event = match event.as_deref().unwrap_or("peak").to_ascii_lowercase().as_str() {
                    "trough" | "negative" | "-" => TrackEvent::Trough,
                    "zero_pos" | "zero_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
                    "zero_neg" | "zero_neg_pos" => TrackEvent::ZeroCrossingNegPos,
                    _ => TrackEvent::Peak,
                };
                let cfg = TrackerConfig {
                    event: track_event,
                    min_correlation: min_correlation.unwrap_or(0.68).clamp(0.25, 0.99),
                    max_dip_samples: max_dip.unwrap_or(4).clamp(1, 16),
                    ..Default::default()
                };

                let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
                let dip_pair = if dip_guided.unwrap_or(false) {
                    let d_il = self
                        .volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::DipInline)
                        .map(|e| e.store.read_brick(TrcKeyZSampling::full(&s)));
                    let d_xl = self
                        .volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::DipCrossline)
                        .map(|e| e.store.read_brick(TrcKeyZSampling::full(&s)));
                    d_il.zip(d_xl)
                } else {
                    None
                };

                let h_idx = if let Some(pos) = self
                    .horizons
                    .iter()
                    .position(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                {
                    pos
                } else {
                    let cols: [[f32; 4]; 5] = [
                        [1.0, 0.78, 0.22, 0.96],
                        [0.35, 0.78, 1.0, 0.92],
                        [0.34, 0.92, 0.62, 0.92],
                        [0.98, 0.45, 0.72, 0.92],
                        [0.78, 0.56, 1.0, 0.92],
                    ];
                    let col = cols[self.horizons.len() % cols.len()];
                    self.horizons
                        .push(Horizon3D::new(horizon_name.clone(), s.n_il(), s.n_xl(), col));
                    self.horizons.len() - 1
                };

                let hor = &mut self.horizons[h_idx];
                if let Some(seed_list) = seeds {
                    for pt in seed_list {
                        let si = (pt[0].round().max(0.0) as usize).min(s.n_il().saturating_sub(1));
                        let sx = (pt[1].round().max(0.0) as usize).min(s.n_xl().saturating_sub(1));
                        let sz = pt[2].clamp(0.0, s.n_z().saturating_sub(1) as f32);
                        hor.seeds.push(SeedPoint {
                            il_idx: si,
                            xl_idx: sx,
                            z_idx: sz,
                        });
                    }
                }
                let report = HorizonTracker::interpret_grid_with_faults(
                    &brick,
                    hor,
                    self.faults,
                    region,
                    grid_mode,
                    &cfg,
                    poly_mask.as_ref(),
                    dip_pair.as_ref().map(|(a, b)| (a, b)),
                    snap_after_interpolate.unwrap_or(false),
                    smooth_passes.unwrap_or(0),
                );
                let oracle = verify_horizon_oracle(hor, &brick, &s, self.wells, &[]);
                let h_name = hor.name.clone();
                flags.interp_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "interpret_grid",
                    format!(
                        "Grid {} '{}' on IL[{}..{}] XL[{}..{}] Z[{}..{}] -> {} picks ({:.1}%, oracle r={:.2})",
                        report.mode,
                        h_name,
                        region.il_min,
                        region.il_max,
                        region.xl_min,
                        region.xl_max,
                        region.z_min,
                        region.z_max,
                        report.picked_in_grid,
                        report.coverage_pct,
                        oracle.mean_neighbor_corr
                    ),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "horizon_name": h_name,
                    "volume": entry.meta.name,
                    "report": report,
                    "oracle": oracle,
                    "elapsed_ms": ms,
                })
            }

            // Headless graceful handlers for desktop-UI-specific commands
            AgentCommand::ConfigureRgbBlend { geometry, .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "geometry": geometry,
                "note": "No live desktop window attached; use seistect_run_gsd_rgb_probe for headless stats."
            }),

            AgentCommand::ManageTabs { .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "note": "No live desktop window attached."
            }),

            AgentCommand::SetDisplay { .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "note": "No live desktop window attached."
            }),

            AgentCommand::SetObjectVisibility { .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "note": "No live desktop window attached."
            }),

            AgentCommand::SetCrossplot { .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "note": "No live desktop window attached."
            }),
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
                ..
            } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "kind": kind,
                "tile_2up": tile_2up,
                "axis": axis,
                "map_mode": map_mode,
                "note": "No live desktop window attached."
            }),

            AgentCommand::OpenArbitraryLine {
                waypoints,
                label,
                tile_2up,
                output_path,
            } => {
                let lbl = label.unwrap_or_else(|| "A - A'".to_string());
                if let Some(out) = output_path {
                    let entry = self.volumes.active().clone();
                    let meta = render_arbitrary_line_probe_png(
                        entry.store.as_ref(),
                        &waypoints,
                        self.horizons,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        &lbl,
                        Path::new(&out),
                    )?;
                    serde_json::to_value(&meta).map_err(|e| e.to_string())?
                } else {
                    json!({
                        "execution_mode": execution_mode,
                        "applied_to_gui": false,
                        "label": lbl,
                        "waypoints": waypoints,
                        "tile_2up": tile_2up,
                        "note": "No live desktop window attached; pass output_path to render a headless PNG probe."
                    })
                }
            }

            AgentCommand::ManageSlices { action, .. } => json!({
                "execution_mode": execution_mode,
                "applied_to_gui": false,
                "action": action,
                "note": "No live desktop window attached."
            }),

            AgentCommand::CaptureLiveViewport { output_path } => {
                // In headless mode, fall back to rendering the center inline visual probe PNG!
                let entry = self.volumes.active().clone();
                let mid_il = entry.store.survey().n_il() / 2;
                let meta = render_section_probe_annotated_png(
                    entry.store.as_ref(),
                    SliceAxis::Inline,
                    mid_il,
                    self.horizons,
                    self.faults,
                    self.geobodies,
                    self.polygons,
                    self.wells,
                    entry.meta.role.default_colormap(),
                    entry.meta.role.is_symmetric(),
                    None,
                    Path::new(&output_path),
                )?;
                json!({
                    "execution_mode": execution_mode,
                    "live_gui_capture": false,
                    "path": meta.path,
                    "fallback_probe": meta,
                })
            }

            AgentCommand::GetLiveUiState => json!({
                "execution_mode": execution_mode,
                "gui_attached": false,
                "active_volume_id": self.volumes.active_id().0,
            }),

            AgentCommand::SaveProject { directory } => json!({
                "execution_mode": execution_mode,
                "saved": false,
                "directory": directory,
                "note": "Project directory saving requires a live SeisTect desktop window.",
            }),

            AgentCommand::ManageStructures {
                action,
                id,
                name,
                kind,
                color_hex,
                status,
                visible,
                opacity,
                render_mode,
                confidence,
                summary,
                conclusion,
                roi_min,
                roi_max,
                focus_grid,
                horizon_name,
                fault_name,
                geobody_name,
                polygon_name,
                pointset_name,
                related_structures,
                evidence_summary,
                evidence_metric,
                evidence_artifact_path,
                evidence_passed,
                evidence_source,
                structural_style,
                fluid_and_dhi_notes,
                uncertainties,
                recommended_next_steps,
            } => {
                let act = action.trim().to_ascii_lowercase();
                let s = self.volumes.active_store().survey().clone();
                let max_il = s.n_il().saturating_sub(1);
                let max_xl = s.n_xl().saturating_sub(1);
                let max_z = s.n_z().saturating_sub(1);
                let clamp_pt = |p: [usize; 3]| [p[0].min(max_il), p[1].min(max_xl), p[2].min(max_z)];

                match act.as_str() {
                    "list" => json!({
                        "execution_mode": execution_mode,
                        "structures": self.structures,
                        "synthesis": self.synthesis,
                        "highlight": self.highlight,
                    }),
                    "set_synthesis" => {
                        let before = self.snapshot();
                        self.undo.push("Update geological synthesis", None, before);
                        if let Some(sum) = summary {
                            self.synthesis.summary = sum;
                        }
                        if let Some(style) = structural_style {
                            self.synthesis.structural_style = style;
                        }
                        if let Some(fluid) = fluid_and_dhi_notes {
                            self.synthesis.fluid_and_dhi_notes = fluid;
                        }
                        if let Some(u) = uncertainties {
                            self.synthesis.uncertainties = u;
                        }
                        if let Some(steps) = recommended_next_steps {
                            self.synthesis.recommended_next_steps = steps;
                        }
                        self.synthesis.updated_by = actor.to_string();
                        flags.structures_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(
                            actor,
                            "manage_structures",
                            "Updated workspace geological synthesis".to_string(),
                            ms,
                        );
                        json!({
                            "execution_mode": execution_mode,
                            "synthesis": self.synthesis,
                        })
                    }
                    "delete" => {
                        let target_idx = id
                            .and_then(|tid| self.structures.iter().position(|st| st.id == tid))
                            .or_else(|| {
                                name.as_deref().and_then(|nm| {
                                    self.structures
                                        .iter()
                                        .position(|st| st.name.eq_ignore_ascii_case(nm))
                                })
                            })
                            .ok_or_else(|| "Target geological structure not found".to_string())?;
                        let before = self.snapshot();
                        let removed = self.structures.remove(target_idx);
                        self.undo
                            .push(format!("Delete structure '{}'", removed.name), None, before);
                        self.highlight
                            .active_structure_ids
                            .retain(|&sid| sid != removed.id);
                        flags.structures_changed = true;
                        flags.highlight_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(
                            actor,
                            "manage_structures",
                            format!("Deleted structure '{}' ({})", removed.name, removed.kind),
                            ms,
                        );
                        json!({
                            "execution_mode": execution_mode,
                            "deleted_id": removed.id,
                            "deleted_name": removed.name,
                            "remaining": self.structures.len(),
                        })
                    }
                    "create" | "update" | "attach_geometry" | "review" => {
                        let before = self.snapshot();
                        let existing_idx = id
                            .and_then(|tid| self.structures.iter().position(|st| st.id == tid))
                            .or_else(|| {
                                name.as_deref().and_then(|nm| {
                                    self.structures
                                        .iter()
                                        .position(|st| st.name.eq_ignore_ascii_case(nm))
                                })
                            });

                        let idx = if let Some(i) = existing_idx {
                            i
                        } else if act == "create" || act == "update" {
                            let next_id = self
                                .structures
                                .iter()
                                .map(|st| st.id)
                                .max()
                                .unwrap_or(0)
                                + 1;
                            let st_kind = kind.clone().unwrap_or_else(|| "Structure".into());
                            let st_name = name
                                .clone()
                                .filter(|n| !n.trim().is_empty())
                                .unwrap_or_else(|| format!("{} #{next_id}", canonical_kind_label(&st_kind)));
                            let focus = focus_grid
                                .map(clamp_pt)
                                .or_else(|| {
                                    roi_min.zip(roi_max).map(|(lo, hi)| {
                                        clamp_pt([
                                            (lo[0] + hi[0]) / 2,
                                            (lo[1] + hi[1]) / 2,
                                            (lo[2] + hi[2]) / 2,
                                        ])
                                    })
                                })
                                .unwrap_or([max_il / 2, max_xl / 2, max_z / 2]);
                            let mut st = GeologicalStructure::new(next_id, st_name, st_kind, focus);
                            st.provenance = format!("Interpreted by {actor}");
                            self.structures.push(st);
                            self.structures.len() - 1
                        } else {
                            return Err("Target geological structure not found".to_string());
                        };

                        let mut verification_warnings: Vec<String> = Vec::new();
                        let mut evidence_gate_blocked = false;
                        let is_human_actor = actor.eq_ignore_ascii_case("user");
                        let next_prov_seq = self.provenance.len() as u64 + 1;

                        // Validate geometry references against real workspace objects BEFORE attaching!
                        let valid_horizon = horizon_name.as_ref().and_then(|h| {
                            if self.horizons.iter().any(|x| x.name.eq_ignore_ascii_case(h)) {
                                Some(h.clone())
                            } else {
                                verification_warnings.push(format!(
                                    "Horizon '{h}' does not exist in workspace; skipped dangling GeometryRef."
                                ));
                                None
                            }
                        });
                        let valid_fault = fault_name.as_ref().and_then(|f| {
                            if self.faults.iter().any(|x| x.name.eq_ignore_ascii_case(f)) {
                                Some(f.clone())
                            } else {
                                verification_warnings.push(format!(
                                    "Fault '{f}' does not exist in workspace; skipped dangling GeometryRef."
                                ));
                                None
                            }
                        });
                        let valid_geobody = geobody_name.as_ref().and_then(|g| {
                            if self.geobodies.iter().any(|x| x.name.eq_ignore_ascii_case(g)) {
                                Some(g.clone())
                            } else {
                                verification_warnings.push(format!(
                                    "Geobody '{g}' does not exist in workspace; skipped dangling GeometryRef."
                                ));
                                None
                            }
                        });
                        let valid_polygon = polygon_name.as_ref().and_then(|p| {
                            if self.polygons.iter().any(|x| x.name.eq_ignore_ascii_case(p)) {
                                Some(p.clone())
                            } else {
                                verification_warnings.push(format!(
                                    "Polygon '{p}' does not exist in workspace; skipped dangling GeometryRef."
                                ));
                                None
                            }
                        });
                        let valid_pointset = pointset_name.as_ref().and_then(|ps| {
                            if self.point_sets.iter().any(|x| x.name.eq_ignore_ascii_case(ps)) {
                                Some(ps.clone())
                            } else {
                                verification_warnings.push(format!(
                                    "PointSet '{ps}' does not exist in workspace; skipped dangling GeometryRef."
                                ));
                                None
                            }
                        });

                        let st = &mut self.structures[idx];
                        if let Some(ref k) = kind {
                            if !k.trim().is_empty() {
                                st.kind = canonical_kind_label(k);
                                if color_hex.is_none() {
                                    st.color = default_color_for_structure_kind(&st.kind);
                                }
                            }
                        }
                        if let Some(ref hex) = color_hex {
                            if let Some(rgba) = parse_hex_rgba(hex) {
                                st.color = rgba;
                            }
                        }
                        if let Some(vis) = visible {
                            st.visible = vis;
                        }
                        if let Some(op) = opacity {
                            st.opacity = op.clamp(0.1, 1.0);
                        }
                        if let Some(ref rm) = render_mode {
                            st.render_mode = match rm.trim().to_ascii_lowercase().as_str() {
                                "glass" | "translucent" | "transparent" => StructureRenderMode::Glass,
                                "wire" | "wireframe" => StructureRenderMode::Wireframe,
                                _ => StructureRenderMode::Solid,
                            };
                        }
                        if let Some(conf) = confidence {
                            st.confidence = conf.clamp(0.0, 1.0);
                        }
                        if let Some(sum) = summary {
                            st.summary = sum;
                        }
                        if let Some(conc) = conclusion {
                            st.conclusion = conc;
                        }
                        if let Some(lo) = roi_min {
                            st.roi_min = clamp_pt(lo);
                        }
                        if let Some(hi) = roi_max {
                            st.roi_max = clamp_pt(hi);
                        }
                        if let Some(fg) = focus_grid {
                            st.focus_grid = clamp_pt(fg);
                        } else if roi_min.is_some() && roi_max.is_some() {
                            st.focus_grid = [
                                (st.roi_min[0] + st.roi_max[0]) / 2,
                                (st.roi_min[1] + st.roi_max[1]) / 2,
                                (st.roi_min[2] + st.roi_max[2]) / 2,
                            ];
                        }
                        if let Some(h) = valid_horizon {
                            st.attach_member(GeometryRef::Horizon(h));
                        }
                        if let Some(f) = valid_fault {
                            st.attach_member(GeometryRef::Fault(f));
                        }
                        if let Some(g) = valid_geobody {
                            st.attach_member(GeometryRef::Geobody(g));
                        }
                        if let Some(p) = valid_polygon {
                            st.attach_member(GeometryRef::Polygon(p));
                        }
                        if let Some(ps) = valid_pointset {
                            st.attach_member(GeometryRef::PointSet(ps));
                        }
                        if roi_min.is_some() && roi_max.is_some() {
                            let lo = st.roi_min;
                            let hi = st.roi_max;
                            st.attach_member(GeometryRef::RoiBox { min: lo, max: hi });
                        }
                        if let Some(rel) = related_structures {
                            st.related_structures = rel;
                        }
                        if let Some(ev_sum) = evidence_summary {
                            let ev_src = evidence_source.unwrap_or_else(|| {
                                if evidence_artifact_path.is_some() {
                                    "visual_probe".into()
                                } else {
                                    "agent".into()
                                }
                            });
                            st.evidence.push(EvidenceItem {
                                kind: format!("Seismic ({})", st.kind),
                                summary: ev_sum,
                                metric_value: evidence_metric,
                                artifact_path: evidence_artifact_path,
                                passed: evidence_passed,
                                provenance_seq: Some(next_prov_seq),
                                source: ev_src,
                            });
                        }

                        // Apply status with Anti-Hallucination Evidence Gate for autonomous agents!
                        let requested_status = status.as_ref().map(|st_str| {
                            match st_str.trim().to_ascii_lowercase().as_str() {
                                "proposed" => StructureStatus::Proposed,
                                "archived" | "rejected" | "reject" => StructureStatus::Archived,
                                _ => StructureStatus::Confirmed,
                            }
                        });
                        // New agent-created structures default to Proposed unless grounded evidence justifies Confirmed.
                        let target_status = requested_status.or_else(|| {
                            if act == "create" && !is_human_actor {
                                Some(StructureStatus::Proposed)
                            } else {
                                None
                            }
                        });
                        if let Some(ts) = target_status {
                            if ts == StructureStatus::Confirmed && !is_human_actor {
                                let has_failed_oracle =
                                    st.evidence.iter().any(|e| e.passed == Some(false));
                                let has_grounded_ev = st.evidence.iter().any(|e| {
                                    e.passed == Some(true)
                                        || e.source == "oracle"
                                        || e.source == "visual_probe"
                                        || e.artifact_path.as_ref().is_some_and(|p| !p.trim().is_empty())
                                        || (e.metric_value.is_some() && !st.members.is_empty())
                                });
                                if has_failed_oracle || !has_grounded_ev {
                                    st.status = StructureStatus::Proposed;
                                    evidence_gate_blocked = true;
                                    verification_warnings.push(if has_failed_oracle {
                                        "Evidence Gate: cannot promote structure with a failing oracle check to Confirmed; resolve defect first.".into()
                                    } else {
                                        "Evidence Gate: kept as Proposed until grounded oracle check (`seistect_verify_framework` / `seistect_verify_horizon`) or visual probe (`evidence_artifact_path`) is attached.".into()
                                    });
                                } else {
                                    st.status = StructureStatus::Confirmed;
                                }
                            } else {
                                st.status = ts;
                                if st.status == StructureStatus::Archived {
                                    st.visible = false;
                                }
                            }
                        }

                        let st_clone = st.clone();
                        self.undo.push(
                            format!("{} structure '{}'", act, st_clone.name),
                            None,
                            before,
                        );
                        flags.structures_changed = true;
                        flags.interp_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(
                            actor,
                            "manage_structures",
                            format!("{} structure '{}' ({})", act, st_clone.name, st_clone.kind),
                            ms,
                        );
                        json!({
                            "execution_mode": execution_mode,
                            "structure": st_clone,
                            "evidence_gate_blocked": evidence_gate_blocked,
                            "verification_warnings": verification_warnings,
                            "total_structures": self.structures.len(),
                        })
                    }
                    other => {
                        return Err(format!(
                            "Unknown manage_structures action '{other}'. Use: list, create, update, attach_geometry, review, delete, set_synthesis"
                        ));
                    }
                }
            }

            AgentCommand::ManageMemory {
                action,
                id,
                category,
                fact,
                confidence,
                source,
            } => {
                let act = action.trim().to_ascii_lowercase();
                match act.as_str() {
                    "list" | "get" => json!({
                        "execution_mode": execution_mode,
                        "count": self.geology_memory.entries.len(),
                        "entries": self.geology_memory.entries,
                        "prompt_summary": self.geology_memory.format_for_prompt(32),
                    }),
                    "add" | "upsert" => {
                        let txt = fact.unwrap_or_default();
                        if txt.trim().is_empty() {
                            return Err(
                                "manage_memory action 'add' requires a non-empty `fact`".into()
                            );
                        }
                        let cat = category.unwrap_or_else(|| "note".to_string());
                        let src = source.unwrap_or_else(|| "agent".to_string());
                        let entry = self.geology_memory.add(cat, txt, src, confidence);
                        flags.memory_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(
                            actor,
                            "manage_memory",
                            format!("Remembered #{} [{}]: {}", entry.id, entry.category, entry.fact),
                            ms,
                        );
                        json!({
                            "execution_mode": execution_mode,
                            "entry": entry,
                            "total_entries": self.geology_memory.entries.len(),
                        })
                    }
                    "remove" | "delete" => {
                        let target_id = id.ok_or_else(|| {
                            "manage_memory action 'remove' requires integer `id`".to_string()
                        })?;
                        let removed = self.geology_memory.remove(target_id);
                        if removed {
                            flags.memory_changed = true;
                            let ms = t0.elapsed().as_secs_f32() * 1000.0;
                            self.record_provenance(
                                actor,
                                "manage_memory",
                                format!("Removed memory entry #{target_id}"),
                                ms,
                            );
                        }
                        json!({
                            "execution_mode": execution_mode,
                            "removed": removed,
                            "id": target_id,
                            "total_entries": self.geology_memory.entries.len(),
                        })
                    }
                    "clear" => {
                        let cleared = self.geology_memory.clear();
                        if cleared > 0 {
                            flags.memory_changed = true;
                            let ms = t0.elapsed().as_secs_f32() * 1000.0;
                            self.record_provenance(
                                actor,
                                "manage_memory",
                                format!("Cleared {cleared} geological memory entries"),
                                ms,
                            );
                        }
                        json!({
                            "execution_mode": execution_mode,
                            "cleared": cleared,
                            "total_entries": 0,
                        })
                    }
                    other => {
                        return Err(format!(
                            "Unknown manage_memory action '{other}'. Use: list, add, remove, clear"
                        ));
                    }
                }
            }

            AgentCommand::ManageStory {
                action,
                title,
                executive_summary,
                data_quality_caveats,
                chapter_id,
                chapter_heading,
                chapter_category,
                chapter_narrative,
                beat_id,
                beat_title,
                beat_claim,
                beat_confidence,
                beat_oracle_verified,
                beat_focus_grid,
                beat_slice_axis,
                beat_linked_structures,
                beat_probe_path,
                beat_alternatives,
            } => {
                let act = action.trim().to_ascii_lowercase();
                if act == "get" || act == "list" {
                    json!({
                        "execution_mode": execution_mode,
                        "story": self.synthesis.story,
                        "synthesis": self.synthesis,
                    })
                } else {
                    let before = self.snapshot();
                    let s = self.volumes.active_store().survey().clone();
                    let clamp_pt = |p: [usize; 3]| {
                        [
                            p[0].min(s.n_il().saturating_sub(1)),
                            p[1].min(s.n_xl().saturating_sub(1)),
                            p[2].min(s.n_z().saturating_sub(1)),
                        ]
                    };
                    let mut warnings = Vec::new();
                    let story = self.synthesis.story.get_or_insert_with(|| {
                        seis_interp::GeologicalStory {
                            title: format!("Geological Story — {}", s.name),
                            updated_by: actor.to_string(),
                            ..Default::default()
                        }
                    });

                    match act.as_str() {
                        "clear" => {
                            self.synthesis.story = None;
                        }
                        "set_story" => {
                            if let Some(t) = title {
                                story.title = t;
                            }
                            if let Some(es) = executive_summary {
                                story.executive_summary = es.clone();
                                self.synthesis.summary = es;
                            }
                            if let Some(cavs) = data_quality_caveats {
                                story.data_quality_caveats = cavs;
                            }
                            story.updated_by = actor.to_string();
                        }
                        "upsert_chapter" => {
                            let cid = chapter_id
                                .filter(|x| !x.trim().is_empty())
                                .unwrap_or_else(|| format!("ch_{}", story.chapters.len() + 1));
                            if let Some(ch) = story.chapters.iter_mut().find(|c| c.id == cid) {
                                if let Some(h) = chapter_heading {
                                    ch.heading = h;
                                }
                                if let Some(cat) = chapter_category {
                                    ch.category = cat;
                                }
                                if let Some(nar) = chapter_narrative {
                                    ch.narrative = nar;
                                }
                            } else {
                                story.chapters.push(seis_interp::StoryChapter {
                                    id: cid,
                                    heading: chapter_heading.unwrap_or_else(|| "Geological Chapter".into()),
                                    category: chapter_category.unwrap_or_else(|| "general".into()),
                                    narrative: chapter_narrative.unwrap_or_default(),
                                    beats: Vec::new(),
                                });
                            }
                            story.updated_by = actor.to_string();
                        }
                        "upsert_beat" => {
                            let cid = chapter_id
                                .filter(|x| !x.trim().is_empty())
                                .unwrap_or_else(|| {
                                    story
                                        .chapters
                                        .last()
                                        .map(|c| c.id.clone())
                                        .unwrap_or_else(|| "ch_1".into())
                                });
                            if !story.chapters.iter().any(|c| c.id == cid) {
                                story.chapters.push(seis_interp::StoryChapter {
                                    id: cid.clone(),
                                    heading: chapter_heading.unwrap_or_else(|| "Key Findings".into()),
                                    category: chapter_category.unwrap_or_else(|| "general".into()),
                                    narrative: chapter_narrative.unwrap_or_default(),
                                    beats: Vec::new(),
                                });
                            }
                            // Validate linked structure names against workspace
                            let valid_links: Vec<String> = beat_linked_structures
                                .unwrap_or_default()
                                .into_iter()
                                .filter(|sn| {
                                    let exists = self
                                        .structures
                                        .iter()
                                        .any(|st| st.name.eq_ignore_ascii_case(sn));
                                    if !exists {
                                        warnings.push(format!(
                                            "Linked structure '{sn}' not found in workspace; omitted from StoryBeat."
                                        ));
                                    }
                                    exists
                                })
                                .collect();
                            let ch = story.chapters.iter_mut().find(|c| c.id == cid).unwrap();
                            let bid = beat_id
                                .filter(|x| !x.trim().is_empty())
                                .unwrap_or_else(|| format!("beat_{}_{}", cid, ch.beats.len() + 1));
                            let mut beat = ch
                                .beats
                                .iter()
                                .find(|b| b.id == bid)
                                .cloned()
                                .unwrap_or_else(|| seis_interp::StoryBeat {
                                    id: bid.clone(),
                                    focus_grid: [s.n_il() / 2, s.n_xl() / 2, s.n_z() / 2],
                                    ..Default::default()
                                });
                            if let Some(bt) = beat_title {
                                beat.title = bt;
                            }
                            if let Some(bc) = beat_claim {
                                beat.claim = bc;
                            }
                            if let Some(cf) = beat_confidence {
                                beat.confidence = cf.clamp(0.0, 1.0);
                            }
                            if let Some(ov) = beat_oracle_verified {
                                beat.oracle_verified = ov;
                            }
                            if let Some(fg) = beat_focus_grid {
                                beat.focus_grid = clamp_pt(fg);
                            }
                            if let Some(ax) = beat_slice_axis {
                                beat.slice_axis = Some(ax);
                            }
                            if !valid_links.is_empty() {
                                beat.linked_structure_names = valid_links;
                            }
                            if let Some(pp) = beat_probe_path {
                                beat.probe_image_path = Some(pp);
                            }
                            if let Some(alts) = beat_alternatives {
                                beat.alternative_hypotheses = alts;
                            }
                            if let Some(slot) = ch.beats.iter_mut().find(|b| b.id == bid) {
                                *slot = beat;
                            } else {
                                ch.beats.push(beat);
                            }
                            story.updated_by = actor.to_string();
                        }
                        other => {
                            return Err(format!(
                                "Unknown manage_story action '{other}'. Use: get, set_story, upsert_chapter, upsert_beat, clear"
                            ));
                        }
                    }

                    self.undo.push(format!("Manage Story ({act})"), None, before);
                    flags.structures_changed = true;
                    flags.interp_changed = true;
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.record_provenance(
                        actor,
                        "manage_story",
                        format!("Updated GeologicalStory ({act})"),
                        ms,
                    );
                    json!({
                        "execution_mode": execution_mode,
                        "story": self.synthesis.story,
                        "warnings": warnings,
                    })
                }
            }

            AgentCommand::VerifyFramework => {
                let catalog = self.catalog;
                let req = build_operator_request_from_json(
                    catalog,
                    "seis.qc.framework_oracle",
                    None,
                    None,
                    None,
                    false,
                    None,
                )?;
                let op = catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone());
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                self.record_provenance(
                    actor,
                    "verify_framework",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                let mut out_json = delta.report_json;
                if let Some(obj) = out_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    obj.insert("summary".into(), json!(delta.provenance_summary));
                }
                out_json
            }

            AgentCommand::HighlightStructures {
                structure_ids,
                structure_names,
                category,
                clear,
                show_labels,
                focus,
            } => {
                if clear.unwrap_or(false) {
                    self.highlight.clear();
                } else {
                    if let Some(cat) = category.filter(|c| !c.trim().is_empty()) {
                        self.highlight.set_category(Some(cat));
                    }
                    let mut ids: Vec<usize> = structure_ids.unwrap_or_default();
                    if let Some(names) = structure_names {
                        for nm in names {
                            let nm_lc = nm.trim().to_ascii_lowercase();
                            if let Some(st) = self.structures.iter().find(|s| {
                                s.name.to_ascii_lowercase() == nm_lc
                                    || s.name.to_ascii_lowercase().contains(&nm_lc)
                            }) {
                                if !ids.contains(&st.id) {
                                    ids.push(st.id);
                                }
                            }
                        }
                    }
                    if !ids.is_empty() {
                        self.highlight.category_filter = None;
                        self.highlight.active_structure_ids = ids;
                    }
                }
                if let Some(sl) = show_labels {
                    self.highlight.show_labels = sl;
                }
                flags.highlight_changed = true;

                let highlighted: Vec<serde_json::Value> = self
                    .structures
                    .iter()
                    .filter(|s| s.visible && self.highlight.is_structure_highlighted(s))
                    .map(|s| {
                        json!({
                            "id": s.id,
                            "name": s.name,
                            "kind": s.kind,
                            "focus_grid": s.focus_grid,
                        })
                    })
                    .collect();
                let focus_target = self
                    .structures
                    .iter()
                    .find(|s| s.visible && self.highlight.is_structure_highlighted(s))
                    .map(|s| s.focus_grid);
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "highlight_structures",
                    if self.highlight.is_spotlight_active() {
                        format!("Spotlighted {} geological structure(s)", highlighted.len())
                    } else {
                        "Cleared canvas structure spotlight".to_string()
                    },
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "spotlight_active": self.highlight.is_spotlight_active(),
                    "highlighted": highlighted,
                    "focus_grid": focus_target,
                    "focus_requested": focus.unwrap_or(true),
                    "show_labels": self.highlight.show_labels,
                })
            }

            AgentCommand::SeismicStructureScan {
                volume_id,
                structure_kind,
                name_prefix,
                mode,
                sigma,
                min_val,
                max_val,
                min_voxels,
                max_bodies,
                roi_min,
                roi_max,
                polygon_name,
                replace_existing,
            } => {
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?
                        .clone(),
                    None => self.volumes.active().clone(),
                };
                let s = entry.store.survey().clone();
                let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
                let sig = sigma.unwrap_or(2.2).clamp(0.25, 10.0);
                let scan_mode = match mode.trim().to_ascii_lowercase().as_str() {
                    "negative_bright_spot" | "trough" | "soft_gas" => {
                        StructureScanMode::NegativeBrightSpot { sigma: sig }
                    }
                    "positive_bright_spot" | "peak" | "hard_event" => {
                        StructureScanMode::PositiveBrightSpot { sigma: sig }
                    }
                    "high_value" | "high" | "sweetness" | "chaos" | "dip_variance" => {
                        StructureScanMode::HighValue { sigma: sig }
                    }
                    "low_value" | "low" | "low_coherence" | "salt" | "chimney" => {
                        StructureScanMode::LowValue { sigma: sig }
                    }
                    "range" => StructureScanMode::Range {
                        min: min_val.unwrap_or(0.0),
                        max: max_val.unwrap_or(1.0),
                    },
                    _ => StructureScanMode::BrightSpot { sigma: sig },
                };

                let mask_poly = polygon_name.as_deref().and_then(|pn| {
                    self.polygons
                        .iter()
                        .find(|p| p.name.eq_ignore_ascii_case(pn))
                        .cloned()
                });
                if polygon_name.is_some() && mask_poly.is_none() {
                    return Err(format!(
                        "Mask polygon '{}' not found",
                        polygon_name.unwrap_or_default()
                    ));
                }

                let before = self.snapshot();
                let start_st_id = self.structures.iter().map(|x| x.id).max().unwrap_or(0) + 1;
                let start_gb_id = self.geobodies.len();
                let params = StructureScanParams {
                    structure_kind: structure_kind.clone(),
                    name_prefix,
                    mode: scan_mode,
                    min_voxels: min_voxels.unwrap_or(15).max(1),
                    max_bodies: max_bodies.unwrap_or(5).clamp(1, 20),
                    roi_min,
                    roi_max,
                    start_structure_id: start_st_id,
                    start_geobody_id: start_gb_id,
                    volume_label: entry.meta.name.clone(),
                };
                let found = seismic_structure_scan(&brick, &s, &params, mask_poly.as_ref());

                if replace_existing.unwrap_or(false) {
                    let kind_canon = canonical_kind_label(&structure_kind);
                    self.structures
                        .retain(|st| !st.kind.eq_ignore_ascii_case(&kind_canon));
                }

                let mut summary_items = Vec::with_capacity(found.len());
                let mut new_ids = Vec::with_capacity(found.len());
                for (gb, st) in found {
                    new_ids.push(st.id);
                    summary_items.push(json!({
                        "structure_id": st.id,
                        "name": st.name,
                        "kind": st.kind,
                        "geobody_name": gb.name,
                        "voxels": gb.voxel_count(),
                        "grv_m3": gb.gross_rock_volume_m3,
                        "snr": gb.snr,
                        "focus_grid": st.focus_grid,
                        "roi_min": st.roi_min,
                        "roi_max": st.roi_max,
                    }));
                    self.geobodies.push(gb);
                    self.structures.push(st);
                }
                self.undo.push(
                    format!("Seismic scan ({structure_kind}) on {}", entry.meta.name),
                    None,
                    before,
                );
                if !new_ids.is_empty() {
                    self.highlight.category_filter = None;
                    self.highlight.active_structure_ids = new_ids;
                    flags.highlight_changed = true;
                }
                flags.geobodies_changed = true;
                flags.structures_changed = true;
                flags.interp_changed = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "seismic_structure_scan",
                    format!(
                        "Scanned '{}' for '{}' ({mode}) -> {} structures",
                        entry.meta.name,
                        structure_kind,
                        summary_items.len()
                    ),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "volume": entry.meta.name,
                    "structure_kind": canonical_kind_label(&structure_kind),
                    "extracted_count": summary_items.len(),
                    "structures": summary_items,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::QuerySeismic {
                mode,
                volume_id,
                il_idx,
                xl_idx,
                z_min,
                z_max,
                axis,
                slice_idx,
                u_min,
                u_max,
                v_min,
                v_max,
                stride,
                horizon_name,
                well_name,
                curves,
            } => {
                let entry = match volume_id {
                    Some(id) => self
                        .volumes
                        .get(VolumeId(id))
                        .ok_or_else(|| format!("VolumeId({id}) not found"))?
                        .clone(),
                    None => self.volumes.active().clone(),
                };
                let s = entry.store.survey().clone();
                let stp = stride.unwrap_or(1).max(1);
                match mode.trim().to_ascii_lowercase().as_str() {
                    "trace" => {
                        let il = il_idx.unwrap_or(s.n_il() / 2).min(s.n_il().saturating_sub(1));
                        let xl = xl_idx.unwrap_or(s.n_xl() / 2).min(s.n_xl().saturating_sub(1));
                        let z0 = z_min.unwrap_or(0).min(s.n_z().saturating_sub(1));
                        let z1 = z_max.unwrap_or(s.n_z().saturating_sub(1)).min(s.n_z().saturating_sub(1)).max(z0);
                        let brick = entry.store.read_brick(TrcKeyZSampling {
                            il_start: il,
                            il_end: il + 1,
                            xl_start: xl,
                            xl_end: xl + 1,
                            z_start: z0,
                            z_end: z1 + 1,
                        });
                        let trc = brick.trace(0, 0);
                        let mut samples = Vec::new();
                        let mut min_v = f32::INFINITY;
                        let mut max_v = f32::NEG_INFINITY;
                        let mut ss = 0.0f64;
                        let mut n = 0usize;
                        for off in (0..trc.len()).step_by(stp).take(512) {
                            let v = trc[off];
                            let zi = z0 + off;
                            if v.is_finite() {
                                min_v = min_v.min(v);
                                max_v = max_v.max(v);
                                ss += (v as f64) * (v as f64);
                                n += 1;
                            }
                            samples.push(json!([zi, s.z.value_at(zi), v]));
                        }
                        json!({
                            "mode": "trace",
                            "volume": entry.meta.name,
                            "il_idx": il,
                            "xl_idx": xl,
                            "inline_num": s.inline.value_at(il),
                            "crossline_num": s.crossline.value_at(xl),
                            "z_unit": s.z_domain.unit_label(),
                            "min": min_v,
                            "max": max_v,
                            "rms": (ss / n.max(1) as f64).sqrt(),
                            "samples": samples,
                        })
                    }
                    "patch" => {
                        let ax = match axis.as_deref().unwrap_or("inline").to_ascii_lowercase().as_str() {
                            "crossline" | "xl" => SliceAxis::Crossline,
                            "zslice" | "z" | "map" => SliceAxis::ZSlice,
                            _ => SliceAxis::Inline,
                        };
                        let idx = match ax {
                            SliceAxis::Inline => slice_idx.unwrap_or(s.n_il() / 2).min(s.n_il().saturating_sub(1)),
                            SliceAxis::Crossline => slice_idx.unwrap_or(s.n_xl() / 2).min(s.n_xl().saturating_sub(1)),
                            SliceAxis::ZSlice => slice_idx.unwrap_or(s.n_z() / 2).min(s.n_z().saturating_sub(1)),
                        };
                        let sd = entry.store.read_slice(ax, idx);
                        let u0 = u_min.unwrap_or(0).min(sd.width.saturating_sub(1));
                        let u1 = u_max.unwrap_or(sd.width.saturating_sub(1)).min(sd.width.saturating_sub(1)).max(u0);
                        let v0 = v_min.unwrap_or(0).min(sd.height.saturating_sub(1));
                        let v1 = v_max.unwrap_or(sd.height.saturating_sub(1)).min(sd.height.saturating_sub(1)).max(v0);
                        let eff_stride = stp.max((((u1 - u0 + 1) * (v1 - v0 + 1)) as f32 / 1024.0).sqrt().ceil() as usize);
                        let mut rows = Vec::new();
                        let mut v_coords = Vec::new();
                        let u_coords: Vec<usize> = (u0..=u1).step_by(eff_stride).collect();
                        for v in (v0..=v1).step_by(eff_stride) {
                            v_coords.push(v);
                            let row: Vec<f32> = u_coords
                                .iter()
                                .map(|&u| sd.values.get(v * sd.width + u).copied().unwrap_or(0.0))
                                .collect();
                            rows.push(row);
                        }
                        json!({
                            "mode": "patch",
                            "volume": entry.meta.name,
                            "axis": ax.label(),
                            "slice_idx": idx,
                            "stride": eff_stride,
                            "u_coords": u_coords,
                            "v_coords": v_coords,
                            "values": rows,
                        })
                    }
                    "horizon_z" => {
                        let hn = horizon_name.as_deref().unwrap_or("");
                        let hor = if hn.is_empty() {
                            self.horizons.first()
                        } else {
                            self.horizons.iter().find(|h| h.name.eq_ignore_ascii_case(hn))
                        }
                        .ok_or_else(|| format!("Horizon '{hn}' not found"))?;
                        let il0 = u_min.unwrap_or(0).min(hor.n_il.saturating_sub(1));
                        let il1 = u_max.unwrap_or(hor.n_il.saturating_sub(1)).min(hor.n_il.saturating_sub(1)).max(il0);
                        let xl0 = v_min.unwrap_or(0).min(hor.n_xl.saturating_sub(1));
                        let xl1 = v_max.unwrap_or(hor.n_xl.saturating_sub(1)).min(hor.n_xl.saturating_sub(1)).max(xl0);
                        let eff_stride = stp.max((((il1 - il0 + 1) * (xl1 - xl0 + 1)) as f32 / 1024.0).sqrt().ceil() as usize);
                        let mut picks = Vec::new();
                        for il in (il0..=il1).step_by(eff_stride) {
                            for xl in (xl0..=xl1).step_by(eff_stride) {
                                if let Some(zf) = hor.get(il, xl) {
                                    let z_phys = s.z.start + zf * s.z.step;
                                    picks.push(json!([il, xl, zf, z_phys]));
                                }
                            }
                        }
                        json!({
                            "mode": "horizon_z",
                            "horizon_name": hor.name,
                            "z_unit": s.z_domain.unit_label(),
                            "stride": eff_stride,
                            "total_picks": hor.pick_count(),
                            "z_bounds_idx": hor.z_bounds(),
                            "samples": picks,
                        })
                    }
                    "well_curves" => {
                        let wn = well_name.as_deref().unwrap_or("");
                        let well = if wn.is_empty() {
                            self.wells.first()
                        } else {
                            self.wells.iter().find(|w| {
                                w.name.eq_ignore_ascii_case(wn)
                                    || w.name.to_ascii_lowercase().contains(&wn.to_ascii_lowercase())
                            })
                        }
                        .ok_or_else(|| format!("Well '{wn}' not found"))?;
                        let wanted: Vec<String> = curves.unwrap_or_default();
                        let mut out_curves = serde_json::Map::new();
                        for lg in &well.logs {
                            if !wanted.is_empty()
                                && !wanted.iter().any(|c| c.eq_ignore_ascii_case(&lg.name))
                            {
                                continue;
                            }
                            let mut pts = Vec::new();
                            let eff_s = stp.max((lg.values.len() / 256).max(1));
                            for i in (0..lg.values.len()).step_by(eff_s) {
                                let v = lg.values[i];
                                if v.is_finite() {
                                    let zv = well.z_values.get(i).copied().unwrap_or(i as f32);
                                    pts.push(json!([zv, v]));
                                }
                            }
                            out_curves.insert(
                                lg.name.clone(),
                                json!({ "unit": lg.unit, "samples": pts }),
                            );
                        }
                        json!({
                            "mode": "well_curves",
                            "well_name": well.name,
                            "markers": well.markers.iter().map(|m| json!({"name": m.name, "z_value": m.z_value})).collect::<Vec<_>>(),
                            "curves": out_curves,
                        })
                    }
                    other => {
                        return Err(format!(
                            "Unknown query_seismic mode '{other}'. Use: trace, patch, horizon_z, well_curves"
                        ));
                    }
                }
            }

            AgentCommand::UndoTurn { action, turn_id } => {
                let act = action.trim().to_ascii_lowercase();
                match act.as_str() {
                    "status" => json!({
                        "execution_mode": execution_mode,
                        "can_undo": self.undo.can_undo(),
                        "can_redo": self.undo.can_redo(),
                        "undo_depth": self.undo.undo_len(),
                        "redo_depth": self.undo.redo_len(),
                        "last_undo_label": self.undo.last_undo_label(),
                    }),
                    "redo" => {
                        let cur = self.snapshot();
                        let (lbl, restored) = self
                            .undo
                            .redo(cur)
                            .ok_or_else(|| "Nothing to redo".to_string())?;
                        self.restore_snapshot(restored);
                        flags.interp_changed = true;
                        flags.geobodies_changed = true;
                        flags.structures_changed = true;
                        flags.hypotheses_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(actor, "undo_turn", format!("Redid: {lbl}"), ms);
                        json!({
                            "execution_mode": execution_mode,
                            "action": "redo",
                            "label": lbl,
                            "undo_depth": self.undo.undo_len(),
                            "redo_depth": self.undo.redo_len(),
                        })
                    }
                    _ => {
                        let cur = self.snapshot();
                        let undone = if let Some(tid) = turn_id {
                            self.undo.undo_turn(tid, cur)
                        } else {
                            self.undo.undo(cur)
                        };
                        let (lbl, restored) =
                            undone.ok_or_else(|| "Nothing to undo".to_string())?;
                        self.restore_snapshot(restored);
                        flags.interp_changed = true;
                        flags.geobodies_changed = true;
                        flags.structures_changed = true;
                        flags.hypotheses_changed = true;
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.record_provenance(actor, "undo_turn", format!("Undid: {lbl}"), ms);
                        json!({
                            "execution_mode": execution_mode,
                            "action": "undo",
                            "label": lbl,
                            "undo_depth": self.undo.undo_len(),
                            "redo_depth": self.undo.redo_len(),
                        })
                    }
                }
            }

            AgentCommand::ExtractFaults {
                volume_id,
                threshold,
                low_is_fault,
                sigma,
                min_voxels,
                min_z_span,
                max_faults,
            } => {
                // Pick explicit volume_id, or StructureCoherence if available, else compute GST coherence on the fly!
                let coh_entry = if let Some(vid) = volume_id {
                    self.volumes.get(VolumeId(vid)).cloned()
                } else {
                    self.volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::StructureCoherence)
                        .cloned()
                };
                let (brick, vol_label, default_low) = if let Some(e) = coh_entry {
                    let s = e.store.survey().clone();
                    let is_low = matches!(
                        e.meta.role,
                        VolumeRole::StructureCoherence | VolumeRole::SeismicRaw
                    );
                    (e.store.read_brick(TrcKeyZSampling::full(&s)), e.meta.name.clone(), is_low)
                } else {
                    let raw = self.volumes.primary_raw().store.clone();
                    let s = raw.survey().clone();
                    let rb = raw.read_brick(TrcKeyZSampling::full(&s));
                    let dip = compute_structure_tensor_dip(&rb, &DipConfig::default());
                    let coh_brick = dip.coherence.clone();
                    self.volumes.upsert(
                        "Structure Coherence (GST)",
                        VolumeRole::StructureCoherence,
                        "RAM GST",
                        "Auto for Fault Extraction",
                        Arc::new(InMemoryVolume::new(s, dip.coherence)),
                    );
                    flags.volumes_changed = true;
                    (coh_brick, "Structure Coherence (GST)".to_string(), true)
                };

                let survey = self.volumes.primary_raw().store.survey().clone();
                let before = self.snapshot();
                let start_st_id = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                let extracted = extract_fault_surfaces(
                    &brick,
                    &survey,
                    &FaultExtractParams {
                        threshold,
                        low_is_fault: low_is_fault.unwrap_or(default_low),
                        sigma: sigma.unwrap_or(1.35),
                        min_voxels: min_voxels.unwrap_or(40),
                        min_z_span: min_z_span.unwrap_or(5),
                        max_faults: max_faults.unwrap_or(6),
                        start_structure_id: start_st_id,
                        volume_label: vol_label.clone(),
                    },
                );
                let mut created = Vec::new();
                for (fault, st) in extracted {
                    created.push(json!({
                        "structure_id": st.id,
                        "name": st.name,
                        "sticks": fault.sticks.len(),
                        "focus_grid": st.focus_grid,
                        "summary": st.summary,
                    }));
                    self.faults.push(fault);
                    self.structures.push(st);
                }
                if !created.is_empty() {
                    self.undo.push(
                        format!("Extract {} 3D fault surfaces", created.len()),
                        None,
                        before,
                    );
                    flags.interp_changed = true;
                    flags.structures_changed = true;
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "extract_faults",
                    format!("Extracted {} 3D fault surfaces from '{vol_label}'", created.len()),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "volume": vol_label,
                    "faults_extracted": created.len(),
                    "structures": created,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::FindClosures {
                horizon_name,
                min_relief_samples,
                min_cells,
                max_closures,
            } => {
                let survey = self.volumes.primary_raw().store.survey().clone();
                let targets: Vec<Horizon3D> = if let Some(ref hn) = horizon_name {
                    self.horizons
                        .iter()
                        .filter(|h| h.name.eq_ignore_ascii_case(hn))
                        .cloned()
                        .collect()
                } else {
                    self.horizons
                        .iter()
                        .filter(|h| h.visible && h.pick_count() >= 25)
                        .cloned()
                        .collect()
                };
                if targets.is_empty() {
                    return Err("No eligible interpreted horizon found for closure analysis".into());
                }
                let before = self.snapshot();
                let mut created = Vec::new();
                for hor in &targets {
                    let next_id = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                    let found = seis_interp::detect_horizon_closures_with_faults(
                        hor,
                        self.faults,
                        &survey,
                        min_relief_samples.unwrap_or(1.2),
                        min_cells.unwrap_or(10),
                        max_closures.unwrap_or(4),
                        next_id,
                    );
                    for (poly, st) in found {
                        created.push(json!({
                            "structure_id": st.id,
                            "name": st.name,
                            "horizon": hor.name,
                            "focus_grid": st.focus_grid,
                            "summary": st.summary,
                        }));
                        self.polygons.push(poly);
                        self.structures.push(st);
                    }
                }
                if !created.is_empty() {
                    self.undo.push(
                        format!("Detect {} horizon closures", created.len()),
                        None,
                        before,
                    );
                    flags.interp_changed = true;
                    flags.structures_changed = true;
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "find_closures",
                    format!("Detected {} structural closures across {} horizon(s)", created.len(), targets.len()),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "closures_found": created.len(),
                    "structures": created,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::DetectSaltAndDhi {
                mode,
                sigma,
                min_voxels,
                max_bodies,
            } => {
                let raw_store = self.volumes.primary_raw().store.clone();
                let survey = raw_store.survey().clone();
                let ctx_dummy = seis_ops::ExecContext::default();
                let recon = seis_runtime::read_recon_volume(
                    raw_store.as_ref(),
                    &survey,
                    4_200_000,
                    &ctx_dummy,
                )
                .map_err(|e| e.to_string())?;
                let strides = recon.strides;
                let reuse_full = strides == [1, 1, 1];
                let coh_brick = if reuse_full {
                    self.volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::StructureCoherence)
                        .map(|e| e.store.read_brick(TrcKeyZSampling::full(&survey)))
                } else {
                    None
                };
                let dip_brick = if reuse_full {
                    self.volumes
                        .entries()
                        .iter()
                        .find(|e| e.meta.role == VolumeRole::DipMagnitude)
                        .map(|e| e.store.read_brick(TrcKeyZSampling::full(&survey)))
                } else {
                    None
                };
                let lift_pair = |gb: &mut seis_interp::Geobody3D, st: &mut seis_interp::GeologicalStructure| {
                    if reuse_full {
                        return;
                    }
                    let lim = [
                        survey.n_il().saturating_sub(1),
                        survey.n_xl().saturating_sub(1),
                        survey.n_z().saturating_sub(1),
                    ];
                    for k in 0..3 {
                        gb.bbox_min[k] = (gb.bbox_min[k] * strides[k]).min(lim[k]);
                        gb.bbox_max[k] =
                            (gb.bbox_max[k] * strides[k] + strides[k].saturating_sub(1)).min(lim[k]);
                        gb.centroid_grid[k] =
                            (gb.centroid_grid[k] * strides[k] as f32).min(lim[k] as f32);
                        st.roi_min[k] = (st.roi_min[k] * strides[k]).min(lim[k]);
                        st.roi_max[k] =
                            (st.roi_max[k] * strides[k] + strides[k].saturating_sub(1)).min(lim[k]);
                        st.focus_grid[k] = (st.focus_grid[k] * strides[k]).min(lim[k]);
                    }
                    gb.voxels
                        .lift_strided(strides, [lim[0] as u32, lim[1] as u32, lim[2] as u32]);
                };

                let before = self.snapshot();
                let m = mode.trim().to_ascii_lowercase();
                let want_salt = m == "salt" || m == "both" || m == "all";
                let want_gas = m == "gas" || m == "dhi" || m == "both" || m == "all";
                let mut created = Vec::new();

                if want_salt {
                    let gb_start = self.geobodies.len();
                    let st_start = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                    let salts = detect_salt_diapirs(
                        &recon.brick,
                        coh_brick.as_ref(),
                        dip_brick.as_ref(),
                        &recon.survey,
                        min_voxels.unwrap_or(40),
                        max_bodies.unwrap_or(3),
                        gb_start,
                        st_start,
                    );
                    for (mut gb, mut st) in salts {
                        lift_pair(&mut gb, &mut st);
                        created.push(json!({
                            "structure_id": st.id,
                            "name": st.name,
                            "kind": st.kind,
                            "confidence": st.confidence,
                            "focus_grid": st.focus_grid,
                            "summary": st.summary,
                        }));
                        self.geobodies.push(gb);
                        self.structures.push(st);
                    }
                }
                if want_gas {
                    let gb_start = self.geobodies.len();
                    let st_start = self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1;
                    let gas = detect_gas_dhi_anomalies(
                        &recon.brick,
                        None,
                        None,
                        &recon.survey,
                        sigma.unwrap_or(2.2),
                        min_voxels.unwrap_or(18),
                        max_bodies.unwrap_or(4),
                        gb_start,
                        st_start,
                    );
                    for (mut gb, mut st) in gas {
                        lift_pair(&mut gb, &mut st);
                        created.push(json!({
                            "structure_id": st.id,
                            "name": st.name,
                            "kind": st.kind,
                            "confidence": st.confidence,
                            "focus_grid": st.focus_grid,
                            "summary": st.summary,
                        }));
                        self.geobodies.push(gb);
                        self.structures.push(st);
                    }
                }

                if !created.is_empty() {
                    self.undo.push(
                        format!("Detect {} salt/DHI structures", created.len()),
                        None,
                        before,
                    );
                    flags.geobodies_changed = true;
                    flags.interp_changed = true;
                    flags.structures_changed = true;
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "detect_salt_and_dhi",
                    format!("Detected {} salt/DHI structure(s) (mode={m})", created.len()),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "mode": m,
                    "detected_count": created.len(),
                    "structures": created,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::DetectChannels {
                sigma_threshold,
                min_voxels,
                max_channels,
                min_aspect_ratio,
                persist_attributes,
            } => {
                let catalog = self.catalog;
                let mut params_json = serde_json::Map::new();
                if let Some(v) = sigma_threshold {
                    params_json.insert("sigma_threshold".into(), json!(v));
                }
                if let Some(v) = min_voxels {
                    params_json.insert("min_voxels".into(), json!(v));
                }
                if let Some(v) = max_channels {
                    params_json.insert("max_channels".into(), json!(v));
                }
                if let Some(v) = min_aspect_ratio {
                    params_json.insert("min_aspect_ratio".into(), json!(v));
                }
                if let Some(v) = persist_attributes {
                    params_json.insert("persist_attributes".into(), json!(v));
                }
                let params_val = serde_json::Value::Object(params_json);
                let req = build_operator_request_from_json(
                    &catalog,
                    "seis.detect.extract_channels",
                    None,
                    Some(&params_val),
                    None,
                    false,
                    None,
                )?;
                let op = catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                op.validate(&req, &ws).map_err(|e| e.to_string())?;
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;

                let before = self.snapshot();
                for out in delta.upsert_volumes.drain(..) {
                    self.volumes.upsert(
                        out.name,
                        out.role,
                        out.storage_label,
                        out.provenance,
                        out.store,
                    );
                    flags.volumes_changed = true;
                }
                for poly in delta.upsert_polygons.drain(..) {
                    if let Some(slot) = self
                        .polygons
                        .iter_mut()
                        .find(|p| p.name.eq_ignore_ascii_case(&poly.name))
                    {
                        *slot = poly;
                    } else {
                        self.polygons.push(poly);
                    }
                    flags.interp_changed = true;
                }
                for gb in delta.upsert_geobodies.drain(..) {
                    if let Some(slot) = self
                        .geobodies
                        .iter_mut()
                        .find(|g| g.name.eq_ignore_ascii_case(&gb.name))
                    {
                        *slot = gb;
                    } else {
                        self.geobodies.push(gb);
                    }
                    flags.geobodies_changed = true;
                }
                for st in delta.upsert_structures.drain(..) {
                    if let Some(slot) = self
                        .structures
                        .iter_mut()
                        .find(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name))
                    {
                        *slot = st;
                    } else {
                        self.structures.push(st);
                    }
                    flags.structures_changed = true;
                }
                self.undo.push("Extract 3D Channels", None, before);
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "detect_channels",
                    delta.provenance_summary.clone(),
                    ms,
                );
                delta.report_json
            }

            AgentCommand::InterpretFullSurvey {
                include_attributes,
                include_surfaces,
                include_faults,
                include_channels,
                include_salt_dhi,
                include_closures,
                max_faults,
                max_horizons,
                max_channels,
                max_bodies,
                max_closures,
            } => {
                // Delegate directly to the unified, out-of-core-safe, oracle-gated
                // `seis.detect.full_survey_pipeline` operator so MCP, Native Agent, ACP, and
                // Desktop UI share one consistent geological interpretation engine.
                let catalog = self.catalog;
                let mut params_json = serde_json::Map::new();
                if let Some(v) = include_attributes {
                    params_json.insert("include_attributes".into(), json!(v));
                }
                if let Some(v) = include_surfaces {
                    params_json.insert("include_surfaces".into(), json!(v));
                }
                if let Some(v) = include_faults {
                    params_json.insert("include_faults".into(), json!(v));
                }
                if let Some(v) = include_channels {
                    params_json.insert("include_channels".into(), json!(v));
                }
                if let Some(v) = include_salt_dhi {
                    params_json.insert("include_salt_dhi".into(), json!(v));
                }
                if let Some(v) = include_closures {
                    params_json.insert("include_closures".into(), json!(v));
                }
                if let Some(mf) = max_faults {
                    params_json.insert("max_faults".into(), json!(mf));
                }
                if let Some(mh) = max_horizons {
                    params_json.insert("max_horizons".into(), json!(mh));
                }
                if let Some(mch) = max_channels {
                    params_json.insert("max_channels".into(), json!(mch));
                }
                if let Some(mb) = max_bodies {
                    params_json.insert("max_salts".into(), json!(mb));
                    params_json.insert("max_gas".into(), json!(mb));
                }
                if let Some(mc) = max_closures {
                    params_json.insert("max_closures".into(), json!(mc));
                }
                let params_val = serde_json::Value::Object(params_json);
                let req = build_operator_request_from_json(
                    &catalog,
                    "seis.detect.full_survey_pipeline",
                    None,
                    Some(&params_val),
                    None,
                    false,
                    None,
                )?;
                let op = catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                op.validate(&req, &ws).map_err(|e| e.to_string())?;
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;

                let before = self.snapshot();
                for out in delta.upsert_volumes.drain(..) {
                    self.volumes.upsert(
                        out.name,
                        out.role,
                        out.storage_label,
                        out.provenance,
                        out.store,
                    );
                    flags.volumes_changed = true;
                }
                for hor in delta.upsert_horizons.drain(..) {
                    if let Some(slot) = self
                        .horizons
                        .iter_mut()
                        .find(|h| h.name.eq_ignore_ascii_case(&hor.name))
                    {
                        *slot = hor;
                    } else {
                        self.horizons.push(hor);
                    }
                    flags.interp_changed = true;
                }
                for flt in delta.upsert_faults.drain(..) {
                    if let Some(slot) = self
                        .faults
                        .iter_mut()
                        .find(|f| f.name.eq_ignore_ascii_case(&flt.name))
                    {
                        *slot = flt;
                    } else {
                        self.faults.push(flt);
                    }
                    flags.interp_changed = true;
                }
                for poly in delta.upsert_polygons.drain(..) {
                    if let Some(slot) = self
                        .polygons
                        .iter_mut()
                        .find(|p| p.name.eq_ignore_ascii_case(&poly.name))
                    {
                        *slot = poly;
                    } else {
                        self.polygons.push(poly);
                    }
                    flags.interp_changed = true;
                }
                for gb in delta.upsert_geobodies.drain(..) {
                    if let Some(slot) = self
                        .geobodies
                        .iter_mut()
                        .find(|g| g.name.eq_ignore_ascii_case(&gb.name))
                    {
                        *slot = gb;
                    } else {
                        self.geobodies.push(gb);
                    }
                    flags.geobodies_changed = true;
                }
                for st in delta.upsert_structures.drain(..) {
                    if let Some(slot) = self
                        .structures
                        .iter_mut()
                        .find(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name))
                    {
                        *slot = st;
                    } else {
                        self.structures.push(st);
                    }
                    flags.structures_changed = true;
                }
                if let Some(mut synth) = delta.update_synthesis.take() {
                    synth.updated_by = actor.to_string();
                    *self.synthesis = synth;
                    flags.structures_changed = true;
                }

                self.undo
                    .push("Interpret Full Survey (Oracle-Gated Pipeline)", None, before);
                flags.interp_changed = true;
                flags.structures_changed = true;

                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "interpret_full_survey",
                    delta.provenance_summary.clone(),
                    ms,
                );
                let mut out_json = delta.report_json;
                if let Some(obj) = out_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    obj.insert("total_structures".into(), json!(self.structures.len()));
                    obj.insert("synthesis".into(), json!(self.synthesis));
                }
                out_json
            }

            AgentCommand::GridHorizon {
                horizon_name,
                algorithm,
                scope,
                max_hole_size,
                max_search_radius,
                tension,
                idw_power,
                respect_faults,
                max_fault_tear,
                polygon_name,
                despike_before,
                smooth_passes,
                follow_seismic_trend,
                snap_to_seismic,
                min_reflector_corr,
                event,
                create_copy,
            } => {
                let idx = self
                    .horizons
                    .iter()
                    .position(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?;
                let poly_mask = if let Some(ref pn) = polygon_name {
                    Some(
                        self.polygons
                            .iter()
                            .find(|p| p.name.eq_ignore_ascii_case(pn))
                            .ok_or_else(|| format!("Polygon '{pn}' not found"))?
                            .clone(),
                    )
                } else {
                    None
                };
                let parsed_scope = match scope.as_deref() {
                    Some(s) => GridScope::parse(s),
                    None if poly_mask.is_some() => GridScope::InsidePolygon,
                    None => GridScope::OnlyHoles,
                };
                let snap_event = match event.as_deref().unwrap_or("peak").to_ascii_lowercase().as_str() {
                    "trough" => TrackEvent::Trough,
                    "zero_pos" | "zero_crossing_pos_neg" => TrackEvent::ZeroCrossingPosNeg,
                    "zero_neg" | "zero_crossing_neg_pos" => TrackEvent::ZeroCrossingNegPos,
                    _ => TrackEvent::Peak,
                };
                let algo = algorithm
                    .as_deref()
                    .map(GridAlgorithm::parse)
                    .unwrap_or(GridAlgorithm::DipGuidedTrend);
                let cfg = HorizonGridConfig {
                    algorithm: algo,
                    scope: parsed_scope,
                    max_hole_size: max_hole_size.or(Some(2500)),
                    max_search_radius: max_search_radius.unwrap_or(48.0),
                    tension: tension.unwrap_or(0.25),
                    idw_power: idw_power.unwrap_or(2.0),
                    respect_faults: respect_faults.unwrap_or(true),
                    max_fault_tear: max_fault_tear.unwrap_or(5.5),
                    despike_before: despike_before.unwrap_or(true),
                    smooth_passes: smooth_passes.unwrap_or(0),
                    follow_seismic_trend: follow_seismic_trend
                        .unwrap_or(true)
                        || algo == GridAlgorithm::DipGuidedTrend,
                    snap_to_seismic: snap_to_seismic
                        .unwrap_or(algo == GridAlgorithm::DipGuidedTrend),
                    snap_event,
                    min_reflector_corr: min_reflector_corr.unwrap_or(0.58),
                };
                let raw = self.volumes.primary_raw().clone();
                let survey = raw.store.survey().clone();
                let full_ok = survey.n_il() * survey.n_xl() * survey.n_z() <= 24_000_000;
                let need_brick = (cfg.snap_to_seismic || cfg.follow_seismic_trend || full_ok) && full_ok;
                let brick_opt = need_brick.then(|| raw.store.read_brick(TrcKeyZSampling::full(&survey)));
                let dip_il_opt = (cfg.follow_seismic_trend && full_ok)
                    .then(|| self.volumes.get_by_role(VolumeRole::DipInline).map(|v| v.store.read_brick(TrcKeyZSampling::full(&survey))))
                    .flatten();
                let dip_xl_opt = (cfg.follow_seismic_trend && full_ok)
                    .then(|| self.volumes.get_by_role(VolumeRole::DipCrossline).map(|v| v.store.read_brick(TrcKeyZSampling::full(&survey))))
                    .flatten();
                let coh_opt = ((cfg.follow_seismic_trend || cfg.snap_to_seismic) && full_ok)
                    .then(|| self.volumes.get_by_role(VolumeRole::StructureCoherence).map(|v| v.store.read_brick(TrcKeyZSampling::full(&survey))))
                    .flatten();
                let trend_in = SeismicTrendInputs {
                    seismic: brick_opt.as_ref(),
                    dip_il: dip_il_opt.as_ref(),
                    dip_xl: dip_xl_opt.as_ref(),
                    coherence: coh_opt.as_ref(),
                };
                let before = self.snapshot();
                let mut target_h = self.horizons[idx].clone();
                let copy = create_copy.unwrap_or(false);
                if copy {
                    target_h.name = format!("{} (Gridded)", target_h.name);
                }
                let report = grid_horizon_seismic_guided(
                    &mut target_h,
                    &survey,
                    self.faults,
                    poly_mask.as_ref(),
                    trend_in,
                    &cfg,
                    None,
                    None,
                )?;
                let oracle = brick_opt
                    .as_ref()
                    .map(|b| verify_horizon_oracle(&target_h, b, &survey, self.wells, self.horizons));
                if copy {
                    self.horizons.push(target_h);
                } else {
                    self.horizons[idx] = target_h;
                }
                self.undo.push(
                    format!("Grid horizon '{}' ({})", report.horizon_name, report.algorithm),
                    None,
                    before,
                );
                flags.interp_changed = true;
                self.record_provenance(
                    actor,
                    "grid_horizon",
                    format!(
                        "Gridded '{}' ({}, {}, +{} cells -> {:.1}% cov, {} fault barriers)",
                        report.horizon_name,
                        report.algorithm,
                        report.scope,
                        report.cells_filled,
                        report.coverage_after_pct,
                        report.active_fault_barriers
                    ),
                    report.elapsed_ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "created_copy": copy,
                    "report": report,
                    "oracle": oracle,
                })
            }

            AgentCommand::ComputeFaultHorizonCutoffs {
                horizon_name,
                fault_name,
                save_heave_polygons,
            } => {
                let h = self
                    .horizons
                    .iter()
                    .find(|h| h.name.eq_ignore_ascii_case(&horizon_name))
                    .ok_or_else(|| format!("Horizon '{horizon_name}' not found"))?
                    .clone();
                let survey = self.volumes.primary_raw().store.survey().clone();
                let target_faults: Vec<FaultSurface> = if let Some(ref fname) = fault_name {
                    let f = self
                        .faults
                        .iter()
                        .find(|f| f.name.eq_ignore_ascii_case(fname))
                        .ok_or_else(|| format!("Fault '{fname}' not found"))?
                        .clone();
                    vec![f]
                } else {
                    self.faults.iter().filter(|f| f.visible).cloned().collect()
                };
                let mut cutoffs = Vec::new();
                let mut saved_polygons = Vec::new();
                let save_polys = save_heave_polygons.unwrap_or(false);
                let before = save_polys.then(|| self.snapshot());

                for flt in &target_faults {
                    if let Some(c) = intersect_fault_with_horizon(flt, &h, &survey) {
                        if save_polys && let Some(poly) = c.to_polygon_3d(flt.color) {
                            let pname = poly.name.clone();
                            if let Some(slot) = self
                                .polygons
                                .iter_mut()
                                .find(|p| p.name.eq_ignore_ascii_case(&pname))
                            {
                                *slot = poly;
                            } else {
                                self.polygons.push(poly);
                            }
                            saved_polygons.push(pname);
                        }
                        cutoffs.push(c);
                    }
                }
                if !saved_polygons.is_empty() {
                    if let Some(snap) = before {
                        self.undo.push(
                            format!("Save {} fault heave polygon(s) on '{}'", saved_polygons.len(), h.name),
                            None,
                            snap,
                        );
                    }
                    flags.interp_changed = true;
                }
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "fault_horizon_cutoffs",
                    format!(
                        "Computed {} fault-horizon cutoff(s) on '{}'",
                        cutoffs.len(),
                        h.name
                    ),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "horizon_name": h.name,
                    "cutoff_count": cutoffs.len(),
                    "saved_polygons": saved_polygons,
                    "cutoffs": cutoffs,
                    "elapsed_ms": ms,
                })
            }

            AgentCommand::ExportReport { output_dir, title } => {
                let dir = output_dir
                    .filter(|s| !s.trim().is_empty())
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| std::env::temp_dir().join("seistect_geological_report"));
                let raw_entry = self.volumes.primary_raw().clone();
                let survey = raw_entry.store.survey().clone();
                let vol_metas: Vec<seis_io::VolumeMeta> =
                    self.volumes.entries().iter().map(|e| e.meta.clone()).collect();

                // Automatically render 3 annotated section/slice probes so headless reports
                // include crisp seismic figures with faults, horizons, terminations & bodies!
                let mut auto_images = Vec::new();
                let focus = self
                    .structures
                    .first()
                    .map(|st| st.focus_grid)
                    .unwrap_or([survey.n_il() / 2, survey.n_xl() / 2, survey.n_z() / 2]);
                let probe_specs = [
                    (
                        SliceAxis::Inline,
                        focus[0].min(survey.n_il().saturating_sub(1)),
                        "probe_inline.png",
                        format!(
                            "Inline {} Annotated Section",
                            survey.inline.value_at(focus[0].min(survey.n_il().saturating_sub(1)))
                        ),
                    ),
                    (
                        SliceAxis::Crossline,
                        focus[1].min(survey.n_xl().saturating_sub(1)),
                        "probe_crossline.png",
                        format!(
                            "Crossline {} Annotated Section",
                            survey.crossline.value_at(focus[1].min(survey.n_xl().saturating_sub(1)))
                        ),
                    ),
                    (
                        SliceAxis::ZSlice,
                        focus[2].min(survey.n_z().saturating_sub(1)),
                        "probe_zslice.png",
                        format!(
                            "Z-Slice {:.0} {} Map",
                            survey.z.value_at(focus[2].min(survey.n_z().saturating_sub(1))),
                            survey.z_domain.unit_label()
                        ),
                    ),
                ];
                for (ax, idx, fname, caption_title) in probe_specs {
                    let tmp_png = dir.join("assets").join(fname);
                    if let Ok(meta) = render_section_probe_annotated_png(
                        raw_entry.store.as_ref(),
                        ax,
                        idx,
                        self.horizons,
                        self.faults,
                        self.geobodies,
                        self.polygons,
                        self.wells,
                        raw_entry.meta.role.default_colormap(),
                        raw_entry.meta.role.is_symmetric(),
                        None,
                        &tmp_png,
                    ) && let Ok(bytes) = std::fs::read(&tmp_png)
                    {
                        auto_images.push(crate::report::ReportImage {
                            title: caption_title,
                            caption: meta.summary,
                            filename: fname.into(),
                            png_bytes: bytes,
                        });
                    }
                }

                let out = crate::report::generate_geological_report(
                    &dir,
                    &crate::report::GeologicalReportInput {
                        title: title.unwrap_or_default(),
                        project_name: &survey.name,
                        survey: &survey,
                        volumes: &vol_metas,
                        horizons: self.horizons,
                        faults: self.faults,
                        geobodies: self.geobodies,
                        polygons: self.polygons,
                        wells: self.wells,
                        structures: self.structures,
                        synthesis: self.synthesis,
                        images: auto_images,
                    },
                )?;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.record_provenance(
                    actor,
                    "export_report",
                    format!("Exported geological report -> {}", out.html_path.display()),
                    ms,
                );
                json!({
                    "execution_mode": execution_mode,
                    "output_dir": out.output_dir.display().to_string(),
                    "markdown_path": out.markdown_path.display().to_string(),
                    "html_path": out.html_path.display().to_string(),
                    "image_count": out.image_paths.len(),
                })
            }

            AgentCommand::ListOperators { category, backend } => {
                let catalog = self.catalog;
                let cat_f = category.as_deref().and_then(parse_op_category);
                let bk_f = backend.as_deref().and_then(parse_backend_kind);
                let items: Vec<serde_json::Value> = catalog
                    .catalog(cat_f, bk_f)
                    .into_iter()
                    .map(catalog_entry_to_json)
                    .collect();
                json!({
                    "execution_mode": execution_mode,
                    "count": items.len(),
                    "operators": items,
                })
            }

            AgentCommand::RunOperator {
                operator_id,
                inputs,
                params,
                output_name,
                activate,
                backend_policy,
            } => {
                let catalog = self.catalog;
                let req = build_operator_request_from_json(
                    catalog,
                    &operator_id,
                    inputs.as_ref(),
                    params.as_ref(),
                    output_name,
                    activate,
                    backend_policy.as_deref(),
                )?;
                let op = catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                op.validate(&req, &ws).map_err(|e| e.to_string())?;
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;

                let vol_ids = self.commit_delta_in_view(&mut delta, activate, &mut flags);
                self.record_provenance(
                    actor,
                    "run_operator",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    if !vol_ids.is_empty() {
                        obj.insert("volume_ids".into(), json!(vol_ids));
                    }
                }
                delta.report_json
            }

            AgentCommand::MojoCompileAndRun {
                source,
                scaffold,
                action,
                volume_id,
                horizon_name,
                params,
                output_name,
                activate,
                preview_axis,
                preview_index,
                preview_output_path,
                save_to_project,
                skip_sandbox,
            } => {
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let kernels_dir = match &self.output_storage {
                    seis_ops::OutputStorage::BrickedDir { dir, .. } => {
                        dir.parent().map(|p| p.join("kernels")).unwrap_or_else(|| dir.join("kernels"))
                    }
                    seis_ops::OutputStorage::InMemory => {
                        std::env::temp_dir().join("seistect_agent_kernels")
                    }
                };
                let mut delta = execute_mojo_compile_verify_and_run(
                    self.catalog,
                    &ws,
                    &ctx,
                    &source,
                    scaffold.as_ref(),
                    &action,
                    volume_id,
                    horizon_name.as_deref(),
                    params.as_ref(),
                    output_name.as_deref(),
                    activate,
                    preview_axis.as_deref(),
                    preview_index,
                    preview_output_path.as_deref(),
                    save_to_project,
                    skip_sandbox,
                    &kernels_dir,
                )?;
                let vol_ids = self.commit_delta_in_view(&mut delta, activate, &mut flags);
                // Persist compiled Mojo kernel into project kernel library for reload & playbook export
                if let Some(op_id_str) = delta
                    .report_json
                    .get("operator_id")
                    .and_then(|v| v.as_str())
                {
                    let label = scaffold
                        .as_ref()
                        .map(|s| {
                            if s.name.trim().is_empty() {
                                op_id_str.to_string()
                            } else {
                                s.name.clone()
                            }
                        })
                        .unwrap_or_else(|| op_id_str.to_string());
                    let category = "Attribute".to_string();
                    let execution_kind = scaffold
                        .as_ref()
                        .map(|s| s.execution_kind.clone())
                        .unwrap_or_else(|| "stencil3d".to_string());
                    let source_file = delta
                        .report_json
                        .get("source_path")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned);
                    let so_file = delta
                        .report_json
                        .get("so_path")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned);
                    let mvox = delta
                        .report_json
                        .get("verify_report")
                        .and_then(|v| v.get("operators"))
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.first())
                        .and_then(|o| o.get("mvox_per_sec"))
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32);
                    let entry = crate::scenarios::SavedMojoKernel {
                        operator_id: op_id_str.to_string(),
                        label,
                        category,
                        execution_kind,
                        mojo_source: source.clone(),
                        scaffold: scaffold.clone(),
                        source_file,
                        so_file,
                        verified_mvox_s: mvox,
                        created_unix_ms: SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0),
                    };
                    if let Some(pos) = self
                        .saved_mojo_kernels
                        .iter()
                        .position(|k| k.operator_id.eq_ignore_ascii_case(op_id_str))
                    {
                        self.saved_mojo_kernels[pos] = entry;
                    } else {
                        self.saved_mojo_kernels.push(entry);
                    }
                    if save_to_project {
                        let _ = crate::scenarios::save_project_mojo_kernels(
                            &kernels_dir,
                            self.saved_mojo_kernels,
                        );
                    }
                }
                self.record_provenance(
                    actor,
                    "mojo_compile_and_run",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    if !vol_ids.is_empty() {
                        obj.insert("volume_ids".into(), json!(vol_ids));
                    }
                }
                delta.report_json
            }

            AgentCommand::RunOperatorDag {
                name,
                nodes,
                output_node,
                volume_bindings,
                output_name,
                activate,
                backend_policy,
                preview_only,
                preview_axis,
                preview_index,
                preview_output_path,
            } => {
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = execute_operator_dag_command(
                    self.catalog,
                    &ws,
                    &ctx,
                    &name,
                    &nodes,
                    output_node,
                    volume_bindings.as_ref(),
                    output_name.as_deref(),
                    activate,
                    backend_policy.as_deref(),
                    preview_only,
                    preview_axis.as_deref(),
                    preview_index,
                    preview_output_path.as_deref(),
                )?;
                let vol_ids = self.commit_delta_in_view(&mut delta, activate, &mut flags);
                self.record_provenance(
                    actor,
                    "run_operator_dag",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    if !vol_ids.is_empty() {
                        obj.insert("volume_ids".into(), json!(vol_ids));
                    }
                }
                delta.report_json
            }

            AgentCommand::ExtractFromVolume {
                volume_id,
                mode,
                threshold,
                min_voxels,
                max_bodies,
                classification,
                name_prefix,
                create_polygons,
                create_hypothesis,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("mode", seis_ops::ParamValue::String(mode));
                pmap.insert("threshold", seis_ops::ParamValue::Float(threshold));
                pmap.insert("min_voxels", seis_ops::ParamValue::Int(min_voxels as i64));
                pmap.insert("max_bodies", seis_ops::ParamValue::Int(max_bodies as i64));
                pmap.insert("classification", seis_ops::ParamValue::String(classification));
                pmap.insert("create_polygons", seis_ops::ParamValue::Bool(create_polygons));
                pmap.insert("create_hypothesis", seis_ops::ParamValue::Bool(create_hypothesis));
                if let Some(pref) = name_prefix {
                    pmap.insert("name_prefix", seis_ops::ParamValue::String(pref));
                }
                let mut req = seis_runtime::OperatorRequest::new("seis.interp.extract_from_volume")
                    .with_params(pmap);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let op = self
                    .catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone())
                .with_point_sets(self.point_sets.clone());
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                let vol_ids = self.commit_delta_in_view(&mut delta, false, &mut flags);
                self.record_provenance(
                    actor,
                    "extract_from_volume",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    if !vol_ids.is_empty() {
                        obj.insert("volume_ids".into(), json!(vol_ids));
                    }
                }
                delta.report_json
            }

            AgentCommand::DataHealthScan {
                volume_id,
                auto_condition,
                activate,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("auto_condition", seis_ops::ParamValue::Bool(auto_condition));
                pmap.insert("activate", seis_ops::ParamValue::Bool(activate));
                let mut req = seis_runtime::OperatorRequest::new("seis.qc.data_health_scan")
                    .with_params(pmap)
                    .activate(activate);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let op = self
                    .catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                );
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                let vol_ids = self.commit_delta_in_view(&mut delta, activate, &mut flags);
                self.record_provenance(
                    actor,
                    "data_health_scan",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                    if !vol_ids.is_empty() {
                        obj.insert("volume_ids".into(), json!(vol_ids));
                    }
                }
                delta.report_json
            }

            AgentCommand::RetrackHorizonRoi {
                horizon_name,
                volume_id,
                il_min,
                il_max,
                xl_min,
                xl_max,
                polygon_name,
                seed,
                event,
                min_correlation,
                max_dip_samples,
                respect_faults,
                feather_border,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("horizon_name", seis_ops::ParamValue::String(horizon_name.clone()));
                pmap.insert("il_min", seis_ops::ParamValue::Int(il_min as i64));
                pmap.insert("il_max", seis_ops::ParamValue::Int(il_max as i64));
                pmap.insert("xl_min", seis_ops::ParamValue::Int(xl_min as i64));
                pmap.insert("xl_max", seis_ops::ParamValue::Int(xl_max as i64));
                if let Some(pn) = polygon_name {
                    pmap.insert("polygon_name", seis_ops::ParamValue::String(pn));
                }
                if let Some([si, sx, sz]) = seed {
                    pmap.insert("seed_il", seis_ops::ParamValue::Float(si));
                    pmap.insert("seed_xl", seis_ops::ParamValue::Float(sx));
                    pmap.insert("seed_z", seis_ops::ParamValue::Float(sz));
                }
                pmap.insert("event", seis_ops::ParamValue::String(event));
                pmap.insert("min_correlation", seis_ops::ParamValue::Float(min_correlation));
                pmap.insert("max_dip_samples", seis_ops::ParamValue::Int(max_dip_samples as i64));
                pmap.insert("respect_faults", seis_ops::ParamValue::Bool(respect_faults));
                pmap.insert("feather_border", seis_ops::ParamValue::Int(feather_border as i64));
                let mut req = seis_runtime::OperatorRequest::new("seis.interp.retrack_horizon_roi")
                    .with_params(pmap)
                    .with_input("horizon", seis_runtime::InputBinding::Horizon { name: horizon_name });
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let op = self
                    .catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                );
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                let _ = self.commit_delta_in_view(&mut delta, false, &mut flags);
                self.record_provenance(
                    actor,
                    "retrack_horizon_roi",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                }
                delta.report_json
            }

            AgentCommand::RefineGeobodyActiveContour {
                geobody_name,
                volume_id,
                max_iters,
                max_expansion_ratio,
                respect_ceiling,
                max_flank_coherence,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                if let Some(gn) = geobody_name {
                    pmap.insert("geobody_name", seis_ops::ParamValue::String(gn));
                }
                pmap.insert("max_iters", seis_ops::ParamValue::Int(max_iters as i64));
                pmap.insert(
                    "max_expansion_ratio",
                    seis_ops::ParamValue::Float(max_expansion_ratio),
                );
                pmap.insert("respect_ceiling", seis_ops::ParamValue::Bool(respect_ceiling));
                pmap.insert(
                    "max_flank_coherence",
                    seis_ops::ParamValue::Float(max_flank_coherence),
                );
                let mut req = seis_runtime::OperatorRequest::new(
                    "seis.interp.refine_geobody_active_contour",
                )
                .with_params(pmap);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let op = self
                    .catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                )
                .with_structures(self.structures.clone());
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                let _ = self.commit_delta_in_view(&mut delta, false, &mut flags);
                self.record_provenance(
                    actor,
                    "refine_geobody_active_contour",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("execution_mode".into(), json!(execution_mode));
                }
                delta.report_json
            }

            AgentCommand::ManageScenarios {
                action,
                name,
                description,
                from_branch,
                compare_with,
                merge_kinds,
                switch,
                compare_mode,
                slice_index,
                preset,
                view,
                output_path,
            } => {
                let act = action.trim().to_ascii_lowercase();
                let live_snap = self.snapshot();
                match act.as_str() {
                    "list" => {
                        let summaries = self.scenarios.list_summaries(&live_snap);
                        json!({
                            "ok": true,
                            "action": "list",
                            "active_branch": self.scenarios.active_branch,
                            "branches": summaries,
                            "execution_mode": execution_mode,
                        })
                    }
                    "create" | "fork" => {
                        let branch_name = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| "ManageScenarios(create) requires `name`".to_string())?;
                        let desc = description.as_deref().unwrap_or("");
                        let switched_snap = self.scenarios.create_branch(
                            branch_name,
                            desc,
                            from_branch.as_deref(),
                            &live_snap,
                            switch,
                        )?;
                        if let Some(snap) = switched_snap {
                            self.undo
                                .push(format!("{actor}: branch->{branch_name}"), None, live_snap);
                            self.restore_snapshot(snap);
                            flags.interp_changed = true;
                            flags.geobodies_changed = true;
                            flags.hypotheses_changed = true;
                            flags.structures_changed = true;
                        }
                        let summary = format!(
                            "Created scenario branch '{}' (active='{}')",
                            branch_name, self.scenarios.active_branch
                        );
                        self.record_provenance(
                            actor,
                            "manage_scenarios",
                            summary.clone(),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        let cur = self.snapshot();
                        json!({
                            "ok": true,
                            "action": "create",
                            "branch": branch_name,
                            "active_branch": self.scenarios.active_branch,
                            "summary": summary,
                            "branches": self.scenarios.list_summaries(&cur),
                            "execution_mode": execution_mode,
                        })
                    }
                    "switch" | "checkout" => {
                        let target = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| "ManageScenarios(switch) requires `name`".to_string())?;
                        let prev_active = self.scenarios.active_branch.clone();
                        let next_snap = self.scenarios.switch_branch(target, &live_snap)?;
                        self.undo.push(
                            format!("{actor}: switch {prev_active}->{target}"),
                            None,
                            live_snap,
                        );
                        self.restore_snapshot(next_snap);
                        flags.interp_changed = true;
                        flags.geobodies_changed = true;
                        flags.hypotheses_changed = true;
                        flags.structures_changed = true;
                        let summary = format!(
                            "Switched scenario branch '{}' -> '{}'",
                            prev_active, self.scenarios.active_branch
                        );
                        self.record_provenance(
                            actor,
                            "manage_scenarios",
                            summary.clone(),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        let cur = self.snapshot();
                        json!({
                            "ok": true,
                            "action": "switch",
                            "previous_branch": prev_active,
                            "active_branch": self.scenarios.active_branch,
                            "summary": summary,
                            "branches": self.scenarios.list_summaries(&cur),
                            "execution_mode": execution_mode,
                        })
                    }
                    "compare" => {
                        let branch_a = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or(&self.scenarios.active_branch)
                            .to_string();
                        let branch_b = compare_with
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                "ManageScenarios(compare) requires `compare_with`".to_string()
                            })?
                            .to_string();
                        let (na, sa) = self.scenarios.branch_snapshot(&branch_a, &live_snap)?;
                        let (nb, sb) = self.scenarios.branch_snapshot(&branch_b, &live_snap)?;
                        let store = self.volumes.active_store();
                        let survey = store.survey();
                        let cmp = crate::scenarios::compare_scenarios(
                            store,
                            self.wells,
                            &na,
                            &sa,
                            &nb,
                            &sb,
                        );

                        let mut probe_meta: Option<crate::VisualProbeMeta> = None;
                        if output_path.is_some() || compare_mode.is_some() {
                            let mode = compare_mode
                                .as_deref()
                                .unwrap_or("2d_inline")
                                .trim()
                                .to_ascii_lowercase();
                            let out_png = output_path
                                .as_deref()
                                .map(std::path::PathBuf::from)
                                .unwrap_or_else(|| {
                                    let seq =
                                        AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    std::env::temp_dir().join(format!(
                                        "seistect_scenario_cmp_{}_{}.png",
                                        std::process::id(),
                                        seq
                                    ))
                                });
                            if mode == "3d_scene" || mode == "3d" {
                                let opts = crate::Scene3dProbeOptions {
                                    preset: preset.unwrap_or_else(|| "all".to_string()),
                                    view: view.unwrap_or_else(|| "oblique_ne".to_string()),
                                    width: 720,
                                    height: 520,
                                    ..crate::Scene3dProbeOptions::default()
                                };
                                probe_meta = Some(crate::render_scenario_compare_3d_png(
                                    store,
                                    &na,
                                    &sa,
                                    &nb,
                                    &sb,
                                    self.wells,
                                    &opts,
                                    &cmp.verdict,
                                    &out_png,
                                )?);
                            } else {
                                let axis = if mode.contains("crossline") || mode == "xl" {
                                    SliceAxis::Crossline
                                } else if mode.contains("zslice") || mode == "z" {
                                    SliceAxis::ZSlice
                                } else {
                                    SliceAxis::Inline
                                };
                                let max_idx = match axis {
                                    SliceAxis::Inline => survey.n_il().saturating_sub(1),
                                    SliceAxis::Crossline => survey.n_xl().saturating_sub(1),
                                    SliceAxis::ZSlice => survey.n_z().saturating_sub(1),
                                };
                                let idx = slice_index.unwrap_or(max_idx / 2).min(max_idx);
                                probe_meta = Some(crate::render_scenario_compare_2d_png(
                                    store,
                                    axis,
                                    idx,
                                    &na,
                                    &sa,
                                    &nb,
                                    &sb,
                                    self.wells,
                                    seis_core::ColormapPreset::ArStandard,
                                    true,
                                    &cmp.verdict,
                                    &out_png,
                                )?);
                            }
                        }

                        let mut res = json!({
                            "ok": true,
                            "action": "compare",
                            "comparison": cmp,
                            "execution_mode": execution_mode,
                        });
                        if let Some(pm) = probe_meta {
                            res["path"] = json!(pm.path);
                            res["probe"] = serde_json::to_value(&pm).unwrap_or(json!(null));
                        }
                        res
                    }
                    "merge" => {
                        let source_name = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| "ManageScenarios(merge) requires `name` (source branch)".to_string())?;
                        let (src_canon, src_snap) =
                            self.scenarios.branch_snapshot(source_name, &live_snap)?;
                        let (merged, adopted) = crate::scenarios::merge_scenario_snapshots(
                            &live_snap,
                            &src_snap,
                            &merge_kinds,
                        );
                        self.undo.push(
                            format!("{actor}: merge {src_canon}->{}", self.scenarios.active_branch),
                            None,
                            live_snap,
                        );
                        self.restore_snapshot(merged);
                        let after = self.snapshot();
                        self.scenarios.sync_active(&after);
                        flags.interp_changed = true;
                        flags.geobodies_changed = true;
                        flags.hypotheses_changed = true;
                        flags.structures_changed = true;
                        let summary = format!(
                            "Merged scenario '{}' into '{}' ({})",
                            src_canon,
                            self.scenarios.active_branch,
                            adopted.join(", ")
                        );
                        self.record_provenance(
                            actor,
                            "manage_scenarios",
                            summary.clone(),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({
                            "ok": true,
                            "action": "merge",
                            "source_branch": src_canon,
                            "active_branch": self.scenarios.active_branch,
                            "adopted": adopted,
                            "summary": summary,
                            "execution_mode": execution_mode,
                        })
                    }
                    "delete" | "remove" => {
                        let target = name
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| "ManageScenarios(delete) requires `name`".to_string())?;
                        self.scenarios.delete_branch(target)?;
                        let summary = format!("Deleted scenario branch '{target}'");
                        self.record_provenance(
                            actor,
                            "manage_scenarios",
                            summary.clone(),
                            t0.elapsed().as_secs_f32() * 1000.0,
                        );
                        json!({
                            "ok": true,
                            "action": "delete",
                            "deleted": target,
                            "active_branch": self.scenarios.active_branch,
                            "branches": self.scenarios.list_summaries(&live_snap),
                            "execution_mode": execution_mode,
                        })
                    }
                    other => {
                        return Err(format!(
                            "Unknown ManageScenarios action '{other}'. Use: list, create, switch, compare, merge, delete"
                        ));
                    }
                }
            }

            AgentCommand::ExportPlaybook {
                name,
                description,
                output_path,
                include_mojo_kernels,
            } => {
                let survey_name = self.volumes.active_store().survey().name.clone();
                let pb = crate::scenarios::export_playbook_from_provenance(
                    name.as_deref().unwrap_or("SeisTect Interpretation Playbook"),
                    description.as_deref().unwrap_or(""),
                    Some(&survey_name),
                    self.provenance,
                    self.saved_mojo_kernels,
                    include_mojo_kernels,
                );
                let out_p = std::path::PathBuf::from(&output_path);
                crate::scenarios::save_playbook_json(&out_p, &pb)?;
                let summary = format!(
                    "Exported Playbook '{}' ({} steps, {} Mojo kernel(s)) -> {}",
                    pb.name,
                    pb.steps.len(),
                    pb.mojo_kernels.len(),
                    out_p.display()
                );
                self.record_provenance(
                    actor,
                    "export_playbook",
                    summary.clone(),
                    t0.elapsed().as_secs_f32() * 1000.0,
                );
                json!({
                    "ok": true,
                    "path": out_p.to_string_lossy(),
                    "name": pb.name,
                    "step_count": pb.steps.len(),
                    "mojo_kernel_count": pb.mojo_kernels.len(),
                    "summary": summary,
                    "execution_mode": execution_mode,
                })
            }

            AgentCommand::RunPlaybook {
                playbook_path,
                playbook_json,
            } => {
                let pb: crate::scenarios::InterpretationPlaybook = if let Some(val) = playbook_json
                {
                    serde_json::from_value(val)
                        .map_err(|e| format!("Invalid inline playbook JSON: {e}"))?
                } else if let Some(ref p) = playbook_path {
                    crate::scenarios::load_playbook_json(std::path::Path::new(p))?
                } else {
                    return Err("RunPlaybook requires `playbook_path` or `playbook_json`".into());
                };

                let mut mounted_kernels: Vec<String> = Vec::new();
                for k in &pb.mojo_kernels {
                    let already_has = self
                        .catalog
                        .resolve_operator(&k.operator_id, seis_ops::BackendPolicy::AutoFastest)
                        .is_ok();
                    if !already_has && !k.mojo_source.trim().is_empty() {
                        let mount_cmd = AgentCommand::MojoCompileAndRun {
                            source: k.mojo_source.clone(),
                            scaffold: k.scaffold.clone(),
                            action: "compile_and_verify".to_string(),
                            volume_id: None,
                            horizon_name: None,
                            params: None,
                            output_name: None,
                            activate: false,
                            preview_axis: None,
                            preview_index: None,
                            preview_output_path: None,
                            save_to_project: true,
                            skip_sandbox: false,
                        };
                        let (_, sub_flags) = self.execute(actor, mount_cmd, execution_mode)?;
                        flags.volumes_changed |= sub_flags.volumes_changed;
                        mounted_kernels.push(k.operator_id.clone());
                    }
                }

                let mut step_results = Vec::with_capacity(pb.steps.len());
                for (idx, step) in pb.steps.iter().enumerate() {
                    let parsed_cmd: AgentCommand = serde_json::from_value(step.command.clone())
                        .map_err(|e| {
                            format!(
                                "Playbook '{}' step #{} ({}) invalid command JSON: {e}",
                                pb.name,
                                idx + 1,
                                step.command_name
                            )
                        })?;
                    let (res_val, sub_flags) = self.execute(actor, parsed_cmd, execution_mode)?;
                    flags.volumes_changed |= sub_flags.volumes_changed;
                    flags.interp_changed |= sub_flags.interp_changed;
                    flags.geobodies_changed |= sub_flags.geobodies_changed;
                    flags.hypotheses_changed |= sub_flags.hypotheses_changed;
                    flags.structures_changed |= sub_flags.structures_changed;
                    flags.highlight_changed |= sub_flags.highlight_changed;
                    flags.memory_changed |= sub_flags.memory_changed;
                    step_results.push(json!({
                        "step": idx + 1,
                        "command_name": step.command_name,
                        "ok": true,
                        "result": res_val,
                    }));
                }

                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let summary = format!(
                    "Replayed Playbook '{}' ({} steps, {} bundled Mojo kernel(s) mounted) in {:.0} ms",
                    pb.name,
                    step_results.len(),
                    mounted_kernels.len(),
                    elapsed_ms
                );
                self.record_provenance(actor, "run_playbook", summary.clone(), elapsed_ms);
                json!({
                    "ok": true,
                    "playbook_name": pb.name,
                    "mounted_kernels": mounted_kernels,
                    "steps_executed": step_results.len(),
                    "step_results": step_results,
                    "elapsed_ms": elapsed_ms,
                    "summary": summary,
                    "execution_mode": execution_mode,
                })
            }

            AgentCommand::WellTieStudio {
                well_name,
                volume_id,
                wavelet_mode,
                wavelet_hz,
                max_bulk_shift_samples,
                optimize_phase,
                enable_stretch_squeeze,
                max_stretch_pct,
                apply_calibration,
                output_path,
            } => {
                let target_vol = volume_id
                    .and_then(|id| self.volumes.get(VolumeId(id)))
                    .unwrap_or_else(|| self.volumes.active());
                let survey = target_vol.store.survey().clone();
                let well = if let Some(ref wn) = well_name {
                    let q = wn.trim().to_ascii_lowercase();
                    self.wells
                        .iter()
                        .find(|w| w.name.eq_ignore_ascii_case(wn.trim()))
                        .or_else(|| {
                            self.wells
                                .iter()
                                .find(|w| w.name.to_ascii_lowercase().contains(&q))
                        })
                        .cloned()
                        .ok_or_else(|| format!("Well '{wn}' not found in workspace"))?
                } else {
                    self.wells
                        .first()
                        .cloned()
                        .ok_or_else(|| "No wells loaded in workspace".to_string())?
                };
                let (n_il, n_xl, n_z) = (survey.n_il().max(1), survey.n_xl().max(1), survey.n_z().max(1));
                let (mut il_min, mut il_max) = (n_il - 1, 0usize);
                let (mut xl_min, mut xl_max) = (n_xl - 1, 0usize);
                for &[fi, fx, _] in &well.trajectory {
                    let i = (fi.round().max(0.0) as usize).min(n_il - 1);
                    let x = (fx.round().max(0.0) as usize).min(n_xl - 1);
                    il_min = il_min.min(i);
                    il_max = il_max.max(i);
                    xl_min = xl_min.min(x);
                    xl_max = xl_max.max(x);
                }
                let pad = 4usize;
                let il0 = il_min.saturating_sub(pad);
                let il1 = (il_max + pad).min(n_il - 1);
                let xl0 = xl_min.saturating_sub(pad);
                let xl1 = (xl_max + pad).min(n_xl - 1);
                let local_brick = target_vol.store.read_brick(seis_core::TrcKeyZSampling {
                    il_start: il0,
                    il_end: il1 + 1,
                    xl_start: xl0,
                    xl_end: xl1 + 1,
                    z_start: 0,
                    z_end: n_z,
                });
                let params = seis_interp::WellTieStudioParams {
                    wavelet_mode: seis_interp::WaveletExtractionMode::parse(&wavelet_mode),
                    wavelet_hz,
                    wavelet_half_samples: 24,
                    max_bulk_shift_samples,
                    optimize_phase,
                    enable_stretch_squeeze,
                    max_stretch_pct,
                    max_local_shift_samples: 6,
                    apply_calibration,
                };
                let report = seis_interp::run_well_tie_studio(
                    &well,
                    &local_brick,
                    il0,
                    xl0,
                    &survey,
                    &params,
                );
                if apply_calibration && !report.total_shift_z.is_empty() {
                    let before = self.snapshot();
                    self.undo
                        .push(format!("{actor}: well_tie_calibrate {}", well.name), None, before);
                    let cal_well = seis_interp::apply_well_tie_calibration(&well, &report, &survey);
                    if let Some(slot) = self
                        .wells
                        .iter_mut()
                        .find(|w| w.name.eq_ignore_ascii_case(&cal_well.name))
                    {
                        *slot = cal_well;
                    }
                    flags.interp_changed = true;
                }
                let out_png = output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
                    let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    std::env::temp_dir().join(format!(
                        "seistect_well_tie_{}_{}.png",
                        std::process::id(),
                        seq
                    ))
                });
                let probe_meta = if report.z_values_valid.len() >= 4 {
                    Some(crate::render_well_tie_studio_png(&report, &out_png)?)
                } else {
                    None
                };
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let summary = format!(
                    "Well-Tie '{}' ({}, {:.1} Hz): r {:.3} -> {:.3} (bulk {:+.1} {}, phase {:+.0}°)",
                    report.well_name,
                    report.wavelet_mode,
                    report.wavelet_peak_hz,
                    report.initial_corr,
                    report.tied_corr,
                    report.optimal_bulk_shift_z,
                    report.z_unit,
                    report.optimal_phase_deg,
                );
                self.record_provenance(actor, "well_tie_studio", summary.clone(), elapsed_ms);
                let mut res = json!({
                    "ok": true,
                    "well_name": report.well_name,
                    "wavelet_mode": report.wavelet_mode,
                    "wavelet_peak_hz": report.wavelet_peak_hz,
                    "initial_corr": report.initial_corr,
                    "bulk_phase_corr": report.bulk_phase_corr,
                    "tied_corr": report.tied_corr,
                    "optimal_bulk_shift_samples": report.optimal_bulk_shift_samples,
                    "optimal_bulk_shift_z": report.optimal_bulk_shift_z,
                    "z_unit": report.z_unit,
                    "optimal_phase_deg": report.optimal_phase_deg,
                    "max_local_stretch_pct": report.max_local_stretch_pct,
                    "applied_calibration": report.applied_calibration,
                    "passed": report.passed,
                    "calibrated_markers": report.calibrated_markers,
                    "diagnostics": report.diagnostics,
                    "summary": summary,
                    "elapsed_ms": elapsed_ms,
                    "execution_mode": execution_mode,
                });
                if let Some(pm) = probe_meta {
                    res["path"] = json!(pm.path);
                    res["probe"] = serde_json::to_value(&pm).unwrap_or(json!(null));
                }
                res
            }

            AgentCommand::ComputeAvo {
                near_volume_id,
                mid_volume_id,
                far_volume_id,
                theta_near_deg,
                theta_mid_deg,
                theta_far_deg,
                fluid_factor_sigma,
                synthesize_if_missing,
                name_prefix,
                activate,
                output_path,
            } => {
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let find_stack = |vid: Option<usize>, kw: &str| -> Option<Arc<dyn VolumeStore>> {
                    if let Some(id) = vid {
                        return self.volumes.get(VolumeId(id)).map(|e| Arc::clone(&e.store));
                    }
                    self.volumes
                        .entries()
                        .iter()
                        .rev()
                        .find(|e| e.meta.name.to_ascii_lowercase().contains(kw))
                        .map(|e| Arc::clone(&e.store))
                };
                let (mut near_s, mut mid_s, mut far_s) = (
                    find_stack(near_volume_id, "near"),
                    find_stack(mid_volume_id, "mid"),
                    find_stack(far_volume_id, "far"),
                );
                if (near_s.is_none() || far_s.is_none()) && synthesize_if_missing {
                    let active_survey = self.volumes.active_store().survey().clone();
                    let use_s = if active_survey.total_samples() <= 12_000_000 {
                        Some(&active_survey)
                    } else {
                        None
                    };
                    let (sv, nb, mb, fb) = seis_attrib::generate_synthetic_avo_stacks(use_s, 64, 64, 128);
                    let na: Arc<dyn VolumeStore> = Arc::new(InMemoryVolume::new(sv.clone(), nb));
                    let ma: Arc<dyn VolumeStore> = Arc::new(InMemoryVolume::new(sv.clone(), mb));
                    let fa: Arc<dyn VolumeStore> = Arc::new(InMemoryVolume::new(sv, fb));
                    self.volumes.upsert(
                        "Angle Stack Near (10°)",
                        VolumeRole::SeismicRaw,
                        "RAM Cube",
                        "Shuey Synthetic Near",
                        Arc::clone(&na),
                    );
                    self.volumes.upsert(
                        "Angle Stack Mid (22°)",
                        VolumeRole::SeismicRaw,
                        "RAM Cube",
                        "Shuey Synthetic Mid",
                        Arc::clone(&ma),
                    );
                    self.volumes.upsert(
                        "Angle Stack Far (35°)",
                        VolumeRole::SeismicRaw,
                        "RAM Cube",
                        "Shuey Synthetic Far",
                        Arc::clone(&fa),
                    );
                    flags.volumes_changed = true;
                    near_s = Some(na);
                    mid_s = Some(ma);
                    far_s = Some(fa);
                }
                let near_store = near_s.ok_or_else(|| {
                    "Near angle stack not found (supply `near_volume_id` or set `synthesize_if_missing: true`)".to_string()
                })?;
                let far_store = far_s.ok_or_else(|| {
                    "Far angle stack not found (supply `far_volume_id` or set `synthesize_if_missing: true`)".to_string()
                })?;
                let params = seis_attrib::AvoShueyParams {
                    theta_near_deg,
                    theta_mid_deg: mid_s.as_ref().map(|_| theta_mid_deg.unwrap_or(22.0)),
                    theta_far_deg,
                    fluid_factor_sigma,
                    background_slope_override: None,
                };
                let avo = seis_attrib::compute_avo_shuey_streaming(
                    near_store.as_ref(),
                    mid_s.as_deref(),
                    far_store.as_ref(),
                    &params,
                    name_prefix.as_deref().unwrap_or(""),
                    &ctx.storage,
                    &ctx,
                )
                .map_err(|e| e.to_string())?;

                let ff_store = Arc::clone(&avo.volumes[2].store);
                let cls_store = Arc::clone(&avo.volumes[4].store);
                let mut vol_ids = Vec::new();
                let mut vol_names = Vec::new();
                let prov = format!(
                    "Shuey AVO ({:?}°, k_bg={:.2})",
                    avo.summary.angles_deg, avo.summary.background_trend_slope
                );
                for v in avo.volumes {
                    vol_names.push(v.name.clone());
                    let id = if let Some(sbrk_p) = v.sbrk_path {
                        self.volumes.upsert_with_backing(
                            v.name,
                            v.role,
                            v.storage_label,
                            prov.clone(),
                            seis_io::VolumeBacking::LinkedBricked { path: sbrk_p },
                            v.store,
                        )
                    } else {
                        self.volumes.upsert(
                            v.name,
                            v.role,
                            v.storage_label,
                            prov.clone(),
                            v.store,
                        )
                    };
                    vol_ids.push(id.0);
                }
                if activate && let Some(&ff_id) = vol_ids.get(2) {
                    self.volumes.set_active(VolumeId(ff_id));
                }
                flags.volumes_changed = true;

                let out_png = output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
                    let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    std::env::temp_dir().join(format!(
                        "seistect_avo_crossplot_{}_{}.png",
                        std::process::id(),
                        seq
                    ))
                });
                let probe_meta = crate::render_avo_crossplot_probe_png(
                    &avo.summary,
                    ff_store.as_ref(),
                    cls_store.as_ref(),
                    &out_png,
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let summary = format!(
                    "Shuey AVO ({:?}°): k_bg={:.2} | Class III={} ({:.2}%), Class I={} ({:.2}%), Class II={} ({:.2}%) in {:.0} ms",
                    avo.summary.angles_deg,
                    avo.summary.background_trend_slope,
                    avo.summary.class_counts[3],
                    avo.summary.class_pct[3],
                    avo.summary.class_counts[1],
                    avo.summary.class_pct[1],
                    avo.summary.class_counts[2],
                    avo.summary.class_pct[2],
                    elapsed_ms
                );
                self.record_provenance(actor, "compute_avo", summary.clone(), elapsed_ms);
                json!({
                    "ok": true,
                    "volume_ids": vol_ids,
                    "volume_names": vol_names,
                    "summary": avo.summary,
                    "path": probe_meta.path,
                    "probe": probe_meta,
                    "focus_grid": avo.summary.top_class3_focus,
                    "elapsed_ms": elapsed_ms,
                    "execution_mode": execution_mode,
                })
            }

            AgentCommand::ClassifyTerminations {
                volume_id,
                min_downlap_pct,
                min_discordance_deg,
                promote_sequence_boundaries,
                emit_volume,
                slice_axis,
                slice_index,
                output_path,
            } => {
                let mut pmap = seis_ops::ParamMap::new();
                pmap.insert("min_downlap_pct", seis_ops::ParamValue::Float(min_downlap_pct));
                pmap.insert("min_discordance_deg", seis_ops::ParamValue::Float(min_discordance_deg));
                pmap.insert(
                    "promote_sequence_boundaries",
                    seis_ops::ParamValue::Bool(promote_sequence_boundaries),
                );
                pmap.insert("emit_volume", seis_ops::ParamValue::Bool(emit_volume));
                let mut req =
                    seis_runtime::OperatorRequest::new("seis.strat.termination_classify")
                        .with_params(pmap);
                if let Some(vid) = volume_id {
                    req = req.with_input("seismic", seis_runtime::InputBinding::Volume { id: vid });
                }
                let op = self
                    .catalog
                    .resolve_operator(req.operator_id.as_str(), req.backend_policy)
                    .map_err(|e| e.to_string())?;
                let ws = seis_runtime::WorkspaceReadView::from_registry_and_interp(
                    self.volumes,
                    self.horizons.clone(),
                    self.faults.clone(),
                    self.polygons.clone(),
                    self.wells.clone(),
                    self.geobodies.clone(),
                    0,
                    0,
                );
                let ctx = seis_ops::ExecContext {
                    storage: self.output_storage.clone(),
                    ..Default::default()
                };
                let mut delta = op.execute(&req, &ws, &ctx).map_err(|e| e.to_string())?;
                let _ = self.commit_delta_in_view(&mut delta, false, &mut flags);

                let profiles: Vec<seis_interp::HorizonTerminationProfile> = delta
                    .report_json
                    .get("profiles")
                    .and_then(|v| serde_json::from_value(v.clone()).ok())
                    .unwrap_or_default();

                let raw_entry = volume_id
                    .and_then(|id| self.volumes.get(VolumeId(id)))
                    .unwrap_or_else(|| self.volumes.primary_raw());
                let rgt_entry = self
                    .volumes
                    .paired_rgt_for(raw_entry.meta.id)
                    .or_else(|| self.volumes.get_latest_by_role(VolumeRole::RelativeGeologicTime));
                let ax = match slice_axis
                    .as_deref()
                    .unwrap_or("inline")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "crossline" | "xl" => SliceAxis::Crossline,
                    _ => SliceAxis::Inline,
                };
                let survey = raw_entry.store.survey();
                let default_idx = match ax {
                    SliceAxis::Crossline => profiles
                        .iter()
                        .find_map(|p| p.focus_grid.map(|f| f[1]))
                        .unwrap_or(survey.n_xl() / 2),
                    _ => profiles
                        .iter()
                        .find_map(|p| p.focus_grid.map(|f| f[0]))
                        .unwrap_or(survey.n_il() / 2),
                };
                let sidx = slice_index.unwrap_or(default_idx);
                let out_png = output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
                    let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    std::env::temp_dir().join(format!(
                        "seistect_wheeler_term_{}_{}.png",
                        std::process::id(),
                        seq
                    ))
                });
                let probe_meta = crate::render_wheeler_terminations_probe_png(
                    raw_entry.store.as_ref(),
                    rgt_entry.map(|r| r.store.as_ref()),
                    ax,
                    sidx,
                    self.horizons,
                    self.faults,
                    &profiles,
                    &out_png,
                )?;
                self.record_provenance(
                    actor,
                    "classify_terminations",
                    delta.provenance_summary.clone(),
                    delta.elapsed_ms,
                );
                if let Some(obj) = delta.report_json.as_object_mut() {
                    obj.insert("path".into(), json!(probe_meta.path));
                    obj.insert("probe".into(), serde_json::to_value(&probe_meta).unwrap_or(json!(null)));
                    obj.insert("execution_mode".into(), json!(execution_mode));
                }
                delta.report_json
            }

            AgentCommand::VisualCritique {
                volume_id,
                output_path,
            } => {
                let raw_entry = volume_id
                    .and_then(|id| self.volumes.get(VolumeId(id)))
                    .unwrap_or_else(|| self.volumes.primary_raw());
                let survey = raw_entry.store.survey();
                let critique = seis_interp::run_visual_critique_audit(
                    self.horizons,
                    self.faults,
                    self.polygons,
                    self.geobodies,
                    survey,
                );
                let out_png = output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
                    let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    std::env::temp_dir().join(format!(
                        "seistect_visual_critique_{}_{}.png",
                        std::process::id(),
                        seq
                    ))
                });
                let probe_meta = crate::render_visual_critique_sheet_png(
                    raw_entry.store.as_ref(),
                    self.horizons,
                    self.faults,
                    self.geobodies,
                    self.polygons,
                    self.wells,
                    self.structures,
                    &critique,
                    &out_png,
                )?;
                let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
                let summary = format!(
                    "Visual Critique: {:.1}/100 ({} flaw(s), {} high-severity) in {:.0} ms",
                    critique.visual_quality_score,
                    critique.flaw_count,
                    critique.high_severity_count,
                    elapsed_ms
                );
                self.record_provenance(actor, "visual_critique", summary.clone(), elapsed_ms);
                json!({
                    "ok": true,
                    "critique": critique,
                    "path": probe_meta.path,
                    "probe": probe_meta,
                    "focus_grid": critique.primary_hotspot,
                    "summary": summary,
                    "elapsed_ms": elapsed_ms,
                    "execution_mode": execution_mode,
                })
            }
        };
        if let Some(cmd_json) = replay_cmd_json
            && self.provenance.len() > prov_len_before
            && let Some(last) = self.provenance.last_mut()
            && last.command_json.is_none()
        {
            last.command_json = Some(cmd_json);
        }
        Ok((val, flags))
    }

    fn commit_delta_in_view(
        &mut self,
        delta: &mut seis_runtime::WorkspaceDelta,
        activate: bool,
        flags: &mut MutationFlags,
    ) -> Vec<usize> {
        if delta.needs_undo_snapshot() {
            let snap = self.snapshot();
            self.undo.push(&delta.operator_label, None, snap);
        }
        let mut vol_ids = Vec::new();
        for out in delta.upsert_volumes.drain(..) {
            let id = self.volumes.upsert(
                out.name,
                out.role,
                out.storage_label,
                out.provenance,
                out.store,
            );
            vol_ids.push(id.0);
            flags.volumes_changed = true;
        }
        if activate && let Some(&first_id) = vol_ids.first() {
            self.volumes.set_active(VolumeId(first_id));
        }
        for mut hor in delta.upsert_horizons.drain(..) {
            if let Some(slot) = self
                .horizons
                .iter_mut()
                .find(|h| h.name.eq_ignore_ascii_case(&hor.name))
            {
                if hor.prev_z_grid.is_none()
                    && slot.n_il == hor.n_il
                    && slot.n_xl == hor.n_xl
                    && !slot.z_grid.is_empty()
                    && slot.z_grid.as_slice() != hor.z_grid.as_slice()
                {
                    hor.prev_z_grid = Some(slot.z_grid.clone());
                }
                *slot = hor;
            } else {
                self.horizons.push(hor);
            }
            flags.interp_changed = true;
        }
        for flt in delta.upsert_faults.drain(..) {
            if let Some(slot) = self
                .faults
                .iter_mut()
                .find(|f| f.name.eq_ignore_ascii_case(&flt.name))
            {
                *slot = flt;
            } else {
                self.faults.push(flt);
            }
            flags.interp_changed = true;
        }
        for poly in delta.upsert_polygons.drain(..) {
            if let Some(slot) = self
                .polygons
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(&poly.name))
            {
                *slot = poly;
            } else {
                self.polygons.push(poly);
            }
            flags.interp_changed = true;
        }
        for ps in delta.upsert_point_sets.drain(..) {
            if let Some(slot) = self
                .point_sets
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(&ps.name))
            {
                *slot = ps;
            } else {
                self.point_sets.push(ps);
            }
            flags.interp_changed = true;
        }
        for well in delta.upsert_wells.drain(..) {
            if let Some(slot) = self
                .wells
                .iter_mut()
                .find(|w| w.name.eq_ignore_ascii_case(&well.name))
            {
                *slot = well;
            } else {
                self.wells.push(well);
            }
            flags.interp_changed = true;
        }
        if let Some(bodies) = delta.replace_geobodies.take() {
            *self.geobodies = bodies;
            flags.geobodies_changed = true;
        }
        for gb in delta.upsert_geobodies.drain(..) {
            if let Some(slot) = self
                .geobodies
                .iter_mut()
                .find(|g| g.id == gb.id || g.name.eq_ignore_ascii_case(&gb.name))
            {
                *slot = gb;
            } else {
                self.geobodies.push(gb);
            }
            flags.geobodies_changed = true;
        }
        if let Some(hyps) = delta.replace_hypotheses.take() {
            *self.hypotheses = hyps;
            flags.hypotheses_changed = true;
        }
        for hyp in delta.upsert_hypotheses.drain(..) {
            if let Some(slot) = self
                .hypotheses
                .iter_mut()
                .find(|h| h.id == hyp.id || h.title.eq_ignore_ascii_case(&hyp.title))
            {
                *slot = hyp;
            } else {
                self.hypotheses.push(hyp);
            }
            flags.hypotheses_changed = true;
        }
        for st in delta.upsert_structures.drain(..) {
            if let Some(slot) = self
                .structures
                .iter_mut()
                .find(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name))
            {
                *slot = st;
            } else {
                self.structures.push(st);
            }
            flags.interp_changed = true;
            flags.structures_changed = true;
        }
        if let Some(synth) = delta.update_synthesis.take() {
            *self.synthesis = synth;
            flags.interp_changed = true;
            flags.structures_changed = true;
        }
        vol_ids
    }
}

static AGENT_MOJO_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn parse_preview_axis_and_index(
    axis_str: Option<&str>,
    index: Option<usize>,
    survey: &seis_core::SurvInfo,
) -> (SliceAxis, usize) {
    let axis = match axis_str.unwrap_or("inline").trim().to_ascii_lowercase().as_str() {
        "crossline" | "xl" => SliceAxis::Crossline,
        "zslice" | "z" | "time" | "depth" => SliceAxis::ZSlice,
        _ => SliceAxis::Inline,
    };
    let max_idx = match axis {
        SliceAxis::Inline => survey.n_il().saturating_sub(1),
        SliceAxis::Crossline => survey.n_xl().saturating_sub(1),
        SliceAxis::ZSlice => survey.n_z().saturating_sub(1),
    };
    let idx = index.unwrap_or(max_idx / 2).min(max_idx);
    (axis, idx)
}

fn parse_dag_nodes_json(
    name: &str,
    nodes_val: &[serde_json::Value],
    output_node: usize,
) -> Result<seis_ops::OperatorDag, String> {
    let mut nodes = Vec::with_capacity(nodes_val.len());
    for (idx, nv) in nodes_val.iter().enumerate() {
        let kind = nv
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match kind.as_str() {
            "input_volume" | "input" => {
                let key = nv
                    .get("key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("seismic")
                    .to_string();
                nodes.push(seis_ops::OperatorDagNode::InputVolume { key });
            }
            "invoke" | "op" => {
                let op_id = nv
                    .get("operator_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("DAG node {idx} missing operator_id"))?;
                let inputs: Vec<usize> = nv
                    .get("inputs")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let output_port = nv
                    .get("output_port")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let mut params = seis_ops::ParamMap::default();
                if let Some(pobj) = nv.get("params").and_then(|v| v.as_object()) {
                    for (k, v) in pobj {
                        if let Some(b) = v.as_bool() {
                            params.insert(k.clone(), seis_ops::ParamValue::Bool(b));
                        } else if let Some(i) = v.as_i64() {
                            params.insert(k.clone(), seis_ops::ParamValue::Int(i));
                        } else if let Some(f) = v.as_f64() {
                            params.insert(k.clone(), seis_ops::ParamValue::Float(f as f32));
                        } else if let Some(s) = v.as_str() {
                            params.insert(k.clone(), seis_ops::ParamValue::String(s.to_string()));
                        }
                    }
                }
                nodes.push(seis_ops::OperatorDagNode::Invoke {
                    operator_id: seis_ops::OperatorId::new(op_id),
                    inputs,
                    output_port,
                    params,
                });
            }
            other => {
                return Err(format!(
                    "DAG node {idx} has unsupported kind '{other}' (expected 'input_volume' or 'invoke')"
                ));
            }
        }
    }
    Ok(seis_ops::OperatorDag {
        name: name.to_string(),
        nodes,
        output_node,
    })
}

/// Shared non-blocking worker helper for `AgentCommand::MojoCompileAndRun` used by BOTH
/// headless `WorkspaceKernel` and live GPUI `JobManager` (`submit_closure_job`).
#[allow(clippy::too_many_arguments)]
pub fn execute_mojo_compile_verify_and_run(
    catalog: &seis_runtime::RuntimeCatalog,
    ws: &seis_runtime::WorkspaceReadView,
    ctx: &seis_ops::ExecContext,
    source: &str,
    scaffold: Option<&seis_ops::MojoKernelScaffold>,
    action: &str,
    volume_id: Option<usize>,
    horizon_name: Option<&str>,
    params: Option<&serde_json::Value>,
    output_name: Option<&str>,
    activate: bool,
    preview_axis: Option<&str>,
    preview_index: Option<usize>,
    preview_output_path: Option<&str>,
    save_to_project: bool,
    skip_sandbox: bool,
    kernels_dir: &Path,
) -> Result<seis_runtime::WorkspaceDelta, String> {
    let t0 = Instant::now();
    ctx.check_cancelled().map_err(|e| e.to_string())?;

    // 1. Resolve final ABI v3 Mojo source (raw or scaffolded).
    let final_source = if seis_ops::is_full_abi_v3_mojo_source(source) {
        source.to_string()
    } else if let Some(sc) = scaffold {
        seis_ops::generate_abi_v3_mojo_source(sc, source)?
    } else {
        return Err(
            "Mojo source must either implement ABI v3 entrypoints (`seis_plugin_abi_version`, `seis_plugin_manifest_json`, `seis_op_execute`) OR supply a `scaffold` object with `compute_brick`/`compute_surface`.".into(),
        );
    };

    let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let base_stem = scaffold
        .map(|s| seis_ops::sanitize_ident(&s.operator_id))
        .unwrap_or_else(|| format!("agent_mojo_{seq}"));
    let safe_file_stem = base_stem.replace('.', "_");
    let build_dir = if save_to_project {
        kernels_dir.to_path_buf()
    } else {
        std::env::temp_dir().join("seistect_agent_mojo")
    };
    let src_path = build_dir.join(format!("{safe_file_stem}.mojo"));
    // Versioned .so filename guarantees dlopen loads freshly recompiled code on hot-reload.
    let so_path = build_dir.join(format!(
        "{safe_file_stem}_p{}_{}.so",
        std::process::id(),
        seq
    ));

    // 2. Compile with Mojo CLI.
    let compile_scope = ctx.scope(0.0, 0.25, format!("Compiling Mojo kernel {base_stem}"));
    let compiled = seis_ops::compile_mojo_plugin(&final_source, &src_path, &so_path, None)?;
    compile_scope.finish();
    ctx.check_cancelled().map_err(|e| e.to_string())?;

    // 3. Read a tiny real sub-brick (<= 24x24x48) from the active/target volume for sandbox verification.
    let target_vol = volume_id
        .and_then(|id| ws.volume_by_id(VolumeId(id)))
        .or_else(|| ws.active_volume())
        .or_else(|| ws.volumes.first())
        .ok_or_else(|| "No seismic volume available in workspace".to_string())?;
    let survey = target_vol.store.survey();
    let sub_il = survey.n_il().min(24);
    let sub_xl = survey.n_xl().min(24);
    let sub_z = survey.n_z().min(48);
    let il0 = survey.n_il().saturating_sub(sub_il) / 2;
    let xl0 = survey.n_xl().saturating_sub(sub_xl) / 2;
    let z0 = survey.n_z().saturating_sub(sub_z) / 2;
    let sample_brick = target_vol.store.read_brick(seis_core::TrcKeyZSampling {
        il_start: il0,
        il_end: il0 + sub_il,
        xl_start: xl0,
        xl_end: xl0 + sub_xl,
        z_start: z0,
        z_end: z0 + sub_z,
    });
    let spacing = survey.kernel_spacing();

    // 4. Crash-safe isolated subprocess verification (keeps workstation alive on SIGSEGV/hang!).
    let verify_scope = ctx.scope(0.25, 0.45, format!("Sandbox-verifying {base_stem}"));
    let verify_report = if !skip_sandbox
        && let Some(verifier_exe) = seis_ops::detect_verifier_executable(None)
    {
        seis_ops::verify_plugin_in_subprocess(&verifier_exe, &compiled.so_path, &sample_brick, spacing, 20)
    } else {
        seis_ops::verify_plugin_in_process(&compiled.so_path, &sample_brick, spacing)
    };
    verify_scope.finish();
    ctx.check_cancelled().map_err(|e| e.to_string())?;

    if !verify_report.ok {
        return Err(format!(
            "Mojo plugin FAILED safety verification ({}): {}",
            verify_report.sandbox_mode,
            serde_json::to_string_pretty(&verify_report).unwrap_or_default()
        ));
    }

    // 5. Mount into OperatorRegistry without clobbering core built-in Mojo plugin!
    let bundle = seis_ops::LoadedPlugin::load(&compiled.so_path)
        .map_err(|e| format!("Failed to mount verified Mojo plugin: {e}"))?;
    let primary_op_id = bundle
        .brick_kernels
        .first()
        .map(|k| (k.descriptor().id.0.clone(), false))
        .or_else(|| {
            bundle
                .grid_kernels
                .first()
                .map(|g| (g.descriptor().id.0.clone(), true))
        })
        .or_else(|| {
            bundle
                .global_ops
                .first()
                .map(|g| (g.descriptor.id.0.clone(), false))
        })
        .ok_or_else(|| "Verified plugin exported 0 operators".to_string())?;

    let plugin_key = format!("agent:{}", primary_op_id.0);
    let plugin_id = catalog
        .ops
        .mount_or_replace_named_plugin(&plugin_key, bundle);

    // Save compact JSON metadata sidecar when persisting to project kernels/ dir.
    if save_to_project {
        let meta_path = build_dir.join(format!("{safe_file_stem}.json"));
        let _ = std::fs::write(
            &meta_path,
            serde_json::to_string_pretty(&json!({
                "operator_id": primary_op_id.0,
                "source_path": compiled.source_path,
                "so_path": compiled.so_path,
                "abi_version": verify_report.abi_version,
                "verify_report": verify_report,
            }))
            .unwrap_or_default(),
        );
    }

    let action_lc = action.trim().to_ascii_lowercase();
    let mut preview_meta: Option<crate::VisualProbeMeta> = None;

    // 6. Optional fast single-slice preview + Before/After comparison PNG for 3D BrickKernels.
    let should_preview = !primary_op_id.1
        && (action_lc == "preview_slice" || preview_output_path.is_some());
    if should_preview {
        let (axis, slice_idx) = parse_preview_axis_and_index(preview_axis, preview_index, survey);
        let mut pmap = seis_ops::ParamMap::default();
        if let Some(pobj) = params.and_then(|v| v.as_object()) {
            for (k, v) in pobj {
                if let Some(b) = v.as_bool() {
                    pmap.insert(k.clone(), seis_ops::ParamValue::Bool(b));
                } else if let Some(i) = v.as_i64() {
                    pmap.insert(k.clone(), seis_ops::ParamValue::Int(i));
                } else if let Some(f) = v.as_f64() {
                    pmap.insert(k.clone(), seis_ops::ParamValue::Float(f as f32));
                } else if let Some(s) = v.as_str() {
                    pmap.insert(k.clone(), seis_ops::ParamValue::String(s.to_string()));
                }
            }
        }
        let preview_dag = seis_ops::OperatorDag {
            name: primary_op_id.0.clone(),
            nodes: vec![
                seis_ops::OperatorDagNode::InputVolume {
                    key: "seismic".into(),
                },
                seis_ops::OperatorDagNode::Invoke {
                    operator_id: seis_ops::OperatorId::new(primary_op_id.0.clone()),
                    inputs: vec![0],
                    output_port: 0,
                    params: pmap,
                },
            ],
            output_node: 1,
        };
        let mut dag_in = std::collections::HashMap::new();
        dag_in.insert("seismic".to_string(), Arc::clone(&target_vol.store));
        let (pw, ph, after_vals, cmap, sym) = preview_dag
            .eval_slice_preview(
                &catalog.ops,
                &dag_in,
                axis,
                slice_idx,
                seis_ops::BackendPolicy::PreferMojo,
                ctx,
            )
            .map_err(|e| format!("Slice preview failed: {e}"))?;
        let before_sl = target_vol.store.read_slice(axis, slice_idx);
        let out_png = preview_output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "seistect_mojo_preview_{}_{}.png",
                std::process::id(),
                seq
            ))
        });
        let title = format!("MOJO KERNEL PREVIEW: {}", primary_op_id.0);
        let subtitle = format!(
            "{:?} idx={} | Sandbox={} | Compile={:.0} ms | Target={}",
            axis, slice_idx, verify_report.sandbox_mode, compiled.compile_ms, target_vol.meta.name
        );
        preview_meta = Some(crate::render_before_after_probe_png(
            &before_sl.values,
            &after_vals,
            pw,
            ph,
            cmap,
            sym,
            &title,
            &subtitle,
            &out_png,
        )?);
    }

    // 7. Full streaming execution (`action == "run_full"`).
    let mut delta = if action_lc == "run_full" {
        let mut inputs_obj = serde_json::Map::new();
        if primary_op_id.1 {
            if let Some(hn) = horizon_name {
                inputs_obj.insert("horizon".into(), json!(hn));
            }
        } else {
            inputs_obj.insert("seismic".into(), json!(target_vol.meta.id.0));
        }
        let inputs_val = serde_json::Value::Object(inputs_obj);
        let req = build_operator_request_from_json(
            catalog,
            &primary_op_id.0,
            Some(&inputs_val),
            params,
            output_name.map(ToOwned::to_owned),
            activate,
            Some("prefer_mojo"),
        )?;
        let op = catalog
            .resolve_operator(req.operator_id.as_str(), req.backend_policy)
            .map_err(|e| e.to_string())?;
        op.validate(&req, ws).map_err(|e| e.to_string())?;
        op.execute(&req, ws, ctx).map_err(|e| e.to_string())?
    } else {
        let mut d = seis_runtime::WorkspaceDelta::empty(
            seis_ops::OperatorId::new(primary_op_id.0.clone()),
            format!("Mojo Lab: {}", primary_op_id.0),
            SafetyTier::InterpretationEdit,
        );
        d.provenance_summary = format!(
            "Compiled, sandbox-verified ({}), and mounted Pure-Mojo ABI v{} kernel '{}' ({:.0} ms)",
            verify_report.sandbox_mode,
            verify_report.abi_version,
            primary_op_id.0,
            t0.elapsed().as_secs_f32() * 1000.0
        );
        d.ui_hints.toast_message = Some(d.provenance_summary.clone());
        d
    };

    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
    delta.elapsed_ms = elapsed_ms;
    let mut rep = match delta.report_json {
        serde_json::Value::Object(m) => m,
        _ => serde_json::Map::new(),
    };
    rep.insert("ok".into(), json!(true));
    rep.insert("operator_id".into(), json!(primary_op_id.0));
    rep.insert("action".into(), json!(action_lc));
    rep.insert("plugin_id".into(), json!(plugin_id.0));
    rep.insert("source_path".into(), json!(compiled.source_path));
    rep.insert("so_path".into(), json!(compiled.so_path));
    rep.insert("compile_ms".into(), json!(compiled.compile_ms));
    rep.insert("verify_report".into(), serde_json::to_value(&verify_report).unwrap_or(json!(null)));
    rep.insert("elapsed_ms".into(), json!(elapsed_ms));
    if let Some(pm) = &preview_meta {
        rep.insert("path".into(), json!(pm.path));
        rep.insert("preview_probe".into(), serde_json::to_value(pm).unwrap_or(json!(null)));
    }
    delta.report_json = serde_json::Value::Object(rep);
    Ok(delta)
}

/// Shared worker helper for `AgentCommand::RunOperatorDag` (slice preview or full `.sbrk` streaming).
#[allow(clippy::too_many_arguments)]
pub fn execute_operator_dag_command(
    catalog: &seis_runtime::RuntimeCatalog,
    ws: &seis_runtime::WorkspaceReadView,
    ctx: &seis_ops::ExecContext,
    name: &str,
    nodes_val: &[serde_json::Value],
    output_node: usize,
    volume_bindings: Option<&serde_json::Value>,
    output_name: Option<&str>,
    activate: bool,
    backend_policy: Option<&str>,
    preview_only: bool,
    preview_axis: Option<&str>,
    preview_index: Option<usize>,
    preview_output_path: Option<&str>,
) -> Result<seis_runtime::WorkspaceDelta, String> {
    let t0 = Instant::now();
    ctx.check_cancelled().map_err(|e| e.to_string())?;
    let dag = parse_dag_nodes_json(name, nodes_val, output_node)?;
    let policy = parse_backend_policy(backend_policy);
    let default_vol = ws
        .active_volume()
        .or_else(|| ws.volumes.first())
        .ok_or_else(|| "No seismic volume available".to_string())?;
    let survey = default_vol.store.survey();

    let mut dag_inputs: std::collections::HashMap<String, Arc<dyn VolumeStore>> =
        std::collections::HashMap::new();
    let bindings_obj = volume_bindings.and_then(|v| v.as_object());
    for node in &dag.nodes {
        if let seis_ops::OperatorDagNode::InputVolume { key } = node {
            if dag_inputs.contains_key(key) {
                continue;
            }
            let store = bindings_obj
                .and_then(|m| m.get(key))
                .and_then(|bv| {
                    if let Some(id) = bv.as_u64() {
                        ws.volume_by_id(VolumeId(id as usize))
                            .map(|e| Arc::clone(&e.store))
                    } else if let Some(nm) = bv.as_str() {
                        ws.volumes
                            .iter()
                            .find(|e| e.meta.name.eq_ignore_ascii_case(nm))
                            .map(|e| Arc::clone(&e.store))
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| Arc::clone(&default_vol.store));
            dag_inputs.insert(key.clone(), store);
        }
    }

    let mut preview_meta: Option<crate::VisualProbeMeta> = None;
    if preview_only || preview_output_path.is_some() {
        let (axis, slice_idx) = parse_preview_axis_and_index(preview_axis, preview_index, survey);
        let (pw, ph, after_vals, cmap, sym) = dag
            .eval_slice_preview(&catalog.ops, &dag_inputs, axis, slice_idx, policy, ctx)
            .map_err(|e| format!("DAG slice preview failed: {e}"))?;
        let before_sl = default_vol.store.read_slice(axis, slice_idx);
        let seq = AGENT_MOJO_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_png = preview_output_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "seistect_dag_preview_{}_{}.png",
                std::process::id(),
                seq
            ))
        });
        preview_meta = Some(crate::render_before_after_probe_png(
            &before_sl.values,
            &after_vals,
            pw,
            ph,
            cmap,
            sym,
            &format!("FUSED DAG PREVIEW: {}", dag.name),
            &format!(
                "{:?} idx={} | {} nodes | Policy={:?}",
                axis,
                slice_idx,
                dag.nodes.len(),
                policy
            ),
            &out_png,
        )?);
    }

    let mut delta = if preview_only {
        let mut d = seis_runtime::WorkspaceDelta::empty(
            seis_ops::OperatorId::new("seis.dag.execute"),
            format!("DAG Preview: {}", dag.name),
            SafetyTier::ReadOnly,
        );
        d.elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        d.provenance_summary = format!(
            "Previewed tile-fused DAG '{}' ({} nodes) in {:.0} ms",
            dag.name,
            dag.nodes.len(),
            d.elapsed_ms
        );
        d.report_json = json!({
            "ok": true,
            "preview_only": true,
            "dag_name": dag.name,
            "node_count": dag.nodes.len(),
            "elapsed_ms": d.elapsed_ms,
        });
        d
    } else {
        let dag_json = serde_json::to_string(&dag).map_err(|e| e.to_string())?;
        let bindings_json = volume_bindings
            .map(|v| v.to_string())
            .unwrap_or_else(|| "{}".into());
        let mut pmap = seis_ops::ParamMap::new();
        pmap.insert("dag_spec", seis_ops::ParamValue::String(dag_json));
        pmap.insert("volume_bindings", seis_ops::ParamValue::String(bindings_json));
        let mut req = seis_runtime::OperatorRequest::new("seis.dag.execute")
            .with_params(pmap)
            .with_backend_policy(policy)
            .activate(activate);
        if let Some(oname) = output_name {
            req = req.with_output_name(oname);
        }
        let op = catalog
            .resolve_operator("seis.dag.execute", policy)
            .map_err(|e| e.to_string())?;
        op.execute(&req, ws, ctx).map_err(|e| e.to_string())?
    };

    if let Some(pm) = &preview_meta
        && let Some(obj) = delta.report_json.as_object_mut()
    {
        obj.insert("path".into(), json!(pm.path));
        obj.insert("preview_probe".into(), serde_json::to_value(pm).unwrap_or(json!(null)));
    }
    Ok(delta)
}

fn parse_hex_rgba(raw: &str) -> Option<[f32; 4]> {
    let s = raw.trim().trim_start_matches('#');
    if s.len() == 6 {
        let r = u8::from_str_radix(&s[0..2], 16).ok()?;
        let g = u8::from_str_radix(&s[2..4], 16).ok()?;
        let b = u8::from_str_radix(&s[4..6], 16).ok()?;
        Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 0.92])
    } else if s.len() == 8 {
        let r = u8::from_str_radix(&s[0..2], 16).ok()?;
        let g = u8::from_str_radix(&s[2..4], 16).ok()?;
        let b = u8::from_str_radix(&s[4..6], 16).ok()?;
        let a = u8::from_str_radix(&s[6..8], 16).ok()?;
        Some([
            r as f32 / 255.0,
            g as f32 / 255.0,
            b as f32 / 255.0,
            a as f32 / 255.0,
        ])
    } else {
        None
    }
}

pub fn parse_op_category(s: &str) -> Option<seis_ops::OperatorCategory> {
    use seis_ops::OperatorCategory;
    match s.trim().to_ascii_lowercase().as_str() {
        "amplitude" | "amplitude_energy" => Some(OperatorCategory::AmplitudeEnergy),
        "frequency" | "frequency_waveform" => Some(OperatorCategory::FrequencyWaveform),
        "geometry" | "geometry_continuity" => Some(OperatorCategory::GeometryContinuity),
        "conditioning" | "denoise" | "filter" => Some(OperatorCategory::Conditioning),
        "structural" | "faults" => Some(OperatorCategory::Structural),
        "surface" | "horizon" | "horizons" => Some(OperatorCategory::Surface),
        "flattening" | "rgt" => Some(OperatorCategory::Flattening),
        "detection" | "geobodies" => Some(OperatorCategory::Detection),
        "ml" | "machine_learning" | "facies" | "pca" => Some(OperatorCategory::MachineLearning),
        "well" | "wells" | "well_logs" => Some(OperatorCategory::WellLogs),
        "qc" | "quality_control" => Some(OperatorCategory::QualityControl),
        "io" => Some(OperatorCategory::Io),
        "custom" | "mojo" | "plugin" => Some(OperatorCategory::Custom),
        _ => None,
    }
}

pub fn parse_backend_kind(s: &str) -> Option<seis_ops::BackendKind> {
    use seis_ops::BackendKind;
    match s.trim().to_ascii_lowercase().as_str() {
        "rust" | "rust_cpu" | "cpu" => Some(BackendKind::RustCpu),
        "wgpu" | "wgpu_compute" | "gpu" => Some(BackendKind::WgpuCompute),
        "mojo" | "mojo_cpu" => Some(BackendKind::MojoCpu),
        "mojo_gpu" => Some(BackendKind::MojoGpu),
        "subprocess" => Some(BackendKind::Subprocess),
        _ => None,
    }
}

pub fn parse_backend_policy(s: Option<&str>) -> seis_ops::BackendPolicy {
    use seis_ops::{BackendKind, BackendPolicy};
    match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("prefer_mojo") => BackendPolicy::PreferMojo,
        Some("prefer_gpu") => BackendPolicy::PreferGpu,
        Some("rust_cpu") => BackendPolicy::Force(BackendKind::RustCpu),
        Some("mojo_cpu") => BackendPolicy::Force(BackendKind::MojoCpu),
        Some("mojo_gpu") => BackendPolicy::Force(BackendKind::MojoGpu),
        Some("wgpu_compute") => BackendPolicy::Force(BackendKind::WgpuCompute),
        _ => BackendPolicy::AutoFastest,
    }
}

pub fn catalog_entry_to_json(entry: seis_ops::CatalogEntry) -> serde_json::Value {
    let params_schema = entry.descriptor.params_json_schema();
    let doc = entry.descriptor.effective_doc();
    json!({
        "id": entry.descriptor.id.as_str(),
        "name": entry.descriptor.name,
        "category": entry.descriptor.category.label(),
        "description": entry.descriptor.description,
        "execution": entry.descriptor.execution,
        "inputs": entry.descriptor.inputs,
        "outputs": entry.descriptor.outputs,
        "params_schema": params_schema,
        "aliases": entry.descriptor.aliases,
        "available_backends": entry.available_backends,
        "backend_labels": entry.backend_labels,
        "is_plugin": entry.is_plugin,
        "doc": doc,
    })
}

pub fn build_operator_request_from_json(
    catalog: &seis_runtime::RuntimeCatalog,
    operator_id: &str,
    inputs_json: Option<&serde_json::Value>,
    params_json: Option<&serde_json::Value>,
    output_name: Option<String>,
    activate: bool,
    backend_policy: Option<&str>,
) -> Result<seis_runtime::OperatorRequest, String> {
    let policy = parse_backend_policy(backend_policy);
    let op = catalog
        .resolve_operator(operator_id, policy)
        .map_err(|e| e.to_string())?;
    let desc = op.descriptor();
    let params = match params_json {
        Some(v) => seis_ops::ParamMap::from_json_validated(v, &desc.params)
            .map_err(|e| e.to_string())?,
        None => seis_ops::ParamMap::defaults_for(&desc.params),
    };
    let mut req = seis_runtime::OperatorRequest::new(desc.id.clone())
        .with_params(params)
        .activate(activate)
        .with_backend_policy(policy);
    if let Some(name) = output_name {
        req = req.with_output_name(name);
    }
    if let Some(obj) = inputs_json.and_then(|v| v.as_object()) {
        for (port_key, val) in obj {
            let port_kind = desc
                .inputs
                .iter()
                .find(|p| p.key == *port_key)
                .map(|p| p.kind);
            let binding = if let Some(id) = val.as_u64() {
                seis_runtime::InputBinding::Volume { id: id as usize }
            } else if let Some(s) = val.as_str() {
                match port_kind {
                    Some(seis_ops::PortKind::Horizon | seis_ops::PortKind::Grid2D) => {
                        seis_runtime::InputBinding::Horizon { name: s.to_string() }
                    }
                    Some(seis_ops::PortKind::FaultSet) => {
                        seis_runtime::InputBinding::Fault { name: s.to_string() }
                    }
                    Some(seis_ops::PortKind::Polygon) => {
                        seis_runtime::InputBinding::Polygon { name: s.to_string() }
                    }
                    Some(seis_ops::PortKind::Well) => {
                        seis_runtime::InputBinding::Well { name: s.to_string() }
                    }
                    _ => seis_runtime::InputBinding::VolumeName { name: s.to_string() },
                }
            } else {
                continue;
            };
            req = req.with_input(port_key.clone(), binding);
        }
    }
    Ok(req)
}

fn resolve_probe_horizon<'a>(
    horizons: &'a [Horizon3D],
    horizon_name: Option<&str>,
) -> Result<&'a Horizon3D, String> {
    if let Some(hn) = horizon_name {
        horizons
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(hn))
            .ok_or_else(|| format!("Horizon '{hn}' not found"))
    } else {
        horizons
            .iter()
            .find(|h| h.visible && h.pick_count() >= 4)
            .or_else(|| horizons.iter().find(|h| h.pick_count() >= 4))
            .or_else(|| horizons.first())
            .ok_or_else(|| "No horizons available".to_string())
    }
}

/// Bounded-RAM `64x64` column-streaming horizon attribute extractor (safe on multi-GB `.sbrk` cubes).
fn extract_horizon_attribute_streaming_store(
    store: &dyn VolumeStore,
    horizon: &Horizon3D,
    mode: HorizonAttrMode,
) -> seis_interp::HorizonAttributeMap {
    let s = store.survey();
    let n_il = horizon.n_il.min(s.n_il());
    let n_xl = horizon.n_xl.min(s.n_xl());
    let n_z = s.n_z().max(1);
    let hw = match mode {
        HorizonAttrMode::Amplitude => 1usize,
        HorizonAttrMode::RmsWindow { half_window }
        | HorizonAttrMode::MaxAbsWindow { half_window }
        | HorizonAttrMode::MeanPositive { half_window }
        | HorizonAttrMode::MaxPositive { half_window }
        | HorizonAttrMode::MinNegative { half_window }
        | HorizonAttrMode::ReflectionIntensity { half_window, .. } => half_window,
    };
    let mut vals = vec![f32::NAN; n_il * n_xl];
    let bdim = seis_io::DEFAULT_BRICK_DIM;

    for il0 in (0..n_il).step_by(bdim) {
        let il1 = (il0 + bdim).min(n_il);
        for xl0 in (0..n_xl).step_by(bdim) {
            let xl1 = (xl0 + bdim).min(n_xl);
            let mut z_lo = f32::INFINITY;
            let mut z_hi = f32::NEG_INFINITY;
            for il in il0..il1 {
                for xl in xl0..xl1 {
                    if let Some(zf) = horizon.get(il, xl) {
                        z_lo = z_lo.min(zf);
                        z_hi = z_hi.max(zf);
                    }
                }
            }
            if !z_lo.is_finite() {
                continue;
            }
            let zs = (z_lo.floor().max(0.0) as usize).saturating_sub(hw + 1);
            let ze = ((z_hi.ceil().max(0.0) as usize) + hw + 2).min(n_z);
            if ze <= zs {
                continue;
            }
            let brick = store.read_brick(TrcKeyZSampling {
                il_start: il0,
                il_end: il1,
                xl_start: xl0,
                xl_end: xl1,
                z_start: zs,
                z_end: ze,
            });
            let sub_nz = brick.layout.n_z;
            for li in 0..(il1 - il0) {
                let il = il0 + li;
                for lx in 0..(xl1 - xl0) {
                    let xl = xl0 + lx;
                    let Some(zf) = horizon.get(il, xl) else {
                        continue;
                    };
                    let trc = brick.trace(li, lx);
                    if trc.is_empty() {
                        continue;
                    }
                    let lz = (zf - zs as f32).clamp(0.0, (sub_nz - 1) as f32);
                    let out = match mode {
                        HorizonAttrMode::Amplitude => {
                            let i0 = lz.floor() as usize;
                            let i1 = (i0 + 1).min(sub_nz - 1);
                            let f = lz - i0 as f32;
                            trc[i0] * (1.0 - f) + trc[i1] * f
                        }
                        HorizonAttrMode::RmsWindow { half_window } => {
                            let zc = lz.round() as usize;
                            let lo = zc.saturating_sub(half_window);
                            let hi = (zc + half_window).min(sub_nz - 1);
                            let mut ss = 0.0f64;
                            let cnt = (hi - lo + 1).max(1);
                            for &v in &trc[lo..=hi] {
                                ss += (v as f64) * (v as f64);
                            }
                            (ss / cnt as f64).sqrt() as f32
                        }
                        _ => trc[lz.round() as usize],
                    };
                    vals[il * n_xl + xl] = out;
                }
            }
        }
    }
    seis_interp::HorizonAttributeMap::from_grid(
        format!("{} · {}", horizon.name, mode.label()),
        "amp",
        n_il,
        n_xl,
        vals,
        matches!(mode, HorizonAttrMode::Amplitude),
    )
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn project_geological_memory_roundtrips_dedupes_and_formats_prompt() {
        let mut mem = ProjectGeologicalMemory::default();
        let e1 = mem.add(
            "polarity",
            "SEG normal polarity: soft gas sand top is a strong trough",
            "user",
            Some(0.98),
        );
        let e2 = mem.add(
            "stratigraphy",
            "Top Chalk verified at ~1180 ms TWT in F02-1",
            "agent",
            Some(0.92),
        );
        // Case-insensitive duplicate updates existing entry instead of duplicating
        let e1_dup = mem.add(
            "polarity",
            "seg normal polarity: soft gas sand top is a strong trough",
            "user",
            Some(1.0),
        );
        assert_eq!(e1.id, e1_dup.id);
        assert_eq!(mem.entries.len(), 2);

        let json_str = serde_json::to_string_pretty(&mem).expect("serialize memory");
        let parsed: ProjectGeologicalMemory =
            serde_json::from_str(&json_str).expect("deserialize memory");
        assert_eq!(parsed, mem);

        let block = parsed.format_for_prompt(16).expect("prompt block");
        assert!(block.contains("ProjectGeologicalMemory"));
        assert!(block.contains("[#1 polarity]"));
        assert!(block.contains("Top Chalk verified"));

        assert!(mem.remove(e2.id));
        assert_eq!(mem.entries.len(), 1);
        assert_eq!(mem.clear(), 1);
        assert!(mem.format_for_prompt(16).is_none());
    }

    #[test]
    fn render_visual_probe_uses_ar_standard_for_sof_unfaulted_and_warps_geobodies_in_flattened_domain() {
        let (n_il, n_xl, n_z) = (16, 16, 48);
        let mut kernel = WorkspaceKernel::new_synthetic(&SyntheticConfig {
            n_il,
            n_xl,
            n_z,
            ..Default::default()
        });
        kernel.horizons.clear();
        kernel.faults.clear();
        kernel.wells.clear();
        kernel.polygons.clear();
        let survey = kernel.volumes.active().store.survey().clone();
        let base_store = Arc::clone(&kernel.volumes.active().store);

        let sof_id = kernel.volumes.upsert(
            "Seismic (SOF Diffused)",
            VolumeRole::Attribute,
            "RAM",
            "test",
            Arc::clone(&base_store),
        );
        // Monotonic RGT shifting z_orig = 30..=32 -> z_flat = 14..=16 (pure -16 offset)
        let mut rgt_b = seis_core::VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                for z in 0..n_z {
                    rgt_b.set(il, xl, z, (z as f32 - 16.0).max(0.0));
                }
            }
        }
        let _rgt_id = kernel.volumes.upsert(
            "Relative Geologic Time (RGT)",
            VolumeRole::RelativeGeologicTime,
            "RAM",
            "test",
            Arc::new(InMemoryVolume::new(survey.clone(), rgt_b)),
        );
        let flat_id = kernel.volumes.upsert(
            "Flattened Seismic (RGT)",
            VolumeRole::Flattened,
            "RAM",
            "test",
            base_store,
        );

        let mut voxels = Vec::new();
        for xl in 4..12 {
            for z in 30..=32 {
                voxels.push([8u32, xl as u32, z as u32]);
            }
        }
        kernel.geobodies.push(Geobody3D {
            id: 1,
            name: "ChannelBody".into(),
            color: [0.0, 1.0, 0.0, 1.0],
            visible: true,
            voxels: seis_core::VoxelRuns::from_voxels(voxels),
            bbox_min: [8, 4, 30],
            bbox_max: [8, 11, 32],
            centroid_grid: [8.0, 7.5, 31.0],
            peak_value: 1.0,
            mean_value: 1.0,
            snr: 5.0,
            gross_rock_volume_m3: 1000.0,
            provenance: "test".into(),
        });

        let p_sof = std::env::temp_dir().join("seistect_test_kernel_sof_cmap.png");
        let p_flat = std::env::temp_dir().join("seistect_test_kernel_flat_gb.png");

        let r_sof = kernel
            .execute(
                "test",
                AgentCommand::RenderVisualProbe {
                    kind: "inline".into(),
                    index: 8,
                    output_path: p_sof.to_string_lossy().into_owned(),
                    volume_id: Some(sof_id.0),
                    horizon_name: None,
                    x_curve: None,
                    y_curve: None,
                    preset: None,
                    view: None,
                    yaw_deg: None,
                    pitch_deg: None,
                    distance: None,
                    show_slices: None,
                    show_horizon_diff: None,
                },
            )
            .expect("SOF probe ok");
        assert_eq!(
            r_sof["colormap"].as_str(),
            Some("AR standard"),
            "SOF seismic probe must use AR standard colormap: {r_sof}"
        );

        let _r_flat = kernel
            .execute(
                "test",
                AgentCommand::RenderVisualProbe {
                    kind: "inline".into(),
                    index: 8,
                    output_path: p_flat.to_string_lossy().into_owned(),
                    volume_id: Some(flat_id.0),
                    horizon_name: None,
                    x_curve: None,
                    y_curve: None,
                    preset: None,
                    view: None,
                    yaw_deg: None,
                    pitch_deg: None,
                    distance: None,
                    show_slices: None,
                    show_horizon_diff: None,
                },
            )
            .expect("Flattened probe ok");

        let img = image::open(&p_flat).unwrap().to_rgba8();
        let plot_y0 = 34u32;
        let plot_h = img.height().saturating_sub(34 + 30);
        let mid_y = plot_y0 + plot_h / 2;
        let is_greenish =
            |px: [u8; 4]| px[1] > px[0].saturating_add(45) && px[1] > px[2].saturating_add(45);
        let mut upper_green = 0usize;
        let mut lower_green = 0usize;
        for y in plot_y0..(plot_y0 + plot_h) {
            for x in 64..(img.width().saturating_sub(96)) {
                if is_greenish(img.get_pixel(x, y).0) {
                    if y < mid_y {
                        upper_green += 1;
                    } else {
                        lower_green += 1;
                    }
                }
            }
        }
        assert!(
            upper_green > 20 && lower_green == 0,
            "Warped geobody must appear at flattened upper depth (upper={upper_green}, lower={lower_green})"
        );
        let _ = std::fs::remove_file(p_sof);
        let _ = std::fs::remove_file(p_flat);
    }
}
