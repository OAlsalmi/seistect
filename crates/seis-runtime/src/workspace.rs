use std::path::PathBuf;
use std::sync::Arc;

use seis_core::{ColormapPreset, SurvInfo};
use seis_interp::{
    FaultSurface, Geobody3D, GeologicalHypothesis, GeologicalStructure, GeologicalSynthesis,
    Horizon3D, HorizonOracleReport, PointSet3D, Polygon3D, RgtOracleReport, WellBore,
    WellTieReport,
};
use seis_io::{VolumeEntry, VolumeId, VolumeRegistry, VolumeRole, VolumeStore};
use seis_ops::{OperatorId, SafetyTier, StreamedVolumeOutput};

/// Cheap, immutable snapshot of workspace objects safe to ship to any background worker thread
/// without holding UI locks.
#[derive(Clone)]
pub struct WorkspaceReadView {
    pub survey: SurvInfo,
    pub active_volume_id: VolumeId,
    pub primary_raw_volume_id: VolumeId,
    pub volumes: Vec<VolumeEntry>,
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub polygons: Vec<Polygon3D>,
    pub point_sets: Vec<PointSet3D>,
    pub wells: Vec<WellBore>,
    pub geobodies: Vec<Geobody3D>,
    pub structures: Vec<GeologicalStructure>,
    pub active_horizon: usize,
    pub active_fault: usize,
}

impl WorkspaceReadView {
    pub fn from_registry_and_interp(
        volumes_reg: &VolumeRegistry,
        horizons: Vec<Horizon3D>,
        faults: Vec<FaultSurface>,
        polygons: Vec<Polygon3D>,
        wells: Vec<WellBore>,
        geobodies: Vec<Geobody3D>,
        active_horizon: usize,
        active_fault: usize,
    ) -> Self {
        let active = volumes_reg.active();
        let primary_raw = volumes_reg.primary_raw();
        Self {
            survey: active.store.survey().clone(),
            active_volume_id: active.meta.id,
            primary_raw_volume_id: primary_raw.meta.id,
            volumes: volumes_reg.entries().to_vec(),
            horizons,
            faults,
            polygons,
            point_sets: Vec::new(),
            wells,
            geobodies,
            structures: Vec::new(),
            active_horizon,
            active_fault,
        }
    }

    pub fn with_structures(mut self, structures: Vec<GeologicalStructure>) -> Self {
        self.structures = structures;
        self
    }

    pub fn with_point_sets(mut self, point_sets: Vec<PointSet3D>) -> Self {
        self.point_sets = point_sets;
        self
    }

    pub fn next_structure_id(&self) -> usize {
        self.structures.iter().map(|s| s.id).max().unwrap_or(0) + 1
    }

    pub fn next_geobody_id(&self) -> usize {
        self.geobodies.iter().map(|g| g.id).max().unwrap_or(0) + 1
    }

    pub fn volume_by_id(&self, id: VolumeId) -> Option<&VolumeEntry> {
        self.volumes.iter().find(|e| e.meta.id == id)
    }

    pub fn active_volume(&self) -> Option<&VolumeEntry> {
        self.volume_by_id(self.active_volume_id)
            .or_else(|| self.volumes.first())
    }

    pub fn primary_raw_volume(&self) -> Option<&VolumeEntry> {
        self.volume_by_id(self.primary_raw_volume_id)
            .or_else(|| self.volumes.first())
    }

    pub fn volume_by_role(&self, role: VolumeRole) -> Option<&VolumeEntry> {
        self.volumes.iter().find(|e| e.meta.role == role)
    }

    /// Most recently registered volume matching `role`.
    pub fn latest_volume_by_role(&self, role: VolumeRole) -> Option<&VolumeEntry> {
        self.volumes.iter().rev().find(|e| e.meta.role == role)
    }

    /// Resolve the RGT volume paired with `vol_id` (matching methodology/name/provenance before
    /// falling back to the latest RGT volume).
    pub fn paired_rgt_for(&self, vol_id: VolumeId) -> Option<&VolumeEntry> {
        seis_io::find_paired_rgt_in(&self.volumes, vol_id)
    }

    /// Resolve the Flattened volume paired with `rgt_id` (falls back to the latest Flattened volume).
    pub fn paired_flattened_for(&self, rgt_id: VolumeId) -> Option<&VolumeEntry> {
        seis_io::find_paired_flattened_in(&self.volumes, rgt_id)
    }

    pub fn volume_by_name(&self, name: &str) -> Option<&VolumeEntry> {
        self.volumes
            .iter()
            .find(|e| e.meta.name.eq_ignore_ascii_case(name))
    }

    pub fn horizon_by_name(&self, name: &str) -> Option<&Horizon3D> {
        self.horizons
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
    }

    pub fn active_horizon_ref(&self) -> Option<&Horizon3D> {
        self.horizons
            .get(self.active_horizon)
            .or_else(|| self.horizons.first())
    }

    pub fn fault_by_name(&self, name: &str) -> Option<&FaultSurface> {
        self.faults
            .iter()
            .find(|f| f.name.eq_ignore_ascii_case(name))
    }

    pub fn well_by_name(&self, name: &str) -> Option<&WellBore> {
        self.wells
            .iter()
            .find(|w| w.name.eq_ignore_ascii_case(name))
    }

    pub fn polygon_by_name(&self, name: &str) -> Option<&Polygon3D> {
        self.polygons
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }
}

/// Derived 3D volume ready to be committed into [`VolumeRegistry`] on the main thread.
pub struct DeltaVolumeOutput {
    pub port_key: String,
    pub name: String,
    pub role: VolumeRole,
    pub storage_label: String,
    pub provenance: String,
    pub store: Arc<dyn VolumeStore>,
    pub sbrk_path: Option<PathBuf>,
    pub default_colormap: ColormapPreset,
    pub symmetric: bool,
}

impl From<StreamedVolumeOutput> for DeltaVolumeOutput {
    fn from(s: StreamedVolumeOutput) -> Self {
        Self {
            port_key: s.port_key,
            name: s.name,
            role: s.role,
            storage_label: s.storage_label,
            provenance: s.provenance,
            store: s.store,
            sbrk_path: s.sbrk_path,
            default_colormap: s.colormap,
            symmetric: s.symmetric,
        }
    }
}

/// Optional UI focus / selection hints applied atomically alongside a [`WorkspaceDelta`].
#[derive(Debug, Clone, Default)]
pub struct UiCommitHints {
    /// If `Some(i)`, select `upsert_volumes[i]` as the active volume after commit.
    pub activate_volume_index: Option<usize>,
    /// Fallback: if `activate_volume_index` is `None`, activate first output matching this role.
    pub activate_volume_role: Option<VolumeRole>,
    /// Optional horizon name to make active in the Interpretation inspector.
    pub select_horizon_name: Option<String>,
    /// Optional 3D grid focus `(il, xl, z)`.
    pub focus_grid: Option<[usize; 3]>,
    /// Optional human-readable toast / status override.
    pub toast_message: Option<String>,
    /// Optional canvas HUD completion badge text.
    pub canvas_summary: Option<String>,
    /// Optional: open/focus a Wheeler Chronostratigraphic tab after commit.
    pub open_wheeler_tab: bool,
    /// Optional: make newly upserted faults/geobodies/polygons visible in the active tab.
    pub reveal_new_interp_objects: bool,
}

/// Atomic commit bundle returned by every Tier-1 or Tier-2 [`crate::Operator`] execution.
///
/// Worker threads NEVER mutate `SeisWorkstation` or `WorkspaceKernel` directly; instead they
/// return a `WorkspaceDelta` that is committed atomically in one central place with automatic
/// Undo checkpointing, derived `dirty_*` render invalidation, provenance logging, and MCP replies.
pub struct WorkspaceDelta {
    pub operator_id: OperatorId,
    pub operator_label: String,
    pub safety_tier: SafetyTier,
    pub upsert_volumes: Vec<DeltaVolumeOutput>,
    pub upsert_horizons: Vec<Horizon3D>,
    pub upsert_faults: Vec<FaultSurface>,
    pub upsert_polygons: Vec<Polygon3D>,
    pub upsert_point_sets: Vec<PointSet3D>,
    pub upsert_wells: Vec<WellBore>,
    pub replace_geobodies: Option<Vec<Geobody3D>>,
    pub upsert_geobodies: Vec<Geobody3D>,
    pub replace_hypotheses: Option<Vec<GeologicalHypothesis>>,
    pub upsert_hypotheses: Vec<GeologicalHypothesis>,
    pub upsert_structures: Vec<GeologicalStructure>,
    pub update_synthesis: Option<GeologicalSynthesis>,
    pub horizon_oracle: Option<HorizonOracleReport>,
    pub well_tie_oracle: Option<WellTieReport>,
    pub rgt_oracle: Option<RgtOracleReport>,
    pub ui_hints: UiCommitHints,
    pub report_json: serde_json::Value,
    pub provenance_summary: String,
    pub elapsed_ms: f32,
}

impl WorkspaceDelta {
    pub fn empty(
        operator_id: OperatorId,
        operator_label: impl Into<String>,
        safety_tier: SafetyTier,
    ) -> Self {
        Self {
            operator_id,
            operator_label: operator_label.into(),
            safety_tier,
            upsert_volumes: Vec::new(),
            upsert_horizons: Vec::new(),
            upsert_faults: Vec::new(),
            upsert_polygons: Vec::new(),
            upsert_point_sets: Vec::new(),
            upsert_wells: Vec::new(),
            replace_geobodies: None,
            upsert_geobodies: Vec::new(),
            replace_hypotheses: None,
            upsert_hypotheses: Vec::new(),
            upsert_structures: Vec::new(),
            update_synthesis: None,
            horizon_oracle: None,
            well_tie_oracle: None,
            rgt_oracle: None,
            ui_hints: UiCommitHints::default(),
            report_json: serde_json::json!({ "ok": true }),
            provenance_summary: String::new(),
            elapsed_ms: 0.0,
        }
    }

    pub fn has_volume_changes(&self) -> bool {
        !self.upsert_volumes.is_empty()
    }

    pub fn has_horizon_changes(&self) -> bool {
        !self.upsert_horizons.is_empty()
    }

    pub fn has_fault_changes(&self) -> bool {
        !self.upsert_faults.is_empty()
    }

    pub fn has_polygon_changes(&self) -> bool {
        !self.upsert_polygons.is_empty()
    }

    pub fn has_point_set_changes(&self) -> bool {
        !self.upsert_point_sets.is_empty()
    }

    pub fn has_well_changes(&self) -> bool {
        !self.upsert_wells.is_empty()
    }

    pub fn has_geobody_changes(&self) -> bool {
        self.replace_geobodies.is_some() || !self.upsert_geobodies.is_empty()
    }

    pub fn has_hypothesis_changes(&self) -> bool {
        self.replace_hypotheses.is_some() || !self.upsert_hypotheses.is_empty()
    }

    pub fn has_structure_changes(&self) -> bool {
        !self.upsert_structures.is_empty() || self.update_synthesis.is_some()
    }

    pub fn has_any_domain_mutation(&self) -> bool {
        self.has_volume_changes()
            || self.has_horizon_changes()
            || self.has_fault_changes()
            || self.has_polygon_changes()
            || self.has_point_set_changes()
            || self.has_well_changes()
            || self.has_geobody_changes()
            || self.has_hypothesis_changes()
            || self.has_structure_changes()
    }

    pub fn needs_undo_snapshot(&self) -> bool {
        matches!(
            self.safety_tier,
            SafetyTier::InterpretationEdit | SafetyTier::DestructiveOrDisk
        ) && (self.has_horizon_changes()
            || self.has_fault_changes()
            || self.has_polygon_changes()
            || self.has_point_set_changes()
            || self.has_well_changes()
            || self.has_geobody_changes()
            || self.has_hypothesis_changes()
            || self.has_structure_changes())
    }
}
