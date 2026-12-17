use std::path::PathBuf;
use std::sync::Arc;

use seis_core::{ColormapPreset, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::volume::{VolumeStats, VolumeStore};

/// Storage backing for a registered volume inside a SeisTect project workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum VolumeBacking {
    /// Held completely in RAM (`InMemoryVolume`); ephemeral until persisted to `.sbrk`.
    #[default]
    Memory,
    /// Owned `64^3` `.sbrk` file stored inside `<project>/volumes/` and accessed via `mmap`.
    ProjectBricked { rel_path: String },
    /// Zero-copy external reference to an existing `.sbrk` file outside the project folder.
    LinkedBricked { path: PathBuf },
}

impl VolumeBacking {
    pub fn is_disk_backed(&self) -> bool {
        !matches!(self, Self::Memory)
    }

    pub fn project_rel_path(&self) -> Option<&str> {
        match self {
            Self::ProjectBricked { rel_path } => Some(rel_path.as_str()),
            _ => None,
        }
    }
}

/// Stable handle for a registered 3D seismic / geophysical volume in a multi-volume workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VolumeId(pub usize);

/// Physical / geophysical role of a volume in the Multi-Volume Registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VolumeRole {
    SeismicRaw,
    Flattened,
    RelativeGeologicTime,
    DipInline,
    DipCrossline,
    DipMagnitude,
    Azimuth,
    StructureCoherence,
    Attribute,
    FaultProbability,
    Custom,
}

impl VolumeRole {
    pub fn short_badge(self) -> &'static str {
        match self {
            Self::SeismicRaw => "RAW",
            Self::Flattened => "FLT",
            Self::RelativeGeologicTime => "RGT",
            Self::DipInline => "DIP-IL",
            Self::DipCrossline => "DIP-XL",
            Self::DipMagnitude => "DIP",
            Self::Azimuth => "AZI",
            Self::StructureCoherence => "COH",
            Self::Attribute => "ATTR",
            Self::FaultProbability => "FAULT",
            Self::Custom => "CUST",
        }
    }

    pub fn accent_hex(self) -> u32 {
        match self {
            Self::SeismicRaw => 0x3b82f6,
            Self::Flattened => 0x34d399,
            Self::RelativeGeologicTime => 0xf59e0b,
            Self::DipInline | Self::DipCrossline | Self::DipMagnitude => 0xa78bfa,
            Self::Azimuth => 0xec4899,
            Self::StructureCoherence => 0x22d3ee,
            Self::Attribute => 0x60a5fa,
            Self::FaultProbability => 0xf43f5e,
            Self::Custom => 0xfbbf24,
        }
    }

    pub fn default_colormap(self) -> ColormapPreset {
        match self {
            Self::SeismicRaw | Self::Flattened => ColormapPreset::SeismicRwb,
            Self::RelativeGeologicTime => ColormapPreset::Spectrum,
            Self::DipInline | Self::DipCrossline => ColormapPreset::SeismicRwb,
            Self::DipMagnitude | Self::Attribute | Self::FaultProbability => ColormapPreset::Turbo,
            Self::Azimuth => ColormapPreset::Spectrum,
            Self::StructureCoherence => ColormapPreset::Coherence,
            Self::Custom => ColormapPreset::Viridis,
        }
    }

    pub fn is_symmetric(self) -> bool {
        matches!(
            self,
            Self::SeismicRaw | Self::Flattened | Self::DipInline | Self::DipCrossline
        )
    }
}

/// Serializable metadata for a registered volume (safe for MCP/JSON provenance reports).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VolumeMeta {
    pub id: VolumeId,
    pub name: String,
    pub role: VolumeRole,
    pub storage_label: String,
    pub provenance: String,
    pub stats: VolumeStats,
    #[serde(default)]
    pub backing: VolumeBacking,
}

/// Thin zero-copy adapter so an `Arc<dyn VolumeStore>` can be passed anywhere a `Box<dyn VolumeStore>` is expected.
#[derive(Clone)]
pub struct SharedVolume(pub Arc<dyn VolumeStore>);

impl VolumeStore for SharedVolume {
    fn survey(&self) -> &SurvInfo {
        self.0.survey()
    }

    fn stats(&self) -> VolumeStats {
        self.0.stats()
    }

    fn read_brick(&self, sampling: TrcKeyZSampling) -> VolumeBrick {
        self.0.read_brick(sampling)
    }

    fn read_slice(&self, axis: SliceAxis, index: usize) -> SliceData {
        self.0.read_slice(axis, index)
    }

    fn read_slice_lod(&self, axis: SliceAxis, index: usize, lod_level: usize) -> SliceData {
        self.0.read_slice_lod(axis, index, lod_level)
    }

    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32> {
        self.0.read_trace(il, xl)
    }

    fn lod_count(&self) -> usize {
        self.0.lod_count()
    }

    fn read_brick_for_gpu_cloud(&self, max_voxels: usize) -> VolumeBrick {
        self.0.read_brick_for_gpu_cloud(max_voxels)
    }
}

/// Live entry inside a `VolumeRegistry`.
#[derive(Clone)]
pub struct VolumeEntry {
    pub meta: VolumeMeta,
    pub store: Arc<dyn VolumeStore>,
}

impl VolumeEntry {
    /// Uncompressed `f32` cube size in bytes (`n_il * n_xl * n_z * 4`).
    pub fn cube_bytes(&self) -> u64 {
        let s = self.store.survey();
        (s.n_il() as u64)
            .saturating_mul(s.n_xl() as u64)
            .saturating_mul(s.n_z() as u64)
            .saturating_mul(4)
    }

    /// Estimated resident heap RAM in bytes (`cube_bytes` for RAM volumes, `0` for `mmap` disk volumes).
    pub fn estimated_ram_bytes(&self) -> u64 {
        match self.meta.backing {
            VolumeBacking::Memory => self.cube_bytes(),
            VolumeBacking::ProjectBricked { .. } | VolumeBacking::LinkedBricked { .. } => 0,
        }
    }
}

/// Multi-volume workspace registry holding Raw Seismic, Flattened, RGT, Dip/Azimuth,
/// Coherence, Attribute, and Custom Mojo volumes simultaneously.
pub struct VolumeRegistry {
    entries: Vec<VolumeEntry>,
    active_id: VolumeId,
    next_id: usize,
}

impl VolumeRegistry {
    pub fn new(
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> Self {
        Self::new_with_backing(
            name,
            role,
            storage_label,
            provenance,
            VolumeBacking::Memory,
            store,
        )
    }

    pub fn new_with_backing(
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> Self {
        let id = VolumeId(0);
        let stats = store.stats();
        let entry = VolumeEntry {
            meta: VolumeMeta {
                id,
                name: name.into(),
                role,
                storage_label: storage_label.into(),
                provenance: provenance.into(),
                stats,
                backing,
            },
            store,
        };
        Self {
            entries: vec![entry],
            active_id: id,
            next_id: 1,
        }
    }

    /// Register a new derived or imported volume into the workspace and return its `VolumeId`.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        self.register_with_backing(
            name,
            role,
            storage_label,
            provenance,
            VolumeBacking::Memory,
            store,
        )
    }

    /// Register a new volume with explicit storage backing (`Memory`, `ProjectBricked`, `LinkedBricked`).
    pub fn register_with_backing(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        let id = VolumeId(self.next_id);
        self.next_id += 1;
        let stats = store.stats();
        self.entries.push(VolumeEntry {
            meta: VolumeMeta {
                id,
                name: name.into(),
                role,
                storage_label: storage_label.into(),
                provenance: provenance.into(),
                stats,
                backing,
            },
            store,
        });
        id
    }

    /// Insert a volume with an explicit preserved `VolumeId` (used when restoring a saved project).
    pub fn insert_restored(
        &mut self,
        id: VolumeId,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) {
        let stats = store.stats();
        self.entries.retain(|e| e.meta.id != id);
        self.entries.push(VolumeEntry {
            meta: VolumeMeta {
                id,
                name: name.into(),
                role,
                storage_label: storage_label.into(),
                provenance: provenance.into(),
                stats,
                backing,
            },
            store,
        });
        self.next_id = self.next_id.max(id.0 + 1);
    }

    /// Update an existing volume with the same `(name, role)` or register a new one if absent.
    pub fn upsert(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        self.upsert_with_backing(
            name,
            role,
            storage_label,
            provenance,
            VolumeBacking::Memory,
            store,
        )
    }

    /// Update an existing volume with the same `(name, role)` (returning any previous backing)
    /// or register a new one with explicit storage backing.
    pub fn upsert_with_backing(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        let name_str = name.into();
        let storage_str = storage_label.into();
        let prov_str = provenance.into();
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.meta.role == role && e.meta.name == name_str)
        {
            existing.meta.storage_label = storage_str;
            existing.meta.provenance = prov_str;
            existing.meta.stats = store.stats();
            existing.meta.backing = backing;
            existing.store = store;
            return existing.meta.id;
        }
        self.register_with_backing(name_str, role, storage_str, prov_str, backing, store)
    }

    /// Reset the registry around a newly loaded primary survey volume.
    pub fn reset_primary(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        self.reset_primary_with_backing(
            name,
            role,
            storage_label,
            provenance,
            VolumeBacking::Memory,
            store,
        )
    }

    pub fn reset_primary_with_backing(
        &mut self,
        name: impl Into<String>,
        role: VolumeRole,
        storage_label: impl Into<String>,
        provenance: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> VolumeId {
        let id = VolumeId(0);
        let stats = store.stats();
        self.entries.clear();
        self.entries.push(VolumeEntry {
            meta: VolumeMeta {
                id,
                name: name.into(),
                role,
                storage_label: storage_label.into(),
                provenance: provenance.into(),
                stats,
                backing,
            },
            store,
        });
        self.active_id = id;
        self.next_id = 1;
        id
    }

    /// Replace the backing store and storage label of an existing registered volume in place.
    pub fn replace_store(
        &mut self,
        id: VolumeId,
        storage_label: impl Into<String>,
        store: Arc<dyn VolumeStore>,
    ) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.meta.id == id) {
            entry.meta.storage_label = storage_label.into();
            entry.meta.stats = store.stats();
            entry.store = store;
            true
        } else {
            false
        }
    }

    /// Replace store, storage label, and backing mode atomically; returns the old backing if found.
    pub fn replace_store_with_backing(
        &mut self,
        id: VolumeId,
        storage_label: impl Into<String>,
        backing: VolumeBacking,
        store: Arc<dyn VolumeStore>,
    ) -> Option<VolumeBacking> {
        let entry = self.entries.iter_mut().find(|e| e.meta.id == id)?;
        entry.meta.storage_label = storage_label.into();
        entry.meta.stats = store.stats();
        entry.store = store;
        Some(std::mem::replace(&mut entry.meta.backing, backing))
    }

    /// Update only the `VolumeBacking` metadata of an entry (e.g. after moving a scratch file).
    pub fn set_backing(&mut self, id: VolumeId, backing: VolumeBacking) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.meta.id == id) {
            entry.meta.backing = backing;
            true
        } else {
            false
        }
    }

    /// Total estimated resident RAM bytes across all RAM-backed volumes in the registry.
    pub fn total_ram_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.estimated_ram_bytes()).sum()
    }

    /// Estimated resident RAM bytes across derived (non-primary) RAM-backed volumes.
    pub fn derived_ram_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.meta.id != VolumeId(0))
            .map(|e| e.estimated_ram_bytes())
            .sum()
    }

    /// Return the next `VolumeId` that will be assigned on `register`.
    pub fn next_volume_id(&self) -> usize {
        self.next_id
    }

    /// Rename a registered volume by ID.
    pub fn rename(&mut self, id: VolumeId, new_name: impl Into<String>) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.meta.id == id) {
            entry.meta.name = new_name.into();
            true
        } else {
            false
        }
    }

    pub fn entries(&self) -> &[VolumeEntry] {
        &self.entries
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn active_id(&self) -> VolumeId {
        self.active_id
    }

    pub fn active(&self) -> &VolumeEntry {
        self.get(self.active_id)
            .unwrap_or_else(|| &self.entries[0])
    }

    pub fn active_store(&self) -> &dyn VolumeStore {
        self.active().store.as_ref()
    }

    pub fn active_shared(&self) -> SharedVolume {
        SharedVolume(self.active().store.clone())
    }

    pub fn set_active(&mut self, id: VolumeId) -> bool {
        if self.entries.iter().any(|e| e.meta.id == id) {
            self.active_id = id;
            true
        } else {
            false
        }
    }

    pub fn get(&self, id: VolumeId) -> Option<&VolumeEntry> {
        self.entries.iter().find(|e| e.meta.id == id)
    }

    pub fn get_by_role(&self, role: VolumeRole) -> Option<&VolumeEntry> {
        self.entries.iter().find(|e| e.meta.role == role)
    }

    pub fn get_by_name(&self, name: &str) -> Option<&VolumeEntry> {
        self.entries
            .iter()
            .find(|e| e.meta.name.eq_ignore_ascii_case(name))
    }

    pub fn primary_raw(&self) -> &VolumeEntry {
        self.get_by_role(VolumeRole::SeismicRaw)
            .unwrap_or_else(|| &self.entries[0])
    }

    pub fn remove(&mut self, id: VolumeId) -> bool {
        if self.entries.len() <= 1 {
            return false;
        }
        let before = self.entries.len();
        self.entries.retain(|e| e.meta.id != id);
        if self.entries.len() < before {
            if self.active_id == id {
                self.active_id = self.entries[0].meta.id;
            }
            true
        } else {
            false
        }
    }

    /// Read the full 3D `VolumeBrick` of a registered volume.
    pub fn read_full_brick(&self, id: VolumeId) -> Option<VolumeBrick> {
        let entry = self.get(id)?;
        let s = entry.store.survey();
        Some(entry.store.read_brick(TrcKeyZSampling::full(s)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{SyntheticConfig, generate_synthetic_volume};
    use crate::volume::InMemoryVolume;

    #[test]
    fn registry_tracks_multiple_volumes_and_roles() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 32,
            ..Default::default()
        });
        let survey = vol.survey().clone();
        let raw_arc: Arc<dyn VolumeStore> = Arc::new(vol);
        let mut reg = VolumeRegistry::new(
            "Raw Seismic",
            VolumeRole::SeismicRaw,
            "RAM",
            "synthetic",
            raw_arc.clone(),
        );
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.active_id(), VolumeId(0));

        let rgt_brick = VolumeBrick::zeros(survey.n_il(), survey.n_xl(), survey.n_z());
        let rgt_id = reg.register(
            "RGT (Geo-Time)",
            VolumeRole::RelativeGeologicTime,
            "RAM",
            "flattener",
            Arc::new(InMemoryVolume::new(survey, rgt_brick)),
        );
        assert_eq!(reg.len(), 2);
        assert!(reg.get_by_role(VolumeRole::RelativeGeologicTime).is_some());
        assert!(reg.set_active(rgt_id));
        assert_eq!(reg.active().meta.role, VolumeRole::RelativeGeologicTime);
        assert_eq!(reg.primary_raw().meta.id, VolumeId(0));
    }
}
