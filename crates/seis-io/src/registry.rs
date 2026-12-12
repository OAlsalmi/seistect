use std::sync::Arc;

use seis_core::{ColormapPreset, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick};
use serde::{Deserialize, Serialize};

use crate::volume::{VolumeStats, VolumeStore};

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

    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32> {
        self.0.read_trace(il, xl)
    }
}

/// Live entry inside a `VolumeRegistry`.
#[derive(Clone)]
pub struct VolumeEntry {
    pub meta: VolumeMeta,
    pub store: Arc<dyn VolumeStore>,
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
            },
            store,
        });
        id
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
            existing.store = store;
            return existing.meta.id;
        }
        self.register(name_str, role, storage_str, prov_str, store)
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
