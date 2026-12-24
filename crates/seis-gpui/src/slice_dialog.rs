use std::sync::Arc;

use seis_attrib::AttributeKind;
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData, SurvInfo};
use seis_io::{VolumeId, VolumeRole};
use serde::{Deserialize, Serialize};

use crate::state::{SeisWorkstation, TreeSelection};

/// Georeferenced subsurface data source displayed on a 3D slice object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SliceSource {
    Volume {
        volume_id: VolumeId,
        attribute: AttributeKind,
    },
    Geobody {
        geobody_idx: usize,
    },
}

/// First-class user-added georeferenced 3D slice object displayed in the Layers Rail & 3D scene.
#[derive(Debug, Clone)]
pub struct SceneSliceObject {
    pub id: u64,
    pub name: String,
    pub axis: SliceAxis,
    pub index: usize,
    pub source: SliceSource,
    pub mapper: ColorMapper,
    pub visible: bool,
    pub data: Arc<SliceData>,
    pub border_color: [f32; 4],
}

pub fn default_border_for_axis(axis: SliceAxis, seq: u64) -> [f32; 4] {
    let shift = ((seq % 4) as f32) * 0.06;
    match axis {
        SliceAxis::Inline => [0.98, (0.48 + shift).min(0.9), 0.28, 1.0],
        SliceAxis::Crossline => [0.22, 0.90, (0.58 + shift).min(0.95), 1.0],
        SliceAxis::ZSlice => [0.34, (0.72 + shift).min(0.95), 1.0, 1.0],
    }
}

pub fn recommended_colormap_for_source(
    role: Option<VolumeRole>,
    attr: &AttributeKind,
    is_geobody: bool,
) -> ColormapPreset {
    if is_geobody {
        return ColormapPreset::Spectrum;
    }
    if !matches!(attr, AttributeKind::RawAmplitude) {
        return attr.default_colormap();
    }
    role.map(|r| r.default_colormap())
        .unwrap_or(ColormapPreset::SeismicRwb)
}

pub fn slice_coord_label(survey: &SurvInfo, axis: SliceAxis, index: usize) -> String {
    match axis {
        SliceAxis::Inline => format!("IL {}", survey.inline.value_at(index)),
        SliceAxis::Crossline => format!("XL {}", survey.crossline.value_at(index)),
        SliceAxis::ZSlice => format!(
            "Z {:.0}{}",
            survey.z.value_at(index),
            survey.z_domain.unit_label()
        ),
    }
}

impl SeisWorkstation {
    /// Immediately add a clean georeferenced 3D slice at `index` (or offset 20% from the primary
    /// slice), replacing the legacy 1,334-line modal form with zero-friction direct manipulation.
    pub fn open_add_slice_dialog(&mut self, axis: SliceAxis, index: Option<usize>) {
        let max_idx = self.slice_max_index(axis);
        let default_idx = index
            .unwrap_or_else(|| {
                let base = self.slice_index(axis);
                let offset = (max_idx / 5).max(1);
                if base + offset <= max_idx {
                    base + offset
                } else {
                    base.saturating_sub(offset)
                }
            })
            .min(max_idx);
        let vol_id = self.volumes.active_id();
        self.add_extra_slice_object(
            axis,
            default_idx,
            SliceSource::Volume {
                volume_id: vol_id,
                attribute: AttributeKind::RawAmplitude,
            },
            None,
            None,
        );
    }

    pub fn compute_slice_data_for_source(
        &mut self,
        source: &SliceSource,
        axis: SliceAxis,
        index: usize,
    ) -> SliceData {
        match source {
            SliceSource::Volume {
                volume_id,
                attribute,
            } => {
                let entry = self
                    .volumes
                    .get(*volume_id)
                    .cloned()
                    .unwrap_or_else(|| self.volumes.active().clone());
                let max_idx = match axis {
                    SliceAxis::Inline => entry.store.survey().n_il().saturating_sub(1),
                    SliceAxis::Crossline => entry.store.survey().n_xl().saturating_sub(1),
                    SliceAxis::ZSlice => entry.store.survey().n_z().saturating_sub(1),
                };
                let clamped = index.min(max_idx);
                if matches!(attribute, AttributeKind::RawAmplitude) {
                    entry.store.read_slice(axis, clamped)
                } else {
                    self.eval_live_attribute_slice(&entry.store, attribute, axis, clamped)
                }
            }
            SliceSource::Geobody { geobody_idx } => {
                let s = self.volume.survey();
                let (w, h) = match axis {
                    SliceAxis::Inline => (s.n_xl(), s.n_z()),
                    SliceAxis::Crossline => (s.n_il(), s.n_z()),
                    SliceAxis::ZSlice => (s.n_xl(), s.n_il()),
                };
                let mut vals = vec![0.0f32; w * h];
                if let Some(gb) = self.geobodies.get(*geobody_idx) {
                    for [il_u, xl_u, z_u] in &gb.voxels {
                        let il = il_u as usize;
                        let xl = xl_u as usize;
                        let z = z_u as usize;
                        match axis {
                            SliceAxis::Inline if il == index && xl < w && z < h => {
                                vals[z * w + xl] = 1.0;
                            }
                            SliceAxis::Crossline if xl == index && il < w && z < h => {
                                vals[z * w + il] = 1.0;
                            }
                            SliceAxis::ZSlice if z == index && xl < w && il < h => {
                                vals[il * w + xl] = 1.0;
                            }
                            _ => {}
                        }
                    }
                }
                SliceData::new(axis, index, w, h, vals)
            }
        }
    }

    pub fn auto_mapper_for_slice(
        &self,
        source: &SliceSource,
        data: &SliceData,
        preset: ColormapPreset,
    ) -> ColorMapper {
        let mut mapper = ColorMapper {
            preset,
            ..ColorMapper::default()
        };
        let is_sym = match source {
            SliceSource::Geobody { .. } => false,
            SliceSource::Volume {
                volume_id,
                attribute,
            } => {
                if !matches!(attribute, AttributeKind::RawAmplitude) {
                    attribute.is_symmetric()
                } else {
                    match self.volumes.get(*volume_id).map(|v| v.meta.role) {
                        Some(
                            VolumeRole::StructureCoherence
                            | VolumeRole::RelativeGeologicTime
                            | VolumeRole::FaultProbability
                            | VolumeRole::DipMagnitude,
                        ) => false,
                        Some(VolumeRole::Attribute) => data.min < -1e-4 && data.max > 1e-4,
                        _ => true,
                    }
                }
            }
        };
        if matches!(source, SliceSource::Geobody { .. }) {
            mapper.symmetric = false;
            mapper.clip_min = 0.0;
            mapper.clip_max = 1.0;
        } else if is_sym {
            let b = data.p98_abs.max(1e-5);
            mapper.symmetric = true;
            mapper.clip_min = -b;
            mapper.clip_max = b;
        } else {
            mapper.symmetric = false;
            mapper.clip_min = data.min;
            mapper.clip_max = data.max.max(data.min + 1e-5);
        }
        mapper
    }

    pub fn add_extra_slice_object(
        &mut self,
        axis: SliceAxis,
        index: usize,
        source: SliceSource,
        colormap: Option<ColormapPreset>,
        name: Option<String>,
    ) -> u64 {
        let t0 = std::time::Instant::now();
        let clamped = index.min(self.slice_max_index(axis));
        let data = Arc::new(self.compute_slice_data_for_source(&source, axis, clamped));
        let slice_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let preset = colormap.unwrap_or_else(|| match &source {
            SliceSource::Geobody { .. } => {
                recommended_colormap_for_source(None, &AttributeKind::RawAmplitude, true)
            }
            SliceSource::Volume {
                volume_id,
                attribute,
            } => {
                let role = self.volumes.get(*volume_id).map(|v| v.meta.role);
                recommended_colormap_for_source(role, attribute, false)
            }
        });
        let mapper = self.auto_mapper_for_slice(&source, &data, preset);

        let id = self.next_extra_slice_id;
        self.next_extra_slice_id += 1;

        let final_name = name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let coord = slice_coord_label(self.volume.survey(), axis, clamped);
                match &source {
                    SliceSource::Geobody { geobody_idx } => {
                        let gname = self
                            .geobodies
                            .get(*geobody_idx)
                            .map(|g| g.name.as_str())
                            .unwrap_or("Geobody");
                        format!("{coord} · {gname}")
                    }
                    SliceSource::Volume {
                        volume_id,
                        attribute,
                    } => {
                        let vname = self
                            .volumes
                            .get(*volume_id)
                            .map(|v| v.meta.name.clone())
                            .unwrap_or_else(|| "Volume".into());
                        if matches!(attribute, AttributeKind::RawAmplitude) {
                            format!("{coord} · {vname}")
                        } else {
                            format!("{coord} · {}", attribute.display_name())
                        }
                    }
                }
            });

        let border_color = default_border_for_axis(axis, id);
        self.extra_slices.push(SceneSliceObject {
            id,
            name: final_name.clone(),
            axis,
            index: clamped,
            source,
            mapper,
            visible: true,
            data,
            border_color,
        });

        self.normalize_all_window_vis();
        self.selected_node = TreeSelection::ExtraSlice(id);
        self.dirty_extra_slices = true;
        self.dirty_frame = true;
        self.record_compute_duration(format!("Slice {}", axis.label()), slice_ms);
        self.status_msg = format!(
            "Added slice '{}' ({slice_ms:.1} ms) — drag directly in 3D to slide",
            final_name
        );
        id
    }

    pub fn set_extra_slice_index(&mut self, id: u64, idx: usize) {
        let Some(pos) = self.extra_slices.iter().position(|s| s.id == id) else {
            return;
        };
        let axis = self.extra_slices[pos].axis;
        let clamped = idx.min(self.slice_max_index(axis));
        if self.extra_slices[pos].index == clamped {
            return;
        }
        let source = self.extra_slices[pos].source.clone();
        let data = Arc::new(self.compute_slice_data_for_source(&source, axis, clamped));
        let old_coord = slice_coord_label(self.volume.survey(), axis, self.extra_slices[pos].index);
        let new_coord = slice_coord_label(self.volume.survey(), axis, clamped);
        if let Some(sl) = self.extra_slices.get_mut(pos) {
            sl.index = clamped;
            sl.data = data;
            if sl.name.starts_with(&old_coord) {
                sl.name = format!("{new_coord}{}", &sl.name[old_coord.len()..]);
            }
        }
        self.dirty_extra_slices = true;
        self.dirty_frame = true;
    }

    pub fn nudge_extra_slice(&mut self, id: u64, delta: isize) {
        if let Some(sl) = self.extra_slices.iter().find(|s| s.id == id) {
            let max = self.slice_max_index(sl.axis) as isize;
            let next = (sl.index as isize + delta).clamp(0, max) as usize;
            self.set_extra_slice_index(id, next);
        }
    }

    pub fn remove_extra_slice(&mut self, id: u64) {
        if let Some(pos) = self.extra_slices.iter().position(|s| s.id == id) {
            let removed = self.extra_slices.remove(pos);
            for tab in &mut self.viz_tabs {
                if pos < tab.vis.extra_slices.len() {
                    tab.vis.extra_slices.remove(pos);
                }
            }
            if self.selected_node == TreeSelection::ExtraSlice(id) {
                self.selected_node = TreeSelection::Survey;
            }
            if self.hovered_slice == Some(seis_render::SliceRef::Extra(id)) {
                self.hovered_slice = None;
                self.hovered_hit = None;
            }
            self.dirty_extra_slices = true;
            self.dirty_frame = true;
            self.status_msg = format!("Removed slice '{}'", removed.name);
        }
    }

    pub fn cycle_extra_slice_colormap(&mut self, id: u64) {
        if let Some(sl) = self.extra_slices.iter_mut().find(|s| s.id == id) {
            sl.mapper.preset = match sl.mapper.preset {
                ColormapPreset::ArStandard => ColormapPreset::PetrelRwb,
                ColormapPreset::PetrelRwb => ColormapPreset::SeismicRwb,
                ColormapPreset::SeismicRwb => ColormapPreset::SeismicBwr,
                ColormapPreset::SeismicBwr => ColormapPreset::Grayscale,
                ColormapPreset::Grayscale => ColormapPreset::Coherence,
                ColormapPreset::Coherence => ColormapPreset::Viridis,
                ColormapPreset::Viridis => ColormapPreset::Spectrum,
                ColormapPreset::Spectrum => ColormapPreset::Turbo,
                ColormapPreset::Turbo => ColormapPreset::Terrain,
                ColormapPreset::Terrain => ColormapPreset::Roma,
                ColormapPreset::Roma => ColormapPreset::PetrelStructure,
                ColormapPreset::PetrelStructure => ColormapPreset::OpendTect,
                ColormapPreset::OpendTect => ColormapPreset::Batlow,
                ColormapPreset::Batlow => ColormapPreset::ArStandard,
            };
            self.dirty_extra_slices = true;
            self.dirty_frame = true;
            self.status_msg = format!("Slice '{}' colormap -> {:?}", sl.name, sl.mapper.preset);
        }
    }

    pub fn refresh_all_extra_slices(&mut self) {
        let specs: Vec<(u64, SliceAxis, usize, SliceSource)> = self
            .extra_slices
            .iter()
            .map(|s| (s.id, s.axis, s.index, s.source.clone()))
            .collect();
        for (id, axis, idx, src) in specs {
            let clamped = idx.min(self.slice_max_index(axis));
            let data = Arc::new(self.compute_slice_data_for_source(&src, axis, clamped));
            if let Some(sl) = self.extra_slices.iter_mut().find(|s| s.id == id) {
                sl.index = clamped;
                sl.data = data;
            }
        }
        self.dirty_extra_slices = true;
        self.dirty_frame = true;
    }

    pub fn slice_source_badge(&self, source: &SliceSource) -> String {
        match source {
            SliceSource::Geobody { geobody_idx } => self
                .geobodies
                .get(*geobody_idx)
                .map(|g| format!("Geobody: {}", g.name))
                .unwrap_or_else(|| "Geobody".into()),
            SliceSource::Volume {
                volume_id,
                attribute,
            } => {
                let vname = self
                    .volumes
                    .get(*volume_id)
                    .map(|v| v.meta.name.as_str())
                    .unwrap_or("Volume");
                if matches!(attribute, AttributeKind::RawAmplitude) {
                    vname.to_string()
                } else {
                    format!("{} · {vname}", attribute.display_name())
                }
            }
        }
    }
}
