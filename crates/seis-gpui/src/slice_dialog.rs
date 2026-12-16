use std::sync::Arc;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, div, px, rgb, rgba,
};
use seis_attrib::{AttributeKind, GsdMode};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData, SurvInfo};
use seis_io::{VolumeId, VolumeRole};
use serde::{Deserialize, Serialize};

use crate::icons::{Icon, icon};
use crate::state::{SeisWorkstation, TreeSelection};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::sleek_slider;

/// Georeferenced subsurface data source displayed on a 3D slice object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SliceSource {
    /// Sample any georeferenced 3D volume in `VolumeRegistry` (Raw Seismic, Computed Attribute,
    /// Dip/Coherence, Flattened, RGT, or Conditioned) with an optional on-the-fly `AttributeKind`.
    Volume {
        volume_id: VolumeId,
        attribute: AttributeKind,
    },
    /// Cross-section mask of a georeferenced 3D Geobody on the chosen Inline / Crossline / Z-Slice.
    Geobody { geobody_idx: usize },
}

/// First-class user-added georeferenced 3D slice object displayed in the Object Tree & 3D scene.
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

/// Intentional configuration dialog state for adding a georeferenced slice object.
#[derive(Debug, Clone)]
pub struct AddSliceDialogState {
    pub open: bool,
    pub axis: SliceAxis,
    pub index: usize,
    pub source_volume_id: VolumeId,
    pub source_geobody_idx: Option<usize>,
    pub attribute: AttributeKind,
    pub colormap: ColormapPreset,
    pub name: String,
    pub name_edited: bool,
    pub editing_name: bool,
}

impl Default for AddSliceDialogState {
    fn default() -> Self {
        Self {
            open: false,
            axis: SliceAxis::Inline,
            index: 0,
            source_volume_id: VolumeId(0),
            source_geobody_idx: None,
            attribute: AttributeKind::RawAmplitude,
            colormap: ColormapPreset::SeismicRwb,
            name: String::new(),
            name_edited: false,
            editing_name: false,
        }
    }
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

fn quick_attribute_presets() -> [(&'static str, AttributeKind); 12] {
    [
        ("Direct (Volume)", AttributeKind::RawAmplitude),
        ("Envelope", AttributeKind::Envelope),
        ("RMS Energy", AttributeKind::RmsEnergy { half_window: 9 }),
        ("Sweetness", AttributeKind::Sweetness),
        (
            "Similarity",
            AttributeKind::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 4,
            },
        ),
        (
            "Dip-Guided Var",
            AttributeKind::DipGuidedVariance {
                radius_xy: 1,
                z_half_window: 4,
            },
        ),
        ("Sobel (3D Edge)", AttributeKind::Sobel { z_half_window: 2 }),
        (
            "Chaos",
            AttributeKind::Chaos {
                smooth_xy: 1,
                smooth_z: 3,
            },
        ),
        (
            "GSD 20Hz",
            AttributeKind::Gsd {
                freq_hz: 20.0,
                cycles: 3.0,
                phase_deg: 0.0,
                mode: GsdMode::Convolution,
                max_filter_len: 0.5,
            },
        ),
        ("Inst. Freq", AttributeKind::InstantaneousFrequency),
        ("Inst. Phase", AttributeKind::InstantaneousPhase),
        (
            "Curvature (+)",
            AttributeKind::CurvatureMostPos {
                smooth_xy: 2,
                smooth_z: 3,
            },
        ),
    ]
}

fn colormap_choices() -> [(&'static str, ColormapPreset); 7] {
    [
        ("RWB", ColormapPreset::SeismicRwb),
        ("BWR", ColormapPreset::SeismicBwr),
        ("Gray", ColormapPreset::Grayscale),
        ("Coherence", ColormapPreset::Coherence),
        ("Viridis", ColormapPreset::Viridis),
        ("Spectrum", ColormapPreset::Spectrum),
        ("Turbo", ColormapPreset::Turbo),
    ]
}

impl SeisWorkstation {
    /// Open the intentional Add Georeferenced Slice dialog, optionally pre-positioned at a
    /// clicked 3D survey coordinate.
    pub fn open_add_slice_dialog(&mut self, axis: SliceAxis, index: Option<usize>) {
        let max_idx = self.slice_max_index(axis);
        let default_idx = index
            .unwrap_or_else(|| {
                let base = self.slice_index(axis);
                // Offset by ~20% so the new slice is immediately distinct from the primary slice!
                let offset = (max_idx / 5).max(1);
                if base + offset <= max_idx {
                    base + offset
                } else {
                    base.saturating_sub(offset)
                }
            })
            .min(max_idx);

        let vol_id = self.volumes.active_id();
        let role = self.volumes.get(vol_id).map(|v| v.meta.role);
        let cmap = recommended_colormap_for_source(role, &AttributeKind::RawAmplitude, false);

        self.slice_dialog = AddSliceDialogState {
            open: true,
            axis,
            index: default_idx,
            source_volume_id: vol_id,
            source_geobody_idx: None,
            attribute: AttributeKind::RawAmplitude,
            colormap: cmap,
            name: String::new(),
            name_edited: false,
            editing_name: false,
        };
        self.refresh_slice_dialog_default_name();
    }

    pub fn refresh_slice_dialog_default_name(&mut self) {
        if self.slice_dialog.name_edited {
            return;
        }
        let s = self.volume.survey();
        let coord = slice_coord_label(s, self.slice_dialog.axis, self.slice_dialog.index);
        let src_lbl = if let Some(gb_idx) = self.slice_dialog.source_geobody_idx {
            self.geobodies
                .get(gb_idx)
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "Geobody".into())
        } else {
            let vname = self
                .volumes
                .get(self.slice_dialog.source_volume_id)
                .map(|v| v.meta.name.clone())
                .unwrap_or_else(|| "Seismic".into());
            let short_v = vname
                .replace(" (Raw)", "")
                .replace("_Demo_Netherlands", "");
            if matches!(self.slice_dialog.attribute, AttributeKind::RawAmplitude) {
                short_v
            } else {
                format!("{} ({short_v})", self.slice_dialog.attribute.display_name())
            }
        };
        self.slice_dialog.name = format!("{coord} · {src_lbl}");
    }

    /// Compute the 2D `SliceData` plane for any georeferenced `SliceSource`.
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
                    self.engine
                        .get_slice(entry.store.as_ref(), attribute, axis, clamped)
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
                    for &[il_u, xl_u, z_u] in &gb.voxels {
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

    pub fn auto_mapper_for_slice(&self, source: &SliceSource, data: &SliceData, preset: ColormapPreset) -> ColorMapper {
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

    /// Add a new first-class georeferenced 3D slice object to the scene and Object Tree.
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
            SliceSource::Geobody { .. } => recommended_colormap_for_source(None, &AttributeKind::RawAmplitude, true),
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
            "Added slice '{}' ({slice_ms:.1} ms) — click & drag it directly in 3D space to move",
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
            // Update leading coordinate prefix in auto-generated names smoothly!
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
                ColormapPreset::SeismicRwb => ColormapPreset::SeismicBwr,
                ColormapPreset::SeismicBwr => ColormapPreset::Grayscale,
                ColormapPreset::Grayscale => ColormapPreset::Coherence,
                ColormapPreset::Coherence => ColormapPreset::Viridis,
                ColormapPreset::Viridis => ColormapPreset::Spectrum,
                ColormapPreset::Spectrum => ColormapPreset::Turbo,
                ColormapPreset::Turbo => ColormapPreset::SeismicRwb,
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

    pub fn handle_slice_dialog_key(&mut self, ev: &KeyDownEvent) -> bool {
        if !self.slice_dialog.open {
            return false;
        }
        let key = ev.keystroke.key.as_str();
        if key == "escape" {
            self.slice_dialog.open = false;
            self.slice_dialog.editing_name = false;
            return true;
        }
        if key == "enter" || key == "return" {
            let dlg = self.slice_dialog.clone();
            let src = if let Some(gb) = dlg.source_geobody_idx {
                SliceSource::Geobody { geobody_idx: gb }
            } else {
                SliceSource::Volume {
                    volume_id: dlg.source_volume_id,
                    attribute: dlg.attribute,
                }
            };
            self.add_extra_slice_object(
                dlg.axis,
                dlg.index,
                src,
                Some(dlg.colormap),
                Some(dlg.name),
            );
            self.slice_dialog.open = false;
            return true;
        }
        if self.slice_dialog.editing_name {
            if key == "backspace" {
                self.slice_dialog.name.pop();
                self.slice_dialog.name_edited = true;
                return true;
            }
            if let Some(ch) = &ev.keystroke.key_char
                && !ev.keystroke.modifiers.control
                && !ev.keystroke.modifiers.platform
                && !ch.chars().any(|c| c.is_control())
            {
                self.slice_dialog.name.push_str(ch);
                self.slice_dialog.name_edited = true;
                return true;
            }
        }
        // Swallow all unhandled keys while dialog is open so global shortcuts cannot leak behind it.
        true
    }

    pub fn render_slice_dialog(&self, cx: &mut Context<Self>) -> AnyElement {
        let dlg = &self.slice_dialog;
        let s = self.volume.survey();
        let max_idx = self.slice_max_index(dlg.axis);
        let frac = if max_idx > 0 {
            dlg.index as f32 / max_idx as f32
        } else {
            0.0
        };
        let coord_txt = slice_coord_label(s, dlg.axis, dlg.index);
        let axis_accent = match dlg.axis {
            SliceAxis::Inline => ACCENT_INLINE,
            SliceAxis::Crossline => ACCENT_CROSSLINE,
            SliceAxis::ZSlice => ACCENT_ZSLICE,
        };

        // Axis selector pills
        let mut axis_row = div().flex().items_center().gap(px(6.));
        for (ax, lbl, col) in [
            (SliceAxis::Inline, "Inline (IL)", ACCENT_INLINE),
            (SliceAxis::Crossline, "Crossline (XL)", ACCENT_CROSSLINE),
            (SliceAxis::ZSlice, "Z-Slice (Horiz)", ACCENT_ZSLICE),
        ] {
            let active = dlg.axis == ax;
            axis_row = axis_row.child(
                div()
                    .id(("sdlg-ax", ax as usize))
                    .flex_1()
                    .py(px(6.))
                    .rounded(px(6.))
                    .bg(if active { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                    .border_1()
                    .border_color(if active { c(col) } else { c(BORDER_SUBTLE) })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(px(6.))
                    .text_size(px(11.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.slice_dialog.axis = ax;
                            let m = this.slice_max_index(ax);
                            let base = this.slice_index(ax);
                            let off = (m / 5).max(1);
                            this.slice_dialog.index = if base + off <= m {
                                base + off
                            } else {
                                base.saturating_sub(off)
                            };
                            this.refresh_slice_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(div().w(px(7.)).h(px(7.)).rounded(px(3.5)).bg(c(col)))
                    .child(lbl),
            );
        }

        // Snap to georeferenced objects (Wells / Horizons / Geobodies)
        let mut snap_chips = div().flex().flex_wrap().gap(px(5.));
        let mut has_snaps = false;
        for (wi, well) in self.wells.iter().enumerate() {
            if let Some(p) = well.trajectory.first() {
                let target_idx = match dlg.axis {
                    SliceAxis::Inline => (p[0].round() as usize).min(max_idx),
                    SliceAxis::Crossline => (p[1].round() as usize).min(max_idx),
                    SliceAxis::ZSlice => (p[2].round() as usize).min(max_idx),
                };
                has_snaps = true;
                let wname = well.name.clone();
                snap_chips = snap_chips.child(
                    div()
                        .id(("sdlg-snap-w", wi))
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(5.))
                        .bg(c(BG_CONTROL))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .text_color(c(ACCENT_WELL))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.slice_dialog.index = target_idx;
                                this.refresh_slice_dialog_default_name();
                                cx.notify();
                            }),
                        )
                        .child(format!("Well: {wname}")),
                );
            }
        }
        for (hi, hor) in self.horizons.iter().enumerate() {
            if dlg.axis == SliceAxis::ZSlice {
                let valid: Vec<f32> = hor.z_grid.iter().copied().filter(|v| v.is_finite()).collect();
                if !valid.is_empty() {
                    let mean_z =
                        (valid.iter().sum::<f32>() / valid.len() as f32).round() as usize;
                    let target_idx = mean_z.min(max_idx);
                    has_snaps = true;
                    let hname = hor.name.clone();
                    snap_chips = snap_chips.child(
                        div()
                            .id(("sdlg-snap-h", hi))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_HORIZON))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.slice_dialog.index = target_idx;
                                    this.refresh_slice_dialog_default_name();
                                    cx.notify();
                                }),
                            )
                            .child(format!("Horizon: {hname}")),
                    );
                }
            }
        }
        for (gi, gb) in self.geobodies.iter().enumerate() {
            let target_idx = match dlg.axis {
                SliceAxis::Inline => (gb.centroid_grid[0].round() as usize).min(max_idx),
                SliceAxis::Crossline => (gb.centroid_grid[1].round() as usize).min(max_idx),
                SliceAxis::ZSlice => (gb.centroid_grid[2].round() as usize).min(max_idx),
            };
            has_snaps = true;
            let gname = gb.name.clone();
            snap_chips = snap_chips.child(
                div()
                    .id(("sdlg-snap-g", gi))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(c(BG_CONTROL))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.))
                    .text_color(c(ACCENT_FAULT))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.slice_dialog.index = target_idx;
                            this.refresh_slice_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(format!("Geobody: {gname}")),
            );
        }

        // Georeferenced Volume & Geobody Source Picker
        let mut src_list = div()
            .id("sdlg-src-list")
            .max_h(px(145.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(4.));
        for entry in self.volumes.entries() {
            let vid = entry.meta.id;
            let role = entry.meta.role;
            let selected = dlg.source_geobody_idx.is_none() && dlg.source_volume_id == vid;
            let name = entry.meta.name.clone();
            let badge = role.short_badge();
            let accent = role.accent_hex();
            src_list = src_list.child(
                div()
                    .id(("sdlg-vol", vid.0))
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if selected { c(BG_ACTIVE_TINT) } else { c(0x111722) })
                    .border_1()
                    .border_color(if selected { c(accent) } else { c(BORDER_SUBTLE) })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.slice_dialog.source_geobody_idx = None;
                            this.slice_dialog.source_volume_id = vid;
                            this.slice_dialog.colormap = recommended_colormap_for_source(
                                Some(role),
                                &this.slice_dialog.attribute,
                                false,
                            );
                            this.refresh_slice_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(if selected { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                            .child(name),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(c(accent))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0x0b0e14))
                            .child(badge),
                    ),
            );
        }
        for (gi, gb) in self.geobodies.iter().enumerate() {
            let selected = dlg.source_geobody_idx == Some(gi);
            let gname = gb.name.clone();
            src_list = src_list.child(
                div()
                    .id(("sdlg-gb", gi))
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if selected { c(BG_ACTIVE_TINT) } else { c(0x111722) })
                    .border_1()
                    .border_color(if selected { c(ACCENT_FAULT) } else { c(BORDER_SUBTLE) })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.slice_dialog.source_geobody_idx = Some(gi);
                            this.slice_dialog.colormap = ColormapPreset::Spectrum;
                            this.refresh_slice_dialog_default_name();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(if selected { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                            .child(format!("{gname} ({} voxels)", gb.voxels.len())),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(c(ACCENT_FAULT))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0x0b0e14))
                            .child("GEOBODY"),
                    ),
            );
        }

        // On-the-fly attribute selector (only when source is a volume)
        let mut attr_chips = div().flex().flex_wrap().gap(px(4.));
        if dlg.source_geobody_idx.is_none() {
            for (idx, (lbl, kind)) in quick_attribute_presets().into_iter().enumerate() {
                let active = dlg.attribute == kind;
                attr_chips = attr_chips.child(
                    div()
                        .id(("sdlg-attr", idx))
                        .px(px(7.))
                        .py(px(3.5))
                        .rounded(px(5.))
                        .bg(if active { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                        .border_1()
                        .border_color(if active { c(ACCENT_BLUE) } else { c(BORDER_SUBTLE) })
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.5))
                        .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.slice_dialog.attribute = kind.clone();
                                let role = this
                                    .volumes
                                    .get(this.slice_dialog.source_volume_id)
                                    .map(|v| v.meta.role);
                                this.slice_dialog.colormap =
                                    recommended_colormap_for_source(role, &kind, false);
                                this.refresh_slice_dialog_default_name();
                                cx.notify();
                            }),
                        )
                        .child(lbl),
                );
            }
        }

        // Colormap chips
        let mut cmap_row = div().flex().flex_wrap().gap(px(5.));
        for (ci, (lbl, preset)) in colormap_choices().into_iter().enumerate() {
            let active = dlg.colormap == preset;
            cmap_row = cmap_row.child(
                div()
                    .id(("sdlg-cm", ci))
                    .px(px(8.))
                    .py(px(3.5))
                    .rounded(px(5.))
                    .bg(if active { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                    .border_1()
                    .border_color(if active { c(ACCENT_ZSLICE) } else { c(BORDER_SUBTLE) })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.slice_dialog.colormap = preset;
                            cx.notify();
                        }),
                    )
                    .child(lbl),
            );
        }

        // Stepper buttons
        let step_btn = |id: &'static str, lbl: &'static str, delta: isize, cx: &mut Context<Self>| {
            div()
                .id(id)
                .px(px(7.))
                .py(px(3.))
                .rounded(px(5.))
                .bg(c(BG_CONTROL))
                .hover(|st| st.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(10.5))
                .text_color(c(TEXT_PRIMARY))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        let max = this.slice_max_index(this.slice_dialog.axis) as isize;
                        this.slice_dialog.index =
                            (this.slice_dialog.index as isize + delta).clamp(0, max) as usize;
                        this.refresh_slice_dialog_default_name();
                        cx.notify();
                    }),
                )
                .child(lbl)
        };

        let mut card = div()
            .id("add-slice-dialog-card")
            .w(px(540.))
            .max_h(px(640.))
            .overflow_y_scroll()
            .rounded(px(12.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .p(px(16.))
            .flex()
            .flex_col()
            .gap(px(12.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    if this.slice_dialog.editing_name {
                        this.slice_dialog.editing_name = false;
                        cx.notify();
                    }
                }),
            )
            // Header
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pb(px(8.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon(Icon::Layers, 16.0, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(14.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child("Add Georeferenced 3D Slice"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(TEXT_MUTED))
                                            .child("Place an independent Inline, Crossline, or Z-Slice from any volume, attribute, or geobody"),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .id("sdlg-close-x")
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(12.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.slice_dialog.open = false;
                                    cx.notify();
                                }),
                            )
                            .child("×"),
                    ),
            )
            // 1. Axis
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child("1. SLICE ORIENTATION"),
                    )
                    .child(axis_row),
            )
            // 2. Position
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .p(px(10.))
                    .rounded(px(8.))
                    .bg(c(BG_HEADER))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("2. POSITION IN SURVEY"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.))
                                    .child(step_btn("sdlg-m10", "-10", -10, cx))
                                    .child(step_btn("sdlg-m1", "-1", -1, cx))
                                    .child(
                                        div()
                                            .px(px(8.))
                                            .py(px(2.5))
                                            .rounded(px(5.))
                                            .bg(c(BG_CARD))
                                            .border_1()
                                            .border_color(c(axis_accent))
                                            .text_size(px(11.5))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(format!("{coord_txt} (#{})", dlg.index)),
                                    )
                                    .child(step_btn("sdlg-p1", "+1", 1, cx))
                                    .child(step_btn("sdlg-p10", "+10", 10, cx)),
                            ),
                    )
                    .child(sleek_slider(
                        "sdlg-pos-slider",
                        frac,
                        axis_accent,
                        cx.listener(|this, t: &f32, _, cx| {
                            let max = this.slice_max_index(this.slice_dialog.axis) as f32;
                            this.slice_dialog.index = (*t * max).round() as usize;
                            this.refresh_slice_dialog_default_name();
                            cx.notify();
                        }),
                    )),
            );

        if has_snaps {
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .child("Snap position through georeferenced object:"),
                    )
                    .child(snap_chips),
            );
        }

        card = card
            // 3. Georeferenced Source
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child("3. GEOREFERENCED DATA SOURCE (VOLUME OR GEOBODY)"),
                    )
                    .child(src_list),
            );

        if dlg.source_geobody_idx.is_none() {
            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child("4. ATTRIBUTE / TRANSFORM ON SLICE"),
                    )
                    .child(attr_chips),
            );
        }

        card = card
            // Colormap
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child("COLORMAP"),
                    )
                    .child(cmap_row),
            )
            // Name
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child("OBJECT TREE NAME (CLICK TO EDIT)"),
                    )
                    .child(
                        div()
                            .id("sdlg-name-input")
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .bg(c(0x0f141e))
                            .border_1()
                            .border_color(if dlg.editing_name {
                                c(ACCENT_BLUE)
                            } else {
                                c(BORDER_SUBTLE)
                            })
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.slice_dialog.editing_name = true;
                                    cx.notify();
                                }),
                            )
                            .child(if dlg.editing_name {
                                format!("{}|", dlg.name)
                            } else {
                                dlg.name.clone()
                            }),
                    ),
            )
            // Footer buttons
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_end()
                    .gap(px(8.))
                    .pt(px(6.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .id("sdlg-cancel")
                            .px(px(12.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.slice_dialog.open = false;
                                    cx.notify();
                                }),
                            )
                            .child("Cancel"),
                    )
                    .child(
                        div()
                            .id("sdlg-submit")
                            .px(px(14.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .bg(c(ACCENT_BLUE))
                            .hover(|st| st.bg(rgb(0x4b8cf5)))
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    let d = this.slice_dialog.clone();
                                    let src = if let Some(gb) = d.source_geobody_idx {
                                        SliceSource::Geobody { geobody_idx: gb }
                                    } else {
                                        SliceSource::Volume {
                                            volume_id: d.source_volume_id,
                                            attribute: d.attribute,
                                        }
                                    };
                                    this.add_extra_slice_object(
                                        d.axis,
                                        d.index,
                                        src,
                                        Some(d.colormap),
                                        Some(d.name),
                                    );
                                    this.slice_dialog.open = false;
                                    cx.notify();
                                }),
                            )
                            .child("Add Slice to 3D Scene & Tree"),
                    ),
            );

        div()
            .id("add-slice-dialog-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x04070dcc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    this.slice_dialog.open = false;
                    cx.notify();
                }),
            )
            .child(card)
            .into_any_element()
    }
}
