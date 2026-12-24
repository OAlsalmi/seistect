use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton,
    MouseDownEvent, ParentElement, SharedString, Styled, div, px, rgb, rgba,
};
use seis_core::SliceAxis;
use seis_render::VolumeOpacityMode;

use crate::flattener_ui::FlattenDisplayMode;
use crate::icons::{Icon, icon};
use crate::state::{
    DrawerTab, InteractionMode, SeisWorkstation, TreeContextTarget, TreeGroup, TreeSearchTarget,
    TreeSelection,
};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HOVER, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::{
    DisplaySupport, TRACK_KEY_SEISMIC_TIE, TRACK_KEY_SYNTHETIC, TreeObjectKind, VizWindowKind,
};
use crate::widgets::{
    CheckState, checkbox, radio_box, sleek_slider, step_btn, toggle_switch, tri_checkbox,
    unsupported_slot,
};

const ACCENT_POINT: u32 = 0x2dd4bf;

impl SeisWorkstation {
    pub fn is_tree_group_open(&self, group: TreeGroup) -> bool {
        match group {
            TreeGroup::Structures => self.tree_open_structures,
            TreeGroup::Surveys => self.tree_open_surveys,
            TreeGroup::Surfaces => self.tree_open_surfaces,
            TreeGroup::Faults => self.tree_open_faults,
            TreeGroup::Points => self.tree_open_points,
            TreeGroup::Polygons => self.tree_open_polygons,
            TreeGroup::Wells => self.tree_open_wells,
            TreeGroup::Geobodies => self.tree_open_geobodies,
        }
    }

    pub fn set_tree_group_open(&mut self, group: TreeGroup, open: bool) {
        match group {
            TreeGroup::Structures => self.tree_open_structures = open,
            TreeGroup::Surveys => self.tree_open_surveys = open,
            TreeGroup::Surfaces => self.tree_open_surfaces = open,
            TreeGroup::Faults => self.tree_open_faults = open,
            TreeGroup::Points => self.tree_open_points = open,
            TreeGroup::Polygons => self.tree_open_polygons = open,
            TreeGroup::Wells => self.tree_open_wells = open,
            TreeGroup::Geobodies => self.tree_open_geobodies = open,
        }
    }

    pub fn toggle_tree_group(&mut self, group: TreeGroup) {
        let next = !self.is_tree_group_open(group);
        if next && self.tree_accordion_solo {
            self.set_all_tree_groups_open(false);
        }
        self.set_tree_group_open(group, next);
    }

    pub fn any_tree_group_open(&self) -> bool {
        TreeGroup::ALL.iter().any(|&g| {
            if g == TreeGroup::Geobodies && self.geobodies.is_empty() {
                false
            } else {
                self.is_tree_group_open(g)
            }
        })
    }

    pub fn set_all_tree_groups_open(&mut self, open: bool) {
        for g in TreeGroup::ALL {
            self.set_tree_group_open(g, open);
        }
    }

    fn tree_group_raw_query(&self, group: TreeGroup) -> &str {
        self.tree_group_search
            .get(&group)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Match an item's searchable fields against BOTH the global tree search query and this
    /// accordion group's own inline search query.
    pub fn tree_item_matches(&self, group: TreeGroup, fields: &[&str]) -> bool {
        let gq = self.tree_search_query.trim().to_ascii_lowercase();
        let lq = self.tree_group_raw_query(group).trim().to_ascii_lowercase();
        let matches_term = |term: &str| {
            term.is_empty()
                || fields
                    .iter()
                    .any(|f| f.to_ascii_lowercase().contains(term))
        };
        matches_term(&gq) && matches_term(&lq)
    }

    fn group_has_global_match(&self, group: TreeGroup) -> bool {
        let gq = self.tree_search_query.trim().to_ascii_lowercase();
        if gq.is_empty() {
            return false;
        }
        let hit = |txt: &str| txt.to_ascii_lowercase().contains(&gq);
        match group {
            TreeGroup::Structures => self
                .structures
                .iter()
                .any(|st| hit(&st.name) || hit(&st.kind) || hit(&st.conclusion)),
            TreeGroup::Surveys => {
                self.has_loaded_volume
                    && (self
                        .volumes
                        .entries()
                        .iter()
                        .any(|e| hit(&e.meta.name) || hit(e.meta.role.short_badge()))
                        || self.extra_slices.iter().any(|sl| hit(&sl.name))
                        || hit("inline")
                        || hit("crossline")
                        || hit("z-slice")
                        || hit("3d volume cloud")
                        || hit("random line"))
            }
            TreeGroup::Surfaces => self.horizons.iter().any(|h| hit(&h.name)),
            TreeGroup::Faults => self.faults.iter().any(|f| hit(&f.name)),
            TreeGroup::Points => self
                .point_sets
                .iter()
                .any(|ps| hit(&ps.name) || ps.points.iter().any(|p| hit(&p.label))),
            TreeGroup::Polygons => self
                .polygons
                .iter()
                .any(|p| hit(&p.name) || hit(&p.category)),
            TreeGroup::Wells => self
                .wells
                .iter()
                .any(|w| hit(&w.name) || w.logs.iter().any(|l| hit(&l.name))),
            TreeGroup::Geobodies => self.geobodies.iter().any(|g| hit(&g.name)),
        }
    }

    /// Return `(checked, total)` visibility counts for a single object group in the active window.
    pub fn group_vis_counts(&self, group: TreeGroup) -> (usize, usize) {
        let active_tab = self.active_viz_window();
        let active_kind = self.active_viz_kind();
        let is_log = active_kind == Some(VizWindowKind::WellLogs);
        let is_surface_viewer = active_tab.is_some_and(|t| t.is_surface_viewer());
        let sup = |k: TreeObjectKind| {
            active_tab
                .map(|t| t.supports_object(k))
                .unwrap_or(DisplaySupport::Unsupported)
        };

        match group {
            TreeGroup::Structures => {
                if is_surface_viewer {
                    return (0, 0);
                }
                let total = self.structures.len();
                let checked = self.structures.iter().filter(|st| st.visible).count();
                (checked, total)
            }
            TreeGroup::Surveys => {
                if !self.has_loaded_volume {
                    return (0, 0);
                }
                match active_kind {
                    Some(VizWindowKind::Scene3D) => {
                        let mut total = 3usize + self.extra_slices.len();
                        let mut checked = 0usize;
                        if let Some(t) = active_tab {
                            if t.vis.show_inline {
                                checked += 1;
                            }
                            if t.vis.show_crossline {
                                checked += 1;
                            }
                            if t.vis.show_zslice {
                                checked += 1;
                            }
                            for (ei, sl) in self.extra_slices.iter().enumerate() {
                                if t.vis.extra_slices.get(ei).copied().unwrap_or(sl.visible) {
                                    checked += 1;
                                }
                            }
                        } else {
                            total = 0;
                        }
                        (checked, total)
                    }
                    Some(VizWindowKind::Map2D) => {
                        if is_surface_viewer {
                            (0, 0)
                        } else {
                            let checked = usize::from(
                                active_tab.is_some_and(|t| t.vis.show_zslice),
                            );
                            (checked, 1)
                        }
                    }
                    _ => (0, 0),
                }
            }
            TreeGroup::Surfaces => {
                if !sup(TreeObjectKind::HorizonSurface).is_supported() {
                    return (0, 0);
                }
                if is_surface_viewer {
                    let gridded: Vec<usize> = (0..self.horizons.len())
                        .filter(|&i| self.horizon_is_gridded_surface(i))
                        .collect();
                    let checked = gridded
                        .iter()
                        .filter(|&&i| {
                            active_tab
                                .and_then(|t| t.vis.horizons.get(i).copied())
                                .unwrap_or(false)
                        })
                        .count();
                    return (checked, gridded.len());
                }
                let total = self.horizons.len();
                let checked = self
                    .horizons
                    .iter()
                    .enumerate()
                    .filter(|(i, h)| {
                        active_tab
                            .and_then(|t| t.vis.horizons.get(*i).copied())
                            .unwrap_or(h.visible)
                    })
                    .count();
                (checked, total)
            }
            TreeGroup::Faults => {
                if !sup(TreeObjectKind::FaultSurface).is_supported() {
                    return (0, 0);
                }
                let total = self.faults.len();
                let checked = self
                    .faults
                    .iter()
                    .enumerate()
                    .filter(|(i, f)| {
                        active_tab
                            .and_then(|t| t.vis.faults.get(*i).copied())
                            .unwrap_or(f.visible)
                    })
                    .count();
                (checked, total)
            }
            TreeGroup::Points => {
                if !sup(TreeObjectKind::PointSet).is_supported() {
                    return (0, 0);
                }
                let total = self.point_sets.len();
                let checked = self
                    .point_sets
                    .iter()
                    .enumerate()
                    .filter(|(i, p)| {
                        active_tab
                            .and_then(|t| t.vis.point_sets.get(*i).copied())
                            .unwrap_or(p.visible)
                    })
                    .count();
                (checked, total)
            }
            TreeGroup::Polygons => {
                if !sup(TreeObjectKind::Polygon).is_supported() {
                    return (0, 0);
                }
                let total = self.polygons.len();
                let checked = self
                    .polygons
                    .iter()
                    .enumerate()
                    .filter(|(i, p)| {
                        active_tab
                            .and_then(|t| t.vis.polygons.get(*i).copied())
                            .unwrap_or(p.visible)
                    })
                    .count();
                (checked, total)
            }
            TreeGroup::Wells => {
                if !sup(TreeObjectKind::WellTrajectory).is_supported() {
                    return (0, 0);
                }
                let total = self.wells.len();
                let checked = self
                    .wells
                    .iter()
                    .enumerate()
                    .filter(|(i, w)| {
                        active_tab
                            .and_then(|t| t.vis.wells.get(*i).copied())
                            .unwrap_or(if is_log { false } else { w.visible })
                    })
                    .count();
                (checked, total)
            }
            TreeGroup::Geobodies => {
                if !sup(TreeObjectKind::Geobody).is_supported() {
                    return (0, 0);
                }
                let total = self.geobodies.len();
                let checked = self
                    .geobodies
                    .iter()
                    .enumerate()
                    .filter(|(i, g)| {
                        active_tab
                            .and_then(|t| t.vis.geobodies.get(*i).copied())
                            .unwrap_or(g.visible)
                    })
                    .count();
                (checked, total)
            }
        }
    }

    /// Return `(checked, total, cloud_on)` across all compatible object groups in the active window.
    pub fn total_tree_vis_counts(&self) -> (usize, usize, bool) {
        let mut checked = 0usize;
        let mut total = 0usize;
        for g in TreeGroup::ALL {
            let (c, t) = self.group_vis_counts(g);
            checked += c;
            total += t;
        }
        let cloud_on = self.active_viz_kind() == Some(VizWindowKind::Scene3D)
            && self
                .active_viz_window()
                .is_some_and(|t| t.vis.show_cloud);
        (checked, total, cloud_on)
    }

    /// Toggle visibility for all (or currently search-filtered) objects inside a single accordion group.
    pub fn set_group_objects_visible(
        &mut self,
        group: TreeGroup,
        visible: bool,
        respect_filter: bool,
    ) {
        self.normalize_all_window_vis();
        let active_idx = self.active_viz_tab;
        let active_kind = self.active_viz_kind();

        match group {
            TreeGroup::Structures => {
                let matching: Vec<usize> = self
                    .structures
                    .iter()
                    .enumerate()
                    .filter(|(_, st)| {
                        !respect_filter
                            || self.tree_item_matches(
                                TreeGroup::Structures,
                                &[&st.name, &st.kind, &st.conclusion],
                            )
                    })
                    .map(|(i, _)| i)
                    .collect();
                let mut member_refs = Vec::new();
                for si in matching {
                    if let Some(st) = self.structures.get_mut(si) {
                        st.visible = visible;
                        member_refs.extend(st.members.iter().cloned());
                    }
                }
                for gref in member_refs {
                    match gref {
                        seis_interp::GeometryRef::Horizon(ref name) => {
                            if let Some(h) = self.horizons.iter_mut().find(|h| &h.name == name) {
                                h.visible = visible;
                            }
                        }
                        seis_interp::GeometryRef::Fault(ref name) => {
                            if let Some(f) = self.faults.iter_mut().find(|f| &f.name == name) {
                                f.visible = visible;
                            }
                        }
                        seis_interp::GeometryRef::Geobody(ref name) => {
                            if let Some(g) = self.geobodies.iter_mut().find(|g| &g.name == name) {
                                g.visible = visible;
                            }
                        }
                        seis_interp::GeometryRef::Polygon(ref name) => {
                            if let Some(p) = self.polygons.iter_mut().find(|p| &p.name == name) {
                                p.visible = visible;
                            }
                        }
                        seis_interp::GeometryRef::PointSet(ref name) => {
                            if let Some(ps) =
                                self.point_sets.iter_mut().find(|p| &p.name == name)
                            {
                                ps.visible = visible;
                            }
                        }
                        seis_interp::GeometryRef::RoiBox { .. } => {}
                    }
                }
                if visible {
                    self.highlight.clear();
                }
                self.sync_runtime_into_active_tab();
                self.has_unsaved_changes = true;
                self.dirty_interp = true;
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Surveys => {
                if !self.has_loaded_volume {
                    return;
                }
                let s = self.volume.survey().clone();
                let il_lbl = format!("Inline {}", s.inline.value_at(self.il_idx));
                let xl_lbl = format!("Crossline {}", s.crossline.value_at(self.xl_idx));
                let z_lbl = format!(
                    "Z-Slice {:.0} {}",
                    s.z.value_at(self.z_idx),
                    s.z_domain.unit_label()
                );
                let il_ok = !respect_filter
                    || self.tree_item_matches(TreeGroup::Surveys, &[&il_lbl, "inline"]);
                let xl_ok = !respect_filter
                    || self.tree_item_matches(TreeGroup::Surveys, &[&xl_lbl, "crossline"]);
                let z_ok = !respect_filter
                    || self.tree_item_matches(TreeGroup::Surveys, &[&z_lbl, "z-slice", "zslice"]);
                let extra_ok: Vec<bool> = self
                    .extra_slices
                    .iter()
                    .map(|sl| !respect_filter || self.tree_item_matches(TreeGroup::Surveys, &[&sl.name]))
                    .collect();

                if let Some(tab) = self.active_viz_window_mut() {
                    match tab.kind {
                        VizWindowKind::Scene3D => {
                            if il_ok {
                                tab.vis.show_inline = visible;
                            }
                            if xl_ok {
                                tab.vis.show_crossline = visible;
                            }
                            if z_ok {
                                tab.vis.show_zslice = visible;
                            }
                            if !visible {
                                tab.vis.show_cloud = false;
                            }
                            for (ei, ok) in extra_ok.into_iter().enumerate() {
                                if ok {
                                    if ei >= tab.vis.extra_slices.len() {
                                        tab.vis.extra_slices.resize(ei + 1, visible);
                                    }
                                    tab.vis.extra_slices[ei] = visible;
                                }
                            }
                        }
                        VizWindowKind::Map2D => {
                            if z_ok {
                                tab.vis.show_zslice = visible;
                            }
                        }
                        _ => {}
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Surfaces => {
                if !self
                    .active_viz_window()
                    .is_some_and(|t| t.supports_object(TreeObjectKind::HorizonSurface).is_supported())
                {
                    return;
                }
                let is_surf_view = self
                    .active_viz_window()
                    .is_some_and(|t| t.is_surface_viewer());
                let mask: Vec<bool> = self
                    .horizons
                    .iter()
                    .enumerate()
                    .map(|(i, h)| {
                        (!respect_filter || self.tree_item_matches(TreeGroup::Surfaces, &[&h.name]))
                            && (!is_surf_view || self.horizon_is_gridded_surface(i))
                    })
                    .collect();
                let hor_names: Vec<String> = self.horizons.iter().map(|h| h.name.clone()).collect();
                let mut cleared_tid: Option<u64> = None;
                let mut next_pin: Option<(usize, String)> = None;
                if let Some(tab) = self.active_viz_window_mut() {
                    for (i, ok) in mask.iter().copied().enumerate() {
                        if ok && let Some(slot) = tab.vis.horizons.get_mut(i) {
                            *slot = visible;
                        }
                    }
                    if tab.kind == VizWindowKind::Map2D {
                        cleared_tid = Some(tab.id);
                        if !visible {
                            tab.map_horizon_idx = None;
                        } else if tab.map_horizon_idx.is_none()
                            && let Some(first_i) = mask.iter().position(|&ok| ok)
                        {
                            tab.map_horizon_idx = Some(first_i);
                            if let Some(hname) = hor_names.get(first_i) {
                                next_pin = Some((first_i, hname.clone()));
                            }
                        }
                        if tab.is_surface_viewer() {
                            if let Some((_, ref hname)) = next_pin {
                                tab.title = format!("2D Surface: {hname}");
                            } else if !visible && !tab.vis.horizons.iter().any(|&v| v) {
                                tab.title = format!("2D Surface #{}", tab.id);
                            }
                        }
                    }
                }
                if let Some(tid) = cleared_tid {
                    self.map_attr_cache_key = None;
                    if let Some(c) = self.tab_caches.get_mut(&tid) {
                        c.map_attr_cache_key = None;
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Faults => {
                if !self
                    .active_viz_window()
                    .is_some_and(|t| t.supports_object(TreeObjectKind::FaultSurface).is_supported())
                {
                    return;
                }
                let mask: Vec<bool> = self
                    .faults
                    .iter()
                    .map(|f| !respect_filter || self.tree_item_matches(TreeGroup::Faults, &[&f.name]))
                    .collect();
                if let Some(tab) = self.active_viz_window_mut() {
                    for (i, ok) in mask.into_iter().enumerate() {
                        if ok && let Some(slot) = tab.vis.faults.get_mut(i) {
                            *slot = visible;
                        }
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Points => {
                if !active_kind.is_some_and(|k| k.can_display(TreeObjectKind::PointSet)) {
                    return;
                }
                let mask: Vec<bool> = self
                    .point_sets
                    .iter()
                    .map(|ps| {
                        !respect_filter
                            || self.tree_item_matches(TreeGroup::Points, &[&ps.name])
                            || ps
                                .points
                                .iter()
                                .any(|pt| self.tree_item_matches(TreeGroup::Points, &[&pt.label]))
                    })
                    .collect();
                if let Some(tab) = self.active_viz_window_mut() {
                    for (i, ok) in mask.into_iter().enumerate() {
                        if ok && let Some(slot) = tab.vis.point_sets.get_mut(i) {
                            *slot = visible;
                        }
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Polygons => {
                if !active_kind.is_some_and(|k| k.can_display(TreeObjectKind::Polygon)) {
                    return;
                }
                let mask: Vec<bool> = self
                    .polygons
                    .iter()
                    .map(|p| {
                        !respect_filter
                            || self.tree_item_matches(TreeGroup::Polygons, &[&p.name, &p.category])
                    })
                    .collect();
                if let Some(tab) = self.active_viz_window_mut() {
                    for (i, ok) in mask.into_iter().enumerate() {
                        if ok && let Some(slot) = tab.vis.polygons.get_mut(i) {
                            *slot = visible;
                        }
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Wells => {
                if !active_kind.is_some_and(|k| k.can_display(TreeObjectKind::WellTrajectory)) {
                    return;
                }
                let mask: Vec<bool> = self
                    .wells
                    .iter()
                    .map(|w| {
                        !respect_filter
                            || self.tree_item_matches(TreeGroup::Wells, &[&w.name])
                            || w.logs
                                .iter()
                                .any(|l| self.tree_item_matches(TreeGroup::Wells, &[&l.name]))
                    })
                    .collect();
                if active_kind == Some(VizWindowKind::WellLogs) {
                    for (wi, ok) in mask.into_iter().enumerate() {
                        if ok {
                            self.set_well_in_log_tab(active_idx, wi, visible);
                        }
                    }
                } else {
                    if let Some(tab) = self.active_viz_window_mut() {
                        for (i, ok) in mask.into_iter().enumerate() {
                            if ok && let Some(slot) = tab.vis.wells.get_mut(i) {
                                *slot = visible;
                            }
                        }
                    }
                    self.apply_tab_to_runtime(active_idx);
                }
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
            TreeGroup::Geobodies => {
                if !active_kind.is_some_and(|k| k.can_display(TreeObjectKind::Geobody)) {
                    return;
                }
                let mask: Vec<bool> = self
                    .geobodies
                    .iter()
                    .map(|g| !respect_filter || self.tree_item_matches(TreeGroup::Geobodies, &[&g.name]))
                    .collect();
                if let Some(tab) = self.active_viz_window_mut() {
                    for (i, ok) in mask.into_iter().enumerate() {
                        if ok {
                            if i >= tab.vis.geobodies.len() {
                                tab.vis.geobodies.resize(i + 1, visible);
                            }
                            tab.vis.geobodies[i] = visible;
                        }
                    }
                }
                self.apply_tab_to_runtime(active_idx);
                self.dirty_section_2d = true;
                self.mark_frame_dirty();
            }
        }
    }

    /// Project-wide View All / Unselect All across every compatible object group in the active window.
    pub fn set_all_tree_objects_visible(&mut self, visible: bool) {
        self.normalize_all_window_vis();
        let active_idx = self.active_viz_tab;
        let active_kind = self.active_viz_kind();

        for st in &mut self.structures {
            st.visible = visible;
        }
        if visible {
            self.highlight.clear();
        }

        let has_vol = self.has_loaded_volume;
        let gridded_flags: Vec<bool> = (0..self.horizons.len())
            .map(|i| self.horizon_is_gridded_surface(i))
            .collect();
        let mut invalidated_map_tid: Option<u64> = None;
        if active_kind == Some(VizWindowKind::WellLogs) {
            let n = self.wells.len();
            for wi in 0..n {
                self.set_well_in_log_tab(active_idx, wi, visible);
            }
        } else if let Some(tab) = self.active_viz_window_mut() {
            let k = tab.kind;
            let surf_only = tab.is_surface_viewer();
            if surf_only {
                tab.vis.show_zslice = false;
                tab.vis.faults.fill(false);
                tab.vis.point_sets.fill(false);
                tab.vis.polygons.fill(false);
                tab.vis.wells.fill(false);
                tab.vis.geobodies.fill(false);
                for (i, slot) in tab.vis.horizons.iter_mut().enumerate() {
                    *slot = visible && gridded_flags.get(i).copied().unwrap_or(false);
                }
                if !visible {
                    tab.map_horizon_idx = None;
                    tab.title = format!("2D Surface #{}", tab.id);
                } else if tab.map_horizon_idx.is_none()
                    && let Some(first_i) = gridded_flags.iter().position(|&g| g)
                {
                    tab.map_horizon_idx = Some(first_i);
                }
                invalidated_map_tid = Some(tab.id);
            } else {
                if k == VizWindowKind::Scene3D {
                    if has_vol {
                        tab.vis.show_inline = visible;
                        tab.vis.show_crossline = visible;
                        tab.vis.show_zslice = visible;
                    }
                    if !visible {
                        tab.vis.show_cloud = false;
                    }
                    tab.vis.extra_slices.fill(visible);
                } else if k == VizWindowKind::Map2D && has_vol {
                    tab.vis.show_zslice = visible;
                    invalidated_map_tid = Some(tab.id);
                }
                if k.can_display(TreeObjectKind::HorizonSurface) {
                    tab.vis.horizons.fill(visible);
                    if k == VizWindowKind::Map2D && !visible {
                        tab.map_horizon_idx = None;
                    }
                }
                if k.can_display(TreeObjectKind::FaultSurface) {
                    tab.vis.faults.fill(visible);
                }
                if k.can_display(TreeObjectKind::PointSet) {
                    tab.vis.point_sets.fill(visible);
                }
                if k.can_display(TreeObjectKind::Polygon) {
                    tab.vis.polygons.fill(visible);
                }
                if k.can_display(TreeObjectKind::WellTrajectory) {
                    tab.vis.wells.fill(visible);
                }
                if k.can_display(TreeObjectKind::Geobody) {
                    tab.vis.geobodies.fill(visible);
                }
            }
        }
        if let Some(tid) = invalidated_map_tid {
            self.map_attr_cache_key = None;
            if let Some(c) = self.tab_caches.get_mut(&tid) {
                c.map_attr_cache_key = None;
            }
        }

        self.apply_tab_to_runtime(active_idx);
        self.dirty_interp = true;
        self.dirty_section_2d = true;
        self.mark_frame_dirty();
        self.status_msg = if visible {
            "Showing all compatible project objects".into()
        } else {
            "Unselected all project objects".into()
        };
    }

    /// Sticky top toolbar for the Project Tree: active window context, global search box,
    /// and global View All / Unselect All toggle.
    pub fn render_tree_pinned_controls(&self, cx: &mut Context<Self>) -> AnyElement {
        let active_tab = self.active_viz_window().cloned();
        let filter_compat = self.tree_filter_compatible;
        let (checked_cnt, total_cnt, cloud_on) = self.total_tree_vis_counts();
        let effective_any = checked_cnt > 0 || cloud_on;
        let all_checked = total_cnt > 0 && checked_cnt >= total_cnt;
        let master_state = if all_checked {
            CheckState::Checked
        } else if effective_any {
            CheckState::Partial
        } else {
            CheckState::Unchecked
        };
        let next_master_vis = !all_checked;

        let context_banner = if let Some(tab) = &active_tab {
            let accent = tab.kind.accent();
            div()
                .px(px(7.))
                .py(px(4.))
                .rounded(px(6.))
                .bg(c(0x131b29))
                .border_1()
                .border_color(c(accent))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(5.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.))
                        .overflow_hidden()
                        .child(icon(tab.kind.icon(), 12.0, accent))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(tab.title.clone()),
                        ),
                )
                .child(
                    div()
                        .id("tree-compat-filter")
                        .px(px(6.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(if filter_compat {
                            c(ACCENT_BLUE)
                        } else {
                            c(BG_CONTROL)
                        })
                        .hover(move |st| {
                            if filter_compat {
                                st.bg(c(ACCENT_BLUE))
                            } else {
                                st.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .flex_shrink_0()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(if filter_compat {
                            rgb(0xffffff)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.tree_filter_compatible = !this.tree_filter_compatible;
                                cx.notify();
                            }),
                        )
                        .child(if filter_compat { "Compat" } else { "All" }),
                )
        } else {
            div()
                .px(px(8.))
                .py(px(5.))
                .rounded(px(6.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .text_size(px(10.))
                .text_color(c(TEXT_MUTED))
                .child("No active window — click + New in the tab bar")
        };

        let global_focused = self.tree_active_search == Some(TreeSearchTarget::Global)
            || (self.tree_search_focused && self.tree_active_search.is_none());
        let mut search_bar = div()
            .id("tree-search-box")
            .px(px(7.))
            .py(px(4.))
            .rounded(px(6.))
            .bg(c(0x0d121b))
            .border_1()
            .border_color(if global_focused {
                c(ACCENT_BLUE)
            } else {
                c(BORDER_SUBTLE)
            })
            .flex()
            .items_center()
            .justify_between()
            .gap(px(5.))
            .cursor_text()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    cx.stop_propagation();
                    window.focus(&this.focus_handle);
                    this.focus_tree_search(TreeSearchTarget::Global);
                    cx.notify();
                }),
            )
            .child(icon(
                Icon::Search,
                11.5,
                if global_focused || !self.tree_search_query.is_empty() {
                    ACCENT_BLUE
                } else {
                    TEXT_MUTED
                },
            ))
            .child(
                div()
                    .flex_1()
                    .overflow_hidden()
                    .text_size(px(10.5))
                    .text_color(if self.tree_search_query.is_empty() {
                        c(TEXT_MUTED)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .child(if self.tree_search_query.is_empty() {
                        if global_focused {
                            "Search all objects...|".to_string()
                        } else {
                            "Search all objects...".to_string()
                        }
                    } else if global_focused {
                        format!("{}|", self.tree_search_query)
                    } else {
                        self.tree_search_query.clone()
                    }),
            );
        if !self.tree_search_query.is_empty() {
            search_bar = search_bar.child(
                div()
                    .id("tree-search-clear")
                    .px(px(4.))
                    .rounded(px(3.))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.tree_search_query.clear();
                            this.clear_tree_search_focus();
                            cx.notify();
                        }),
                    )
                    .child("×"),
            );
        }

        let vis_toggle_bar = div()
            .px(px(6.))
            .py(px(4.))
            .rounded(px(6.))
            .bg(c(0x101622))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(5.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .flex_1()
                    .child(tri_checkbox(
                        "tree-master-vis-cb",
                        master_state,
                        ACCENT_BLUE,
                        total_cnt > 0 || cloud_on,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_all_tree_objects_visible(next_master_vis);
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .id("tree-global-view-all")
                            .flex_1()
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(if all_checked {
                                rgba((ACCENT_BLUE << 8) | 0x38)
                            } else {
                                c(BG_CONTROL)
                            })
                            .border_1()
                            .border_color(if all_checked {
                                c(ACCENT_BLUE)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|s| s.bg(c(ACCENT_BLUE)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if all_checked {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_PRIMARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.set_all_tree_objects_visible(true);
                                    cx.notify();
                                }),
                            )
                            .child("View All"),
                    )
                    .child(
                        div()
                            .id("tree-global-unselect-all")
                            .flex_1()
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(if !effective_any && total_cnt > 0 {
                                c(0x281e24)
                            } else {
                                c(BG_CONTROL)
                            })
                            .border_1()
                            .border_color(if !effective_any && total_cnt > 0 {
                                c(0xf87171)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(if !effective_any && total_cnt > 0 {
                                c(0xfca5a5)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.set_all_tree_objects_visible(false);
                                    cx.notify();
                                }),
                            )
                            .child("Unselect All"),
                    ),
            )
            .child(
                div()
                    .px(px(4.5))
                    .py(px(1.5))
                    .rounded(px(4.))
                    .bg(c(0x0b0f17))
                    .flex_shrink_0()
                    .text_size(px(9.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if effective_any {
                        c(ACCENT_BLUE)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .child(format!("{checked_cnt}/{total_cnt}")),
            );

        div()
            .px(px(8.))
            .py(px(7.))
            .bg(c(0x0e131d))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(context_banner)
            .child(search_bar)
            .child(vis_toggle_bar)
            .into_any_element()
    }

    /// Compact inline search box + filtered `All` / `None` quick toggle rendered at the top of
    /// every expanded accordion group body.
    fn render_group_inline_toolbar(
        &self,
        group: TreeGroup,
        accent: u32,
        compatible: bool,
        has_items: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let gid = group as usize;
        let query = self.tree_group_raw_query(group).to_string();
        let focused = self.tree_active_search == Some(TreeSearchTarget::Group(group));

        let mut search_box = div()
            .id(("tree-grp-search", gid))
            .flex_1()
            .px(px(6.))
            .py(px(3.))
            .rounded(px(5.))
            .bg(c(0x090d14))
            .border_1()
            .border_color(if focused {
                c(accent)
            } else if !query.is_empty() {
                rgba((accent << 8) | 0x88)
            } else {
                c(BORDER_SUBTLE)
            })
            .flex()
            .items_center()
            .justify_between()
            .gap(px(4.))
            .cursor_text()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, window, cx| {
                    cx.stop_propagation();
                    window.focus(&this.focus_handle);
                    this.focus_tree_search(TreeSearchTarget::Group(group));
                    cx.notify();
                }),
            )
            .child(icon(
                Icon::Search,
                10.5,
                if focused || !query.is_empty() {
                    accent
                } else {
                    TEXT_MUTED
                },
            ))
            .child(
                div()
                    .flex_1()
                    .overflow_hidden()
                    .text_size(px(9.5))
                    .text_color(if query.is_empty() {
                        c(TEXT_MUTED)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .child(if query.is_empty() {
                        if focused {
                            format!("{}|", group.search_placeholder())
                        } else {
                            group.search_placeholder().to_string()
                        }
                    } else if focused {
                        format!("{query}|")
                    } else {
                        query.clone()
                    }),
            );

        if !query.is_empty() {
            search_box = search_box.child(
                div()
                    .id(("tree-grp-search-clr", gid))
                    .px(px(3.))
                    .rounded(px(3.))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_SECONDARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.tree_group_search.remove(&group);
                            if this.tree_active_search == Some(TreeSearchTarget::Group(group)) {
                                this.clear_tree_search_focus();
                            }
                            cx.notify();
                        }),
                    )
                    .child("×"),
            );
        }

        let mut bar = div()
            .flex()
            .items_center()
            .gap(px(4.))
            .pb(px(3.))
            .child(search_box);

        if compatible && has_items {
            bar = bar
                .child(
                    div()
                        .id(("tree-grp-all", gid))
                        .px(px(5.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(move |s| s.bg(c(accent)))
                        .cursor_pointer()
                        .flex_shrink_0()
                        .text_size(px(8.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_SECONDARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.set_group_objects_visible(group, true, true);
                                cx.notify();
                            }),
                        )
                        .child("All"),
                )
                .child(
                    div()
                        .id(("tree-grp-none", gid))
                        .px(px(5.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .flex_shrink_0()
                        .text_size(px(8.5))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(c(TEXT_MUTED))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.set_group_objects_visible(group, false, true);
                                cx.notify();
                            }),
                        )
                        .child("None"),
                );
        }

        bar.into_any_element()
    }

    /// Window-Scoped & Capability-Enforced Hierarchical Accordion Project Tree:
    /// - Every window kind (`Scene3D`, `Section2D`, `Map2D`, `WellLogs`) explicitly declares which
    ///   `TreeObjectKind`s it can display (`MultiToggle`, `ExclusiveSelect`, or `Unsupported`).
    /// - Every object group is a collapsible accordion panel with a header master tri-checkbox,
    ///   its own inline search box, and filtered `All` / `None` visibility controls.
    pub fn render_tab_object_tree(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.volume.survey();
        let max_il = s.n_il().saturating_sub(1).max(1) as f32;
        let max_xl = s.n_xl().saturating_sub(1).max(1) as f32;
        let max_z = s.n_z().saturating_sub(1).max(1) as f32;

        let active_tab = self.active_viz_window().cloned();
        let active_kind = self.active_viz_kind();
        let is_surface_viewer = active_tab.as_ref().is_some_and(|t| t.is_surface_viewer());
        let support_of = |obj: TreeObjectKind| -> DisplaySupport {
            active_tab
                .as_ref()
                .map(|t| t.supports_object(obj))
                .unwrap_or(DisplaySupport::Unsupported)
        };
        let filter_compat = self.tree_filter_compatible;

        let is_3d = active_kind == Some(VizWindowKind::Scene3D);
        let is_2d_sec = active_kind == Some(VizWindowKind::Section2D);
        let is_wheeler = active_kind == Some(VizWindowKind::Wheeler);
        let is_log = active_kind == Some(VizWindowKind::WellLogs);
        let is_xplot = active_kind == Some(VizWindowKind::Crossplot);
        let global_q = self.tree_search_query.trim().to_ascii_lowercase();

        let mut root = div().flex().flex_col().gap(px(5.));

        if let Some((_, ref buf)) = self.tree_rename_target {
            root = root.child(
                div()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x162236))
                    .border_1()
                    .border_color(c(ACCENT_BLUE))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(ACCENT_BLUE))
                                    .child("RENAME OBJECT (Enter / Esc)"),
                            )
                            .child(
                                div()
                                    .id("tree-rename-ok")
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(c(ACCENT_BLUE))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.commit_tree_rename();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Save"),
                            ),
                    )
                    .child(
                        div()
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(c(0x0b0e14))
                            .border_1()
                            .border_color(c(ACCENT_BLUE))
                            .text_size(px(11.))
                            .text_color(c(TEXT_PRIMARY))
                            .child(format!("{buf}|")),
                    ),
            );
        }

        // ---------------------------------------------------------------------
        // 0b. GEOLOGICAL STRUCTURES (Unified Faults / Salt / Gas / Horizons / Custom)
        // Hidden/disabled in dedicated 2D Surface Viewer (gridded surfaces only).
        // ---------------------------------------------------------------------
        if !is_surface_viewer || !filter_compat {
            let has_spot = self.highlight.is_spotlight_active();
            let (st_vis, st_tot) = self.group_vis_counts(TreeGroup::Structures);
            let st_open = !is_surface_viewer
                && (self.is_tree_group_open(TreeGroup::Structures)
                    || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Structures)));
            let st_filtered = !self.tree_group_raw_query(TreeGroup::Structures).trim().is_empty();
            let st_badge = if !is_surface_viewer && st_tot > 0 {
                format!("{st_vis}/{st_tot}")
            } else {
                format!("{}", self.structures.len())
            };
            let struct_action: Option<(
                &'static str,
                &'static str,
                Box<dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App)>,
            )> = if has_spot {
                Some((
                    "tree-struct-clear-spot",
                    "Show All",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.highlight.clear();
                        this.dirty_interp = true;
                        this.dirty_section_2d = true;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ))
            } else {
                Some((
                    "tree-struct-scan",
                    "✦ Scan",
                    Box::new(cx.listener(|this, _, window, cx| {
                        cx.stop_propagation();
                        this.insert_text_into_chat_composer(
                            "Interpret key geological structures (faults, salt diapirs, gas shows, horizons) from the seismic volume, register them as structures, and highlight them on the canvas.",
                            window,
                            cx,
                        );
                    })),
                ))
            };
            let st_next_vis = st_vis < st_tot;
            let mut struct_sec = accordion_group_section(
                "tree-sec-structures",
                Icon::Layers,
                "GEOLOGICAL STRUCTURES",
                st_badge,
                st_open,
                st_filtered,
                0xa78bfa,
                !is_surface_viewer,
                active_kind.map(|k| k.badge()),
                (!is_surface_viewer && st_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-structures",
                        CheckState::from_counts(st_vis, st_tot),
                        0xa78bfa,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(
                                TreeGroup::Structures,
                                st_next_vis,
                                false,
                            );
                            cx.notify();
                        }),
                    )
                }),
                struct_action,
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Structures);
                    cx.notify();
                }),
            );

            if st_open {
                let mut body = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Structures,
                    0xa78bfa,
                    true,
                    st_tot > 0,
                    cx,
                ));
                if self.structures.is_empty() {
                    body = body.child(empty_tree_hint(
                        "No structures yet — sketch a polygon or ask the Agent to interpret seismic.",
                    ));
                } else {
                    let mut list = div().flex().flex_col().gap(px(3.));
                    let mut rendered_st = 0usize;
                    for (si, st) in self.structures.iter().enumerate() {
                        if !self.tree_item_matches(
                            TreeGroup::Structures,
                            &[&st.name, &st.kind, &st.conclusion],
                        ) {
                            continue;
                        }
                        rendered_st += 1;
                        let st_id = st.id;
                        let st_name = st.name.clone();
                        let st_name_ask = st.name.clone();
                        let st_kind = seis_interp::canonical_kind_label(&st.kind);
                        let st_kind_ask = st_kind.clone();
                        let dot_hex = st.color_hex();
                        let is_spot = self.highlight.is_structure_highlighted(st);
                        let is_selected = self.selected_node == TreeSelection::Structure(si);
                        let visible = st.visible;
                        let (status_sym, status_col) = match st.status {
                            seis_interp::StructureStatus::Confirmed => ("✓", 0x34d399),
                            seis_interp::StructureStatus::Proposed => ("•", 0xfbbf24),
                            seis_interp::StructureStatus::Archived => ("◌", TEXT_MUTED),
                        };

                        list = list.child(
                            div()
                                .id(("tree-struct-row", si))
                                .px(px(6.))
                                .py(px(4.))
                                .rounded(px(5.))
                                .bg(if is_spot || is_selected {
                                    c(BG_ACTIVE_TINT)
                                } else {
                                    c(0x101622)
                                })
                                .border_1()
                                .border_color(if is_spot {
                                    c(dot_hex)
                                } else if is_selected {
                                    c(ACCENT_BLUE)
                                } else {
                                    rgba(0x00000000)
                                })
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(4.))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        this.clear_tree_search_focus();
                                        this.tree_context_menu = None;
                                        this.selected_node = TreeSelection::Structure(si);
                                        let multi = ev.modifiers.shift || ev.modifiers.control;
                                        this.spotlight_structure(st_id, multi, true);
                                        cx.notify();
                                    }),
                                )
                                .on_mouse_down(
                                    MouseButton::Right,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        cx.stop_propagation();
                                        this.selected_node = TreeSelection::Structure(si);
                                        this.tree_context_menu = Some((
                                            f32::from(ev.position.x),
                                            f32::from(ev.position.y),
                                            TreeContextTarget::Structure(si),
                                        ));
                                        cx.notify();
                                    }),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .overflow_hidden()
                                        .child(checkbox(
                                            ("tstruct-vis", si),
                                            visible,
                                            dot_hex,
                                            true,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                if let Some(st) = this.structures.get_mut(si) {
                                                    st.visible = !st.visible;
                                                    let next_vis = st.visible;
                                                    let refs = st.members.clone();
                                                    for gref in refs {
                                                        match gref {
                                                            seis_interp::GeometryRef::Horizon(ref name) => {
                                                                if let Some(h) = this.horizons.iter_mut().find(|h| &h.name == name) {
                                                                    h.visible = next_vis;
                                                                }
                                                            }
                                                            seis_interp::GeometryRef::Fault(ref name) => {
                                                                if let Some(f) = this.faults.iter_mut().find(|f| &f.name == name) {
                                                                    f.visible = next_vis;
                                                                }
                                                            }
                                                            seis_interp::GeometryRef::Geobody(ref name) => {
                                                                if let Some(g) = this.geobodies.iter_mut().find(|g| &g.name == name) {
                                                                    g.visible = next_vis;
                                                                }
                                                            }
                                                            seis_interp::GeometryRef::Polygon(ref name) => {
                                                                if let Some(p) = this.polygons.iter_mut().find(|p| &p.name == name) {
                                                                    p.visible = next_vis;
                                                                }
                                                            }
                                                            seis_interp::GeometryRef::PointSet(ref name) => {
                                                                if let Some(ps) = this.point_sets.iter_mut().find(|p| &p.name == name) {
                                                                    ps.visible = next_vis;
                                                                }
                                                            }
                                                            seis_interp::GeometryRef::RoiBox { .. } => {}
                                                        }
                                                    }
                                                    this.sync_runtime_into_active_tab();
                                                    this.has_unsaved_changes = true;
                                                    this.dirty_interp = true;
                                                    this.dirty_section_2d = true;
                                                    this.mark_frame_dirty();
                                                }
                                                cx.notify();
                                            }),
                                        ))
                                        .child(
                                            div()
                                                .w(px(7.))
                                                .h(px(7.))
                                                .flex_shrink_0()
                                                .rounded(px(4.))
                                                .bg(c(dot_hex)),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .font_weight(if is_spot || is_selected {
                                                    gpui::FontWeight::SEMIBOLD
                                                } else {
                                                    gpui::FontWeight::NORMAL
                                                })
                                                .text_color(if visible {
                                                    c(TEXT_PRIMARY)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child(st_name),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(3.))
                                        .flex_shrink_0()
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(status_col))
                                                .child(status_sym),
                                        )
                                        .child(
                                            div()
                                                .px(px(4.))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(c(0x162032))
                                                .text_size(px(8.))
                                                .text_color(c(dot_hex))
                                                .child(st_kind),
                                        )
                                        .child(
                                            div()
                                                .id(("tstruct-rmode", si))
                                                .px(px(3.5))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(if st.render_mode != seis_interp::StructureRenderMode::Solid {
                                                    c(0x1e2d44)
                                                } else {
                                                    c(BG_CONTROL)
                                                })
                                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                                .cursor_pointer()
                                                .text_size(px(7.5))
                                                .text_color(if st.render_mode != seis_interp::StructureRenderMode::Solid {
                                                    c(0x7dd3fc)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        cx.stop_propagation();
                                                        if let Some(s) = this.structures.get_mut(si) {
                                                            s.render_mode = s.render_mode.cycle_next();
                                                            this.has_unsaved_changes = true;
                                                            this.dirty_interp = true;
                                                            this.mark_frame_dirty();
                                                        }
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(st.render_mode.label()),
                                        )
                                        .child(
                                            div()
                                                .id(("tstruct-ask", si))
                                                .px(px(4.))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(c(BG_CONTROL))
                                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                                .cursor_pointer()
                                                .text_size(px(9.))
                                                .text_color(c(0xa78bfa))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, window, cx| {
                                                        cx.stop_propagation();
                                                        this.insert_text_into_chat_composer(
                                                            &format!(
                                                                "Inspect and verify structure \"{st_name_ask}\" ({st_kind_ask}) from the seismic volume:"
                                                            ),
                                                            window,
                                                            cx,
                                                        );
                                                    }),
                                                )
                                                .child("✦"),
                                        ),
                                ),
                        );
                    }
                    if rendered_st == 0 {
                        list = list.child(empty_tree_hint("No matching structures"));
                    }
                    body = body.child(list);
                }
                struct_sec = struct_sec.child(body);
            }
            root = root.child(struct_sec);
        }

        // ---------------------------------------------------------------------
        // 1. SEISMIC SURVEYS & VOLUMES
        //    (3D: IL+XL+Z+Cloud | 2D Sec: IL/XL | 2D Map: Z-Slice | Well Log: UNSUPPORTED)
        // ---------------------------------------------------------------------
        let il_sup = support_of(TreeObjectKind::SeismicInline);
        let xl_sup = support_of(TreeObjectKind::SeismicCrossline);
        let z_sup = support_of(TreeObjectKind::SeismicZSlice);
        let cloud_sup = support_of(TreeObjectKind::SeismicVolumeCloud);
        let any_seismic_sup = il_sup.is_supported()
            || xl_sup.is_supported()
            || z_sup.is_supported()
            || cloud_sup.is_supported();

        if any_seismic_sup || !filter_compat {
            let (sv_vis, sv_tot) = self.group_vis_counts(TreeGroup::Surveys);
            let sv_open = self.is_tree_group_open(TreeGroup::Surveys)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Surveys));
            let sv_filtered = !self.tree_group_raw_query(TreeGroup::Surveys).trim().is_empty();
            let vol_count_str = if !self.has_loaded_volume {
                "0".to_string()
            } else if sv_tot > 0 {
                format!("{sv_vis}/{sv_tot}")
            } else {
                format!("{} vol", self.volumes.len())
            };
            let sv_next_vis = sv_vis < sv_tot;
            let mut surveys_sec = accordion_group_section(
                "tree-sec-surveys",
                Icon::Cube3D,
                "SEISMIC VOLUMES & SLICES",
                &vol_count_str,
                sv_open,
                sv_filtered,
                ACCENT_ZSLICE,
                any_seismic_sup,
                active_kind.map(|k| k.badge()),
                (any_seismic_sup && sv_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-surveys",
                        CheckState::from_counts(sv_vis, sv_tot),
                        ACCENT_ZSLICE,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(TreeGroup::Surveys, sv_next_vis, false);
                            cx.notify();
                        }),
                    )
                }),
                if self.has_loaded_volume {
                    Some((
                        "tree-add-slice-hdr",
                        "+ Slice",
                        Box::new(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.open_add_slice_dialog(SliceAxis::Inline, None);
                            cx.notify();
                        })),
                    ))
                } else {
                    None
                },
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Surveys);
                    cx.notify();
                }),
            );

            if sv_open && !self.has_loaded_volume {
                surveys_sec = surveys_sec.child(
                    accordion_body()
                        .child(self.render_group_inline_toolbar(
                            TreeGroup::Surveys,
                            ACCENT_ZSLICE,
                            any_seismic_sup,
                            false,
                            cx,
                        ))
                        .child(empty_tree_hint(
                            "No seismic volume loaded yet — import a 3D SEG-Y or load a survey from the canvas.",
                        )),
                );
            } else if sv_open {
                let active_vol_id = self.volumes.active_id();
                let is_3d_tab = active_kind == Some(VizWindowKind::Scene3D);
                let any_primary_shown = active_tab.as_ref().is_some_and(|t| {
                    t.vis.show_inline || t.vis.show_crossline || t.vis.show_zslice || t.vis.show_cloud
                });
                let mut vol_list = div().flex().flex_col().gap(px(3.));

                // Compact quick Flattened <-> Unflattened (Original) <-> RGT switcher right inside the tree!
                let tree_has_flat = self.active_flattened_entry().is_some();
                let tree_has_rgt = self.active_rgt_entry().is_some();
                if tree_has_flat || tree_has_rgt {
                    let cur_mode = self.flatten_display_mode;
                    let tree_dom_btn = |id: &'static str,
                                        target: FlattenDisplayMode,
                                        lbl: &'static str,
                                        accent: u32,
                                        dark_txt: bool| {
                        let active = cur_mode == target;
                        div()
                            .id(id)
                            .flex_1()
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if active { c(accent) } else { c(BG_CONTROL) })
                            .hover(move |st| {
                                if active {
                                    st.bg(c(accent))
                                } else {
                                    st.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .flex()
                            .justify_center()
                            .text_size(px(9.))
                            .font_weight(if active {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if active {
                                if dark_txt {
                                    rgb(0x0b0e14)
                                } else {
                                    rgb(0xffffff)
                                }
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.set_flatten_display_mode(target);
                                    cx.notify();
                                }),
                            )
                            .child(lbl)
                    };
                    let mut dom_row = div()
                        .px(px(4.))
                        .py(px(3.))
                        .rounded(px(5.))
                        .bg(c(0x0d1421))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .gap(px(3.))
                        .child(tree_dom_btn(
                            "tvol-dom-orig",
                            FlattenDisplayMode::Original,
                            "Original",
                            ACCENT_BLUE,
                            false,
                        ));
                    if tree_has_flat {
                        dom_row = dom_row.child(tree_dom_btn(
                            "tvol-dom-flat",
                            FlattenDisplayMode::Flattened,
                            "Flattened",
                            0x34d399,
                            true,
                        ));
                    }
                    if tree_has_rgt {
                        dom_row = dom_row.child(tree_dom_btn(
                            "tvol-dom-rgt",
                            FlattenDisplayMode::Rgt,
                            "RGT",
                            0xf59e0b,
                            true,
                        ));
                    }
                    vol_list = vol_list.child(dom_row);
                }

                for entry in self.volumes.entries() {
                    if !self.tree_item_matches(
                        TreeGroup::Surveys,
                        &[&entry.meta.name, entry.meta.role.short_badge()],
                    ) {
                        continue;
                    }
                    let vid = entry.meta.id;
                    let is_active = vid == active_vol_id;
                    let is_vol_shown = if is_3d_tab {
                        is_active && any_primary_shown
                    } else {
                        is_active && any_seismic_sup
                    };
                    let role = entry.meta.role;
                    let is_flatten_derived = matches!(
                        role,
                        seis_io::VolumeRole::Flattened
                            | seis_io::VolumeRole::RelativeGeologicTime
                    );
                    let accent = role.accent_hex();
                    let name = entry.meta.name.clone();
                    let badge = role.short_badge();
                    let is_disk_backed = entry.meta.backing.is_disk_backed();
                    let toggle_ctrl: AnyElement = if !any_seismic_sup {
                        unsupported_slot()
                    } else if is_3d_tab {
                        checkbox(
                            ("tvol-cb", vid.0),
                            is_vol_shown,
                            accent,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                let cur_active = this.volumes.active_id() == vid;
                                let cur_shown = this.show_inline
                                    || this.show_crossline
                                    || this.show_zslice
                                    || this.vol_render.enabled;
                                if cur_active && cur_shown {
                                    this.show_inline = false;
                                    this.show_crossline = false;
                                    this.show_zslice = false;
                                    this.vol_render.enabled = false;
                                } else {
                                    if !cur_active {
                                        this.select_volume(vid);
                                    }
                                    this.show_inline = true;
                                    this.show_crossline = true;
                                    this.show_zslice = true;
                                }
                                this.sync_runtime_into_active_tab();
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        )
                    } else {
                        radio_box(
                            ("tvol-rad", vid.0),
                            is_active,
                            accent,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.select_volume(vid);
                                cx.notify();
                            }),
                        )
                    };
                    let mut row = div()
                        .id(("tree-vol-entry", vid.0))
                        .px(px(6.))
                        .py(px(3.5))
                        .rounded(px(5.))
                        .bg(if is_vol_shown {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(0x111722)
                        })
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(5.));
                    if is_flatten_derived {
                        row = row.ml(px(8.)).border_l_2().border_color(c(accent));
                    }
                    let mut right_badges = div().flex().items_center().gap(px(3.));
                    if is_active && is_flatten_derived {
                        right_badges = right_badges.child(
                            div()
                                .id(("tvol-unflat-quick", vid.0))
                                .px(px(4.5))
                                .py(px(1.))
                                .rounded(px(3.))
                                .bg(c(ACCENT_BLUE))
                                .hover(|st| st.bg(c(crate::theme::ACCENT_BLUE_HOVER)))
                                .cursor_pointer()
                                .text_size(px(8.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(0xffffff))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.set_flatten_display_mode(
                                            FlattenDisplayMode::Original,
                                        );
                                        cx.notify();
                                    }),
                                )
                                .child("Unflatten"),
                        );
                    }
                    right_badges = right_badges
                        .child(
                            div()
                                .px(px(3.5))
                                .py(px(1.))
                                .rounded(px(3.))
                                .bg(if is_disk_backed {
                                    c(0x0f2922)
                                } else {
                                    c(0x241d11)
                                })
                                .text_size(px(8.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(if is_disk_backed {
                                    c(0x34d399)
                                } else {
                                    c(0xfbbf24)
                                })
                                .child(if is_disk_backed { "DISK" } else { "RAM" }),
                        )
                        .child(
                            div()
                                .px(px(4.))
                                .py(px(1.))
                                .rounded(px(3.))
                                .bg(c(accent))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(rgb(0x0b0e14))
                                .child(badge),
                        );

                    vol_list = vol_list.child(
                        row.on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.clear_tree_search_focus();
                                    this.tree_context_menu = None;
                                    if !any_seismic_sup {
                                        this.open_compatible_window_for(
                                            TreeObjectKind::SeismicInline,
                                        );
                                        this.select_volume(vid);
                                    } else if is_3d_tab {
                                        let cur_active = this.volumes.active_id() == vid;
                                        let cur_shown = this.show_inline
                                            || this.show_crossline
                                            || this.show_zslice
                                            || this.vol_render.enabled;
                                        if cur_active && cur_shown {
                                            this.show_inline = false;
                                            this.show_crossline = false;
                                            this.show_zslice = false;
                                            this.vol_render.enabled = false;
                                        } else {
                                            if !cur_active {
                                                this.select_volume(vid);
                                            }
                                            this.show_inline = true;
                                            this.show_crossline = true;
                                            this.show_zslice = true;
                                        }
                                        this.sync_runtime_into_active_tab();
                                        this.mark_frame_dirty();
                                    } else {
                                        this.select_volume(vid);
                                    }
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::Volume(vid),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .overflow_x_hidden()
                                    .child(toggle_ctrl)
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(if is_vol_shown {
                                                gpui::FontWeight::SEMIBOLD
                                            } else {
                                                gpui::FontWeight::NORMAL
                                            })
                                            .text_color(if is_vol_shown {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_SECONDARY)
                                            })
                                            .child(name),
                                    ),
                            )
                            .child(right_badges),
                    );
                }

                let survey_badge = format!(
                    "{} · {}×{}×{}",
                    self.storage_label,
                    s.n_il(),
                    s.n_xl(),
                    s.n_z()
                );

                let il_checked = if is_2d_sec || is_wheeler {
                    active_tab
                        .as_ref()
                        .is_some_and(|t| t.section_axis == SliceAxis::Inline)
                } else {
                    il_sup.is_supported() && active_tab.as_ref().is_some_and(|t| t.vis.show_inline)
                };
                let xl_checked = if is_2d_sec || is_wheeler {
                    active_tab
                        .as_ref()
                        .is_some_and(|t| t.section_axis == SliceAxis::Crossline)
                } else {
                    xl_sup.is_supported()
                        && active_tab.as_ref().is_some_and(|t| t.vis.show_crossline)
                };
                let z_checked = if is_2d_sec {
                    active_tab
                        .as_ref()
                        .is_some_and(|t| t.section_axis == SliceAxis::ZSlice)
                } else {
                    z_sup.is_supported() && active_tab.as_ref().is_some_and(|t| t.vis.show_zslice)
                };
                let cloud_checked = cloud_sup.is_supported()
                    && active_tab.as_ref().is_some_and(|t| t.vis.show_cloud);

                let mut survey_body = accordion_body()
                    .child(self.render_group_inline_toolbar(
                        TreeGroup::Surveys,
                        ACCENT_ZSLICE,
                        any_seismic_sup,
                        sv_tot > 0,
                        cx,
                    ))
                    .child(vol_list)
                    .child(
                        div()
                            .px(px(6.))
                            .py(px(1.))
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(survey_badge),
                    );

                let il_label = format!("Inline {}", s.inline.value_at(self.il_idx));
                if (il_sup.is_supported() || !filter_compat)
                    && self.tree_item_matches(TreeGroup::Surveys, &[&il_label, "inline"])
                {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::Inline,
                        TreeObjectKind::SeismicInline,
                        il_label,
                        il_checked,
                        il_sup,
                        self.il_idx as f32 / max_il,
                        ACCENT_INLINE,
                        cx,
                    ));
                }
                let xl_label = format!("Crossline {}", s.crossline.value_at(self.xl_idx));
                if (xl_sup.is_supported() || !filter_compat)
                    && self.tree_item_matches(TreeGroup::Surveys, &[&xl_label, "crossline"])
                {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::Crossline,
                        TreeObjectKind::SeismicCrossline,
                        xl_label,
                        xl_checked,
                        xl_sup,
                        self.xl_idx as f32 / max_xl,
                        ACCENT_CROSSLINE,
                        cx,
                    ));
                }
                let z_label = format!(
                    "Z-Slice {:.0} {}",
                    s.z.value_at(self.z_idx),
                    s.z_domain.unit_label()
                );
                if (z_sup.is_supported() || !filter_compat)
                    && self.tree_item_matches(TreeGroup::Surveys, &[&z_label, "z-slice", "zslice"])
                {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::ZSlice,
                        TreeObjectKind::SeismicZSlice,
                        z_label,
                        z_checked,
                        z_sup,
                        self.z_idx as f32 / max_z,
                        ACCENT_ZSLICE,
                        cx,
                    ));
                }

                // User-added Georeferenced Slices (Inlines / Crosslines / Z-Slices of any volume, attribute, or geobody)
                for (ei, sl) in self.extra_slices.iter().enumerate() {
                    if !self.tree_item_matches(TreeGroup::Surveys, &[&sl.name]) {
                        continue;
                    }
                    let is_3d = active_kind == Some(VizWindowKind::Scene3D);
                    if !is_3d && filter_compat {
                        continue;
                    }
                    let sl_id = sl.id;
                    let sl_axis = sl.axis;
                    let accent = match sl.axis {
                        SliceAxis::Inline => ACCENT_INLINE,
                        SliceAxis::Crossline => ACCENT_CROSSLINE,
                        SliceAxis::ZSlice => ACCENT_ZSLICE,
                    };
                    let axis_tag = match sl.axis {
                        SliceAxis::Inline => "IL",
                        SliceAxis::Crossline => "XL",
                        SliceAxis::ZSlice => "Z",
                    };
                    let max_ax = self.slice_max_index(sl.axis).max(1) as f32;
                    let frac = sl.index as f32 / max_ax;
                    let checked = is_3d
                        && active_tab
                            .as_ref()
                            .and_then(|t| t.vis.extra_slices.get(ei).copied())
                            .unwrap_or(sl.visible);
                    let selected = self.selected_node == TreeSelection::ExtraSlice(sl_id);
                    let src_badge = self.slice_source_badge(&sl.source);
                    let sl_name = sl.name.clone();
                    let cmap_short = match sl.mapper.preset {
                        seis_core::ColormapPreset::ArStandard => "AR",
                        seis_core::ColormapPreset::PetrelRwb => "PTR",
                        seis_core::ColormapPreset::SeismicRwb => "RWB",
                        seis_core::ColormapPreset::SeismicBwr => "BWR",
                        seis_core::ColormapPreset::Grayscale => "GRY",
                        seis_core::ColormapPreset::Coherence => "COH",
                        seis_core::ColormapPreset::Viridis => "VIR",
                        seis_core::ColormapPreset::Spectrum => "SPC",
                        seis_core::ColormapPreset::Turbo => "TRB",
                        seis_core::ColormapPreset::Terrain => "TRN",
                        seis_core::ColormapPreset::Roma => "RMA",
                        seis_core::ColormapPreset::PetrelStructure => "PST",
                        seis_core::ColormapPreset::OpendTect => "ODT",
                        seis_core::ColormapPreset::Batlow => "BTL",
                    };

                    let cb_el: AnyElement = if is_3d {
                        checkbox(
                            ("tcb-esl", sl_id),
                            checked,
                            accent,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if let Some(tab) = this.active_viz_window_mut() {
                                    if ei >= tab.vis.extra_slices.len() {
                                        tab.vis.extra_slices.resize(ei + 1, true);
                                    }
                                    tab.vis.extra_slices[ei] = !tab.vis.extra_slices[ei];
                                }
                                let idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let mut row_card = div()
                        .id(("tree-esl", sl_id))
                        .px(px(6.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(if selected {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(0x101622)
                        })
                        .border_1()
                        .border_color(if selected {
                            c(accent)
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .flex()
                        .flex_col()
                        .gap(px(3.))
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.selected_node = TreeSelection::ExtraSlice(sl_id);
                                this.tree_context_menu = None;
                                cx.notify();
                            }),
                        )
                        .on_mouse_down(
                            MouseButton::Right,
                            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                this.selected_node = TreeSelection::ExtraSlice(sl_id);
                                this.tree_context_menu = Some((
                                    f32::from(ev.position.x),
                                    f32::from(ev.position.y),
                                    TreeContextTarget::ExtraSlice(sl_id),
                                ));
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .overflow_hidden()
                                        .child(cb_el)
                                        .child(
                                            div()
                                                .px(px(3.5))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(c(accent))
                                                .text_size(px(8.5))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(rgb(0x0b0e14))
                                                .child(axis_tag),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .font_weight(if selected {
                                                    gpui::FontWeight::SEMIBOLD
                                                } else {
                                                    gpui::FontWeight::NORMAL
                                                })
                                                .text_color(if checked || !is_3d {
                                                    c(TEXT_PRIMARY)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child(sl_name),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(3.))
                                        .child(
                                            div()
                                                .id(("esl-cm", sl_id))
                                                .px(px(4.))
                                                .py(px(1.))
                                                .rounded(px(3.))
                                                .bg(c(BG_CONTROL))
                                                .hover(|st| st.bg(c(ACCENT_BLUE)))
                                                .cursor_pointer()
                                                .text_size(px(8.5))
                                                .text_color(c(TEXT_SECONDARY))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        cx.stop_propagation();
                                                        this.cycle_extra_slice_colormap(sl_id);
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(cmap_short),
                                        )
                                        .child(
                                            div()
                                                .id(("esl-rm", sl_id))
                                                .px(px(4.))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .hover(|st| st.bg(c(0x4a1d24)))
                                                .cursor_pointer()
                                                .text_size(px(10.5))
                                                .text_color(c(TEXT_MUTED))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        cx.stop_propagation();
                                                        this.remove_extra_slice(sl_id);
                                                        cx.notify();
                                                    }),
                                                )
                                                .child("×"),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .pl(px(20.))
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(src_badge),
                        );

                    if is_3d {
                        row_card = row_card.child(sleek_slider(
                            ("esl-sl", sl_id),
                            frac,
                            accent,
                            cx.listener(move |this, t: &f32, _, cx| {
                                let max = this.slice_max_index(sl_axis) as f32;
                                this.set_extra_slice_index(sl_id, (*t * max).round() as usize);
                                this.note_interactive_motion();
                                cx.notify();
                            }),
                        ));
                    }

                    survey_body = survey_body.child(row_card);
                }

                // Intentional "+ Add Georeferenced Slice..." action button right inside the Slices tree
                if any_seismic_sup {
                    survey_body = survey_body.child(
                        div()
                            .id("tree-add-slice-btn")
                            .px(px(8.))
                            .py(px(4.5))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .gap(px(5.))
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(c(ACCENT_ZSLICE))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_add_slice_dialog(SliceAxis::Inline, None);
                                    cx.notify();
                                }),
                            )
                            .child(icon(Icon::Plus, 11.0, ACCENT_ZSLICE))
                            .child("Add Inline / Crossline / Attribute Slice..."),
                    );
                }

                // 3D Volume Cloud (ONLY displayable in Scene3D!)
                if (cloud_sup.is_supported() || !filter_compat)
                    && self.tree_item_matches(TreeGroup::Surveys, &["3D Volume Cloud", "cloud"])
                {
                    let cloud_control: AnyElement = if cloud_sup.is_supported() {
                        checkbox(
                            "tcb-cloud",
                            cloud_checked,
                            ACCENT_CLOUD,
                            true,
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::SeismicVolumeCloud)
                                {
                                    tab.vis.show_cloud = !tab.vis.show_cloud;
                                }
                                let idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let cloud_right: AnyElement = if cloud_sup.is_supported() {
                        div()
                            .text_size(px(9.5))
                            .text_color(if cloud_checked {
                                c(ACCENT_CLOUD)
                            } else {
                                c(TEXT_MUTED)
                            })
                            .child(if cloud_checked { "ON" } else { "OFF" })
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            "open-compat-cloud",
                            TreeObjectKind::SeismicVolumeCloud.compatible_hint(),
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_compatible_window_for(TreeObjectKind::SeismicVolumeCloud);
                                cx.notify();
                            }),
                        )
                    };

                    survey_body = survey_body.child(
                        div()
                            .id("tree-vol-cloud")
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if self.selected_node == TreeSelection::VolumeCloud {
                                c(BG_ACTIVE_TINT)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.selected_node = TreeSelection::VolumeCloud;
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(cloud_control)
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(if cloud_sup.is_supported() && cloud_checked
                                            {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_MUTED)
                                            })
                                            .child("3D Volume Cloud"),
                                    ),
                            )
                            .child(cloud_right),
                    );
                }

                // Random Line 2D quick link (when not filtered out)
                if (!filter_compat || any_seismic_sup)
                    && self.tree_item_matches(
                        TreeGroup::Surveys,
                        &["Random Line 2D Traverse", "random"],
                    )
                {
                    survey_body = survey_body.child(
                        div()
                            .id("tree-randline")
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.drawer_open = true;
                                    this.drawer_tab = DrawerTab::RandomLine;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(icon(Icon::Wiggles, 12.0, ACCENT_BLUE))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(c(TEXT_SECONDARY))
                                            .child("Random Line 2D Traverse"),
                                    ),
                            )
                            .child(mini_badge("Drawer")),
                    );
                }

                if is_3d && cloud_checked {
                    let db_f = (self.vol_render.deadband / 0.92).clamp(0.0, 1.0);
                    let den_f = ((self.vol_render.density - 0.2) / 5.8).clamp(0.0, 1.0);
                    let mode_row = div()
                        .flex()
                        .flex_wrap()
                        .gap(px(3.))
                        .children(VolumeOpacityMode::ALL.into_iter().enumerate().map(|(mi, mode)| {
                            let active = self.vol_render.opacity_mode == mode;
                            div()
                                .id(("tree-vmode", mi))
                                .px(px(5.5))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(if active { c(ACCENT_CLOUD) } else { c(BG_CONTROL) })
                                .hover(move |s| {
                                    if active {
                                        s.bg(c(ACCENT_CLOUD))
                                    } else {
                                        s.bg(c(BG_HOVER))
                                    }
                                })
                                .cursor_pointer()
                                .text_size(px(9.5))
                                .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.set_volume_opacity_mode(mode);
                                        cx.notify();
                                    }),
                                )
                                .child(mode.label())
                        }));
                    survey_body = survey_body.child(
                        div()
                            .pl(px(14.))
                            .pr(px(4.))
                            .pt(px(2.))
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(mode_row)
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Opacity Deadband")
                                    .child(format!("{:.0}%", self.vol_render.deadband * 100.0)),
                            )
                            .child(sleek_slider(
                                "tree-sl-db",
                                db_f,
                                ACCENT_CLOUD,
                                cx.listener(|this, t: &f32, _, cx| {
                                    this.vol_render.deadband = (*t * 0.92).clamp(0.0, 0.92);
                                    this.note_interactive_motion();
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Cloud Density")
                                    .child(format!("{:.1}×", self.vol_render.density)),
                            )
                            .child(sleek_slider(
                                "tree-sl-den",
                                den_f,
                                ACCENT_CLOUD,
                                cx.listener(|this, t: &f32, _, cx| {
                                    this.vol_render.density = (0.2 + *t * 5.8).clamp(0.2, 6.0);
                                    this.note_interactive_motion();
                                    cx.notify();
                                }),
                            )),
                    );
                }

                surveys_sec = surveys_sec.child(survey_body);
            }
            root = root.child(surveys_sec);
        }

        // ---------------------------------------------------------------------
        // 2. SURFACES & HORIZONS (3D mesh / 2D Section line / 2D Map contour | UNSUPPORTED in Log)
        // ---------------------------------------------------------------------
        let hor_sup = support_of(TreeObjectKind::HorizonSurface);
        if hor_sup.is_supported() || !filter_compat {
            let (hor_vis, hor_tot) = self.group_vis_counts(TreeGroup::Surfaces);
            let hor_open = self.is_tree_group_open(TreeGroup::Surfaces)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Surfaces));
            let hor_filtered = !self.tree_group_raw_query(TreeGroup::Surfaces).trim().is_empty();
            let hor_badge = if hor_sup.is_supported() && hor_tot > 0 {
                format!("{hor_vis}/{hor_tot}")
            } else {
                format!("{}", self.horizons.len())
            };
            let hor_next_vis = hor_vis < hor_tot;
            let mut surfaces_sec = accordion_group_section(
                "tree-sec-surfaces",
                Icon::Horizon,
                "SURFACES & HORIZONS",
                hor_badge,
                hor_open,
                hor_filtered,
                ACCENT_HORIZON,
                hor_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (hor_sup.is_supported() && hor_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-surfaces",
                        CheckState::from_counts(hor_vis, hor_tot),
                        ACCENT_HORIZON,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(
                                TreeGroup::Surfaces,
                                hor_next_vis,
                                false,
                            );
                            cx.notify();
                        }),
                    )
                }),
                Some((
                    "tree-add-hor",
                    "+ New",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.add_new_horizon();
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Surfaces);
                    cx.notify();
                }),
            );

            if hor_open {
                let mut list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Surfaces,
                    ACCENT_HORIZON,
                    hor_sup.is_supported(),
                    !self.horizons.is_empty(),
                    cx,
                ));
                let mut rendered_hor = 0usize;
                for (idx, h) in self.horizons.iter().enumerate() {
                    if !self.tree_item_matches(TreeGroup::Surfaces, &[&h.name]) {
                        continue;
                    }
                    rendered_hor += 1;
                    let active = self.active_horizon == idx
                        && self.selected_node == TreeSelection::Horizon(idx);
                    let checked = active_tab
                        .as_ref()
                        .and_then(|t| t.vis.horizons.get(idx).copied())
                        .unwrap_or(h.visible);
                    let name = h.name.clone();
                    let picks = self.horizon_cached_stats(idx).0;
                    let is_gridded = self.horizon_is_gridded_surface(idx);
                    let row_supported = hor_sup.is_supported() && (!is_surface_viewer || is_gridded);

                    let ctrl: AnyElement = if row_supported {
                        checkbox(
                            ("tcb-hor", idx),
                            checked,
                            ACCENT_HORIZON,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.normalize_all_window_vis();
                                let mut invalidated_tid: Option<u64> = None;
                                let hor_names: Vec<String> =
                                    this.horizons.iter().map(|h| h.name.clone()).collect();
                                let h_name = hor_names.get(idx).cloned().unwrap_or_default();
                                let gridded_mask: Vec<bool> = (0..this.horizons.len())
                                    .map(|i| this.horizon_is_gridded_surface(i))
                                    .collect();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.supports_object(TreeObjectKind::HorizonSurface).is_supported()
                                    && let Some(slot) = tab.vis.horizons.get_mut(idx)
                                {
                                    *slot = !*slot;
                                    let now_checked = *slot;
                                    if tab.kind == VizWindowKind::Map2D {
                                        invalidated_tid = Some(tab.id);
                                        if now_checked {
                                            tab.map_horizon_idx = Some(idx);
                                            if tab.is_surface_viewer() {
                                                tab.title = format!("2D Surface: {h_name}");
                                            }
                                        } else if tab.map_horizon_idx == Some(idx) {
                                            let next_checked = tab
                                                .vis
                                                .horizons
                                                .iter()
                                                .enumerate()
                                                .find(|&(i, &v)| {
                                                    v && gridded_mask.get(i).copied().unwrap_or(false)
                                                })
                                                .map(|(i, _)| i);
                                            tab.map_horizon_idx = next_checked;
                                            if tab.is_surface_viewer() {
                                                if let Some(ni) = next_checked
                                                    && let Some(nh_name) = hor_names.get(ni)
                                                {
                                                    tab.title = format!("2D Surface: {nh_name}");
                                                } else {
                                                    tab.title = format!("2D Surface #{}", tab.id);
                                                }
                                            }
                                        }
                                    }
                                }
                                if let Some(tid) = invalidated_tid {
                                    this.map_attr_cache_key = None;
                                    if let Some(c) = this.tab_caches.get_mut(&tid) {
                                        c.map_attr_cache_key = None;
                                    }
                                }
                                let active_idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(active_idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let right_el: AnyElement = if row_supported {
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!("{picks}")),
                            )
                            .when(is_gridded, |r| {
                                r.child(
                                    div()
                                        .id(("tree-hor-2d-btn", idx))
                                        .px(px(5.))
                                        .py(px(1.))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|st| st.bg(c(ACCENT_HORIZON)))
                                        .cursor_pointer()
                                        .text_size(px(9.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(ACCENT_HORIZON))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.add_surface_map_tab(Some(idx));
                                                cx.notify();
                                            }),
                                        )
                                        .child("2D"),
                                )
                            })
                            .into_any_element()
                    } else if is_surface_viewer && !is_gridded {
                        div()
                            .px(px(4.5))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(c(0x141923))
                            .text_size(px(8.5))
                            .text_color(c(TEXT_MUTED))
                            .child("not gridded")
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            ("open-compat-hor", idx),
                            TreeObjectKind::HorizonSurface.compatible_hint(),
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.add_surface_map_tab(Some(idx));
                                cx.notify();
                            }),
                        )
                    };

                    list = list.child(
                        div()
                            .id(("tree-hor", idx))
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if active {
                                c(BG_ACTIVE_TINT)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.active_horizon = idx;
                                    this.selected_node = TreeSelection::Horizon(idx);
                                    this.tree_context_menu = None;
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.active_horizon = idx;
                                    this.selected_node = TreeSelection::Horizon(idx);
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::Horizon(idx),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(ctrl)
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(if checked && hor_sup.is_supported() {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_MUTED)
                                            })
                                            .child(name),
                                    ),
                            )
                            .child(right_el),
                    );
                }
                if rendered_hor == 0 {
                    list = list.child(empty_tree_hint(if self.horizons.is_empty() {
                        "No horizons yet — click + New"
                    } else {
                        "No matching horizons"
                    }));
                }
                surfaces_sec = surfaces_sec.child(list);
            }
            root = root.child(surfaces_sec);
        }

        // ---------------------------------------------------------------------
        // 3. FAULTS (3D / 2D Section / 2D Map | UNSUPPORTED in Log)
        // ---------------------------------------------------------------------
        let flt_sup = support_of(TreeObjectKind::FaultSurface);
        if flt_sup.is_supported() || !filter_compat {
            let (flt_vis, flt_tot) = self.group_vis_counts(TreeGroup::Faults);
            let flt_open = self.is_tree_group_open(TreeGroup::Faults)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Faults));
            let flt_filtered = !self.tree_group_raw_query(TreeGroup::Faults).trim().is_empty();
            let flt_badge = if flt_sup.is_supported() && flt_tot > 0 {
                format!("{flt_vis}/{flt_tot}")
            } else {
                format!("{}", self.faults.len())
            };
            let flt_next_vis = flt_vis < flt_tot;
            let mut faults_sec = accordion_group_section(
                "tree-sec-faults",
                Icon::Fault,
                "FAULTS",
                flt_badge,
                flt_open,
                flt_filtered,
                ACCENT_FAULT,
                flt_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (flt_sup.is_supported() && flt_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-faults",
                        CheckState::from_counts(flt_vis, flt_tot),
                        ACCENT_FAULT,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(TreeGroup::Faults, flt_next_vis, false);
                            cx.notify();
                        }),
                    )
                }),
                Some((
                    "tree-add-flt",
                    "+ Stick",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                        if let Some(f) = this.faults.get_mut(fi) {
                            f.start_new_stick();
                        }
                        this.interaction_mode = InteractionMode::PickFaultStick;
                        this.status_msg =
                            "Click along a fault plane in 3D or 2D to pick stick".into();
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Faults);
                    cx.notify();
                }),
            );

            if flt_open {
                let mut list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Faults,
                    ACCENT_FAULT,
                    flt_sup.is_supported(),
                    !self.faults.is_empty(),
                    cx,
                ));
                let mut rendered_flt = 0usize;
                for (idx, flt) in self.faults.iter().enumerate() {
                    if !self.tree_item_matches(TreeGroup::Faults, &[&flt.name]) {
                        continue;
                    }
                    rendered_flt += 1;
                    let checked = active_tab
                        .as_ref()
                        .and_then(|t| t.vis.faults.get(idx).copied())
                        .unwrap_or(flt.visible);
                    let name = flt.name.clone();
                    let pts = flt.total_points();

                    let ctrl: AnyElement = if flt_sup.is_supported() {
                        checkbox(
                            ("tcb-flt", idx),
                            checked,
                            ACCENT_FAULT,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.normalize_all_window_vis();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::FaultSurface)
                                    && let Some(slot) = tab.vis.faults.get_mut(idx)
                                {
                                    *slot = !*slot;
                                }
                                let active_idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(active_idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let right_el: AnyElement = if flt_sup.is_supported() {
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .child(format!("{pts} pts"))
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            ("open-compat-flt", idx),
                            TreeObjectKind::FaultSurface.compatible_hint(),
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_compatible_window_for(TreeObjectKind::FaultSurface);
                                cx.notify();
                            }),
                        )
                    };

                    list = list.child(
                        div()
                            .id(("tree-flt", idx))
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if self.selected_node == TreeSelection::Fault(idx) {
                                c(BG_ACTIVE_TINT)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.active_fault = idx;
                                    this.selected_node = TreeSelection::Fault(idx);
                                    this.tree_context_menu = None;
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.active_fault = idx;
                                    this.selected_node = TreeSelection::Fault(idx);
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::Fault(idx),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(ctrl)
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(if checked && flt_sup.is_supported() {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_MUTED)
                                            })
                                            .child(name),
                                    ),
                            )
                            .child(right_el),
                    );
                }
                if rendered_flt == 0 {
                    list = list.child(empty_tree_hint(if self.faults.is_empty() {
                        "No faults yet — click + Stick"
                    } else {
                        "No matching faults"
                    }));
                }
                faults_sec = faults_sec.child(list);
            }
            root = root.child(faults_sec);
        }

        // ---------------------------------------------------------------------
        // 4. POINT SETS & PICKS (3D / 2D Section / 2D Map | UNSUPPORTED in Log)
        // ---------------------------------------------------------------------
        let pt_sup = support_of(TreeObjectKind::PointSet);
        if pt_sup.is_supported() || !filter_compat {
            let (ps_vis, ps_tot) = self.group_vis_counts(TreeGroup::Points);
            let ps_open = self.is_tree_group_open(TreeGroup::Points)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Points));
            let ps_filtered = !self.tree_group_raw_query(TreeGroup::Points).trim().is_empty();
            let total_pts: usize = self.point_sets.iter().map(|p| p.points.len()).sum();
            let ps_badge = if pt_sup.is_supported() && ps_tot > 0 {
                format!("{ps_vis}/{ps_tot}")
            } else {
                format!("{total_pts}")
            };
            let ps_next_vis = ps_vis < ps_tot;
            let mut points_sec = accordion_group_section(
                "tree-sec-points",
                Icon::TargetPin,
                "POINT SETS & PICKS",
                ps_badge,
                ps_open,
                ps_filtered,
                ACCENT_POINT,
                pt_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (pt_sup.is_supported() && ps_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-points",
                        CheckState::from_counts(ps_vis, ps_tot),
                        ACCENT_POINT,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(TreeGroup::Points, ps_next_vis, false);
                            cx.notify();
                        }),
                    )
                }),
                Some((
                    "tree-add-pt",
                    "+ Pick",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.interaction_mode =
                            if this.interaction_mode == InteractionMode::PickPoint {
                                InteractionMode::Navigate
                            } else {
                                InteractionMode::PickPoint
                            };
                        this.status_msg =
                            "Click any 3D slice or 2D section to drop a 3D point".into();
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Points);
                    cx.notify();
                }),
            );

            if ps_open {
                let mut list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Points,
                    ACCENT_POINT,
                    pt_sup.is_supported(),
                    !self.point_sets.is_empty(),
                    cx,
                ));
                let any_pt_filter = !global_q.is_empty() || ps_filtered;
                let mut rendered_ps = 0usize;
                for (p_idx, ps) in self.point_sets.iter().enumerate() {
                    let any_pt_match = ps
                        .points
                        .iter()
                        .any(|pt| self.tree_item_matches(TreeGroup::Points, &[&pt.label]));
                    if !self.tree_item_matches(TreeGroup::Points, &[&ps.name]) && !any_pt_match {
                        continue;
                    }
                    rendered_ps += 1;
                    let checked = active_tab
                        .as_ref()
                        .and_then(|t| t.vis.point_sets.get(p_idx).copied())
                        .unwrap_or(ps.visible);
                    let name = ps.name.clone();
                    let count = ps.points.len();

                    let ctrl: AnyElement = if pt_sup.is_supported() {
                        checkbox(
                            ("tcb-ps", p_idx),
                            checked,
                            ACCENT_POINT,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.normalize_all_window_vis();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::PointSet)
                                    && let Some(slot) = tab.vis.point_sets.get_mut(p_idx)
                                {
                                    *slot = !*slot;
                                }
                                let active_idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(active_idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let right_el: AnyElement = if pt_sup.is_supported() {
                        div()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_POINT))
                            .child(format!("{count} pts"))
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            ("open-compat-ps", p_idx),
                            TreeObjectKind::PointSet.compatible_hint(),
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_compatible_window_for(TreeObjectKind::PointSet);
                                cx.notify();
                            }),
                        )
                    };

                    list = list.child(
                        div()
                            .id(("tree-ps", p_idx))
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if self.selected_node == TreeSelection::PointSet(p_idx) {
                                c(BG_ACTIVE_TINT)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.active_pointset = p_idx;
                                    this.selected_node = TreeSelection::PointSet(p_idx);
                                    this.tree_context_menu = None;
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.active_pointset = p_idx;
                                    this.selected_node = TreeSelection::PointSet(p_idx);
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::PointSet(p_idx),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(ctrl)
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(if checked && pt_sup.is_supported() {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_MUTED)
                                            })
                                            .child(name),
                                    ),
                            )
                            .child(right_el),
                    );

                    if pt_sup.is_supported() {
                        let show_all_pts = self
                            .tree_expanded_pointsets
                            .get(p_idx)
                            .copied()
                            .unwrap_or(false)
                            || any_pt_filter;
                        let matching_pts: Vec<_> = ps
                            .points
                            .iter()
                            .enumerate()
                            .filter(|(_, pt)| {
                                self.tree_item_matches(TreeGroup::Points, &[&ps.name, &pt.label])
                            })
                            .collect();
                        let limit = if show_all_pts { matching_pts.len() } else { 6 };
                        for &(i, pt) in matching_pts.iter().take(limit) {
                            let il_f = pt.il_f;
                            let xl_f = pt.xl_f;
                            let z_f = pt.z_f;
                            let z_val = s.z.start + z_f * s.z.step;
                            list = list.child(
                                div()
                                    .id(("tree-pt-item", (p_idx << 16) | i))
                                    .pl(px(22.))
                                    .pr(px(6.))
                                    .py(px(2.5))
                                    .rounded(px(4.))
                                    .hover(|st| st.bg(c(BG_HOVER)))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.set_slice_index(
                                                SliceAxis::Inline,
                                                il_f.round() as usize,
                                            );
                                            this.set_slice_index(
                                                SliceAxis::Crossline,
                                                xl_f.round() as usize,
                                            );
                                            this.set_slice_index(
                                                SliceAxis::ZSlice,
                                                z_f.round() as usize,
                                            );
                                            this.camera.target = seis_interp::grid_to_scene(
                                                this.volume.survey(),
                                                il_f,
                                                xl_f,
                                                z_f,
                                                this.z_exaggeration,
                                            );
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(5.))
                                            .child(
                                                div()
                                                    .w(px(5.))
                                                    .h(px(5.))
                                                    .rounded(px(3.))
                                                    .bg(c(ACCENT_POINT)),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(c(TEXT_SECONDARY))
                                                    .child(pt.label.clone()),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .text_color(c(TEXT_MUTED))
                                            .child(format!("{z_val:.0}{}", s.z_domain.unit_label())),
                                    ),
                            );
                        }
                        if matching_pts.len() > 6 && !any_pt_filter {
                            let remaining = matching_pts.len() - 6;
                            list = list.child(
                                div()
                                    .id(("tree-pt-more", p_idx))
                                    .pl(px(22.))
                                    .py(px(2.))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(c(ACCENT_BLUE))
                                    .hover(|s| s.text_color(c(TEXT_PRIMARY)))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            if p_idx >= this.tree_expanded_pointsets.len() {
                                                this.tree_expanded_pointsets
                                                    .resize(p_idx + 1, false);
                                            }
                                            this.tree_expanded_pointsets[p_idx] =
                                                !this.tree_expanded_pointsets[p_idx];
                                            cx.notify();
                                        }),
                                    )
                                    .child(if show_all_pts {
                                        "Show fewer points".to_string()
                                    } else {
                                        format!("+{remaining} more points...")
                                    }),
                            );
                        }
                    }
                }
                if rendered_ps == 0 {
                    list = list.child(empty_tree_hint(if self.point_sets.is_empty() {
                        "No point sets yet"
                    } else {
                        "No matching point sets"
                    }));
                }
                points_sec = points_sec.child(list);
            }
            root = root.child(points_sec);
        }

        // ---------------------------------------------------------------------
        // 4b. POLYGONS (General-purpose 2D/3D delineation & ROI boundaries)
        //     (MultiToggle in 3D, 2D Section, 2D Map; UNSUPPORTED in Well Log)
        // ---------------------------------------------------------------------
        let poly_sup = support_of(TreeObjectKind::Polygon);
        if poly_sup.is_supported() || !filter_compat {
            let (poly_vis, poly_tot) = self.group_vis_counts(TreeGroup::Polygons);
            let poly_open = self.is_tree_group_open(TreeGroup::Polygons)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Polygons));
            let poly_filtered = !self.tree_group_raw_query(TreeGroup::Polygons).trim().is_empty();
            let poly_badge = if poly_sup.is_supported() && poly_tot > 0 {
                format!("{poly_vis}/{poly_tot}")
            } else {
                format!("{}", self.polygons.len())
            };
            let poly_next_vis = poly_vis < poly_tot;
            let mut poly_sec = accordion_group_section(
                "tree-sec-polygons",
                Icon::Polygon,
                "POLYGONS",
                poly_badge,
                poly_open,
                poly_filtered,
                0x38bdf8,
                poly_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (poly_sup.is_supported() && poly_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-polygons",
                        CheckState::from_counts(poly_vis, poly_tot),
                        0x38bdf8,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(
                                TreeGroup::Polygons,
                                poly_next_vis,
                                false,
                            );
                            cx.notify();
                        }),
                    )
                }),
                Some((
                    "tree-add-polygon",
                    "+ Poly",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.add_new_polygon("General");
                        this.interaction_mode = InteractionMode::PickPolygon;
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Polygons);
                    cx.notify();
                }),
            );

            if poly_open {
                let mut list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Polygons,
                    0x38bdf8,
                    poly_sup.is_supported(),
                    !self.polygons.is_empty(),
                    cx,
                ));
                let mut rendered_poly = 0usize;
                for (p_idx, poly) in self.polygons.iter().enumerate() {
                    if !self.tree_item_matches(TreeGroup::Polygons, &[&poly.name, &poly.category]) {
                        continue;
                    }
                    rendered_poly += 1;
                    let checked = active_tab
                        .as_ref()
                        .and_then(|t| t.vis.polygons.get(p_idx).copied())
                        .unwrap_or(poly.visible);
                    let col_hex = ((poly.color[0] * 255.0) as u32) << 16
                        | ((poly.color[1] * 255.0) as u32) << 8
                        | ((poly.color[2] * 255.0) as u32);
                    let name = poly.name.clone();
                    let vcount = poly.vertices.len();
                    let area_km2 = poly.metrics(s).area_km2;
                    let badge_txt = if poly.closed && vcount >= 3 {
                        format!("{vcount}v · {area_km2:.2} km²")
                    } else {
                        format!("{vcount}v")
                    };

                    let ctrl: AnyElement = if poly_sup.is_supported() {
                        checkbox(
                            ("tcb-poly", p_idx),
                            checked,
                            col_hex,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.normalize_all_window_vis();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::Polygon)
                                    && let Some(slot) = tab.vis.polygons.get_mut(p_idx)
                                {
                                    *slot = !*slot;
                                }
                                let active_idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(active_idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };

                    let right_el: AnyElement = if poly_sup.is_supported() {
                        div()
                            .text_size(px(9.5))
                            .text_color(c(col_hex))
                            .child(badge_txt)
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            ("open-compat-poly", p_idx),
                            TreeObjectKind::Polygon.compatible_hint(),
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_compatible_window_for(TreeObjectKind::Polygon);
                                cx.notify();
                            }),
                        )
                    };

                    list = list.child(
                        div()
                            .id(("tree-poly", p_idx))
                            .px(px(6.))
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if self.selected_node == TreeSelection::Polygon(p_idx) {
                                c(BG_ACTIVE_TINT)
                            } else {
                                rgba(0x00000000)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .flex()
                            .items_center()
                            .justify_between()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.active_polygon = p_idx;
                                    this.selected_node = TreeSelection::Polygon(p_idx);
                                    this.tree_context_menu = None;
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.active_polygon = p_idx;
                                    this.selected_node = TreeSelection::Polygon(p_idx);
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::Polygon(p_idx),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(ctrl)
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(if checked && poly_sup.is_supported() {
                                                c(TEXT_PRIMARY)
                                            } else {
                                                c(TEXT_MUTED)
                                            })
                                            .child(name),
                                    ),
                            )
                            .child(right_el),
                    );
                }
                if rendered_poly == 0 {
                    list = list.child(empty_tree_hint(if self.polygons.is_empty() {
                        "No polygons yet — click + Poly to draw"
                    } else {
                        "No matching polygons"
                    }));
                }
                poly_sec = poly_sec.child(list);
            }
            root = root.child(poly_sec);
        }

        // ---------------------------------------------------------------------
        // 5. WELLS & LOGS
        //    - Wells: MultiToggle in 3D, 2D Section, 2D Map, AND Well Log (multi-well section)!
        //    - Log Curves / Seismic Tie / Synthetic: MultiToggle ONLY in Well Log (explicit unless pinned!);
        //      UNSUPPORTED in 3D / 2D Section / 2D Map.
        // ---------------------------------------------------------------------
        let well_sup = support_of(TreeObjectKind::WellTrajectory);
        let curve_sup = support_of(TreeObjectKind::WellLogCurve);
        let tie_sup = support_of(TreeObjectKind::SeismicWellTie);

        if well_sup.is_supported() || curve_sup.is_supported() || !filter_compat {
            let (wl_vis, wl_tot) = self.group_vis_counts(TreeGroup::Wells);
            let wl_open = self.is_tree_group_open(TreeGroup::Wells)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Wells));
            let wl_filtered = !self.tree_group_raw_query(TreeGroup::Wells).trim().is_empty();
            let wl_badge = if well_sup.is_supported() && wl_tot > 0 {
                format!("{wl_vis}/{wl_tot}")
            } else {
                format!("{}", self.wells.len())
            };
            let wl_next_vis = wl_vis < wl_tot;
            let mut wells_sec = accordion_group_section(
                "tree-sec-wells",
                Icon::Well,
                "WELLS & LOGS",
                wl_badge,
                wl_open,
                wl_filtered,
                ACCENT_WELL,
                well_sup.is_supported() || curve_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (well_sup.is_supported() && wl_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-wells",
                        CheckState::from_counts(wl_vis, wl_tot),
                        ACCENT_WELL,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(TreeGroup::Wells, wl_next_vis, false);
                            cx.notify();
                        }),
                    )
                }),
                Some((
                    "tree-add-las",
                    "+ LAS",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.import_las_well_dialog();
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Wells);
                    cx.notify();
                }),
            );

            if wl_open {
                let mut list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Wells,
                    ACCENT_WELL,
                    well_sup.is_supported(),
                    !self.wells.is_empty(),
                    cx,
                ));
                let mut rendered_wells = 0usize;
                for (w_idx, w) in self.wells.iter().enumerate() {
                    let any_curve_match = w
                        .logs
                        .iter()
                        .any(|l| self.tree_item_matches(TreeGroup::Wells, &[&l.name]));
                    if !self.tree_item_matches(TreeGroup::Wells, &[&w.name]) && !any_curve_match {
                        continue;
                    }
                    rendered_wells += 1;
                let checked = active_tab
                    .as_ref()
                    .and_then(|t| t.vis.wells.get(w_idx).copied())
                    .unwrap_or(if is_log { false } else { w.visible });
                let expanded = self.expanded_wells.get(w_idx).copied().unwrap_or(true);
                let w_name = w.name.clone();
                let well_pinned = self.is_well_pinned(w_idx);

                let well_ctrl: AnyElement = match well_sup {
                    DisplaySupport::MultiToggle | DisplaySupport::ExclusiveSelect => checkbox(
                        ("tcb-well", w_idx),
                        checked,
                        ACCENT_WELL,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            let active_idx = this.active_viz_tab;
                            if this.active_viz_kind() == Some(VizWindowKind::WellLogs) {
                                this.toggle_well_in_log_tab(active_idx, w_idx);
                            } else {
                                this.normalize_all_window_vis();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::WellTrajectory)
                                    && let Some(slot) = tab.vis.wells.get_mut(w_idx)
                                {
                                    *slot = !*slot;
                                }
                                this.apply_tab_to_runtime(active_idx);
                            }
                            cx.notify();
                        }),
                    ),
                    DisplaySupport::Unsupported => unsupported_slot(),
                };

                let mut well_right = div().flex().items_center().gap(px(3.));
                if is_log {
                    well_right = well_right.child(pin_btn(
                        ("tpin-well", w_idx),
                        well_pinned,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_pin_well(w_idx);
                            cx.notify();
                        }),
                    ));
                } else {
                    well_right = well_right.child(
                        div()
                            .id(("tree-well-logs-btn", w_idx))
                            .px(px(6.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(ACCENT_BLUE)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_log_view_for(w_idx, None);
                                    cx.notify();
                                }),
                            )
                            .child("Log Tab"),
                    );
                }

                list = list.child(
                    div()
                        .id(("tree-well", w_idx))
                        .px(px(6.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(if self.selected_node == TreeSelection::Well(w_idx) {
                            c(BG_ACTIVE_TINT)
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .flex()
                        .items_center()
                        .justify_between()
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if let Some(exp) = this.expanded_wells.get_mut(w_idx) {
                                    *exp = !*exp;
                                }
                                this.active_well = w_idx;
                                this.selected_node = TreeSelection::Well(w_idx);
                                this.tree_context_menu = None;
                                cx.notify();
                            }),
                        )
                        .on_mouse_down(
                            MouseButton::Right,
                            cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                this.active_well = w_idx;
                                this.selected_node = TreeSelection::Well(w_idx);
                                this.tree_context_menu = Some((
                                    f32::from(ev.position.x),
                                    f32::from(ev.position.y),
                                    TreeContextTarget::Well(w_idx),
                                ));
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .text_color(c(TEXT_MUTED))
                                        .child(if expanded { "▾" } else { "▸" }),
                                )
                                .child(well_ctrl)
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(if checked && well_sup.is_supported() {
                                            c(TEXT_PRIMARY)
                                        } else {
                                            c(TEXT_MUTED)
                                        })
                                        .child(w_name),
                                ),
                        )
                        .child(well_right),
                );

                // Child Log Curves, Seismic Tie & Synthetic — explicit checkboxes ONLY in Well Log windows!
                if expanded && (curve_sup.is_supported() || !filter_compat) {
                    if tie_sup.is_supported() {
                        let tie_checked = active_tab
                            .as_ref()
                            .is_some_and(|t| t.vis.is_tie_checked(w_idx));
                        let tie_pinned = self.is_track_pinned(TRACK_KEY_SEISMIC_TIE);
                        list = list.child(
                            div()
                                .id(("tree-wtie", w_idx))
                                .pl(px(22.))
                                .pr(px(6.))
                                .py(px(2.5))
                                .rounded(px(4.))
                                .hover(|st| st.bg(c(BG_HOVER)))
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .child(checkbox(
                                            ("tcb-wtie", w_idx),
                                            tie_checked,
                                            ACCENT_ZSLICE,
                                            true,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                let active_idx = this.active_viz_tab;
                                                this.toggle_tie_in_log_tab(active_idx, w_idx);
                                                cx.notify();
                                            }),
                                        ))
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(if tie_checked {
                                                    c(TEXT_PRIMARY)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child("Seismic Well-Tie"),
                                        ),
                                )
                                .child(pin_btn(
                                    ("tpin-wtie", w_idx),
                                    tie_pinned,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.toggle_pin_track(TRACK_KEY_SEISMIC_TIE);
                                        cx.notify();
                                    }),
                                )),
                        );

                        let syn_checked = active_tab
                            .as_ref()
                            .is_some_and(|t| t.vis.is_synth_checked(w_idx));
                        let syn_pinned = self.is_track_pinned(TRACK_KEY_SYNTHETIC);
                        list = list.child(
                            div()
                                .id(("tree-wsyn", w_idx))
                                .pl(px(22.))
                                .pr(px(6.))
                                .py(px(2.5))
                                .rounded(px(4.))
                                .hover(|st| st.bg(c(BG_HOVER)))
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .child(checkbox(
                                            ("tcb-wsyn", w_idx),
                                            syn_checked,
                                            ACCENT_HORIZON,
                                            true,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                let active_idx = this.active_viz_tab;
                                                this.toggle_synth_in_log_tab(active_idx, w_idx);
                                                cx.notify();
                                            }),
                                        ))
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(if syn_checked {
                                                    c(TEXT_PRIMARY)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child(format!(
                                                    "Ricker Synthetic ({:.0}Hz)",
                                                    self.log_wavelet_hz
                                                )),
                                        ),
                                )
                                .child(pin_btn(
                                    ("tpin-wsyn", w_idx),
                                    syn_pinned,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.toggle_pin_track(TRACK_KEY_SYNTHETIC);
                                        cx.notify();
                                    }),
                                )),
                        );
                    }

                    for (c_idx, log) in w.logs.iter().enumerate() {
                        if !self.tree_item_matches(TreeGroup::Wells, &[&w.name, &log.name]) {
                            continue;
                        }
                        let sel = self.selected_node == TreeSelection::WellLog(w_idx, c_idx);
                        let curve_checked = if is_xplot {
                            log.name.eq_ignore_ascii_case(&self.xplot_x_curve)
                                || log.name.eq_ignore_ascii_case(&self.xplot_y_curve)
                        } else {
                            active_tab
                                .as_ref()
                                .is_some_and(|t| t.vis.is_curve_checked(w_idx, c_idx))
                        };
                        let label = format!("{} ({})", log.name, log.unit);
                        let curve_key = log.name.to_ascii_uppercase();
                        let curve_name_for_xplot = log.name.clone();
                        let curve_name_for_row = log.name.clone();
                        let curve_pinned = self.is_track_pinned(&curve_key);
                        let packed_id = (w_idx << 16) | c_idx;

                        let curve_ctrl: AnyElement = if curve_sup.is_supported() {
                            checkbox(
                                ("tcb-wlog", packed_id),
                                curve_checked,
                                ACCENT_CROSSLINE,
                                true,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.selected_node = TreeSelection::WellLog(w_idx, c_idx);
                                    if this.active_viz_kind() == Some(VizWindowKind::Crossplot) {
                                        this.assign_crossplot_curve(&curve_name_for_xplot);
                                    } else {
                                        let active_idx = this.active_viz_tab;
                                        this.toggle_curve_in_log_tab(active_idx, w_idx, c_idx);
                                    }
                                    cx.notify();
                                }),
                            )
                        } else {
                            unsupported_slot()
                        };

                        let right_el: AnyElement = if is_xplot {
                            let axis_lbl = if log.name.eq_ignore_ascii_case(&self.xplot_x_curve) {
                                Some(("X", ACCENT_INLINE))
                            } else if log.name.eq_ignore_ascii_case(&self.xplot_y_curve) {
                                Some(("Y", ACCENT_ZSLICE))
                            } else {
                                None
                            };
                            if let Some((lbl, col)) = axis_lbl {
                                div()
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(c(col))
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0b0e14))
                                    .child(lbl)
                                    .into_any_element()
                            } else {
                                div().into_any_element()
                            }
                        } else if curve_sup.is_supported() {
                            let pin_key = curve_key.clone();
                            pin_btn(
                                ("tpin-wlog", packed_id),
                                curve_pinned,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.toggle_pin_track(&pin_key);
                                    cx.notify();
                                }),
                            )
                        } else {
                            compat_open_badge(
                                ("open-compat-wlog", packed_id),
                                TreeObjectKind::WellLogCurve.compatible_hint(),
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_log_view_for(w_idx, Some(c_idx));
                                    cx.notify();
                                }),
                            )
                        };

                        list = list.child(
                            div()
                                .id(("tree-wlog", packed_id))
                                .pl(px(22.))
                                .pr(px(6.))
                                .py(px(2.5))
                                .rounded(px(4.))
                                .bg(if sel {
                                    c(BG_ACTIVE_TINT)
                                } else {
                                    rgba(0x00000000)
                                })
                                .hover(|st| st.bg(c(BG_HOVER)))
                                .flex()
                                .items_center()
                                .justify_between()
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.selected_node = TreeSelection::WellLog(w_idx, c_idx);
                                        if this.active_viz_kind() == Some(VizWindowKind::WellLogs)
                                        {
                                            let active_idx = this.active_viz_tab;
                                            this.toggle_curve_in_log_tab(active_idx, w_idx, c_idx);
                                        } else if this.active_viz_kind()
                                            == Some(VizWindowKind::Crossplot)
                                        {
                                            this.assign_crossplot_curve(&curve_name_for_row);
                                        } else {
                                            this.open_log_view_for(w_idx, Some(c_idx));
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .child(curve_ctrl)
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(if curve_sup.is_supported()
                                                    && curve_checked
                                                {
                                                    c(TEXT_PRIMARY)
                                                } else {
                                                    c(TEXT_MUTED)
                                                })
                                                .child(label),
                                        ),
                                )
                                .child(right_el),
                        );
                    }
                }
            }
                if rendered_wells == 0 {
                    list = list.child(empty_tree_hint(if self.wells.is_empty() {
                        "No wells imported — click + LAS"
                    } else {
                        "No matching wells or curves"
                    }));
                }
                wells_sec = wells_sec.child(list);
            }
            root = root.child(wells_sec);
        }

        // ---------------------------------------------------------------------
        // 5b. 3D GEOBODIES (shown cleanly once extracted — with live 3D mesh checkboxes!)
        // ---------------------------------------------------------------------
        let gb_sup = support_of(TreeObjectKind::Geobody);
        if !self.geobodies.is_empty() && (gb_sup.is_supported() || !filter_compat) {
            let (gb_vis, gb_tot) = self.group_vis_counts(TreeGroup::Geobodies);
            let gb_open = self.is_tree_group_open(TreeGroup::Geobodies)
                || (!global_q.is_empty() && self.group_has_global_match(TreeGroup::Geobodies));
            let gb_filtered = !self.tree_group_raw_query(TreeGroup::Geobodies).trim().is_empty();
            let gb_count = if gb_sup.is_supported() && gb_tot > 0 {
                format!("{gb_vis}/{gb_tot}")
            } else {
                self.geobodies.len().to_string()
            };
            let gb_next_vis = gb_vis < gb_tot;
            let mut gb_sec = accordion_group_section(
                "tree-sec-geobodies",
                Icon::Cloud3D,
                "3D GEOBODIES",
                &gb_count,
                gb_open,
                gb_filtered,
                ACCENT_HORIZON,
                gb_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                (gb_sup.is_supported() && gb_tot > 0).then(|| {
                    tri_checkbox(
                        "tgrp-cb-geobodies",
                        CheckState::from_counts(gb_vis, gb_tot),
                        ACCENT_HORIZON,
                        true,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.set_group_objects_visible(
                                TreeGroup::Geobodies,
                                gb_next_vis,
                                false,
                            );
                            cx.notify();
                        }),
                    )
                }),
                None,
                cx.listener(|this, _, _, cx| {
                    this.toggle_tree_group(TreeGroup::Geobodies);
                    cx.notify();
                }),
            );
            if gb_open {
                let mut g_list = accordion_body().child(self.render_group_inline_toolbar(
                    TreeGroup::Geobodies,
                    ACCENT_HORIZON,
                    gb_sup.is_supported(),
                    !self.geobodies.is_empty(),
                    cx,
                ));
                let mut rendered_gb = 0usize;
                for (gi, gb) in self.geobodies.iter().enumerate() {
                    if !self.tree_item_matches(TreeGroup::Geobodies, &[&gb.name]) {
                        continue;
                    }
                    rendered_gb += 1;
                    let focus = [
                        gb.centroid_grid[0].round() as usize,
                        gb.centroid_grid[1].round() as usize,
                        gb.centroid_grid[2].round() as usize,
                    ];
                    let checked = gb_sup.is_supported()
                        && active_tab
                            .as_ref()
                            .and_then(|t| t.vis.geobodies.get(gi).copied())
                            .unwrap_or(gb.visible);
                    let ctrl: AnyElement = if gb_sup.is_supported() {
                        checkbox(
                            ("tcb-gb", gi),
                            checked,
                            ACCENT_HORIZON,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::Geobody)
                                {
                                    if gi >= tab.vis.geobodies.len() {
                                        tab.vis.geobodies.resize(gi + 1, true);
                                    }
                                    tab.vis.geobodies[gi] = !tab.vis.geobodies[gi];
                                }
                                let idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(idx);
                                cx.notify();
                            }),
                        )
                    } else {
                        unsupported_slot()
                    };
                    g_list = g_list.child(
                        div()
                            .id(("tree-gb-row", gi))
                            .px(px(6.))
                            .py(px(3.5))
                            .rounded(px(5.))
                            .bg(if self.selected_node == TreeSelection::Geobody(gi) {
                                c(BG_ACTIVE_TINT)
                            } else {
                                c(0x111722)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(5.))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.selected_node = TreeSelection::Geobody(gi);
                                    this.tree_context_menu = None;
                                    this.focus_grid_point(focus);
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.selected_node = TreeSelection::Geobody(gi);
                                    this.tree_context_menu = Some((
                                        f32::from(ev.position.x),
                                        f32::from(ev.position.y),
                                        TreeContextTarget::Geobody(gi),
                                    ));
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .child(ctrl)
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .child(gb.name.clone()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(9.))
                                                    .text_color(c(TEXT_MUTED))
                                                    .child(format!(
                                                        "GRV {:.2}M m³ · SNR {:.1}x",
                                                        gb.gross_rock_volume_m3 / 1e6,
                                                        gb.snr
                                                    )),
                                            ),
                                    ),
                            ),
                    );
                }
                if rendered_gb == 0 {
                    g_list = g_list.child(empty_tree_hint("No matching geobodies"));
                }
                gb_sec = gb_sec.child(g_list);
            }
            root = root.child(gb_sec);
        }

        // ---------------------------------------------------------------------
        // 6. 3D SCENE DISPLAY CARD (only applicable when active window is Scene3D!)
        // ---------------------------------------------------------------------
        if is_3d {
            let z_exag_frac = ((self.z_exaggeration - 0.25) / 2.75).clamp(0.0, 1.0);
            let display_sec = div()
                .flex()
                .flex_col()
                .gap(px(6.))
                .p(px(9.))
                .rounded(px(9.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_SECONDARY))
                        .child("3D SCENE DISPLAY"),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_PRIMARY))
                                .child("Survey Box & Grid"),
                        )
                        .child(toggle_switch(
                            "tree-sw-bbox",
                            self.show_bbox,
                            ACCENT_BLUE,
                            cx.listener(|this, _, _, cx| {
                                this.show_bbox = !this.show_bbox;
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .text_size(px(11.))
                                .text_color(c(TEXT_MUTED))
                                .child("Vertical Stretch")
                                .child(format!("{:.2}x", self.z_exaggeration)),
                        )
                        .child(sleek_slider(
                            "tree-sl-zexag",
                            z_exag_frac,
                            ACCENT_BLUE,
                            cx.listener(|this, t: &f32, _, cx| {
                                this.z_exaggeration = 0.25 + *t * 2.75;
                                this.dirty_geom = true;
                                this.dirty_interp = true;
                                this.note_interactive_motion();
                                cx.notify();
                            }),
                        )),
                );
            root = root.child(display_sec);
        }

        root.into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_slice_item(
        &self,
        axis: SliceAxis,
        obj_kind: TreeObjectKind,
        label: String,
        checked: bool,
        support: DisplaySupport,
        frac: f32,
        accent: u32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let aid = axis as usize;
        let selected = self.selected_node == TreeSelection::Slice(axis);
        let supported = support.is_supported();

        let ctrl: AnyElement = match support {
            DisplaySupport::MultiToggle => checkbox(
                ("tcb-sl", aid),
                checked,
                accent,
                true,
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    if let Some(tab) = this.active_viz_window_mut()
                        && tab.kind.can_display(obj_kind)
                    {
                        match axis {
                            SliceAxis::Inline => tab.vis.show_inline = !tab.vis.show_inline,
                            SliceAxis::Crossline => {
                                tab.vis.show_crossline = !tab.vis.show_crossline
                            }
                            SliceAxis::ZSlice => tab.vis.show_zslice = !tab.vis.show_zslice,
                        }
                    }
                    let idx = this.active_viz_tab;
                    this.apply_tab_to_runtime(idx);
                    cx.notify();
                }),
            ),
            DisplaySupport::ExclusiveSelect => radio_box(
                ("trb-sl", aid),
                checked,
                accent,
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    if let Some(tab) = this.active_viz_window_mut()
                        && tab.kind.can_display(obj_kind)
                    {
                        if tab.kind == VizWindowKind::Section2D {
                            tab.section_axis = axis;
                            tab.section_well_composite = false;
                            tab.title = format!("2D {}", axis.label());
                        } else if tab.kind == VizWindowKind::Wheeler {
                            tab.section_axis = axis;
                            tab.title = format!("Wheeler {}", axis.label());
                            this.wheeler_cache_key = None;
                        }
                    }
                    let idx = this.active_viz_tab;
                    this.apply_tab_to_runtime(idx);
                    this.dirty_section_2d = true;
                    cx.notify();
                }),
            ),
            DisplaySupport::Unsupported => unsupported_slot(),
        };

        let right_controls: AnyElement = if supported {
            div()
                .flex()
                .items_center()
                .gap(px(3.))
                .child(
                    div()
                        .id(("open-2d-sl", aid))
                        .px(px(5.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|st| st.bg(c(ACCENT_BLUE)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_2d_window_for(axis);
                                cx.notify();
                            }),
                        )
                        .child(if axis == SliceAxis::ZSlice {
                            "Map"
                        } else {
                            "2D"
                        }),
                )
                .child(step_btn(
                    ("tdec-sl", aid),
                    "−",
                    cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.nudge_slice(axis, -1);
                        cx.notify();
                    }),
                ))
                .child(step_btn(
                    ("tinc-sl", aid),
                    "+",
                    cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.nudge_slice(axis, 1);
                        cx.notify();
                    }),
                ))
                .into_any_element()
        } else {
            compat_open_badge(
                ("open-compat-sl", aid),
                obj_kind.compatible_hint(),
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.open_compatible_window_for(obj_kind);
                    cx.notify();
                }),
            )
        };

        let mut container = div()
            .id(("tree-sl-row", aid))
            .flex()
            .flex_col()
            .gap(px(2.))
            .px(px(6.))
            .py(px(4.))
            .rounded(px(6.))
            .bg(if selected {
                c(0x182334)
            } else {
                rgba(0x00000000)
            })
            .hover(|st| st.bg(c(BG_HOVER)))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    this.selected_node = TreeSelection::Slice(axis);
                    this.tree_context_menu = None;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(ctrl)
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(if checked && supported {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_MUTED)
                                    })
                                    .child(label),
                            ),
                    )
                    .child(right_controls),
            );

        // Only show the live slice slider when this slice can be displayed in the active window!
        if supported {
            container = container.child(sleek_slider(
                ("tsl-sl", aid),
                frac,
                accent,
                cx.listener(move |this, t: &f32, _, cx| {
                    let max = this.slice_max_index(axis) as f32;
                    this.set_slice_index(axis, (*t * max).round() as usize);
                    this.note_interactive_motion();
                    cx.notify();
                }),
            ));
        }

        container.into_any_element()
    }

    pub fn assign_crossplot_curve(&mut self, curve_name: &str) {
        if self.xplot_x_curve.eq_ignore_ascii_case(curve_name) {
            std::mem::swap(&mut self.xplot_x_curve, &mut self.xplot_y_curve);
        } else if self.xplot_y_curve.eq_ignore_ascii_case(curve_name) {
            std::mem::swap(&mut self.xplot_x_curve, &mut self.xplot_y_curve);
        } else {
            self.xplot_x_curve = self.xplot_y_curve.clone();
            self.xplot_y_curve = curve_name.to_string();
        }
        self.xplot_brush = None;
        self.status_msg = format!(
            "Crossplot axes: X = {}, Y = {}",
            self.xplot_x_curve, self.xplot_y_curve
        );
    }

    /// Handle keyboard input for the Input Tree search bar or inline rename input.
    pub fn handle_tree_key(&mut self, ev: &KeyDownEvent) -> bool {
        if let Some((_, ref mut buf)) = self.tree_rename_target {
            match ev.keystroke.key.as_str() {
                "escape" => {
                    self.tree_rename_target = None;
                    return true;
                }
                "enter" | "return" => {
                    self.commit_tree_rename();
                    return true;
                }
                "backspace" => {
                    buf.pop();
                    return true;
                }
                _ => {
                    if let Some(ch) = &ev.keystroke.key_char
                        && !ev.keystroke.modifiers.control
                        && !ev.keystroke.modifiers.platform
                        && !ev.keystroke.modifiers.alt
                    {
                        for c in ch.chars() {
                            if !c.is_control() && buf.len() < 48 {
                                buf.push(c);
                            }
                        }
                        return true;
                    }
                    return true;
                }
            }
        }
        let active_search = self.tree_active_search.or_else(|| {
            self.tree_search_focused
                .then_some(TreeSearchTarget::Global)
        });
        if let Some(target) = active_search {
            match ev.keystroke.key.as_str() {
                "escape" => {
                    self.clear_tree_search_focus();
                    return true;
                }
                "enter" | "return" => {
                    self.clear_tree_search_focus();
                    return true;
                }
                "backspace" => {
                    let q = match target {
                        TreeSearchTarget::Global => &mut self.tree_search_query,
                        TreeSearchTarget::Group(g) => self.tree_group_search.entry(g).or_default(),
                    };
                    if ev.keystroke.modifiers.control {
                        q.clear();
                    } else {
                        q.pop();
                    }
                    return true;
                }
                "delete" => {
                    return true;
                }
                _ => {
                    if let Some(ch) = &ev.keystroke.key_char
                        && !ev.keystroke.modifiers.control
                        && !ev.keystroke.modifiers.platform
                        && !ev.keystroke.modifiers.alt
                    {
                        let q = match target {
                            TreeSearchTarget::Global => &mut self.tree_search_query,
                            TreeSearchTarget::Group(g) => {
                                self.tree_group_search.entry(g).or_default()
                            }
                        };
                        for c in ch.chars() {
                            if !c.is_control() && q.len() < 48 {
                                q.push(c);
                            }
                        }
                        return true;
                    }
                    // Consume unmodified single-key presses while any tree search box is focused
                    // so shortcuts like 1-4, R, M, F, [ ] don't fire while typing.
                    if !ev.keystroke.modifiers.control && !ev.keystroke.modifiers.platform {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn start_tree_rename(&mut self, target: TreeContextTarget) {
        let current_name = match target {
            TreeContextTarget::Volume(vid) => self
                .volumes
                .get(vid)
                .map(|e| e.meta.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::ExtraSlice(id) => self
                .extra_slices
                .iter()
                .find(|s| s.id == id)
                .map(|s| s.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Horizon(i) => self
                .horizons
                .get(i)
                .map(|h| h.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Fault(i) => self
                .faults
                .get(i)
                .map(|f| f.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::PointSet(i) => self
                .point_sets
                .get(i)
                .map(|p| p.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Polygon(i) => self
                .polygons
                .get(i)
                .map(|p| p.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Well(i) => self
                .wells
                .get(i)
                .map(|w| w.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Geobody(i) => self
                .geobodies
                .get(i)
                .map(|g| g.name.clone())
                .unwrap_or_default(),
            TreeContextTarget::Structure(i) => self
                .structures
                .get(i)
                .map(|st| st.name.clone())
                .unwrap_or_default(),
        };
        if !current_name.is_empty() {
            self.tree_rename_target = Some((target, current_name));
            self.clear_tree_search_focus();
        }
    }

    pub fn commit_tree_rename(&mut self) {
        let Some((target, new_name)) = self.tree_rename_target.take() else {
            return;
        };
        let trimmed = new_name.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        match target {
            TreeContextTarget::Volume(vid) => {
                self.volumes.rename(vid, trimmed.clone());
            }
            TreeContextTarget::ExtraSlice(id) => {
                if let Some(sl) = self.extra_slices.iter_mut().find(|s| s.id == id) {
                    sl.name = trimmed.clone();
                }
            }
            TreeContextTarget::Horizon(i) => {
                if let Some(h) = self.horizons.get_mut(i) {
                    h.name = trimmed.clone();
                }
            }
            TreeContextTarget::Fault(i) => {
                if let Some(f) = self.faults.get_mut(i) {
                    f.name = trimmed.clone();
                }
            }
            TreeContextTarget::PointSet(i) => {
                if let Some(p) = self.point_sets.get_mut(i) {
                    p.name = trimmed.clone();
                }
            }
            TreeContextTarget::Polygon(i) => {
                if let Some(p) = self.polygons.get_mut(i) {
                    p.name = trimmed.clone();
                }
            }
            TreeContextTarget::Well(i) => {
                if let Some(w) = self.wells.get_mut(i) {
                    w.name = trimmed.clone();
                }
            }
            TreeContextTarget::Geobody(i) => {
                if let Some(g) = self.geobodies.get_mut(i) {
                    g.name = trimmed.clone();
                }
            }
            TreeContextTarget::Structure(i) => {
                if let Some(st) = self.structures.get_mut(i) {
                    st.name = trimmed.clone();
                    self.has_unsaved_changes = true;
                }
            }
        }
        self.status_msg = format!("Renamed object to '{trimmed}'");
    }

    pub fn delete_tree_target(&mut self, target: TreeContextTarget) {
        match target {
            TreeContextTarget::Volume(vid) => {
                let old_rel = self
                    .volumes
                    .get(vid)
                    .and_then(|e| e.meta.backing.project_rel_path().map(str::to_string));
                if self.volumes.remove(vid) {
                    let active_id = self.volumes.active_id();
                    self.select_volume(active_id);
                    if let Some(rel) = old_rel
                        && let Ok(abs) = self.project.resolve_rel_path(&rel)
                    {
                        self.project.schedule_gc(abs);
                    }
                    self.has_unsaved_changes = true;
                    self.status_msg = "Removed derived volume".into();
                } else {
                    self.status_msg = "Cannot remove primary survey volume".into();
                }
            }
            TreeContextTarget::ExtraSlice(id) => {
                self.remove_extra_slice(id);
            }
            TreeContextTarget::Horizon(i) => {
                if self.horizons.len() > 1 && i < self.horizons.len() {
                    let name = self.horizons.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_horizon(i);
                    }
                    let max_h = self.horizons.len().saturating_sub(1);
                    self.active_horizon = self.active_horizon.min(max_h);
                    self.rgb_dialog.horizon_idx = self.rgb_dialog.horizon_idx.min(max_h);
                    self.rgb_dialog.top_horizon_idx = self.rgb_dialog.top_horizon_idx.min(max_h);
                    self.rgb_dialog.base_horizon_idx = self.rgb_dialog.base_horizon_idx.min(max_h);
                    self.pick_undo_stack.clear();
                    self.pick_redo_stack.clear();
                    self.tree_rename_target = None;
                    self.map_attr_cache_key = None;
                    self.invalidate_all_tab_2d_caches();
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Deleted horizon '{name}'");
                } else {
                    self.status_msg = "Cannot delete the last remaining horizon".into();
                }
            }
            TreeContextTarget::Fault(i) => {
                if self.faults.len() > 1 && i < self.faults.len() {
                    let name = self.faults.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_fault(i);
                    }
                    self.active_fault = self.active_fault.min(self.faults.len().saturating_sub(1));
                    self.pick_undo_stack.clear();
                    self.pick_redo_stack.clear();
                    self.tree_rename_target = None;
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Deleted fault '{name}'");
                } else {
                    self.status_msg = "Cannot delete the last remaining fault".into();
                }
            }
            TreeContextTarget::PointSet(i) => {
                if self.point_sets.len() > 1 && i < self.point_sets.len() {
                    let name = self.point_sets.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_pointset(i);
                    }
                    if i < self.tree_expanded_pointsets.len() {
                        self.tree_expanded_pointsets.remove(i);
                    }
                    self.active_pointset = self.active_pointset.min(self.point_sets.len().saturating_sub(1));
                    self.pick_undo_stack.clear();
                    self.pick_redo_stack.clear();
                    self.tree_rename_target = None;
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Deleted point set '{name}'");
                } else {
                    self.status_msg = "Cannot delete the last remaining point set".into();
                }
            }
            TreeContextTarget::Polygon(i) => {
                if i < self.polygons.len() {
                    let name = self.polygons.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_polygon(i);
                    }
                    self.active_polygon = self.active_polygon.min(self.polygons.len().saturating_sub(1));
                    self.pick_undo_stack.clear();
                    self.pick_redo_stack.clear();
                    self.tree_rename_target = None;
                    self.has_unsaved_changes = true;
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Deleted polygon '{name}'");
                }
            }
            TreeContextTarget::Well(i) => {
                if i < self.wells.len() {
                    let name = self.wells.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_well(i);
                    }
                    if i < self.expanded_wells.len() {
                        self.expanded_wells.remove(i);
                    }
                    self.pinned_log_wells.retain_mut(|w| {
                        if *w == i {
                            false
                        } else {
                            if *w > i {
                                *w -= 1;
                            }
                            true
                        }
                    });
                    self.log_tie_cache.clear();
                    self.log_synth_cache.clear();
                    self.highlighted_log_curve = None;
                    self.well_section_cache_key = None;
                    self.tree_rename_target = None;
                    self.active_well = self.active_well.min(self.wells.len().saturating_sub(1));
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Removed well '{name}'");
                }
            }
            TreeContextTarget::Geobody(i) => {
                if i < self.geobodies.len() {
                    let name = self.geobodies.remove(i).name;
                    for tab in &mut self.viz_tabs {
                        tab.vis.remove_geobody(i);
                    }
                    self.tree_rename_target = None;
                    self.normalize_all_window_vis();
                    self.dirty_interp = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Removed geobody '{name}'");
                }
            }
            TreeContextTarget::Structure(i) => {
                if i < self.structures.len() {
                    self.push_undo_checkpoint("Delete geological structure", None);
                    let removed = self.structures.remove(i);
                    self.highlight.active_structure_ids.retain(|&id| id != removed.id);
                    if self.highlight.hovered_structure_id == Some(removed.id) {
                        self.highlight.hovered_structure_id = None;
                    }
                    if self.selected_node == TreeSelection::Structure(i) {
                        self.selected_node = TreeSelection::Survey;
                    }
                    self.tree_rename_target = None;
                    self.has_unsaved_changes = true;
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.mark_frame_dirty();
                    self.status_msg = format!("Removed structure '{}'", removed.name);
                }
            }
        }
    }

    pub fn render_tree_context_menu(
        &self,
        window: &gpui::Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let Some((x, y, target)) = self.tree_context_menu else {
            return div().into_any_element();
        };

        let mut items: Vec<AnyElement> = Vec::new();
        let make_item = |id: &'static str,
                         label: &'static str,
                         col: u32,
                         cb: Box<dyn Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App)>|
         -> AnyElement {
            div()
                .id(id)
                .px(px(10.))
                .py(px(5.))
                .rounded(px(4.))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(11.))
                .text_color(c(col))
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| {
                    cx.stop_propagation();
                    cb(ev, w, cx);
                })
                .child(label)
                .into_any_element()
        };

        let ask_prompt = match target {
            TreeContextTarget::Volume(vid) => {
                let n = self
                    .volumes
                    .get(vid)
                    .map(|e| e.meta.name.clone())
                    .unwrap_or_else(|| format!("Volume {}", vid.0));
                format!("Analyze volume \"{n}\" (id={}) and recommend attributes or structures to inspect:", vid.0)
            }
            TreeContextTarget::ExtraSlice(id) => {
                let n = self
                    .extra_slices
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| s.name.clone())
                    .unwrap_or_else(|| "Extra Slice".into());
                format!("Inspect geological features visible on slice \"{n}\":")
            }
            TreeContextTarget::Horizon(hi) => {
                let n = self
                    .horizons
                    .get(hi)
                    .map(|h| h.name.clone())
                    .unwrap_or_else(|| format!("Horizon {hi}"));
                format!("Verify horizon \"{n}\" (index={hi}), check structural closure/continuity, and extract key attributes:")
            }
            TreeContextTarget::Fault(fi) => {
                let n = self
                    .faults
                    .get(fi)
                    .map(|f| f.name.clone())
                    .unwrap_or_else(|| format!("Fault {fi}"));
                format!("Analyze fault \"{n}\" (index={fi}) throw, dip, and sealing potential from seismic:")
            }
            TreeContextTarget::PointSet(pi) => {
                let n = self
                    .point_sets
                    .get(pi)
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| format!("PointSet {pi}"));
                format!("Evaluate point set \"{n}\" (index={pi}) against surrounding seismic attributes:")
            }
            TreeContextTarget::Polygon(pi) => {
                let n = self
                    .polygons
                    .get(pi)
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| format!("Polygon {pi}"));
                format!("Use polygon \"{n}\" (index={pi}) as an ROI mask: extract/extend the structure in 3D and classify it:")
            }
            TreeContextTarget::Well(wi) => {
                let n = self
                    .wells
                    .get(wi)
                    .map(|w| w.name.clone())
                    .unwrap_or_else(|| format!("Well {wi}"));
                format!("Run seismic-to-well tie QC and correlate markers for well \"{n}\" (index={wi}):")
            }
            TreeContextTarget::Geobody(gi) => {
                let n = self
                    .geobodies
                    .get(gi)
                    .map(|g| g.name.clone())
                    .unwrap_or_else(|| format!("Geobody {gi}"));
                format!("Evaluate geobody \"{n}\" (index={gi}) amplitude/geometry and link it to a geological structure:")
            }
            TreeContextTarget::Structure(si) => {
                let n = self
                    .structures
                    .get(si)
                    .map(|st| format!("{} ({})", st.name, st.kind))
                    .unwrap_or_else(|| format!("Structure {si}"));
                format!("Review geological structure \"{n}\", check seismic evidence, and refine its 3D geometry:")
            }
        };
        items.push(make_item(
            "tctx-ask-agent",
            "✦ Ask Agent about this...",
            0xa78bfa,
            Box::new(cx.listener(move |this, _, window, cx| {
                this.tree_context_menu = None;
                this.insert_text_into_chat_composer(&ask_prompt, window, cx);
            })),
        ));

        match target {
            TreeContextTarget::Structure(si) => {
                items.push(make_item(
                    "tctx-struct-spot",
                    "Spotlight & Focus",
                    0xa78bfa,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(id) = this.structures.get(si).map(|s| s.id) {
                            this.spotlight_structure(id, false, true);
                        }
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-struct-confirm",
                    "Mark Confirmed ✓",
                    0x34d399,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(st) = this.structures.get_mut(si) {
                            st.status = seis_interp::StructureStatus::Confirmed;
                            this.has_unsaved_changes = true;
                        }
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-struct-inspect",
                    "Open in Properties",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.selected_node = TreeSelection::Structure(si);
                        this.inspector_view = crate::state::InspectorView::Object;
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ));
            }
            TreeContextTarget::Volume(vid) => {
                let vol_role = self.volumes.get(vid).map(|e| e.meta.role);
                items.push(make_item(
                    "tctx-vol-sel",
                    "Activate Volume",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.select_volume(vid);
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-vol-2d",
                    "Open in 2D Section",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.select_volume(vid);
                        this.open_2d_window_for(SliceAxis::Inline);
                        cx.notify();
                    })),
                ));
                match vol_role {
                    Some(seis_io::VolumeRole::Flattened) => {
                        let paired_rgt_id = self.volumes.paired_rgt_for(vid).map(|e| e.meta.id);
                        items.push(make_item(
                            "tctx-vol-orig",
                            "Unflatten View (Switch to Original)",
                            0x38bdf8,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.tree_context_menu = None;
                                this.set_flatten_display_mode(FlattenDisplayMode::Original);
                                cx.notify();
                            })),
                        ));
                        if let Some(rid) = paired_rgt_id {
                            items.push(make_item(
                                "tctx-vol-paired-rgt",
                                "View Paired RGT Volume",
                                0xf59e0b,
                                Box::new(cx.listener(move |this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.select_volume(rid);
                                    cx.notify();
                                })),
                            ));
                            items.push(make_item(
                                "tctx-vol-unflat-interps",
                                "Return All Interps → Original (Paired RGT)",
                                0x34d399,
                                Box::new(cx.listener(move |this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.transform_interps_via_active_rgt(Some(rid), true, true, cx);
                                    cx.notify();
                                })),
                            ));
                            items.push(make_item(
                                "tctx-vol-inv-warp",
                                "Inverse-Warp Cube → Original Z (New Vol)",
                                TEXT_PRIMARY,
                                Box::new(cx.listener(move |this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.unflatten_volume_via_paired_rgt(Some(vid), cx);
                                    cx.notify();
                                })),
                            ));
                        }
                    }
                    Some(seis_io::VolumeRole::RelativeGeologicTime) => {
                        let paired_flat_id = self
                            .volumes
                            .paired_flattened_for(vid)
                            .map(|e| e.meta.id);
                        items.push(make_item(
                            "tctx-rgt-orig",
                            "Switch to Original (Unflattened)",
                            0x38bdf8,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.tree_context_menu = None;
                                this.set_flatten_display_mode(FlattenDisplayMode::Original);
                                cx.notify();
                            })),
                        ));
                        if let Some(fid) = paired_flat_id {
                            items.push(make_item(
                                "tctx-rgt-paired-flat",
                                "View Paired Flattened Volume",
                                0x34d399,
                                Box::new(cx.listener(move |this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.select_volume(fid);
                                    cx.notify();
                                })),
                            ));
                        }
                        items.push(make_item(
                            "tctx-rgt-unflat-interps",
                            "Return All Interps → Original (This RGT)",
                            0x34d399,
                            Box::new(cx.listener(move |this, _, _, cx| {
                                this.tree_context_menu = None;
                                this.transform_interps_via_active_rgt(Some(vid), true, true, cx);
                                cx.notify();
                            })),
                        ));
                    }
                    Some(seis_io::VolumeRole::SeismicRaw) => {
                        if self.active_flattened_entry().is_some() {
                            items.push(make_item(
                                "tctx-raw-to-flat",
                                "Switch to Flattened View",
                                0x34d399,
                                Box::new(cx.listener(|this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.set_flatten_display_mode(FlattenDisplayMode::Flattened);
                                    cx.notify();
                                })),
                            ));
                        }
                    }
                    Some(_) => {
                        if self.active_rgt_entry().is_some() {
                            items.push(make_item(
                                "tctx-attr-unflat",
                                "Unflatten Attribute via Paired RGT",
                                0x34d399,
                                Box::new(cx.listener(move |this, _, _, cx| {
                                    this.tree_context_menu = None;
                                    this.unflatten_volume_via_paired_rgt(Some(vid), cx);
                                    cx.notify();
                                })),
                            ));
                        }
                    }
                    None => {}
                }
                let is_proj_disk = self.volumes.get(vid).is_some_and(|e| {
                    matches!(
                        e.meta.backing,
                        seis_io::VolumeBacking::ProjectBricked { .. }
                    )
                });
                let is_disk = self
                    .volumes
                    .get(vid)
                    .is_some_and(|e| e.meta.backing.is_disk_backed());
                if !is_proj_disk {
                    items.push(make_item(
                        "tctx-vol-to-disk",
                        "Move to Project Disk (.sbrk)",
                        0x34d399,
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.tree_context_menu = None;
                            match this.move_volume_to_disk(vid) {
                                Ok(msg) => {
                                    this.push_toast(crate::state::ToastLevel::Success, msg);
                                }
                                Err(err) => {
                                    this.push_toast(crate::state::ToastLevel::Error, err);
                                }
                            }
                            cx.notify();
                        })),
                    ));
                }
                if is_disk {
                    items.push(make_item(
                        "tctx-vol-to-ram",
                        "Pin in RAM",
                        0xfbbf24,
                        Box::new(cx.listener(move |this, _, _, cx| {
                            this.tree_context_menu = None;
                            match this.pin_volume_in_ram(vid) {
                                Ok(msg) => {
                                    this.push_toast(crate::state::ToastLevel::Info, msg);
                                }
                                Err(err) => {
                                    this.push_toast(crate::state::ToastLevel::Error, err);
                                }
                            }
                            cx.notify();
                        })),
                    ));
                }
            }
            TreeContextTarget::Well(wi) => {
                items.push(make_item(
                    "tctx-well-log",
                    "Open in Well Logs",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.open_log_view_for(wi, None);
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-well-focus",
                    "Focus Well in 3D",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(w) = this.wells.get(wi)
                            && let Some(pt) = w.trajectory.first()
                        {
                            this.focus_grid_point([
                                pt[0].round() as usize,
                                pt[1].round() as usize,
                                pt[2].round() as usize,
                            ]);
                        }
                        cx.notify();
                    })),
                ));
            }
            TreeContextTarget::Geobody(gi) => {
                items.push(make_item(
                    "tctx-gb-focus",
                    "Focus Centroid in 3D",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(gb) = this.geobodies.get(gi) {
                            this.focus_grid_point([
                                gb.centroid_grid[0].round() as usize,
                                gb.centroid_grid[1].round() as usize,
                                gb.centroid_grid[2].round() as usize,
                            ]);
                        }
                        cx.notify();
                    })),
                ));
            }
            TreeContextTarget::Horizon(hi) => {
                items.push(make_item(
                    "tctx-hor-surface-2d",
                    "Open Surface in 2D Viewer",
                    ACCENT_HORIZON,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.add_surface_map_tab(Some(hi));
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-hor-dip-2d",
                    "Open Dip Magnitude Map",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.add_surface_map_tab(Some(hi));
                        if let Some(tab) = this.active_viz_window_mut() {
                            tab.map_mode = crate::viz_tabs::Map2DMode::HorizonDip;
                        }
                        this.map_attr_cache_key = None;
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-hor-map",
                    "Extract Horizon RMS Map",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.add_surface_map_tab(Some(hi));
                        if let Some(tab) = this.active_viz_window_mut() {
                            tab.map_mode = crate::viz_tabs::Map2DMode::HorizonRms;
                        }
                        this.map_attr_cache_key = None;
                        cx.notify();
                    })),
                ));
            }
            TreeContextTarget::Polygon(pi) => {
                items.push(make_item(
                    "tctx-poly-focus",
                    "Focus Polygon in 3D",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(poly) = this.polygons.get(pi)
                            && let Some(c3) = poly.centroid()
                        {
                            this.focus_grid_point([
                                c3[0].round() as usize,
                                c3[1].round() as usize,
                                c3[2].round() as usize,
                            ]);
                        }
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-grid",
                    "Use as Interp Grid",
                    0x38bdf8,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.active_polygon = pi;
                        this.set_interp_grid_from_active_polygon();
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-stats",
                    "Compute ROI Stats",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.active_polygon = pi;
                        this.compute_active_polygon_stats();
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-toggle-fill",
                    "Toggle Fill / Closed",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        if let Some(p) = this.polygons.get_mut(pi) {
                            p.filled = !p.filled;
                            if p.filled {
                                p.closed = true;
                            }
                            this.has_unsaved_changes = true;
                            this.dirty_interp = true;
                            this.mark_frame_dirty();
                        }
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-geojson",
                    "Export GeoJSON...",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.active_polygon = pi;
                        this.export_polygon_geojson_dialog(pi);
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-ascii",
                    "Export ASCII...",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.active_polygon = pi;
                        this.export_polygon_ascii_dialog(pi);
                        cx.notify();
                    })),
                ));
                items.push(make_item(
                    "tctx-poly-clear",
                    "Clear Vertices",
                    0xfbbf24,
                    Box::new(cx.listener(move |this, _, window, cx| {
                        this.tree_context_menu = None;
                        this.request_confirm_or_run(
                            crate::state::PendingConfirm::ClearPolygon(pi),
                            window,
                            cx,
                        );
                        cx.notify();
                    })),
                ));
            }
            _ => {}
        }

        items.push(make_item(
            "tctx-rename",
            "Rename...",
            TEXT_PRIMARY,
            Box::new(cx.listener(move |this, _, _, cx| {
                this.tree_context_menu = None;
                this.start_tree_rename(target);
                cx.notify();
            })),
        ));

        let can_delete = match target {
            TreeContextTarget::Volume(vid) => vid.0 != 0 && self.volumes.len() > 1,
            TreeContextTarget::Horizon(_) => self.horizons.len() > 1,
            TreeContextTarget::Fault(_) => self.faults.len() > 1,
            TreeContextTarget::PointSet(_) => self.point_sets.len() > 1,
            _ => true,
        };
        if can_delete {
            items.push(make_item(
                "tctx-delete",
                "Delete",
                0xf87171,
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.tree_context_menu = None;
                    this.delete_tree_target(target);
                    cx.notify();
                })),
            ));
        }

        let menu_w = 176.0f32;
        let menu_h = (items.len() as f32 * 28.0 + 12.0).max(40.0);
        let vp = window.viewport_size();
        let max_x = (f32::from(vp.width) - menu_w - 8.0).max(8.0);
        let max_y = (f32::from(vp.height) - menu_h - 8.0).max(8.0);
        let clamped_x = x.clamp(8.0, max_x);
        let clamped_y = y.clamp(8.0, max_y);

        let mut card = div()
            .id("tree-ctx-card")
            .absolute()
            .left(px(clamped_x))
            .top(px(clamped_y))
            .w(px(menu_w))
            .p(px(4.))
            .rounded(px(7.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(crate::theme::BORDER_STRONG))
            .flex()
            .flex_col()
            .gap(px(2.))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation());
        for it in items {
            card = card.child(it);
        }

        div()
            .id("tree-ctx-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.tree_context_menu = None;
                    cx.notify();
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, _, _, cx| {
                    this.tree_context_menu = None;
                    cx.notify();
                }),
            )
            .child(card)
            .into_any_element()
    }
}

fn accordion_body() -> gpui::Div {
    div()
        .px(px(6.))
        .py(px(6.))
        .bg(c(0x0c1018))
        .border_t_1()
        .border_color(c(BORDER_SUBTLE))
        .flex()
        .flex_col()
        .gap(px(3.5))
}

fn empty_tree_hint(msg: &'static str) -> AnyElement {
    div()
        .px(px(8.))
        .py(px(5.))
        .text_size(px(10.))
        .text_color(c(TEXT_MUTED))
        .child(msg)
        .into_any_element()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn accordion_group_section(
    id: &'static str,
    ic: Icon,
    title: &'static str,
    count: impl Into<SharedString>,
    open: bool,
    filtered: bool,
    accent: u32,
    compatible: bool,
    active_badge: Option<&'static str>,
    master_checkbox: Option<AnyElement>,
    action: Option<(
        &'static str,
        &'static str,
        Box<dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App)>,
    )>,
    on_toggle: impl Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Div {
    let mut left_group = div()
        .flex()
        .items_center()
        .gap(px(5.))
        .overflow_hidden()
        .child(
            div()
                .w(px(2.5))
                .h(px(14.))
                .rounded(px(2.))
                .flex_shrink_0()
                .bg(if open && compatible {
                    c(accent)
                } else if compatible {
                    rgba((accent << 8) | 0x44)
                } else {
                    c(0x252e3f)
                }),
        )
        .child(
            div()
                .text_size(px(10.))
                .text_color(if open { c(TEXT_PRIMARY) } else { c(TEXT_MUTED) })
                .child(if open { "▾" } else { "▸" }),
        );

    if let Some(cb) = master_checkbox {
        left_group = left_group.child(cb);
    }

    left_group = left_group
        .child(icon(
            ic,
            12.5,
            if compatible { accent } else { TEXT_MUTED },
        ))
        .child(
            div()
                .text_size(px(10.5))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(if compatible {
                    if open {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    }
                } else {
                    c(TEXT_MUTED)
                })
                .child(title),
        )
        .child(
            div()
                .px(px(4.5))
                .py(px(0.5))
                .rounded(px(4.))
                .bg(if filtered {
                    rgba((accent << 8) | 0x2e)
                } else {
                    c(0x0f141e)
                })
                .flex_shrink_0()
                .text_size(px(9.5))
                .font_weight(if filtered {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(if filtered { c(accent) } else { c(TEXT_MUTED) })
                .child(count.into()),
        );

    let mut header_row = div()
        .id(id)
        .px(px(7.))
        .py(px(6.))
        .bg(if open && compatible {
            c(0x141b28)
        } else if compatible {
            c(BG_CARD)
        } else {
            c(0x0d1119)
        })
        .hover(|st| st.bg(c(BG_HOVER)))
        .flex()
        .items_center()
        .justify_between()
        .gap(px(4.))
        .cursor_pointer()
        .on_mouse_down(MouseButton::Left, on_toggle)
        .child(left_group);

    if !compatible {
        if let Some(badge) = active_badge {
            header_row = header_row.child(
                div()
                    .px(px(5.))
                    .py(px(1.))
                    .rounded(px(4.))
                    .bg(c(0x161c28))
                    .border_1()
                    .border_color(c(0x252e3f))
                    .flex_shrink_0()
                    .text_size(px(8.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("N/A in {badge}")),
            );
        }
    } else if let Some((act_id, act_lbl, act_cb)) = action {
        header_row = header_row.child(
            div()
                .id(act_id)
                .px(px(5.5))
                .py(px(1.5))
                .rounded(px(4.))
                .bg(c(BG_CONTROL))
                .hover(|st| st.bg(c(ACCENT_BLUE)))
                .cursor_pointer()
                .flex_shrink_0()
                .text_size(px(9.5))
                .text_color(c(TEXT_PRIMARY))
                .on_mouse_down(MouseButton::Left, move |ev, window, cx| {
                    act_cb(ev, window, cx);
                })
                .child(act_lbl),
        );
    }

    div()
        .flex()
        .flex_col()
        .rounded(px(7.))
        .overflow_hidden()
        .bg(if compatible { c(BG_CARD) } else { c(0x0d1119) })
        .border_1()
        .border_color(if open && compatible {
            rgba((accent << 8) | 0x48)
        } else {
            c(BORDER_SUBTLE)
        })
        .child(header_row)
}

fn mini_badge(label: &'static str) -> AnyElement {
    div()
        .px(px(5.))
        .py(px(1.))
        .rounded(px(4.))
        .bg(c(BG_CONTROL))
        .text_size(px(9.5))
        .text_color(c(TEXT_MUTED))
        .child(label)
        .into_any_element()
}

fn compat_open_badge(
    id: impl Into<gpui::ElementId>,
    hint: &'static str,
    on_click: impl Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .id(id.into())
        .px(px(5.))
        .py(px(1.))
        .rounded(px(4.))
        .bg(c(0x131926))
        .hover(|st| st.bg(c(ACCENT_BLUE)))
        .border_1()
        .border_color(c(0x243044))
        .cursor_pointer()
        .text_size(px(9.))
        .text_color(c(TEXT_MUTED))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(hint)
        .into_any_element()
}

fn pin_btn(
    id: impl Into<gpui::ElementId>,
    pinned: bool,
    on_click: impl Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .id(id.into())
        .px(px(4.))
        .py(px(1.5))
        .rounded(px(4.))
        .bg(if pinned { c(0x2a2110) } else { rgba(0x00000000) })
        .hover(|st| st.bg(c(BG_HOVER)))
        .border_1()
        .border_color(if pinned {
            c(ACCENT_HORIZON)
        } else {
            rgba(0x00000000)
        })
        .cursor_pointer()
        .flex()
        .items_center()
        .gap(px(2.5))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(icon(
            Icon::Pin,
            10.0,
            if pinned { ACCENT_HORIZON } else { TEXT_MUTED },
        ))
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_state_classifies_empty_partial_and_full_selections() {
        assert_eq!(CheckState::from_counts(0, 0), CheckState::Unchecked);
        assert_eq!(CheckState::from_counts(0, 5), CheckState::Unchecked);
        assert_eq!(CheckState::from_counts(2, 5), CheckState::Partial);
        assert_eq!(CheckState::from_counts(5, 5), CheckState::Checked);
    }

    #[test]
    fn all_tree_groups_have_unique_search_placeholders() {
        let mut seen = std::collections::HashSet::new();
        for g in TreeGroup::ALL {
            let ph = g.search_placeholder();
            assert!(!ph.is_empty());
            assert!(seen.insert(ph), "duplicate placeholder: {ph}");
        }
        assert_eq!(seen.len(), TreeGroup::ALL.len());
    }
}
