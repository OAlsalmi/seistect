use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton,
    MouseDownEvent, ParentElement, SharedString, Styled, div, px, rgb, rgba,
};
use seis_core::SliceAxis;
use seis_render::VolumeOpacityMode;

use crate::icons::{Icon, icon};
use crate::state::{DrawerTab, InteractionMode, SeisWorkstation, TreeContextTarget, TreeSelection};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HOVER, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::{
    DisplaySupport, TRACK_KEY_SEISMIC_TIE, TRACK_KEY_SYNTHETIC, TreeObjectKind, VizWindowKind,
};
use crate::widgets::{
    checkbox, radio_box, sleek_slider, step_btn, toggle_switch, unsupported_slot,
};

const ACCENT_POINT: u32 = 0x2dd4bf;

impl SeisWorkstation {
    /// Window-Scoped & Capability-Enforced Hierarchical Object Tree:
    /// - Every window kind (`Scene3D`, `Section2D`, `Map2D`, `WellLogs`) explicitly declares which
    ///   `TreeObjectKind`s it can display (`MultiToggle`, `ExclusiveSelect`, or `Unsupported`).
    /// - Supported objects display live square checkboxes (multi-select) or circular radios
    ///   (exclusive select) bound to the focused window tab/tile.
    /// - Unsupported objects NEVER show a fake checkbox (e.g., Well Log windows cannot check
    ///   seismic volumes, slices, horizons, faults, or point sets; 3D/2D windows cannot check
    ///   individual 1D log curves). Instead they show a subtle `—` slot + a clickable badge to
    ///   jump straight into a compatible window, or can be hidden via the "Compatible Only" filter.
    pub fn render_tab_object_tree(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.volume.survey();
        let max_il = s.n_il().saturating_sub(1).max(1) as f32;
        let max_xl = s.n_xl().saturating_sub(1).max(1) as f32;
        let max_z = s.n_z().saturating_sub(1).max(1) as f32;

        let active_tab = self.active_viz_window().cloned();
        let active_kind = self.active_viz_kind();
        let support_of = |obj: TreeObjectKind| -> DisplaySupport {
            active_kind
                .map(|k| k.supports(obj))
                .unwrap_or(DisplaySupport::Unsupported)
        };
        let filter_compat = self.tree_filter_compatible;

        let is_3d = active_kind == Some(VizWindowKind::Scene3D);
        let is_2d_sec = active_kind == Some(VizWindowKind::Section2D);
        let is_wheeler = active_kind == Some(VizWindowKind::Wheeler);
        let is_log = active_kind == Some(VizWindowKind::WellLogs);
        let is_xplot = active_kind == Some(VizWindowKind::Crossplot);
        let q = self.tree_search_query.trim().to_ascii_lowercase();
        let matches_query = |s: &str| q.is_empty() || s.to_ascii_lowercase().contains(&q);

        // ---------------------------------------------------------------------
        // 0. COMPACT ACTIVE WINDOW CONTEXT BAR (1 clean row)
        // ---------------------------------------------------------------------
        let context_banner = if let Some(tab) = &active_tab {
            let accent = tab.kind.accent();
            div()
                .px(px(8.))
                .py(px(5.))
                .rounded(px(7.))
                .bg(c(0x131b29))
                .border_1()
                .border_color(c(accent))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .child(icon(tab.kind.icon(), 12.5, accent))
                        .child(
                            div()
                                .text_size(px(11.))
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
                .px(px(9.))
                .py(px(6.))
                .rounded(px(7.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .text_size(px(10.5))
                .text_color(c(TEXT_MUTED))
                .child("No active window — click + New in the tab bar")
        };

        let mut search_bar = div()
            .id("tree-search-box")
            .px(px(7.))
            .py(px(4.))
            .rounded(px(6.))
            .bg(c(0x0d121b))
            .border_1()
            .border_color(if self.tree_search_focused {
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
                    this.tree_search_focused = true;
                    this.tree_context_menu = None;
                    cx.notify();
                }),
            )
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
                        if self.tree_search_focused {
                            "Type to filter objects...|".to_string()
                        } else {
                            "Filter objects...".to_string()
                        }
                    } else if self.tree_search_focused {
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
                            this.tree_search_focused = false;
                            cx.notify();
                        }),
                    )
                    .child("×"),
            );
        }

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(context_banner)
            .child(search_bar);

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
        // ---------------------------------------------------------------------
        {
            let has_spot = self.highlight.is_spotlight_active();
            let struct_count = self.structures.len();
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
            let mut struct_sec = tree_section_header(
                "tree-sec-structures",
                Icon::Layers,
                "GEOLOGICAL STRUCTURES",
                format!("{struct_count}"),
                self.tree_open_structures,
                0xa78bfa,
                true,
                active_kind.map(|k| k.badge()),
                struct_action,
                cx.listener(|this, _, _, cx| {
                    this.tree_open_structures = !this.tree_open_structures;
                    cx.notify();
                }),
            );

            if self.tree_open_structures {
                if self.structures.is_empty() {
                    struct_sec = struct_sec.child(empty_tree_hint(
                        "No structures yet — sketch a polygon or ask the Agent to interpret seismic.",
                    ));
                } else {
                    let mut list = div().flex().flex_col().gap(px(3.));
                    for (si, st) in self.structures.iter().enumerate() {
                        if !matches_query(&st.name)
                            && !matches_query(&st.kind)
                            && !matches_query(&st.conclusion)
                        {
                            continue;
                        }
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
                                        this.tree_search_focused = false;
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
                    struct_sec = struct_sec.child(list);
                }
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
            let vol_count_str = if !self.has_loaded_volume {
                "0 vol".to_string()
            } else {
                format!(
                    "{} vol · {} slices",
                    self.volumes.len(),
                    3 + self.extra_slices.len()
                )
            };
            let mut surveys_sec = tree_section_header(
                "tree-sec-surveys",
                Icon::Cube3D,
                "SEISMIC VOLUMES & SLICES",
                &vol_count_str,
                self.tree_open_surveys,
                ACCENT_ZSLICE,
                any_seismic_sup,
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_surveys = !this.tree_open_surveys;
                    cx.notify();
                }),
            );

            if self.tree_open_surveys && !self.has_loaded_volume {
                surveys_sec = surveys_sec.child(empty_tree_hint(
                    "No seismic volume loaded yet — import a 3D SEG-Y or load a survey from the canvas.",
                ));
            } else if self.tree_open_surveys {
                let active_vol_id = self.volumes.active_id();
                let is_3d_tab = active_kind == Some(VizWindowKind::Scene3D);
                let any_primary_shown = active_tab.as_ref().is_some_and(|t| {
                    t.vis.show_inline || t.vis.show_crossline || t.vis.show_zslice || t.vis.show_cloud
                });
                let mut vol_list = div().flex().flex_col().gap(px(3.));
                for entry in self.volumes.entries() {
                    if !matches_query(&entry.meta.name) && !matches_query(entry.meta.role.short_badge()) {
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
                    vol_list = vol_list.child(
                        div()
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
                            .gap(px(5.))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.tree_search_focused = false;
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
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(3.))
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
                                    ),
                            ),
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

                let mut survey_body = div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .pl(px(4.))
                    .child(vol_list)
                    .child(
                        div()
                            .px(px(6.))
                            .py(px(1.))
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(survey_badge),
                    );

                if il_sup.is_supported() || !filter_compat {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::Inline,
                        TreeObjectKind::SeismicInline,
                        format!("Inline {}", s.inline.value_at(self.il_idx)),
                        il_checked,
                        il_sup,
                        self.il_idx as f32 / max_il,
                        ACCENT_INLINE,
                        cx,
                    ));
                }
                if xl_sup.is_supported() || !filter_compat {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::Crossline,
                        TreeObjectKind::SeismicCrossline,
                        format!("Crossline {}", s.crossline.value_at(self.xl_idx)),
                        xl_checked,
                        xl_sup,
                        self.xl_idx as f32 / max_xl,
                        ACCENT_CROSSLINE,
                        cx,
                    ));
                }
                if z_sup.is_supported() || !filter_compat {
                    survey_body = survey_body.child(self.tree_slice_item(
                        SliceAxis::ZSlice,
                        TreeObjectKind::SeismicZSlice,
                        format!(
                            "Z-Slice {:.0} {}",
                            s.z.value_at(self.z_idx),
                            s.z_domain.unit_label()
                        ),
                        z_checked,
                        z_sup,
                        self.z_idx as f32 / max_z,
                        ACCENT_ZSLICE,
                        cx,
                    ));
                }

                // User-added Georeferenced Slices (Inlines / Crosslines / Z-Slices of any volume, attribute, or geobody)
                for (ei, sl) in self.extra_slices.iter().enumerate() {
                    if !matches_query(&sl.name) {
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
                        seis_core::ColormapPreset::PetrelRwb => "PTR",
                        seis_core::ColormapPreset::SeismicRwb => "RWB",
                        seis_core::ColormapPreset::SeismicBwr => "BWR",
                        seis_core::ColormapPreset::Grayscale => "GRY",
                        seis_core::ColormapPreset::Coherence => "COH",
                        seis_core::ColormapPreset::Viridis => "VIR",
                        seis_core::ColormapPreset::Spectrum => "SPC",
                        seis_core::ColormapPreset::Turbo => "TRB",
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
                if cloud_sup.is_supported() || !filter_compat {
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
                if !filter_compat || any_seismic_sup {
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

                surveys_sec = surveys_sec.child(survey_body);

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
                    surveys_sec = surveys_sec.child(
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
            }
            root = root.child(surveys_sec);
        }

        // ---------------------------------------------------------------------
        // 2. SURFACES & HORIZONS (3D mesh / 2D Section line / 2D Map contour | UNSUPPORTED in Log)
        // ---------------------------------------------------------------------
        let hor_sup = support_of(TreeObjectKind::HorizonSurface);
        if hor_sup.is_supported() || !filter_compat {
            let mut surfaces_sec = tree_section_header(
                "tree-sec-surfaces",
                Icon::Horizon,
                "SURFACES & HORIZONS",
                format!("{}", self.horizons.len()),
                self.tree_open_surfaces,
                ACCENT_HORIZON,
                hor_sup.is_supported(),
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_surfaces = !this.tree_open_surfaces;
                    cx.notify();
                }),
            );

            if self.tree_open_surfaces {
                let mut list = div().flex().flex_col().gap(px(3.)).pl(px(4.));
                if hor_sup.is_supported() && self.horizons.len() > 1 {
                    list = list.child(bulk_vis_bar(
                        1,
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.vis.horizons.fill(true);
                            }
                            let idx = this.active_viz_tab;
                            this.apply_tab_to_runtime(idx);
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.vis.horizons.fill(false);
                            }
                            let idx = this.active_viz_tab;
                            this.apply_tab_to_runtime(idx);
                            cx.notify();
                        }),
                    ));
                }
                let mut rendered_hor = 0usize;
                for (idx, h) in self.horizons.iter().enumerate() {
                    if !matches_query(&h.name) {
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
                    let picks = h.pick_count();

                    let ctrl: AnyElement = if hor_sup.is_supported() {
                        checkbox(
                            ("tcb-hor", idx),
                            checked,
                            ACCENT_HORIZON,
                            true,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.normalize_all_window_vis();
                                if let Some(tab) = this.active_viz_window_mut()
                                    && tab.kind.can_display(TreeObjectKind::HorizonSurface)
                                    && let Some(slot) = tab.vis.horizons.get_mut(idx)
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

                    let right_el: AnyElement = if hor_sup.is_supported() {
                        div()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("{picks}"))
                            .into_any_element()
                    } else {
                        compat_open_badge(
                            ("open-compat-hor", idx),
                            TreeObjectKind::HorizonSurface.compatible_hint(),
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_compatible_window_for(TreeObjectKind::HorizonSurface);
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
            let mut faults_sec = tree_section_header(
                "tree-sec-faults",
                Icon::Fault,
                "FAULTS",
                format!("{}", self.faults.len()),
                self.tree_open_faults,
                ACCENT_FAULT,
                flt_sup.is_supported(),
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_faults = !this.tree_open_faults;
                    cx.notify();
                }),
            );

            if self.tree_open_faults {
                let mut list = div().flex().flex_col().gap(px(3.)).pl(px(4.));
                let mut rendered_flt = 0usize;
                for (idx, flt) in self.faults.iter().enumerate() {
                    if !matches_query(&flt.name) {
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
            let total_pts: usize = self.point_sets.iter().map(|p| p.points.len()).sum();
            let mut points_sec = tree_section_header(
                "tree-sec-points",
                Icon::TargetPin,
                "POINT SETS & PICKS",
                format!("{total_pts}"),
                self.tree_open_points,
                ACCENT_POINT,
                pt_sup.is_supported(),
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_points = !this.tree_open_points;
                    cx.notify();
                }),
            );

            if self.tree_open_points {
                let mut list = div().flex().flex_col().gap(px(3.)).pl(px(4.));
                let mut rendered_ps = 0usize;
                for (p_idx, ps) in self.point_sets.iter().enumerate() {
                    let any_pt_match = ps.points.iter().any(|pt| matches_query(&pt.label));
                    if !matches_query(&ps.name) && !any_pt_match {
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
                            || !q.is_empty();
                        let matching_pts: Vec<_> = ps
                            .points
                            .iter()
                            .enumerate()
                            .filter(|(_, pt)| matches_query(&ps.name) || matches_query(&pt.label))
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
                        if matching_pts.len() > 6 && q.is_empty() {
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
            let mut poly_sec = tree_section_header(
                "tree-sec-polygons",
                Icon::Polygon,
                "POLYGONS",
                format!("{}", self.polygons.len()),
                self.tree_open_polygons,
                0x38bdf8,
                poly_sup.is_supported(),
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_polygons = !this.tree_open_polygons;
                    cx.notify();
                }),
            );

            if self.tree_open_polygons {
                let mut list = div().flex().flex_col().gap(px(2.)).pl(px(4.));
                let mut rendered_poly = 0usize;
                for (p_idx, poly) in self.polygons.iter().enumerate() {
                    if !matches_query(&poly.name) && !matches_query(&poly.category) {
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
            let mut wells_sec = tree_section_header(
                "tree-sec-wells",
                Icon::Well,
                "WELLS & LOGS",
                format!("{}", self.wells.len()),
                self.tree_open_wells,
                ACCENT_WELL,
                well_sup.is_supported() || curve_sup.is_supported(),
                active_kind.map(|k| k.badge()),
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
                    this.tree_open_wells = !this.tree_open_wells;
                    cx.notify();
                }),
            );

            if self.tree_open_wells {
                let mut list = div().flex().flex_col().gap(px(4.)).pl(px(4.));
                if well_sup.is_supported() && self.wells.len() > 1 {
                    list = list.child(bulk_vis_bar(
                        2,
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if this.active_viz_kind() == Some(VizWindowKind::WellLogs) {
                                let idx = this.active_viz_tab;
                                let n = this.wells.len();
                                for wi in 0..n {
                                    this.set_well_in_log_tab(idx, wi, true);
                                }
                            } else {
                                if let Some(tab) = this.active_viz_window_mut() {
                                    tab.vis.wells.fill(true);
                                }
                                let idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(idx);
                            }
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if this.active_viz_kind() == Some(VizWindowKind::WellLogs) {
                                let idx = this.active_viz_tab;
                                let n = this.wells.len();
                                for wi in 0..n {
                                    this.set_well_in_log_tab(idx, wi, false);
                                }
                            } else {
                                if let Some(tab) = this.active_viz_window_mut() {
                                    tab.vis.wells.fill(false);
                                }
                                let idx = this.active_viz_tab;
                                this.apply_tab_to_runtime(idx);
                            }
                            cx.notify();
                        }),
                    ));
                }
                let mut rendered_wells = 0usize;
                for (w_idx, w) in self.wells.iter().enumerate() {
                    let any_curve_match = w.logs.iter().any(|l| matches_query(&l.name));
                    if !matches_query(&w.name) && !any_curve_match {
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
                        if !matches_query(&w.name) && !matches_query(&log.name) {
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
            let gb_count = self.geobodies.len().to_string();
            let mut gb_sec = tree_section_header(
                "tree-sec-geobodies",
                Icon::Cloud3D,
                "3D GEOBODIES",
                &gb_count,
                self.tree_open_geobodies,
                ACCENT_HORIZON,
                gb_sup.is_supported(),
                active_kind.map(|k| k.badge()),
                None,
                cx.listener(|this, _, _, cx| {
                    this.tree_open_geobodies = !this.tree_open_geobodies;
                    cx.notify();
                }),
            );
            if self.tree_open_geobodies {
                let mut g_list = div().flex().flex_col().gap(px(3.)).pl(px(4.));
                if gb_sup.is_supported() && self.geobodies.len() > 1 {
                    g_list = g_list.child(bulk_vis_bar(
                        3,
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.vis.geobodies.fill(true);
                            }
                            let idx = this.active_viz_tab;
                            this.apply_tab_to_runtime(idx);
                            cx.notify();
                        }),
                        cx.listener(|this, _, _, cx| {
                            this.normalize_all_window_vis();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.vis.geobodies.fill(false);
                            }
                            let idx = this.active_viz_tab;
                            this.apply_tab_to_runtime(idx);
                            cx.notify();
                        }),
                    ));
                }
                for (gi, gb) in self.geobodies.iter().enumerate() {
                    if !matches_query(&gb.name) {
                        continue;
                    }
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
        if self.tree_search_focused {
            match ev.keystroke.key.as_str() {
                "escape" => {
                    self.tree_search_focused = false;
                    return true;
                }
                "enter" | "return" => {
                    self.tree_search_focused = false;
                    return true;
                }
                "backspace" => {
                    self.tree_search_query.pop();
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
                        for c in ch.chars() {
                            if !c.is_control() && self.tree_search_query.len() < 48 {
                                self.tree_search_query.push(c);
                            }
                        }
                        return true;
                    }
                    // Consume unmodified single-key presses while search box is focused
                    // so shortcuts like 1-4, R, M, [ ] don't fire while typing.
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
            self.tree_search_focused = false;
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
                    "tctx-hor-map",
                    "Extract Horizon RMS Map",
                    TEXT_PRIMARY,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        this.tree_context_menu = None;
                        this.active_horizon = hi;
                        this.add_map_tab();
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

fn bulk_vis_bar(
    tag: usize,
    on_all: impl Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
    on_none: impl Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .flex()
        .items_center()
        .justify_end()
        .gap(px(4.))
        .pb(px(1.))
        .child(
            div()
                .id(("tbulk-all", tag))
                .px(px(5.))
                .py(px(1.))
                .rounded(px(3.))
                .bg(c(BG_CONTROL))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(9.))
                .text_color(c(TEXT_SECONDARY))
                .on_mouse_down(MouseButton::Left, on_all)
                .child("Show All"),
        )
        .child(
            div()
                .id(("tbulk-none", tag))
                .px(px(5.))
                .py(px(1.))
                .rounded(px(3.))
                .bg(c(BG_CONTROL))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(9.))
                .text_color(c(TEXT_SECONDARY))
                .on_mouse_down(MouseButton::Left, on_none)
                .child("Hide All"),
        )
        .into_any_element()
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
fn tree_section_header(
    id: &'static str,
    ic: Icon,
    title: &'static str,
    count: impl Into<SharedString>,
    open: bool,
    accent: u32,
    compatible: bool,
    active_badge: Option<&'static str>,
    action: Option<(
        &'static str,
        &'static str,
        Box<dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App)>,
    )>,
    on_toggle: impl Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> gpui::Div {
    let mut header_row = div()
        .id(id)
        .flex()
        .items_center()
        .justify_between()
        .cursor_pointer()
        .on_mouse_down(MouseButton::Left, on_toggle)
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(5.))
                .child(
                    div()
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child(if open { "▾" } else { "▸" }),
                )
                .child(icon(
                    ic,
                    13.0,
                    if compatible { accent } else { TEXT_MUTED },
                ))
                .child(
                    div()
                        .text_size(px(11.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(if compatible {
                            c(TEXT_SECONDARY)
                        } else {
                            c(TEXT_MUTED)
                        })
                        .child(title),
                )
                .child(
                    div()
                        .px(px(5.))
                        .rounded(px(4.))
                        .bg(c(0x0f141e))
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child(count.into()),
                ),
        );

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
                    .text_size(px(9.))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("N/A in {badge}")),
            );
        }
    } else if let Some((act_id, act_lbl, act_cb)) = action {
        header_row = header_row.child(
            div()
                .id(act_id)
                .px(px(6.))
                .py(px(1.5))
                .rounded(px(4.))
                .bg(c(BG_CONTROL))
                .hover(|st| st.bg(c(ACCENT_BLUE)))
                .cursor_pointer()
                .text_size(px(10.))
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
        .gap(px(5.))
        .p(px(9.))
        .rounded(px(9.))
        .bg(if compatible { c(BG_CARD) } else { c(0x0d1119) })
        .border_1()
        .border_color(c(BORDER_SUBTLE))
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
