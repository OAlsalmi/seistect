use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, Context, Corners, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, canvas, div, px, rgb, rgba,
};
use seis_attrib::{AttributeFamily, AttributeKind};
use seis_core::ColormapPreset;
use seis_interp::TrackEvent;
use seis_render::VolumeOpacityMode;

use crate::attribute_dialog::AttributeDialogOp;
use crate::icons::{Icon, icon};
use crate::state::{
    DrawerTab, InspectorView, InteractionMode, RibbonTab, SeisWorkstation, TreeSelection,
};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CONTROL, BG_HEADER, BG_HOVER, BG_SIDEBAR,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{
    card, icon_action_button, sleek_slider, toggle_switch, vector_line_plot,
};

impl SeisWorkstation {
    /// Pure Left **Input Tree** pane — zero module tabs on the tree!
    /// All modules (`Home`, `Seismic Interpretation`, `Attributes`, `Flattening & RGT`,
    /// `Wells & Logs`, `Mojo & Kernels`, `Agent & Discovery`) live on the Top Ribbon.
    pub fn render_input_tree_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        let any_open = self.any_tree_group_open();
        let solo_mode = self.tree_accordion_solo;
        div()
            .w(px(self.sidebar_width))
            .flex_shrink_0()
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_r_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(30.))
                    .px(px(8.))
                    .bg(c(BG_HEADER))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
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
                            .child(icon(Icon::Tree, 12.5, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("PROJECT TREE"),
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
                                    .id("input-tree-toggle-all-acc")
                                    .px(px(5.))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.set_all_tree_groups_open(!any_open);
                                            cx.notify();
                                        }),
                                    )
                                    .child(if any_open { "Collapse" } else { "Expand" }),
                            )
                            .child(
                                div()
                                    .id("input-tree-solo-acc")
                                    .px(px(4.5))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(if solo_mode {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .hover(move |s| {
                                        if solo_mode {
                                            s.bg(c(ACCENT_BLUE))
                                        } else {
                                            s.bg(c(BG_HOVER))
                                        }
                                    })
                                    .cursor_pointer()
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(if solo_mode {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_MUTED)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.tree_accordion_solo = !this.tree_accordion_solo;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Solo"),
                            )
                            .child(
                                div()
                                    .id("input-tree-hide")
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(4.))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.sidebar_open = false;
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child("✕"),
                            ),
                    ),
            )
            .child(self.render_tree_pinned_controls(cx))
            .child(
                div()
                    .id("sidebar-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(8.))
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(self.render_tab_object_tree(cx)),
            )
            .into_any_element()
    }

    /// Contextual Right-Docked **Object Properties & Quick Tools** pane.
    /// Closed by default for maximum viewport + Agent focus; follows `self.selected_node` in `Object` view.
    pub fn render_inspector_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        let view = self.inspector_view;
        let title = match view {
            InspectorView::Object => "OBJECT PROPERTIES",
            InspectorView::Interp => "INTERPRETATION",
            InspectorView::Display => "DISPLAY & ATTRIBUTES",
            InspectorView::Project => "PROJECT & DATA",
            InspectorView::Advanced => self.ribbon_tab.inspector_title(),
        };

        let body = match view {
            InspectorView::Object => self.render_selected_object_inspector(cx),
            InspectorView::Interp => self.render_tab_interpret(cx),
            InspectorView::Display => self.render_tab_attributes(cx),
            InspectorView::Project => self.render_tab_data(cx),
            InspectorView::Advanced => {
                let mut adv_bar = div().flex().flex_wrap().gap(px(4.));
                for (id, lbl, tab) in [
                    ("adv-flat", "Flattening", RibbonTab::Flattening),
                    ("adv-wells", "Wells", RibbonTab::WellsLogs),
                    ("adv-mojo", "Mojo", RibbonTab::MojoKernels),
                    ("adv-disc", "Discovery", RibbonTab::AgentDiscovery),
                ] {
                    let active = self.ribbon_tab == tab;
                    adv_bar = adv_bar.child(
                        div()
                            .id(id)
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if active {
                                    s.bg(c(ACCENT_BLUE))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(if active {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if active {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.ribbon_tab = tab;
                                    cx.notify();
                                }),
                            )
                            .child(lbl),
                    );
                }
                let inner = match self.ribbon_tab {
                    RibbonTab::Flattening => self.render_flattener_panel(cx),
                    RibbonTab::WellsLogs => self.render_tab_wells(cx),
                    RibbonTab::MojoKernels => self.render_tab_mojo(cx),
                    _ => self.render_tab_agent(cx),
                };
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(adv_bar)
                    .child(inner)
                    .into_any_element()
            }
        };

        let mut view_bar = div()
            .px(px(8.))
            .py(px(5.))
            .bg(c(0x0d1320))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .gap(px(3.));

        for (id, lbl, target_view) in [
            ("insp-v-obj", "Object", InspectorView::Object),
            ("insp-v-int", "Interp", InspectorView::Interp),
            ("insp-v-dsp", "Display", InspectorView::Display),
            ("insp-v-prj", "Project", InspectorView::Project),
            ("insp-v-adv", "More", InspectorView::Advanced),
        ] {
            let active = view == target_view;
            view_bar = view_bar.child(
                div()
                    .id(id)
                    .flex_1()
                    .py(px(3.))
                    .rounded(px(4.))
                    .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                    .hover(move |s| {
                        if active {
                            s.bg(c(ACCENT_BLUE))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .flex()
                    .justify_center()
                    .text_size(px(9.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.inspector_view = target_view;
                            if target_view == InspectorView::Advanced
                                && !matches!(
                                    this.ribbon_tab,
                                    RibbonTab::Flattening
                                        | RibbonTab::WellsLogs
                                        | RibbonTab::MojoKernels
                                        | RibbonTab::AgentDiscovery
                                )
                            {
                                this.ribbon_tab = RibbonTab::Flattening;
                            }
                            cx.notify();
                        }),
                    )
                    .child(lbl),
            );
        }

        div()
            .w(px(self.inspector_width))
            .flex_shrink_0()
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(30.))
                    .px(px(10.))
                    .bg(c(BG_HEADER))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(icon(Icon::Sliders, 12.0, ACCENT_BLUE))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(title),
                            ),
                    )
                    .child(
                        div()
                            .id("inspector-close")
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.inspector_open = false;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            .child(view_bar)
            .child(
                div()
                    .id("inspector-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(body),
            )
            .into_any_element()
    }

    /// Object-centric property inspector following `self.selected_node` (and spotlighted structures).
    fn render_selected_object_inspector(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut root = div().flex().flex_col().gap(px(10.));

        // If a structure is explicitly selected — or if Survey is selected and a single structure is spotlighted
        let structure_idx = match self.selected_node {
            TreeSelection::Structure(si) if si < self.structures.len() => Some(si),
            TreeSelection::Survey if self.highlight.active_structure_ids.len() == 1 => {
                let target_id = self.highlight.active_structure_ids[0];
                self.structures.iter().position(|s| s.id == target_id)
            }
            _ => None,
        };

        if let Some(si) = structure_idx
            && let Some(st) = self.structures.get(si)
        {
            let col_hex = st.color_hex();
            let st_id = st.id;
            let st_name = st.name.clone();
            let st_kind = seis_interp::canonical_kind_label(&st.kind);
            let st_name_ask = st.name.clone();
            let st_kind_ask = st_kind.clone();
            let is_spot = self.highlight.is_structure_highlighted(st);

            let mut status_row = div().flex().gap(px(4.));
            for (sid, slbl, target_st, col) in [
                ("st-s-prop", "Proposed", seis_interp::StructureStatus::Proposed, 0xfbbf24),
                ("st-s-conf", "Confirmed", seis_interp::StructureStatus::Confirmed, 0x34d399),
                ("st-s-arch", "Archived", seis_interp::StructureStatus::Archived, TEXT_MUTED),
            ] {
                let active = st.status == target_st;
                status_row = status_row.child(
                    div()
                        .id(sid)
                        .flex_1()
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(if active { c(col) } else { c(BG_CONTROL) })
                        .cursor_pointer()
                        .flex()
                        .justify_center()
                        .text_size(px(9.))
                        .font_weight(if active {
                            gpui::FontWeight::BOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if active {
                            rgb(0x0b0e14)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if let Some(s) = this.structures.get_mut(si) {
                                    s.status = target_st;
                                    this.has_unsaved_changes = true;
                                }
                                cx.notify();
                            }),
                        )
                        .child(slbl),
                );
            }

            let mut geom_chips = div().flex().flex_wrap().gap(px(4.));
            for gref in &st.members {
                let lbl = match gref {
                    seis_interp::GeometryRef::Horizon(name) => format!("Horizon: {name}"),
                    seis_interp::GeometryRef::Fault(name) => format!("Fault: {name}"),
                    seis_interp::GeometryRef::Geobody(name) => format!("Geobody: {name}"),
                    seis_interp::GeometryRef::Polygon(name) => format!("Polygon: {name}"),
                    seis_interp::GeometryRef::PointSet(name) => format!("Points: {name}"),
                    seis_interp::GeometryRef::RoiBox { min, max } => format!(
                        "ROI IL {}-{} XL {}-{} Z {}-{}",
                        min[0], max[0], min[1], max[1], min[2], max[2]
                    ),
                };
                geom_chips = geom_chips.child(
                    div()
                        .px(px(5.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(c(0x131b29))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .text_size(px(9.))
                        .text_color(c(TEXT_SECONDARY))
                        .child(lbl),
                );
            }

            let cur_mode = st.render_mode;
            let cur_opacity = st.opacity;
            let mut mode_row = div().flex().gap(px(4.));
            for (mid, mlbl, rmode) in [
                ("st-rm-solid", "Solid", seis_interp::StructureRenderMode::Solid),
                ("st-rm-glass", "Glass", seis_interp::StructureRenderMode::Glass),
                ("st-rm-wire", "Wireframe", seis_interp::StructureRenderMode::Wireframe),
            ] {
                let active = cur_mode == rmode;
                mode_row = mode_row.child(
                    div()
                        .id(mid)
                        .flex_1()
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                        .cursor_pointer()
                        .flex()
                        .justify_center()
                        .text_size(px(9.))
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if let Some(s) = this.structures.get_mut(si) {
                                    s.render_mode = rmode;
                                    this.has_unsaved_changes = true;
                                    this.dirty_interp = true;
                                    this.mark_frame_dirty();
                                }
                                cx.notify();
                            }),
                        )
                        .child(mlbl),
                );
            }

            let mut swatch_row = div().flex().items_center().gap(px(5.));
            for (ci, hex) in [
                0xf43f5eu32,
                0xd946ef,
                0xfbbf24,
                0x34d399,
                0x38bdf8,
                0xa78bfa,
                0xfb923c,
            ]
            .into_iter()
            .enumerate()
            {
                let active_c = col_hex == hex;
                swatch_row = swatch_row.child(
                    div()
                        .id(("st-col-sw", ci))
                        .w(px(14.))
                        .h(px(14.))
                        .rounded(px(7.))
                        .bg(c(hex))
                        .border_1()
                        .border_color(if active_c { rgb(0xffffff) } else { c(0x0b0e14) })
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                let r = ((hex >> 16) & 0xff) as f32 / 255.0;
                                let g = ((hex >> 8) & 0xff) as f32 / 255.0;
                                let b = (hex & 0xff) as f32 / 255.0;
                                let rgba_c = [r, g, b, 0.92];
                                if let Some(s) = this.structures.get_mut(si) {
                                    s.color = rgba_c;
                                    let members = s.members.clone();
                                    for m in members {
                                        match m {
                                            seis_interp::GeometryRef::Geobody(ref n) => {
                                                if let Some(gb) = this.geobodies.iter_mut().find(|g| &g.name == n) {
                                                    gb.color = rgba_c;
                                                }
                                            }
                                            seis_interp::GeometryRef::Fault(ref n) => {
                                                if let Some(f) = this.faults.iter_mut().find(|f| &f.name == n) {
                                                    f.color = rgba_c;
                                                }
                                            }
                                            seis_interp::GeometryRef::Polygon(ref n) => {
                                                if let Some(p) = this.polygons.iter_mut().find(|p| &p.name == n) {
                                                    p.color = rgba_c;
                                                }
                                            }
                                            seis_interp::GeometryRef::Horizon(ref n) => {
                                                if let Some(h) = this.horizons.iter_mut().find(|h| &h.name == n) {
                                                    h.color = rgba_c;
                                                }
                                            }
                                            _ => {}
                                        }
                                    }
                                    this.has_unsaved_changes = true;
                                    this.dirty_interp = true;
                                    this.dirty_section_2d = true;
                                    this.mark_frame_dirty();
                                }
                                cx.notify();
                            }),
                        ),
                );
            }

            let opacity_slider = labeled_slider(
                "Structure Opacity",
                format!("{:.0}%", cur_opacity * 100.0),
                "sl-st-opacity",
                ((cur_opacity - 0.10) / 0.90).clamp(0.0, 1.0),
                col_hex,
                cx.listener(move |this, t: &f32, _, cx| {
                    if let Some(s) = this.structures.get_mut(si) {
                        s.opacity = (0.10 + t.clamp(0.0, 1.0) * 0.90).clamp(0.10, 1.0);
                        this.has_unsaved_changes = true;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                    }
                    cx.notify();
                }),
            );

            let mut st_card = card("GEOLOGICAL STRUCTURE")
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.))
                                .child(div().w(px(9.)).h(px(9.)).rounded(px(5.)).bg(c(col_hex)))
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(st_name),
                                ),
                        )
                        .child(
                            div()
                                .px(px(5.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .bg(c(0x162235))
                                .text_size(px(9.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(col_hex))
                                .child(format!("{st_kind} · {:.0}%", st.confidence * 100.0)),
                        ),
                )
                .child(status_row)
                .child(mode_row)
                .child(opacity_slider)
                .child(swatch_row)
                .child(
                    div()
                        .flex()
                        .gap(px(5.))
                        .child(icon_action_button(
                            "obj-st-spot",
                            Icon::TargetPin,
                            col_hex,
                            if is_spot { "Clear Spotlight" } else { "Spotlight & Focus" },
                            is_spot,
                            cx.listener(move |this, _, _, cx| {
                                if is_spot {
                                    this.highlight.clear();
                                    this.dirty_interp = true;
                                    this.dirty_section_2d = true;
                                    this.mark_frame_dirty();
                                } else {
                                    this.spotlight_structure(st_id, false, true);
                                }
                                cx.notify();
                            }),
                        ))
                        .child(icon_action_button(
                            "obj-st-ask",
                            Icon::Bolt,
                            0xa78bfa,
                            "✦ Ask Agent",
                            false,
                            cx.listener(move |this, _, window, cx| {
                                this.insert_text_into_chat_composer(
                                    &format!(
                                        "Verify and refine geological structure \"{st_name_ask}\" ({st_kind_ask}) from seismic:"
                                    ),
                                    window,
                                    cx,
                                );
                            }),
                        )),
                );

            if !st.summary.is_empty() || !st.conclusion.is_empty() {
                let body_txt = if !st.conclusion.is_empty() {
                    st.conclusion.clone()
                } else {
                    st.summary.clone()
                };
                st_card = st_card.child(
                    div()
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(c(0x0d1320))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(c(TEXT_MUTED))
                                .child("SEISMIC CONCLUSION"),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .child(body_txt),
                        ),
                );
            }
            if !st.evidence.is_empty() {
                let mut ev_box = div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("SEISMIC EVIDENCE"),
                    );
                for ev in &st.evidence {
                    let metric_part = ev
                        .metric_value
                        .map(|v| format!(" [{v:.2}]"))
                        .unwrap_or_default();
                    ev_box = ev_box.child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!("• {}: {}{metric_part}", ev.kind, ev.summary)),
                    );
                }
                st_card = st_card.child(ev_box);
            }
            if !st.members.is_empty() {
                st_card = st_card.child(geom_chips);
            }
            root = root.child(st_card);
        } else {
            match self.selected_node {
                TreeSelection::Horizon(hi) => {
                    if let Some(h) = self.horizons.get(hi) {
                        let hname = h.name.clone();
                        let hname_ask = h.name.clone();
                        let picks = self.horizon_cached_stats(hi).0;
                        let cmode_lbl = h.effective_color_mode().label();
                        let h_card = card("SELECTED HORIZON")
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(hname),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(ACCENT_HORIZON))
                                            .child(format!("{picks} traces")),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(5.))
                                    .child(icon_action_button(
                                        "obj-hor-make-surf",
                                        Icon::Layers,
                                        0x34d399,
                                        "Make Surface",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_horizon = hi;
                                            this.make_active_horizon_surface(cx);
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-hor-dip-surf",
                                        Icon::GridBox,
                                        0x38bdf8,
                                        "Dip Surface",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_horizon = hi;
                                            this.solve_active_horizon_dip_surface(cx);
                                            cx.notify();
                                        }),
                                    )),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(5.))
                                    .child(icon_action_button(
                                        "obj-hor-cmode",
                                        Icon::Palette,
                                        ACCENT_HORIZON,
                                        format!("Color: {cmode_lbl}"),
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            this.cycle_horizon_color_mode(hi);
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-hor-struct-map",
                                        Icon::Map2D,
                                        0x34d399,
                                        "Contour Map",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_horizon = hi;
                                            this.show_horizon_contours = true;
                                            this.add_map_tab();
                                            if let Some(tab) = this.active_viz_window_mut() {
                                                tab.map_mode =
                                                    crate::viz_tabs::Map2DMode::HorizonStructure;
                                            }
                                            this.map_attr_cache_key = None;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-hor-map",
                                        Icon::Map2D,
                                        ACCENT_HORIZON,
                                        "RMS Map",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_horizon = hi;
                                            this.add_map_tab();
                                            if let Some(tab) = this.active_viz_window_mut() {
                                                tab.map_mode =
                                                    crate::viz_tabs::Map2DMode::HorizonRms;
                                            }
                                            this.map_attr_cache_key = None;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-hor-ask",
                                        Icon::Bolt,
                                        0xa78bfa,
                                        "✦ Ask",
                                        false,
                                        cx.listener(move |this, _, window, cx| {
                                            this.insert_text_into_chat_composer(
                                                &format!(
                                                    "Analyze horizon \"{hname_ask}\" (index={hi}) continuity, closures, and bright spots:"
                                                ),
                                                window,
                                                cx,
                                            );
                                        }),
                                    )),
                            )
                            .child(self.render_contour_controls("obj-hor", cx));
                        root = root.child(h_card);
                    }
                }
                TreeSelection::Polygon(pi) => {
                    if let Some(p) = self.polygons.get(pi) {
                        let pname = p.name.clone();
                        let pname_ask = p.name.clone();
                        let pcat = p.category.clone();
                        let npts = p.vertices.len();
                        let p_card = card("SELECTED POLYGON / SKETCH")
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(pname),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .text_color(c(0x38bdf8))
                                            .child(format!("{npts} pts · {pcat}")),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .gap(px(5.))
                                    .child(icon_action_button(
                                        "obj-poly-promote",
                                        Icon::Layers,
                                        0x34d399,
                                        "Promote to Structure",
                                        false,
                                        cx.listener(move |this, _, _, cx| {
                                            let cat = this
                                                .polygons
                                                .get(pi)
                                                .map(|p| p.category.clone())
                                                .unwrap_or_else(|| "custom".into());
                                            this.promote_polygon_to_structure(pi, &cat);
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-poly-ask",
                                        Icon::Bolt,
                                        0xa78bfa,
                                        "✦ Extend 3D",
                                        false,
                                        cx.listener(move |this, _, window, cx| {
                                            this.insert_text_into_chat_composer(
                                                &format!(
                                                    "Use polygon \"{pname_ask}\" (index={pi}) as an ROI mask: run seismic_structure_scan to extract its 3D body, register it as a geological structure, and spotlight it."
                                                ),
                                                window,
                                                cx,
                                            );
                                        }),
                                    )),
                            );
                        root = root.child(p_card);
                    }
                }
                TreeSelection::Fault(fi) => {
                    if let Some(f) = self.faults.get(fi) {
                        let fname = f.name.clone();
                        let fname_ask = f.name.clone();
                        let sticks = f.sticks.len();
                        let pts = f.total_points();
                        let cur_hex = ((f.color[0].clamp(0.0, 1.0) * 255.0).round() as u32) << 16
                            | ((f.color[1].clamp(0.0, 1.0) * 255.0).round() as u32) << 8
                            | (f.color[2].clamp(0.0, 1.0) * 255.0).round() as u32;
                        let mut f_swatches = div().flex().items_center().gap(px(5.));
                        for (ci, hex) in [
                            0xf43f5eu32,
                            0xe879f9,
                            0xfb923c,
                            0xfacc15,
                            0x22d3ee,
                            0x4ade80,
                            0xffffff,
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            f_swatches = f_swatches.child(
                                div()
                                    .id(("flt-col-sw", ci))
                                    .w(px(14.))
                                    .h(px(14.))
                                    .rounded(px(7.))
                                    .bg(c(hex))
                                    .border_1()
                                    .border_color(if cur_hex == hex {
                                        rgb(0xffffff)
                                    } else {
                                        c(0x0b0e14)
                                    })
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            let r = ((hex >> 16) & 0xff) as f32 / 255.0;
                                            let g = ((hex >> 8) & 0xff) as f32 / 255.0;
                                            let b = (hex & 0xff) as f32 / 255.0;
                                            if let Some(flt) = this.faults.get_mut(fi) {
                                                flt.color = [r, g, b, 0.92];
                                                this.has_unsaved_changes = true;
                                                this.dirty_interp = true;
                                                this.dirty_section_2d = true;
                                                this.mark_frame_dirty();
                                            }
                                            cx.notify();
                                        }),
                                    ),
                            );
                        }
                        let f_card = card("SELECTED FAULT")
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(fname),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .text_color(c(ACCENT_FAULT))
                                            .child(format!("{sticks} sticks · {pts} pts")),
                                    ),
                            )
                            .child(f_swatches)
                            .child(
                                div()
                                    .flex()
                                    .gap(px(5.))
                                    .child(icon_action_button(
                                        "obj-flt-pick",
                                        Icon::Fault,
                                        ACCENT_FAULT,
                                        "Pick Stick",
                                        self.interaction_mode == InteractionMode::PickFaultStick,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_fault = fi;
                                            if let Some(flt) = this.faults.get_mut(fi) {
                                                flt.start_new_stick();
                                            }
                                            this.interaction_mode = InteractionMode::PickFaultStick;
                                            cx.notify();
                                        }),
                                    ))
                                    .child(icon_action_button(
                                        "obj-flt-ask",
                                        Icon::Bolt,
                                        0xa78bfa,
                                        "✦ Ask Agent",
                                        false,
                                        cx.listener(move |this, _, window, cx| {
                                            this.insert_text_into_chat_composer(
                                                &format!(
                                                    "Evaluate fault \"{fname_ask}\" (index={fi}) throw, dip, and trap sealing from seismic:"
                                                ),
                                                window,
                                                cx,
                                            );
                                        }),
                                    )),
                            );
                        root = root.child(f_card);
                    }
                }
                TreeSelection::Geobody(gi) => {
                    if let Some(g) = self.geobodies.get(gi) {
                        let gname = g.name.clone();
                        let gname_ask = g.name.clone();
                        let vox = g.voxel_count();
                        let g_card = card("SELECTED GEOBODY")
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(gname),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.))
                                            .text_color(c(0x34d399))
                                            .child(format!("{vox} voxels")),
                                    ),
                            )
                            .child(icon_action_button(
                                "obj-gb-ask",
                                Icon::Bolt,
                                0xa78bfa,
                                "✦ Classify Geobody",
                                false,
                                cx.listener(move |this, _, window, cx| {
                                    this.insert_text_into_chat_composer(
                                        &format!(
                                            "Inspect geobody \"{gname_ask}\" (index={gi}) seismic signature and classify it into a geological structure:"
                                        ),
                                        window,
                                        cx,
                                    );
                                }),
                            ));
                        root = root.child(g_card);
                    }
                }
                _ => {}
            }
        }

        // Always show concise Geological Synthesis + Active Volume context below
        let synth_headline = if self.synthesis.summary.trim().is_empty() {
            "No seismic synthesis recorded yet. Ask the Agent to interpret structures & summarize the basin.".to_string()
        } else {
            self.synthesis.summary.clone()
        };
        let mut synth_card = card("GEOLOGICAL SYNTHESIS")
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_PRIMARY))
                    .child(synth_headline),
            );
        if !self.synthesis.structural_style.is_empty() {
            synth_card = synth_card.child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!("Style: {}", self.synthesis.structural_style)),
            );
        }
        if !self.synthesis.fluid_and_dhi_notes.is_empty() {
            synth_card = synth_card.child(
                div()
                    .text_size(px(10.))
                    .text_color(c(0xfbbf24))
                    .child(format!("Fluids/DHI: {}", self.synthesis.fluid_and_dhi_notes)),
            );
        }
        if !self.synthesis.recommended_next_steps.is_empty() {
            for (ci, c_txt) in self.synthesis.recommended_next_steps.iter().take(4).enumerate() {
                synth_card = synth_card.child(
                    div()
                        .id(("obj-synth-c", ci))
                        .text_size(px(9.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(format!("• {c_txt}")),
                );
            }
        }
        root = root.child(synth_card);

        let vol = self.volumes.active();
        let s = self.volume.survey();
        let vol_card = card("ACTIVE VOLUME & SLICE")
            .child(
                div()
                    .text_size(px(11.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_PRIMARY))
                    .child(vol.meta.name.clone()),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!(
                        "IL {} · XL {} · Z {:.0} {} · {} structures",
                        s.inline.value_at(self.il_idx),
                        s.crossline.value_at(self.xl_idx),
                        s.z.value_at(self.z_idx),
                        s.z_domain.unit_label(),
                        self.structures.len()
                    )),
            );
        root = root.child(vol_card);

        root.into_any_element()
    }

    fn render_tab_attributes(&self, cx: &mut Context<Self>) -> AnyElement {
        let look_tile = |id: &'static str, title: &'static str, sub: &'static str, dot: u32, idx: usize| {
            div()
                .id(id)
                .flex_1()
                .p(px(9.))
                .rounded(px(8.))
                .bg(c(BG_CONTROL))
                .hover(|s| s.bg(c(BG_HOVER)))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .cursor_pointer()
                .flex()
                .flex_col()
                .gap(px(3.))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.apply_quick_look(idx);
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.))
                        .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(dot)))
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        ),
                )
                .child(div().text_size(px(10.5)).text_color(c(TEXT_MUTED)).child(sub))
        };

        let looks_card = card("QUICK SEISMIC LOOKS")
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(look_tile("lk-0", "Raw Seismic", "Petrel RWB", ACCENT_INLINE, 0))
                    .child(look_tile("lk-1", "Faults", "Coherence blend", ACCENT_FAULT, 1)),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(look_tile("lk-2", "Bright Spots", "Hilbert envelope", ACCENT_HORIZON, 2))
                    .child(look_tile("lk-3", "Phase", "Thin-bed view", ACCENT_ZSLICE, 3)),
            );

        // Primary attribute selector grouped cleanly by the 3 disciplined attribute families.
        // Clicking any attribute opens the Compute Attribute dialog to pick input volume, parameters,
        // and output volume name (creating a real 3D attribute volume in the Input Tree).
        let mut attr_card = card("COMPUTE ATTRIBUTE (3 FAMILIES)");
        let all_presets = AttributeKind::presets();
        for family in [
            AttributeFamily::AmplitudeEnergy,
            AttributeFamily::FrequencyWaveform,
            AttributeFamily::GeometryContinuity,
        ] {
            attr_card = attr_card.child(
                div()
                    .pt(px(4.))
                    .pb(px(1.))
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_MUTED))
                    .child(family.label().to_uppercase()),
            );
            for (i, preset) in all_presets.iter().enumerate() {
                if preset.family() != family {
                    continue;
                }
                let preset_c = preset.clone();
                let is_raw = matches!(preset, AttributeKind::RawAmplitude);
                let selected = is_raw && matches!(self.primary_attrib, AttributeKind::RawAmplitude);
                let name = preset.display_name().to_string();
                let doc_op_id =
                    seis_attrib::attribute_kind_to_operator_call(&preset_c).map(|(id, _)| id.to_string());
                let mut right_box = div().flex().items_center().gap(px(5.)).child(
                    div()
                        .text_size(px(9.5))
                        .text_color(c(TEXT_MUTED))
                        .child(if is_raw {
                            if selected { "●" } else { "" }
                        } else {
                            "Configure →"
                        }),
                );
                if let Some(doc_id) = doc_op_id {
                    right_box = right_box.child(
                        div()
                            .id(("pattr-doc", i))
                            .px(px(4.))
                            .py(px(0.5))
                            .rounded(px(3.))
                            .hover(|s| s.bg(rgba(0x38bdf828)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.algo_doc_modal_op_id = Some(doc_id.clone());
                                    cx.notify();
                                }),
                            )
                            .child("ⓘ"),
                    );
                }
                attr_card = attr_card.child(
                    div()
                        .id(("pattr", i))
                        .px(px(9.))
                        .py(px(4.))
                        .rounded(px(6.))
                        .bg(if selected {
                            c(BG_ACTIVE_TINT)
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(move |s| {
                            if selected {
                                s.bg(c(BG_ACTIVE_TINT))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.5))
                        .text_color(if selected {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if is_raw {
                                    this.primary_attrib = AttributeKind::RawAmplitude;
                                    this.primary_mapper.preset = ColormapPreset::ArStandard;
                                    this.primary_mapper.gain_softness = 0.0;
                                    this.refresh_all_slices();
                                    this.auto_clip_primary();
                                    this.dirty_luts = true;
                                } else {
                                    this.open_attribute_dialog_for_kind(&preset_c);
                                }
                                cx.notify();
                            }),
                        )
                        .child(name)
                        .child(right_box),
                );
            }
        }

        let custom_kernels = self.engine.custom_kernels().to_vec();
        for (ki, ck) in custom_kernels.iter().enumerate() {
            let kname = ck.name.clone();
            attr_card = attr_card.child(
                div()
                    .id(("pattr-mojo", ki))
                    .px(px(9.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(rgba(0x00000000))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(11.5))
                    .text_color(c(ACCENT_HORIZON))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::CustomMojo(ki));
                            cx.notify();
                        }),
                    )
                    .child(kname)
                    .child("MOJO →"),
            );
        }

        // Colormap & Overlay Card
        let mut cmap_card = card("COLORMAP & CO-RENDER BLEND")
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.))
                    .children(ColormapPreset::ALL.into_iter().enumerate().map(|(i, p)| {
                        let active = self.primary_mapper.preset == p;
                        div()
                            .id(("cm", i))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if active {
                                    s.bg(c(ACCENT_BLUE))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.primary_mapper.preset = p;
                                    this.dirty_luts = true;
                                    this.dirty_section_2d = true;
                                    this.section_2d_dirty_axes = [true, true, true];
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(p.name())
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(5.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Seismic Polarity"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(3.))
                            .child(
                                div()
                                    .id("pol-seg-rev")
                                    .px(px(6.))
                                    .py(px(2.5))
                                    .rounded(px(4.))
                                    .bg(if !self.primary_mapper.reverse {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(if !self.primary_mapper.reverse {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.primary_mapper.reverse = false;
                                            this.dirty_luts = true;
                                            this.dirty_section_2d = true;
                                            this.section_2d_dirty_axes = [true, true, true];
                                            this.dirty_random_img = true;
                                            this.invalidate_all_tab_2d_caches();
                                            this.mark_frame_dirty();
                                            this.status_msg =
                                                "Seismic polarity -> SEG Reverse (Soft +, Hard −)"
                                                    .into();
                                            cx.notify();
                                        }),
                                    )
                                    .child("SEG Reverse"),
                            )
                            .child(
                                div()
                                    .id("pol-seg-norm")
                                    .px(px(6.))
                                    .py(px(2.5))
                                    .rounded(px(4.))
                                    .bg(if self.primary_mapper.reverse {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(if self.primary_mapper.reverse {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.primary_mapper.reverse = true;
                                            this.dirty_luts = true;
                                            this.dirty_section_2d = true;
                                            this.section_2d_dirty_axes = [true, true, true];
                                            this.dirty_random_img = true;
                                            this.invalidate_all_tab_2d_caches();
                                            this.mark_frame_dirty();
                                            this.status_msg =
                                                "Seismic polarity -> SEG Normal (Hard +, Soft −)"
                                                    .into();
                                            cx.notify();
                                        }),
                                    )
                                    .child("SEG Normal"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(4.))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Coherence Fault Overlay"),
                    )
                    .child(toggle_switch(
                        "sw-ovl",
                        self.overlay_enabled,
                        ACCENT_FAULT,
                        cx.listener(|this, _, _, cx| {
                            this.overlay_enabled = !this.overlay_enabled;
                            this.refresh_all_slices();
                            if this.overlay_enabled {
                                this.auto_clip_overlay();
                            }
                            cx.notify();
                        }),
                    )),
            );

        if self.overlay_enabled {
            cmap_card = cmap_card.child(labeled_slider(
                "Overlay Strength",
                format!("{:.0}%", self.overlay_mapper.opacity * 100.0),
                "sl-ovl-op",
                self.overlay_mapper.opacity,
                ACCENT_FAULT,
                cx.listener(|this, t: &f32, _, cx| {
                    this.overlay_mapper.opacity = t.clamp(0.0, 1.0);
                    this.mark_frame_dirty();
                    cx.notify();
                }),
            ));
        }

        let derived_card = card("DERIVED 3D VOLUMES (CONFIGURE)")
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "attr-dip-gst",
                        Icon::Layers,
                        0xa78bfa,
                        "Dip & Coh...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::GstDipSet);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "attr-sweetness",
                        Icon::Bolt,
                        0xfbbf24,
                        "Sweetness...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::Sweetness);
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "attr-dip-filter",
                        Icon::Sliders,
                        0x22d3ee,
                        "Dip Filter...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::DipSteeredMedian);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "attr-spec-rgb",
                        Icon::Map2D,
                        ACCENT_HORIZON,
                        "RGB Blend / Probe...",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.open_rgb_blend_dialog_async(None, window, cx);
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "attr-spec-decomp-gsd",
                        Icon::Palette,
                        0x38bdf8,
                        "Spectral Decomp (GSD)",
                        false,
                        cx.listener(|this, _, _, cx| {
                            let id = seis_ops::OperatorId::new("seis.attrib.gsd");
                            this.op_catalog_category_filter =
                                Some(seis_ops::OperatorCategory::FrequencyWaveform);
                            this.active_op_inspector_id = Some(id.clone());
                            if let Some(entry) = this
                                .op_catalog
                                .catalog(None, None)
                                .into_iter()
                                .find(|e| e.descriptor.id == id)
                            {
                                this.active_op_params =
                                    seis_ops::ParamMap::defaults_for(&entry.descriptor.params);
                            }
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "attr-spec-decomp-rgb",
                        Icon::Layers,
                        0x06b6d4,
                        "Spectral Decomp RGB (3)",
                        false,
                        cx.listener(|this, _, _, cx| {
                            let id = seis_ops::OperatorId::new("seis.attrib.gsd_rgb_cubes");
                            this.op_catalog_category_filter =
                                Some(seis_ops::OperatorCategory::FrequencyWaveform);
                            this.active_op_inspector_id = Some(id.clone());
                            if let Some(entry) = this
                                .op_catalog
                                .catalog(None, None)
                                .into_iter()
                                .find(|e| e.descriptor.id == id)
                            {
                                this.active_op_params =
                                    seis_ops::ParamMap::defaults_for(&entry.descriptor.params);
                            }
                            cx.notify();
                        }),
                    )),
            );

        // Clean summary card for the intentional RGB Blend & Horizon/Stratal Probe dialog
        let rgb_summary = if self.rgb_dialog.configured {
            match self.rgb_dialog.source_mode {
                crate::rgb_blend_dialog::RgbSourceMode::OnTheFlyGsd => format!(
                    "GSD {:.0}/{:.0}/{:.0} Hz · {:.0}c · {:+.0}°",
                    self.rgb_dialog.freqs_hz[0],
                    self.rgb_dialog.freqs_hz[1],
                    self.rgb_dialog.freqs_hz[2],
                    self.rgb_dialog.cycles,
                    self.rgb_dialog.phase_deg
                ),
                crate::rgb_blend_dialog::RgbSourceMode::ExistingVolumes => {
                    "3-Volume Custom RGB Blend".into()
                }
            }
        } else {
            "Not configured — click below to choose volumes, frequencies & probe surface".into()
        };
        let gsd_card = card("RGB BLEND & HORIZON PROBE")
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child(rgb_summary),
            )
            .child(icon_action_button(
                "gsd-open-dialog",
                Icon::Map2D,
                ACCENT_HORIZON,
                "Configure RGB Blend / Probe...",
                self.rgb_dialog.open,
                cx.listener(|this, _, window, cx| {
                    this.open_rgb_blend_dialog_async(None, window, cx);
                    cx.notify();
                }),
            ));

        // Petrel-Grade 3D Volumetric Rendering & Chair-Cut Sculpting Card
        let mut vol_card = card("3D VOLUME RENDERER (HDR)")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_PRIMARY))
                            .child("3D Volume Cloud (Key 4)"),
                    )
                    .child(toggle_switch(
                        "sw-vol-enabled",
                        self.vol_render.enabled,
                        ACCENT_CLOUD,
                        cx.listener(|this, _, _, cx| {
                            this.vol_render.enabled = !this.vol_render.enabled;
                            this.sync_runtime_into_active_tab();
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.))
                    .children(VolumeOpacityMode::ALL.into_iter().enumerate().map(|(i, mode)| {
                        let active = self.vol_render.opacity_mode == mode;
                        div()
                            .id(("vol-mode", i))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if active { c(ACCENT_CLOUD) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if active {
                                    s.bg(c(ACCENT_CLOUD))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.set_volume_opacity_mode(mode);
                                    cx.notify();
                                }),
                            )
                            .child(mode.label())
                    })),
            );

        if self.vol_render.enabled {
            let db_f = (self.vol_render.deadband / 0.92).clamp(0.0, 1.0);
            let den_f = ((self.vol_render.density - 0.2) / 5.8).clamp(0.0, 1.0);
            let grad_f = self.vol_render.gradient_weight.clamp(0.0, 1.0);
            let shd_f = self.vol_render.shadow_strength.clamp(0.0, 1.0);
            let is_cropped = self.vol_render.crop_il[0] > 0.005
                || self.vol_render.crop_il[1] < 0.995
                || self.vol_render.crop_xl[0] > 0.005
                || self.vol_render.crop_xl[1] < 0.995
                || self.vol_render.crop_z[0] > 0.005
                || self.vol_render.crop_z[1] < 0.995;

            vol_card = vol_card
                .child(labeled_slider(
                    "Opacity Deadband",
                    format!("{:.0}%", self.vol_render.deadband * 100.0),
                    "sl-vol-db",
                    db_f,
                    ACCENT_CLOUD,
                    cx.listener(|this, t: &f32, _, cx| {
                        this.vol_render.deadband = (*t * 0.92).clamp(0.0, 0.92);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Opacity Density",
                    format!("{:.1}×", self.vol_render.density),
                    "sl-vol-den",
                    den_f,
                    ACCENT_CLOUD,
                    cx.listener(|this, t: &f32, _, cx| {
                        this.vol_render.density = (0.2 + *t * 5.8).clamp(0.2, 6.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Gradient Boundary Sculpt",
                    format!("{:.0}%", grad_f * 100.0),
                    "sl-vol-grad",
                    grad_f,
                    ACCENT_ZSLICE,
                    cx.listener(|this, t: &f32, _, cx| {
                        this.vol_render.gradient_weight = t.clamp(0.0, 1.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Volumetric Self-Shadow",
                    format!("{:.0}%", shd_f * 100.0),
                    "sl-vol-shadow",
                    shd_f,
                    ACCENT_HORIZON,
                    cx.listener(|this, t: &f32, _, cx| {
                        this.vol_render.shadow_strength = t.clamp(0.0, 1.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .pt(px(2.))
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_SECONDARY))
                                .child("8-Fetch Tricubic B-Spline"),
                        )
                        .child(toggle_switch(
                            "sw-vol-tricubic",
                            self.vol_render.tricubic,
                            ACCENT_BLUE,
                            cx.listener(|this, _, _, cx| {
                                this.toggle_volume_tricubic();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_SECONDARY))
                                .child("Empty-Space DDA Skipping"),
                        )
                        .child(toggle_switch(
                            "sw-vol-ess",
                            self.vol_render.empty_space_skipping,
                            ACCENT_BLUE,
                            cx.listener(|this, _, _, cx| {
                                this.vol_render.empty_space_skipping =
                                    !this.vol_render.empty_space_skipping;
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        )),
                )
                .child(
                    div()
                        .pt(px(4.))
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_MUTED))
                                .child("CHAIR-CUT / SUBVOLUME CROP (AUTO LOD-0)"),
                        )
                        .when(is_cropped, |el| {
                            el.child(
                                div()
                                    .id("btn-vol-crop-reset")
                                    .px(px(6.))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(ACCENT_BLUE))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.reset_volume_crop();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Reset"),
                            )
                        }),
                )
                .child(labeled_slider(
                    "Inline Min",
                    format!("{:.0}%", self.vol_render.crop_il[0] * 100.0),
                    "sl-crop-il0",
                    self.vol_render.crop_il[0],
                    ACCENT_INLINE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let hi = this.vol_render.crop_il[1];
                        this.vol_render.crop_il[0] = t.clamp(0.0, (hi - 0.04).max(0.0));
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Inline Max",
                    format!("{:.0}%", self.vol_render.crop_il[1] * 100.0),
                    "sl-crop-il1",
                    self.vol_render.crop_il[1],
                    ACCENT_INLINE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let lo = this.vol_render.crop_il[0];
                        this.vol_render.crop_il[1] = t.clamp((lo + 0.04).min(1.0), 1.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Crossline Min",
                    format!("{:.0}%", self.vol_render.crop_xl[0] * 100.0),
                    "sl-crop-xl0",
                    self.vol_render.crop_xl[0],
                    ACCENT_CROSSLINE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let hi = this.vol_render.crop_xl[1];
                        this.vol_render.crop_xl[0] = t.clamp(0.0, (hi - 0.04).max(0.0));
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Crossline Max",
                    format!("{:.0}%", self.vol_render.crop_xl[1] * 100.0),
                    "sl-crop-xl1",
                    self.vol_render.crop_xl[1],
                    ACCENT_CROSSLINE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let lo = this.vol_render.crop_xl[0];
                        this.vol_render.crop_xl[1] = t.clamp((lo + 0.04).min(1.0), 1.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Depth / Time Min",
                    format!("{:.0}%", self.vol_render.crop_z[0] * 100.0),
                    "sl-crop-z0",
                    self.vol_render.crop_z[0],
                    ACCENT_ZSLICE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let hi = this.vol_render.crop_z[1];
                        this.vol_render.crop_z[0] = t.clamp(0.0, (hi - 0.04).max(0.0));
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ))
                .child(labeled_slider(
                    "Depth / Time Max",
                    format!("{:.0}%", self.vol_render.crop_z[1] * 100.0),
                    "sl-crop-z1",
                    self.vol_render.crop_z[1],
                    ACCENT_ZSLICE,
                    cx.listener(|this, t: &f32, _, cx| {
                        let lo = this.vol_render.crop_z[0];
                        this.vol_render.crop_z[1] = t.clamp((lo + 0.04).min(1.0), 1.0);
                        this.note_interactive_motion();
                        cx.notify();
                    }),
                ));
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(looks_card)
            .child(vol_card)
            .child(gsd_card)
            .child(attr_card)
            .child(self.render_operator_runner_card(cx))
            .child(derived_card)
            .child(cmap_card)
            .into_any_element()
    }

    fn render_tab_interpret(&self, cx: &mut Context<Self>) -> AnyElement {
        let hor = self.horizons.get(self.active_horizon);
        let hor_vis = hor.is_some_and(|h| h.visible);
        let hor_picks = self.horizon_cached_stats(self.active_horizon).0;
        let hor_name = hor
            .map(|h| h.name.clone())
            .unwrap_or_else(|| "Horizon-1".into());
        let hor_depth_col = hor.is_some_and(|h| h.color_by_depth);

        let strict_frac = ((self.tracker_cfg.min_correlation - 0.30) / 0.68).clamp(0.0, 1.0);
        let picking_hor = self.interaction_mode == InteractionMode::PickHorizonSeed;

        let hor_card = card("3D HORIZON AUTO-TRACKER (MPE)")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                "sw-hor",
                                hor_vis,
                                ACCENT_HORIZON,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                        h.visible = !h.visible;
                                        this.sync_runtime_into_active_tab();
                                        this.dirty_interp = true;
                                        this.dirty_section_2d = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(hor_name),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("{hor_picks} pts")),
                    ),
            )
            .child(icon_action_button(
                "btn-pick-hor",
                Icon::Horizon,
                ACCENT_HORIZON,
                if picking_hor {
                    "Click any 3D/2D slice to drop seed"
                } else {
                    "Pick Horizon Seed on Slice"
                },
                picking_hor,
                cx.listener(|this, _, _, cx| {
                    this.interaction_mode =
                        if this.interaction_mode == InteractionMode::PickHorizonSeed {
                            InteractionMode::Navigate
                        } else {
                            InteractionMode::PickHorizonSeed
                        };
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .children(
                        [
                            (TrackEvent::Peak, "Peak+"),
                            (TrackEvent::Trough, "Trough-"),
                            (TrackEvent::ZeroCrossingPosNeg, "Zero+-"),
                            (TrackEvent::ZeroCrossingNegPos, "Zero-+"),
                        ]
                        .into_iter()
                        .enumerate()
                        .map(|(ei, (ev, lbl))| {
                            let active = self.tracker_cfg.event == ev;
                            div()
                                .id(("track-ev", ei))
                                .flex_1()
                                .py(px(4.))
                                .rounded(px(5.))
                                .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                                .cursor_pointer()
                                .flex()
                                .justify_center()
                                .text_size(px(10.))
                                .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.tracker_cfg.event = ev;
                                        this.retrack_active_horizon();
                                        cx.notify();
                                    }),
                                )
                                .child(lbl)
                        }),
                    ),
            )
            .child(labeled_slider(
                "Fault Stop Strictness",
                format!("{:.2}", self.tracker_cfg.min_correlation),
                "sl-corr",
                strict_frac,
                ACCENT_HORIZON,
                cx.listener(|this, t: &f32, window, cx| {
                    this.tracker_cfg.min_correlation = 0.30 + *t * 0.68;
                    this.schedule_retrack_active_horizon_debounced(window, cx);
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Dip-Guided MPE (GST)"),
                    )
                    .child(toggle_switch(
                        "sw-dip-mpe",
                        self.dip_guided_tracking,
                        0xa78bfa,
                        cx.listener(|this, _, _, cx| {
                            this.dip_guided_tracking = !this.dip_guided_tracking;
                            this.retrack_active_horizon();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Color by Elevation"),
                    )
                    .child(toggle_switch(
                        "sw-hor-elev",
                        hor_depth_col,
                        ACCENT_HORIZON,
                        cx.listener(|this, _, _, cx| {
                            if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                h.color_by_depth = !h.color_by_depth;
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    )),
            )
            .child(self.render_contour_controls("int-hor", cx))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .pt(px(4.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("SURFACE GRIDDING & FAULT BARRIERS"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(3.))
                            .children(seis_interp::GridAlgorithm::ALL.into_iter().map(|algo| {
                                let active = self.grid_algo == algo;
                                div()
                                    .id(("grid-algo", algo as usize))
                                    .flex_1()
                                    .py(px(3.5))
                                    .rounded(px(4.))
                                    .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                                    .cursor_pointer()
                                    .flex()
                                    .justify_center()
                                    .text_size(px(9.5))
                                    .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.grid_algo = algo;
                                            cx.notify();
                                        }),
                                    )
                                    .child(algo.label())
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(3.))
                            .children(seis_interp::GridScope::ALL.into_iter().map(|sc| {
                                let active = self.grid_scope == sc;
                                div()
                                    .id(("grid-scope", sc as usize))
                                    .flex_1()
                                    .py(px(3.5))
                                    .rounded(px(4.))
                                    .bg(if active { c(ACCENT_HORIZON) } else { c(BG_CONTROL) })
                                    .cursor_pointer()
                                    .flex()
                                    .justify_center()
                                    .text_size(px(9.5))
                                    .text_color(if active { c(0x0b1018) } else { c(TEXT_SECONDARY) })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.grid_scope = sc;
                                            cx.notify();
                                        }),
                                    )
                                    .child(sc.label())
                            })),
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
                                    .child("Honor 3D Fault Planes"),
                            )
                            .child(toggle_switch(
                                "sw-grid-faults",
                                self.grid_respect_faults,
                                ACCENT_FAULT,
                                cx.listener(|this, _, _, cx| {
                                    this.grid_respect_faults = !this.grid_respect_faults;
                                    cx.notify();
                                }),
                            )),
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
                                    .child("Follow 3D Seismic Trend"),
                            )
                            .child(toggle_switch(
                                "sw-grid-trend",
                                self.grid_follow_seismic_trend
                                    || self.grid_algo == seis_interp::GridAlgorithm::DipGuidedTrend,
                                ACCENT_BLUE,
                                cx.listener(|this, _, _, cx| {
                                    this.grid_follow_seismic_trend =
                                        !this.grid_follow_seismic_trend;
                                    cx.notify();
                                }),
                            )),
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
                                    .child("Lock to Continuous Reflector"),
                            )
                            .child(toggle_switch(
                                "sw-grid-snap-refl",
                                self.grid_snap_to_seismic,
                                ACCENT_HORIZON,
                                cx.listener(|this, _, _, cx| {
                                    this.grid_snap_to_seismic = !this.grid_snap_to_seismic;
                                    cx.notify();
                                }),
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(5.))
                            .child(icon_action_button(
                                "btn-grid-horizon",
                                Icon::GridBox,
                                ACCENT_HORIZON,
                                "Grid Horizon",
                                false,
                                cx.listener(|this, _, window, cx| {
                                    this.run_grid_horizon_async(window, cx);
                                    cx.notify();
                                }),
                            ))
                            .child(icon_action_button(
                                "btn-fault-cutoffs",
                                Icon::Fault,
                                ACCENT_FAULT,
                                "Fault Cutoffs",
                                false,
                                cx.listener(|this, _, _, cx| {
                                    this.compute_fault_cutoffs_for_active_horizon(cx);
                                    cx.notify();
                                }),
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-clear-hor",
                        Icon::Trash,
                        TEXT_SECONDARY,
                        "Clear",
                        false,
                        cx.listener(|this, _, window, cx| {
                            let hi = this.active_horizon;
                            this.request_confirm_or_run(
                                crate::state::PendingConfirm::ClearHorizon(hi),
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-hor",
                        Icon::Export,
                        ACCENT_HORIZON,
                        "Export ASCII",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_horizon_dialog();
                            cx.notify();
                        }),
                    )),
            );

        // Faults card (multi-fault aware)
        let active_fi = self.active_fault.min(self.faults.len().saturating_sub(1));
        let flt_vis = self.faults.get(active_fi).is_some_and(|f| f.visible);
        let flt_pts = self.faults.get(active_fi).map(|f| f.total_points()).unwrap_or(0);
        let flt_name = self
            .faults
            .get(active_fi)
            .map(|f| f.name.clone())
            .unwrap_or_else(|| "Fault-1".into());
        let fault_card = card("FAULT STICKS")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                "sw-flt",
                                flt_vis,
                                ACCENT_FAULT,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(f) = this.faults.get_mut(active_fi) {
                                        f.visible = !f.visible;
                                        this.sync_runtime_into_active_tab();
                                        this.dirty_interp = true;
                                        this.dirty_section_2d = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(flt_name),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!("{flt_pts} pts")),
                            )
                            .child(
                                div()
                                    .id("btn-add-fault")
                                    .px(px(6.))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(c(ACCENT_FAULT))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.add_new_fault();
                                            cx.notify();
                                        }),
                                    )
                                    .child("+ New"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "btn-new-stick",
                        Icon::Fault,
                        ACCENT_FAULT,
                        "Stick",
                        self.interaction_mode == InteractionMode::PickFaultStick,
                        cx.listener(move |this, _, _, cx| {
                            let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                            if let Some(f) = this.faults.get_mut(fi) {
                                f.start_new_stick();
                            }
                            this.interaction_mode = InteractionMode::PickFaultStick;
                            this.status_msg = "Click along a fault plane on any 3D/2D slice (Alt+Drag to orbit)".into();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-flt",
                        Icon::Export,
                        ACCENT_FAULT,
                        "Export",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_fault_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-clr-flt",
                        Icon::Trash,
                        TEXT_SECONDARY,
                        "Clear",
                        false,
                        cx.listener(|this, _, window, cx| {
                            let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                            this.request_confirm_or_run(
                                crate::state::PendingConfirm::ClearFault(fi),
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    )),
            );

        // Wells card
        let mut well_card = card("WELLS & WIRELINE LOGS");
        for (idx, w) in self.wells.iter().enumerate() {
            let vis = w.visible;
            let name = w.name.clone();
            well_card = well_card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                ("sw-well", idx),
                                vis,
                                ACCENT_WELL,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(wb) = this.wells.get_mut(idx) {
                                        wb.visible = !wb.visible;
                                        this.sync_runtime_into_active_tab();
                                        this.dirty_interp = true;
                                        this.dirty_section_2d = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(name),
                            ),
                    ),
            );
        }
        well_card = well_card.child(
            div()
                .flex()
                .gap(px(6.))
                .child(icon_action_button(
                    "btn-import-las",
                    Icon::FolderOpen,
                    ACCENT_WELL,
                    "Import LAS",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.import_las_well_dialog();
                        cx.notify();
                    }),
                ))
                .child(icon_action_button(
                    "btn-export-las",
                    Icon::Export,
                    ACCENT_WELL,
                    "Export LAS",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.export_active_well_las_dialog();
                        cx.notify();
                    }),
                )),
        );

        // Point Sets Card
        let ps_pts = self
            .point_sets
            .get(self.active_pointset)
            .map(|p| p.points.len())
            .unwrap_or(0);
        let point_card = card("POINT SETS & TARGET PICKS")
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-pick-pt",
                        Icon::TargetPin,
                        0x2dd4bf,
                        if self.interaction_mode == InteractionMode::PickPoint {
                            "Picking..."
                        } else {
                            "Pick Point"
                        },
                        self.interaction_mode == InteractionMode::PickPoint,
                        cx.listener(|this, _, _, cx| {
                            this.interaction_mode =
                                if this.interaction_mode == InteractionMode::PickPoint {
                                    InteractionMode::Navigate
                                } else {
                                    InteractionMode::PickPoint
                                };
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-pts",
                        Icon::Export,
                        0x2dd4bf,
                        format!("Export ({ps_pts})"),
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_pointset_dialog();
                            cx.notify();
                        }),
                    )),
            );

        let qc_geobody_card = card("3D GEOBODIES & ORACLES QC")
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "interp-scan-gb",
                        Icon::Cloud3D,
                        ACCENT_HORIZON,
                        format!("Geobodies ({})", self.geobodies.len()),
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.extract_bright_spot_geobodies_async(window, cx);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "interp-run-oracles",
                        Icon::Gauge,
                        0xffffff,
                        "Verify Oracles",
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.run_all_geoscientific_oracles(cx);
                            cx.notify();
                        }),
                    )),
            )
            .child(if let Some(hr) = &self.last_horizon_oracle {
                div()
                    .text_size(px(10.5))
                    .text_color(if hr.passed { c(0x34d399) } else { c(0xfbbf24) })
                    .child(format!(
                        "Horizon '{}': {} ({:.0}% · r={:.2} · cov {:.0}%)",
                        hr.horizon_name,
                        if hr.passed { "PASS" } else { "WARN" },
                        hr.quality_score * 100.0,
                        hr.mean_neighbor_corr,
                        hr.coverage_pct,
                    ))
            } else {
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Run Verify Oracles for horizon correlation, well-marker mistie, and well-tie QC.")
            })
            .child(if let Some(wt) = &self.last_well_tie_oracle {
                div()
                    .text_size(px(10.5))
                    .text_color(if wt.passed { c(0x34d399) } else { c(0xfbbf24) })
                    .child(format!(
                        "Well-Tie '{}': |r|={:.2} (lag {:+} samp)",
                        wt.well_name, wt.best_corr, wt.best_lag_samples
                    ))
            } else {
                div()
            });

        // Grid-Constrained Surface Interpretation Card
        let s_dim = self.volume.survey();
        let max_il = s_dim.n_il().saturating_sub(1);
        let max_xl = s_dim.n_xl().saturating_sub(1);
        let max_z = s_dim.n_z().saturating_sub(1);
        let gr = self.interp_grid.clamped(s_dim.n_il(), s_dim.n_xl(), s_dim.n_z());
        let grid_step_il = (s_dim.n_il() / 16).max(1);
        let grid_step_xl = (s_dim.n_xl() / 16).max(1);
        let grid_step_z = (s_dim.n_z() / 16).max(1);
        let grid_stepper = |id_base: &'static str,
                            label: &'static str,
                            val_txt: String,
                            on_dec: Box<dyn Fn(&gpui::MouseDownEvent, &mut Window, &mut gpui::App)>,
                            on_inc: Box<dyn Fn(&gpui::MouseDownEvent, &mut Window, &mut gpui::App)>|
         -> AnyElement {
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.))
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(label),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .child(
                            div()
                                .id((id_base, 0usize))
                                .px(px(6.))
                                .py(px(1.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_dec(ev, w, cx))
                                .child("−"),
                        )
                        .child(
                            div()
                                .min_w(px(58.))
                                .text_center()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .child(val_txt),
                        )
                        .child(
                            div()
                                .id((id_base, 1usize))
                                .px(px(6.))
                                .py(px(1.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_inc(ev, w, cx))
                                .child("+"),
                        ),
                )
                .into_any_element()
        };

        let grid_card = card("GRID SURFACE INTERPRETATION")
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
                            .child(toggle_switch(
                                "sw-interp-grid-box",
                                self.show_interp_grid_box,
                                0x38bdf8,
                                cx.listener(|this, _, _, cx| {
                                    this.show_interp_grid_box = !this.show_interp_grid_box;
                                    this.dirty_interp = true;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Show Grid Box"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(
                                div()
                                    .id("btn-grid-from-poly")
                                    .px(px(5.))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(0x38bdf8))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.set_interp_grid_from_active_polygon();
                                            cx.notify();
                                        }),
                                    )
                                    .child("From Poly"),
                            )
                            .child(
                                div()
                                    .id("btn-grid-full")
                                    .px(px(5.))
                                    .py(px(1.5))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.interp_grid = seis_interp::InterpGridRegion::full_survey(
                                                this.volume.survey(),
                                            );
                                            this.show_interp_grid_box = true;
                                            this.dirty_interp = true;
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Full"),
                            ),
                    ),
            )
            .child(grid_stepper(
                "gs-il-min",
                "IL Min",
                format!("{} (..{})", gr.il_min, gr.il_max),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.il_min = this.interp_grid.il_min.saturating_sub(grid_step_il);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.il_min = (this.interp_grid.il_min + grid_step_il).min(this.interp_grid.il_max);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(grid_stepper(
                "gs-il-max",
                "IL Max",
                format!("{} / {max_il}", gr.il_max),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.il_max = this.interp_grid.il_max.saturating_sub(grid_step_il).max(this.interp_grid.il_min);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.il_max = (this.interp_grid.il_max + grid_step_il).min(max_il);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(grid_stepper(
                "gs-xl-min",
                "XL Min",
                format!("{} (..{})", gr.xl_min, gr.xl_max),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.xl_min = this.interp_grid.xl_min.saturating_sub(grid_step_xl);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.xl_min = (this.interp_grid.xl_min + grid_step_xl).min(this.interp_grid.xl_max);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(grid_stepper(
                "gs-xl-max",
                "XL Max",
                format!("{} / {max_xl}", gr.xl_max),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.xl_max = this.interp_grid.xl_max.saturating_sub(grid_step_xl).max(this.interp_grid.xl_min);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.xl_max = (this.interp_grid.xl_max + grid_step_xl).min(max_xl);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(grid_stepper(
                "gs-z-min",
                "Z Window",
                format!("{}..{} / {max_z}", gr.z_min, gr.z_max),
                Box::new(cx.listener(move |this, _, _, cx| {
                    this.interp_grid.z_min = this.interp_grid.z_min.saturating_sub(grid_step_z);
                    this.interp_grid.z_max = (this.interp_grid.z_max + grid_step_z).min(max_z);
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(move |this, _, _, cx| {
                    if this.interp_grid.z_max > this.interp_grid.z_min + grid_step_z * 2 {
                        this.interp_grid.z_min += grid_step_z;
                        this.interp_grid.z_max -= grid_step_z;
                    }
                    this.show_interp_grid_box = true;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(grid_stepper(
                "gs-step",
                "Grid Step",
                format!("{}×{}", gr.il_step, gr.xl_step),
                Box::new(cx.listener(|this, _, _, cx| {
                    let s = (this.interp_grid.il_step / 2).max(1);
                    this.interp_grid.il_step = s;
                    this.interp_grid.xl_step = s;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
                Box::new(cx.listener(|this, _, _, cx| {
                    let s = (this.interp_grid.il_step * 2).min(16);
                    this.interp_grid.il_step = s;
                    this.interp_grid.xl_step = s;
                    this.dirty_interp = true;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(toggle_switch(
                                "sw-grid-mask-poly",
                                self.interp_grid_use_polygon_mask,
                                0x38bdf8,
                                cx.listener(|this, _, _, cx| {
                                    this.interp_grid_use_polygon_mask =
                                        !this.interp_grid_use_polygon_mask;
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("Mask by Polygon"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(toggle_switch(
                                "sw-grid-snap-after",
                                self.interp_grid_snap_after_interp,
                                ACCENT_HORIZON,
                                cx.listener(|this, _, _, cx| {
                                    this.interp_grid_snap_after_interp =
                                        !this.interp_grid_snap_after_interp;
                                    cx.notify();
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("Snap Interp"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(icon_action_button(
                        "btn-grid-select-2d",
                        Icon::GridBox,
                        0x38bdf8,
                        if self.interaction_mode == InteractionMode::SelectInterpGrid {
                            "Selecting..."
                        } else {
                            "Select 2D"
                        },
                        self.interaction_mode == InteractionMode::SelectInterpGrid,
                        cx.listener(|this, _, _, cx| {
                            this.interaction_mode =
                                if this.interaction_mode == InteractionMode::SelectInterpGrid {
                                    InteractionMode::Navigate
                                } else {
                                    this.show_interp_grid_box = true;
                                    this.dirty_interp = true;
                                    this.mark_frame_dirty();
                                    InteractionMode::SelectInterpGrid
                                };
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-grid-run-track",
                        Icon::Horizon,
                        0xffffff,
                        "Track Grid",
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.run_grid_interpretation(seis_interp::GridInterpMode::Track);
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(icon_action_button(
                        "btn-grid-run-snap",
                        Icon::Bolt,
                        ACCENT_HORIZON,
                        "Snap",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.run_grid_interpretation(seis_interp::GridInterpMode::SnapWindow);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-grid-run-interp",
                        Icon::Layers,
                        0x34d399,
                        "Interp",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.run_grid_interpretation(seis_interp::GridInterpMode::Interpolate);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-grid-run-smooth",
                        Icon::Sliders,
                        0xa78bfa,
                        "Smooth",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.run_grid_interpretation(seis_interp::GridInterpMode::Smooth);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-grid-run-clear",
                        Icon::Trash,
                        TEXT_SECONDARY,
                        "Clear",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.run_grid_interpretation(seis_interp::GridInterpMode::Clear);
                            cx.notify();
                        }),
                    )),
            );

        // Polygons Card
        let active_pi = self.active_polygon.min(self.polygons.len().saturating_sub(1));
        let poly_opt = self.polygons.get(active_pi);
        let poly_name = poly_opt
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "None".into());
        let poly_vis = poly_opt.is_some_and(|p| p.visible);
        let poly_closed = poly_opt.is_some_and(|p| p.closed);
        let poly_filled = poly_opt.is_some_and(|p| p.filled);
        let poly_meta_txt = poly_opt
            .map(|p| {
                let m = p.metrics(s_dim);
                format!("{}v · {:.2} km² · {}", m.vertex_count, m.area_km2, p.category)
            })
            .unwrap_or_else(|| "Click + New or Draw to delineate".into());
        let polygon_card = card("POLYGON DELINEATION")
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
                            .child(toggle_switch(
                                "sw-poly-vis",
                                poly_vis,
                                0x38bdf8,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(p) = this.polygons.get_mut(active_pi) {
                                        p.visible = !p.visible;
                                        this.sync_runtime_into_active_tab();
                                        this.dirty_interp = true;
                                        this.dirty_section_2d = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(poly_name),
                            ),
                    )
                    .child(
                        div()
                            .id("btn-add-poly-insp")
                            .px(px(6.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(0x38bdf8))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.add_new_polygon("General");
                                    this.interaction_mode = InteractionMode::PickPolygon;
                                    cx.notify();
                                }),
                            )
                            .child("+ New"),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child(poly_meta_txt),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(icon_action_button(
                        "btn-draw-poly",
                        Icon::Polygon,
                        0x38bdf8,
                        if self.interaction_mode == InteractionMode::PickPolygon {
                            "Drawing..."
                        } else {
                            "Draw"
                        },
                        self.interaction_mode == InteractionMode::PickPolygon,
                        cx.listener(|this, _, _, cx| {
                            if this.interaction_mode == InteractionMode::PickPolygon {
                                this.interaction_mode = InteractionMode::Navigate;
                            } else {
                                if this.polygons.is_empty() {
                                    this.add_new_polygon("General");
                                }
                                this.interaction_mode = InteractionMode::PickPolygon;
                            }
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-poly-close",
                        Icon::Layers,
                        if poly_closed { 0x34d399 } else { TEXT_SECONDARY },
                        if poly_closed { "Closed" } else { "Open" },
                        false,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(p) = this.polygons.get_mut(active_pi) {
                                p.closed = !p.closed;
                                this.has_unsaved_changes = true;
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-poly-fill",
                        Icon::Palette,
                        if poly_filled { 0x38bdf8 } else { TEXT_SECONDARY },
                        if poly_filled { "Filled" } else { "Line" },
                        false,
                        cx.listener(move |this, _, _, cx| {
                            if let Some(p) = this.polygons.get_mut(active_pi) {
                                p.filled = !p.filled;
                                if p.filled {
                                    p.closed = true;
                                }
                                this.has_unsaved_changes = true;
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(icon_action_button(
                        "btn-poly-stats",
                        Icon::Gauge,
                        0x34d399,
                        "Stats",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.compute_active_polygon_stats();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-poly-geojson",
                        Icon::Export,
                        0x38bdf8,
                        "GeoJSON",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.export_polygon_geojson_dialog(active_pi);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-poly-ascii",
                        Icon::Export,
                        TEXT_SECONDARY,
                        "ASCII",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.export_polygon_ascii_dialog(active_pi);
                            cx.notify();
                        }),
                    )),
            );

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(hor_card)
            .child(grid_card)
            .child(polygon_card)
            .child(qc_geobody_card)
            .child(fault_card)
            .child(point_card)
            .child(well_card)
            .into_any_element()
    }

    /// Dedicated Agent Co-Presence, Autonomous Discovery & Hypothesis Staging Review Tab.
    fn render_tab_wells(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut well_list = div().flex().flex_col().gap(px(4.));
        if self.wells.is_empty() {
            well_list = well_list.child(
                div()
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child("No wells loaded — import a CWLS LAS 2.0 file below."),
            );
        } else {
            for (wi, w) in self.wells.iter().enumerate() {
                let active = wi == self.active_well;
                well_list = well_list.child(
                    div()
                        .id(("insp-well-row", wi))
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(if active {
                            c(BG_ACTIVE_TINT)
                        } else {
                            c(0x0d121b)
                        })
                        .border_1()
                        .border_color(if active {
                            c(ACCENT_WELL)
                        } else {
                            c(BORDER_SUBTLE)
                        })
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_between()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.active_well = wi;
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .child(
                                    div()
                                        .text_size(px(11.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(w.name.clone()),
                                )
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(format!(
                                            "{} curves · {} tops",
                                            w.logs.len(),
                                            w.markers.len()
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .id(("insp-well-open", wi))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                .cursor_pointer()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.open_log_view_for(wi, None);
                                        cx.notify();
                                    }),
                                )
                                .child("Open Logs"),
                        ),
                );
            }
        }

        let wells_card = card("WELLS & PETROPHYSICS")
            .child(well_list)
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "insp-well-imp-las",
                        Icon::Well,
                        ACCENT_WELL,
                        "Import LAS",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.import_las_well_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "insp-well-exp-las",
                        Icon::Export,
                        ACCENT_ZSLICE,
                        "Export LAS",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_well_las_dialog();
                            cx.notify();
                        }),
                    )),
            );

        let tie_card = card("SEISMIC WELL-TIE & TOPS")
            .child(icon_action_button(
                "insp-well-tie-qc",
                Icon::Gauge,
                0xffffff,
                "Run Well-Tie Oracle QC",
                true,
                cx.listener(|this, _, _, cx| {
                    this.run_all_geoscientific_oracles(cx);
                    cx.notify();
                }),
            ))
            .child(if let Some(wt) = &self.last_well_tie_oracle {
                div()
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0d121b))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .text_size(px(10.5))
                    .text_color(if wt.passed { c(0x34d399) } else { c(0xfbbf24) })
                    .child(format!(
                        "{}: |r| = {:.2} · lag {:+} samp · {}",
                        wt.well_name,
                        wt.best_corr,
                        wt.best_lag_samples,
                        if wt.passed { "PASS" } else { "WARN" }
                    ))
            } else {
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Run Well-Tie QC to correlate synthetic seismogram against 3D seismic.")
            });

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(wells_card)
            .child(tie_card)
            .into_any_element()
    }

    fn render_tab_agent(&self, cx: &mut Context<Self>) -> AnyElement {
        let listening = self
            .agent_bridge
            .as_ref()
            .is_some_and(|b| b.is_listening());
        let read_only = self.agent_read_only;
        let (st_lbl, st_col) = if !listening {
            ("OFFLINE", 0xf43f5e)
        } else if read_only {
            ("READ-ONLY", 0xf59e0b)
        } else {
            ("LIVE", 0x34d399)
        };

        let bridge_card = card("LIVE MCP CO-PRESENCE")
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
                            .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(st_col)))
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(format!("{st_lbl} · {} ops", self.agent_ops_count)),
                            ),
                    )
                    .child(
                        div()
                            .id("ag-tab-ro")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if read_only { c(0xf59e0b) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if read_only {
                                    s.bg(c(0xf59e0b))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if read_only {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.set_agent_read_only(!this.agent_read_only);
                                    cx.notify();
                                }),
                            )
                            .child(if read_only { "Unlock" } else { "Read-Only" }),
                    ),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("CLI: ./target/release/seistect-mcp")),
            );

        let mut hyp_card = card("DISCOVERY & HYPOTHESIS REVIEW").child(icon_action_button(
            "ag-run-discover",
            Icon::Bolt,
            0xffffff,
            "Run Autonomous Discovery Scan",
            true,
            cx.listener(|this, _, window, cx| {
                this.run_discovery_scan_async(window, cx);
                cx.notify();
            }),
        ));

        if self.hypotheses.is_empty() {
            hyp_card = hyp_card.child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Run a scan or connect an MCP agent to stage Proposed geological findings for review."),
            );
        } else {
            for hyp in &self.hypotheses {
                let hid = hyp.id;
                let focus = hyp.focus_grid;
                let status_col = hyp.status.accent_hex();
                let status_lbl = hyp.status.badge();
                let expanded = self.expanded_hypotheses.contains(&hid);
                let ev_count = hyp.evidence.len();
                let first_ev = hyp
                    .evidence
                    .first()
                    .map(|e| e.summary.clone())
                    .unwrap_or_else(|| hyp.claim.clone());

                let mut card_div = div()
                    .id(("ag-hyp-row", hid))
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0d121b))
                    .border_1()
                    .border_color(if expanded {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_grid_point(focus);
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
                                    .px(px(4.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(c(status_col))
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0b0e14))
                                    .child(status_lbl),
                            )
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(format!("{:.0}% conf", hyp.confidence * 100.0)),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(hyp.title.clone()),
                    );

                if expanded {
                    card_div = card_div.child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(hyp.claim.clone()),
                    );
                    for (ei, ev) in hyp.evidence.iter().enumerate() {
                        card_div = card_div.child(
                            div()
                                .pl(px(6.))
                                .border_l_2()
                                .border_color(c(ACCENT_ZSLICE))
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!(
                                    "{}. [{}] {}",
                                    ei + 1,
                                    ev.kind,
                                    ev.summary
                                )),
                        );
                    }
                } else {
                    card_div = card_div.child(
                        div()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(first_ev),
                    );
                }

                card_div = card_div.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.))
                        .pt(px(2.))
                        .child(
                            div()
                                .flex()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .id(("ag-hyp-acc", hid))
                                        .px(px(6.))
                                        .py(px(1.5))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|s| s.bg(rgba(0x34d39944)))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(0x34d399))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.set_hypothesis_status(
                                                    hid,
                                                    seis_interp::FindingStatus::Accepted,
                                                );
                                                cx.notify();
                                            }),
                                        )
                                        .child("✓ Accept"),
                                )
                                .child(
                                    div()
                                        .id(("ag-hyp-rej", hid))
                                        .px(px(6.))
                                        .py(px(1.5))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|s| s.bg(rgba(0xf43f5e44)))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(0xf43f5e))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.set_hypothesis_status(
                                                    hid,
                                                    seis_interp::FindingStatus::Rejected,
                                                );
                                                cx.notify();
                                            }),
                                        )
                                        .child("✕ Reject"),
                                ),
                        )
                        .child(
                            div()
                                .id(("ag-hyp-exp", hid))
                                .px(px(5.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .text_color(c(TEXT_SECONDARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        if !this.expanded_hypotheses.remove(&hid) {
                                            this.expanded_hypotheses.insert(hid);
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(if expanded {
                                    "▾ Less".to_string()
                                } else {
                                    format!("▸ {ev_count} ev")
                                }),
                        ),
                );
                hyp_card = hyp_card.child(card_div);
            }
        }

        let mut prov_card = card("LIVE PROVENANCE LOG");
        if self.agent_provenance.is_empty() {
            prov_card = prov_card.child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child("Audit trail of live agent commands appears here."),
            );
        } else {
            for e in self.agent_provenance.iter().rev().take(8) {
                prov_card = prov_card.child(
                    div()
                        .text_size(px(9.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(format!("#{} {} · {} ({:.0}ms)", e.seq, e.command_name, e.summary, e.elapsed_ms)),
                );
            }
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(bridge_card)
            .child(hyp_card)
            .child(prov_card)
            .into_any_element()
    }

    fn render_tab_data(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.volume.survey();
        let info_card = card("ACTIVE SURVEY").child(
            div()
                .text_size(px(11.5))
                .text_color(c(TEXT_SECONDARY))
                .child(format!(
                    "{}\nStorage: {}\nInline: {}..{} ({})  ·  XL: {}..{} ({})\nZ: {:.0}..{:.0} {} (dt={})",
                    s.name,
                    self.storage_label,
                    s.inline.start,
                    s.inline.stop,
                    s.n_il(),
                    s.crossline.start,
                    s.crossline.stop,
                    s.n_xl(),
                    s.z.start,
                    s.z.stop(),
                    s.z_domain.unit_label(),
                    s.z.step
                )),
        );

        let io_card = card("PROJECT, STORAGE & EXPORTS")
            .child(icon_action_button(
                "data-export-hub",
                Icon::Export,
                0xffffff,
                "Open Export Center (PNG / SEG-Y / LAS / All)",
                true,
                cx.listener(|this, _, _, cx| {
                    this.export_modal_open = true;
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "data-open-proj",
                        Icon::FolderOpen,
                        ACCENT_WELL,
                        "Open Project",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.request_confirm_or_run(
                                crate::state::PendingConfirm::OpenProject,
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "data-save-proj",
                        Icon::Save,
                        ACCENT_WELL,
                        "Save Project",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.save_project_dialog();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "data-open-sgy",
                        Icon::Database,
                        ACCENT_ZSLICE,
                        "Open SEG-Y",
                        false,
                        cx.listener(|this, _, window, cx| {
                            this.request_confirm_or_run(
                                crate::state::PendingConfirm::OpenSegy,
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "data-open-sbrk",
                        Icon::Cloud3D,
                        ACCENT_INLINE,
                        "Open .sbrk",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_bricked_dialog();
                            cx.notify();
                        }),
                    )),
            )
            .child(icon_action_button(
                "data-save-sbrk",
                Icon::Layers,
                ACCENT_CROSSLINE,
                "Convert -> Fast 64³ Bricked (.sbrk)",
                false,
                cx.listener(|this, _, _, cx| {
                    this.save_bricked_dialog();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-exp-sgy",
                Icon::Export,
                ACCENT_HORIZON,
                "Export Active Attribute SEG-Y...",
                false,
                cx.listener(|this, _, window, cx| {
                    this.export_active_attribute_segy_dialog(window, cx);
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-load-f3",
                Icon::Cube3D,
                ACCENT_WELL,
                "Load Netherlands F3 3D (Real + 4 Wells)",
                false,
                cx.listener(|this, _, window, cx| {
                    this.request_confirm_or_run(
                        crate::state::PendingConfirm::LoadF3,
                        window,
                        cx,
                    );
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-reset-syn",
                Icon::Refresh,
                TEXT_SECONDARY,
                "Switch to Synthetic Basin 3D",
                false,
                cx.listener(|this, _, window, cx| {
                    this.request_confirm_or_run(
                        crate::state::PendingConfirm::LoadSynthetic,
                        window,
                        cx,
                    );
                    cx.notify();
                }),
            ));

        let compute_card = card("COMPUTE ENGINE (RUST / MOJO)")
            .child(
                div()
                    .text_size(px(11.5))
                    .text_color(c(TEXT_PRIMARY))
                    .child(format!("Active: {}", self.engine.backend_name())),
            )
            .child(icon_action_button(
                "btn-open-mojo-studio",
                Icon::Bolt,
                0xffffff,
                "Open Mojo Kernel Studio",
                true,
                cx.listener(|this, _, _, cx| {
                    this.ribbon_tab = RibbonTab::MojoKernels;
                    this.inspector_open = true;
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-load-mojo",
                        Icon::FolderOpen,
                        ACCENT_HORIZON,
                        "Load Mojo .so...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.load_mojo_backend_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-rust-cpu",
                        Icon::Refresh,
                        TEXT_SECONDARY,
                        "Rust CPU",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.reset_rust_backend();
                            cx.notify();
                        }),
                    )),
            );

        let storage = self.project.storage_summary();
        let ram_bytes = self.volumes.total_ram_bytes();
        let proj_badge = if self.project.is_scratch() {
            "Scratch (unsaved folder)"
        } else if self.has_unsaved_changes {
            "Unsaved changes *"
        } else {
            "Saved"
        };

        let workspace_card = card("PROJECT WORKING DIRECTORY")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(12.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(self.project.name().to_string()),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(if self.project.is_scratch() || self.has_unsaved_changes {
                                c(0x2a2110)
                            } else {
                                c(0x102b23)
                            })
                            .text_size(px(9.5))
                            .text_color(if self.project.is_scratch() || self.has_unsaved_changes {
                                c(0xfbbf24)
                            } else {
                                c(0x34d399)
                            })
                            .child(proj_badge),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child(self.project.root().display().to_string()),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!(
                        "Disk: {} ({} .sbrk: {}, Interp: {}, Cache: {})\nResident Volume RAM: {}  ·  Auto-Spill >= {}",
                        seis_io::format_bytes(storage.total_bytes),
                        storage.volume_file_count,
                        seis_io::format_bytes(storage.volumes_bytes),
                        seis_io::format_bytes(storage.interp_bytes),
                        seis_io::format_bytes(storage.cache_bytes),
                        seis_io::format_bytes(ram_bytes),
                        seis_io::format_bytes(self.project.auto_spill_volume_bytes()),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "proj-new-dir",
                        Icon::Plus,
                        0x34d399,
                        "New Project",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.new_project_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "proj-reveal-dir",
                        Icon::FolderOpen,
                        ACCENT_ZSLICE,
                        "Open Folder",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.reveal_project_folder();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "proj-purge-cache",
                        Icon::Refresh,
                        TEXT_SECONDARY,
                        "Purge Cache",
                        false,
                        cx.listener(|this, _, _, cx| {
                            let (cnt, bytes) = this.project.purge_cache();
                            this.push_toast(
                                crate::state::ToastLevel::Info,
                                format!(
                                    "Purged {cnt} cache file(s) ({})",
                                    seis_io::format_bytes(bytes)
                                ),
                            );
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "proj-compact-vols",
                        Icon::Layers,
                        ACCENT_HORIZON,
                        "Compact .sbrk",
                        false,
                        cx.listener(|this, _, _, cx| {
                            let (cnt, bytes) = this.compact_project_volumes();
                            this.push_toast(
                                crate::state::ToastLevel::Info,
                                format!(
                                    "Compacted {cnt} unused .sbrk file(s) ({})",
                                    seis_io::format_bytes(bytes)
                                ),
                            );
                            cx.notify();
                        }),
                    )),
            );

        let recent_card = if !self.recent_projects.is_empty() {
            let mut rc = card("RECENT PROJECTS");
            for (ri, entry) in self.recent_projects.iter().take(6).enumerate() {
                let p_open = entry.path.clone();
                let title = entry.name.clone();
                let meta = format!(
                    "{} · {}×{}×{} · {} vol(s)",
                    entry.survey_name,
                    entry.survey_dims[0],
                    entry.survey_dims[1],
                    entry.survey_dims[2],
                    entry.volume_count
                );
                rc = rc.child(
                    div()
                        .id(("recent-proj-row", ri))
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .flex()
                        .flex_col()
                        .gap(px(1.5))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                match this.open_project_from_dir(&p_open) {
                                    Ok(msg) => this.push_toast(crate::state::ToastLevel::Success, msg),
                                    Err(err) => this.push_toast(
                                        crate::state::ToastLevel::Error,
                                        format!("Open failed: {err}"),
                                    ),
                                }
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(meta),
                        ),
                );
            }
            Some(rc)
        } else {
            None
        };

        let mut root_col = div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(workspace_card);
        if let Some(rc) = recent_card {
            root_col = root_col.child(rc);
        }
        root_col
            .child(info_card)
            .child(io_card)
            .child(compute_card)
            .into_any_element()
    }

    /// Collapsible bottom 2D inspector drawer (Trace & FFT, Random Line 2D, Well Logs, Survey Info).
    pub fn render_bottom_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.drawer_tab == DrawerTab::RandomLine {
            self.ensure_random_line_image(window, cx);
        }

        let active_drawer_tab = self.drawer_tab;
        let dtab = |id: &'static str, tab: DrawerTab, label: &'static str| {
            let active = active_drawer_tab == tab;
            div()
                .id(id)
                .px(px(10.))
                .py(px(4.))
                .rounded(px(5.))
                .bg(if active { c(BG_ACTIVE_TINT) } else { rgba(0x00000000) })
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(11.5))
                .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.drawer_tab = tab;
                        cx.notify();
                    }),
                )
                .child(label)
        };

        let content: AnyElement = match self.drawer_tab {
            DrawerTab::TraceFft => {
                let (trc, spec) = self.compute_active_trace_fft();
                let s = self.volume.survey();
                let z_frac = self.z_idx as f32 / s.n_z().saturating_sub(1).max(1) as f32;
                div()
                    .flex()
                    .flex_1()
                    .h_full()
                    .gap(px(10.))
                    .child(vector_line_plot(
                        format!(
                            "Seismic Trace · IL {} / XL {}",
                            s.inline.value_at(self.il_idx),
                            s.crossline.value_at(self.xl_idx)
                        ),
                        trc,
                        ACCENT_ZSLICE,
                        Some(z_frac),
                        s.z_domain.axis_label(),
                    ))
                    .child(vector_line_plot(
                        "FFT Amplitude Spectrum",
                        spec,
                        ACCENT_CROSSLINE,
                        None,
                        "Frequency (Hz)",
                    ))
                    .into_any_element()
            }
            DrawerTab::RandomLine => {
                let img = self.random_image.clone();
                div()
                    .flex()
                    .flex_1()
                    .h_full()
                    .rounded(px(8.))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                if let Some(ri) = img.clone() {
                                    let _ = window.paint_image(
                                        bounds,
                                        Corners::all(px(6.)),
                                        ri,
                                        0,
                                        false,
                                    );
                                }
                            },
                        )
                        .size_full(),
                    )
                    .into_any_element()
            }
            DrawerTab::WellLogs => {
                if let Some(well) = self.wells.get(self.active_well) {
                    let colors = [ACCENT_CROSSLINE, ACCENT_ZSLICE, ACCENT_INLINE];
                    let mut row = div().flex().flex_1().h_full().gap(px(8.));
                    for (i, log) in well.logs.iter().take(3).enumerate() {
                        row = row.child(vector_line_plot(
                            format!("{} · {} ({})", well.name, log.name, log.unit),
                            log.values.clone(),
                            colors[i % colors.len()],
                            None,
                            self.volume.survey().z_domain.axis_label(),
                        ));
                    }
                    row.into_any_element()
                } else {
                    div()
                        .text_size(px(12.))
                        .text_color(c(TEXT_MUTED))
                        .child("No wells loaded.")
                        .into_any_element()
                }
            }
            DrawerTab::SurveyInfo => div()
                .id("drawer-survey-info-scroll")
                .flex_1()
                .h_full()
                .overflow_y_scroll()
                .p(px(10.))
                .rounded(px(8.))
                .bg(c(0x0b0e14))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .text_size(px(11.5))
                .text_color(c(TEXT_SECONDARY))
                .child(self.header_text.clone())
                .into_any_element(),
        };

        div()
            .w_full()
            .h(px(self.drawer_height))
            .flex_shrink_0()
            .bg(c(BG_SIDEBAR))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(32.))
                    .px(px(10.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(dtab("dt-trace", DrawerTab::TraceFft, "Trace & FFT"))
                            .child(dtab("dt-rand", DrawerTab::RandomLine, "Random Line 2D"))
                            .child(dtab("dt-wells", DrawerTab::WellLogs, "Well Logs"))
                            .child(dtab("dt-info", DrawerTab::SurveyInfo, "Survey / Header")),
                    )
                    .child(
                        div()
                            .id("close-drawer")
                            .px(px(8.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.drawer_open = false;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("✕ Close"),
                    ),
            )
            .child(div().flex_1().p(px(10.)).flex().child(content))
            .into_any_element()
    }

    pub fn render_status_bar(&self, cx: &mut Context<Self>) -> AnyElement {
        let sep = || {
            div()
                .w(px(1.))
                .h(px(11.))
                .bg(c(BORDER_SUBTLE))
                .flex_shrink_0()
        };

        // Live 3D cursor world X / Y / Z readout in fixed-width cells so numbers never jitter
        // or shift neighboring footer items when values cross digit counts or go to zero/idle.
        let cursor_pill: Option<AnyElement> = if !self.has_loaded_volume {
            None
        } else {
            let z_unit = self.volume.survey().z_domain.unit_label();
            let (lbl_x, val_x, unit_x, lbl_y, val_y, unit_y, val_z, active) =
                if let Some(h) = self.hovered_hit {
                    let s = self.volume.survey();
                    let w = s.grid_to_world(h.il_f, h.xl_f, h.z_f);
                    (
                        "X",
                        format!("{:.1}", w[0]),
                        "m",
                        "Y",
                        format!("{:.1}", w[1]),
                        "m",
                        format!("{:.0}", w[2]),
                        true,
                    )
                } else if let Some((lx, ly)) = self.viewport_cursor_xy {
                    let b = self.viewport_bounds.get();
                    let bw = f32::from(b.size.width).max(1.0);
                    let bh = f32::from(b.size.height).max(1.0);
                    let ndc_x = (lx / bw) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (ly / bh) * 2.0;
                    let (ro, rd) = self.camera.screen_ray(ndc_x, ndc_y, bw / bh);
                    let s = self.volume.survey();
                    let he = s.scene_half_extents(self.z_exaggeration);
                    if rd.y.abs() > 1e-5 {
                        let t = -ro.y / rd.y;
                        if t > 0.0 {
                            let p = ro + rd * t;
                            let il_f = ((p.z / he.z.max(1e-4)) * 0.5 + 0.5)
                                * s.n_il().saturating_sub(1) as f32;
                            let xl_f = ((p.x / he.x.max(1e-4)) * 0.5 + 0.5)
                                * s.n_xl().saturating_sub(1) as f32;
                            let z_f = (s.n_z() / 2) as f32;
                            let w = s.grid_to_world(il_f, xl_f, z_f);
                            (
                                "X",
                                format!("{:.1}", w[0]),
                                "m",
                                "Y",
                                format!("{:.1}", w[1]),
                                "m",
                                "—".to_string(),
                                true,
                            )
                        } else {
                            (
                                "X",
                                format!("{:.0}", lx),
                                "px",
                                "Y",
                                format!("{:.0}", ly),
                                "px",
                                "—".to_string(),
                                true,
                            )
                        }
                    } else {
                        (
                            "X",
                            format!("{:.0}", lx),
                            "px",
                            "Y",
                            format!("{:.0}", ly),
                            "px",
                            "—".to_string(),
                            true,
                        )
                    }
                } else {
                    (
                        "X",
                        "—".to_string(),
                        "m",
                        "Y",
                        "—".to_string(),
                        "m",
                        "—".to_string(),
                        false,
                    )
                };

            let val_col = if active { c(0x7dd3fc) } else { c(TEXT_MUTED) };
            let dim_col = c(TEXT_MUTED);
            let coord_cell = |lbl: &'static str, val: String, unit: &'static str, vw: f32, uw: f32| {
                div()
                    .flex()
                    .items_center()
                    .gap(px(3.))
                    .flex_shrink_0()
                    .child(
                        div()
                            .w(px(9.))
                            .text_color(dim_col)
                            .child(lbl),
                    )
                    .child(
                        div()
                            .w(px(vw))
                            .flex()
                            .justify_end()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_color(val_col)
                            .child(val),
                    )
                    .child(
                        div()
                            .w(px(uw))
                            .text_color(dim_col)
                            .child(unit),
                    )
            };

            Some(
                div()
                    .px(px(7.))
                    .py(px(1.5))
                    .rounded(px(4.))
                    .bg(c(0x132033))
                    .border_1()
                    .border_color(c(0x284366))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .flex_shrink_0()
                    .text_size(px(10.5))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .child(coord_cell(lbl_x, val_x, unit_x, 66., 15.))
                    .child(coord_cell(lbl_y, val_y, unit_y, 66., 15.))
                    .child(coord_cell("Z", val_z, z_unit, 40., 16.))
                    .into_any_element(),
            )
        };

        let compute_pill: Option<AnyElement> = self.last_compute_info.as_ref().map(|(op, ms)| {
            let dur = if *ms >= 1000.0 {
                format!("{:.2} s", *ms / 1000.0)
            } else if *ms < 0.1 {
                "<0.1 ms".into()
            } else {
                format!("{ms:.1} ms")
            };
            div()
                .px(px(7.))
                .py(px(1.5))
                .rounded(px(4.))
                .bg(c(0x102b23))
                .border_1()
                .border_color(c(0x226652))
                .flex()
                .items_center()
                .gap(px(4.))
                .flex_shrink_0()
                .text_size(px(10.5))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(c(0x34d399))
                .child(
                    div()
                        .max_w(px(130.))
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .child(format!("⚡ {op}:")),
                )
                .child(
                    div()
                        .w(px(50.))
                        .flex()
                        .justify_end()
                        .whitespace_nowrap()
                        .child(dur),
                )
                .into_any_element()
        });

        let mcp_status = if self.agent_bridge.as_ref().is_some_and(|b| b.is_listening()) {
            if self.agent_read_only { "RO" } else { "Live" }
        } else {
            "Off"
        };

        // Fixed-width GPU telemetry cells so frame time, preview scale %, resolution, and
        // "fast" preview badge never shift adjacent footer elements.
        let (gpu_ms_txt, gpu_scale_txt, gpu_res_txt, gpu_fast_txt) = if self.last_render_px.0 > 0 {
            (
                format!("{:.1}ms", self.last_render_ms),
                format!("{}%", self.last_scale_pct),
                format!("{}×{}", self.last_render_px.0, self.last_render_px.1),
                if self.last_was_preview { "fast" } else { "" },
            )
        } else {
            ("ready".into(), "—".into(), "—".into(), "")
        };

        let gpu_group = div()
            .flex()
            .items_center()
            .gap(px(4.))
            .flex_shrink_0()
            .text_size(px(10.5))
            .text_color(c(TEXT_MUTED))
            .child(div().flex_shrink_0().child("GPU"))
            .child(
                div()
                    .w(px(48.))
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .child(gpu_ms_txt),
            )
            .child(div().flex_shrink_0().child("·"))
            .child(
                div()
                    .w(px(32.))
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .child(gpu_scale_txt),
            )
            .child(
                div()
                    .w(px(76.))
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .child(format!("({gpu_res_txt})")),
            )
            .child(
                div()
                    .w(px(26.))
                    .flex()
                    .justify_center()
                    .whitespace_nowrap()
                    .text_color(c(0xfbbf24))
                    .child(gpu_fast_txt),
            );

        let proj_group = div()
            .flex()
            .items_center()
            .flex_shrink_0()
            .text_size(px(10.5))
            .text_color(c(TEXT_MUTED))
            .child(
                div()
                    .max_w(px(120.))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .child(format!("Proj: {}", self.project.name())),
            )
            .child(
                div()
                    .w(px(7.))
                    .text_color(c(0xfbbf24))
                    .child(if self.has_unsaved_changes { "*" } else { "" }),
            );

        let mcp_group = div()
            .flex()
            .items_center()
            .gap(px(3.))
            .flex_shrink_0()
            .text_size(px(10.5))
            .text_color(c(TEXT_MUTED))
            .child("MCP")
            .child(
                div()
                    .w(px(24.))
                    .whitespace_nowrap()
                    .child(mcp_status),
            )
            .child(
                div()
                    .w(px(48.))
                    .flex()
                    .justify_end()
                    .whitespace_nowrap()
                    .child(format!("({} ops)", self.agent_ops_count)),
            );

        let storage_group = div()
            .min_w(px(30.))
            .flex_shrink_0()
            .whitespace_nowrap()
            .text_size(px(10.5))
            .text_color(c(TEXT_MUTED))
            .child(self.storage_label.clone());

        let backend_group = div()
            .w(px(62.))
            .flex()
            .justify_end()
            .flex_shrink_0()
            .whitespace_nowrap()
            .text_size(px(10.5))
            .text_color(c(TEXT_MUTED))
            .child(self.engine.backend_name().to_string());

        let mut right_bar = div()
            .flex()
            .items_center()
            .gap(px(7.))
            .flex_shrink_0();
        if let Some(pill) = cursor_pill {
            right_bar = right_bar.child(pill);
        }
        if let Some(pill) = compute_pill {
            right_bar = right_bar.child(pill);
        }
        right_bar = right_bar
            .child(proj_group)
            .child(sep())
            .child(mcp_group)
            .child(sep())
            .child(gpu_group)
            .child(sep())
            .child(storage_group)
            .child(sep())
            .child(backend_group);

        let msg_lc = self.status_msg.to_ascii_lowercase();
        let status_col = if msg_lc.contains("fail")
            || msg_lc.contains("error")
            || msg_lc.contains("cannot")
            || msg_lc.contains("not found")
        {
            c(0xf87171)
        } else if msg_lc.contains("warn") || msg_lc.contains("cleared") {
            c(0xfbbf24)
        } else {
            c(TEXT_SECONDARY)
        };

        let mut left_status = div()
            .flex_1()
            .min_w_0()
            .flex()
            .items_center()
            .gap(px(8.))
            .overflow_hidden();
        if let Some((job, extra_pending)) = self.job_manager.footer_summary() {
            let secs = job.elapsed_secs();
            let jid = job.id;
            let track_w = 108.0f32;
            let rate_txt = job.rate_label.clone().unwrap_or_default();
            let stage_display = if job.stage.is_empty() || job.stage == job.label {
                job.label.clone()
            } else {
                format!("{} — {}", job.label, job.stage)
            };
            let (pct_txt, bar_fill) = if let Some(frac) = job.fraction() {
                let pct = job.percent_u32().unwrap_or(0);
                let fill_w = if frac <= 0.0 {
                    0.0
                } else {
                    (track_w * frac).max(3.0)
                };
                (
                    format!("{pct}%"),
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left_0()
                        .w(px(fill_w))
                        .rounded(px(3.))
                        .bg(c(0x38bdf8)),
                )
            } else {
                let pill_w = 34.0f32;
                let max_x = track_w - pill_w;
                let phase = (secs * 0.9) % 2.0;
                let t = if phase <= 1.0 { phase } else { 2.0 - phase };
                (
                    "…".into(),
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(px(t * max_x))
                        .w(px(pill_w))
                        .rounded(px(3.))
                        .bg(c(ACCENT_BLUE)),
                )
            };
            let mut pill = div()
                .id("status-job-pill")
                .flex()
                .items_center()
                .gap(px(6.))
                .flex_shrink_0()
                .px(px(7.))
                .py(px(1.5))
                .rounded(px(4.))
                .bg(rgba(0x3b82f628))
                .border_1()
                .border_color(c(ACCENT_BLUE))
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.jobs_popover_open = !this.jobs_popover_open;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .w(px(6.))
                        .h(px(6.))
                        .rounded(px(3.))
                        .bg(c(ACCENT_BLUE))
                        .flex_shrink_0(),
                )
                .child(
                    div()
                        .w(px(185.))
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(0x93c5fd))
                        .child(stage_display),
                )
                .child(
                    div()
                        .relative()
                        .w(px(track_w))
                        .h(px(7.))
                        .rounded(px(3.5))
                        .bg(rgba(0x0f172ab8))
                        .border_1()
                        .border_color(rgba(0x60a5fa55))
                        .overflow_hidden()
                        .flex_shrink_0()
                        .child(bar_fill),
                )
                .child(
                    div()
                        .w(px(32.))
                        .flex()
                        .justify_end()
                        .flex_shrink_0()
                        .whitespace_nowrap()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(0x93c5fd))
                        .child(pct_txt),
                )
                .child(
                    div()
                        .w(px(76.))
                        .flex()
                        .justify_end()
                        .flex_shrink_0()
                        .whitespace_nowrap()
                        .text_size(px(10.))
                        .text_color(c(0x93c5fd))
                        .child(rate_txt),
                )
                .child(
                    div()
                        .w(px(44.))
                        .flex()
                        .justify_end()
                        .flex_shrink_0()
                        .whitespace_nowrap()
                        .text_size(px(10.))
                        .text_color(c(0x93c5fd))
                        .child(format!("{secs:.1}s")),
                );
            if extra_pending > 0 {
                pill = pill.child(
                    div()
                        .w(px(24.))
                        .flex()
                        .justify_center()
                        .flex_shrink_0()
                        .px(px(4.))
                        .py(px(0.5))
                        .rounded(px(3.))
                        .bg(rgba(0xf59e0b38))
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(c(0xfbbf24))
                        .child(format!("+{extra_pending}")),
                );
            }
            pill = pill.child(
                div()
                    .id("status-cancel-jm-job-btn")
                    .flex_shrink_0()
                    .px(px(5.))
                    .py(px(0.5))
                    .rounded(px(3.))
                    .bg(c(0x7f1d1d))
                    .hover(|s| s.bg(c(0x991b1b)))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xffffff))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.job_manager.cancel(jid);
                            cx.notify();
                        }),
                    )
                    .child("Cancel"),
            );
            left_status = left_status.child(pill);
        } else if let Some(job) = &self.active_job {
            let secs = job.started_at.elapsed().as_secs_f32();
            let pct = job.progress_pct.load(std::sync::atomic::Ordering::Relaxed);
            let track_w = 108.0f32;
            let (pct_txt, bar_fill) = if pct <= 100 {
                let fill_w = if pct == 0 {
                    0.0
                } else {
                    (track_w * (pct as f32 / 100.0)).max(3.0)
                };
                (
                    format!("{pct}%"),
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left_0()
                        .w(px(fill_w))
                        .rounded(px(3.))
                        .bg(c(0x38bdf8)),
                )
            } else {
                // Smooth back-and-forth indeterminate indicator when total work is unknown.
                let pill_w = 34.0f32;
                let max_x = track_w - pill_w;
                let phase = (secs * 0.9) % 2.0;
                let t = if phase <= 1.0 { phase } else { 2.0 - phase };
                (
                    "…".into(),
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(px(t * max_x))
                        .w(px(pill_w))
                        .rounded(px(3.))
                        .bg(c(ACCENT_BLUE)),
                )
            };
            left_status = left_status.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .flex_shrink_0()
                    .px(px(7.))
                    .py(px(1.5))
                    .rounded(px(4.))
                    .bg(rgba(0x3b82f628))
                    .border_1()
                    .border_color(c(ACCENT_BLUE))
                    .child(
                        div()
                            .w(px(6.))
                            .h(px(6.))
                            .rounded(px(3.))
                            .bg(c(ACCENT_BLUE))
                            .flex_shrink_0(),
                    )
                    .child(
                        div()
                            .w(px(185.))
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0x93c5fd))
                            .child(job.label.clone()),
                    )
                    .child(
                        div()
                            .relative()
                            .w(px(track_w))
                            .h(px(7.))
                            .rounded(px(3.5))
                            .bg(rgba(0x0f172ab8))
                            .border_1()
                            .border_color(rgba(0x60a5fa55))
                            .overflow_hidden()
                            .flex_shrink_0()
                            .child(bar_fill),
                    )
                    .child(
                        div()
                            .w(px(32.))
                            .flex()
                            .justify_end()
                            .flex_shrink_0()
                            .whitespace_nowrap()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0x93c5fd))
                            .child(pct_txt),
                    )
                    .child(
                        div()
                            .w(px(44.))
                            .flex()
                            .justify_end()
                            .flex_shrink_0()
                            .whitespace_nowrap()
                            .text_size(px(10.))
                            .text_color(c(0x93c5fd))
                            .child(format!("{secs:.1}s")),
                    )
                    .child(
                        div()
                            .id("status-cancel-job-btn")
                            .flex_shrink_0()
                            .px(px(5.))
                            .py(px(0.5))
                            .rounded(px(3.))
                            .bg(c(0x7f1d1d))
                            .hover(|s| s.bg(c(0x991b1b)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.cancel_active_bg_job();
                                    cx.notify();
                                }),
                            )
                            .child("Cancel"),
                    ),
            );
        } else if !self.job_manager.snapshot().is_empty() {
            let count = self.job_manager.snapshot().len();
            left_status = left_status.child(
                div()
                    .id("status-jobs-history-btn")
                    .flex_shrink_0()
                    .px(px(6.))
                    .py(px(1.))
                    .rounded(px(3.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_SECONDARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.jobs_popover_open = !this.jobs_popover_open;
                            cx.notify();
                        }),
                    )
                    .child(format!("Jobs ({count})")),
            );
        }
        if self.has_unsaved_changes {
            left_status = left_status.child(
                div()
                    .flex_shrink_0()
                    .px(px(5.))
                    .py(px(1.))
                    .rounded(px(3.))
                    .bg(rgba(0xf59e0b2a))
                    .border_1()
                    .border_color(c(0xf59e0b))
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(0xfbbf24))
                    .child("● Unsaved"),
            );
        }
        left_status = left_status.child(
            div()
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .whitespace_nowrap()
                .text_color(status_col)
                .child(self.status_msg.clone()),
        );

        let mut footer = div()
            .w_full()
            .h(px(26.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.))
            .text_size(px(11.))
            .text_color(c(TEXT_MUTED))
            .child(left_status)
            .child(right_bar);
        footer
            .text_style()
            .get_or_insert_with(Default::default)
            .font_features = Some(gpui::FontFeatures(std::sync::Arc::new(vec![(
            "tnum".to_string(),
            1,
        )])));
        footer.into_any_element()
    }

    /// Floating severity-styled toast banner (auto-fades after 6s, clickable to dismiss).
    pub fn render_toast_overlay(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let toast = self.toast.as_ref()?;
        if toast.created_at.elapsed().as_secs_f32() > 6.0 {
            return None;
        }
        let (accent, badge) = match toast.level {
            crate::state::ToastLevel::Success => (0x34d399, "OK"),
            crate::state::ToastLevel::Warning => (0xfbbf24, "WARN"),
            crate::state::ToastLevel::Error => (0xf87171, "ERR"),
            crate::state::ToastLevel::Info => (ACCENT_BLUE, "INFO"),
        };
        Some(
            div()
                .id("toast-overlay-banner")
                .absolute()
                .bottom(px(36.))
                .right(px(14.))
                .max_w(px(460.))
                .px(px(11.))
                .py(px(7.))
                .rounded(px(8.))
                .bg(c(0x141b26))
                .border_1()
                .border_color(c(accent))
                .flex()
                .items_center()
                .gap(px(8.))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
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
                )
                .child(
                    div()
                        .flex_1()
                        .text_size(px(11.))
                        .text_color(c(TEXT_PRIMARY))
                        .child(toast.text.clone()),
                )
                .child(
                    div()
                        .id("toast-dismiss-btn")
                        .px(px(4.))
                        .rounded(px(3.))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_MUTED))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.toast = None;
                                cx.notify();
                            }),
                        )
                        .child("×"),
                )
                .into_any_element(),
        )
    }

    /// Confirmation modal guarding destructive clears and unsaved dataset switches.
    pub fn render_confirm_modal(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let action = self.pending_confirm?;
        let (title, body, confirm_lbl) = match action {
            crate::state::PendingConfirm::LoadF3 => (
                "Unsaved Changes — Load F3 Real 3D?",
                "Switching surveys will discard unsaved horizons, faults, and picks. Save your project first (Ctrl+S) or continue.",
                "Load F3",
            ),
            crate::state::PendingConfirm::LoadSynthetic => (
                "Unsaved Changes — Reset to Synthetic Basin?",
                "Switching to the Synthetic Basin will discard unsaved interpretations. Save first (Ctrl+S) or continue.",
                "Load Synthetic",
            ),
            crate::state::PendingConfirm::OpenSegy => (
                "Unsaved Changes — Open SEG-Y?",
                "Importing a new SEG-Y cube will replace the current workspace interpretations.",
                "Open SEG-Y",
            ),
            crate::state::PendingConfirm::OpenProject => (
                "Unsaved Changes — Open Project?",
                "Loading another project file will replace your current unsaved interpretations.",
                "Open Project",
            ),
            crate::state::PendingConfirm::NewProject => (
                "Unsaved Changes — Create New Project?",
                "Creating a new blank project will close the current workspace and discard unsaved interpretations. Save first (Ctrl+S) or continue.",
                "New Project",
            ),
            crate::state::PendingConfirm::CloseProject => (
                "Unsaved Changes — Close Project?",
                "Returning to the Project Selection screen will discard unsaved interpretations. Save first (Ctrl+S) or continue.",
                "Close Project",
            ),
            crate::state::PendingConfirm::ClearHorizon(_) => (
                "Clear Active Horizon?",
                "This removes all seeds and tracked traces from the active horizon.",
                "Clear Horizon",
            ),
            crate::state::PendingConfirm::ClearFault(_) => (
                "Clear Active Fault?",
                "This removes all fault sticks and points from the active fault.",
                "Clear Fault",
            ),
            crate::state::PendingConfirm::ClearPolygon(_) => (
                "Clear Active Polygon?",
                "This removes all vertices from the selected polygon.",
                "Clear Polygon",
            ),
            crate::state::PendingConfirm::QuitApp => (
                "Unsaved Changes — Exit SeisTect?",
                "You have unsaved project changes. Save your project before exiting, or quit without saving.",
                "Quit Without Saving",
            ),
        };

        let is_quit = matches!(action, crate::state::PendingConfirm::QuitApp);
        let mut buttons = div()
            .flex()
            .justify_end()
            .gap(px(8.))
            .pt(px(4.))
            .child(
                div()
                    .id("confirm-cancel-btn")
                    .px(px(12.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(c(TEXT_PRIMARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.pending_confirm = None;
                            cx.notify();
                        }),
                    )
                    .child("Cancel"),
            );

        if is_quit {
            buttons = buttons.child(
                div()
                    .id("confirm-save-quit-btn")
                    .px(px(12.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(c(ACCENT_BLUE))
                    .hover(|s| s.bg(c(0x3b82f6)))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xffffff))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            cx.stop_propagation();
                            this.pending_confirm = None;
                            this.save_project_dialog();
                            if !this.has_unsaved_changes {
                                this.allow_close_without_prompt = true;
                                this.prepare_for_shutdown();
                                window.remove_window();
                                cx.quit();
                            } else {
                                cx.notify();
                            }
                        }),
                    )
                    .child("Save & Quit"),
            );
        }

        buttons = buttons.child(
            div()
                .id("confirm-ok-btn")
                .px(px(12.))
                .py(px(5.))
                .rounded(px(6.))
                .bg(c(0xdc2626))
                .hover(|s| s.bg(c(0xef4444)))
                .cursor_pointer()
                .text_size(px(11.5))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(rgb(0xffffff))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.execute_confirmed_action(action, window, cx);
                        if is_quit {
                            window.remove_window();
                            cx.quit();
                        } else {
                            cx.notify();
                        }
                    }),
                )
                .child(confirm_lbl),
        );

        Some(
            div()
                .id("confirm-modal-backdrop")
                .absolute()
                .inset_0()
                .bg(rgba(0x04070dcc))
                .flex()
                .items_center()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        this.pending_confirm = None;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .id("confirm-modal-card")
                        .w(px(420.))
                        .p(px(16.))
                        .rounded(px(10.))
                        .bg(c(crate::theme::BG_CARD))
                        .border_1()
                        .border_color(c(0xf59e0b))
                        .flex()
                        .flex_col()
                        .gap(px(10.))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .child(
                            div()
                                .text_size(px(13.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child(body),
                        )
                        .child(buttons),
                )
                .into_any_element(),
        )
    }
    /// Compact shared Elevation Contour controls (Toggle + Physical Interval presets + Opacity slider)
    /// used in both the Horizon Object Properties card and the Interpretation panel.
    fn render_contour_controls(&self, id_prefix: &'static str, cx: &mut Context<Self>) -> AnyElement {
        let (eff_interval, _, _) = self.effective_contour_params();
        let unit = self.volume.survey().z_domain.unit_label();
        let iv_lbl = if (eff_interval - eff_interval.round()).abs() < 0.05 {
            format!("{:.0} {unit}", eff_interval.round())
        } else {
            format!("{eff_interval:.1} {unit}")
        };
        let mut box_el = div()
            .flex()
            .flex_col()
            .gap(px(5.))
            .pt(px(4.))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Elevation Contours"),
                            )
                            .child(
                                div()
                                    .px(px(4.5))
                                    .py(px(1.))
                                    .rounded(px(4.))
                                    .bg(c(0x131b29))
                                    .text_size(px(9.))
                                    .text_color(c(ACCENT_HORIZON))
                                    .child(if self.contour_interval.is_none() {
                                        format!("Auto · {iv_lbl}")
                                    } else {
                                        iv_lbl
                                    }),
                            ),
                    )
                    .child(toggle_switch(
                        (id_prefix, 1usize),
                        self.show_horizon_contours,
                        ACCENT_HORIZON,
                        cx.listener(|this, _, _, cx| {
                            this.show_horizon_contours = !this.show_horizon_contours;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )),
            );

        if self.show_horizon_contours {
            let presets: &[(Option<f32>, &str)] = &[
                (None, "Auto"),
                (Some(5.0), "5"),
                (Some(10.0), "10"),
                (Some(20.0), "20"),
                (Some(25.0), "25"),
                (Some(50.0), "50"),
                (Some(100.0), "100"),
            ];
            let mut row = div().flex().flex_wrap().gap(px(3.));
            for (pi, &(val, lbl)) in presets.iter().enumerate() {
                let active = match (self.contour_interval, val) {
                    (None, None) => true,
                    (Some(a), Some(b)) => (a - b).abs() < 0.01,
                    _ => false,
                };
                row = row.child(
                    div()
                        .id((id_prefix, 10 + pi))
                        .px(px(6.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(if active { c(ACCENT_HORIZON) } else { c(BG_CONTROL) })
                        .hover(move |s| {
                            if active {
                                s.bg(c(ACCENT_HORIZON))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .text_size(px(9.5))
                        .font_weight(if active {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.contour_interval = val;
                                this.horizon_contours_cache.clear();
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        )
                        .child(lbl),
                );
            }
            let lbl_row = div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.))
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child("Contour Labels"),
                )
                .child(div().flex().gap(px(3.)).children(
                    crate::state::ContourLabelMode::ALL.into_iter().enumerate().map(|(mi, mode)| {
                        let active = self.contour_label_mode == mode;
                        div()
                            .id((id_prefix, 40 + mi))
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(if active { c(ACCENT_HORIZON) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if active {
                                    s.bg(c(ACCENT_HORIZON))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(9.))
                            .font_weight(if active {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.contour_label_mode = mode;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(mode.label())
                    }),
                ));
            box_el = box_el.child(row).child(lbl_row).child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_size(px(10.5))
                            .child(div().text_color(c(TEXT_SECONDARY)).child("Contour Strength"))
                            .child(
                                div()
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(format!("{:.0}%", self.contour_opacity * 100.0)),
                            ),
                    )
                    .child(sleek_slider(
                        (id_prefix, 2usize),
                        self.contour_opacity.clamp(0.0, 1.0),
                        ACCENT_HORIZON,
                        cx.listener(|this, t: &f32, _, cx| {
                            this.contour_opacity = t.clamp(0.0, 1.0);
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )),
            );
        }

        box_el.into_any_element()
    }
}

fn labeled_slider(
    label: &'static str,
    value_text: String,
    id: &'static str,
    frac: f32,
    accent: u32,
    on_change: impl Fn(&f32, &mut Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .flex()
                .justify_between()
                .text_size(px(11.5))
                .child(div().text_color(c(TEXT_SECONDARY)).child(label))
                .child(div().text_color(c(TEXT_PRIMARY)).child(value_text)),
        )
        .child(sleek_slider(id, frac, accent, on_change))
        .into_any_element()
}
