use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement, SharedString,
    Styled, div, px, rgb, rgba,
};
use seis_core::SliceAxis;

use crate::icons::{Icon, icon};
use crate::state::{DrawerTab, InteractionMode, SeisWorkstation, TreeSelection};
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
        let is_log = active_kind == Some(VizWindowKind::WellLogs);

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

        let mut root = div().flex().flex_col().gap(px(8.)).child(context_banner);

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
            let vol_count_str = format!(
                "{} vol · {} slices",
                self.volumes.len(),
                3 + self.extra_slices.len()
            );
            let mut surveys_sec = tree_section_header(
                "tree-sec-surveys",
                Icon::Cube3D,
                "SEISMIC VOLUMES & SLICES",
                &vol_count_str,
                self.tree_open_surveys,
                ACCENT_ZSLICE,
                any_seismic_sup,
                active_kind.map(|k| k.badge()),
                Some((
                    "tree-add-slice-hdr",
                    "+ Slice",
                    Box::new(cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.open_add_slice_dialog(SliceAxis::Inline, None);
                        cx.notify();
                    })),
                )),
                cx.listener(|this, _, _, cx| {
                    this.tree_open_surveys = !this.tree_open_surveys;
                    cx.notify();
                }),
            );

            if self.tree_open_surveys {
                let active_vol_id = self.volumes.active_id();
                let is_3d_tab = active_kind == Some(VizWindowKind::Scene3D);
                let any_primary_shown = active_tab.as_ref().is_some_and(|t| {
                    t.vis.show_inline || t.vis.show_crossline || t.vis.show_zslice || t.vis.show_cloud
                });
                let mut vol_list = div().flex().flex_col().gap(px(3.));
                for entry in self.volumes.entries() {
                    let vid = entry.meta.id;
                    let is_active = vid == active_vol_id;
                    let is_vol_shown = if is_3d_tab {
                        is_active && any_primary_shown
                    } else {
                        is_active
                    };
                    let role = entry.meta.role;
                    let accent = role.accent_hex();
                    let name = entry.meta.name.clone();
                    let badge = role.short_badge();
                    let toggle_ctrl: AnyElement = if is_3d_tab {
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
                                    if is_3d_tab {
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
                                    .px(px(4.))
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

                let survey_badge = format!(
                    "{} · {}×{}×{}",
                    self.storage_label,
                    s.n_il(),
                    s.n_xl(),
                    s.n_z()
                );

                let il_checked = if is_2d_sec {
                    active_tab
                        .as_ref()
                        .is_some_and(|t| t.section_axis == SliceAxis::Inline)
                } else {
                    il_sup.is_supported() && active_tab.as_ref().is_some_and(|t| t.vis.show_inline)
                };
                let xl_checked = if is_2d_sec {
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
                    let obj_kind = match sl.axis {
                        SliceAxis::Inline => TreeObjectKind::SeismicInline,
                        SliceAxis::Crossline => TreeObjectKind::SeismicCrossline,
                        SliceAxis::ZSlice => TreeObjectKind::SeismicZSlice,
                    };
                    let sup = active_kind
                        .map(|k| k.supports(obj_kind))
                        .unwrap_or(DisplaySupport::MultiToggle);
                    let is_3d = active_kind == Some(VizWindowKind::Scene3D);
                    if !is_3d && filter_compat && !sup.is_supported() {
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
                    surveys_sec = surveys_sec.child(
                        div()
                            .pl(px(14.))
                            .pr(px(4.))
                            .flex()
                            .flex_col()
                            .gap(px(2.))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Cloud Threshold")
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
                for (idx, h) in self.horizons.iter().enumerate() {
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
                        if let Some(f) = this.faults.first_mut() {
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
                for (idx, flt) in self.faults.iter().enumerate() {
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
                                    this.selected_node = TreeSelection::Fault(idx);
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
                for (p_idx, ps) in self.point_sets.iter().enumerate() {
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
                        for (i, pt) in ps.points.iter().take(6).enumerate() {
                            let il_f = pt.il_f;
                            let xl_f = pt.xl_f;
                            let z_f = pt.z_f;
                            let z_val = s.z.start + z_f * s.z.step;
                            list = list.child(
                                div()
                                    .id(("tree-pt-item", p_idx * 100 + i))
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
                    }
                }
                points_sec = points_sec.child(list);
            }
            root = root.child(points_sec);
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

        let mut wells_sec = tree_section_header(
            "tree-sec-wells",
            Icon::Well,
            "WELLS & LOGS",
            format!("{}", self.wells.len()),
            self.tree_open_wells,
            ACCENT_WELL,
            well_sup.is_supported(),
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
            for (w_idx, w) in self.wells.iter().enumerate() {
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
                                                .child("Ricker Synthetic (28Hz)"),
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
                        let sel = self.selected_node == TreeSelection::WellLog(w_idx, c_idx);
                        let curve_checked = active_tab
                            .as_ref()
                            .is_some_and(|t| t.vis.is_curve_checked(w_idx, c_idx));
                        let label = format!("{} ({})", log.name, log.unit);
                        let curve_key = log.name.to_ascii_uppercase();
                        let curve_pinned = self.is_track_pinned(&curve_key);

                        let curve_ctrl: AnyElement = if curve_sup.is_supported() {
                            checkbox(
                                ("tcb-wlog", w_idx * 100 + c_idx),
                                curve_checked,
                                ACCENT_CROSSLINE,
                                true,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    let active_idx = this.active_viz_tab;
                                    this.toggle_curve_in_log_tab(active_idx, w_idx, c_idx);
                                    cx.notify();
                                }),
                            )
                        } else {
                            unsupported_slot()
                        };

                        let right_el: AnyElement = if curve_sup.is_supported() {
                            let pin_key = curve_key.clone();
                            pin_btn(
                                ("tpin-wlog", w_idx * 100 + c_idx),
                                curve_pinned,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.toggle_pin_track(&pin_key);
                                    cx.notify();
                                }),
                            )
                        } else {
                            compat_open_badge(
                                ("open-compat-wlog", w_idx * 100 + c_idx),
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
                                .id(("tree-wlog", w_idx * 100 + c_idx))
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
                                        if this.active_viz_kind() == Some(VizWindowKind::WellLogs)
                                        {
                                            let active_idx = this.active_viz_tab;
                                            this.toggle_curve_in_log_tab(active_idx, w_idx, c_idx);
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
            wells_sec = wells_sec.child(list);
        }
        root = root.child(wells_sec);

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
                for (gi, gb) in self.geobodies.iter().enumerate() {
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
                            .bg(c(0x111722))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(5.))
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
                        && tab.kind == VizWindowKind::Section2D
                        && tab.kind.can_display(obj_kind)
                    {
                        tab.section_axis = axis;
                        tab.section_well_composite = false;
                        tab.title = format!("2D {}", axis.label());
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
                        this.nudge_slice(axis, -1);
                        cx.notify();
                    }),
                ))
                .child(step_btn(
                    ("tinc-sl", aid),
                    "+",
                    cx.listener(move |this, _, _, cx| {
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
