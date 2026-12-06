use gpui::{
    AnyElement, Context, Corners, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, canvas, div, px, rgb, rgba,
};
use seis_attrib::AttributeKind;
use seis_core::ColormapPreset;
use seis_interp::TrackEvent;

use crate::icons::{Icon, icon};
use crate::state::{DrawerTab, InteractionMode, SeisWorkstation, SidebarTab};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CONTROL, BG_HEADER, BG_HOVER, BG_SIDEBAR, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{
    card, icon_action_button, sleek_slider, toggle_switch, vector_line_plot,
};

impl SeisWorkstation {
    /// Sleek 40px Zed-style top command bar with Quick New Window buttons, Project/Export, and Guide.
    pub fn render_header(&self, cx: &mut Context<Self>) -> AnyElement {
        let new_win_pill = |id: &'static str,
                            ic: Icon,
                            ic_col: u32,
                            label: &'static str,
                            on_click: Box<
                                dyn Fn(&gpui::MouseDownEvent, &mut Window, &mut gpui::App),
                            >| {
            div()
                .id(id)
                .px(px(9.))
                .py(px(4.))
                .rounded(px(5.))
                .bg(rgba(0x00000000))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .flex()
                .items_center()
                .gap(px(5.))
                .text_size(px(11.5))
                .text_color(c(TEXT_SECONDARY))
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
                .child(icon(ic, 13.0, ic_col))
                .child(label)
        };

        let view_switcher = div()
            .flex()
            .items_center()
            .gap(px(2.))
            .p(px(3.))
            .rounded(px(8.))
            .bg(c(0x0b0e14))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .child(new_win_pill(
                "hdr-new-3d",
                Icon::Cube3D,
                ACCENT_ZSLICE,
                "+ 3D Window",
                Box::new(cx.listener(|this, _, _, cx| {
                    this.add_3d_tab();
                    cx.notify();
                })),
            ))
            .child(new_win_pill(
                "hdr-new-2d",
                Icon::Section2D,
                ACCENT_INLINE,
                "+ 2D Section",
                Box::new(cx.listener(|this, _, _, cx| {
                    this.add_2d_tab(seis_core::SliceAxis::Inline);
                    cx.notify();
                })),
            ))
            .child(new_win_pill(
                "hdr-new-map",
                Icon::Map2D,
                ACCENT_HORIZON,
                "+ 2D Map",
                Box::new(cx.listener(|this, _, _, cx| {
                    this.add_map_tab();
                    cx.notify();
                })),
            ))
            .child(new_win_pill(
                "hdr-new-log",
                Icon::LogTracks,
                ACCENT_WELL,
                "+ Well Logs",
                Box::new(cx.listener(|this, _, _, cx| {
                    this.add_log_tab();
                    cx.notify();
                })),
            ));

        div()
            .w_full()
            .h(px(40.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(
                // Brand + File / Project / Export actions
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(icon(Icon::Cube3D, 16.0, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("SeisTect"),
                            ),
                    )
                    .child(div().w(px(1.)).h(px(16.)).bg(c(BORDER_SUBTLE)).mx(px(3.)))
                    .child(icon_action_button(
                        "hdr-open-sgy",
                        Icon::FolderOpen,
                        ACCENT_ZSLICE,
                        "Open",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_segy_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "hdr-save-proj",
                        Icon::Save,
                        ACCENT_WELL,
                        "Save",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.save_project_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "hdr-export-hub",
                        Icon::Export,
                        0xffffff,
                        "Export",
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.export_modal_open = !this.export_modal_open;
                            this.guide_modal_open = false;
                            cx.notify();
                        }),
                    )),
            )
            .child(view_switcher)
            .child(
                // Live MCP Co-Presence Pill + Panel visibility & Quick-Start Guide
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child({
                        let listening = self
                            .agent_bridge
                            .as_ref()
                            .is_some_and(|b| b.is_listening());
                        let dot_col = if !listening {
                            0xf43f5e
                        } else if self.agent_read_only {
                            0xf59e0b
                        } else {
                            0x34d399
                        };
                        let label = if !listening {
                            "MCP Off".to_string()
                        } else if self.agent_read_only {
                            format!("MCP RO · {}", self.agent_ops_count)
                        } else if self.agent_ops_count > 0 {
                            format!("MCP Live · {}", self.agent_ops_count)
                        } else {
                            "MCP Live".to_string()
                        };
                        div()
                            .id("hdr-mcp-live")
                            .px(px(8.))
                            .py(px(4.))
                            .rounded(px(6.))
                            .bg(if self.agent_modal_open {
                                c(BG_ACTIVE_TINT)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_modal_open = !this.agent_modal_open;
                                    this.export_modal_open = false;
                                    this.guide_modal_open = false;
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .w(px(7.))
                                    .h(px(7.))
                                    .rounded(px(4.))
                                    .bg(c(dot_col)),
                            )
                            .child(label)
                    })
                    .child(icon_action_button(
                        "hdr-toggle-sidebar",
                        Icon::Sidebar,
                        if self.sidebar_open {
                            ACCENT_ZSLICE
                        } else {
                            TEXT_SECONDARY
                        },
                        "Tree",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.sidebar_open = !this.sidebar_open;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "hdr-toggle-drawer",
                        Icon::Drawer,
                        if self.drawer_open {
                            0xffffff
                        } else {
                            TEXT_SECONDARY
                        },
                        "Trace",
                        self.drawer_open,
                        cx.listener(|this, _, _, cx| {
                            this.drawer_open = !this.drawer_open;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "hdr-guide",
                        Icon::Help,
                        ACCENT_HORIZON,
                        "Guide",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.guide_modal_open = !this.guide_modal_open;
                            this.export_modal_open = false;
                            cx.notify();
                        }),
                    )),
            )
            .into_any_element()
    }

    /// Clean, modern 304px Zed-style left control panel with 5 icon tabs.
    pub fn render_sidebar(&self, cx: &mut Context<Self>) -> AnyElement {
        let make_tab_btn = |id: &'static str,
                            tab: SidebarTab,
                            ic: Icon,
                            label: &'static str,
                            cx: &mut Context<Self>| {
            let active = self.sidebar_tab == tab;
            div()
                .id(id)
                .flex_1()
                .py(px(5.))
                .rounded(px(6.))
                .bg(if active { c(ACCENT_BLUE) } else { rgba(0x00000000) })
                .hover(move |s| {
                    if active {
                        s.bg(c(ACCENT_BLUE))
                    } else {
                        s.bg(c(BG_HOVER))
                    }
                })
                .cursor_pointer()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(2.))
                .text_size(px(10.))
                .font_weight(if active {
                    gpui::FontWeight::MEDIUM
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
                        this.sidebar_tab = tab;
                        cx.notify();
                    }),
                )
                .child(icon(ic, 13.0, if active { 0xffffff } else { TEXT_SECONDARY }))
                .child(label)
        };

        let tabs_bar = div()
            .flex()
            .gap(px(2.))
            .p(px(3.))
            .rounded(px(8.))
            .bg(c(0x0b0e14))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .child(make_tab_btn("stab-tree", SidebarTab::ObjectTree, Icon::Tree, "Tree", cx))
            .child(make_tab_btn("stab-attr", SidebarTab::Attributes, Icon::Palette, "Looks", cx))
            .child(make_tab_btn("stab-interp", SidebarTab::Interpret, Icon::Horizon, "Interp", cx))
            .child(make_tab_btn("stab-mojo", SidebarTab::Mojo, Icon::Bolt, "Mojo", cx))
            .child(make_tab_btn("stab-data", SidebarTab::Data, Icon::Database, "Data", cx));

        let body = match self.sidebar_tab {
            SidebarTab::ObjectTree => self.render_tab_object_tree(cx),
            SidebarTab::Attributes => self.render_tab_attributes(cx),
            SidebarTab::Interpret => self.render_tab_interpret(cx),
            SidebarTab::Mojo => self.render_tab_mojo(cx),
            SidebarTab::Data => self.render_tab_data(cx),
        };

        div()
            .w(px(296.))
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_r_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .p(px(10.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(tabs_bar),
            )
            .child(
                div()
                    .id("sidebar-scroll")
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
                    .child(look_tile("lk-0", "Raw Seismic", "Classic RWB", ACCENT_INLINE, 0))
                    .child(look_tile("lk-1", "Faults", "Coherence blend", ACCENT_FAULT, 1)),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(look_tile("lk-2", "Bright Spots", "Hilbert envelope", ACCENT_HORIZON, 2))
                    .child(look_tile("lk-3", "Phase", "Thin-bed view", ACCENT_ZSLICE, 3)),
            );

        // Primary attribute selector list (built-in + dynamically discovered Mojo custom kernels)
        let mut attr_card = card("BASE ATTRIBUTE");
        for (i, preset) in AttributeKind::presets().into_iter().enumerate() {
            let selected =
                std::mem::discriminant(&self.primary_attrib) == std::mem::discriminant(&preset);
            let name = preset.display_name().to_string();
            attr_card = attr_card.child(
                div()
                    .id(("pattr", i))
                    .px(px(9.))
                    .py(px(5.))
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
                    .text_size(px(12.))
                    .text_color(if selected {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.primary_attrib = preset.clone();
                            this.primary_mapper.preset = preset.default_colormap();
                            this.refresh_all_slices();
                            this.auto_clip_primary();
                            this.dirty_luts = true;
                            cx.notify();
                        }),
                    )
                    .child(name)
                    .child(if selected { "●" } else { "" }),
            );
        }

        let custom_kernels = self.engine.custom_kernels().to_vec();
        for (ki, ck) in custom_kernels.iter().enumerate() {
            let selected = matches!(
                &self.primary_attrib,
                AttributeKind::Custom { kernel_index, .. } if *kernel_index == ki
            );
            let kname = ck.name.clone();
            attr_card = attr_card.child(
                div()
                    .id(("pattr-mojo", ki))
                    .px(px(9.))
                    .py(px(5.))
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
                    .text_size(px(12.))
                    .text_color(if selected {
                        c(TEXT_PRIMARY)
                    } else {
                        c(ACCENT_HORIZON)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.activate_custom_kernel_primary(ki);
                            cx.notify();
                        }),
                    )
                    .child(kname)
                    .child(if selected { "MOJO ●" } else { "MOJO" }),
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

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(looks_card)
            .child(attr_card)
            .child(cmap_card)
            .into_any_element()
    }

    fn render_tab_interpret(&self, cx: &mut Context<Self>) -> AnyElement {
        let hor = self.horizons.get(self.active_horizon);
        let hor_vis = hor.is_some_and(|h| h.visible);
        let hor_picks = hor.map(|h| h.pick_count()).unwrap_or(0);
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
                                        this.dirty_interp = true;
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
                    .children([TrackEvent::Peak, TrackEvent::Trough].into_iter().enumerate().map(|(ei, ev)| {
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
                            .text_size(px(11.))
                            .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.tracker_cfg.event = ev;
                                    this.retrack_active_horizon();
                                    cx.notify();
                                }),
                            )
                            .child(ev.name())
                    })),
            )
            .child(labeled_slider(
                "Fault Stop Strictness",
                format!("{:.2}", self.tracker_cfg.min_correlation),
                "sl-corr",
                strict_frac,
                ACCENT_HORIZON,
                cx.listener(|this, t: &f32, _, cx| {
                    this.tracker_cfg.min_correlation = 0.30 + *t * 0.68;
                    this.retrack_active_horizon();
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
                        cx.listener(|this, _, _, cx| {
                            if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                h.clear();
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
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

        // Faults card
        let flt_vis = self.faults.first().is_some_and(|f| f.visible);
        let flt_pts = self.faults.first().map(|f| f.total_points()).unwrap_or(0);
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
                                cx.listener(|this, _, _, cx| {
                                    if let Some(f) = this.faults.first_mut() {
                                        f.visible = !f.visible;
                                        this.dirty_interp = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Fault-1"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(TEXT_MUTED))
                            .child(format!("{flt_pts} pts")),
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
                        cx.listener(|this, _, _, cx| {
                            if let Some(f) = this.faults.first_mut() {
                                f.start_new_stick();
                            }
                            this.interaction_mode = InteractionMode::PickFaultStick;
                            this.status_msg = "Click along a fault plane on any 3D/2D slice".into();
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
                        cx.listener(|this, _, _, cx| {
                            if let Some(f) = this.faults.first_mut() {
                                f.clear();
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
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
                                        this.dirty_interp = true;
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

        let flatten_shortcut_card = card("3D SEISMIC FLATTENING (RGT)")
            .child(
                div()
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child("Run Hale / Wu 2022 Mojo 3D flattening for Wheeler stratal slices & automatic RGT horizons."),
            )
            .child(icon_action_button(
                "interp-open-flattener",
                Icon::Layers,
                0xffffff,
                "Open 3D Flattener (Mojo RGT)",
                true,
                cx.listener(|this, _, _, cx| {
                    this.sidebar_tab = SidebarTab::Mojo;
                    this.mojo_sub_tab = crate::flattener_ui::MojoSubTab::Flattener;
                    cx.notify();
                }),
            ));

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(hor_card)
            .child(flatten_shortcut_card)
            .child(fault_card)
            .child(point_card)
            .child(well_card)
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
                        cx.listener(|this, _, _, cx| {
                            this.open_project_dialog();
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
                        cx.listener(|this, _, _, cx| {
                            this.open_segy_dialog();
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
                cx.listener(|this, _, _, cx| {
                    this.export_active_attribute_segy_dialog();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-load-f3",
                Icon::Cube3D,
                ACCENT_WELL,
                "Load Netherlands F3 3D (Real + 4 Wells)",
                false,
                cx.listener(|this, _, _, cx| {
                    this.load_f3_real_dataset();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-reset-syn",
                Icon::Refresh,
                TEXT_SECONDARY,
                "Switch to Synthetic Basin 3D",
                false,
                cx.listener(|this, _, _, cx| {
                    this.reset_synthetic();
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
                    this.sidebar_tab = SidebarTab::Mojo;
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

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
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

        let dtab = |id: &'static str, tab: DrawerTab, label: &'static str| {
            let active = self.drawer_tab == tab;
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
                let s = self.volume.survey();
                let (trc, spec) = self.compute_active_trace_fft();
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
                .flex_1()
                .h_full()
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
            .h(px(230.))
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

    pub fn render_status_bar(&self) -> AnyElement {
        let gpu_tag = if self.last_render_px.0 > 0 {
            format!(
                "GPU {:.1}ms · {}% ({}×{}){}",
                self.last_render_ms,
                self.last_scale_pct,
                self.last_render_px.0,
                self.last_render_px.1,
                if self.last_was_preview { " fast" } else { "" }
            )
        } else {
            "GPU ready".into()
        };

        div()
            .w_full()
            .h(px(24.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(11.))
            .text_color(c(TEXT_MUTED))
            .child(self.status_msg.clone())
            .child(format!(
                "MCP {} ({} ops)  ·  {gpu_tag}  ·  {}  ·  {}",
                if self.agent_bridge.as_ref().is_some_and(|b| b.is_listening()) {
                    if self.agent_read_only { "RO" } else { "Live" }
                } else {
                    "Off"
                },
                self.agent_ops_count,
                self.storage_label,
                self.engine.backend_name()
            ))
            .into_any_element()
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
