use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement, Styled, div,
    px, rgb, rgba,
};

use crate::flattener_ui::FlattenDisplayMode;
use crate::icons::{Icon, icon};
use crate::state::{InspectorView, RibbonTab, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CONTROL, BG_HOVER,
    BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

/// Sleek `38px` Agent-First Top Header Bar (replaces the 7-tab, 87-control, 1,921-line Petrel ribbon).
///
/// Layout:
/// - **Left:** Brand + Project Menu (`New/Open/Save/Import/Export`) + Active Survey badge
/// - **Center:** `Ctrl+K` Command Palette search trigger + quick `+ View` / `2-Up`
/// - **Right:** Quick `Display` · `Layers (Ctrl+B)` · `Props (Ctrl+I)` · Unified `Ask (RO) / Edit` Mode · `Agent Co-Pilot (Ctrl+L)`
impl SeisWorkstation {
    pub fn render_ribbon(&self, cx: &mut Context<Self>) -> AnyElement {
        let survey_badge = if !self.project_selected {
            "No Project".to_string()
        } else if !self.has_loaded_volume {
            format!("{} · Blank", self.project.name())
        } else {
            let s = self.volume.survey();
            format!(
                "{} · {}×{}×{}",
                self.project.name(),
                s.n_il(),
                s.n_xl(),
                s.n_z()
            )
        };
        let listening = self
            .agent_bridge
            .as_ref()
            .is_some_and(|b| b.is_listening());
        let mcp_dot = if !listening {
            0xf43f5e
        } else if self.agent_read_only {
            0xf59e0b
        } else {
            0x34d399
        };
        let agent_lbl = if self.agent_ops_count > 0 {
            format!("Agent · {}", self.agent_ops_count)
        } else {
            "Agent".to_string()
        };

        let chip = |id: &'static str,
                    ic: Icon,
                    ic_col: u32,
                    label: String,
                    active: bool,
                    primary: bool,
                    on_click: Box<dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App)>| {
            let bg = if primary {
                c(ACCENT_BLUE)
            } else if active {
                c(BG_ACTIVE_TINT)
            } else {
                c(BG_CONTROL)
            };
            let border = if primary || active {
                c(ACCENT_BLUE)
            } else {
                c(BORDER_SUBTLE)
            };
            let txt = if primary {
                rgb(0xffffff)
            } else if active {
                c(TEXT_PRIMARY)
            } else {
                c(TEXT_SECONDARY)
            };
            div()
                .id(id)
                .h(px(26.))
                .px(px(8.))
                .rounded(px(6.))
                .bg(bg)
                .hover(move |st| {
                    if primary {
                        st.bg(c(ACCENT_BLUE))
                    } else {
                        st.bg(c(BG_HOVER))
                    }
                })
                .border_1()
                .border_color(border)
                .cursor_pointer()
                .flex()
                .items_center()
                .gap(px(5.))
                .text_size(px(10.5))
                .font_weight(if primary || active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::MEDIUM
                })
                .text_color(txt)
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
                .child(icon(ic, 12.0, if primary { 0xffffff } else { ic_col }))
                .child(label)
        };

        // Left group: Brand + Project Menu + Survey pill
        let left = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .pr(px(2.))
                    .child(icon(Icon::Cube3D, 15.0, ACCENT_ZSLICE))
                    .child(
                        div()
                            .text_size(px(13.))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child("SeisTect"),
                    ),
            )
            .child(div().w(px(1.)).h(px(16.)).bg(c(BORDER_SUBTLE)))
            .child(chip(
                "hdr-project-menu",
                Icon::FolderOpen,
                ACCENT_BLUE,
                "Project ▾".into(),
                self.project_menu_open,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    this.project_menu_open = !this.project_menu_open;
                    this.display_menu_open = false;
                    this.auto_interp_menu_open = false;
                    this.new_window_menu_open = false;
                    this.palette_menu_open = false;
                    cx.notify();
                })),
            ))
            .child(
                div()
                    .h(px(24.))
                    .px(px(8.))
                    .rounded(px(5.))
                    .bg(rgba(0x131a26ff))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .child(survey_badge)
                    .when(self.has_unsaved_changes, |el| {
                        el.child(
                            div()
                                .w(px(6.))
                                .h(px(6.))
                                .rounded(px(3.))
                                .bg(c(0xf59e0b)),
                        )
                    }),
            );

        // Center group: Ctrl+K Command Palette search trigger + Quick 2-Up + Always-Visible Flatten Switcher
        let has_flat = self.active_flattened_entry().is_some();
        let has_rgt = self.active_rgt_entry().is_some();
        let mode = self.flatten_display_mode;
        let flatten_control: AnyElement = if has_flat || has_rgt {
            let dom_btn = |id: &'static str,
                           target: FlattenDisplayMode,
                           lbl: &'static str,
                           accent: u32,
                           dark_txt: bool| {
                let active = mode == target;
                div()
                    .id(id)
                    .h(px(22.))
                    .px(px(7.))
                    .rounded(px(4.))
                    .bg(if active { c(accent) } else { rgba(0x00000000) })
                    .hover(move |st| {
                        if active {
                            st.bg(c(accent))
                        } else {
                            st.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .flex_shrink_0()
                    .text_size(px(9.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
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
            let mut pill = div()
                .h(px(26.))
                .px(px(2.))
                .rounded(px(6.))
                .flex_shrink_0()
                .bg(c(0x111723))
                .border_1()
                .border_color(match mode {
                    FlattenDisplayMode::Flattened => c(0x34d399),
                    FlattenDisplayMode::Rgt => c(0xf59e0b),
                    FlattenDisplayMode::Original => c(BORDER_SUBTLE),
                })
                .flex()
                .items_center()
                .gap(px(2.))
                .child(dom_btn(
                    "hdr-dom-orig",
                    FlattenDisplayMode::Original,
                    "Unflattened",
                    ACCENT_BLUE,
                    false,
                ));
            if has_flat {
                pill = pill.child(dom_btn(
                    "hdr-dom-flat",
                    FlattenDisplayMode::Flattened,
                    "Flattened",
                    0x34d399,
                    true,
                ));
            }
            if has_rgt {
                pill = pill.child(dom_btn(
                    "hdr-dom-rgt",
                    FlattenDisplayMode::Rgt,
                    "RGT",
                    0xf59e0b,
                    true,
                ));
            }
            pill.into_any_element()
        } else {
            chip(
                "hdr-open-flatten",
                Icon::Layers,
                0x34d399,
                "Flatten".into(),
                self.inspector_open
                    && self.inspector_view == InspectorView::Advanced
                    && self.ribbon_tab == RibbonTab::Flattening,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    this.inspector_open = true;
                    this.inspector_view = InspectorView::Advanced;
                    this.ribbon_tab = RibbonTab::Flattening;
                    cx.notify();
                })),
            )
            .into_any_element()
        };

        // Prominent Agent-First 1-Click Whole-Volume AI Interpret split button (`✦ AI Interpret | ▾`)
        let running_interp = self
            .job_manager
            .footer_summary()
            .filter(|(rec, _)| rec.operator_id.as_str() == "seis.detect.full_survey_pipeline");
        let ai_busy = self.agent_chat.is_streaming;
        let interp_lbl = if ai_busy {
            "AI Working…".to_string()
        } else if let Some((ref rec, _)) = running_interp {
            if let Some(pct) = rec.percent_u32() {
                format!("Engine {pct}%")
            } else {
                "Engine…".to_string()
            }
        } else {
            "AI Interpret".to_string()
        };
        let auto_interp_split = div()
            .h(px(26.))
            .rounded(px(6.))
            .flex_shrink_0()
            .bg(if ai_busy {
                c(0x2e1065)
            } else if running_interp.is_some() {
                c(0x064e3b)
            } else if self.has_loaded_volume {
                c(0x1f163b)
            } else {
                c(BG_CONTROL)
            })
            .border_1()
            .border_color(if self.auto_interp_menu_open || ai_busy {
                c(0xa78bfa)
            } else if running_interp.is_some() {
                c(0x34d399)
            } else if self.has_loaded_volume {
                c(0x6d28d9)
            } else {
                c(BORDER_SUBTLE)
            })
            .flex()
            .items_center()
            .overflow_hidden()
            .child(
                div()
                    .id("hdr-auto-interp-go")
                    .h_full()
                    .px(px(8.))
                    .hover(|st| st.bg(c(0x4c1d95)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(10.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if self.has_loaded_volume {
                        c(0xe9d5ff)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            cx.stop_propagation();
                            this.launch_agent_interpret_mission(
                                crate::state::AutoInterpretPreset::WholeVolumeAll,
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    )
                    .child("✦")
                    .child(interp_lbl),
            )
            .child(div().w(px(1.)).h(px(14.)).bg(c(0x5b21b6)))
            .child(
                div()
                    .id("hdr-auto-interp-menu")
                    .h_full()
                    .px(px(6.))
                    .hover(|st| st.bg(c(0x4c1d95)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .text_size(px(9.5))
                    .text_color(if self.has_loaded_volume {
                        c(0xe9d5ff)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.auto_interp_menu_open = !this.auto_interp_menu_open;
                            this.project_menu_open = false;
                            this.display_menu_open = false;
                            this.new_window_menu_open = false;
                            this.palette_menu_open = false;
                            cx.notify();
                        }),
                    )
                    .child("▾"),
            );

        let center = div()
            .flex()
            .items_center()
            .gap(px(5.))
            .child(auto_interp_split)
            .child(
                div()
                    .id("hdr-cmd-palette")
                    .h(px(26.))
                    .w(px(210.))
                    .min_w(px(130.))
                    .px(px(8.))
                    .rounded(px(6.))
                    .bg(c(0x111723))
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(if self.cmd_palette_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_STRONG)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .overflow_hidden()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_command_palette();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .overflow_hidden()
                            .child(icon(Icon::Bolt, 11.5, ACCENT_BLUE))
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Search actions…"),
                            ),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .flex_shrink_0()
                            .bg(c(BG_CONTROL))
                            .text_size(px(9.))
                            .text_color(c(TEXT_SECONDARY))
                            .child("Ctrl+K"),
                    ),
            )
            .child(chip(
                "hdr-2up",
                Icon::GridBox,
                ACCENT_ZSLICE,
                "2-Up".into(),
                self.tile_split_mode,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    if this.viz_tabs.len() < 2 {
                        this.add_2d_tab(seis_core::SliceAxis::Inline);
                    }
                    this.tile_split_mode = !this.tile_split_mode;
                    if this.tile_split_mode {
                        let (l, r) = this.resolved_split_slots();
                        this.split_left_tab = Some(l);
                        this.split_right_tab = Some(r);
                    }
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(flatten_control);

        // Right group: Display · Layers · Props · Single RO/Edit Mode · Agent Co-Pilot
        let right = div()
            .flex()
            .items_center()
            .gap(px(5.))
            .child(chip(
                "hdr-display",
                Icon::Palette,
                ACCENT_HORIZON,
                "Display ▾".into(),
                self.display_menu_open,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    this.display_menu_open = !this.display_menu_open;
                    this.project_menu_open = false;
                    this.auto_interp_menu_open = false;
                    cx.notify();
                })),
            ))
            .child(chip(
                "hdr-layers",
                Icon::Tree,
                ACCENT_ZSLICE,
                "Layers".into(),
                self.sidebar_open,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.sidebar_open = !this.sidebar_open;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(chip(
                "hdr-props",
                Icon::Sliders,
                ACCENT_BLUE,
                "Props".into(),
                self.inspector_open,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.inspector_open = !this.inspector_open;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            ))
            .child(
                // Single unified source of truth for Ask (Read-Only) vs Edit mode!
                div()
                    .id("hdr-mode-toggle")
                    .h(px(26.))
                    .px(px(8.))
                    .rounded(px(6.))
                    .bg(if self.agent_read_only {
                        c(0x2a2110)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(if self.agent_read_only {
                        c(0xf59e0b)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .text_size(px(10.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if self.agent_read_only {
                        c(0xfcd34d)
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
                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(c(mcp_dot)))
                    .child(if self.agent_read_only {
                        "Ask (RO)"
                    } else {
                        "Edit"
                    }),
            )
            .child(
                div()
                    .id("hdr-agent-toggle")
                    .h(px(26.))
                    .px(px(9.))
                    .rounded(px(6.))
                    .bg(if self.agent_chat.open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(move |st| {
                        if self.agent_chat.open {
                            st.bg(c(ACCENT_BLUE))
                        } else {
                            st.bg(c(BG_HOVER))
                        }
                    })
                    .border_1()
                    .border_color(if self.agent_chat.open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .text_size(px(10.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if self.agent_chat.open {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            this.toggle_agent_chat(window, cx);
                        }),
                    )
                    .child(icon(
                        Icon::Bolt,
                        12.0,
                        if self.agent_chat.open {
                            0xffffff
                        } else {
                            ACCENT_BLUE
                        },
                    ))
                    .child(agent_lbl),
            );

        div()
            .w_full()
            .h(px(38.))
            .px(px(10.))
            .bg(c(0x0b0e14))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(left)
            .child(center)
            .child(right)
            .into_any_element()
    }
}

trait WhenExt: Sized {
    fn when(self, cond: bool, f: impl FnOnce(Self) -> Self) -> Self {
        if cond { f(self) } else { self }
    }
}

impl<T> WhenExt for T {}
