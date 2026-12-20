use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement, Styled, div,
    px, rgb, rgba,
};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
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

        // Center group: Ctrl+K Command Palette search trigger + Quick 2-Up / +View
        let center = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .child(
                div()
                    .id("hdr-cmd-palette")
                    .h(px(26.))
                    .w(px(290.))
                    .px(px(9.))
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
                            .gap(px(6.))
                            .child(icon(Icon::Bolt, 11.5, ACCENT_BLUE))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Actions, attributes & structure scans…"),
                            ),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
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
            ));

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
