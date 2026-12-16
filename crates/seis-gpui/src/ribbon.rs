use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_core::SliceAxis;
use seis_interp::TrackEvent;

use crate::attribute_dialog::AttributeDialogOp;
use crate::flattener_ui::{FlattenBackend, FlattenDisplayMode, FlattenMethod};
use crate::icons::{Icon, icon};
use crate::state::{InteractionMode, RibbonTab, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::Map2DMode;

type ClickHandler = Box<dyn Fn(&gpui::MouseDownEvent, &mut Window, &mut gpui::App)>;

/// Disabled-aware ribbon button (visually muted + non-interactive when `enabled == false`).
#[allow(clippy::too_many_arguments)]
fn ribbon_btn_enabled(
    id: &'static str,
    ic: Icon,
    ic_col: u32,
    label: impl Into<String>,
    active: bool,
    primary: bool,
    enabled: bool,
    on_click: ClickHandler,
) -> AnyElement {
    if !enabled {
        return div()
            .id(id)
            .h(px(40.))
            .min_w(px(52.))
            .px(px(8.))
            .rounded(px(6.))
            .opacity(0.42)
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(2.5))
            .child(icon(ic, 14.0, TEXT_MUTED))
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child(label.into()),
            )
            .into_any_element();
    }
    ribbon_btn(id, ic, ic_col, label, active, primary, on_click)
}

/// Single vertical ribbon tool button (crisp icon above compact label).
fn ribbon_btn(
    id: &'static str,
    ic: Icon,
    ic_col: u32,
    label: impl Into<String>,
    active: bool,
    primary: bool,
    on_click: ClickHandler,
) -> AnyElement {
    let bg_col = if primary {
        c(ACCENT_BLUE)
    } else if active {
        c(BG_ACTIVE_TINT)
    } else {
        rgba(0x00000000)
    };
    let txt_col = if primary {
        rgb(0xffffff)
    } else if active {
        c(TEXT_PRIMARY)
    } else {
        c(TEXT_SECONDARY)
    };
    let icon_draw_col = if primary { 0xffffff } else { ic_col };

    div()
        .id(id)
        .h(px(40.))
        .min_w(px(52.))
        .px(px(8.))
        .rounded(px(6.))
        .bg(bg_col)
        .hover(move |s| {
            if primary {
                s.bg(c(ACCENT_BLUE))
            } else {
                s.bg(c(BG_HOVER))
            }
        })
        .border_1()
        .border_color(if primary {
            c(ACCENT_BLUE)
        } else if active {
            c(ic_col)
        } else {
            rgba(0x00000000)
        })
        .cursor_pointer()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(px(2.5))
        .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
        .child(icon(icon_draw_col_fix(ic), 14.0, icon_draw_col))
        .child(
            div()
                .text_size(px(9.5))
                .font_weight(if primary || active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(txt_col)
                .child(label.into()),
        )
        .into_any_element()
}

#[inline]
fn icon_draw_col_fix(ic: Icon) -> Icon {
    ic
}

/// Compact pill button used inside 2-row stacked ribbon sub-controls (e.g., Peak/Trough or Hale/Wu).
fn ribbon_chip(
    id: &'static str,
    label: &'static str,
    active: bool,
    accent: u32,
    on_click: ClickHandler,
) -> AnyElement {
    div()
        .id(id)
        .h(px(19.))
        .px(px(7.))
        .rounded(px(4.))
        .bg(if active { c(accent) } else { c(BG_CONTROL) })
        .hover(move |s| {
            if active {
                s.bg(c(accent))
            } else {
                s.bg(c(BG_HOVER))
            }
        })
        .cursor_pointer()
        .flex()
        .items_center()
        .text_size(px(9.5))
        .font_weight(if active {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(if active {
            rgb(0x0b0e14)
        } else {
            c(TEXT_SECONDARY)
        })
        .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
        .child(label)
        .into_any_element()
}

/// Labeled Ribbon Group (controls on top, subtle micro category label underneath, right divider).
fn ribbon_group(title: &'static str, controls: Vec<AnyElement>, show_divider: bool) -> AnyElement {
    let mut row = div().flex().items_center().gap(px(3.));
    for el in controls {
        row = row.child(el);
    }

    let grp = div()
        .h(px(56.))
        .px(px(8.))
        .flex()
        .flex_col()
        .justify_between()
        .items_center()
        .child(row)
        .child(
            div()
                .text_size(px(8.5))
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(c(TEXT_MUTED))
                .child(title),
        );

    if show_divider {
        div()
            .flex()
            .items_center()
            .child(grp)
            .child(div().w(px(1.)).h(px(44.)).bg(c(BORDER_SUBTLE)))
            .into_any_element()
    } else {
        grp.into_any_element()
    }
}

impl SeisWorkstation {
    /// 2-row Top Module Ribbon:
    /// - Row 1: Brand + Module Tabs (`Home` | `Seismic Interpretation` | `Attributes` |
    ///   `Flattening & RGT` | `Wells & Logs` | `Mojo & Kernels` | `Agent & Discovery`) + Live MCP & Inspector toggles.
    /// - Row 2 (collapsible): Contextual Ribbon Groups for the active module.
    pub fn render_ribbon(&self, cx: &mut Context<Self>) -> AnyElement {
        let tabs: [(RibbonTab, &'static str); 7] = [
            (RibbonTab::Home, "rb-tab-home"),
            (RibbonTab::SeismicInterp, "rb-tab-interp"),
            (RibbonTab::Attributes, "rb-tab-attrib"),
            (RibbonTab::Flattening, "rb-tab-flatten"),
            (RibbonTab::WellsLogs, "rb-tab-wells"),
            (RibbonTab::MojoKernels, "rb-tab-mojo"),
            (RibbonTab::AgentDiscovery, "rb-tab-agent"),
        ];

        let mut tab_strip = div().flex().items_center().gap(px(2.));
        for (tab, id) in tabs {
            let active = self.ribbon_tab == tab;
            tab_strip = tab_strip.child(
                div()
                    .id(id)
                    .h(px(32.))
                    .px(px(11.))
                    .rounded_t(px(6.))
                    .bg(if active && !self.ribbon_collapsed {
                        c(0x111723)
                    } else {
                        rgba(0x00000000)
                    })
                    .hover(move |s| {
                        if active && !self.ribbon_collapsed {
                            s.bg(c(0x111723))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .border_b_2()
                    .border_color(if active {
                        c(ACCENT_BLUE)
                    } else {
                        rgba(0x00000000)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .text_size(px(11.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            if this.ribbon_tab == tab && this.ribbon_collapsed {
                                this.ribbon_collapsed = false;
                            } else {
                                this.ribbon_tab = tab;
                                this.ribbon_collapsed = false;
                            }
                            cx.notify();
                        }),
                    )
                    .child(tab.label()),
            );
        }

        // Right-side global status & workspace controls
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
        let mcp_lbl = if !listening {
            "MCP Off".to_string()
        } else if self.agent_read_only {
            format!("MCP RO · {}", self.agent_ops_count)
        } else if self.agent_ops_count > 0 {
            format!("MCP Live · {}", self.agent_ops_count)
        } else {
            "MCP Live".to_string()
        };

        let row1 = div()
            .w_full()
            .h(px(34.))
            .px(px(10.))
            .bg(c(0x0b0e14))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .pr(px(4.))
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
                    .child(tab_strip),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(
                        div()
                            .id("rb-mcp-pill")
                            .h(px(24.))
                            .px(px(8.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.ribbon_tab = RibbonTab::AgentDiscovery;
                                    this.ribbon_collapsed = false;
                                    this.inspector_open = true;
                                    cx.notify();
                                }),
                            )
                            .child(div().w(px(6.5)).h(px(6.5)).rounded(px(4.)).bg(c(dot_col)))
                            .child(mcp_lbl),
                    )
                    .child(
                        div()
                            .id("rb-agent-chat-toggle")
                            .h(px(24.))
                            .px(px(8.))
                            .rounded(px(5.))
                            .bg(if self.agent_chat.open {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(move |s| {
                                if self.agent_chat.open {
                                    s.bg(c(ACCENT_BLUE))
                                } else {
                                    s.bg(c(BG_HOVER))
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
                            .gap(px(4.))
                            .text_size(px(10.))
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
                                11.0,
                                if self.agent_chat.open {
                                    0xffffff
                                } else {
                                    ACCENT_ZSLICE
                                },
                            ))
                            .child("Agent Chat"),
                    )
                    .child(
                        div()
                            .id("rb-inspector-toggle")
                            .h(px(24.))
                            .px(px(8.))
                            .rounded(px(5.))
                            .bg(if self.inspector_open {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(move |s| {
                                if self.inspector_open {
                                    s.bg(c(ACCENT_BLUE))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .text_size(px(10.))
                            .text_color(if self.inspector_open {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.inspector_open = !this.inspector_open;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(icon(
                                Icon::Sliders,
                                11.5,
                                if self.inspector_open {
                                    0xffffff
                                } else {
                                    TEXT_SECONDARY
                                },
                            ))
                            .child("Process"),
                    )
                    .child(
                        div()
                            .id("rb-collapse-btn")
                            .w(px(24.))
                            .h(px(24.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.ribbon_collapsed = !this.ribbon_collapsed;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(if self.ribbon_collapsed { "▾" } else { "▴" }),
                    )
                    .child(
                        div()
                            .id("rb-guide-btn")
                            .w(px(24.))
                            .h(px(24.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.guide_modal_open = !this.guide_modal_open;
                                    this.export_modal_open = false;
                                    cx.notify();
                                }),
                            )
                            .child(icon(Icon::Help, 12.0, ACCENT_HORIZON)),
                    ),
            );

        let mut container = div().w_full().flex().flex_col().child(row1);
        if !self.ribbon_collapsed {
            let strip_body = match self.ribbon_tab {
                RibbonTab::Home => self.render_ribbon_home(cx),
                RibbonTab::SeismicInterp => self.render_ribbon_interp(cx),
                RibbonTab::Attributes => self.render_ribbon_attributes(cx),
                RibbonTab::Flattening => self.render_ribbon_flattening(cx),
                RibbonTab::WellsLogs => self.render_ribbon_wells(cx),
                RibbonTab::MojoKernels => self.render_ribbon_mojo(cx),
                RibbonTab::AgentDiscovery => self.render_ribbon_agent(cx),
            };
            container = container.child(
                div()
                    .id("ribbon-strip-scroll")
                    .w_full()
                    .h(px(62.))
                    .px(px(6.))
                    .bg(c(BG_HEADER))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .overflow_x_scroll()
                    .child(strip_body),
            );
        }
        container.into_any_element()
    }

    fn render_ribbon_home(&self, cx: &mut Context<Self>) -> AnyElement {
        let project_grp = ribbon_group(
            "PROJECT & DATA",
            vec![
                ribbon_btn(
                    "rh-new-proj",
                    Icon::Plus,
                    0x34d399,
                    "New Proj",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.new_project_dialog();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-open-proj",
                    Icon::FolderOpen,
                    ACCENT_HORIZON,
                    "Open Proj",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.request_confirm_or_run(crate::state::PendingConfirm::OpenProject);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-save",
                    Icon::Save,
                    ACCENT_WELL,
                    if self.has_unsaved_changes {
                        "Save *"
                    } else {
                        "Save"
                    },
                    self.has_unsaved_changes,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.save_project_dialog();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-save-as",
                    Icon::Save,
                    TEXT_SECONDARY,
                    "Save As...",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.save_project_as_dialog();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-open-sgy",
                    Icon::FolderOpen,
                    ACCENT_ZSLICE,
                    "Open SEG-Y",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.request_confirm_or_run(crate::state::PendingConfirm::OpenSegy);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-open-sbrk",
                    Icon::Database,
                    ACCENT_CROSSLINE,
                    "Open .sbrk",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_bricked_dialog();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-load-f3",
                    Icon::Database,
                    ACCENT_WELL,
                    "F3 Real 3D",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.request_confirm_or_run(crate::state::PendingConfirm::LoadF3);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-syn",
                    Icon::Refresh,
                    TEXT_SECONDARY,
                    "Synthetic",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.request_confirm_or_run(crate::state::PendingConfirm::LoadSynthetic);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-add-slice",
                    Icon::Layers,
                    ACCENT_INLINE,
                    "Add Slice...",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_add_slice_dialog(SliceAxis::Inline, None);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-palette",
                    Icon::Palette,
                    ACCENT_ZSLICE,
                    "Palette...",
                    self.palette_menu_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.palette_menu_open = !this.palette_menu_open;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-export",
                    Icon::Export,
                    0xffffff,
                    "Export",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.export_modal_open = !this.export_modal_open;
                        this.guide_modal_open = false;
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let windows_grp = ribbon_group(
            "VISUALIZATION WINDOWS",
            vec![
                ribbon_btn(
                    "rh-win-3d",
                    Icon::Cube3D,
                    ACCENT_ZSLICE,
                    "3D Scene",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_3d_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-win-2d",
                    Icon::Section2D,
                    ACCENT_INLINE,
                    "2D Section",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_2d_tab(SliceAxis::Inline);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-win-map",
                    Icon::Map2D,
                    ACCENT_HORIZON,
                    "2D Map",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_map_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-win-log",
                    Icon::LogTracks,
                    ACCENT_WELL,
                    "Well Logs",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_log_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-win-wh",
                    Icon::Layers,
                    0x34d399,
                    "Wheeler",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_wheeler_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-win-xp",
                    Icon::Gauge,
                    0xf472b6,
                    "Crossplot",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_crossplot_tab();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let layout_grp = ribbon_group(
            "WORKSPACE PANES",
            vec![
                ribbon_btn(
                    "rh-tree",
                    Icon::Tree,
                    ACCENT_ZSLICE,
                    "Input Tree",
                    self.sidebar_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.sidebar_open = !this.sidebar_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-drawer",
                    Icon::Drawer,
                    ACCENT_INLINE,
                    "Trace FFT",
                    self.drawer_open && self.drawer_tab == crate::state::DrawerTab::TraceFft,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        if this.drawer_open && this.drawer_tab == crate::state::DrawerTab::TraceFft {
                            this.drawer_open = false;
                        } else {
                            this.drawer_tab = crate::state::DrawerTab::TraceFft;
                            this.drawer_open = true;
                        }
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rh-survey-info",
                    Icon::Sliders,
                    TEXT_SECONDARY,
                    "Survey Info",
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(project_grp)
            .child(windows_grp)
            .child(layout_grp)
            .into_any_element()
    }

    fn render_ribbon_interp(&self, cx: &mut Context<Self>) -> AnyElement {
        let mode = self.interaction_mode;
        let picking_grp = ribbon_group(
            "INTERACTION MODE",
            vec![
                ribbon_btn(
                    "ri-nav",
                    Icon::MoveSlice,
                    ACCENT_ZSLICE,
                    "Pick & Drag",
                    mode == InteractionMode::Navigate,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.interaction_mode = InteractionMode::Navigate;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-slide",
                    Icon::Orbit,
                    ACCENT_INLINE,
                    "Orbit Only",
                    mode == InteractionMode::SlideSlice,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.interaction_mode = InteractionMode::SlideSlice;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-hor",
                    Icon::Horizon,
                    ACCENT_HORIZON,
                    "Pick Horizon",
                    mode == InteractionMode::PickHorizonSeed,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.interaction_mode = InteractionMode::PickHorizonSeed;
                        this.status_msg = "Click on any 3D/2D slice to drop a Horizon MPE seed".into();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-flt",
                    Icon::Fault,
                    ACCENT_FAULT,
                    "Fault Stick",
                    mode == InteractionMode::PickFaultStick,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                        if let Some(f) = this.faults.get_mut(fi) {
                            f.start_new_stick();
                        }
                        this.interaction_mode = InteractionMode::PickFaultStick;
                        this.status_msg = "Click along a fault plane on any 3D/2D slice (Alt+Drag to orbit)".into();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-pt",
                    Icon::TargetPin,
                    0x2dd4bf,
                    "Pick Point",
                    mode == InteractionMode::PickPoint,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.interaction_mode = InteractionMode::PickPoint;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-poly",
                    Icon::Polygon,
                    0x38bdf8,
                    "Polygon",
                    mode == InteractionMode::PickPolygon,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        if this.polygons.is_empty() {
                            this.add_new_polygon("General");
                        }
                        this.interaction_mode = InteractionMode::PickPolygon;
                        this.status_msg = "Click slices or 2D Map to add polygon vertices (Enter/Dbl-Click to finish)".into();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-grid-sel",
                    Icon::GridBox,
                    0x38bdf8,
                    "Select Grid",
                    mode == InteractionMode::SelectInterpGrid,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.interaction_mode = InteractionMode::SelectInterpGrid;
                        this.show_interp_grid_box = true;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                        this.status_msg = "Drag a rectangle in a 2D Map/Section or adjust bounds in Inspector".into();
                        cx.notify();
                    })),
                ),
                ribbon_btn_enabled(
                    "ri-undo",
                    Icon::Undo,
                    ACCENT_HORIZON,
                    "Undo",
                    false,
                    false,
                    !self.pick_undo_stack.is_empty(),
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.undo_last_pick();
                        cx.notify();
                    })),
                ),
                ribbon_btn_enabled(
                    "ri-redo",
                    Icon::Refresh,
                    ACCENT_ZSLICE,
                    "Redo",
                    false,
                    false,
                    !self.pick_redo_stack.is_empty(),
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.redo_last_pick();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let cur_ev = self.tracker_cfg.event;
        let event_stack = div()
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(
                div()
                    .flex()
                    .gap(px(3.))
                    .child(ribbon_chip(
                        "ri-ev-pk",
                        "Peak +",
                        cur_ev == TrackEvent::Peak,
                        ACCENT_HORIZON,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.tracker_cfg.event = TrackEvent::Peak;
                            this.retrack_active_horizon();
                            cx.notify();
                        })),
                    ))
                    .child(ribbon_chip(
                        "ri-ev-tr",
                        "Trough -",
                        cur_ev == TrackEvent::Trough,
                        ACCENT_HORIZON,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.tracker_cfg.event = TrackEvent::Trough;
                            this.retrack_active_horizon();
                            cx.notify();
                        })),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(3.))
                    .child(ribbon_chip(
                        "ri-ev-zpn",
                        "Zero +-",
                        cur_ev == TrackEvent::ZeroCrossingPosNeg,
                        ACCENT_HORIZON,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.tracker_cfg.event = TrackEvent::ZeroCrossingPosNeg;
                            this.retrack_active_horizon();
                            cx.notify();
                        })),
                    ))
                    .child(ribbon_chip(
                        "ri-ev-znp",
                        "Zero -+",
                        cur_ev == TrackEvent::ZeroCrossingNegPos,
                        ACCENT_HORIZON,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.tracker_cfg.event = TrackEvent::ZeroCrossingNegPos;
                            this.retrack_active_horizon();
                            cx.notify();
                        })),
                    )),
            )
            .into_any_element();

        let mpe_grp = ribbon_group(
            "HORIZON MPE TRACKER",
            vec![
                event_stack,
                ribbon_btn(
                    "ri-dip-mpe",
                    Icon::Layers,
                    0xa78bfa,
                    "Dip-Guided",
                    self.dip_guided_tracking,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.dip_guided_tracking = !this.dip_guided_tracking;
                        this.retrack_active_horizon();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-exp-hor",
                    Icon::Export,
                    ACCENT_HORIZON,
                    "Export Hor",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.export_active_horizon_dialog();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let grid_poly_grp = ribbon_group(
            "GRID & POLYGONS",
            vec![
                ribbon_btn(
                    "ri-new-poly",
                    Icon::Plus,
                    0x38bdf8,
                    "+ Polygon",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_new_polygon("General");
                        this.interaction_mode = InteractionMode::PickPolygon;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-grid-box",
                    Icon::GridBox,
                    0x38bdf8,
                    "Grid Box",
                    self.show_interp_grid_box,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.show_interp_grid_box = !this.show_interp_grid_box;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-grid-track",
                    Icon::Horizon,
                    ACCENT_HORIZON,
                    "Track Grid",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_grid_interpretation(seis_interp::GridInterpMode::Track);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-grid-interp",
                    Icon::Layers,
                    0x34d399,
                    "Interp Grid",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_grid_interpretation(seis_interp::GridInterpMode::Interpolate);
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let qc_grp = ribbon_group(
            "GEOBODIES & ORACLES QC",
            vec![
                ribbon_btn(
                    "ri-scan-gb",
                    Icon::Cloud3D,
                    ACCENT_HORIZON,
                    format!("Geobodies ({})", self.geobodies.len()),
                    false,
                    false,
                    Box::new(cx.listener(|this, _, window, cx| {
                        this.extract_bright_spot_geobodies_async(window, cx);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-oracles",
                    Icon::Gauge,
                    0x34d399,
                    "Verify Oracles",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_all_geoscientific_oracles();
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ri-params",
                    Icon::Sliders,
                    TEXT_SECONDARY,
                    "Parameters",
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(picking_grp)
            .child(mpe_grp)
            .child(grid_poly_grp)
            .child(qc_grp)
            .into_any_element()
    }

    fn render_ribbon_attributes(&self, cx: &mut Context<Self>) -> AnyElement {
        let looks_grp = ribbon_group(
            "QUICK LOOKS",
            vec![
                ribbon_btn(
                    "ra-look-0",
                    Icon::Section2D,
                    ACCENT_INLINE,
                    "Seismic",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.apply_quick_look(0);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-look-1",
                    Icon::Fault,
                    ACCENT_FAULT,
                    "Fault Edges",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.apply_quick_look(1);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-look-2",
                    Icon::Bolt,
                    ACCENT_HORIZON,
                    "Gas / Amp",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.apply_quick_look(2);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-look-phase",
                    Icon::Drawer,
                    ACCENT_ZSLICE,
                    "Phase",
                    matches!(
                        self.primary_attrib,
                        seis_attrib::AttributeKind::InstantaneousPhase
                    ),
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.apply_quick_look(3);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-look-3",
                    Icon::Cloud3D,
                    ACCENT_CLOUD,
                    "3D Cloud",
                    self.vol_render.enabled,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.vol_render.enabled = !this.vol_render.enabled;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        this.status_msg = if this.vol_render.enabled {
                            "3D Volume Cloud enabled".into()
                        } else {
                            "3D Volume Cloud hidden".into()
                        };
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let derived_grp = ribbon_group(
            "COMPUTE ATTRIBUTE VOLUMES",
            vec![
                ribbon_btn(
                    "ra-compute-attr",
                    Icon::Sliders,
                    ACCENT_BLUE,
                    "Compute Attr...",
                    self.attr_dialog.open,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_attribute_dialog(AttributeDialogOp::Gsd);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-dip",
                    Icon::Layers,
                    0xa78bfa,
                    "Dip & Coh...",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_attribute_dialog(AttributeDialogOp::GstDipSet);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-sweet",
                    Icon::Bolt,
                    0xfbbf24,
                    "Sweetness...",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_attribute_dialog(AttributeDialogOp::Sweetness);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-dsm",
                    Icon::Sliders,
                    0x22d3ee,
                    "Dip Filter...",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.open_attribute_dialog(AttributeDialogOp::DipSteeredMedian);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-rgb",
                    Icon::Map2D,
                    ACCENT_HORIZON,
                    "RGB Blend...",
                    self.rgb_dialog.open,
                    false,
                    Box::new(cx.listener(|this, _, window, cx| {
                        this.open_rgb_blend_dialog_async(None, window, cx);
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let display_grp = ribbon_group(
            "COLOR & OVERLAY",
            vec![
                ribbon_btn(
                    "ra-palette",
                    Icon::Palette,
                    ACCENT_ZSLICE,
                    "Palette...",
                    self.palette_menu_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.palette_menu_open = !this.palette_menu_open;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-autoclip",
                    Icon::Refresh,
                    ACCENT_ZSLICE,
                    "Auto Clip",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.auto_clip_primary();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-ovl",
                    Icon::Overlay,
                    ACCENT_FAULT,
                    "Overlay",
                    self.overlay_enabled,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.overlay_enabled = !this.overlay_enabled;
                        this.refresh_all_slices();
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "ra-settings",
                    Icon::Palette,
                    TEXT_SECONDARY,
                    "Color & Clip",
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(looks_grp)
            .child(derived_grp)
            .child(display_grp)
            .into_any_element()
    }

    /// Dedicated First-Class **Flattening & RGT** Module directly on the top Ribbon!
    fn render_ribbon_flattening(&self, cx: &mut Context<Self>) -> AnyElement {
        let method = self.flattener_params.method;
        let backend = self.flattener_params.backend;
        let mode = self.flatten_display_mode;
        let has_art = self.flattener_artifacts.is_some();

        let method_stack = div()
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(
                div()
                    .flex()
                    .gap(px(3.))
                    .child(ribbon_chip(
                        "rf-hale",
                        "Hale Slope",
                        method == FlattenMethod::HaleSlope,
                        ACCENT_ZSLICE,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.flattener_params.method = FlattenMethod::HaleSlope;
                            cx.notify();
                        })),
                    ))
                    .child(ribbon_chip(
                        "rf-wu",
                        "Wu 2022",
                        method == FlattenMethod::Wu2022Iterative,
                        ACCENT_ZSLICE,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.flattener_params.method = FlattenMethod::Wu2022Iterative;
                            cx.notify();
                        })),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(3.))
                    .child(ribbon_chip(
                        "rf-mojo",
                        "Mojo",
                        backend == FlattenBackend::Mojo,
                        0x34d399,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.flattener_params.backend = FlattenBackend::Mojo;
                            cx.notify();
                        })),
                    ))
                    .child(ribbon_chip(
                        "rf-gpu",
                        "GPU",
                        backend == FlattenBackend::Gpu,
                        0x34d399,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.flattener_params.backend = FlattenBackend::Gpu;
                            cx.notify();
                        })),
                    ))
                    .child(ribbon_chip(
                        "rf-np",
                        "NumPy",
                        backend == FlattenBackend::Numpy,
                        0x34d399,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.flattener_params.backend = FlattenBackend::Numpy;
                            cx.notify();
                        })),
                    )),
            )
            .into_any_element();

        let engine_grp = ribbon_group(
            "FLATTENING ALGORITHM",
            vec![
                method_stack,
                ribbon_btn(
                    "rf-barrier",
                    Icon::Horizon,
                    ACCENT_HORIZON,
                    "Hor Barrier",
                    self.flattener_params.use_active_horizon_barrier,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.flattener_params.use_active_horizon_barrier =
                            !this.flattener_params.use_active_horizon_barrier;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rf-run",
                    Icon::Play,
                    0xffffff,
                    if self.flattener_running {
                        "Running..."
                    } else {
                        "Run Flatten"
                    },
                    self.flattener_running,
                    true,
                    Box::new(cx.listener(|this, _, window, cx| {
                        this.run_3d_flattening(window, cx);
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let cube_grp = ribbon_group(
            "ACTIVE VOLUME DOMAIN",
            vec![
                ribbon_btn(
                    "rf-orig",
                    Icon::Cube3D,
                    ACCENT_INLINE,
                    "Original",
                    mode == FlattenDisplayMode::Original,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.set_flatten_display_mode(FlattenDisplayMode::Original);
                        cx.notify();
                    })),
                ),
                ribbon_btn_enabled(
                    "rf-flat",
                    Icon::Layers,
                    0x34d399,
                    "Flattened",
                    mode == FlattenDisplayMode::Flattened,
                    false,
                    has_art,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        if has_art {
                            this.set_flatten_display_mode(FlattenDisplayMode::Flattened);
                            cx.notify();
                        }
                    })),
                ),
                ribbon_btn_enabled(
                    "rf-rgt",
                    Icon::Palette,
                    ACCENT_HORIZON,
                    "RGT (u1)",
                    mode == FlattenDisplayMode::Rgt,
                    false,
                    has_art,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        if has_art {
                            this.set_flatten_display_mode(FlattenDisplayMode::Rgt);
                            cx.notify();
                        }
                    })),
                ),
            ],
            true,
        );

        let chronostrat_grp = ribbon_group(
            "CHRONOSTRATIGRAPHY & LOG",
            vec![
                ribbon_btn(
                    "rf-wheeler",
                    Icon::Layers,
                    0x34d399,
                    "Wheeler View",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_wheeler_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rf-stratal",
                    Icon::Map2D,
                    ACCENT_HORIZON,
                    "Stratal Map",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_map_tab();
                        if let Some(tab) = this.active_viz_window_mut() {
                            tab.map_mode = Map2DMode::StratalRgt;
                        }
                        this.map_attr_cache_key = None;
                        cx.notify();
                    })),
                ),
                ribbon_btn_enabled(
                    "rf-ext-hor",
                    Icon::Horizon,
                    ACCENT_WELL,
                    "Extract RGT Hor",
                    false,
                    false,
                    has_art,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        if has_art {
                            let z = this.z_idx;
                            this.extract_rgt_horizon_at(z, true);
                            cx.notify();
                        }
                    })),
                ),
                ribbon_btn(
                    "rf-settings",
                    Icon::Sliders,
                    TEXT_SECONDARY,
                    "Settings & Log",
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(engine_grp)
            .child(cube_grp)
            .child(chronostrat_grp)
            .into_any_element()
    }

    fn render_ribbon_wells(&self, cx: &mut Context<Self>) -> AnyElement {
        let io_grp = ribbon_group(
            "WELL DATA (LAS 2.0)",
            vec![
                ribbon_btn(
                    "rw-import",
                    Icon::FolderOpen,
                    ACCENT_WELL,
                    "Import LAS",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.import_las_well_dialog();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rw-export",
                    Icon::Export,
                    ACCENT_WELL,
                    "Export LAS",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.export_active_well_las_dialog();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let views_grp = ribbon_group(
            "WELL CORRELATION & PETROPHYSICS",
            vec![
                ribbon_btn(
                    "rw-log-win",
                    Icon::LogTracks,
                    ACCENT_WELL,
                    "Well Logs",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_log_tab();
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rw-well-sec",
                    Icon::Section2D,
                    ACCENT_INLINE,
                    "Well Section",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_2d_tab(SliceAxis::Inline);
                        if let Some(tab) = this.active_viz_window_mut() {
                            tab.section_well_composite = true;
                            tab.title = "2D Well Section".into();
                        }
                        this.well_section_cache_key = None;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rw-xplot",
                    Icon::Gauge,
                    0xf472b6,
                    "Crossplot",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.add_crossplot_tab();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let tie_grp = ribbon_group(
            "SEISMIC WELL-TIE",
            vec![
                ribbon_btn(
                    "rw-tie-qc",
                    Icon::Wiggles,
                    0x34d399,
                    "Well-Tie QC",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_all_geoscientific_oracles();
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rw-inspector",
                    Icon::Sliders,
                    TEXT_SECONDARY,
                    "Well Panel",
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(io_grp)
            .child(views_grp)
            .child(tie_grp)
            .into_any_element()
    }

    fn render_ribbon_mojo(&self, cx: &mut Context<Self>) -> AnyElement {
        let build_grp = ribbon_group(
            "MOJO / C-ABI KERNEL ENGINE",
            vec![
                ribbon_btn(
                    "rm-compile",
                    Icon::Bolt,
                    0xffffff,
                    "Compile & Load",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, window, cx| {
                        this.compile_and_hot_reload_mojo(window, cx);
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rm-bench",
                    Icon::Gauge,
                    ACCENT_ZSLICE,
                    "Benchmark",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_mojo_benchmark();
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rm-bake",
                    Icon::Cube3D,
                    ACCENT_HORIZON,
                    "Bake to 3D",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        let k = this.selected_custom_kernel;
                        this.bake_custom_kernel_into_volume(k);
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rm-revert",
                    Icon::Undo,
                    TEXT_SECONDARY,
                    "Revert Bake",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.restore_original_volume();
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let studio_grp = ribbon_group(
            "KERNEL STUDIO",
            vec![ribbon_btn(
                "rm-studio",
                Icon::Sliders,
                ACCENT_WELL,
                "Kernel Studio",
                self.inspector_open,
                false,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.inspector_open = !this.inspector_open;
                    this.mark_frame_dirty();
                    cx.notify();
                })),
            )],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(build_grp)
            .child(studio_grp)
            .into_any_element()
    }

    fn render_ribbon_agent(&self, cx: &mut Context<Self>) -> AnyElement {
        let proposed_cnt = self
            .hypotheses
            .iter()
            .filter(|h| h.status == seis_interp::FindingStatus::Proposed)
            .count();

        let copresence_grp = ribbon_group(
            "LIVE MCP CO-PRESENCE",
            vec![
                ribbon_btn(
                    "rag-ro",
                    Icon::Pin,
                    if self.agent_read_only {
                        0xf59e0b
                    } else {
                        0x34d399
                    },
                    if self.agent_read_only {
                        "Unlock Write"
                    } else {
                        "Read-Only"
                    },
                    self.agent_read_only,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.agent_read_only = !this.agent_read_only;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rag-modal",
                    Icon::Database,
                    ACCENT_ZSLICE,
                    "Socket & Log",
                    self.agent_modal_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.agent_modal_open = !this.agent_modal_open;
                        cx.notify();
                    })),
                ),
            ],
            true,
        );

        let discover_grp = ribbon_group(
            "AUTONOMOUS GEOLOGY",
            vec![
                ribbon_btn(
                    "rag-scan",
                    Icon::Bolt,
                    0xffffff,
                    "Discovery Scan",
                    false,
                    true,
                    Box::new(cx.listener(|this, _, window, cx| {
                        this.run_discovery_scan_async(window, cx);
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rag-oracles",
                    Icon::Gauge,
                    0x34d399,
                    "Run Oracles",
                    false,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.run_all_geoscientific_oracles();
                        this.inspector_open = true;
                        cx.notify();
                    })),
                ),
                ribbon_btn(
                    "rag-review",
                    Icon::Layers,
                    0xf59e0b,
                    format!("Review ({proposed_cnt})"),
                    self.inspector_open,
                    false,
                    Box::new(cx.listener(|this, _, _, cx| {
                        this.inspector_open = !this.inspector_open;
                        this.mark_frame_dirty();
                        cx.notify();
                    })),
                ),
            ],
            false,
        );

        div()
            .flex()
            .items_center()
            .child(copresence_grp)
            .child(discover_grp)
            .into_any_element()
    }
}
