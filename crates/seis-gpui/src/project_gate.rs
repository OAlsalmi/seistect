use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, div, px, rgb, rgba,
};
use seis_io::{load_recent_projects, remove_recent_project, unix_now};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_BLUE_HOVER, ACCENT_CROSSLINE, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, c,
};

fn format_relative_time(ts_unix: u64) -> String {
    let now = unix_now();
    let delta = now.saturating_sub(ts_unix);
    if delta < 60 {
        "Just now".to_string()
    } else if delta < 3600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3600)
    } else {
        format!("{}d ago", delta / 86_400)
    }
}

impl SeisWorkstation {
    /// Full-window mandatory Project Selection gate shown on startup (and when a project is closed).
    ///
    /// Cannot be dismissed via backdrop click or Escape: the user must open an existing `.seistect`
    /// project or create a new project folder on disk before interacting with the workstation.
    pub fn render_project_gate_overlay(&self, cx: &mut Context<Self>) -> AnyElement {
        let action_card = |id: &'static str,
                           ic: Icon,
                           accent: u32,
                           title: &'static str,
                           subtitle: &'static str,
                           shortcut: &'static str,
                           primary: bool,
                           on_click: Box<
                               dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App),
                           >| {
            let bg = if primary {
                rgba(0x1b3256ff)
            } else {
                c(0x111722).into()
            };
            let hover_bg = if primary {
                rgba(0x234170ff)
            } else {
                c(BG_HOVER).into()
            };
            let border = if primary {
                c(ACCENT_BLUE)
            } else {
                c(BORDER_STRONG)
            };
            div()
                .id(id)
                .flex_1()
                .p(px(13.))
                .rounded(px(9.))
                .bg(bg)
                .hover(move |s| s.bg(hover_bg))
                .border_1()
                .border_color(border)
                .cursor_pointer()
                .flex()
                .flex_col()
                .gap(px(6.))
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| {
                    cx.stop_propagation();
                    on_click(ev, w, cx);
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .w(px(28.))
                                .h(px(28.))
                                .rounded(px(7.))
                                .bg(rgba(0x0b0f17cc))
                                .border_1()
                                .border_color(c(BORDER_SUBTLE))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(icon(ic, 14.5, accent)),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(shortcut),
                        ),
                )
                .child(
                    div()
                        .text_size(px(12.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(subtitle),
                )
        };

        // Recent projects section
        let mut recent_list = div()
            .id("gate-recent-scroll")
            .max_h(px(236.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(5.));

        if self.recent_projects.is_empty() {
            recent_list = recent_list.child(
                div()
                    .px(px(14.))
                    .py(px(18.))
                    .rounded(px(8.))
                    .bg(c(0x0e131d))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(c(TEXT_SECONDARY))
                            .child("No recent SeisTect projects yet"),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_MUTED))
                            .child("Create a new .seistect workspace or open an existing project folder above."),
                    ),
            );
        } else {
            for (idx, entry) in self.recent_projects.iter().enumerate() {
                let open_path = entry.path.clone();
                let remove_path = entry.path.clone();
                let path_str = entry.path.display().to_string();
                let dims_badge = if entry.volume_count == 0 || entry.survey_dims == [0, 0, 0] {
                    "Blank project".to_string()
                } else {
                    format!(
                        "{}×{}×{} · {} vol{}",
                        entry.survey_dims[0],
                        entry.survey_dims[1],
                        entry.survey_dims[2],
                        entry.volume_count,
                        if entry.volume_count == 1 { "" } else { "s" }
                    )
                };
                let rel_time = format_relative_time(entry.last_opened_unix);

                recent_list = recent_list.child(
                    div()
                        .id(("gate-recent-row", idx))
                        .px(px(11.))
                        .py(px(8.))
                        .rounded(px(7.))
                        .bg(c(0x101622))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(10.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.open_project_by_path(open_path.clone());
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex_1()
                                .overflow_hidden()
                                .flex()
                                .items_center()
                                .gap(px(9.))
                                .child(icon(Icon::FolderOpen, 14.0, ACCENT_HORIZON))
                                .child(
                                    div()
                                        .flex_1()
                                        .overflow_hidden()
                                        .flex()
                                        .flex_col()
                                        .gap(px(2.))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(7.))
                                                .child(
                                                    div()
                                                        .text_size(px(12.))
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(c(TEXT_PRIMARY))
                                                        .child(entry.name.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .px(px(6.))
                                                        .py(px(1.))
                                                        .rounded(px(4.))
                                                        .bg(c(0x162235))
                                                        .text_size(px(9.5))
                                                        .text_color(c(ACCENT_ZSLICE))
                                                        .child(dims_badge),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .overflow_hidden()
                                                .text_size(px(10.))
                                                .text_color(c(TEXT_MUTED))
                                                .child(path_str),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .flex_shrink_0()
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(rel_time),
                                )
                                .child(
                                    div()
                                        .id(("gate-recent-rm", idx))
                                        .px(px(5.))
                                        .py(px(2.))
                                        .rounded(px(4.))
                                        .hover(|s| s.bg(c(0x3a1d24)))
                                        .cursor_pointer()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_MUTED))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                remove_recent_project(&remove_path);
                                                this.recent_projects = load_recent_projects();
                                                cx.notify();
                                            }),
                                        )
                                        .child("×"),
                                ),
                        ),
                );
            }
        }

        div()
            .id("project-gate-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x070a10f5))
            .flex()
            .items_center()
            .justify_center()
            .p(px(24.))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Middle, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .id("project-gate-card")
                    .w(px(720.))
                    .max_w_full()
                    .rounded(px(12.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    // Subtle top accent bar
                    .child(div().w_full().h(px(3.)).bg(c(ACCENT_BLUE)))
                    .child(
                        div()
                            .p(px(22.))
                            .flex()
                            .flex_col()
                            .gap(px(18.))
                            // Header
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(12.))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(11.))
                                            .child(
                                                div()
                                                    .w(px(38.))
                                                    .h(px(38.))
                                                    .rounded(px(9.))
                                                    .bg(c(0x111a2b))
                                                    .border_1()
                                                    .border_color(c(ACCENT_BLUE))
                                                    .flex()
                                                    .items_center()
                                                    .justify_center()
                                                    .child(icon(Icon::Cube3D, 20.0, ACCENT_ZSLICE)),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(2.))
                                                    .child(
                                                        div()
                                                            .text_size(px(17.))
                                                            .font_weight(gpui::FontWeight::BOLD)
                                                            .text_color(c(TEXT_PRIMARY))
                                                            .child("Select a SeisTect Project"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.5))
                                                            .text_color(c(TEXT_SECONDARY))
                                                            .child("Open an existing .seistect workspace or create a new project folder to begin."),
                                                    ),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .px(px(8.))
                                            .py(px(3.))
                                            .rounded(px(5.))
                                            .bg(c(0x0f1624))
                                            .border_1()
                                            .border_color(c(BORDER_SUBTLE))
                                            .text_size(px(9.5))
                                            .text_color(c(ACCENT_CROSSLINE))
                                            .child("Project Required"),
                                    ),
                            )
                            // Primary 3 action cards
                            .child(
                                div()
                                    .flex()
                                    .gap(px(10.))
                                    .child(action_card(
                                        "gate-new-blank",
                                        Icon::Plus,
                                        ACCENT_BLUE_HOVER,
                                        "New Blank Project…",
                                        "Create an empty .seistect folder ready for SEG-Y, .sbrk, or wells.",
                                        "Ctrl+N",
                                        true,
                                        Box::new(cx.listener(|this, _, _, cx| {
                                            this.create_blank_project_dialog();
                                            cx.notify();
                                        })),
                                    ))
                                    .child(action_card(
                                        "gate-new-segy",
                                        Icon::Database,
                                        ACCENT_ZSLICE,
                                        "New from 3D SEG-Y…",
                                        "Choose a SEG-Y cube, create a project folder, and stream-import to .sbrk.",
                                        "SEG-Y",
                                        false,
                                        Box::new(cx.listener(|this, _, window, cx| {
                                            this.create_project_from_segy_dialog(window, cx);
                                            cx.notify();
                                        })),
                                    ))
                                    .child(action_card(
                                        "gate-open-existing",
                                        Icon::FolderOpen,
                                        ACCENT_HORIZON,
                                        "Open Project…",
                                        "Browse disk for an existing .seistect project directory.",
                                        "Ctrl+O",
                                        false,
                                        Box::new(cx.listener(|this, _, _, cx| {
                                            this.open_project_dialog();
                                            cx.notify();
                                        })),
                                    )),
                            )
                            // Recent projects
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(7.))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(c(TEXT_MUTED))
                                                    .child("RECENT PROJECTS"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .text_color(c(TEXT_MUTED))
                                                    .child(format!("{} saved", self.recent_projects.len())),
                                            ),
                                    )
                                    .child(recent_list),
                            )
                            // Sample datasets & Quit footer
                            .child(
                                div()
                                    .pt(px(12.))
                                    .border_t_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(c(TEXT_MUTED))
                                                    .child("New project with sample data:"),
                                            )
                                            .child(
                                                div()
                                                    .id("gate-sample-f3")
                                                    .px(px(9.))
                                                    .py(px(4.))
                                                    .rounded(px(5.))
                                                    .bg(c(BG_CONTROL))
                                                    .hover(|s| s.bg(c(BG_HOVER)))
                                                    .border_1()
                                                    .border_color(c(BORDER_SUBTLE))
                                                    .cursor_pointer()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(5.))
                                                    .text_size(px(10.5))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            cx.stop_propagation();
                                                            this.create_project_with_f3_dialog();
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child(icon(Icon::Cube3D, 11.5, ACCENT_ZSLICE))
                                                    .child("F3 Netherlands 3D…"),
                                            )
                                            .child(
                                                div()
                                                    .id("gate-sample-synth")
                                                    .px(px(9.))
                                                    .py(px(4.))
                                                    .rounded(px(5.))
                                                    .bg(c(BG_CONTROL))
                                                    .hover(|s| s.bg(c(BG_HOVER)))
                                                    .border_1()
                                                    .border_color(c(BORDER_SUBTLE))
                                                    .cursor_pointer()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(5.))
                                                    .text_size(px(10.5))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            cx.stop_propagation();
                                                            this.create_project_with_synthetic_dialog();
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child(icon(Icon::Bolt, 11.5, ACCENT_INLINE))
                                                    .child("Synthetic Basin 3D…"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("gate-quit-btn")
                                            .px(px(10.))
                                            .py(px(4.))
                                            .rounded(px(5.))
                                            .bg(c(0x181f2c))
                                            .hover(|s| s.bg(c(0x3a1d24)))
                                            .border_1()
                                            .border_color(c(BORDER_SUBTLE))
                                            .cursor_pointer()
                                            .text_size(px(10.5))
                                            .text_color(c(TEXT_SECONDARY))
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, window, cx| {
                                                    cx.stop_propagation();
                                                    this.request_quit_app(window, cx);
                                                }),
                                            )
                                            .child("Quit"),
                                    ),
                            ),
                    ),
            )
            .into_any_element()
    }

    /// Blank-canvas onboarding view shown inside the 3D stage once a real project is open
    /// (`project_selected == true`) but no seismic volume has been imported/loaded yet.
    pub fn render_blank_project_canvas(&self, cx: &mut Context<Self>) -> AnyElement {
        let proj_name = self.project.name().to_string();
        let proj_path = self.project.root().display().to_string();

        // If a background import job (e.g. SEG-Y -> .sbrk) is actively running, display live status!
        if let Some(job) = &self.active_job {
            let pct = job.progress_pct.load(std::sync::atomic::Ordering::Relaxed);
            let secs = job.started_at.elapsed().as_secs_f32();
            let pct_label = if pct <= 100 {
                format!("{pct}% · {secs:.1}s")
            } else {
                format!("{secs:.1}s")
            };
            let fill_w = if pct <= 100 {
                (300.0 * (pct as f32 / 100.0)).max(if pct > 0 { 4.0 } else { 0.0 })
            } else {
                90.0
            };
            return div()
                .flex_1()
                .h_full()
                .bg(c(0x0a0d13))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .w(px(420.))
                        .p(px(20.))
                        .rounded(px(10.))
                        .bg(c(BG_CARD))
                        .border_1()
                        .border_color(c(ACCENT_BLUE))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(10.))
                        .child(icon(Icon::Database, 22.0, ACCENT_ZSLICE))
                        .child(
                            div()
                                .text_size(px(13.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(job.label.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_SECONDARY))
                                .child(format!("Streaming into project '{proj_name}' ({pct_label})")),
                        )
                        .child(
                            div()
                                .w(px(300.))
                                .h(px(8.))
                                .rounded(px(4.))
                                .bg(c(0x0e1420))
                                .border_1()
                                .border_color(c(BORDER_STRONG))
                                .overflow_hidden()
                                .child(div().h_full().w(px(fill_w)).bg(c(ACCENT_ZSLICE))),
                        )
                        .child(
                            div()
                                .id("blank-cancel-import")
                                .mt(px(4.))
                                .px(px(12.))
                                .py(px(4.))
                                .rounded(px(5.))
                                .bg(c(0x7f1d1d))
                                .hover(|s| s.bg(c(0x991b1b)))
                                .cursor_pointer()
                                .text_size(px(10.5))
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
                                .child("Cancel Import"),
                        ),
                )
                .into_any_element();
        }

        div()
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .flex()
            .items_center()
            .justify_center()
            .p(px(24.))
            .child(
                div()
                    .w(px(500.))
                    .max_w_full()
                    .p(px(22.))
                    .rounded(px(11.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(12.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .w(px(40.))
                            .h(px(40.))
                            .rounded(px(10.))
                            .bg(c(0x111a2b))
                            .border_1()
                            .border_color(c(BORDER_STRONG))
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(icon(Icon::Cube3D, 20.0, ACCENT_ZSLICE)),
                    )
                    .child(
                        div()
                            .text_size(px(15.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(format!("Project '{proj_name}' is Ready")),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_MUTED))
                            .child(proj_path),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child("No seismic volume loaded yet. Import a 3D survey into this project:"),
                    )
                    .child(
                        div()
                            .w_full()
                            .pt(px(4.))
                            .flex()
                            .gap(px(8.))
                            .child(
                                div()
                                    .id("blank-import-segy")
                                    .flex_1()
                                    .py(px(8.))
                                    .px(px(12.))
                                    .rounded(px(7.))
                                    .bg(c(ACCENT_BLUE))
                                    .hover(|s| s.bg(c(ACCENT_BLUE_HOVER)))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(6.))
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            cx.stop_propagation();
                                            this.open_segy_dialog(window, cx);
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Database, 13.0, 0xffffff))
                                    .child("Import 3D SEG-Y…"),
                            )
                            .child(
                                div()
                                    .id("blank-open-sbrk")
                                    .flex_1()
                                    .py(px(8.))
                                    .px(px(12.))
                                    .rounded(px(7.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .border_1()
                                    .border_color(c(BORDER_STRONG))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(6.))
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(c(TEXT_PRIMARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.open_bricked_dialog();
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Cloud3D, 13.0, ACCENT_ZSLICE))
                                    .child("Link Bricked .sbrk…"),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .pt(px(8.))
                            .border_t_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .justify_center()
                            .gap(px(8.))
                            .child(
                                div()
                                    .id("blank-load-f3")
                                    .px(px(10.))
                                    .py(px(5.))
                                    .rounded(px(6.))
                                    .bg(c(0x111824))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.load_f3_real_dataset();
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Cube3D, 11.5, ACCENT_ZSLICE))
                                    .child("Load F3 Netherlands 3D"),
                            )
                            .child(
                                div()
                                    .id("blank-load-synth")
                                    .px(px(10.))
                                    .py(px(5.))
                                    .rounded(px(6.))
                                    .bg(c(0x111824))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .text_size(px(10.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.reset_synthetic();
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Bolt, 11.5, ACCENT_INLINE))
                                    .child("Load Synthetic Basin 3D"),
                            ),
                    ),
            )
            .into_any_element()
    }
}
