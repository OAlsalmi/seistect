use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gpui::{
    AnyElement, App, Bounds, Div, ElementId, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Pixels, SharedString,
    Styled, Window, canvas, div, point, px, rgb, rgba,
};

thread_local! {
    /// Persistent active slider drag key across GPUI re-renders so dragging a slider
    /// continues smoothly even after `cx.notify()` rebuilds the element tree.
    static ACTIVE_SLIDER_DRAG: RefCell<Option<String>> = const { RefCell::new(None) };
}

use crate::icons::{Icon, icon};
use crate::theme::{
    ACCENT_BLUE, ACCENT_BLUE_HOVER, BG_CARD, BG_CONTROL, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

/// Elevated dark rounded card matching Zed / Linear workstation aesthetics.
pub fn card(title: impl Into<SharedString>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(8.))
        .p(px(12.))
        .rounded(px(10.))
        .bg(c(BG_CARD))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .child(
            div()
                .text_size(px(11.5))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(c(TEXT_SECONDARY))
                .child(title.into()),
        )
}

/// Crisp workstation square checkbox with vector checkmark.
pub fn checkbox(
    id: impl Into<ElementId>,
    checked: bool,
    accent: u32,
    enabled: bool,
    on_toggle: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let fill_col = if !enabled {
        c(0x141923)
    } else if checked {
        c(accent)
    } else {
        c(0x0d1118)
    };
    let border_col = if !enabled {
        c(0x232b38)
    } else if checked {
        c(accent)
    } else {
        c(0x475569)
    };

    let mut box_div = div()
        .id(id.into())
        .w(px(14.))
        .h(px(14.))
        .rounded(px(3.5))
        .bg(fill_col)
        .border_1()
        .border_color(border_col)
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center();

    if enabled {
        box_div = box_div
            .hover(move |s| s.border_color(c(accent)))
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, on_toggle);
    }

    if checked && enabled {
        box_div = box_div.child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let ox = f32::from(bounds.origin.x);
                    let oy = f32::from(bounds.origin.y);
                    let w = f32::from(bounds.size.width).max(1.0);
                    let h = f32::from(bounds.size.height).max(1.0);
                    let mut pb = PathBuilder::stroke(px(1.8));
                    pb.move_to(point(px(ox + w * 0.22), px(oy + h * 0.52)));
                    pb.line_to(point(px(ox + w * 0.43), px(oy + h * 0.74)));
                    pb.line_to(point(px(ox + w * 0.80), px(oy + h * 0.28)));
                    if let Ok(path) = pb.build() {
                        window.paint_path(path, rgb(0x0b0e14));
                    }
                },
            )
            .size_full(),
        );
    }

    box_div.into_any_element()
}

/// Tri-state checkbox status for group-level and project-wide View All / Unselect All controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckState {
    Unchecked,
    Partial,
    Checked,
}

impl CheckState {
    pub fn from_counts(checked: usize, total: usize) -> Self {
        if total == 0 || checked == 0 {
            Self::Unchecked
        } else if checked >= total {
            Self::Checked
        } else {
            Self::Partial
        }
    }
}

/// Workstation tri-state square checkbox (`✓` checked, `−` partially checked, empty unchecked).
pub fn tri_checkbox(
    id: impl Into<ElementId>,
    state: CheckState,
    accent: u32,
    enabled: bool,
    on_toggle: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let fill_col = if !enabled {
        c(0x141923)
    } else {
        match state {
            CheckState::Checked => c(accent),
            CheckState::Partial => rgba((accent << 8) | 0x3a),
            CheckState::Unchecked => c(0x0d1118),
        }
    };
    let border_col = if !enabled {
        c(0x232b38)
    } else {
        match state {
            CheckState::Checked | CheckState::Partial => c(accent),
            CheckState::Unchecked => c(0x475569),
        }
    };

    let mut box_div = div()
        .id(id.into())
        .w(px(14.))
        .h(px(14.))
        .rounded(px(3.5))
        .bg(fill_col)
        .border_1()
        .border_color(border_col)
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center();

    if enabled {
        box_div = box_div
            .hover(move |s| s.border_color(c(accent)))
            .cursor_pointer()
            .on_mouse_down(MouseButton::Left, on_toggle);
    }

    if enabled && state == CheckState::Checked {
        box_div = box_div.child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let ox = f32::from(bounds.origin.x);
                    let oy = f32::from(bounds.origin.y);
                    let w = f32::from(bounds.size.width).max(1.0);
                    let h = f32::from(bounds.size.height).max(1.0);
                    let mut pb = PathBuilder::stroke(px(1.8));
                    pb.move_to(point(px(ox + w * 0.22), px(oy + h * 0.52)));
                    pb.line_to(point(px(ox + w * 0.43), px(oy + h * 0.74)));
                    pb.line_to(point(px(ox + w * 0.80), px(oy + h * 0.28)));
                    if let Ok(path) = pb.build() {
                        window.paint_path(path, rgb(0x0b0e14));
                    }
                },
            )
            .size_full(),
        );
    } else if enabled && state == CheckState::Partial {
        box_div = box_div.child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let ox = f32::from(bounds.origin.x);
                    let oy = f32::from(bounds.origin.y);
                    let w = f32::from(bounds.size.width).max(1.0);
                    let h = f32::from(bounds.size.height).max(1.0);
                    let mut pb = PathBuilder::stroke(px(1.8));
                    pb.move_to(point(px(ox + w * 0.24), px(oy + h * 0.50)));
                    pb.line_to(point(px(ox + w * 0.76), px(oy + h * 0.50)));
                    if let Ok(path) = pb.build() {
                        window.paint_path(path, rgb(accent));
                    }
                },
            )
            .size_full(),
        );
    }

    box_div.into_any_element()
}

/// Exclusive-selection circular selector (`14×14 px`) for single-active objects in a window
/// (e.g., active Inline/Crossline in a 2D Section window, or active Well in a Well Log window).
pub fn radio_box(
    id: impl Into<ElementId>,
    selected: bool,
    accent: u32,
    on_select: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let mut ring = div()
        .id(id.into())
        .w(px(14.))
        .h(px(14.))
        .rounded(px(7.))
        .bg(c(0x0d1118))
        .border_1()
        .border_color(if selected { c(accent) } else { c(0x475569) })
        .hover(move |s| s.border_color(c(accent)))
        .cursor_pointer()
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .on_mouse_down(MouseButton::Left, on_select);

    if selected {
        ring = ring.child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(c(accent)));
    }
    ring.into_any_element()
}

/// Non-interactive alignment slot (`14×14 px`) shown instead of a checkbox when the active
/// visualization window cannot display this object type (capability enforcement).
pub fn unsupported_slot() -> AnyElement {
    div()
        .w(px(14.))
        .h(px(14.))
        .flex_shrink_0()
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(10.))
        .text_color(c(0x334155))
        .child("—")
        .into_any_element()
}

/// Sleek Zed/macOS-style pill toggle switch.
pub fn toggle_switch(
    id: impl Into<ElementId>,
    checked: bool,
    accent: u32,
    on_toggle: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let track_bg = if checked { c(accent) } else { c(0x283244) };
    let knob_offset = if checked { px(14.) } else { px(2.) };

    div()
        .id(id.into())
        .w(px(30.))
        .h(px(16.))
        .rounded(px(8.))
        .bg(track_bg)
        .border_1()
        .border_color(if checked { c(accent) } else { c(BORDER_STRONG) })
        .cursor_pointer()
        .relative()
        .on_mouse_down(MouseButton::Left, on_toggle)
        .child(
            div()
                .absolute()
                .top(px(1.))
                .left(knob_offset)
                .w(px(12.))
                .h(px(12.))
                .rounded(px(6.))
                .bg(rgb(0xffffff)),
        )
        .into_any_element()
}

/// Sleek interactive scrubbing slider with filled accent bar and crisp thumb knob.
/// Supports click-to-jump and continuous drag-to-scrub anywhere across re-renders.
pub fn sleek_slider(
    id: impl Into<ElementId>,
    fraction: f32,
    accent: u32,
    on_change: impl Fn(&f32, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let el_id: ElementId = id.into();
    let drag_key = format!("{el_id:?}");
    let frac = fraction.clamp(0.0, 1.0);
    let bounds_cell: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
    let on_change = Rc::new(on_change);

    let b_paint = bounds_cell.clone();
    let b_down = bounds_cell.clone();
    let b_win = bounds_cell.clone();
    let cb_down = on_change.clone();
    let cb_win = on_change.clone();
    let key_down = drag_key.clone();
    let key_win_move = drag_key.clone();
    let key_win_up = drag_key.clone();

    div()
        .id(el_id)
        .w_full()
        .h(px(18.))
        .flex()
        .items_center()
        .cursor_pointer()
        .relative()
        .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, window, cx| {
            ACTIVE_SLIDER_DRAG.with(|slot| *slot.borrow_mut() = Some(key_down.clone()));
            let b = b_down.get();
            let w = f32::from(b.size.width).max(1.0);
            let x = f32::from(ev.position.x - b.origin.x);
            let t = (x / w).clamp(0.0, 1.0);
            cb_down(&t, window, cx);
            cx.stop_propagation();
        })
        .child(
            // Capture exact screen bounds and handle window-wide drag/release so scrubbing stays
            // smooth even when the cursor drifts vertically outside the 18px track.
            canvas(
                move |bounds, _, _| {
                    b_paint.set(bounds);
                },
                move |bounds, _, window, _| {
                    let key_m = key_win_move.clone();
                    let b_m = b_win.clone();
                    let cb_m = cb_win.clone();
                    window.on_mouse_event(move |ev: &MouseMoveEvent, phase, window, cx| {
                        if phase != gpui::DispatchPhase::Bubble {
                            return;
                        }
                        let is_active = ACTIVE_SLIDER_DRAG
                            .with(|slot| slot.borrow().as_deref() == Some(key_m.as_str()));
                        if !is_active {
                            return;
                        }
                        if ev.pressed_button == Some(MouseButton::Left) {
                            let b = b_m.get();
                            let w = f32::from(b.size.width).max(1.0);
                            let x = f32::from(ev.position.x - b.origin.x);
                            let t = (x / w).clamp(0.0, 1.0);
                            cb_m(&t, window, cx);
                        } else {
                            ACTIVE_SLIDER_DRAG.with(|slot| *slot.borrow_mut() = None);
                        }
                    });
                    let key_u = key_win_up.clone();
                    window.on_mouse_event(move |ev: &MouseUpEvent, phase, _window, _cx| {
                        if phase == gpui::DispatchPhase::Bubble && ev.button == MouseButton::Left {
                            ACTIVE_SLIDER_DRAG.with(|slot| {
                                if slot.borrow().as_deref() == Some(key_u.as_str()) {
                                    *slot.borrow_mut() = None;
                                }
                            });
                        }
                    });

                    let track_h = px(4.);
                    let track_y = bounds.origin.y + (bounds.size.height - track_h) * 0.5;
                    let w_f = f32::from(bounds.size.width).max(1.0);
                    let fill_w = px((w_f * frac).clamp(0.0, w_f));

                    // Track background
                    window.paint_quad(
                        gpui::fill(
                            Bounds::new(
                                point(bounds.origin.x, track_y),
                                gpui::size(bounds.size.width, track_h),
                            ),
                            c(0x252f42),
                        )
                        .corner_radii(px(2.)),
                    );

                    // Filled progress bar
                    if f32::from(fill_w) > 0.5 {
                        window.paint_quad(
                            gpui::fill(
                                Bounds::new(
                                    point(bounds.origin.x, track_y),
                                    gpui::size(fill_w, track_h),
                                ),
                                c(accent),
                            )
                            .corner_radii(px(2.)),
                        );
                    }

                    // Glowing thumb knob
                    let knob_d = px(12.);
                    let knob_x = bounds.origin.x + fill_w - knob_d * 0.5;
                    let knob_y = bounds.origin.y + (bounds.size.height - knob_d) * 0.5;
                    window.paint_quad(
                        gpui::fill(
                            Bounds::new(point(knob_x, knob_y), gpui::size(knob_d, knob_d)),
                            rgb(0xffffff),
                        )
                        .corner_radii(px(6.)),
                    );
                },
            )
            .size_full(),
        )
        .into_any_element()
}

/// Compact modern button with clean hover highlight.
#[allow(dead_code)]
pub fn action_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    primary: bool,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let bg = if primary { c(ACCENT_BLUE) } else { c(BG_CONTROL) };
    let hover_bg = if primary { c(ACCENT_BLUE_HOVER) } else { c(BG_HOVER) };
    let text_col = if primary { rgb(0xffffff) } else { c(TEXT_PRIMARY) };

    div()
        .id(id.into())
        .px(px(10.))
        .py(px(5.))
        .rounded(px(6.))
        .bg(bg)
        .hover(move |s| s.bg(hover_bg))
        .border_1()
        .border_color(if primary { c(ACCENT_BLUE) } else { c(BORDER_SUBTLE) })
        .cursor_pointer()
        .text_size(px(12.))
        .font_weight(if primary {
            gpui::FontWeight::MEDIUM
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(text_col)
        .flex()
        .items_center()
        .justify_center()
        .on_mouse_down(MouseButton::Left, on_click)
        .child(label.into())
        .into_any_element()
}

/// Modern action button with a crisp vector icon + label.
pub fn icon_action_button(
    id: impl Into<ElementId>,
    ic: Icon,
    icon_color: u32,
    label: impl Into<SharedString>,
    primary: bool,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    let bg = if primary { c(ACCENT_BLUE) } else { c(BG_CONTROL) };
    let hover_bg = if primary { c(ACCENT_BLUE_HOVER) } else { c(BG_HOVER) };
    let text_col = if primary { rgb(0xffffff) } else { c(TEXT_PRIMARY) };
    let ic_col = if primary { 0xffffff } else { icon_color };

    div()
        .id(id.into())
        .px(px(9.))
        .py(px(5.))
        .rounded(px(6.))
        .bg(bg)
        .hover(move |s| s.bg(hover_bg))
        .border_1()
        .border_color(if primary { c(ACCENT_BLUE) } else { c(BORDER_SUBTLE) })
        .cursor_pointer()
        .text_size(px(11.5))
        .font_weight(if primary {
            gpui::FontWeight::MEDIUM
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(text_col)
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(icon(ic, 13.0, ic_col))
        .child(label.into())
        .into_any_element()
}

/// Tiny stepper button (`-` / `+`).
pub fn step_btn(
    id: impl Into<ElementId>,
    label: &'static str,
    on_click: impl Fn(&MouseDownEvent, &mut Window, &mut App) + 'static,
) -> AnyElement {
    div()
        .id(id.into())
        .w(px(20.))
        .h(px(20.))
        .rounded(px(5.))
        .bg(c(BG_CONTROL))
        .hover(|s| s.bg(c(BG_HOVER)))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .cursor_pointer()
        .flex()
        .items_center()
        .justify_center()
        .text_size(px(12.))
        .text_color(c(TEXT_PRIMARY))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(label)
        .into_any_element()
}

/// Clean vector 2D line chart painted directly on GPUI's GPU canvas (for traces, FFT, well logs).
pub fn vector_line_plot(
    title: impl Into<SharedString>,
    values: Vec<f32>,
    line_color: u32,
    marker_frac: Option<f32>,
    x_label: impl Into<SharedString>,
) -> AnyElement {
    let title = title.into();
    let x_label = x_label.into();

    let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &values {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || (vmax - vmin).abs() < 1e-6 {
        vmin = -1.0;
        vmax = 1.0;
    }

    div()
        .flex()
        .flex_col()
        .flex_1()
        .h_full()
        .p(px(8.))
        .rounded(px(8.))
        .bg(c(0x0f131b))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .gap(px(4.))
        .child(
            div()
                .flex()
                .justify_between()
                .items_center()
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(c(TEXT_PRIMARY))
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_MUTED))
                        .child(format!("{x_label}  [{vmin:.2} .. {vmax:.2}]")),
                ),
        )
        .child(
            div()
                .flex_1()
                .w_full()
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            let w = f32::from(bounds.size.width).max(4.0);
                            let h = f32::from(bounds.size.height).max(4.0);
                            let pad = 6.0f32;
                            let pw = (w - 2.0 * pad).max(2.0);
                            let ph = (h - 2.0 * pad).max(2.0);

                            // Subtle center zero/mid hairline
                            let mid_y = bounds.origin.y + px(pad + ph * 0.5);
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(bounds.origin.x + px(pad), mid_y),
                                    gpui::size(px(pw), px(1.)),
                                ),
                                rgba(0xffffff14),
                            ));

                            // Active vertical marker (e.g. current Z-Slice)
                            if let Some(mf) = marker_frac {
                                let mx = bounds.origin.x + px(pad + mf.clamp(0.0, 1.0) * pw);
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(mx, bounds.origin.y + px(pad)),
                                        gpui::size(px(1.5), px(ph)),
                                    ),
                                    rgb(0xf87171),
                                ));
                            }

                            // Vector waveform curve
                            if values.len() >= 2 {
                                let span = (vmax - vmin).max(1e-6);
                                let mut pb = PathBuilder::stroke(px(1.6));
                                let mut started = false;
                                let denom = (values.len() - 1) as f32;

                                for (i, &v) in values.iter().enumerate() {
                                    if !v.is_finite() {
                                        started = false;
                                        continue;
                                    }
                                    let fx = i as f32 / denom;
                                    let fy = 1.0 - ((v - vmin) / span).clamp(0.0, 1.0);
                                    let pt = point(
                                        bounds.origin.x + px(pad + fx * pw),
                                        bounds.origin.y + px(pad + fy * ph),
                                    );
                                    if !started {
                                        pb.move_to(pt);
                                        started = true;
                                    } else {
                                        pb.line_to(pt);
                                    }
                                }
                                if let Ok(path) = pb.build() {
                                    window.paint_path(path, c(line_color));
                                }
                            }
                        },
                    )
                    .size_full(),
                ),
        )
        .into_any_element()
}
