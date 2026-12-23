use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    AnyElement, Bounds, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, Styled, canvas, div, point, px, rgb, rgba,
};
use seis_interp::extract_geobodies;

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

const ACCENT_XPLOT: u32 = 0xf472b6;
const PLOT_PAD: f32 = 16.0;

impl SeisWorkstation {
    /// Interactive Rock-Physics Crossplot Window (`X-Curve` vs `Y-Curve` across checked wells)
    /// with aligned inset coordinates, axis ticks/units, well legend, hover tooltips, dropdown
    /// curve pickers, and linked brushing into the Well Log depth ruler.
    pub fn render_crossplot_view(&mut self, tab_idx: usize, cx: &mut Context<Self>) -> AnyElement {
        let (tab_id, tab_vis) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| (t.id as usize, Some(t.vis.clone())))
            .unwrap_or((tab_idx, None));

        // Collect unique curve mnemonics + units across wells
        let mut curve_names: Vec<(String, String)> = Vec::new();
        for w in &self.wells {
            for log in &w.logs {
                if !curve_names
                    .iter()
                    .any(|(n, _)| n.eq_ignore_ascii_case(&log.name))
                {
                    curve_names.push((log.name.clone(), log.unit.clone()));
                }
            }
        }
        if curve_names.is_empty() {
            curve_names.push(("GR".into(), "API".into()));
            curve_names.push(("RHOB".into(), "g/cc".into()));
        }
        if self.xplot_x_curve.is_empty() {
            self.xplot_x_curve = curve_names[0].0.clone();
        }
        if self.xplot_y_curve.is_empty() {
            self.xplot_y_curve = curve_names
                .get(1)
                .map(|(n, _)| n.clone())
                .unwrap_or_else(|| curve_names[0].0.clone());
        }

        let x_name = self.xplot_x_curve.clone();
        let y_name = self.xplot_y_curve.clone();
        let x_unit = curve_names
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(&x_name))
            .map(|(_, u)| u.clone())
            .unwrap_or_default();
        let y_unit = curve_names
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(&y_name))
            .map(|(_, u)| u.clone())
            .unwrap_or_default();

        // Gather (x, y, z, color_hex, well_short_name) from checked wells (or all wells if none checked)
        let mut pts: Vec<(f32, f32, f32, u32, String)> = Vec::new();
        let mut legend_wells: Vec<(String, u32)> = Vec::new();
        let mut max_stride = 1usize;
        let any_checked = tab_vis
            .as_ref()
            .is_some_and(|v| v.wells.iter().any(|&on| on));

        for (wi, w) in self.wells.iter().enumerate() {
            let show = if any_checked {
                tab_vis
                    .as_ref()
                    .and_then(|v| v.wells.get(wi).copied())
                    .unwrap_or(true)
            } else {
                true
            };
            if !show {
                continue;
            }
            let Some(cx_log) = w.logs.iter().find(|l| l.name.eq_ignore_ascii_case(&x_name)) else {
                continue;
            };
            let Some(cy_log) = w.logs.iter().find(|l| l.name.eq_ignore_ascii_case(&y_name)) else {
                continue;
            };
            let col = rgb_hex(w.color);
            let short_w = w
                .name
                .split_whitespace()
                .next()
                .unwrap_or(&w.name)
                .to_string();
            legend_wells.push((short_w.clone(), col));
            let n = cx_log
                .values
                .len()
                .min(cy_log.values.len())
                .min(w.z_values.len());
            let stride = (n / 450).max(1);
            max_stride = max_stride.max(stride);
            for i in (0..n).step_by(stride) {
                let xv = cx_log.values[i];
                let yv = cy_log.values[i];
                let zv = w.z_values[i];
                if xv.is_finite() && yv.is_finite() && zv.is_finite() {
                    pts.push((xv, yv, zv, col, short_w.clone()));
                }
            }
        }

        let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f32::INFINITY, f32::NEG_INFINITY);
        for &(x, y, _, _, _) in &pts {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
        if !xmin.is_finite() || (xmax - xmin).abs() < 1e-6 {
            xmin = 0.0;
            xmax = 1.0;
        }
        if !ymin.is_finite() || (ymax - ymin).abs() < 1e-6 {
            ymin = 0.0;
            ymax = 1.0;
        }
        let xspan = (xmax - xmin).max(1e-6);
        let yspan = (ymax - ymin).max(1e-6);

        // Compute brushed cluster statistics + update linked Z-range for Well Log view!
        let brush = self.xplot_brush;
        let mut sel_cnt = 0usize;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut syy = 0.0f64;
        let mut sxy = 0.0f64;
        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;

        for &(x, y, z, _, _) in &pts {
            let u = (x - xmin) / xspan;
            let v = 1.0 - (y - ymin) / yspan;
            let in_brush = if let Some((u0, v0, u1, v1)) = brush {
                let (ul, uh) = (u0.min(u1), u0.max(u1));
                let (vl, vh) = (v0.min(v1), v0.max(v1));
                u >= ul && u <= uh && v >= vl && v <= vh
            } else {
                true
            };
            if in_brush {
                sel_cnt += 1;
                sx += x as f64;
                sy += y as f64;
                sxx += (x as f64) * (x as f64);
                syy += (y as f64) * (y as f64);
                sxy += (x as f64) * (y as f64);
                z_lo = z_lo.min(z);
                z_hi = z_hi.max(z);
            }
        }
        self.xplot_brushed_z_range = if brush.is_some() && sel_cnt > 0 && z_lo.is_finite() {
            Some((z_lo, z_hi))
        } else {
            None
        };

        let stride_note = if max_stride > 1 {
            format!(" (1:{max_stride} stride)")
        } else {
            String::new()
        };
        let cluster_summary = if sel_cnt >= 2 {
            let nf = sel_cnt as f64;
            let mx = sx / nf;
            let my = sy / nf;
            let cov = sxy / nf - mx * my;
            let vx = (sxx / nf - mx * mx).max(1e-12);
            let vy = (syy / nf - my * my).max(1e-12);
            let r = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
            let tag = if brush.is_some() {
                "Brushed Cluster (linked to Logs)"
            } else {
                "All Samples"
            };
            format!(
                "{tag}: n={sel_cnt}{stride_note} · {x_name} μ={mx:.2} · {y_name} μ={my:.2} · r={r:+.2} · Z=[{z_lo:.0}..{z_hi:.0}]"
            )
        } else {
            format!(
                "Samples: {}{stride_note} · Drag on plot to brush a rock-physics cluster",
                pts.len()
            )
        };

        let picker_axis = self.xplot_picker_axis;
        let header = div()
            .h(px(34.))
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
                    .child(icon(Icon::Gauge, 13.0, ACCENT_XPLOT))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(ACCENT_XPLOT))
                            .child("Crossplot"),
                    )
                    .child(
                        div()
                            .id(("xplot-x-btn", tab_id))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if picker_axis == Some(0) {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.xplot_picker_axis =
                                        if this.xplot_picker_axis == Some(0) { None } else { Some(0) };
                                    cx.notify();
                                }),
                            )
                            .child(format!("X: {x_name} ▾")),
                    )
                    .child(
                        div()
                            .id(("xplot-y-btn", tab_id))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if picker_axis == Some(1) {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.xplot_picker_axis =
                                        if this.xplot_picker_axis == Some(1) { None } else { Some(1) };
                                    cx.notify();
                                }),
                            )
                            .child(format!("Y: {y_name} ▾")),
                    )
                    .child(
                        div()
                            .id(("xplot-clear-brush", tab_id))
                            .px(px(6.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(if brush.is_some() {
                                c(ACCENT_HORIZON)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.xplot_brush = None;
                                    this.xplot_brushed_z_range = None;
                                    cx.notify();
                                }),
                            )
                            .child("Reset Brush"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(
                        div()
                            .id(("xplot-close", tab_id))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.close_viz_tab(tab_idx);
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            );

        // Optional inline dropdown curve picker strip when X or Y axis selector is toggled
        let picker_strip = picker_axis.map(|ax| {
            let mut row = div()
                .px(px(10.))
                .py(px(5.))
                .bg(c(0x111722))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.))
                .child(
                    div()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(ACCENT_ZSLICE))
                        .child(if ax == 0 { "Pick X Curve:" } else { "Pick Y Curve:" }),
                );
            for (ci, (cname, cunit)) in curve_names.iter().enumerate() {
                let is_cur = if ax == 0 {
                    cname.eq_ignore_ascii_case(&x_name)
                } else {
                    cname.eq_ignore_ascii_case(&y_name)
                };
                let cname_cl = cname.clone();
                row = row.child(
                    div()
                        .id(("xplot-pick-cur", (tab_id << 8) | ci))
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(if is_cur { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .text_color(if is_cur { rgb(0xffffff) } else { c(TEXT_PRIMARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if ax == 0 {
                                    this.xplot_x_curve = cname_cl.clone();
                                } else {
                                    this.xplot_y_curve = cname_cl.clone();
                                }
                                this.xplot_brush = None;
                                this.xplot_brushed_z_range = None;
                                this.xplot_picker_axis = None;
                                cx.notify();
                            }),
                        )
                        .child(if cunit.is_empty() {
                            cname.clone()
                        } else {
                            format!("{cname} ({cunit})")
                        }),
                );
            }
            row
        });

        let bounds_cell: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
        let b_down = bounds_cell.clone();
        let b_move = bounds_cell.clone();
        let pts_hover = pts.clone();
        let pts_paint = pts.clone();

        let to_plot_uv = |b: Bounds<Pixels>, pos: gpui::Point<Pixels>| -> (f32, f32) {
            let pw = (f32::from(b.size.width) - 2.0 * PLOT_PAD).max(1.0);
            let ph = (f32::from(b.size.height) - 2.0 * PLOT_PAD).max(1.0);
            let u = ((f32::from(pos.x - b.origin.x) - PLOT_PAD) / pw).clamp(0.0, 1.0);
            let v = ((f32::from(pos.y - b.origin.y) - PLOT_PAD) / ph).clamp(0.0, 1.0);
            (u, v)
        };

        let mut plot_canvas = div()
            .id(("xplot-canvas-host", tab_id))
            .flex_1()
            .h_full()
            .relative()
            .rounded(px(8.))
            .bg(c(0x0c111a))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .overflow_hidden()
            .cursor_crosshair()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    this.xplot_picker_axis = None;
                    let (u, v) = to_plot_uv(b_down.get(), ev.position);
                    this.xplot_dragging = true;
                    this.xplot_brush = Some((u, v, u, v));
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                let (u, v) = to_plot_uv(b_move.get(), ev.position);
                if this.xplot_dragging {
                    if ev.pressed_button != Some(MouseButton::Left) {
                        // Mouse was released outside the canvas — clear sticky drag!
                        this.xplot_dragging = false;
                        cx.notify();
                        return;
                    }
                    if let Some((u0, v0, _, _)) = this.xplot_brush {
                        this.xplot_brush = Some((u0, v0, u, v));
                        cx.notify();
                    }
                    return;
                }
                // Hover nearest scatter point readout
                let mut best: Option<(f32, &str, f32, f32, f32)> = None;
                for (x, y, z, _, wn) in &pts_hover {
                    let pu = (*x - xmin) / xspan;
                    let pv = 1.0 - (*y - ymin) / yspan;
                    let d2 = (pu - u).powi(2) + (pv - v).powi(2);
                    if d2 < 0.0018 && best.is_none_or(|b| d2 < b.0) {
                        best = Some((d2, wn.as_str(), *x, *y, *z));
                    }
                }
                let next_hover = best.map(|(_, wn, x, y, z)| (wn.to_string(), x, y, z));
                if this.xplot_hover != next_hover {
                    this.xplot_hover = next_hover;
                    cx.notify();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    this.xplot_dragging = false;
                    cx.notify();
                }),
            )
            .child(
                canvas(
                    move |bounds, _, _| {
                        bounds_cell.set(bounds);
                    },
                    move |bounds, _, window, _| {
                        let ox = f32::from(bounds.origin.x);
                        let oy = f32::from(bounds.origin.y);
                        let w = f32::from(bounds.size.width).max(1.0);
                        let h = f32::from(bounds.size.height).max(1.0);
                        let pw = (w - 2.0 * PLOT_PAD).max(1.0);
                        let ph = (h - 2.0 * PLOT_PAD).max(1.0);

                        // Subtle 4x4 grid lines aligned to PLOT_PAD
                        for k in 0..=4 {
                            let f = k as f32 * 0.25;
                            let col = if k == 0 || k == 4 {
                                rgba(0x47556966)
                            } else {
                                rgba(0x33415544)
                            };
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(ox + PLOT_PAD + f * pw), px(oy + PLOT_PAD)),
                                    gpui::size(px(1.), px(ph)),
                                ),
                                col,
                            ));
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(ox + PLOT_PAD), px(oy + PLOT_PAD + f * ph)),
                                    gpui::size(px(pw), px(1.)),
                                ),
                                col,
                            ));
                        }

                        // Scatter points using exact PLOT_PAD coordinate system
                        for &(x, y, _, col, _) in &pts_paint {
                            let u = (x - xmin) / xspan;
                            let v = 1.0 - (y - ymin) / yspan;
                            let px_x = ox + PLOT_PAD + u * pw;
                            let px_y = oy + PLOT_PAD + v * ph;
                            let in_brush = if let Some((u0, v0, u1, v1)) = brush {
                                let (ul, uh) = (u0.min(u1), u0.max(u1));
                                let (vl, vh) = (v0.min(v1), v0.max(v1));
                                u >= ul && u <= uh && v >= vl && v <= vh
                            } else {
                                false
                            };
                            let (sz, draw_col) = if in_brush {
                                (6.0, 0xfbbf24)
                            } else {
                                (4.5, col)
                            };
                            window.paint_quad(
                                gpui::fill(
                                    Bounds::new(
                                        point(px(px_x - sz * 0.5), px(px_y - sz * 0.5)),
                                        gpui::size(px(sz), px(sz)),
                                    ),
                                    rgb(draw_col),
                                )
                                .corner_radii(px(sz * 0.5)),
                            );
                        }

                        // Brush rectangle overlay aligned to exact same PLOT_PAD box!
                        if let Some((u0, v0, u1, v1)) = brush {
                            let x0 = ox + PLOT_PAD + u0.min(u1) * pw;
                            let y0 = oy + PLOT_PAD + v0.min(v1) * ph;
                            let bw = ((u1 - u0).abs() * pw).max(2.0);
                            let bh = ((v1 - v0).abs() * ph).max(2.0);
                            window.paint_quad(gpui::fill(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw), px(bh))),
                                rgba(0xfbbf2428),
                            ));
                        }
                    },
                )
                .size_full(),
            );

        // Well color legend overlay (top-right inside plot canvas)
        if !legend_wells.is_empty() {
            let mut legend = div()
                .absolute()
                .top(px(8.))
                .right(px(10.))
                .px(px(8.))
                .py(px(5.))
                .rounded(px(6.))
                .bg(rgba(0x0b0e14cc))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .gap(px(8.));
            for (wn, col) in legend_wells {
                legend = legend.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(rgb(col)))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child(wn),
                        ),
                );
            }
            plot_canvas = plot_canvas.child(legend);
        }

        // Empty state card when no overlapping curve samples exist
        if pts.is_empty() {
            plot_canvas = plot_canvas.child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .px(px(16.))
                            .py(px(12.))
                            .rounded(px(8.))
                            .bg(c(BG_CARD))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!(
                                "No overlapping samples for {x_name} vs {y_name} — pick different curves or check wells in Input Tree."
                            )),
                    ),
            );
        }

        // Left Y-axis ruler & Bottom X-axis ruler with numeric ticks + units
        let mut y_axis = div()
            .w(px(58.))
            .h_full()
            .py(px(PLOT_PAD))
            .pr(px(5.))
            .flex()
            .flex_col()
            .justify_between()
            .items_end()
            .text_size(px(9.5))
            .text_color(c(TEXT_MUTED));
        for i in 0..5 {
            let f = 1.0 - (i as f32 / 4.0);
            let val = ymin + f * yspan;
            y_axis = y_axis.child(div().child(if i == 0 && !y_unit.is_empty() {
                format!("{val:.1} {y_unit}")
            } else {
                format!("{val:.1}")
            }));
        }

        let mut x_axis = div()
            .h(px(22.))
            .w_full()
            .pl(px(58. + PLOT_PAD))
            .pr(px(PLOT_PAD))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(9.5))
            .text_color(c(TEXT_MUTED));
        for i in 0..5 {
            let f = i as f32 / 4.0;
            let val = xmin + f * xspan;
            x_axis = x_axis.child(div().child(if i == 2 {
                if x_unit.is_empty() {
                    format!("{x_name}: {val:.1}")
                } else {
                    format!("{x_name} ({x_unit}): {val:.1}")
                }
            } else {
                format!("{val:.1}")
            }));
        }

        let hover_text = if let Some((ref wn, hx, hy, hz)) = self.xplot_hover {
            format!("{wn} · {x_name}={hx:.2} · {y_name}={hy:.2} · Z={hz:.0}")
        } else {
            "Drag on scatter plot to brush cluster".to_string()
        };

        let stats_bar = div()
            .h(px(26.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(10.5))
            .text_color(c(TEXT_SECONDARY))
            .child(cluster_summary)
            .child(div().text_color(c(TEXT_MUTED)).child(hover_text));

        let mut outer = div()
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header);
        if let Some(strip) = picker_strip {
            outer = outer.child(strip);
        }
        outer
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .child(
                        div()
                            .flex_1()
                            .w_full()
                            .flex()
                            .flex_row()
                            .overflow_hidden()
                            .child(y_axis)
                            .child(plot_canvas),
                    )
                    .child(x_axis),
            )
            .child(stats_bar)
            .into_any_element()
    }

    /// Execute Horizon, Well-Tie, and RGT Geoscientific Oracles asynchronously via the unified
    /// [`seis_runtime::JobManager`] (`seis.qc.verify_horizon`, `seis.qc.verify_well_tie`,
    /// `seis.qc.verify_rgt`) on the `InteractiveFast` lane.
    pub fn run_all_geoscientific_oracles(&mut self, cx: &mut Context<Self>) {
        let mut launched = 0usize;
        if let Some(h) = self.horizons.get(self.active_horizon) {
            let hname = h.name.clone();
            let req = seis_runtime::OperatorRequest::new("seis.qc.verify_horizon")
                .with_params(
                    seis_ops::ParamMap::new()
                        .with("horizon_name", seis_ops::ParamValue::String(hname.clone())),
                )
                .with_backend_policy(self.op_backend_policy);
            if self
                .submit_operator_job(
                    req,
                    seis_runtime::JobOrigin::UserUi,
                    None,
                    Some(format!("Horizon Oracle QC ({hname})")),
                    cx,
                )
                .is_ok()
            {
                launched += 1;
            }
        }
        if let Some(w) = self.wells.get(self.active_well) {
            let wname = w.name.clone();
            let req = seis_runtime::OperatorRequest::new("seis.qc.verify_well_tie")
                .with_params(
                    seis_ops::ParamMap::new()
                        .with("well_name", seis_ops::ParamValue::String(wname.clone()))
                        .with(
                            "wavelet_hz",
                            seis_ops::ParamValue::Float(self.log_wavelet_hz),
                        ),
                )
                .with_backend_policy(self.op_backend_policy);
            if self
                .submit_operator_job(
                    req,
                    seis_runtime::JobOrigin::UserUi,
                    None,
                    Some(format!("Well-Tie Oracle QC ({wname})")),
                    cx,
                )
                .is_ok()
            {
                launched += 1;
            }
        }
        if let Some(rgt_e) = self.active_rgt_entry() {
            let rgt_id = rgt_e.meta.id.0;
            let rgt_name = rgt_e.meta.name.clone();
            let req = seis_runtime::OperatorRequest::new("seis.qc.verify_rgt")
                .with_input("rgt", seis_runtime::InputBinding::Volume { id: rgt_id })
                .with_backend_policy(self.op_backend_policy);
            if self
                .submit_operator_job(
                    req,
                    seis_runtime::JobOrigin::UserUi,
                    None,
                    Some(format!("RGT Oracle QC ({rgt_name})")),
                    cx,
                )
                .is_ok()
            {
                launched += 1;
            }
        }
        if launched == 0 {
            self.push_toast(
                crate::state::ToastLevel::Info,
                "No active horizon, well, or RGT volume available for Oracle QC",
            );
        } else {
            self.status_msg = format!("Running {launched} Geoscientific Oracle QC job(s)...");
        }
    }

    /// Extract ranked 3D amplitude/attribute bright-spot geobodies asynchronously via
    /// `seis.detect.extract_geobodies` on the unified [`seis_runtime::JobManager`].
    pub fn extract_bright_spot_geobodies_async(
        &mut self,
        _window: &mut gpui::Window,
        cx: &mut Context<Self>,
    ) {
        let entry = self.volumes.active().clone();
        let vol_id = entry.meta.id.0;
        let stats = entry.meta.stats;
        let use_abs = entry.meta.role.is_symmetric();
        let vol_name = entry.meta.name.clone();
        let thr = if use_abs {
            (stats.p98_abs * 1.15).max(stats.rms * 2.4)
        } else {
            stats.min + (stats.max - stats.min) * 0.72
        };
        let params = seis_ops::ParamMap::new()
            .with("threshold", seis_ops::ParamValue::Float(thr))
            .with("use_abs", seis_ops::ParamValue::Bool(use_abs))
            .with("min_voxels", seis_ops::ParamValue::Int(20))
            .with("max_bodies", seis_ops::ParamValue::Int(8))
            .with("replace_existing", seis_ops::ParamValue::Bool(true));
        let req = seis_runtime::OperatorRequest::new("seis.detect.extract_geobodies")
            .with_input("seismic", seis_runtime::InputBinding::Volume { id: vol_id })
            .with_params(params)
            .with_backend_policy(self.op_backend_policy);
        if let Err(err) = self.submit_operator_job(
            req,
            seis_runtime::JobOrigin::UserUi,
            None,
            Some(format!("Extracting 3D geobodies from {vol_name}")),
            cx,
        ) {
            self.push_toast(
                crate::state::ToastLevel::Error,
                format!("Geobody extraction failed: {err}"),
            );
        }
    }

    /// Extract ranked 3D amplitude/attribute bright-spot geobodies from the active volume.
    #[allow(dead_code)]
    pub fn extract_bright_spot_geobodies(&mut self) {
        let survey = self.volume.survey().clone();
        let entry = self.volumes.active().clone();
        let ctx_dummy = seis_ops::ExecContext::default();
        let Ok(recon) = seis_runtime::read_recon_volume(
            entry.store.as_ref(),
            &survey,
            4_200_000,
            &ctx_dummy,
        ) else {
            return;
        };
        let stats = entry.meta.stats;
        let use_abs = entry.meta.role.is_symmetric();
        let thr = if use_abs {
            (stats.p98_abs * 1.15).max(stats.rms * 2.4)
        } else {
            stats.min + (stats.max - stats.min) * 0.72
        };
        let mut bodies = extract_geobodies(
            &recon.brick,
            &recon.survey,
            thr,
            use_abs,
            20,
            8,
            format!("{} threshold={:.2}", entry.meta.name, thr),
        );
        if recon.strides != [1, 1, 1] {
            let lim = [
                survey.n_il().saturating_sub(1),
                survey.n_xl().saturating_sub(1),
                survey.n_z().saturating_sub(1),
            ];
            for gb in &mut bodies {
                for k in 0..3 {
                    gb.bbox_min[k] = (gb.bbox_min[k] * recon.strides[k]).min(lim[k]);
                    gb.bbox_max[k] = (gb.bbox_max[k] * recon.strides[k]
                        + recon.strides[k].saturating_sub(1))
                    .min(lim[k]);
                    gb.centroid_grid[k] =
                        (gb.centroid_grid[k] * recon.strides[k] as f32).min(lim[k] as f32);
                }
                for v in &mut gb.voxels {
                    v[0] = ((v[0] as usize * recon.strides[0]).min(lim[0])) as u32;
                    v[1] = ((v[1] as usize * recon.strides[1]).min(lim[1])) as u32;
                    v[2] = ((v[2] as usize * recon.strides[2]).min(lim[2])) as u32;
                }
            }
        }
        let n = bodies.len();
        let top_grv = bodies
            .first()
            .map(|b| b.gross_rock_volume_m3 / 1e6)
            .unwrap_or(0.0);
        self.geobodies = bodies;
        self.normalize_all_window_vis();
        self.dirty_interp = true;
        self.dirty_frame = true;
        self.status_msg = format!(
            "Extracted {n} 3D geobodies (largest {:.2}M m³) from {}",
            top_grv, entry.meta.name
        );
    }
}

fn rgb_hex(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}
