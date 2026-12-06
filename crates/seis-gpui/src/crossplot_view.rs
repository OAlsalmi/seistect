use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    AnyElement, Bounds, Context, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, Styled, canvas, div, point, px, rgb, rgba,
};
use seis_core::TrcKeyZSampling;
use seis_interp::{
    compute_well_tie_oracle, extract_geobodies, verify_horizon_oracle, verify_rgt_oracle,
};
use seis_io::VolumeRole;

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_WELL, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER,
    BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

const ACCENT_XPLOT: u32 = 0xf472b6;

impl SeisWorkstation {
    /// Interactive Rock-Physics Crossplot Window (`X-Curve` vs `Y-Curve` across checked wells)
    /// with interactive rectangular cluster brushing + live Geoscientific Oracles & Geobody QC bar.
    pub fn render_crossplot_view(&mut self, tab_idx: usize, cx: &mut Context<Self>) -> AnyElement {
        let tab_vis = self.viz_tabs.get(tab_idx).map(|t| t.vis.clone());

        // Collect all unique curve mnemonics across wells
        let mut curve_names: Vec<String> = Vec::new();
        for w in &self.wells {
            for log in &w.logs {
                if !curve_names.iter().any(|n| n.eq_ignore_ascii_case(&log.name)) {
                    curve_names.push(log.name.clone());
                }
            }
        }
        if curve_names.is_empty() {
            curve_names.push("GR".into());
            curve_names.push("RHOB".into());
        }
        if self.xplot_x_curve.is_empty() {
            self.xplot_x_curve = curve_names[0].clone();
        }
        if self.xplot_y_curve.is_empty() {
            self.xplot_y_curve = curve_names
                .get(1)
                .cloned()
                .unwrap_or_else(|| curve_names[0].clone());
        }

        let x_name = self.xplot_x_curve.clone();
        let y_name = self.xplot_y_curve.clone();

        // Gather (x, y, z, color_hex) points from checked wells (or all wells if none checked)
        let mut pts: Vec<(f32, f32, f32, u32)> = Vec::new();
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
            let n = cx_log.values.len().min(cy_log.values.len()).min(w.z_values.len());
            let stride = (n / 350).max(1);
            for i in (0..n).step_by(stride) {
                let xv = cx_log.values[i];
                let yv = cy_log.values[i];
                let zv = w.z_values[i];
                if xv.is_finite() && yv.is_finite() && zv.is_finite() {
                    pts.push((xv, yv, zv, col));
                }
            }
        }

        let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut ymin, mut ymax) = (f32::INFINITY, f32::NEG_INFINITY);
        for &(x, y, _, _) in &pts {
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

        // Compute brushed cluster statistics
        let brush = self.xplot_brush;
        let mut sel_cnt = 0usize;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut syy = 0.0f64;
        let mut sxy = 0.0f64;
        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;

        for &(x, y, z, _) in &pts {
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
        let cluster_summary = if sel_cnt >= 2 {
            let nf = sel_cnt as f64;
            let mx = sx / nf;
            let my = sy / nf;
            let cov = sxy / nf - mx * my;
            let vx = (sxx / nf - mx * mx).max(1e-12);
            let vy = (syy / nf - my * my).max(1e-12);
            let r = (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0);
            let tag = if brush.is_some() { "Brushed Cluster" } else { "All Samples" };
            format!(
                "{tag}: n={sel_cnt} · {x_name} μ={mx:.2} · {y_name} μ={my:.2} · r={r:+.2} · Z=[{z_lo:.0}..{z_hi:.0}]"
            )
        } else {
            format!("Samples: {} · Drag on plot to brush a rock-physics cluster", pts.len())
        };

        // Top toolbar: X-axis curve cycle, Y-axis curve cycle, Clear Brush, Run Oracles, Extract Geobodies
        let next_x = next_in_cycle(&curve_names, &x_name);
        let next_y = next_in_cycle(&curve_names, &y_name);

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
                            .id("xplot-x-btn")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.xplot_x_curve = next_x.clone();
                                    this.xplot_brush = None;
                                    cx.notify();
                                }),
                            )
                            .child(format!("X: {x_name} ▾")),
                    )
                    .child(
                        div()
                            .id("xplot-y-btn")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.xplot_y_curve = next_y.clone();
                                    this.xplot_brush = None;
                                    cx.notify();
                                }),
                            )
                            .child(format!("Y: {y_name} ▾")),
                    )
                    .child(
                        div()
                            .id("xplot-clear-brush")
                            .px(px(6.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.xplot_brush = None;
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
                            .id("xplot-run-oracles")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(ACCENT_BLUE))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.run_all_geoscientific_oracles();
                                    cx.notify();
                                }),
                            )
                            .child("Run Oracles QC"),
                    )
                    .child(
                        div()
                            .id("xplot-extract-gb")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_HORIZON))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.extract_bright_spot_geobodies();
                                    cx.notify();
                                }),
                            )
                            .child("+ Extract Geobodies"),
                    )
                    .child(
                        div()
                            .id("xplot-close")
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

        let bounds_cell: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
        let b_down = bounds_cell.clone();
        let b_move = bounds_cell.clone();

        let plot_canvas = div()
            .id("xplot-canvas-host")
            .flex_1()
            .w_full()
            .m(px(12.))
            .rounded(px(8.))
            .bg(c(0x0c111a))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    let b = b_down.get();
                    let w = f32::from(b.size.width).max(1.0);
                    let h = f32::from(b.size.height).max(1.0);
                    let u = (f32::from(ev.position.x - b.origin.x) / w).clamp(0.0, 1.0);
                    let v = (f32::from(ev.position.y - b.origin.y) / h).clamp(0.0, 1.0);
                    this.xplot_dragging = true;
                    this.xplot_brush = Some((u, v, u, v));
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                if !this.xplot_dragging {
                    return;
                }
                let b = b_move.get();
                let w = f32::from(b.size.width).max(1.0);
                let h = f32::from(b.size.height).max(1.0);
                let u = (f32::from(ev.position.x - b.origin.x) / w).clamp(0.0, 1.0);
                let v = (f32::from(ev.position.y - b.origin.y) / h).clamp(0.0, 1.0);
                if let Some((u0, v0, _, _)) = this.xplot_brush {
                    this.xplot_brush = Some((u0, v0, u, v));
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

                        // Subtle 4x4 grid lines
                        for k in 1..4 {
                            let f = k as f32 * 0.25;
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(ox + f * w), px(oy)),
                                    gpui::size(px(1.), px(h)),
                                ),
                                rgba(0x33415555),
                            ));
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(ox), px(oy + f * h)),
                                    gpui::size(px(w), px(1.)),
                                ),
                                rgba(0x33415555),
                            ));
                        }

                        // Scatter points
                        for &(x, y, _, col) in &pts {
                            let u = (x - xmin) / xspan;
                            let v = 1.0 - (y - ymin) / yspan;
                            let px_x = ox + 14.0 + u * (w - 28.0);
                            let px_y = oy + 14.0 + v * (h - 28.0);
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

                        // Brush rectangle overlay
                        if let Some((u0, v0, u1, v1)) = brush {
                            let x0 = ox + u0.min(u1) * w;
                            let y0 = oy + v0.min(v1) * h;
                            let bw = ((u1 - u0).abs() * w).max(2.0);
                            let bh = ((v1 - v0).abs() * h).max(2.0);
                            window.paint_quad(gpui::fill(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw), px(bh))),
                                rgba(0xfbbf2428),
                            ));
                        }
                    },
                )
                .size_full(),
            );

        // Live Geoscientific Oracles QC Strip
        let oracle_strip = div()
            .px(px(12.))
            .py(px(8.))
            .mx(px(12.))
            .mb(px(8.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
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
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child("Geoscientific Oracles & Geobody QC"),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(cluster_summary),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .text_size(px(10.))
                    .child(if let Some(hr) = &self.last_horizon_oracle {
                        div()
                            .text_color(if hr.passed { c(0x34d399) } else { c(0xfbbf24) })
                            .child(format!(
                                "Horizon '{}': {} · score {:.0}% · corr {:.2} · cov {:.0}% · misties {}",
                                hr.horizon_name,
                                if hr.passed { "PASS" } else { "WARN" },
                                hr.quality_score * 100.0,
                                hr.mean_neighbor_corr,
                                hr.coverage_pct,
                                hr.well_misties.len()
                            ))
                    } else {
                        div()
                            .text_color(c(TEXT_MUTED))
                            .child("Click 'Run Oracles QC' to verify Horizon consistency, Well-Tie correlation, and RGT monotonicity")
                    })
                    .child(if let Some(wt) = &self.last_well_tie_oracle {
                        div()
                            .text_color(if wt.passed { c(0x34d399) } else { c(0xfbbf24) })
                            .child(format!(
                                "Well-Tie '{}': |r|={:.2} (lag {:+} samp)",
                                wt.well_name, wt.best_corr, wt.best_lag_samples
                            ))
                    } else {
                        div()
                    })
                    .child(
                        div()
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("Geobodies: {}", self.geobodies.len())),
                    ),
            );

        let _ = (ACCENT_WELL, ACCENT_ZSLICE);
        div()
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .child(plot_canvas)
            .child(oracle_strip)
            .into_any_element()
    }

    /// Execute Horizon, Well-Tie, and RGT Geoscientific Oracles on the live workspace.
    pub fn run_all_geoscientific_oracles(&mut self) {
        let survey = self.volume.survey().clone();
        let raw_entry = self.volumes.primary_raw().clone();
        let raw_brick = raw_entry.store.read_brick(TrcKeyZSampling::full(&survey));

        if let Some(h) = self.horizons.get(self.active_horizon) {
            let rep = verify_horizon_oracle(h, &raw_brick, &survey, &self.wells, &self.horizons);
            self.last_horizon_oracle = Some(rep);
        }
        if let Some(w) = self.wells.get(self.active_well) {
            let tie = compute_well_tie_oracle(w, &raw_brick, &survey, 28.0);
            self.last_well_tie_oracle = Some(tie);
        }
        if let Some(rgt_e) = self.volumes.get_by_role(VolumeRole::RelativeGeologicTime) {
            let rgt_brick = rgt_e.store.read_brick(TrcKeyZSampling::full(&survey));
            self.last_rgt_oracle = Some(verify_rgt_oracle(&rgt_brick, &self.horizons, &survey));
        }

        let h_str = self
            .last_horizon_oracle
            .as_ref()
            .map(|r| format!("Hor {:.0}%", r.quality_score * 100.0))
            .unwrap_or_default();
        let w_str = self
            .last_well_tie_oracle
            .as_ref()
            .map(|r| format!("Tie |r|={:.2}", r.best_corr))
            .unwrap_or_default();
        self.status_msg = format!("Oracles QC complete · {h_str} · {w_str}");
    }

    /// Extract ranked 3D amplitude/attribute bright-spot geobodies from the active volume.
    pub fn extract_bright_spot_geobodies(&mut self) {
        let survey = self.volume.survey().clone();
        let entry = self.volumes.active().clone();
        let brick = entry.store.read_brick(TrcKeyZSampling::full(&survey));
        let stats = entry.meta.stats;
        let use_abs = entry.meta.role.is_symmetric();
        let thr = if use_abs {
            (stats.p98_abs * 1.15).max(stats.rms * 2.4)
        } else {
            stats.min + (stats.max - stats.min) * 0.72
        };
        let bodies = extract_geobodies(
            &brick,
            &survey,
            thr,
            use_abs,
            20,
            8,
            format!("{} threshold={:.2}", entry.meta.name, thr),
        );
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

fn next_in_cycle(list: &[String], current: &str) -> String {
    if list.is_empty() {
        return current.to_string();
    }
    let pos = list
        .iter()
        .position(|s| s.eq_ignore_ascii_case(current))
        .unwrap_or(0);
    list[(pos + 1) % list.len()].clone()
}

fn rgb_hex(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}
