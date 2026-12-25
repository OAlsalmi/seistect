use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    AnyElement, Bounds, Context, Corners, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, ScrollDelta,
    ScrollWheelEvent, Styled, Window, canvas, div, point, px, rgb,
};
use image::RgbaImage;
use seis_core::{ColorMapper, ColormapPreset, SliceAxis};

use crate::icons::{Icon, icon};
use crate::state::{RibbonTab, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_INLINE, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER,
    BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{icon_action_button, step_btn};

/// Fast single-slice Chronostratigraphic Wheeler mapping directly from two 2D slices
/// (Raw + RGT) using continuous per-trace linear interpolation in RGT space:
/// - Eliminates forward-splatting Moiré / fake contour bands whenever `d(RGT)/dz > bin_step`,
/// - Preserves genuine unconformity / erosion hiatus gaps where `ΔRGT` jumps sharply.
fn build_wheeler_from_slices(
    raw_slice: &seis_core::SliceData,
    rgt_slice: &seis_core::SliceData,
    n_geo_time: usize,
) -> (usize, usize, Vec<f32>, f32, f32, f32) {
    let width = raw_slice.width.min(rgt_slice.width).max(1);
    let height = raw_slice.height.min(rgt_slice.height).max(1);
    let n_gt = n_geo_time.max(8);

    let (mut rgt_min, mut rgt_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &rgt_slice.values {
        if v.is_finite() {
            rgt_min = rgt_min.min(v);
            rgt_max = rgt_max.max(v);
        }
    }
    if !rgt_min.is_finite() || (rgt_max - rgt_min).abs() < 1e-6 {
        rgt_min = 0.0;
        rgt_max = 1.0;
    }
    let span = (rgt_max - rgt_min).max(1e-6);
    let n_gt_m1 = (n_gt - 1) as f32;
    let bin_step = span / n_gt_m1.max(1.0);

    // Estimate median positive vertical RGT step across the slice to distinguish
    // normal continuous deposition from genuine unconformity / erosion hiatus jumps.
    let mut pos_steps: Vec<f32> = Vec::with_capacity(4096);
    let x_step = (width / 64).max(1);
    let z_step = (height / 64).max(1);
    for x in (0..width).step_by(x_step) {
        for z in (0..height.saturating_sub(1)).step_by(z_step) {
            let r0 = rgt_slice.values[z * rgt_slice.width + x];
            let r1 = rgt_slice.values[(z + 1) * rgt_slice.width + x];
            if r0.is_finite() && r1.is_finite() {
                let d = r1 - r0;
                if d > 1e-6 {
                    pos_steps.push(d);
                }
            }
        }
    }
    let median_drgt = if pos_steps.is_empty() {
        bin_step
    } else {
        let mid = pos_steps.len() / 2;
        pos_steps.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        pos_steps[mid].max(1e-6)
    };
    let hiatus_jump = (median_drgt * 4.5).max(bin_step * 4.5);

    let mut sums = vec![0.0f32; n_gt * width];
    let mut counts = vec![0u32; n_gt * width];

    for x in 0..width {
        if height == 1 {
            let amp = raw_slice.values[x];
            let rgt = rgt_slice.values[x];
            if amp.is_finite() && rgt.is_finite() {
                let gt = (((rgt - rgt_min) / span).clamp(0.0, 1.0) * n_gt_m1).round() as usize;
                let dst = gt.min(n_gt - 1) * width + x;
                sums[dst] += amp;
                counts[dst] += 1;
            }
            continue;
        }
        for z in 0..(height - 1) {
            let a0 = raw_slice.values[z * raw_slice.width + x];
            let a1 = raw_slice.values[(z + 1) * raw_slice.width + x];
            let r0 = rgt_slice.values[z * rgt_slice.width + x];
            let r1 = rgt_slice.values[(z + 1) * rgt_slice.width + x];
            if !a0.is_finite() || !a1.is_finite() || !r0.is_finite() || !r1.is_finite() {
                continue;
            }
            let dr = r1 - r0;
            let g0 = (((r0 - rgt_min) / span).clamp(0.0, 1.0)) * n_gt_m1;
            let g1 = (((r1 - rgt_min) / span).clamp(0.0, 1.0)) * n_gt_m1;
            if dr > 0.0 && dr <= hiatus_jump {
                // Continuous deposition: linearly interpolate across every integer RGT bin spanned
                let lo = (g0.ceil() as isize).clamp(0, (n_gt - 1) as isize) as usize;
                let hi = (g1.floor() as isize).clamp(0, (n_gt - 1) as isize) as usize;
                let dg = (g1 - g0).max(1e-6);
                if lo <= hi {
                    for gt in lo..=hi {
                        let t = ((gt as f32 - g0) / dg).clamp(0.0, 1.0);
                        let dst = gt * width + x;
                        sums[dst] += a0 + t * (a1 - a0);
                        counts[dst] += 1;
                    }
                } else {
                    // Sub-bin condensed segment: accumulate into nearest bin
                    let gt = (0.5 * (g0 + g1)).round().clamp(0.0, n_gt_m1) as usize;
                    let dst = gt * width + x;
                    sums[dst] += 0.5 * (a0 + a1);
                    counts[dst] += 1;
                }
            } else {
                // Genuine unconformity / hiatus jump or zero-thickness pinchout: stamp endpoints only
                let gt0 = g0.round().clamp(0.0, n_gt_m1) as usize;
                let dst0 = gt0 * width + x;
                sums[dst0] += a0;
                counts[dst0] += 1;
                if z + 1 == height - 1 {
                    let gt1 = g1.round().clamp(0.0, n_gt_m1) as usize;
                    let dst1 = gt1 * width + x;
                    sums[dst1] += a1;
                    counts[dst1] += 1;
                }
            }
        }
    }

    let mut values = vec![f32::NAN; n_gt * width];
    let mut empty = 0usize;
    for i in 0..values.len() {
        if counts[i] > 0 {
            values[i] = sums[i] / counts[i] as f32;
        } else {
            empty += 1;
        }
    }
    let hiatus_pct = (empty as f32 / values.len().max(1) as f32) * 100.0;
    (width, n_gt, values, rgt_min, rgt_max, hiatus_pct)
}

impl SeisWorkstation {
    /// Interactive Chronostratigraphic Wheeler Diagram Window (Geologic Time vs. Space).
    /// Reads only the active 2D slice of Raw + RGT (instantaneous scrubbing), renders vertical
    /// RGT chronostratigraphic axes, horizontal IL/XL ticks, hover readout, and zoom/slice controls.
    pub fn render_wheeler_view(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (tab_id, axis, zoom_2d, pan_2d) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                let ax = if t.section_axis == SliceAxis::Crossline {
                    SliceAxis::Crossline
                } else {
                    SliceAxis::Inline
                };
                (t.id as usize, ax, t.zoom_2d.clamp(1.0, 8.0), t.pan_2d)
            })
            .unwrap_or((tab_idx, SliceAxis::Inline, 1.0, [0.0, 0.0]));

        let survey = self.volume.survey().clone();
        let slice_idx = self.slice_index(axis);

        let rgt_entry = self.active_rgt_entry().cloned();
        let has_rgt = rgt_entry.is_some();

        let cmap_tag = (match self.wheeler_cmap {
            ColormapPreset::ArStandard => 0u8,
            ColormapPreset::SeismicRwb => 1u8,
            ColormapPreset::SeismicBwr => 2u8,
            ColormapPreset::Grayscale => 3u8,
            ColormapPreset::Turbo => 4u8,
            _ => 5u8,
        }) | if self.primary_mapper.reverse { 0x80 } else { 0 };

        let is_active_tab = tab_idx == self.active_viz_tab;
        let tab_id_u64 = tab_id as u64;
        let (wheeler_img, hiatus_pct, rgt_span_label, rgt_min, rgt_max) =
            if let Some(rgt_e) = rgt_entry {
                let raw_e = self.volumes.primary_raw().clone();
                let key = (axis, slice_idx, raw_e.meta.id.0, rgt_e.meta.id.0, cmap_tag);
                let cache_hit = self
                    .tab_caches
                    .get(&tab_id_u64)
                    .is_some_and(|c| c.wheeler_cache_key == Some(key) && c.wheeler_image.is_some());
                if !cache_hit {
                    if let Some(old) = self.tab_cache_mut(tab_id_u64).wheeler_image.take() {
                        window.drop_image(old).ok();
                    }
                    let raw_sl = raw_e.store.read_slice(axis, slice_idx);
                    let rgt_sl = rgt_e.store.read_slice(axis, slice_idx);
                    let (w, n_gt, vals, rmin, rmax, hpct) =
                        build_wheeler_from_slices(&raw_sl, &rgt_sl, survey.n_z());
                    let st = raw_e.meta.stats;
                    let clip_b = ColorMapper::recommended_symmetric_clip(st.rms, st.p98_abs);
                    let mapper = ColorMapper {
                        preset: self.wheeler_cmap,
                        clip_min: -clip_b,
                        clip_max: clip_b,
                        symmetric: true,
                        reverse: self.primary_mapper.reverse,
                        opacity: 1.0,
                        gain_softness: if self.wheeler_cmap == ColormapPreset::ArStandard {
                            0.0
                        } else {
                            0.30
                        },
                    };
                    let rgba = {
                        use rayon::prelude::*;
                        let mut lut = mapper.build_lut_256();
                        let op = mapper.opacity.clamp(0.0, 1.0);
                        for px in &mut lut {
                            px[3] = ((px[3] as f32) * op).round() as u8;
                        }
                        let mut raw = vec![0u8; w * n_gt * 4];
                        raw.par_chunks_mut(w * 4)
                            .enumerate()
                            .for_each(|(gt, row_bytes)| {
                                let row_off = gt * w;
                                for x in 0..w {
                                    let v = vals[row_off + x];
                                    let px_rgba = if v.is_finite() {
                                        let t = mapper.normalize_value(v);
                                        lut[((t * 255.0).round() as usize).min(255)]
                                    } else if (x + gt) % 6 == 0 {
                                        [28, 36, 48, 255]
                                    } else {
                                        [14, 18, 26, 255]
                                    };
                                    let o = x * 4;
                                    row_bytes[o..o + 4].copy_from_slice(&px_rgba);
                                }
                            });
                        RgbaImage::from_raw(w as u32, n_gt as u32, raw)
                            .unwrap_or_else(|| RgbaImage::new(w as u32, n_gt as u32))
                    };
                    let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
                    let rgt_lbl = seis_io::flattening_set_short_label(&rgt_e.meta.name);
                    let rgt_phys = seis_interp::detect_rgt_is_physical(
                        rmin,
                        rmax,
                        &survey,
                        seis_interp::RgtUnitsMode::Auto,
                    );
                    let unit_lbl = if rgt_phys {
                        survey.z_domain.unit_label()
                    } else {
                        "idx"
                    };
                    let span_lbl = format!("{rgt_lbl} · RGT {:.0}..{:.0} {unit_lbl}", rmin, rmax);
                    let values_tuple = (w, n_gt, vals, rmin, rmax);
                    let cache = self.tab_cache_mut(tab_id_u64);
                    cache.wheeler_image = Some(ri.clone());
                    cache.wheeler_cache_key = Some(key);
                    cache.wheeler_values = Some(values_tuple.clone());
                    cache.wheeler_last_hiatus = hpct;
                    cache.wheeler_last_rgt_span = span_lbl.clone();
                    if is_active_tab {
                        self.wheeler_image = Some(ri);
                        self.wheeler_cache_key = Some(key);
                        self.wheeler_values = Some(values_tuple);
                        self.wheeler_last_hiatus = hpct;
                        self.wheeler_last_rgt_span = span_lbl;
                    }
                }
                let cache = self.tab_cache_mut(tab_id_u64);
                let (rmin, rmax) = cache
                    .wheeler_values
                    .as_ref()
                    .map(|(_, _, _, a, b)| (*a, *b))
                    .unwrap_or((survey.z.start, survey.z.stop()));
                let img_out = cache.wheeler_image.clone();
                let hpct_out = cache.wheeler_last_hiatus;
                let span_out = cache.wheeler_last_rgt_span.clone();
                if is_active_tab && let Some(ref img) = img_out {
                    self.wheeler_image = Some(img.clone());
                }
                (img_out, hpct_out, span_out, rmin, rmax)
            } else {
                (
                    None,
                    0.0,
                    "No RGT volume computed yet".to_string(),
                    survey.z.start,
                    survey.z.stop(),
                )
            };

        let axis_label = match axis {
            SliceAxis::Crossline => format!("Crossline {}", survey.crossline.value_at(slice_idx)),
            _ => format!("Inline {}", survey.inline.value_at(slice_idx)),
        };
        let next_cmap = match self.wheeler_cmap {
            ColormapPreset::ArStandard => ColormapPreset::SeismicRwb,
            ColormapPreset::SeismicRwb => ColormapPreset::Grayscale,
            ColormapPreset::Grayscale => ColormapPreset::SeismicBwr,
            ColormapPreset::SeismicBwr => ColormapPreset::Turbo,
            _ => ColormapPreset::ArStandard,
        };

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
                    .child(icon(Icon::Layers, 13.0, 0x34d399))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0x34d399))
                            .child("Wheeler Chronostrat"),
                    )
                    .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_SUBTLE)).mx(px(2.)))
                    .child(
                        div()
                            .id(("wh-il", tab_id))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if axis == SliceAxis::Inline {
                                c(ACCENT_INLINE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if axis == SliceAxis::Inline {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.section_axis = SliceAxis::Inline;
                                    }
                                    this.wheeler_cache_key = None;
                                    cx.notify();
                                }),
                            )
                            .child("Inline"),
                    )
                    .child(
                        div()
                            .id(("wh-xl", tab_id))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if axis == SliceAxis::Crossline {
                                c(ACCENT_CROSSLINE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if axis == SliceAxis::Crossline {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.section_axis = SliceAxis::Crossline;
                                    }
                                    this.wheeler_cache_key = None;
                                    cx.notify();
                                }),
                            )
                            .child("Crossline"),
                    )
                    .child(step_btn(
                        ("wh-prev", tab_id),
                        "−",
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.nudge_slice(axis, -1);
                            this.wheeler_cache_key = None;
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(axis_label),
                    )
                    .child(step_btn(
                        ("wh-next", tab_id),
                        "+",
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.nudge_slice(axis, 1);
                            this.wheeler_cache_key = None;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(if has_rgt {
                                format!("{rgt_span_label} · Hiatus: {hiatus_pct:.1}%")
                            } else {
                                rgt_span_label
                            }),
                    )
                    .child(
                        div()
                            .id(("wh-cmap", tab_id))
                            .px(px(6.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.wheeler_cmap = next_cmap;
                                    this.wheeler_cache_key = None;
                                    cx.notify();
                                }),
                            )
                            .child(self.wheeler_cmap.name()),
                    )
                    .child(
                        div()
                            .id(("wh-zoom", tab_id))
                            .px(px(6.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if zoom_2d > 1.01 {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(if zoom_2d > 1.01 {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.zoom_2d = 1.0;
                                        tab.pan_2d = [0.0, 0.0];
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(format!("{zoom_2d:.1}×")),
                    )
                    .child(
                        div()
                            .id(("wh-close", tab_id))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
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

        let body: AnyElement = if let Some(ri) = wheeler_img {
            let inv_z = 1.0 / zoom_2d;
            let u0 = pan_2d[0].clamp(0.0, 1.0 - inv_z);
            let u1 = (u0 + inv_z).min(1.0);
            let v0 = pan_2d[1].clamp(0.0, 1.0 - inv_z);
            let v1 = (v0 + inv_z).min(1.0);

            let (x_lbl, x_min, x_max) = match axis {
                SliceAxis::Crossline => {
                    ("IL", survey.inline.start as f32, survey.inline.stop as f32)
                }
                _ => (
                    "XL",
                    survey.crossline.start as f32,
                    survey.crossline.stop as f32,
                ),
            };
            let z_unit = survey.z_domain.unit_label();

            let mut top_axis = div()
                .h(px(18.))
                .w_full()
                .pl(px(54.))
                .pr(px(10.))
                .bg(c(0x0d1119))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(9.5))
                .text_color(c(TEXT_MUTED));
            for i in 0..5 {
                let u = u0 + (i as f32 / 4.0) * (u1 - u0);
                let val = x_min + u * (x_max - x_min);
                top_axis = top_axis.child(div().child(if i == 0 {
                    format!("{x_lbl} {val:.0}")
                } else {
                    format!("{val:.0}")
                }));
            }

            let mut left_rgt_axis = div()
                .w(px(54.))
                .h_full()
                .py(px(4.))
                .px(px(4.))
                .bg(c(0x0d1119))
                .border_r_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .justify_between()
                .items_end()
                .text_size(px(9.))
                .text_color(c(TEXT_MUTED));
            for i in 0..5 {
                let v = v0 + (i as f32 / 4.0) * (v1 - v0);
                let rgt_val = rgt_min + v * (rgt_max - rgt_min);
                left_rgt_axis = left_rgt_axis.child(div().child(if i == 0 {
                    format!("{rgt_val:.0} {z_unit}")
                } else {
                    format!("{rgt_val:.0}")
                }));
            }

            let bounds_cell: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
            let b_move = bounds_cell.clone();
            let b_down = bounds_cell.clone();
            let b_scroll = bounds_cell.clone();

            let hover_footer = if let Some((tr_idx, rgt_v, amp_v)) = self.wheeler_hover {
                let coord_val = match axis {
                    SliceAxis::Crossline => survey.inline.value_at(tr_idx),
                    _ => survey.crossline.value_at(tr_idx),
                };
                if amp_v.is_finite() {
                    format!(
                        "{x_lbl} {coord_val} · RGT {rgt_v:.1} {z_unit} · Amp {amp_v:+.3}   |   Scroll: Zoom · Ctrl+Scroll: Step Slice · Click: Sync Cross-Slice"
                    )
                } else {
                    format!(
                        "{x_lbl} {coord_val} · RGT {rgt_v:.1} {z_unit} · HIATUS / UNCONFORMITY GAP   |   Scroll: Zoom · Ctrl+Scroll: Step Slice"
                    )
                }
            } else {
                "Vertical Axis: Relative Geologic Time (Youngest ↑ → Oldest ↓) · Hatched dark zones = Hiatus / Erosion · Scroll: Zoom · Ctrl+Scroll: Step · R-Drag: Pan · Dbl-Click: Reset".to_string()
            };

            div()
                .flex_1()
                .w_full()
                .bg(c(0x0b0f17))
                .flex()
                .flex_col()
                .overflow_hidden()
                .child(top_axis)
                .child(
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_row()
                        .overflow_hidden()
                        .child(left_rgt_axis)
                        .child(
                            div()
                                .id(("wh-canvas", tab_id))
                                .flex_1()
                                .h_full()
                                .relative()
                                .overflow_hidden()
                                .cursor_crosshair()
                                .on_scroll_wheel(cx.listener(
                                    move |this, ev: &ScrollWheelEvent, _, cx| {
                                        let (dy_lines, dy_px) = match ev.delta {
                                            ScrollDelta::Lines(p) => (p.y, p.y * 28.0),
                                            ScrollDelta::Pixels(p) => {
                                                (f32::from(p.y) / 28.0, f32::from(p.y))
                                            }
                                        };
                                        if ev.modifiers.control || ev.modifiers.platform {
                                            let step = if matches!(ev.delta, ScrollDelta::Lines(_)) {
                                                if dy_lines.abs() > 0.01 {
                                                    if dy_lines > 0.0 { 1 } else { -1 }
                                                } else {
                                                    0
                                                }
                                            } else {
                                                this.scroll_2d_accum += dy_px;
                                                if this.scroll_2d_accum.abs() >= 24.0 {
                                                    let s =
                                                        (this.scroll_2d_accum / 24.0).trunc()
                                                            as isize;
                                                    this.scroll_2d_accum -= s as f32 * 24.0;
                                                    s
                                                } else {
                                                    0
                                                }
                                            };
                                            if step != 0 {
                                                this.nudge_slice(axis, step);
                                                this.wheeler_cache_key = None;
                                                cx.notify();
                                            }
                                            return;
                                        }
                                        let b = b_scroll.get();
                                        let bw = f32::from(b.size.width).max(1.0);
                                        let bh = f32::from(b.size.height).max(1.0);
                                        let rel_u = ((f32::from(ev.position.x - b.origin.x)) / bw)
                                            .clamp(0.0, 1.0);
                                        let rel_v = ((f32::from(ev.position.y - b.origin.y)) / bh)
                                            .clamp(0.0, 1.0);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            let old_span = 1.0 / tab.zoom_2d.max(1.0);
                                            let u = tab.pan_2d[0] + rel_u * old_span;
                                            let v = tab.pan_2d[1] + rel_v * old_span;
                                            let fac = if dy_px > 0.0 { 1.18 } else { 1.0 / 1.18 };
                                            let nz = (tab.zoom_2d * fac).clamp(1.0, 8.0);
                                            let nspan = 1.0 / nz;
                                            tab.zoom_2d = nz;
                                            tab.pan_2d[0] = (u - rel_u * nspan)
                                                .clamp(0.0, (1.0 - nspan).max(0.0));
                                            tab.pan_2d[1] = (v - rel_v * nspan)
                                                .clamp(0.0, (1.0 - nspan).max(0.0));
                                        }
                                        cx.notify();
                                    },
                                ))
                                .on_mouse_down(
                                    MouseButton::Right,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        this.focus_viz_tab(tab_idx);
                                        this.pan_2d_last_pos = Some((
                                            tab_idx,
                                            f32::from(ev.position.x),
                                            f32::from(ev.position.y),
                                        ));
                                        cx.notify();
                                    }),
                                )
                                .on_mouse_down(
                                    MouseButton::Middle,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        this.focus_viz_tab(tab_idx);
                                        this.pan_2d_last_pos = Some((
                                            tab_idx,
                                            f32::from(ev.position.x),
                                            f32::from(ev.position.y),
                                        ));
                                        cx.notify();
                                    }),
                                )
                                .on_mouse_up(
                                    MouseButton::Right,
                                    cx.listener(|this, _: &MouseUpEvent, _, _| {
                                        this.pan_2d_last_pos = None;
                                    }),
                                )
                                .on_mouse_up(
                                    MouseButton::Middle,
                                    cx.listener(|this, _: &MouseUpEvent, _, _| {
                                        this.pan_2d_last_pos = None;
                                    }),
                                )
                                .on_mouse_move(cx.listener(
                                    move |this, ev: &MouseMoveEvent, _, cx| {
                                        let b = b_move.get();
                                        let bw = f32::from(b.size.width);
                                        let bh = f32::from(b.size.height);
                                        if matches!(
                                            ev.pressed_button,
                                            Some(MouseButton::Right) | Some(MouseButton::Middle)
                                        ) {
                                            if let Some((pan_tab, lx, ly)) = this.pan_2d_last_pos
                                                && pan_tab == tab_idx
                                            {
                                                let cx_p = f32::from(ev.position.x);
                                                let cy_p = f32::from(ev.position.y);
                                                let dx = cx_p - lx;
                                                let dy = cy_p - ly;
                                                this.pan_2d_last_pos = Some((tab_idx, cx_p, cy_p));
                                                if let Some(tab) = this.viz_tabs.get_mut(tab_idx)
                                                    && tab.zoom_2d > 1.01
                                                {
                                                    let span = 1.0 / tab.zoom_2d;
                                                    tab.pan_2d[0] = (tab.pan_2d[0]
                                                        - (dx / bw.max(1.0)) * span)
                                                        .clamp(0.0, (1.0 - span).max(0.0));
                                                    tab.pan_2d[1] = (tab.pan_2d[1]
                                                        - (dy / bh.max(1.0)) * span)
                                                        .clamp(0.0, (1.0 - span).max(0.0));
                                                    cx.notify();
                                                }
                                                return;
                                            }
                                        } else if this.pan_2d_last_pos.is_some() {
                                            this.pan_2d_last_pos = None;
                                        }
                                        if bw < 8.0 || bh < 8.0 {
                                            return;
                                        }
                                        let ru = ((f32::from(ev.position.x - b.origin.x)) / bw)
                                            .clamp(0.0, 1.0);
                                        let rv = ((f32::from(ev.position.y - b.origin.y)) / bh)
                                            .clamp(0.0, 1.0);
                                        let u = (u0 + ru * (u1 - u0)).clamp(0.0, 1.0);
                                        let v = (v0 + rv * (v1 - v0)).clamp(0.0, 1.0);
                                        if let Some((w, n_gt, ref vals, rmin, rmax)) =
                                            this.wheeler_values
                                        {
                                            let xi = ((u * w.saturating_sub(1) as f32).round()
                                                as usize)
                                                .min(w.saturating_sub(1));
                                            let gi = ((v * n_gt.saturating_sub(1) as f32).round()
                                                as usize)
                                                .min(n_gt.saturating_sub(1));
                                            let amp = vals
                                                .get(gi * w + xi)
                                                .copied()
                                                .unwrap_or(f32::NAN);
                                            let rgt_v = rmin + v * (rmax - rmin);
                                            let changed = this
                                                .wheeler_hover
                                                .is_none_or(|(px, pr, _)| {
                                                    px != xi || (pr - rgt_v).abs() > 0.5
                                                });
                                            if changed {
                                                this.wheeler_hover = Some((xi, rgt_v, amp));
                                                cx.notify();
                                            }
                                        }
                                    },
                                ))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                        this.focus_viz_tab(tab_idx);
                                        if ev.click_count >= 2 {
                                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                                tab.zoom_2d = 1.0;
                                                tab.pan_2d = [0.0, 0.0];
                                            }
                                            cx.notify();
                                            return;
                                        }
                                        let b = b_down.get();
                                        let bw = f32::from(b.size.width).max(1.0);
                                        let bh = f32::from(b.size.height).max(1.0);
                                        let ru = ((f32::from(ev.position.x - b.origin.x)) / bw)
                                            .clamp(0.0, 1.0);
                                        let rv = ((f32::from(ev.position.y - b.origin.y)) / bh)
                                            .clamp(0.0, 1.0);
                                        let u = (u0 + ru * (u1 - u0)).clamp(0.0, 1.0);
                                        let v = (v0 + rv * (v1 - v0)).clamp(0.0, 1.0);
                                        let orth = match axis {
                                            SliceAxis::Crossline => SliceAxis::Inline,
                                            _ => SliceAxis::Crossline,
                                        };
                                        let max_o = this.slice_max_index(orth) as f32;
                                        let orth_idx = (u * max_o).round() as usize;
                                        this.set_slice_index(orth, orth_idx);

                                        // Bi-directional Wheeler -> 3D/2D structural linking:
                                        // invert clicked Geologic Time (RGT) back to structural Z & highlight hiatus/termination ROI!
                                        if let Some((_w, _ngt, _, rmin, rmax)) = this.wheeler_values {
                                            let rgt_clicked = rmin + v * (rmax - rmin);
                                            let rgt_entry = this
                                                .active_rgt_volume_id
                                                .and_then(|id| this.volumes.get(id))
                                                .or_else(|| {
                                                    this.volumes.get_latest_by_role(
                                                        seis_io::VolumeRole::RelativeGeologicTime,
                                                    )
                                                });
                                            if let Some(re) = rgt_entry {
                                                let survey_now = this.volume.survey().clone();
                                                let rsl = re.store.read_slice(axis, slice_idx);
                                                let xi = orth_idx.min(rsl.width.saturating_sub(1));
                                                let mut best_z = this.z_idx;
                                                let mut best_d = f32::INFINITY;
                                                for z in 0..rsl.height {
                                                    let rv_s = rsl.values[z * rsl.width + xi];
                                                    if rv_s.is_finite() {
                                                        let d = (rv_s - rgt_clicked).abs();
                                                        if d < best_d {
                                                            best_d = d;
                                                            best_z = z;
                                                        }
                                                    }
                                                }
                                                let (il_hit, xl_hit) = match axis {
                                                    SliceAxis::Crossline => (orth_idx, slice_idx),
                                                    _ => (slice_idx, orth_idx),
                                                };
                                                let pt = [
                                                    il_hit.min(survey_now.n_il().saturating_sub(1)),
                                                    xl_hit.min(survey_now.n_xl().saturating_sub(1)),
                                                    best_z.min(survey_now.n_z().saturating_sub(1)),
                                                ];
                                                this.focus_grid_point(pt);
                                                this.camera.target = seis_interp::grid_to_scene(
                                                    &survey_now,
                                                    pt[0] as f32,
                                                    pt[1] as f32,
                                                    pt[2] as f32,
                                                    this.z_exaggeration,
                                                );
                                                this.sync_camera_to_3d_tabs();
                                                let roi_lo = [
                                                    pt[0].saturating_sub(8),
                                                    pt[1].saturating_sub(8),
                                                    pt[2].saturating_sub(6),
                                                ];
                                                let roi_hi = [
                                                    (pt[0] + 8).min(survey_now.n_il().saturating_sub(1)),
                                                    (pt[1] + 8).min(survey_now.n_xl().saturating_sub(1)),
                                                    (pt[2] + 6).min(survey_now.n_z().saturating_sub(1)),
                                                ];
                                                this.set_agent_canvas_activity(
                                                    "wheeler_link",
                                                    format!(
                                                        "Wheeler → IL {} · XL {} · {:.0} {} (RGT {:.0})",
                                                        survey_now.inline.value_at(pt[0]),
                                                        survey_now.crossline.value_at(pt[1]),
                                                        survey_now.z.value_at(pt[2]),
                                                        survey_now.z_domain.unit_label(),
                                                        rgt_clicked
                                                    ),
                                                    Some(pt),
                                                    Some((roi_lo, roi_hi)),
                                                    false,
                                                );
                                                this.mark_frame_dirty();
                                            }
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(
                                    canvas(
                                        move |bounds, _, _| {
                                            bounds_cell.set(bounds);
                                        },
                                        move |bounds, _, window, _| {
                                            let bw = f32::from(bounds.size.width).max(1.0);
                                            let bh = f32::from(bounds.size.height).max(1.0);
                                            let full_w = bw * zoom_2d;
                                            let full_h = bh * zoom_2d;
                                            let rx = f32::from(bounds.origin.x) - u0 * full_w;
                                            let ry = f32::from(bounds.origin.y) - v0 * full_h;
                                            let dst = Bounds::new(
                                                point(px(rx), px(ry)),
                                                gpui::size(px(full_w), px(full_h)),
                                            );
                                            let _ = window.paint_image(
                                                dst,
                                                Corners::all(px(0.)),
                                                ri.clone(),
                                                0,
                                                false,
                                            );
                                        },
                                    )
                                    .size_full(),
                                ),
                        ),
                )
                .child(
                    div()
                        .h(px(24.))
                        .px(px(12.))
                        .bg(c(0x0f141e))
                        .border_t_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .text_size(px(10.))
                        .text_color(c(TEXT_MUTED))
                        .child(hover_footer),
                )
                .into_any_element()
        } else if self.flattener_running {
            div()
                .flex_1()
                .w_full()
                .bg(c(0x0a0d13))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .max_w(px(420.))
                        .p(px(22.))
                        .rounded(px(12.))
                        .bg(c(BG_CARD))
                        .border_1()
                        .border_color(c(0x34d399))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(8.))
                        .child(icon(Icon::Layers, 28.0, 0x34d399))
                        .child(
                            div()
                                .text_size(px(14.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child("Computing 3D Relative Geologic Time (RGT)..."),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child("Flattening is running in the background. The Wheeler diagram will populate automatically as soon as RGT finishes."),
                        ),
                )
                .into_any_element()
        } else {
            div()
                .flex_1()
                .w_full()
                .bg(c(0x0a0d13))
                .flex()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .max_w(px(460.))
                        .p(px(22.))
                        .rounded(px(12.))
                        .bg(c(BG_CARD))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(10.))
                        .child(icon(Icon::Layers, 28.0, 0x34d399))
                        .child(
                            div()
                                .text_size(px(14.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child("Chronostratigraphic Wheeler View Needs an RGT Volume"),
                        )
                        .child(
                            div()
                                .text_size(px(11.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child("Run the 3D Seismic Flattener (Hale / Wu 2022 + Mojo) to generate a Relative Geologic Time (RGT) cube. It will register automatically into this Wheeler diagram and enable RGT Stratal Slicing in 2D Map."),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(8.))
                                .pt(px(4.))
                                .child(icon_action_button(
                                    ("wh-run-flatten", tab_id),
                                    Icon::Layers,
                                    0xffffff,
                                    "Run 3D Flattener Now",
                                    true,
                                    cx.listener(|this, _, window, cx| {
                                        this.ribbon_tab = RibbonTab::Flattening;
                                        this.inspector_open = true;
                                        this.run_3d_flattening(window, cx);
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    ("wh-open-settings", tab_id),
                                    Icon::Sliders,
                                    ACCENT_ZSLICE,
                                    "Open Flattener Panel",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.ribbon_tab = RibbonTab::Flattening;
                                        this.inspector_open = true;
                                        cx.notify();
                                    }),
                                )),
                        ),
                )
                .into_any_element()
        };

        div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(header)
            .child(body)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheeler_continuous_interpolation_eliminates_moire_gaps_and_preserves_real_hiatus() {
        let w = 16usize;
        let h = 40usize;
        let mut amp = vec![0.0f32; w * h];
        let mut rgt = vec![0.0f32; w * h];
        // Continuous stretched RGT (0..100 mapped into 100 geo-time bins -> d(RGT)/dz = 2.5 bins/sample!)
        for z in 0..h {
            for x in 0..w {
                amp[z * w + x] = (z as f32 * 0.3).sin();
                rgt[z * w + x] = z as f32 * 2.5;
            }
        }
        let raw_sl = seis_core::SliceData::new(SliceAxis::Inline, 0, w, h, amp);
        let rgt_sl = seis_core::SliceData::new(SliceAxis::Inline, 0, w, h, rgt.clone());
        let (_, n_gt, vals, _, _, hpct) = build_wheeler_from_slices(&raw_sl, &rgt_sl, 100);
        assert_eq!(n_gt, 100);
        assert!(
            hpct < 1.0,
            "continuous stretched RGT should have ~0% false Moire hiatus gaps, got {hpct:.1}%"
        );
        assert!(vals.iter().all(|v| v.is_finite()));

        // Now inject a genuine unconformity jump (+40 RGT units at z=20)
        for z in 20..h {
            for x in 0..w {
                rgt[z * w + x] += 40.0;
            }
        }
        let rgt_jump_sl = seis_core::SliceData::new(SliceAxis::Inline, 0, w, h, rgt);
        let (_, _, jump_vals, _, _, jump_hpct) =
            build_wheeler_from_slices(&raw_sl, &rgt_jump_sl, 100);
        assert!(
            jump_hpct > 15.0,
            "genuine unconformity jump must produce a real hiatus band, got {jump_hpct:.1}%"
        );
        assert!(jump_vals.iter().any(|v| v.is_nan()));
    }
}
