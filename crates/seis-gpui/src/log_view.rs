use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    AnyElement, Bounds, Context, ElementId, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Pixels, ScrollDelta,
    ScrollWheelEvent, StatefulInteractiveElement, Styled, canvas, div, point, px, rgb, rgba,
};
use seis_core::SliceAxis;
use seis_interp::{WellBore, WellLogCurve};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_CROSSLINE, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE, BG_CARD,
    BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, c,
};
use crate::viz_tabs::{TRACK_KEY_SEISMIC_TIE, TRACK_KEY_SYNTHETIC};
use crate::widgets::icon_action_button;

#[derive(Clone, Copy)]
enum TrackFillMode {
    None,
    /// Classic Gamma Ray lithology shading: clean sand (< cutoff) warm gold, shale (> cutoff) slate.
    GammaSandShale { cutoff_frac: f32 },
    /// Subtle area fill from left edge.
    LeftArea(u32),
    /// Seismic Variable-Area (VA) positive red / negative blue wiggle fill around zero.
    SeismicVa,
}

fn find_curve<'a>(well: &'a WellBore, keys: &[&str]) -> Option<(usize, &'a WellLogCurve)> {
    for (idx, curve) in well.logs.iter().enumerate() {
        let u = curve.name.to_ascii_uppercase();
        if keys.iter().any(|&k| u == k || u.starts_with(k)) {
            return Some((idx, curve));
        }
    }
    None
}

/// Auto-detect industry-standard fixed scales for standard curves (respecting SI vs Imperial units).
fn standard_scale_for(curve: &WellLogCurve) -> (f32, f32) {
    let u = curve.name.to_ascii_uppercase();
    let unit = curve.unit.to_ascii_lowercase();
    if u == "GR" || u.contains("GAMMA") {
        (0.0, 150.0)
    } else if u == "DT" || u.contains("SONIC") {
        if unit.contains("/m") && !unit.contains("ft") {
            (200.0, 620.0)
        } else {
            (40.0, 140.0)
        }
    } else if u == "RHOB" || u.contains("DENS") {
        let max_v = curve
            .values
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        if max_v > 50.0 || unit.contains("kg") {
            (1800.0, 2600.0)
        } else {
            (1.80, 2.65)
        }
    } else if u == "PHIE" || u == "NPHI" || u.contains("POR") {
        (0.0, 0.50)
    } else if u == "AI" {
        (2_500_000.0, 6_500_000.0)
    } else {
        auto_range(&curve.values, u.contains("REL"))
    }
}

fn auto_range(values: &[f32], symmetric_zero: bool) -> (f32, f32) {
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || (vmax - vmin).abs() < 1e-6 {
        return (-1.0, 1.0);
    }
    if symmetric_zero {
        let m = vmin.abs().max(vmax.abs()).max(1e-5);
        (-m, m)
    } else {
        (vmin, vmax)
    }
}

/// Visual color & fill styling inferred per curve mnemonic (purely visual — never adds curves automatically).
fn style_for_curve(curve: &WellLogCurve, c_idx: usize, scale: (f32, f32)) -> (u32, TrackFillMode, bool) {
    let u = curve.name.to_ascii_uppercase();
    if u == "GR" || u.contains("GAMMA") {
        let cut = ((75.0 - scale.0) / (scale.1 - scale.0).max(1e-5)).clamp(0.15, 0.85);
        (ACCENT_CROSSLINE, TrackFillMode::GammaSandShale { cutoff_frac: cut }, false)
    } else if u == "DT" || u.contains("SONIC") {
        (ACCENT_ZSLICE, TrackFillMode::LeftArea(0x38bdf822), false)
    } else if u == "RHOB" || u.contains("DENS") {
        (ACCENT_INLINE, TrackFillMode::LeftArea(0xf9731622), false)
    } else if u == "PHIE" || u == "NPHI" || u.contains("POR") {
        (0x2dd4bf, TrackFillMode::LeftArea(0x2dd4bf34), false)
    } else if u == "AI" {
        (0xa78bfa, TrackFillMode::LeftArea(0xa78bfa2c), false)
    } else if u.contains("REL") {
        (ACCENT_HORIZON, TrackFillMode::None, true)
    } else {
        let palette = [ACCENT_CROSSLINE, ACCENT_ZSLICE, ACCENT_INLINE, 0x2dd4bf, 0xa78bfa, ACCENT_HORIZON];
        (palette[c_idx % palette.len()], TrackFillMode::None, false)
    }
}

/// Detect whether a petrophysical curve should be plotted on a logarithmic (base-10) scale.
fn is_log_scale_curve(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    matches!(u.as_str(), "ILD" | "RT" | "LLD" | "LLS" | "MSFL" | "RDEP" | "RMED")
        || u.contains("RES")
}

fn pearson_corr(a: &[f32], b: &[f32]) -> Option<f32> {
    let n = a.len().min(b.len());
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut cnt = 0usize;
    for i in 0..n {
        let (x, y) = (a[i], b[i]);
        if x.is_finite() && y.is_finite() {
            cnt += 1;
            sx += x as f64;
            sy += y as f64;
            sxx += (x as f64) * (x as f64);
            syy += (y as f64) * (y as f64);
            sxy += (x as f64) * (y as f64);
        }
    }
    if cnt < 8 {
        return None;
    }
    let nf = cnt as f64;
    let mx = sx / nf;
    let my = sy / nf;
    let cov = sxy / nf - mx * my;
    let vx = (sxx / nf - mx * mx).max(1e-12);
    let vy = (syy / nf - my * my).max(1e-12);
    Some((cov / (vx * vy).sqrt()).clamp(-1.0, 1.0) as f32)
}

/// Compute a calibrated Zero-Phase Ricker Synthetic Seismogram from well Acoustic Impedance `AI`
/// (or derived `RHOB / DT`) using the actual sample interval and chosen wavelet frequency.
fn compute_synthetic_seismogram(well: &WellBore, wavelet_hz: f32, dt_sec: f32) -> Vec<f32> {
    let n = well.z_values.len();
    if n < 8 {
        return Vec::new();
    }

    let ai: Vec<f32> = if let Some((_, c)) = find_curve(well, &["AI"]) {
        c.values.clone()
    } else if let (Some((_, rhob)), Some((_, dt))) =
        (find_curve(well, &["RHOB"]), find_curve(well, &["DT"]))
    {
        rhob.values
            .iter()
            .zip(dt.values.iter())
            .map(|(&r, &d)| {
                if r.is_finite() && d.is_finite() && d > 1e-3 {
                    r / d
                } else {
                    f32::NAN
                }
            })
            .collect()
    } else {
        return Vec::new();
    };

    let mut rc = vec![0.0f32; n];
    for i in 1..n {
        let a0 = ai[i - 1];
        let a1 = ai[i];
        if a0.is_finite() && a1.is_finite() && (a0 + a1).abs() > 1e-6 {
            rc[i] = ((a1 - a0) / (a1 + a0)).clamp(-0.5, 0.5);
        }
    }

    let dt_eff = dt_sec.clamp(0.0005, 0.02);
    let f0 = wavelet_hz.clamp(8.0, 100.0);
    let half_w = ((1.2 / (f0 * dt_eff)).ceil() as isize).clamp(6, 48);
    let mut wavelet = Vec::with_capacity((2 * half_w + 1) as usize);
    let pi_f = std::f32::consts::PI * f0;
    for k in -half_w..=half_w {
        let t = k as f32 * dt_eff;
        let a = (pi_f * t).powi(2);
        wavelet.push((1.0 - 2.0 * a) * (-a).exp());
    }

    let mut syn = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for (wi, &w_val) in wavelet.iter().enumerate() {
            let src = i as isize + (wi as isize - half_w);
            if src >= 0 && (src as usize) < n {
                acc += rc[src as usize] * w_val;
            }
        }
        syn[i] = acc;
    }
    syn
}

fn well_color_hex(color: [f32; 4]) -> u32 {
    let r = (color[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (color[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (color[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

impl SeisWorkstation {
    /// 1-Click Quick Well Tie setup: checks the active well + GR, AI (if available), Seismic Tie, and Synthetic!
    pub fn quick_well_tie_in_tab(&mut self, tab_idx: usize) {
        if self.wells.is_empty() {
            return;
        }
        let wi = self.active_well.min(self.wells.len() - 1);
        self.set_well_in_log_tab(tab_idx, wi, true);
        if let Some(tab) = self.viz_tabs.get_mut(tab_idx) {
            if let Some(slot) = tab.vis.well_seismic_tie.get_mut(wi) {
                *slot = true;
            }
            if let Some(slot) = tab.vis.well_synthetic.get_mut(wi) {
                *slot = true;
            }
            let w = &self.wells[wi];
            for (ci, c) in w.logs.iter().enumerate() {
                let u = c.name.to_ascii_uppercase();
                if matches!(u.as_str(), "GR" | "AI")
                    && let Some(curves) = tab.vis.well_log_curves.get_mut(wi)
                    && let Some(slot) = curves.get_mut(ci)
                {
                    *slot = true;
                }
            }
        }
        self.refresh_log_tab_title(tab_idx);
        self.status_msg = format!("Quick Well Tie ready for {}", self.wells[wi].name);
    }

    /// Cached Seismic Well-Tie extraction (avoids re-reading traces on every UI frame).
    fn cached_well_seismic_trace(&mut self, w_idx: usize) -> Vec<f32> {
        let key = (self.volumes.active_id().0, w_idx);
        if let Some(v) = self.log_tie_cache.get(&key) {
            return v.clone();
        }
        let tr = self.extract_well_seismic_trace(w_idx);
        self.log_tie_cache.insert(key, tr.clone());
        tr
    }

    /// Cached Ricker Synthetic Seismogram (calibrated to survey sample rate & `log_wavelet_hz`).
    fn cached_well_synthetic(&mut self, w_idx: usize) -> Vec<f32> {
        let f_key = (self.log_wavelet_hz.round() as u32).max(8);
        let key = (w_idx, f_key);
        if let Some(v) = self.log_synth_cache.get(&key) {
            return v.clone();
        }
        let Some(well) = self.wells.get(w_idx) else {
            return Vec::new();
        };
        let survey = self.volume.survey();
        let dt_sec = if survey.z_domain == seis_core::ZDomain::TimeMs {
            (survey.z.step * 0.001).clamp(0.0005, 0.02)
        } else {
            // Depth survey (~2000 m/s nominal replacement velocity -> 1 m ≈ 1 ms TWT)
            (survey.z.step * 0.001).clamp(0.001, 0.02)
        };
        let syn = compute_synthetic_seismogram(well, self.log_wavelet_hz, dt_sec);
        self.log_synth_cache.insert(key, syn.clone());
        syn
    }

    /// Explicit Multi-Well Petrophysical Log Window (NO presets, NO template bar!).
    /// - Shows ONLY the wells explicitly checked for this window (via Object Tree or well chips).
    /// - Under each well, shows ONLY the tracks explicitly checked (or auto-applied from user Pins).
    /// - Supports vertical depth zoom/pan, horizontal multi-well scroll, formation marker labels,
    ///   calibrated Ricker wavelet & correlation readout, logarithmic resistivity, and 1-click Quick Tie.
    pub fn render_log_view(&mut self, tab_idx: usize, cx: &mut Context<Self>) -> AnyElement {
        let tab_snapshot = self.viz_tabs.get(tab_idx).cloned();
        let log_fixed_scale = tab_snapshot
            .as_ref()
            .map(|t| t.log_fixed_scale)
            .unwrap_or(self.log_fixed_scale);
        let z_zoom = tab_snapshot
            .as_ref()
            .map(|t| t.log_z_zoom.clamp(1.0, 16.0))
            .unwrap_or(1.0);
        let z_pan = tab_snapshot
            .as_ref()
            .map(|t| t.log_z_pan.clamp(0.0, (1.0 - 1.0 / z_zoom).max(0.0)))
            .unwrap_or(0.0);

        let selected_wells: Vec<usize> = tab_snapshot
            .as_ref()
            .map(|t| {
                t.vis
                    .wells
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &on)| (on && i < self.wells.len()).then_some(i))
                    .collect()
            })
            .unwrap_or_default();

        let survey = self.volume.survey().clone();
        let full_z_min = survey.z.start;
        let full_z_max = survey.z.stop().max(full_z_min + 1.0);
        let full_z_span = full_z_max - full_z_min;
        let z_min = full_z_min + z_pan * full_z_span;
        let z_span = (full_z_span / z_zoom).max(1.0);
        let z_max = z_min + z_span;
        let active_z_frac = ((survey.z.value_at(self.z_idx) - z_min) / z_span).clamp(-0.05, 1.05);
        let wavelet_hz = self.log_wavelet_hz;
        let next_hz = match wavelet_hz.round() as u32 {
            20 => 25.0,
            25 => 28.0,
            28 => 35.0,
            35 => 45.0,
            _ => 20.0,
        };
        let export_well_idx = selected_wells.first().copied().unwrap_or(self.active_well);

        let has_pins = !self.pinned_log_wells.is_empty() || !self.pinned_log_tracks.is_empty();
        let pin_summary = {
            let mut parts = Vec::new();
            if !self.pinned_log_wells.is_empty() {
                parts.push(format!("{} well(s)", self.pinned_log_wells.len()));
            }
            if !self.pinned_log_tracks.is_empty() {
                let names: Vec<String> = self
                    .pinned_log_tracks
                    .iter()
                    .take(4)
                    .map(|k| match k.as_str() {
                        TRACK_KEY_SEISMIC_TIE => "Tie".to_string(),
                        TRACK_KEY_SYNTHETIC => "Synth".to_string(),
                        other => other.to_string(),
                    })
                    .collect();
                let suffix = if self.pinned_log_tracks.len() > 4 {
                    format!(" +{}", self.pinned_log_tracks.len() - 4)
                } else {
                    String::new()
                };
                parts.push(format!("{}{suffix}", names.join(", ")));
            }
            parts.join(" · ")
        };

        // Single clean top bar (zero template tabs or preset strips!)
        let mut header_left = div()
            .flex()
            .items_center()
            .gap(px(6.))
            .child(icon(Icon::LogTracks, 14.0, ACCENT_WELL))
            .child(
                div()
                    .text_size(px(12.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_PRIMARY))
                    .child("Well Log Window"),
            )
            .child(
                div()
                    .px(px(6.))
                    .py(px(1.5))
                    .rounded(px(4.))
                    .bg(c(BG_CONTROL))
                    .text_size(px(10.))
                    .text_color(if selected_wells.is_empty() {
                        c(TEXT_MUTED)
                    } else {
                        c(ACCENT_WELL)
                    })
                    .child(format!("{} well(s)", selected_wells.len())),
            );

        if has_pins {
            header_left = header_left.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .px(px(7.))
                    .py(px(2.))
                    .rounded(px(5.))
                    .bg(c(0x231d10))
                    .border_1()
                    .border_color(c(ACCENT_HORIZON))
                    .child(icon(Icon::Pin, 10.5, ACCENT_HORIZON))
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("Pinned: {pin_summary}")),
                    )
                    .child(
                        div()
                            .id(("lv-clear-pins", tab_idx))
                            .pl(px(3.))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .hover(|st| st.text_color(rgb(0xffffff)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.clear_log_pins();
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            );
        }

        let header = div()
            .h(px(36.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(header_left)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(icon_action_button(
                        ("lv-quick-tie", tab_idx),
                        Icon::Bolt,
                        0xffffff,
                        "Quick Tie",
                        true,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.quick_well_tie_in_tab(tab_idx);
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .id(("lv-wavelet-hz", tab_idx))
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(c(ACCENT_HORIZON))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.log_wavelet_hz = next_hz;
                                    cx.notify();
                                }),
                            )
                            .child(format!("Ricker {wavelet_hz:.0}Hz")),
                    )
                    .child(
                        div()
                            .id(("lv-zoom-reset", tab_idx))
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if z_zoom > 1.01 {
                                c(crate::theme::ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if z_zoom > 1.01 {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.log_z_zoom = 1.0;
                                        tab.log_z_pan = 0.0;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(format!("Z {z_zoom:.1}×")),
                    )
                    .child(icon_action_button(
                        ("lv-pin-current", tab_idx),
                        Icon::Pin,
                        ACCENT_HORIZON,
                        "Pin Layout",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.pin_current_log_tab(tab_idx);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        ("lv-scale-mode", tab_idx),
                        Icon::Sliders,
                        ACCENT_ZSLICE,
                        if log_fixed_scale {
                            "Scale: Standard"
                        } else {
                            "Scale: Auto"
                        },
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.log_fixed_scale = !tab.log_fixed_scale;
                                this.log_fixed_scale = tab.log_fixed_scale;
                            }
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        ("lv-import-las", tab_idx),
                        Icon::FolderOpen,
                        ACCENT_HORIZON,
                        "Import LAS",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.import_las_well_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        ("lv-export-las", tab_idx),
                        Icon::Export,
                        ACCENT_WELL,
                        "Export LAS",
                        false,
                        cx.listener(move |this, _, _, cx| {
                            this.active_well = export_well_idx;
                            this.export_active_well_las_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(
                        div()
                            .id(("lv-close", tab_idx))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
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

        // Explicit empty state when no wells are checked for this Log Window yet
        if selected_wells.is_empty() {
            let mut well_picker_row = div().flex().flex_wrap().justify_center().gap(px(8.));
            for (w_idx, w) in self.wells.iter().enumerate() {
                let wcol = well_color_hex(w.color);
                well_picker_row = well_picker_row.child(
                    div()
                        .id(("lv-add-well-empty", tab_idx * 100 + w_idx))
                        .px(px(10.))
                        .py(px(6.))
                        .rounded(px(7.))
                        .bg(c(BG_CONTROL))
                        .hover(|st| st.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.focus_viz_tab(tab_idx);
                                this.set_well_in_log_tab(tab_idx, w_idx, true);
                                cx.notify();
                            }),
                        )
                        .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(rgb(wcol)))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_PRIMARY))
                                .child(format!("+ {}", w.name)),
                        ),
                );
            }

            return div()
                .flex_1()
                .h_full()
                .bg(c(0x0b0e14))
                .flex()
                .flex_col()
                .child(header)
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .p(px(24.))
                        .child(
                            div()
                                .max_w(px(520.))
                                .p(px(22.))
                                .rounded(px(12.))
                                .bg(c(BG_CARD))
                                .border_1()
                                .border_color(c(BORDER_SUBTLE))
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(10.))
                                .child(icon(Icon::LogTracks, 26.0, ACCENT_WELL))
                                .child(
                                    div()
                                        .text_size(px(14.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child("No Wells Selected in This Log Window"),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(
                                            "Check one or more wells (and curves) in the Object Tree on the left, or add wells explicitly below. Pin any well or curve to reuse it automatically.",
                                        ),
                                )
                                .child(well_picker_row),
                        ),
                )
                .into_any_element();
        }

        // Shared synchronized Depth / TWT Ruler + Multi-Well Columns
        let tracks_bounds: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
        let tb_paint = tracks_bounds.clone();
        let tb_down = tracks_bounds.clone();
        let tb_move = tracks_bounds.clone();

        // Depth ticks on the shared left ruler
        let depth_track = div()
            .w(px(88.))
            .h_full()
            .flex_shrink_0()
            .flex()
            .flex_col()
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .overflow_hidden()
            .child(
                // Spacer aligned with Well Column header (28px) + Track Header (46px)
                div()
                    .h(px(74.))
                    .px(px(8.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .justify_center()
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(survey.z_domain.axis_label()),
                    )
                    .child(
                        div()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(format!("{z_min:.0}–{z_max:.0} {}", survey.z_domain.unit_label())),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .relative()
                    .child(
                        canvas(
                            move |bounds, _, _| tb_paint.set(bounds),
                            move |bounds, _, window, _| {
                                let h = f32::from(bounds.size.height).max(4.0);
                                let oy = f32::from(bounds.origin.y);
                                for i in 0..=8 {
                                    let f = i as f32 / 8.0;
                                    let y = oy + f * h;
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(bounds.origin.x, px(y)),
                                            gpui::size(bounds.size.width, px(1.)),
                                        ),
                                        rgba(0xffffff10),
                                    ));
                                }
                                let zy = oy + active_z_frac * h;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(bounds.origin.x, px(zy)),
                                        gpui::size(bounds.size.width, px(2.)),
                                    ),
                                    c(ACCENT_INLINE),
                                ));
                            },
                        )
                        .size_full(),
                    )
                    .child(
                        div()
                            .absolute()
                            .inset_0()
                            .px(px(6.))
                            .py(px(4.))
                            .flex()
                            .flex_col()
                            .justify_between()
                            .children((0..=8).map(|i| {
                                let z_val = z_min + (i as f32 / 8.0) * z_span;
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!("{z_val:.0}"))
                            })),
                    ),
            );

        let brushed_z_band = self.xplot_brushed_z_range.map(|(bz0, bz1)| {
            let f0 = ((bz0 - z_min) / z_span).clamp(0.0, 1.0);
            let f1 = ((bz1 - z_min) / z_span).clamp(0.0, 1.0);
            (f0.min(f1), f0.max(f1))
        });

        let mut wells_container = div()
            .id(("lv-tracks-area", tab_idx))
            .flex_1()
            .w_full()
            .p(px(10.))
            .flex()
            .flex_row()
            .gap(px(10.))
            .overflow_x_scroll()
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, _, cx| {
                let dy_px = match ev.delta {
                    ScrollDelta::Lines(p) => p.y * 28.0,
                    ScrollDelta::Pixels(p) => f32::from(p.y),
                };
                if dy_px.abs() < 0.1 {
                    return;
                }
                if ev.modifiers.control || ev.modifiers.platform || ev.modifiers.shift {
                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                        let fac = if dy_px > 0.0 { 1.18 } else { 1.0 / 1.18 };
                        let old_span = 1.0 / tab.log_z_zoom.max(1.0);
                        let center = tab.log_z_pan + old_span * 0.5;
                        let nz = (tab.log_z_zoom * fac).clamp(1.0, 16.0);
                        let nspan = 1.0 / nz;
                        tab.log_z_zoom = nz;
                        tab.log_z_pan = (center - nspan * 0.5).clamp(0.0, (1.0 - nspan).max(0.0));
                    }
                    cx.notify();
                } else if let Some(tab) = this.viz_tabs.get_mut(tab_idx)
                    && tab.log_z_zoom > 1.01
                {
                    let span = 1.0 / tab.log_z_zoom;
                    let delta = (-dy_px / 600.0) * span;
                    tab.log_z_pan = (tab.log_z_pan + delta).clamp(0.0, (1.0 - span).max(0.0));
                    cx.notify();
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    let b = tb_down.get();
                    let h = f32::from(b.size.height).max(1.0);
                    let y = f32::from(ev.position.y - b.origin.y);
                    if y >= 0.0 && y <= h {
                        this.log_scrubbing = true;
                        let f = (y / h).clamp(0.0, 1.0);
                        let target_z = z_min + f * z_span;
                        let s = this.volume.survey();
                        let zi = ((target_z - s.z.start) / s.z.step.max(1e-5))
                            .round()
                            .clamp(0.0, s.n_z().saturating_sub(1) as f32)
                            as usize;
                        this.set_slice_index(SliceAxis::ZSlice, zi);
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, _| {
                    this.log_scrubbing = false;
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                let b = tb_move.get();
                let h = f32::from(b.size.height).max(1.0);
                let y = f32::from(ev.position.y - b.origin.y);
                if y >= 0.0 && y <= h {
                    let f = (y / h).clamp(0.0, 1.0);
                    let z_val = z_min + f * z_span;
                    let hover_changed = this
                        .log_hover_z
                        .is_none_or(|prev| (prev - z_val).abs() >= 0.5);
                    if hover_changed {
                        this.log_hover_z = Some(z_val);
                    }
                    if this.log_scrubbing && ev.pressed_button == Some(MouseButton::Left) {
                        let s = this.volume.survey();
                        let zi = ((z_val - s.z.start) / s.z.step.max(1e-5))
                            .round()
                            .clamp(0.0, s.n_z().saturating_sub(1) as f32)
                            as usize;
                        this.set_slice_index(SliceAxis::ZSlice, zi);
                        cx.notify();
                    } else if ev.pressed_button != Some(MouseButton::Left) {
                        this.log_scrubbing = false;
                        if hover_changed {
                            cx.notify();
                        }
                    }
                }
            }))
            .child(depth_track);

        // Render one explicit column per checked well
        for &w_idx in &selected_wells {
            let well = self.wells[w_idx].clone();
            let wcol = well_color_hex(well.color);
            let well_pinned = self.is_well_pinned(w_idx);

            let marker_lines: Vec<(f32, u32, String)> = well
                .markers
                .iter()
                .filter_map(|m| {
                    let f = (m.z_value - z_min) / z_span;
                    (0.0..=1.0).contains(&f).then_some((f, well_color_hex(m.color), m.name.clone()))
                })
                .collect();

            let well_header = div()
                .h(px(28.))
                .px(px(9.))
                .bg(c(0x131b29))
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
                        .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(rgb(wcol)))
                        .child(
                            div()
                                .text_size(px(11.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(well.name.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!("{} tops", well.markers.len())),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .child(
                            div()
                                .id(("lv-pin-well", tab_idx * 100 + w_idx))
                                .px(px(5.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .bg(if well_pinned {
                                    c(0x2a2110)
                                } else {
                                    c(BG_CONTROL)
                                })
                                .hover(|st| st.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .gap(px(3.))
                                .text_size(px(9.5))
                                .text_color(if well_pinned {
                                    c(ACCENT_HORIZON)
                                } else {
                                    c(TEXT_MUTED)
                                })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        this.toggle_pin_well(w_idx);
                                        cx.notify();
                                    }),
                                )
                                .child(icon(
                                    Icon::Pin,
                                    10.0,
                                    if well_pinned {
                                        ACCENT_HORIZON
                                    } else {
                                        TEXT_MUTED
                                    },
                                ))
                                .child(if well_pinned { "Pinned" } else { "Pin" }),
                        )
                        .child(
                            div()
                                .id(("lv-rm-well", tab_idx * 100 + w_idx))
                                .px(px(5.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .hover(|st| st.bg(rgba(0xef444444)))
                                .cursor_pointer()
                                .text_size(px(10.))
                                .text_color(c(TEXT_MUTED))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        this.set_well_in_log_tab(tab_idx, w_idx, false);
                                        cx.notify();
                                    }),
                                )
                                .child("✕"),
                        ),
                );

            let mut well_tracks_row = div()
                .flex_1()
                .w_full()
                .p(px(6.))
                .flex()
                .flex_row()
                .gap(px(6.));

            let mut rendered_track_count = 0usize;

            // 1) Explicit Seismic Well-Tie track (cached — zero per-frame volume reads!)
            let tie_on = tab_snapshot
                .as_ref()
                .is_some_and(|t| t.vis.is_tie_checked(w_idx));
            let seis_trace_opt = if tie_on {
                Some(self.cached_well_seismic_trace(w_idx))
            } else {
                None
            };
            if let Some(ref seis_trace) = seis_trace_opt {
                let (smin, smax) = auto_range(seis_trace, true);
                let pinned = self.is_track_pinned(TRACK_KEY_SEISMIC_TIE);
                well_tracks_row = well_tracks_row.child(vertical_log_track(
                    ("trk-tie", tab_idx * 100 + w_idx),
                    "Seismic Tie",
                    "Amp",
                    seis_trace.clone(),
                    &well.z_values,
                    z_min,
                    z_span,
                    (smin, smax),
                    ACCENT_ZSLICE,
                    TrackFillMode::SeismicVa,
                    true,
                    false,
                    false,
                    pinned,
                    active_z_frac,
                    brushed_z_band,
                    &marker_lines,
                    rendered_track_count == 0,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.focus_viz_tab(tab_idx);
                        this.toggle_pin_track(TRACK_KEY_SEISMIC_TIE);
                        cx.notify();
                    })),
                    Box::new(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.focus_viz_tab(tab_idx);
                        this.toggle_tie_in_log_tab(tab_idx, w_idx);
                        cx.notify();
                    })),
                ));
                rendered_track_count += 1;
            }

            // 2) Explicit calibrated Ricker Synthetic Seismogram track (cached + correlation r!)
            let synth_on = tab_snapshot
                .as_ref()
                .is_some_and(|t| t.vis.is_synth_checked(w_idx));
            if synth_on {
                let syn = self.cached_well_synthetic(w_idx);
                if !syn.is_empty() {
                    let (lo, hi) = auto_range(&syn, true);
                    let pinned = self.is_track_pinned(TRACK_KEY_SYNTHETIC);
                    let tie_for_corr = seis_trace_opt
                        .clone()
                        .unwrap_or_else(|| self.cached_well_seismic_trace(w_idx));
                    let unit_lbl = if let Some(r) = pearson_corr(&syn, &tie_for_corr) {
                        format!("{wavelet_hz:.0}Hz · r={r:+.2}")
                    } else {
                        format!("{wavelet_hz:.0}Hz")
                    };
                    well_tracks_row = well_tracks_row.child(vertical_log_track(
                        ("trk-syn", tab_idx * 100 + w_idx),
                        "Synthetic",
                        &unit_lbl,
                        syn,
                        &well.z_values,
                        z_min,
                        z_span,
                        (lo, hi),
                        ACCENT_HORIZON,
                        TrackFillMode::SeismicVa,
                        true,
                        false,
                        false,
                        pinned,
                        active_z_frac,
                        brushed_z_band,
                        &marker_lines,
                        rendered_track_count == 0,
                        Box::new(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            this.toggle_pin_track(TRACK_KEY_SYNTHETIC);
                            cx.notify();
                        })),
                        Box::new(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            this.toggle_synth_in_log_tab(tab_idx, w_idx);
                            cx.notify();
                        })),
                    ));
                    rendered_track_count += 1;
                } else {
                    well_tracks_row = well_tracks_row.child(
                        div()
                            .min_w(px(120.))
                            .flex_1()
                            .h_full()
                            .p(px(10.))
                            .rounded(px(7.))
                            .bg(c(BG_CARD))
                            .border_1()
                            .border_color(c(0xf59e0b))
                            .flex()
                            .flex_col()
                            .items_center()
                            .justify_center()
                            .gap(px(4.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(ACCENT_HORIZON))
                                    .child("Synthetic N/A"),
                            )
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Requires AI or RHOB+DT curves"),
                            ),
                    );
                    rendered_track_count += 1;
                }
            }

            // 3) Explicitly checked LAS log curves for this well (in LAS order, zero presets!)
            for (c_idx, curve) in well.logs.iter().enumerate() {
                let on = tab_snapshot
                    .as_ref()
                    .is_some_and(|t| t.vis.is_curve_checked(w_idx, c_idx));
                if !on {
                    continue;
                }
                let sym = curve.name.to_ascii_uppercase().contains("REL");
                let log_scale = is_log_scale_curve(&curve.name);
                let scale = if log_fixed_scale {
                    standard_scale_for(curve)
                } else {
                    auto_range(&curve.values, sym)
                };
                let (col, fill_mode, draw_zero) = style_for_curve(curve, c_idx, scale);
                let curve_key = curve.name.to_ascii_uppercase();
                let pinned = self.is_track_pinned(&curve_key);
                let pin_key = curve_key.clone();
                let highlighted = self.highlighted_log_curve == Some((w_idx, c_idx));

                well_tracks_row = well_tracks_row.child(vertical_log_track(
                    ("trk-cur", tab_idx * 10_000 + w_idx * 100 + c_idx),
                    &curve.name,
                    if log_scale { "log" } else { &curve.unit },
                    curve.values.clone(),
                    &well.z_values,
                    z_min,
                    z_span,
                    scale,
                    col,
                    fill_mode,
                    draw_zero,
                    log_scale,
                    highlighted,
                    pinned,
                    active_z_frac,
                    brushed_z_band,
                    &marker_lines,
                    rendered_track_count == 0,
                    Box::new(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.focus_viz_tab(tab_idx);
                        this.toggle_pin_track(&pin_key);
                        cx.notify();
                    })),
                    Box::new(cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        this.focus_viz_tab(tab_idx);
                        this.toggle_curve_in_log_tab(tab_idx, w_idx, c_idx);
                        cx.notify();
                    })),
                ));
                rendered_track_count += 1;
            }

            // If well is checked ON but has 0 tracks checked yet, show explicit curve chips!
            let well_body: AnyElement = if rendered_track_count == 0 {
                let mut chips = div().flex().flex_wrap().justify_center().gap(px(5.));
                chips = chips
                    .child(explicit_add_chip(
                        ("add-tie-chip", tab_idx * 100 + w_idx),
                        "+ Seismic Tie",
                        ACCENT_ZSLICE,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            this.toggle_tie_in_log_tab(tab_idx, w_idx);
                            cx.notify();
                        }),
                    ))
                    .child(explicit_add_chip(
                        ("add-syn-chip", tab_idx * 100 + w_idx),
                        "+ Synthetic",
                        ACCENT_HORIZON,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            this.toggle_synth_in_log_tab(tab_idx, w_idx);
                            cx.notify();
                        }),
                    ));
                for (c_idx, curve) in well.logs.iter().enumerate() {
                    chips = chips.child(explicit_add_chip(
                        ("add-cur-chip", tab_idx * 10_000 + w_idx * 100 + c_idx),
                        format!("+ {}", curve.name),
                        ACCENT_CROSSLINE,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            this.toggle_curve_in_log_tab(tab_idx, w_idx, c_idx);
                            cx.notify();
                        }),
                    ));
                }

                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(8.))
                    .p(px(14.))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!("No tracks selected for {}", well.name)),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_MUTED))
                            .child("Check curves in the Object Tree or add explicitly:"),
                    )
                    .child(chips)
                    .into_any_element()
            } else {
                well_tracks_row.into_any_element()
            };

            let min_well_w = (rendered_track_count.max(1) as f32 * 124.0).max(200.0);
            wells_container = wells_container.child(
                div()
                    .flex_1()
                    .min_w(px(min_well_w))
                    .h_full()
                    .rounded(px(8.))
                    .bg(c(0x0f141e))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .child(well_header)
                    .child(well_body),
            );
        }

        let displayed_names: Vec<String> = selected_wells
            .iter()
            .map(|&i| {
                self.wells[i]
                    .name
                    .split_whitespace()
                    .next()
                    .unwrap_or(&self.wells[i].name)
                    .to_string()
            })
            .collect();
        let hover_str = self
            .log_hover_z
            .map(|hz| format!("Cursor: {hz:.1} {}  ·  ", survey.z_domain.unit_label()))
            .unwrap_or_default();

        div()
            .flex_1()
            .h_full()
            .bg(c(0x0b0e14))
            .flex()
            .flex_col()
            .child(header)
            .child(wells_container)
            .child(
                div()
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
                    .child(format!("Wells: {}", displayed_names.join(" · ")))
                    .child(format!(
                        "{hover_str}Synced Z-Slice: {:.1} {}  ·  Ctrl+Scroll: Zoom Z  ·  Drag: Scrub 3D",
                        survey.z.value_at(self.z_idx),
                        survey.z_domain.unit_label()
                    )),
            )
            .into_any_element()
    }
}

fn explicit_add_chip(
    id: impl Into<ElementId>,
    label: impl Into<gpui::SharedString>,
    accent: u32,
    on_click: impl Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .id(id.into())
        .px(px(8.))
        .py(px(4.))
        .rounded(px(5.))
        .bg(c(BG_CONTROL))
        .hover(|st| st.bg(c(BG_HOVER)))
        .border_1()
        .border_color(c(BORDER_SUBTLE))
        .cursor_pointer()
        .text_size(px(10.5))
        .text_color(c(accent))
        .on_mouse_down(MouseButton::Left, on_click)
        .child(label.into())
        .into_any_element()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn vertical_log_track(
    id_prefix: (&'static str, usize),
    name: &str,
    unit: &str,
    values: Vec<f32>,
    z_values: &[f32],
    z_min: f32,
    z_span: f32,
    (vmin, vmax): (f32, f32),
    color_hex: u32,
    fill_mode: TrackFillMode,
    symmetric_zero: bool,
    log_scale: bool,
    highlighted: bool,
    pinned: bool,
    active_z_frac: f32,
    brushed_z_band: Option<(f32, f32)>,
    markers: &[(f32, u32, String)],
    show_marker_labels: bool,
    on_pin: Box<dyn Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App)>,
    on_close: Box<dyn Fn(&MouseDownEvent, &mut gpui::Window, &mut gpui::App)>,
) -> AnyElement {
    let z_fracs: Vec<f32> = z_values.iter().map(|&z| (z - z_min) / z_span).collect();
    let markers_owned: Vec<(f32, u32)> = markers.iter().map(|&(f, h, _)| (f, h)).collect();
    let marker_labels: Vec<(f32, u32, String)> = if show_marker_labels {
        markers.to_vec()
    } else {
        Vec::new()
    };

    let fmt_val = |v: f32| -> String {
        if v.abs() >= 100_000.0 {
            format!("{:.2}M", v / 1_000_000.0)
        } else if v.abs() >= 100.0 {
            format!("{v:.0}")
        } else {
            format!("{v:.2}")
        }
    };

    let mut track_body = div()
        .flex_1()
        .w_full()
        .relative()
        .overflow_hidden()
        .cursor_ns_resize()
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let w = f32::from(bounds.size.width).max(4.0);
                    let h = f32::from(bounds.size.height).max(4.0);
                    let ox = f32::from(bounds.origin.x);
                    let oy = f32::from(bounds.origin.y);
                    let pad_x = 6.0f32;
                    let pw = (w - 2.0 * pad_x).max(2.0);
                    let span = (vmax - vmin).max(1e-6);
                    let log_lo = vmin.max(1e-3).log10();
                    let log_hi = vmax.max(vmin.max(1e-3) * 10.0).log10();
                    let log_span = (log_hi - log_lo).max(1e-6);
                    let map_fx = |v: f32| -> f32 {
                        if log_scale {
                            ((v.max(1e-3).log10() - log_lo) / log_span).clamp(0.0, 1.0)
                        } else {
                            ((v - vmin) / span).clamp(0.0, 1.0)
                        }
                    };

                    // Linked Crossplot brushed depth band highlight!
                    if let Some((bf0, bf1)) = brushed_z_band {
                        let by0 = oy + bf0 * h;
                        let bh = ((bf1 - bf0) * h).max(2.0);
                        window.paint_quad(gpui::fill(
                            Bounds::new(
                                point(bounds.origin.x, px(by0)),
                                gpui::size(bounds.size.width, px(bh)),
                            ),
                            rgba(0xfbbf2422),
                        ));
                    }

                    for i in 1..4 {
                        let gx = ox + pad_x + (i as f32 / 4.0) * pw;
                        window.paint_quad(gpui::fill(
                            Bounds::new(
                                point(px(gx), bounds.origin.y),
                                gpui::size(px(1.), bounds.size.height),
                            ),
                            if symmetric_zero && i == 2 {
                                c(BORDER_STRONG)
                            } else {
                                rgba(0xffffff0e)
                            },
                        ));
                    }
                    for i in 1..8 {
                        let gy = oy + (i as f32 / 8.0) * h;
                        window.paint_quad(gpui::fill(
                            Bounds::new(
                                point(bounds.origin.x, px(gy)),
                                gpui::size(bounds.size.width, px(1.)),
                            ),
                            rgba(0xffffff0c),
                        ));
                    }

                    let n = values.len().min(z_fracs.len());
                    if n >= 2 {
                        // Pixel-row decimation: cap fill quads to <= track height (at most 320 rows)
                        // while preserving peak excursions in each vertical bin.
                        let max_rows = (h.ceil() as usize).clamp(32, 320);
                        let stride = (n / max_rows).max(1);
                        let binned_n = n.div_ceil(stride).max(1);
                        let step_h = (h / (binned_n as f32).min(max_rows as f32)).max(1.4);
                        match fill_mode {
                            TrackFillMode::None => {}
                            TrackFillMode::GammaSandShale { cutoff_frac } => {
                                let cut_x = ox + pad_x + cutoff_frac * pw;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cut_x), bounds.origin.y),
                                        gpui::size(px(1.), bounds.size.height),
                                    ),
                                    rgba(0xfacc1540),
                                ));
                                for base in (0..n).step_by(stride) {
                                    let end = (base + stride).min(n);
                                    let mut sum_v = 0.0f32;
                                    let mut sum_z = 0.0f32;
                                    let mut cnt = 0usize;
                                    for i in base..end {
                                        let zf = z_fracs[i];
                                        let v = values[i];
                                        if (0.0..=1.0).contains(&zf) && v.is_finite() {
                                            sum_v += v;
                                            sum_z += zf;
                                            cnt += 1;
                                        }
                                    }
                                    if cnt == 0 {
                                        continue;
                                    }
                                    let fx = map_fx(sum_v / cnt as f32);
                                    let vx = ox + pad_x + fx * pw;
                                    let y = oy + (sum_z / cnt as f32) * h;
                                    if fx < cutoff_frac {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vx), px(y)),
                                                gpui::size(px((cut_x - vx).max(0.5)), px(step_h)),
                                            ),
                                            rgba(0xfacc1544),
                                        ));
                                    } else {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(cut_x), px(y)),
                                                gpui::size(px((vx - cut_x).max(0.5)), px(step_h)),
                                            ),
                                            rgba(0x47556944),
                                        ));
                                    }
                                }
                            }
                            TrackFillMode::LeftArea(rgba_col) => {
                                let left_x = ox + pad_x;
                                for base in (0..n).step_by(stride) {
                                    let end = (base + stride).min(n);
                                    let mut sum_v = 0.0f32;
                                    let mut sum_z = 0.0f32;
                                    let mut cnt = 0usize;
                                    for i in base..end {
                                        let zf = z_fracs[i];
                                        let v = values[i];
                                        if (0.0..=1.0).contains(&zf) && v.is_finite() {
                                            sum_v += v;
                                            sum_z += zf;
                                            cnt += 1;
                                        }
                                    }
                                    if cnt == 0 {
                                        continue;
                                    }
                                    let fx = map_fx(sum_v / cnt as f32);
                                    let y = oy + (sum_z / cnt as f32) * h;
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(left_x), px(y)),
                                            gpui::size(px((fx * pw).max(0.5)), px(step_h)),
                                        ),
                                        rgba(rgba_col),
                                    ));
                                }
                            }
                            TrackFillMode::SeismicVa => {
                                let zero_x = ox + pad_x + 0.5 * pw;
                                for base in (0..n).step_by(stride) {
                                    let end = (base + stride).min(n);
                                    let mut best_v = f32::NAN;
                                    let mut best_abs = -1.0f32;
                                    let mut best_z = 0.0f32;
                                    for i in base..end {
                                        let zf = z_fracs[i];
                                        let v = values[i];
                                        if (0.0..=1.0).contains(&zf) && v.is_finite() {
                                            let a = v.abs();
                                            if a > best_abs {
                                                best_abs = a;
                                                best_v = v;
                                                best_z = zf;
                                            }
                                        }
                                    }
                                    if !best_v.is_finite() {
                                        continue;
                                    }
                                    let fx = map_fx(best_v);
                                    let vx = ox + pad_x + fx * pw;
                                    let y = oy + best_z * h;
                                    if vx >= zero_x {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(zero_x), px(y)),
                                                gpui::size(px((vx - zero_x).max(0.5)), px(step_h)),
                                            ),
                                            rgba(0xef444466),
                                        ));
                                    } else {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vx), px(y)),
                                                gpui::size(px((zero_x - vx).max(0.5)), px(step_h)),
                                            ),
                                            rgba(0x3b82f666),
                                        ));
                                    }
                                }
                            }
                        }
                    }

                    // Formation markers across the track
                    for &(mf, mcol) in &markers_owned {
                        let y = oy + mf * h;
                        window.paint_quad(gpui::fill(
                            Bounds::new(
                                point(bounds.origin.x, px(y)),
                                gpui::size(bounds.size.width, px(1.2)),
                            ),
                            rgb(mcol),
                        ));
                    }

                    // Curve polyline
                    if n >= 2 {
                        let mut pb = PathBuilder::stroke(px(1.65));
                        let mut started = false;
                        for i in 0..n {
                            let zf = z_fracs[i];
                            let v = values[i];
                            if !v.is_finite() || !(-0.02..=1.02).contains(&zf) {
                                started = false;
                                continue;
                            }
                            let fx = map_fx(v);
                            let p = point(px(ox + pad_x + fx * pw), px(oy + zf * h));
                            if !started {
                                pb.move_to(p);
                                started = true;
                            } else {
                                pb.line_to(p);
                            }
                        }
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, rgb(color_hex));
                        }
                    }

                    // Synchronized active Z-Slice crosshair
                    if (0.0..=1.0).contains(&active_z_frac) {
                        let zy = oy + active_z_frac * h;
                        window.paint_quad(gpui::fill(
                            Bounds::new(
                                point(bounds.origin.x, px(zy)),
                                gpui::size(bounds.size.width, px(1.8)),
                            ),
                            c(ACCENT_INLINE),
                        ));
                    }
                },
            )
            .size_full(),
        );

    // Floating formation top labels on the first track of each well
    for (mf, mcol, mname) in marker_labels.into_iter().take(12) {
        if (0.02..=0.96).contains(&mf) {
            track_body = track_body.child(
                div()
                    .absolute()
                    .left(px(4.))
                    .top(gpui::relative(mf))
                    .mt(px(-11.))
                    .px(px(4.))
                    .py(px(0.5))
                    .rounded(px(3.))
                    .bg(rgba(0x0b0e14cc))
                    .text_size(px(8.5))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(rgb(mcol))
                    .child(mname),
            );
        }
    }

    div()
        .flex_1()
        .min_w(px(116.))
        .h_full()
        .flex()
        .flex_col()
        .rounded(px(7.))
        .bg(c(BG_CARD))
        .border_1()
        .border_color(if highlighted {
            c(color_hex)
        } else if pinned {
            c(0x4a3d1e)
        } else {
            c(BORDER_SUBTLE)
        })
        .overflow_hidden()
        .child(
            div()
                .h(px(46.))
                .px(px(8.))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .justify_center()
                .gap(px(2.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(color_hex))
                                .child(format!("{name} ({unit})")),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(3.))
                                .child(
                                    div()
                                        .id((id_prefix.0, id_prefix.1 * 2))
                                        .p(px(2.))
                                        .rounded(px(3.))
                                        .hover(|st| st.bg(c(BG_HOVER)))
                                        .cursor_pointer()
                                        .on_mouse_down(MouseButton::Left, move |ev, w, cx| {
                                            on_pin(ev, w, cx)
                                        })
                                        .child(icon(
                                            Icon::Pin,
                                            10.0,
                                            if pinned { ACCENT_HORIZON } else { TEXT_MUTED },
                                        )),
                                )
                                .child(
                                    div()
                                        .id((id_prefix.0, id_prefix.1 * 2 + 1))
                                        .px(px(3.))
                                        .rounded(px(3.))
                                        .hover(|st| st.bg(rgba(0xef444444)))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_MUTED))
                                        .on_mouse_down(MouseButton::Left, move |ev, w, cx| {
                                            on_close(ev, w, cx)
                                        })
                                        .child("✕"),
                                ),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .justify_between()
                        .text_size(px(9.5))
                        .text_color(c(TEXT_MUTED))
                        .child(fmt_val(vmin))
                        .child(fmt_val(vmax)),
                ),
        )
        .child(track_body)
        .into_any_element()
}
