use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use gpui::{
    AnyElement, Bounds, Context, Corners, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, ParentElement, PathBuilder, Pixels, RenderImage, ScrollDelta,
    ScrollWheelEvent, Styled, Window, canvas, div, point, px, rgb, rgba,
};
use image::{Frame, RgbaImage};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::{
    HorizonAttrMode, compute_isopach, extract_horizon_attribute, extract_horizon_rgb_probe,
    extract_proportional_stratal_slice, extract_rgt_stratal_slice, extract_stratal_rgb_probe,
};
use seis_io::{VolumeRole, extract_random_line};
use smallvec::SmallVec;

use crate::icons::{Icon, icon};
use crate::rgb_blend_dialog::{RgbProbeGeometry, RgbScalingMode, RgbSourceMode};
use crate::state::{InteractionMode, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, c,
};
use crate::viz_tabs::Map2DMode;
use crate::widgets::step_btn;

impl SeisWorkstation {
    /// Interactive 2D Seismic Section Window (vertical Inline / Crossline) OR 2D Map / Z-Slice Window
    /// (plan view with horizon Z-contours, fault traces, wellhead pierce points, and point pins),
    /// scoped strictly to `tab_idx`'s Object Tree checkboxes.
    pub fn render_view_2d(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let is_map = self
            .viz_tabs
            .get(tab_idx)
            .is_some_and(|t| t.kind == crate::viz_tabs::VizWindowKind::Map2D);
        let (axis, show_wiggles_raw, show_overlays, well_composite, map_mode, tab_vis) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                let ax = if is_map {
                    SliceAxis::ZSlice
                } else {
                    t.section_axis
                };
                (
                    ax,
                    t.section_wiggles,
                    t.section_overlays,
                    !is_map && t.section_well_composite,
                    if is_map { t.map_mode } else { Map2DMode::ZSlice },
                    Some(t.vis.clone()),
                )
            })
            .unwrap_or((
                if is_map {
                    SliceAxis::ZSlice
                } else {
                    self.section_2d_axis
                },
                self.section_2d_show_wiggles,
                self.section_2d_show_overlays,
                false,
                Map2DMode::ZSlice,
                None,
            ));

        let checked_wells_for_comp: Vec<usize> = (0..self.wells.len())
            .filter(|&wi| {
                tab_vis
                    .as_ref()
                    .and_then(|v| v.wells.get(wi).copied())
                    .unwrap_or(true)
            })
            .collect();

        let show_zslice_bg = !is_map
            || map_mode != Map2DMode::ZSlice
            || tab_vis
                .as_ref()
                .map(|v| v.show_zslice)
                .unwrap_or(true);
        let img = if well_composite {
            self.ensure_well_composite_image(&checked_wells_for_comp, window)
        } else if is_map && map_mode != Map2DMode::ZSlice {
            self.ensure_map_attr_image(map_mode, window)
        } else if show_zslice_bg {
            self.ensure_section_2d_image_for(axis, window, cx)
        } else {
            None
        };

        let survey = self.volume.survey().clone();
        let idx = self.slice_index(axis);
        let title = if well_composite {
            format!("Well Composite ({} wells)", checked_wells_for_comp.len())
        } else if is_map && map_mode != Map2DMode::ZSlice {
            if self.map_attr_summary.is_empty() {
                map_mode.label().to_string()
            } else {
                self.map_attr_summary.clone()
            }
        } else {
            match axis {
                SliceAxis::Inline => format!("Inline {}", survey.inline.value_at(idx)),
                SliceAxis::Crossline => format!("Crossline {}", survey.crossline.value_at(idx)),
                SliceAxis::ZSlice => format!(
                    "Z-Slice {:.0} {}",
                    survey.z.value_at(idx),
                    survey.z_domain.unit_label()
                ),
            }
        };

        let axis_btn = |id: &'static str, target: SliceAxis, lbl: &'static str, accent: u32| {
            let active = !well_composite && axis == target;
            div()
                .id(id)
                .px(px(8.))
                .py(px(3.))
                .rounded(px(5.))
                .bg(if active { c(accent) } else { c(BG_CONTROL) })
                .hover(move |s| {
                    if active {
                        s.bg(c(accent))
                    } else {
                        s.bg(c(BG_HOVER))
                    }
                })
                .cursor_pointer()
                .text_size(px(11.))
                .font_weight(if active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.focus_viz_tab(tab_idx);
                        this.section_2d_axis = target;
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx)
                            && tab.kind == crate::viz_tabs::VizWindowKind::Section2D
                        {
                            tab.section_axis = target;
                            tab.section_well_composite = false;
                            tab.title = format!("2D {}", target.label());
                        }
                        this.dirty_section_2d = true;
                        cx.notify();
                    }),
                )
                .child(lbl)
        };

        let mut left_controls = div().flex().items_center().gap(px(5.));
        if is_map {
            left_controls = left_controls.child(icon(Icon::Map2D, 13.0, ACCENT_HORIZON));
            for (mi, m) in [
                Map2DMode::ZSlice,
                Map2DMode::SpectralRgb,
                Map2DMode::HorizonProbeRgb,
                Map2DMode::HorizonRms,
                Map2DMode::HorizonAmplitude,
                Map2DMode::Isopach,
                Map2DMode::StratalRgt,
            ]
            .into_iter()
            .enumerate()
            {
                let active = map_mode == m;
                left_controls = left_controls.child(
                    div()
                        .id(("map-mode-btn", mi))
                        .px(px(6.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(if active {
                            c(ACCENT_HORIZON)
                        } else {
                            c(BG_CONTROL)
                        })
                        .hover(move |s| {
                            if active {
                                s.bg(c(ACCENT_HORIZON))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .text_size(px(10.))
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
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.focus_viz_tab(tab_idx);
                                // Avoid 1-click surprise: prompt for explicit RGB Blend / Probe config if not yet configured.
                                if matches!(m, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb)
                                    && !this.rgb_dialog.configured
                                {
                                    let geom = if m == Map2DMode::HorizonProbeRgb {
                                        RgbProbeGeometry::SingleHorizon
                                    } else {
                                        RgbProbeGeometry::ZSlice
                                    };
                                    this.open_rgb_blend_dialog(Some(geom));
                                    cx.notify();
                                    return;
                                }
                                if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                    tab.map_mode = m;
                                }
                                this.map_attr_cache_key = None;
                                cx.notify();
                            }),
                        )
                        .child(m.label()),
                );
            }
            if matches!(map_mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
                left_controls = left_controls.child(
                    div()
                        .id("map-edit-rgb-btn")
                        .px(px(7.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(ACCENT_BLUE))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(ACCENT_BLUE))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.open_rgb_blend_dialog(None);
                                cx.notify();
                            }),
                        )
                        .child("Edit Blend..."),
                );
            }
        } else {
            let z_btn_lbl = if survey.z_domain == seis_core::ZDomain::TimeMs {
                "Time Slice"
            } else {
                "Z-Slice"
            };
            left_controls = left_controls
                .child(axis_btn("v2d-il", SliceAxis::Inline, "Inline", ACCENT_INLINE))
                .child(axis_btn(
                    "v2d-xl",
                    SliceAxis::Crossline,
                    "Crossline",
                    ACCENT_CROSSLINE,
                ))
                .child(axis_btn(
                    "v2d-z",
                    SliceAxis::ZSlice,
                    z_btn_lbl,
                    ACCENT_ZSLICE,
                ))
                .child(
                    div()
                        .id("v2d-well-comp")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(5.))
                        .bg(if well_composite {
                            c(ACCENT_WELL)
                        } else {
                            c(BG_CONTROL)
                        })
                        .hover(move |s| {
                            if well_composite {
                                s.bg(c(ACCENT_WELL))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .text_size(px(10.5))
                        .font_weight(if well_composite {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if well_composite {
                            rgb(0x0b0e14)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.focus_viz_tab(tab_idx);
                                if let Some(tab) = this.viz_tabs.get_mut(tab_idx)
                                    && tab.kind == crate::viz_tabs::VizWindowKind::Section2D
                                {
                                    tab.section_well_composite = !tab.section_well_composite;
                                    tab.title = if tab.section_well_composite {
                                        "2D Well Section".into()
                                    } else {
                                        format!("2D {}", tab.section_axis.label())
                                    };
                                }
                                this.well_section_cache_key = None;
                                cx.notify();
                            }),
                        )
                        .child("Well Line"),
                );
        }
        left_controls = left_controls
            .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_SUBTLE)).mx(px(3.)))
            .child(step_btn(
                "v2d-prev",
                "−",
                cx.listener(move |this, _, _, cx| {
                    this.nudge_slice(axis, -1);
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .text_size(px(12.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_PRIMARY))
                    .mx(px(4.))
                    .child(title),
            )
            .child(step_btn(
                "v2d-next",
                "+",
                cx.listener(move |this, _, _, cx| {
                    this.nudge_slice(axis, 1);
                    cx.notify();
                }),
            ));

        let mut right_controls = div().flex().items_center().gap(px(5.));
        if !is_map {
            right_controls = right_controls.child(
                div()
                    .id("v2d-wiggles")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if show_wiggles_raw {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(if show_wiggles_raw {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.section_wiggles = !tab.section_wiggles;
                                this.section_2d_show_wiggles = tab.section_wiggles;
                            }
                            cx.notify();
                        }),
                    )
                    .child(icon(
                        Icon::Wiggles,
                        12.0,
                        if show_wiggles_raw {
                            0xffffff
                        } else {
                            TEXT_SECONDARY
                        },
                    ))
                    .child("Wiggles"),
            );
        }
        right_controls = right_controls
            .child(
                div()
                    .id("v2d-overlays")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if show_overlays {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(if show_overlays {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.section_overlays = !tab.section_overlays;
                                this.section_2d_show_overlays = tab.section_overlays;
                            }
                            cx.notify();
                        }),
                    )
                    .child(icon(
                        Icon::Overlay,
                        12.0,
                        if show_overlays {
                            0xffffff
                        } else {
                            TEXT_SECONDARY
                        },
                    ))
                    .child("Overlays"),
            )
            .child(
                div()
                    .id("v2d-palette")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if self.palette_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(c(TEXT_PRIMARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.palette_menu_open = !this.palette_menu_open;
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Palette, 12.0, ACCENT_ZSLICE))
                    .child(format!("{} ▾", self.primary_mapper.preset.name())),
            )
            .child(
                div()
                    .id("v2d-png")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(c(TEXT_PRIMARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.section_2d_axis = axis;
                            this.export_2d_png_dialog();
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Camera, 12.0, ACCENT_ZSLICE))
                    .child("PNG"),
            )
            .child(
                div()
                    .id("v2d-close")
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
            );

        let header = div()
            .h(px(34.))
            .px(px(10.))
            .bg(c(BG_HEADER))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .child(left_controls)
            .child(right_controls);

        // Per-pane bounds so two 2D tiles side-by-side each hit-test accurately!
        let bounds_cell: Rc<Cell<Bounds<Pixels>>> = Rc::new(Cell::new(Bounds::default()));
        let bounds_move = bounds_cell.clone();
        let bounds_down = bounds_cell.clone();
        let show_wiggles = !is_map && axis != SliceAxis::ZSlice && show_wiggles_raw;

        let active_slice = match axis {
            SliceAxis::Inline => self.inline_prim.clone(),
            SliceAxis::Crossline => self.crossline_prim.clone(),
            SliceAxis::ZSlice => self.zslice_prim.clone(),
        };
        let (clip_lo, clip_hi) = self.primary_mapper.effective_range();
        let clip_span = (clip_hi - clip_lo).max(1e-6);

        // Crosshair normalized fractions (cx_u, cx_v) of the other 2 slices
        let n_il_m1 = survey.n_il().saturating_sub(1).max(1) as f32;
        let n_xl_m1 = survey.n_xl().saturating_sub(1).max(1) as f32;
        let n_z_m1 = survey.n_z().saturating_sub(1).max(1) as f32;

        let (cross_u, cross_v, cross_u_col, cross_v_col) = match axis {
            SliceAxis::Inline => (
                self.xl_idx as f32 / n_xl_m1,
                self.z_idx as f32 / n_z_m1,
                ACCENT_CROSSLINE,
                ACCENT_ZSLICE,
            ),
            SliceAxis::Crossline => (
                self.il_idx as f32 / n_il_m1,
                self.z_idx as f32 / n_z_m1,
                ACCENT_INLINE,
                ACCENT_ZSLICE,
            ),
            SliceAxis::ZSlice => (
                self.xl_idx as f32 / n_xl_m1,
                self.il_idx as f32 / n_il_m1,
                ACCENT_CROSSLINE,
                ACCENT_INLINE,
            ),
        };

        // Precompute visible horizon polylines (vertical sections) OR Z-level intersection contours (2D Map)
        let mut horizon_paths: Vec<(u32, Vec<Option<(f32, f32)>>)> = Vec::new();
        let mut map_horizon_dots: Vec<(u32, f32, f32)> = Vec::new();
        if show_overlays {
            for (h_i, h) in self.horizons.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.horizons.get(h_i).copied())
                    .unwrap_or(h.visible);
                if !vis {
                    continue;
                }
                let col = rgba_f32_to_hex(h.color);
                match axis {
                    SliceAxis::Inline => {
                        let mut pts = Vec::new();
                        let il = self.il_idx.min(h.n_il.saturating_sub(1));
                        for xl in 0..h.n_xl {
                            pts.push(h.get(il, xl).map(|z| (xl as f32 / n_xl_m1, z / n_z_m1)));
                        }
                        horizon_paths.push((col, pts));
                    }
                    SliceAxis::Crossline => {
                        let mut pts = Vec::new();
                        let xl = self.xl_idx.min(h.n_xl.saturating_sub(1));
                        for il in 0..h.n_il {
                            pts.push(h.get(il, xl).map(|z| (il as f32 / n_il_m1, z / n_z_m1)));
                        }
                        horizon_paths.push((col, pts));
                    }
                    SliceAxis::ZSlice => {
                        // Plan-view Z-level contour band where this horizon intersects the current Z-slice
                        let z_target = self.z_idx as f32;
                        let step_il = (h.n_il / 80).max(1);
                        let step_xl = (h.n_xl / 80).max(1);
                        for il in (0..h.n_il).step_by(step_il) {
                            for xl in (0..h.n_xl).step_by(step_xl) {
                                if let Some(hz) = h.get(il, xl)
                                    && (hz - z_target).abs() <= 1.35
                                {
                                    map_horizon_dots.push((
                                        col,
                                        xl as f32 / n_xl_m1,
                                        il as f32 / n_il_m1,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Precompute nearby fault stick segments
        let mut fault_lines: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        if show_overlays {
            for (f_i, flt) in self.faults.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.faults.get(f_i).copied())
                    .unwrap_or(flt.visible);
                if !vis {
                    continue;
                }
                let col = rgba_f32_to_hex(flt.color);
                for stick in &flt.sticks {
                    let mut seg = Vec::new();
                    for pt in &stick.points {
                        if let Some((u, v)) =
                            project_point_to_2d(axis, idx as f32, pt[0], pt[1], pt[2], n_il_m1, n_xl_m1, n_z_m1, 3.5)
                        {
                            seg.push((u, v));
                        }
                    }
                    if seg.len() >= 2 {
                        fault_lines.push((col, seg));
                    }
                }
            }
        }

        // Precompute nearby wells & point sets (plus wellhead / pierce rings on 2D Maps!)
        let mut well_paths: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        let mut map_well_pins: Vec<(u32, f32, f32)> = Vec::new();
        let mut point_markers: Vec<(u32, f32, f32)> = Vec::new();
        if show_overlays {
            for (w_i, w) in self.wells.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.wells.get(w_i).copied())
                    .unwrap_or(w.visible);
                if !vis {
                    continue;
                }
                let col = rgba_f32_to_hex(w.color);
                if is_map {
                    // Find closest trajectory sample to current Z level (or wellhead)
                    if let Some(best) = w.trajectory.iter().min_by(|a, b| {
                        let da = (a[2] - self.z_idx as f32).abs();
                        let db = (b[2] - self.z_idx as f32).abs();
                        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        map_well_pins.push((col, best[1] / n_xl_m1, best[0] / n_il_m1));
                    }
                } else {
                    let mut seg = Vec::new();
                    for pt in w.trajectory.iter().step_by(3) {
                        if let Some((u, v)) = project_point_to_2d(
                            axis,
                            idx as f32,
                            pt[0],
                            pt[1],
                            pt[2],
                            n_il_m1,
                            n_xl_m1,
                            n_z_m1,
                            8.0,
                        ) {
                            seg.push((u, v));
                        }
                    }
                    if seg.len() >= 2 {
                        well_paths.push((col, seg));
                    }
                }
            }
            for (p_i, ps) in self.point_sets.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.point_sets.get(p_i).copied())
                    .unwrap_or(ps.visible);
                if !vis {
                    continue;
                }
                let col = rgba_f32_to_hex(ps.color);
                for pt in &ps.points {
                    if let Some((u, v)) = project_point_to_2d(
                        axis,
                        idx as f32,
                        pt.il_f,
                        pt.xl_f,
                        pt.z_f,
                        n_il_m1,
                        n_xl_m1,
                        n_z_m1,
                        10.0,
                    ) {
                        point_markers.push((col, u, v));
                    }
                }
            }
        }

        // Footer probe readout
        let probe = if let Some((il_f, xl_f, z_f, amp)) = self.section_2d_hover {
            format!(
                "IL {:.0}  ·  XL {:.0}  ·  Z {:.1} {}  ·  Amp {:+.3}   |   Click: Move Crosshair · Scroll: Step Slice",
                survey.inline.start as f32 + il_f * survey.inline.step as f32,
                survey.crossline.start as f32 + xl_f * survey.crossline.step as f32,
                survey.z.start + z_f * survey.z.step,
                survey.z_domain.unit_label(),
                amp
            )
        } else {
            format!(
                "2D {} View  ·  {}   |   Click: Jump Intersection · Scroll: Step Slice",
                axis.label(),
                self.primary_attrib.display_name()
            )
        };

        div()
            .id("view-2d-root")
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(header)
            .child(
                div()
                    .id("view-2d-canvas")
                    .flex_1()
                    .w_full()
                    .relative()
                    .cursor_crosshair()
                    .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, _, cx| {
                        let dy = match ev.delta {
                            ScrollDelta::Lines(p) => p.y,
                            ScrollDelta::Pixels(p) => f32::from(p.y),
                        };
                        if dy.abs() > 0.01 {
                            this.nudge_slice(axis, if dy > 0.0 { 1 } else { -1 });
                            this.note_interactive_motion();
                            cx.notify();
                        }
                    }))
                    .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                        if let Some((il_f, xl_f, z_f)) =
                            this.screen_to_2d_grid_in(axis, bounds_move.get(), ev.position)
                        {
                            let s = this.volume.survey();
                            let il = (il_f.round() as usize).min(s.n_il().saturating_sub(1));
                            let xl = (xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
                            let z = (z_f.round() as usize).min(s.n_z().saturating_sub(1));
                            let amp = this.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0);
                            this.section_2d_hover = Some((il_f, xl_f, z_f, amp));
                            cx.notify();
                        }
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            let Some((il_f, xl_f, z_f)) =
                                this.screen_to_2d_grid_in(axis, bounds_down.get(), ev.position)
                            else {
                                return;
                            };
                            if this.interaction_mode == InteractionMode::PickHorizonSeed {
                                let hit = seis_render::SlicePickHit {
                                    axis,
                                    il_f,
                                    xl_f,
                                    z_f,
                                    t: 0.0,
                                };
                                this.pick_horizon_seed_at_hit(hit);
                            } else if this.interaction_mode == InteractionMode::PickFaultStick {
                                let hit = seis_render::SlicePickHit {
                                    axis,
                                    il_f,
                                    xl_f,
                                    z_f,
                                    t: 0.0,
                                };
                                this.pick_fault_at_hit(hit);
                            } else if this.interaction_mode == InteractionMode::PickPoint {
                                this.pick_point_at(il_f, xl_f, z_f);
                            } else {
                                // Move orthogonal slices to clicked 2D position!
                                this.set_slice_index(SliceAxis::Inline, il_f.round() as usize);
                                this.set_slice_index(SliceAxis::Crossline, xl_f.round() as usize);
                                this.set_slice_index(SliceAxis::ZSlice, z_f.round() as usize);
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
                                if let Some(ri) = img.clone() {
                                    let _ = window.paint_image(
                                        bounds,
                                        Corners::all(px(0.)),
                                        ri,
                                        0,
                                        false,
                                    );
                                }

                                let w = f32::from(bounds.size.width).max(1.0);
                                let h = f32::from(bounds.size.height).max(1.0);
                                let ox = f32::from(bounds.origin.x);
                                let oy = f32::from(bounds.origin.y);

                                // Optional seismic wiggle traces drawn over color density
                                if show_wiggles && active_slice.width >= 2 && active_slice.height >= 2 {
                                    let step_x = (active_slice.width / 36).max(1);
                                    let trace_dx = (w / active_slice.width as f32) * step_x as f32;
                                    let amp_px = trace_dx * 0.48;
                                    let step_y = (active_slice.height / 140).max(1);

                                    for col_i in (0..active_slice.width).step_by(step_x) {
                                        let base_x = ox
                                            + (col_i as f32 / (active_slice.width - 1) as f32) * w;
                                        let mut pb = PathBuilder::stroke(px(1.0));
                                        let mut started = false;
                                        for row_i in (0..active_slice.height).step_by(step_y) {
                                            let v = active_slice.values
                                                [row_i * active_slice.width + col_i];
                                            let norm = ((v - clip_lo) / clip_span) * 2.0 - 1.0;
                                            let px_x = (base_x + norm.clamp(-1.3, 1.3) * amp_px)
                                                .clamp(ox, ox + w);
                                            let px_y = oy
                                                + (row_i as f32 / (active_slice.height - 1) as f32)
                                                    * h;
                                            let pt = point(px(px_x), px(px_y));
                                            if !started {
                                                pb.move_to(pt);
                                                started = true;
                                            } else {
                                                pb.line_to(pt);
                                            }
                                        }
                                        if let Ok(path) = pb.build() {
                                            window.paint_path(path, rgba(0x0b0e14cc));
                                        }
                                    }
                                }

                                if !show_overlays {
                                    return;
                                }

                                // Intersection crosshairs (where the orthogonal slices cross this 2D window)
                                let cx_x = ox + cross_u.clamp(0.0, 1.0) * w;
                                let cx_y = oy + cross_v.clamp(0.0, 1.0) * h;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(point(px(cx_x), bounds.origin.y), gpui::size(px(1.2), bounds.size.height)),
                                    c(cross_u_col),
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(point(bounds.origin.x, px(cx_y)), gpui::size(bounds.size.width, px(1.2))),
                                    c(cross_v_col),
                                ));

                                // Projected 3D Horizons
                                for (col, pts) in &horizon_paths {
                                    let mut pb = PathBuilder::stroke(px(2.2));
                                    let mut started = false;
                                    let mut prev_v: Option<f32> = None;
                                    for opt in pts {
                                        if let Some((u, v)) = *opt {
                                            if prev_v.is_some_and(|pv| (v - pv).abs() > 0.04) {
                                                started = false;
                                            }
                                            let p = point(px(ox + u * w), px(oy + v * h));
                                            if !started {
                                                pb.move_to(p);
                                                started = true;
                                            } else {
                                                pb.line_to(p);
                                            }
                                            prev_v = Some(v);
                                        } else {
                                            started = false;
                                            prev_v = None;
                                        }
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, rgb(*col));
                                    }
                                }

                                // Projected Fault Sticks
                                for (col, seg) in &fault_lines {
                                    let mut pb = PathBuilder::stroke(px(2.4));
                                    for (i, &(u, v)) in seg.iter().enumerate() {
                                        let p = point(px(ox + u * w), px(oy + v * h));
                                        if i == 0 {
                                            pb.move_to(p);
                                        } else {
                                            pb.line_to(p);
                                        }
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, rgb(*col));
                                    }
                                }

                                // Projected Wellbore Trajectories
                                for (col, seg) in &well_paths {
                                    let mut pb = PathBuilder::stroke(px(2.6));
                                    for (i, &(u, v)) in seg.iter().enumerate() {
                                        let p = point(px(ox + u * w), px(oy + v * h));
                                        if i == 0 {
                                            pb.move_to(p);
                                        } else {
                                            pb.line_to(p);
                                        }
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, rgb(*col));
                                    }
                                }

                                // 2D Map Horizon Z-Intersection Contours
                                for &(col, u, v) in &map_horizon_dots {
                                    let px_x = ox + u * w;
                                    let px_y = oy + v * h;
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 2.0), px(px_y - 2.0)),
                                                gpui::size(px(4.), px(4.)),
                                            ),
                                            rgb(col),
                                        )
                                        .corner_radii(px(2.)),
                                    );
                                }

                                // 2D Map Wellhead / Z-Pierce Symbols (ring + core dot)
                                for &(col, u, v) in &map_well_pins {
                                    let px_x = ox + u * w;
                                    let px_y = oy + v * h;
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 6.0), px(px_y - 6.0)),
                                                gpui::size(px(12.), px(12.)),
                                            ),
                                            rgba(0x0b0e14dd),
                                        )
                                        .corner_radii(px(6.)),
                                    );
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 4.0), px(px_y - 4.0)),
                                                gpui::size(px(8.), px(8.)),
                                            ),
                                            rgb(col),
                                        )
                                        .corner_radii(px(4.)),
                                    );
                                }

                                // Projected 3D Point Picks (bright squares + outline)
                                for &(col, u, v) in &point_markers {
                                    let px_x = ox + u * w;
                                    let px_y = oy + v * h;
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 4.5), px(px_y - 4.5)),
                                                gpui::size(px(9.), px(9.)),
                                            ),
                                            rgb(col),
                                        )
                                        .corner_radii(px(4.5)),
                                    );
                                }
                            },
                        )
                        .size_full(),
                    ),
            )
            .child(
                div()
                    .h(px(24.))
                    .px(px(10.))
                    .bg(c(BG_HEADER))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child(probe),
            )
            .into_any_element()
    }

    fn screen_to_2d_grid_in(
        &self,
        axis: SliceAxis,
        b: Bounds<Pixels>,
        pos: gpui::Point<gpui::Pixels>,
    ) -> Option<(f32, f32, f32)> {
        let w = f32::from(b.size.width);
        let h = f32::from(b.size.height);
        if w < 10.0 || h < 10.0 {
            return None;
        }
        let u = (f32::from(pos.x - b.origin.x) / w).clamp(0.0, 1.0);
        let v = (f32::from(pos.y - b.origin.y) / h).clamp(0.0, 1.0);
        let s = self.volume.survey();
        let max_il = s.n_il().saturating_sub(1) as f32;
        let max_xl = s.n_xl().saturating_sub(1) as f32;
        let max_z = s.n_z().saturating_sub(1) as f32;

        Some(match axis {
            SliceAxis::Inline => (self.il_idx as f32, u * max_xl, v * max_z),
            SliceAxis::Crossline => (u * max_il, self.xl_idx as f32, v * max_z),
            SliceAxis::ZSlice => (v * max_il, u * max_xl, self.z_idx as f32),
        })
    }

    /// Build/cache a 2D Plan Map image for Horizon Attribute, Isopach, or Stratal RGT slicing.
    fn ensure_map_attr_image(
        &mut self,
        mode: Map2DMode,
        window: &mut Window,
    ) -> Option<Arc<RenderImage>> {
        let mode_tag = match mode {
            Map2DMode::ZSlice => return None,
            Map2DMode::HorizonRms => 1u8,
            Map2DMode::HorizonAmplitude => 2u8,
            Map2DMode::Isopach => 3u8,
            Map2DMode::StratalRgt => 4u8,
            Map2DMode::SpectralRgb => 5u8,
            Map2DMode::HorizonProbeRgb => 6u8,
        };
        let extra_hash = if matches!(mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
            self.rgb_dialog.render_hash()
        } else {
            0
        };
        let key = (
            self.volumes.active_id().0,
            self.active_horizon,
            self.z_idx,
            mode_tag,
            extra_hash,
        );
        if self.map_attr_cache_key == Some(key) && self.map_attr_image.is_some() {
            return self.map_attr_image.clone();
        }
        if let Some(old) = self.map_attr_image.take() {
            window.drop_image(old).ok();
        }

        // Helper: map 3 channel arrays into an RgbaImage with percentile clip, optional log stretch,
        // and Balanced noise-safe gain floor (prevents dead noise bands from stretching to 255).
        let render_rgb_grids = |n_il: usize,
                                n_xl: usize,
                                r_vals: &[f32],
                                g_vals: &[f32],
                                b_vals: &[f32],
                                clip_pct: f32,
                                scaling_mode: RgbScalingMode,
                                log_scale: bool|
         -> RgbaImage {
            let transform = |v: f32| -> f32 {
                let a = v.abs();
                if log_scale { (1.0 + a * 8.0).ln() } else { a }
            };
            let chan_scale = |arr: &[f32]| -> f32 {
                let mut finite: Vec<f32> = arr
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(transform)
                    .collect();
                if finite.is_empty() {
                    return 1.0;
                }
                let k = ((finite.len() - 1) as f32 * clip_pct.clamp(0.5, 0.999)) as usize;
                let (_, nth, _) = finite.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
                (*nth).max(1e-5)
            };
            let mut sr = chan_scale(r_vals);
            let mut sg = chan_scale(g_vals);
            let mut sb = chan_scale(b_vals);
            if scaling_mode == RgbScalingMode::Balanced {
                // Enforce a shared noise floor (35% of strongest channel) so weak/noise bands
                // do not blow up into bright confetti.
                let floor = sr.max(sg).max(sb) * 0.35;
                sr = sr.max(floor);
                sg = sg.max(floor);
                sb = sb.max(floor);
            }

            let mut rgba = RgbaImage::new(n_xl as u32, n_il as u32);
            for il in 0..n_il {
                for xl in 0..n_xl {
                    let idx = il * n_xl + xl;
                    let (rv, gv, bv) = (r_vals[idx], g_vals[idx], b_vals[idx]);
                    if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
                        rgba.put_pixel(xl as u32, il as u32, image::Rgba([13, 17, 24, 255]));
                        continue;
                    }
                    let r = ((transform(rv) / sr).clamp(0.0, 1.0) * 255.0) as u8;
                    let g = ((transform(gv) / sg).clamp(0.0, 1.0) * 255.0) as u8;
                    let b = ((transform(bv) / sb).clamp(0.0, 1.0) * 255.0) as u8;
                    rgba.put_pixel(xl as u32, il as u32, image::Rgba([r, g, b, 255]));
                }
            }
            rgba
        };

        // Resolve the 3 unstretched source bricks according to explicit RgbSourceMode
        if matches!(mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
            let cfg = self.rgb_dialog.clone();
            let (r_brick, g_brick, b_brick, src_summary) =
                if cfg.source_mode == RgbSourceMode::ExistingVolumes {
                    let load_vol = |vid| {
                        let e = self
                            .volumes
                            .get(vid)
                            .cloned()
                            .unwrap_or_else(|| self.volumes.active().clone());
                        let s = e.store.survey().clone();
                        (e.meta.name, e.store.read_brick(TrcKeyZSampling::full(&s)))
                    };
                    let (nr, br) = load_vol(cfg.vol_r_id);
                    let (ng, bg) = load_vol(cfg.vol_g_id);
                    let (nb, bb) = load_vol(cfg.vol_b_id);
                    (br, bg, bb, format!("R:{nr} · G:{ng} · B:{nb}"))
                } else {
                    let Some(rgb_res) = self.ensure_spectral_rgb_cache() else {
                        return None;
                    };
                    let mstr = match cfg.gsd_mode {
                        seis_attrib::GsdMode::Correlation => "Corr",
                        seis_attrib::GsdMode::Convolution => "Conv",
                    };
                    (
                        rgb_res.low_band.clone(),
                        rgb_res.mid_band.clone(),
                        rgb_res.high_band.clone(),
                        format!(
                            "GSD ({mstr} {:.0}c {:+.0}°) · R:{:.0} G:{:.0} B:{:.0} Hz",
                            cfg.cycles,
                            cfg.phase_deg,
                            cfg.freqs_hz[0],
                            cfg.freqs_hz[1],
                            cfg.freqs_hz[2]
                        ),
                    )
                };

            if mode == Map2DMode::SpectralRgb {
                let z_idx = self.z_idx;
                let s = self.volume.survey().clone();
                let z_phys = s.z.value_at(z_idx);
                let z_unit = s.z_domain.unit_label();
                let n_il = r_brick
                    .layout
                    .n_il
                    .min(g_brick.layout.n_il)
                    .min(b_brick.layout.n_il);
                let n_xl = r_brick
                    .layout
                    .n_xl
                    .min(g_brick.layout.n_xl)
                    .min(b_brick.layout.n_xl);
                let zc = z_idx.min(
                    r_brick
                        .layout
                        .n_z
                        .min(g_brick.layout.n_z)
                        .min(b_brick.layout.n_z)
                        .saturating_sub(1),
                );
                let mut r_grid = vec![0.0f32; n_il * n_xl];
                let mut g_grid = vec![0.0f32; n_il * n_xl];
                let mut b_grid = vec![0.0f32; n_il * n_xl];
                for il in 0..n_il {
                    for xl in 0..n_xl {
                        let idx = il * n_xl + xl;
                        r_grid[idx] = r_brick.get(il, xl, zc);
                        g_grid[idx] = g_brick.get(il, xl, zc);
                        b_grid[idx] = b_brick.get(il, xl, zc);
                    }
                }
                let rgba = render_rgb_grids(
                    n_il,
                    n_xl,
                    &r_grid,
                    &g_grid,
                    &b_grid,
                    cfg.clip_pct,
                    cfg.scaling_mode,
                    cfg.log_scale,
                );
                self.map_attr_summary = format!("Z={z_phys:.0} {z_unit} · {src_summary}");
                let frame = Frame::new(rgba);
                let ri = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
                self.map_attr_image = Some(ri.clone());
                self.map_attr_cache_key = Some(key);
                return Some(ri);
            }

            // Frequency-Safe Horizon / Proportional Stratal RGB Probe using explicit user choices
            let smooth_passes = if cfg.smooth_horizon { 3 } else { 0 };
            let prep_h = |h: &seis_interp::Horizon3D| {
                if cfg.smooth_horizon || cfg.fill_horizon_gaps {
                    h.smoothed_filled(smooth_passes, cfg.fill_horizon_gaps)
                } else {
                    h.clone()
                }
            };
            let probe = if cfg.geometry == RgbProbeGeometry::ProportionalStratal
                && self.horizons.len() >= 2
            {
                let h0 = prep_h(&self.horizons[cfg.top_horizon_idx.min(self.horizons.len() - 1)]);
                let h1 = prep_h(&self.horizons[cfg.base_horizon_idx.min(self.horizons.len() - 1)]);
                extract_stratal_rgb_probe(
                    &r_brick,
                    &g_brick,
                    &b_brick,
                    &h0,
                    &h1,
                    cfg.stratal_alpha,
                    cfg.probe_half_window,
                    cfg.freqs_hz,
                )
            } else if let Some(h_raw) = self
                .horizons
                .get(cfg.horizon_idx.min(self.horizons.len().saturating_sub(1)))
            {
                let h = prep_h(h_raw);
                extract_horizon_rgb_probe(
                    &r_brick,
                    &g_brick,
                    &b_brick,
                    &h,
                    cfg.probe_half_window,
                    cfg.freqs_hz,
                )
            } else {
                self.map_attr_summary =
                    "Pick >= 1 horizon or click 'Edit Blend...' to choose Planar Z-Slice".into();
                return None;
            };

            let rgba = render_rgb_grids(
                probe.n_il,
                probe.n_xl,
                &probe.r_grid,
                &probe.g_grid,
                &probe.b_grid,
                cfg.clip_pct,
                cfg.scaling_mode,
                cfg.log_scale,
            );
            self.map_attr_summary = format!(
                "{} · {src_summary} ({} pts)",
                probe.label, probe.valid_count
            );
            let frame = Frame::new(rgba);
            let ri = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
            self.map_attr_image = Some(ri.clone());
            self.map_attr_cache_key = Some(key);
            return Some(ri);
        }
        let survey = self.volume.survey().clone();
        let raw_brick = self.volume.read_brick(TrcKeyZSampling::full(&survey));
        let map = match mode {
            Map2DMode::HorizonRms => {
                let h = self.horizons.get(self.active_horizon)?;
                extract_horizon_attribute(&raw_brick, h, HorizonAttrMode::RmsWindow { half_window: 4 })
            }
            Map2DMode::HorizonAmplitude => {
                let h = self.horizons.get(self.active_horizon)?;
                extract_horizon_attribute(&raw_brick, h, HorizonAttrMode::Amplitude)
            }
            Map2DMode::Isopach => {
                if self.horizons.len() < 2 {
                    self.map_attr_summary = "Isopach requires >= 2 horizons".into();
                    return None;
                }
                let (m, crossings) = compute_isopach(&self.horizons[0], &self.horizons[1], &survey);
                self.map_attr_summary = format!(
                    "{} · mean {:.1} {} ({crossings} cross)",
                    m.name, m.mean, m.unit
                );
                m
            }
            Map2DMode::StratalRgt => {
                if let Some(rgt_e) = self.volumes.get_by_role(VolumeRole::RelativeGeologicTime) {
                    let rgt_brick = rgt_e.store.read_brick(TrcKeyZSampling::full(&survey));
                    let target_rgt = survey.z.value_at(self.z_idx);
                    extract_rgt_stratal_slice(&raw_brick, &rgt_brick, target_rgt)
                } else if self.horizons.len() >= 2 {
                    let alpha = self.z_idx as f32 / survey.n_z().saturating_sub(1).max(1) as f32;
                    extract_proportional_stratal_slice(
                        &raw_brick,
                        &self.horizons[0],
                        &self.horizons[1],
                        alpha,
                    )
                } else {
                    self.map_attr_summary = "Run Flattener or pick 2 horizons for Stratal slice".into();
                    return None;
                }
            }
            Map2DMode::ZSlice | Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb => return None,
        };

        if mode != Map2DMode::Isopach {
            self.map_attr_summary = format!(
                "{} · [{:.2} .. {:.2}] ({} pts)",
                map.name, map.min, map.max, map.valid_count
            );
        }
        let abs_max = map.min.abs().max(map.max.abs()).max(1e-5);
        let mapper = ColorMapper {
            preset: if map.symmetric {
                ColormapPreset::SeismicRwb
            } else {
                ColormapPreset::Turbo
            },
            clip_min: if map.symmetric { -abs_max } else { map.min },
            clip_max: if map.symmetric {
                abs_max
            } else {
                map.max.max(map.min + 1e-5)
            },
            symmetric: map.symmetric,
            reverse: false,
            opacity: 1.0,
        };
        let mut rgba = RgbaImage::new(map.n_xl as u32, map.n_il as u32);
        for il in 0..map.n_il {
            for xl in 0..map.n_xl {
                let v = map.values[il * map.n_xl + xl];
                let px_rgba = if v.is_finite() {
                    mapper.map_rgba(v)
                } else {
                    [13, 17, 24, 255]
                };
                rgba.put_pixel(xl as u32, il as u32, image::Rgba(px_rgba));
            }
        }
        let frame = Frame::new(rgba);
        let ri = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
        self.map_attr_image = Some(ri.clone());
        self.map_attr_cache_key = Some(key);
        Some(ri)
    }

    /// Build/cache a composite arbitrary seismic section threading through all checked wells!
    fn ensure_well_composite_image(
        &mut self,
        checked_wells: &[usize],
        window: &mut Window,
    ) -> Option<Arc<RenderImage>> {
        let key = (self.volumes.active_id().0, checked_wells.to_vec());
        if self.well_section_cache_key == Some(key.clone()) && self.well_section_image.is_some() {
            return self.well_section_image.clone();
        }
        if let Some(old) = self.well_section_image.take() {
            window.drop_image(old).ok();
        }
        let survey = self.volume.survey().clone();
        let mut waypoints: Vec<[f32; 2]> = Vec::new();
        let mut well_indices: Vec<usize> = Vec::new();
        for &wi in checked_wells {
            if let Some(w) = self.wells.get(wi)
                && let Some(&top) = w.trajectory.first()
            {
                waypoints.push([top[0], top[1]]);
                well_indices.push(wi);
            }
        }
        if waypoints.len() < 2 {
            waypoints = crate::state::default_random_waypoints(&survey);
        }
        let sec = extract_random_line(self.volume.as_ref(), &waypoints);
        let width = sec.slice.width.max(1);
        let height = sec.slice.height.max(1);
        let mut rgba = RgbaImage::new(width as u32, height as u32);
        for z in 0..height {
            for x in 0..width {
                let v = sec.slice.values[z * width + x];
                rgba.put_pixel(
                    x as u32,
                    z as u32,
                    image::Rgba(self.primary_mapper.map_rgba(v)),
                );
            }
        }
        // Compute normalized u position of each well along the composite line + draw vertical well sticks
        self.well_section_markers.clear();
        let z_span = (survey.z.stop() - survey.z.start).max(1e-5);
        for &wi in &well_indices {
            let w = &self.wells[wi];
            let Some(&top) = w.trajectory.first() else {
                continue;
            };
            let mut best_x = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (x, &[ci, cx_p]) in sec.trace_coords.iter().enumerate() {
                let d2 = (ci - top[0]).powi(2) + (cx_p - top[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_x = x;
                }
            }
            let u = best_x as f32 / (width.saturating_sub(1).max(1) as f32);
            let mlist: Vec<(String, f32)> = w
                .markers
                .iter()
                .map(|m| (m.name.clone(), ((m.z_value - survey.z.start) / z_span).clamp(0.0, 1.0)))
                .collect();
            // Paint crisp bright vertical well stick directly onto the composite section raster
            let col_px = [
                (w.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                (w.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                (w.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                255u8,
            ];
            for z in 0..height {
                rgba.put_pixel(best_x as u32, z as u32, image::Rgba(col_px));
            }
            for (_, mv) in &mlist {
                let mz = (mv * (height - 1) as f32).round() as usize;
                let lo = best_x.saturating_sub(3);
                let hi = (best_x + 3).min(width - 1);
                for x in lo..=hi {
                    rgba.put_pixel(x as u32, mz as u32, image::Rgba([255, 255, 255, 255]));
                }
            }
            self.well_section_markers
                .push((w.name.clone(), u, w.color, mlist));
        }

        let frame = Frame::new(rgba);
        let ri = Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)));
        self.well_section_image = Some(ri.clone());
        self.well_section_cache_key = Some(key);
        Some(ri)
    }
}

#[allow(clippy::too_many_arguments)]
fn project_point_to_2d(
    axis: SliceAxis,
    slice_idx: f32,
    il_f: f32,
    xl_f: f32,
    z_f: f32,
    n_il_m1: f32,
    n_xl_m1: f32,
    n_z_m1: f32,
    tol: f32,
) -> Option<(f32, f32)> {
    match axis {
        SliceAxis::Inline => {
            ((il_f - slice_idx).abs() <= tol).then_some((xl_f / n_xl_m1, z_f / n_z_m1))
        }
        SliceAxis::Crossline => {
            ((xl_f - slice_idx).abs() <= tol).then_some((il_f / n_il_m1, z_f / n_z_m1))
        }
        SliceAxis::ZSlice => {
            ((z_f - slice_idx).abs() <= tol).then_some((xl_f / n_xl_m1, il_f / n_il_m1))
        }
    }
}

fn rgba_f32_to_hex(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

// Keep unused-import-free references if needed
#[allow(dead_code)]
const _ACCENTS: [u32; 2] = [ACCENT_HORIZON, ACCENT_FAULT];
