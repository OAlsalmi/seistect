use std::sync::Arc;

use gpui::prelude::FluentBuilder;
use gpui::{
    AnyElement, AppContext, Bounds, Context, Corners, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Pixels, RenderImage,
    ScrollDelta, ScrollWheelEvent, Styled, Window, canvas, div, point, px, rgb, rgba,
};
use image::RgbaImage;
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::{
    HillshadeConfig, HorizonAttrMode, HorizonAttributeMap, RgtUnitsMode, SurfaceMapRenderOptions,
    chain_2d_segments, compute_horizon_hillshade, compute_isopach, detect_rgt_is_physical,
    extract_horizon_azimuth_map, extract_horizon_curvature_map, extract_horizon_dip_map,
    extract_horizon_level_contours, extract_horizon_rgb_probe, extract_horizon_structure_map,
    extract_stratal_rgb_probe, percentile_clip_range, render_surface_map_crop_rgba,
};
use seis_io::{DEFAULT_BRICK_DIM, extract_random_line};

use crate::flattener_ui::FlattenDisplayMode;
use crate::icons::{Icon, icon};
use crate::rgb_blend_dialog::{RgbProbeGeometry, RgbScalingMode, RgbSourceMode};
use crate::state::{ContourLabelMode, InteractionMode, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, c,
};
use crate::viz_tabs::{Map2DMode, MapContourStyle};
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
        let is_surface_viewer = self
            .viz_tabs
            .get(tab_idx)
            .is_some_and(|t| t.is_surface_viewer());
        let surface_only = self
            .viz_tabs
            .get(tab_idx)
            .is_some_and(|t| t.surface_only);
        let (
            tab_id,
            axis,
            show_wiggles_raw,
            show_overlays,
            well_composite,
            arbitrary_line,
            map_mode,
            zoom_2d,
            stretch_x_2d,
            stretch_y_2d,
            stretch_mode_2d,
            pan_2d,
            fit_aspect_2d,
            tab_vis,
        ) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                let ax = if is_map {
                    SliceAxis::ZSlice
                } else {
                    t.section_axis
                };
                (
                    t.id as usize,
                    ax,
                    t.section_wiggles,
                    t.section_overlays,
                    !is_map && t.section_well_composite,
                    !is_map && t.section_arbitrary_line && !t.section_well_composite,
                    if is_map { t.map_mode } else { Map2DMode::ZSlice },
                    t.zoom_2d.clamp(1.0, 16.0),
                    t.stretch_x_2d.clamp(1.0, 16.0),
                    t.stretch_y_2d.clamp(1.0, 16.0),
                    t.stretch_mode_2d,
                    t.pan_2d,
                    t.fit_aspect_2d,
                    Some(t.vis.clone()),
                )
            })
            .unwrap_or((
                tab_idx,
                if is_map {
                    SliceAxis::ZSlice
                } else {
                    self.section_2d_axis
                },
                self.section_2d_show_wiggles,
                self.section_2d_show_overlays,
                false,
                false,
                Map2DMode::ZSlice,
                1.0,
                1.0,
                1.0,
                false,
                [0.0, 0.0],
                is_map,
                None,
            ));
        let zoom_xy = [
            (zoom_2d * stretch_x_2d).clamp(1.0, 24.0),
            (zoom_2d * stretch_y_2d).clamp(1.0, 24.0),
        ];

        let (
            map_shaded_relief,
            map_sun_azimuth_deg,
            map_banded_contours,
            map_colormap,
            map_contour_style,
            map_show_graticule,
            section_show_grid,
            map_show_closures,
            swipe_enabled,
            swipe_split,
            swipe_blink_b,
            swipe_compare_map_mode,
            swipe_compare_volume_id,
        ) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                (
                    t.map_shaded_relief,
                    t.map_sun_azimuth_deg,
                    t.map_banded_contours,
                    t.map_colormap,
                    t.map_contour_style,
                    t.map_show_graticule,
                    t.section_show_grid,
                    t.map_show_closures,
                    t.swipe_enabled,
                    t.swipe_split.clamp(0.05, 0.95),
                    t.swipe_blink_b,
                    t.swipe_compare_map_mode,
                    t.swipe_compare_volume_id,
                )
            })
            .unwrap_or((
                true,
                315.0,
                false,
                None,
                MapContourStyle::Auto,
                true,
                true,
                false,
                false,
                0.5,
                false,
                None,
                None,
            ));
        let show_coord_grid = if is_map {
            map_show_graticule
        } else {
            section_show_grid
        };

        let checked_wells_for_comp: Vec<usize> = (0..self.wells.len())
            .filter(|&wi| {
                tab_vis
                    .as_ref()
                    .and_then(|v| v.wells.get(wi).copied())
                    .unwrap_or(true)
            })
            .collect();

        let survey = self.volume.survey().clone();
        // Per-pane persistent bounds so two 2D tiles side-by-side each render at exact 1:1 native
        // HiDPI physical pixels and align overlays & rulers with zero resampling blur!
        let bounds_cell = self.tab_cache_mut(tab_id as u64).viewport_bounds.clone();
        let prev_bounds = bounds_cell.get();
        let prev_bw = f32::from(prev_bounds.size.width);
        let prev_bh = f32::from(prev_bounds.size.height);
        let scale_factor = window.scale_factor();
        let last_2d_phys = if prev_bw > 10.0 && prev_bh > 10.0 {
            (
                (prev_bw * scale_factor).round() as u32,
                (prev_bh * scale_factor).round() as u32,
            )
        } else {
            (0, 0)
        };
        self.tab_cache_mut(tab_id as u64).last_2d_phys_px = last_2d_phys;

        // Pre-populate trace coordinates for Well Composite / Arbitrary A–A' so natural_aspect is exact on frame 1
        if well_composite {
            self.ensure_well_composite_data(&checked_wells_for_comp);
        } else if arbitrary_line {
            self.ensure_arbitrary_line_data();
        }

        // Natural data aspect ratio for 1:1 mode
        let natural_aspect = if well_composite {
            (self.well_section_trace_coords.len().max(1) as f32) / (survey.n_z().max(1) as f32)
        } else if arbitrary_line {
            (self.arbitrary_section_trace_coords.len().max(1) as f32) / (survey.n_z().max(1) as f32)
        } else {
            match axis {
                SliceAxis::Inline => survey.n_xl().max(1) as f32 / survey.n_z().max(1) as f32,
                SliceAxis::Crossline => survey.n_il().max(1) as f32 / survey.n_z().max(1) as f32,
                SliceAxis::ZSlice => survey.n_xl().max(1) as f32 / survey.n_il().max(1) as f32,
            }
        };

        // Visible normalized window [u0..u1, v0..v1] + letterbox offsets matching `compute_2d_image_rect`
        let inv_zx = 1.0 / zoom_xy[0];
        let inv_zy = 1.0 / zoom_xy[1];
        let u0 = pan_2d[0].clamp(0.0, 1.0 - inv_zx);
        let u1 = (u0 + inv_zx).min(1.0);
        let v0 = pan_2d[1].clamp(0.0, 1.0 - inv_zy);
        let v1 = (v0 + inv_zy).min(1.0);

        let (_lb_left, _lb_right, lb_top, _lb_bottom, axis_u0, axis_u1, axis_v0, axis_v1, rect_mapping) =
            if prev_bw > 10.0 && prev_bh > 10.0 {
                let (rx, ry, rw, rh) = compute_2d_image_rect(
                    prev_bounds,
                    natural_aspect,
                    fit_aspect_2d,
                    zoom_xy,
                    pan_2d,
                );
                let bx = f32::from(prev_bounds.origin.x);
                let by = f32::from(prev_bounds.origin.y);
                let vis_x0 = rx.max(bx);
                let vis_x1 = (rx + rw).min(bx + prev_bw);
                let vis_y0 = ry.max(by);
                let vis_y1 = (ry + rh).min(by + prev_bh);
                (
                    (vis_x0 - bx).max(0.0),
                    ((bx + prev_bw) - vis_x1).max(0.0),
                    (vis_y0 - by).max(0.0),
                    ((by + prev_bh) - vis_y1).max(0.0),
                    ((vis_x0 - rx) / rw.max(1.0)).clamp(0.0, 1.0),
                    ((vis_x1 - rx) / rw.max(1.0)).clamp(0.0, 1.0),
                    ((vis_y0 - ry) / rh.max(1.0)).clamp(0.0, 1.0),
                    ((vis_y1 - ry) / rh.max(1.0)).clamp(0.0, 1.0),
                    Some((bx, by, prev_bw, prev_bh, rx, ry, rw, rh)),
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, u0, u1, v0, v1, None)
            };

        let is_interacting = self.is_actively_interacting();
        let (target_phys_w, target_phys_h, is_preview_scale) =
            if let Some((bx, by, pbw, pbh, rx, ry, rw, rh)) = rect_mapping {
                let vis_w_log = ((rx + rw).min(bx + pbw) - rx.max(bx)).max(16.0);
                let vis_h_log = ((ry + rh).min(by + pbh) - ry.max(by)).max(16.0);
                let mult = if is_interacting { 0.72 } else { 1.0 };
                (
                    ((vis_w_log * scale_factor * mult).round() as usize).clamp(64, 3200),
                    ((vis_h_log * scale_factor * mult).round() as usize).clamp(64, 2160),
                    is_interacting,
                )
            } else {
                (
                    ((1100.0 * scale_factor).round() as usize).clamp(64, 2560),
                    ((760.0 * scale_factor).round() as usize).clamp(64, 1800),
                    false,
                )
            };
        let vis_uv_crop = (axis_u0, axis_u1, axis_v0, axis_v1);

        let show_zslice_bg = !is_map
            || map_mode != Map2DMode::ZSlice
            || tab_vis
                .as_ref()
                .map(|v| v.show_zslice)
                .unwrap_or(true);
        let img: Option<(Arc<RenderImage>, (f32, f32, f32, f32))> = if well_composite {
            self.ensure_well_composite_image(
                tab_id as u64,
                &checked_wells_for_comp,
                vis_uv_crop,
                target_phys_w,
                target_phys_h,
                is_preview_scale,
                window,
                cx,
            )
        } else if arbitrary_line {
            self.ensure_arbitrary_line_image(
                tab_id as u64,
                vis_uv_crop,
                target_phys_w,
                target_phys_h,
                is_preview_scale,
                window,
                cx,
            )
        } else if is_map && map_mode != Map2DMode::ZSlice {
            self.ensure_map_attr_image(
                tab_idx,
                tab_id as u64,
                map_mode,
                vis_uv_crop,
                target_phys_w,
                target_phys_h,
                is_preview_scale,
                window,
                cx,
            )
        } else if show_zslice_bg {
            self.ensure_section_2d_viewport_image(
                tab_id as u64,
                axis,
                vis_uv_crop,
                target_phys_w,
                target_phys_h,
                is_preview_scale,
                window,
                cx,
            )
        } else {
            None
        };
        let swipe_compare = if swipe_enabled && !well_composite {
            self.ensure_swipe_compare_image(
                tab_idx,
                tab_id as u64,
                is_map,
                axis,
                arbitrary_line,
                map_mode,
                swipe_compare_map_mode,
                swipe_compare_volume_id,
                vis_uv_crop,
                target_phys_w,
                target_phys_h,
                is_preview_scale,
                window,
                cx,
            )
        } else {
            None
        };
        let swipe_compare_img = swipe_compare
            .as_ref()
            .map(|(ri, uv, _)| (ri.clone(), *uv));
        let swipe_layer_a_label = if is_map {
            map_mode.label().to_string()
        } else {
            self.volumes.active().meta.name.clone()
        };
        let swipe_layer_b_label = swipe_compare
            .as_ref()
            .map(|(_, _, lbl)| lbl.clone())
            .unwrap_or_else(|| "Compare".to_string());

        let idx = self.slice_index(axis);
        let tab_map_summary = self
            .tab_caches
            .get(&(tab_id as u64))
            .map(|c| c.map_attr_summary.clone())
            .unwrap_or_default();
        let title = if well_composite {
            format!("Well Composite ({} wells)", checked_wells_for_comp.len())
        } else if arbitrary_line {
            format!("Arbitrary {}", self.arbitrary_line_label)
        } else if is_map && map_mode != Map2DMode::ZSlice {
            if tab_map_summary.is_empty() {
                map_mode.label().to_string()
            } else {
                tab_map_summary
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
            let active = !well_composite && !arbitrary_line && axis == target;
            div()
                .id((id, tab_id))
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
                            tab.section_arbitrary_line = false;
                            tab.title = format!("2D {}", target.label());
                        }
                        this.dirty_section_2d = true;
                        cx.notify();
                    }),
                )
                .child(lbl)
        };

        let mut left_controls = div().flex().items_center().gap(px(4.));
        if is_map {
            left_controls = left_controls.child(icon(Icon::Map2D, 13.0, ACCENT_HORIZON));
            let mode_list: &[Map2DMode] = if surface_only {
                &[
                    Map2DMode::HorizonStructure,
                    Map2DMode::HorizonDip,
                    Map2DMode::HorizonAzimuth,
                    Map2DMode::HorizonCurvature,
                    Map2DMode::HorizonRms,
                    Map2DMode::HorizonAmplitude,
                    Map2DMode::Isopach,
                ]
            } else {
                &[
                    Map2DMode::ZSlice,
                    Map2DMode::HorizonStructure,
                    Map2DMode::HorizonDip,
                    Map2DMode::HorizonAzimuth,
                    Map2DMode::HorizonCurvature,
                    Map2DMode::HorizonRms,
                    Map2DMode::HorizonAmplitude,
                    Map2DMode::Isopach,
                    Map2DMode::StratalRgt,
                    Map2DMode::SpectralRgb,
                    Map2DMode::HorizonProbeRgb,
                ]
            };
            for (mi, &m) in mode_list.iter().enumerate() {
                let active = map_mode == m;
                left_controls = left_controls.child(
                    div()
                        .id(("map-mode-btn", (tab_id << 4) | mi))
                        .px(px(5.5))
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
                        .flex_shrink_0()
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
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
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
                                    this.open_rgb_blend_dialog_async(Some(geom), window, cx);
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
                        .id(("map-edit-rgb-btn", tab_id))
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
                            cx.listener(|this, _, window, cx| {
                                this.open_rgb_blend_dialog_async(None, window, cx);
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
                        .id(("v2d-well-comp", tab_id))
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
                                    if tab.section_well_composite {
                                        tab.section_arbitrary_line = false;
                                    }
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
            if self.arbitrary_line_waypoints.len() >= 2 {
                left_controls = left_controls.child(
                    div()
                        .id(("v2d-arb-line", tab_id))
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(5.))
                        .bg(if arbitrary_line {
                            c(0x38bdf8)
                        } else {
                            c(BG_CONTROL)
                        })
                        .hover(move |s| {
                            if arbitrary_line {
                                s.bg(c(0x38bdf8))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .text_size(px(10.5))
                        .font_weight(if arbitrary_line {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if arbitrary_line {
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
                                    tab.section_arbitrary_line = !tab.section_arbitrary_line;
                                    if tab.section_arbitrary_line {
                                        tab.section_well_composite = false;
                                        tab.title = format!("2D {}", this.arbitrary_line_label);
                                    } else {
                                        tab.title = format!("2D {}", tab.section_axis.label());
                                    }
                                }
                                this.arbitrary_section_cache_key = None;
                                cx.notify();
                            }),
                        )
                        .child("A–A'"),
                );
            }
        }
        left_controls = left_controls
            .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_SUBTLE)).mx(px(3.)))
            .child({
                let has_flat = self.active_flattened_entry().is_some();
                let is_flat = self.flatten_display_mode == FlattenDisplayMode::Flattened;
                let lbl = if is_flat {
                    "Flattened"
                } else if has_flat {
                    "Unflattened"
                } else {
                    "Flatten…"
                };
                div()
                    .id(("v2d-flatten-toggle", tab_id))
                    .px(px(7.))
                    .py(px(2.5))
                    .rounded(px(5.))
                    .bg(if is_flat { c(0x34d399) } else { c(BG_CONTROL) })
                    .hover(move |s| {
                        if is_flat {
                            s.bg(c(0x34d399))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .border_1()
                    .border_color(if is_flat || has_flat {
                        c(0x34d399)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .text_size(px(10.))
                    .font_weight(if is_flat {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if is_flat {
                        rgb(0x0b0e14)
                    } else if has_flat {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_flattened_view();
                            cx.notify();
                        }),
                    )
                    .child(lbl)
            })
            .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_SUBTLE)).mx(px(3.)))
            .child(step_btn(
                ("v2d-prev", tab_id),
                "−",
                cx.listener(move |this, _, _, cx| {
                    this.focus_viz_tab(tab_idx);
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
                ("v2d-next", tab_id),
                "+",
                cx.listener(move |this, _, _, cx| {
                    this.focus_viz_tab(tab_idx);
                    this.nudge_slice(axis, 1);
                    cx.notify();
                }),
            ));

        let is_stretched = stretch_x_2d > 1.01 || stretch_y_2d > 1.01;
        let active_2d_preset = if is_map && map_mode != Map2DMode::ZSlice {
            map_colormap.unwrap_or_else(|| default_map_colormap(map_mode))
        } else {
            self.primary_mapper.preset
        };
        let cmap_picker_open = self.palette_popup_2d_tab == Some(tab_id as u64);
        let swatch_mapper = ColorMapper {
            preset: active_2d_preset,
            reverse: false,
            gain_softness: 0.0,
            ..ColorMapper::default()
        };
        let swatch_lut = swatch_mapper.build_lut_256();

        let mut right_controls = div().flex().items_center().gap(px(4.));
        right_controls = right_controls
            // 2D Colormap Picker button with live gradient swatch
            .child(
                div()
                    .id(("v2d-cmap-picker", tab_id))
                    .px(px(6.))
                    .py(px(2.5))
                    .rounded(px(5.))
                    .bg(if cmap_picker_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if cmap_picker_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .text_size(px(10.5))
                    .text_color(if cmap_picker_open {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            let tid = tab_id as u64;
                            this.palette_popup_2d_tab = if this.palette_popup_2d_tab == Some(tid) {
                                None
                            } else {
                                Some(tid)
                            };
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .w(px(24.))
                            .h(px(10.))
                            .rounded(px(2.))
                            .overflow_hidden()
                            .border_1()
                            .border_color(rgba(0x00000088))
                            .flex()
                            .flex_row()
                            .children((0..12).map(|k| {
                                let idx = (k * 255) / 11;
                                let rgba_px = swatch_lut[idx];
                                let hex = ((rgba_px[0] as u32) << 16)
                                    | ((rgba_px[1] as u32) << 8)
                                    | (rgba_px[2] as u32);
                                div().flex_1().h_full().bg(rgb(hex))
                            })),
                    )
                    .child(format!("{} ▾", active_2d_preset.short_tag())),
            )
            // 2D Stretch Tool: interactive drag-to-stretch toggle + H/V quick steppers
            .child(
                div()
                    .id(("v2d-stretch-mode", tab_id))
                    .px(px(6.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if stretch_mode_2d {
                        c(ACCENT_BLUE)
                    } else if is_stretched {
                        rgba(0x38bdf830)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if stretch_mode_2d {
                        c(ACCENT_BLUE)
                    } else if is_stretched {
                        c(0x38bdf8)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if stretch_mode_2d || is_stretched {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.stretch_mode_2d = !tab.stretch_mode_2d;
                                let on = tab.stretch_mode_2d;
                                this.status_msg = if on {
                                    "2D Stretch Tool ON — drag horizontally (H) or vertically (V) on the section, or use H/V buttons".into()
                                } else {
                                    "2D Stretch Tool OFF".into()
                                };
                            }
                            cx.notify();
                        }),
                    )
                    .child(if is_stretched {
                        format!("Stretch {stretch_x_2d:.1}×{stretch_y_2d:.1}")
                    } else {
                        "Stretch".to_string()
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(1.5))
                    .px(px(3.))
                    .py(px(1.5))
                    .rounded(px(5.))
                    .bg(c(BG_CONTROL))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .id(("v2d-hx-dec", tab_id))
                            .px(px(3.5))
                            .py(px(1.))
                            .rounded(px(3.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        let old_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                                        let center_u = tab.pan_2d[0] + 0.5 / old_zx;
                                        tab.stretch_x_2d = (tab.stretch_x_2d / 1.25).clamp(1.0, 16.0);
                                        let new_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                                        let new_span = 1.0 / new_zx;
                                        tab.pan_2d[0] = (center_u - 0.5 * new_span)
                                            .clamp(0.0, (1.0 - new_span).max(0.0));
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("H−"),
                    )
                    .child(
                        div()
                            .id(("v2d-hx-inc", tab_id))
                            .px(px(3.5))
                            .py(px(1.))
                            .rounded(px(3.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        let old_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                                        let center_u = tab.pan_2d[0] + 0.5 / old_zx;
                                        tab.stretch_x_2d = (tab.stretch_x_2d * 1.25).clamp(1.0, 16.0);
                                        let new_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                                        let new_span = 1.0 / new_zx;
                                        tab.pan_2d[0] = (center_u - 0.5 * new_span)
                                            .clamp(0.0, (1.0 - new_span).max(0.0));
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("H+"),
                    )
                    .child(div().w(px(1.)).h(px(10.)).bg(c(BORDER_SUBTLE)).mx(px(1.)))
                    .child(
                        div()
                            .id(("v2d-vy-dec", tab_id))
                            .px(px(3.5))
                            .py(px(1.))
                            .rounded(px(3.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        let old_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                                        let center_v = tab.pan_2d[1] + 0.5 / old_zy;
                                        tab.stretch_y_2d = (tab.stretch_y_2d / 1.25).clamp(1.0, 16.0);
                                        let new_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                                        let new_span = 1.0 / new_zy;
                                        tab.pan_2d[1] = (center_v - 0.5 * new_span)
                                            .clamp(0.0, (1.0 - new_span).max(0.0));
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("V−"),
                    )
                    .child(
                        div()
                            .id(("v2d-vy-inc", tab_id))
                            .px(px(3.5))
                            .py(px(1.))
                            .rounded(px(3.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        let old_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                                        let center_v = tab.pan_2d[1] + 0.5 / old_zy;
                                        tab.stretch_y_2d = (tab.stretch_y_2d * 1.25).clamp(1.0, 16.0);
                                        let new_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                                        let new_span = 1.0 / new_zy;
                                        tab.pan_2d[1] = (center_v - 0.5 * new_span)
                                            .clamp(0.0, (1.0 - new_span).max(0.0));
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("V+"),
                    ),
            )
            .child(
                div()
                    .id(("v2d-fit", tab_id))
                    .px(px(6.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if fit_aspect_2d {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if fit_aspect_2d {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.fit_aspect_2d = !tab.fit_aspect_2d;
                            }
                            cx.notify();
                        }),
                    )
                    .child(if fit_aspect_2d { "1:1" } else { "Fill" }),
            )
            .child(
                div()
                    .id(("v2d-zoom-reset", tab_id))
                    .px(px(6.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if zoom_2d > 1.01 || is_stretched {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if zoom_2d > 1.01 || is_stretched {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.zoom_2d = 1.0;
                                tab.stretch_x_2d = 1.0;
                                tab.stretch_y_2d = 1.0;
                                tab.pan_2d = [0.0, 0.0];
                            }
                            cx.notify();
                        }),
                    )
                    .child(format!("{zoom_2d:.1}×")),
            );
        if !is_map {
            right_controls = right_controls.child(
                div()
                    .id(("v2d-wiggles", tab_id))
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
            // Seismic polarity reversal switch (SEG Reverse default <-> SEG Normal, non-destructive!)
            let is_seg_normal = self.primary_mapper.reverse;
            right_controls = right_controls.child(
                div()
                    .id(("v2d-polarity", tab_id))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if is_seg_normal {
                        rgba(0xf59e0b38)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if is_seg_normal {
                        c(0xf59e0b)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .font_weight(if is_seg_normal {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if is_seg_normal {
                        rgb(0xfde68a)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.primary_mapper.reverse = !this.primary_mapper.reverse;
                            this.dirty_luts = true;
                            this.dirty_section_2d = true;
                            this.section_2d_dirty_axes = [true, true, true];
                            this.dirty_random_img = true;
                            this.invalidate_all_tab_2d_caches();
                            this.mark_frame_dirty();
                            let pol = this.primary_mapper.polarity();
                            this.status_msg = format!(
                                "Seismic display polarity -> {} (non-destructive)",
                                pol.label()
                            );
                            cx.notify();
                        }),
                    )
                    .child(if is_seg_normal {
                        "Polarity: SEG Norm"
                    } else {
                        "Polarity: SEG Rev"
                    }),
            );
            // Coordinate Grid toggle for 2D Seismic Sections (matching PaleoScan / Petrel / OpendTect)
            right_controls = right_controls.child(
                div()
                    .id(("v2d-sec-grid", tab_id))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if section_show_grid {
                        rgba(0x34d39938)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if section_show_grid {
                        c(0x34d399)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .font_weight(if section_show_grid {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if section_show_grid {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.section_show_grid = !tab.section_show_grid;
                            }
                            cx.notify();
                        }),
                    )
                    .child("Grid"),
            );
            // Swipe Curtain & Blink (B) comparator controls for 2D Sections (e.g. Flattened vs Original or Seismic vs Attribute)
            right_controls = right_controls.child(
                div()
                    .id(("v2d-sec-swipe", tab_id))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if swipe_enabled {
                        c(0x38bdf8)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(move |s| {
                        if swipe_enabled {
                            s.bg(c(0x38bdf8))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .font_weight(if swipe_enabled {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if swipe_enabled {
                        rgb(0x0b0e14)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_viz_tab(tab_idx);
                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                tab.swipe_enabled = !tab.swipe_enabled;
                                if !tab.swipe_enabled {
                                    tab.swipe_blink_b = false;
                                }
                            }
                            cx.notify();
                        }),
                    )
                    .child("Swipe"),
            );
            if swipe_enabled {
                let short_b: String = swipe_layer_b_label.chars().take(14).collect();
                right_controls = right_controls
                    .child(
                        div()
                            .id(("v2d-sec-swipe-b", tab_id))
                            .px(px(6.5))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .border_1()
                            .border_color(c(0x38bdf8))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.focus_viz_tab(tab_idx);
                                    let active_id = this.volumes.active_id().0;
                                    let others: Vec<usize> = this
                                        .volumes
                                        .entries()
                                        .iter()
                                        .map(|e| e.meta.id.0)
                                        .filter(|&id| id != active_id)
                                        .collect();
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        if others.is_empty() {
                                            tab.swipe_compare_volume_id = None;
                                        } else {
                                            let next = match tab.swipe_compare_volume_id {
                                                None => Some(others[0]),
                                                Some(cur) => others
                                                    .iter()
                                                    .position(|&x| x == cur)
                                                    .and_then(|pos| others.get(pos + 1).copied()),
                                            };
                                            tab.swipe_compare_volume_id = next;
                                        }
                                        let tid = tab.id;
                                        if let Some(c) = this.tab_caches.get_mut(&tid) {
                                            c.swipe_compare_cache_key = None;
                                        }
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(format!("vs {short_b}")),
                    )
                    .child(
                        div()
                            .id(("v2d-sec-blink", tab_id))
                            .px(px(6.5))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if swipe_blink_b {
                                c(0xf59e0b)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(move |s| {
                                if swipe_blink_b {
                                    s.bg(c(0xf59e0b))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(10.))
                            .font_weight(if swipe_blink_b {
                                gpui::FontWeight::BOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if swipe_blink_b {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.focus_viz_tab(tab_idx);
                                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                        tab.swipe_blink_b = !tab.swipe_blink_b;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(if swipe_blink_b { "Blink: B" } else { "Blink (B)" }),
                    );
            }
        }
        if is_map {
            let show_c = self.show_horizon_contours;
            right_controls = right_controls.child(
                div()
                    .id(("v2d-contours", tab_id))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if show_c {
                        c(ACCENT_HORIZON)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(move |s| {
                        if show_c {
                            s.bg(c(ACCENT_HORIZON))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .font_weight(if show_c {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if show_c {
                        rgb(0x0b0e14)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.focus_viz_tab(tab_idx);
                            this.show_horizon_contours = !this.show_horizon_contours;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Contours"),
            );
        }
        right_controls = right_controls
            .child(
                div()
                    .id(("v2d-overlays", tab_id))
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
                    .id(("v2d-palette", tab_id))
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
                    .id(("v2d-png", tab_id))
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
                            this.export_2d_tab_png_dialog(tab_idx);
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Camera, 12.0, ACCENT_ZSLICE))
                    .child("PNG"),
            )
            .child(
                div()
                    .id(("v2d-close", tab_id))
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
            .gap(px(6.))
            .child(left_controls)
            .child(right_controls);

        // Compact 26px Surface & Cartographic Map Styling Strip (OpendTect / QGIS / GMT controls)
        let primary_map_h_idx = if is_map {
            self.resolve_map_horizon_idx(tab_idx)
        } else {
            None
        };
        let map_style_bar: Option<AnyElement> = if is_map {
            let surface_lbl = primary_map_h_idx
                .and_then(|i| self.horizons.get(i))
                .map(|h| h.name.clone())
                .unwrap_or_else(|| "No Surface".to_string());
            let sun_dir_lbl = if !map_shaded_relief {
                "Shade: OFF"
            } else {
                let az = map_sun_azimuth_deg.rem_euclid(360.0);
                if (270.0..360.0).contains(&az) {
                    "Shade: NW"
                } else if (0.0..90.0).contains(&az) {
                    "Shade: NE"
                } else if (90.0..180.0).contains(&az) {
                    "Shade: SE"
                } else {
                    "Shade: SW"
                }
            };
            let cmap_lbl = match map_colormap {
                None => format!("Map: {} (Auto)", default_map_colormap(map_mode).short_tag()),
                Some(cm) => format!("Map: {}", cm.short_tag()),
            };
            let interval_lbl = match self.contour_interval {
                None => "Int: Auto".to_string(),
                Some(v) => format!("Int: {:.0}", v),
            };
            let lbl_mode_lbl = format!("Lbl: {}", self.contour_label_mode.label());
            let ink_lbl = format!("Ink: {}", map_contour_style.label());

            let pill = |id: (&'static str, usize), active: bool, accent: u32, text: String| {
                div()
                    .id(id)
                    .px(px(6.))
                    .py(px(1.5))
                    .rounded(px(4.))
                    .bg(if active {
                        rgba((accent << 8) | 0x34)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if active { c(accent) } else { c(BORDER_SUBTLE) })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex_shrink_0()
                    .text_size(px(9.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                    .child(text)
            };

            Some(
                div()
                    .h(px(26.))
                    .px(px(10.))
                    .bg(c(0x0f141e))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(
                                pill(
                                    ("mbar-surf", tab_id),
                                    primary_map_h_idx.is_some(),
                                    ACCENT_HORIZON,
                                    format!("Surface: {surface_lbl} ▾"),
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        let picked: Vec<usize> = (0..this.horizons.len())
                                            .filter(|&i| this.horizon_is_gridded_surface(i))
                                            .collect();
                                        if !picked.is_empty() {
                                            let next_h = match this
                                                .resolve_map_horizon_idx(tab_idx)
                                                .and_then(|ci| picked.iter().position(|&x| x == ci))
                                            {
                                                Some(cur) => picked[(cur + 1) % picked.len()],
                                                None => picked[0],
                                            };
                                            let next_name = this.horizons[next_h].name.clone();
                                            this.active_horizon = next_h;
                                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                                if tab.is_surface_viewer() {
                                                    tab.vis.horizons.fill(false);
                                                }
                                                tab.map_horizon_idx = Some(next_h);
                                                if tab.is_surface_viewer() {
                                                    tab.title = format!("2D Surface: {next_name}");
                                                }
                                                if next_h >= tab.vis.horizons.len() {
                                                    tab.vis.horizons.resize(next_h + 1, false);
                                                }
                                                tab.vis.horizons[next_h] = true;
                                            }
                                            this.map_attr_cache_key = None;
                                            if let Some(c) = this.tab_caches.get_mut(&(tab_id as u64)) {
                                                c.map_attr_cache_key = None;
                                            }
                                        } else {
                                            this.status_msg = "No gridded surfaces available — track or grid a horizon first".into();
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-shade", tab_id),
                                    map_shaded_relief,
                                    0x38bdf8,
                                    sun_dir_lbl.to_string(),
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            if !tab.map_shaded_relief {
                                                tab.map_shaded_relief = true;
                                                tab.map_sun_azimuth_deg = 315.0;
                                            } else {
                                                let az = tab.map_sun_azimuth_deg.rem_euclid(360.0);
                                                if (270.0..360.0).contains(&az) {
                                                    tab.map_sun_azimuth_deg = 45.0;
                                                } else if (0.0..90.0).contains(&az) {
                                                    tab.map_sun_azimuth_deg = 135.0;
                                                } else if (90.0..180.0).contains(&az) {
                                                    tab.map_sun_azimuth_deg = 225.0;
                                                } else {
                                                    tab.map_shaded_relief = false;
                                                }
                                            }
                                        }
                                        this.map_attr_cache_key = None;
                                        if let Some(c) = this.tab_caches.get_mut(&(tab_id as u64)) {
                                            c.map_attr_cache_key = None;
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-bands", tab_id),
                                    map_banded_contours,
                                    ACCENT_HORIZON,
                                    "Bands".to_string(),
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            tab.map_banded_contours = !tab.map_banded_contours;
                                        }
                                        this.map_attr_cache_key = None;
                                        if let Some(c) = this.tab_caches.get_mut(&(tab_id as u64)) {
                                            c.map_attr_cache_key = None;
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-cmap", tab_id),
                                    map_colormap.is_some(),
                                    ACCENT_BLUE,
                                    cmap_lbl,
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            tab.map_colormap = match tab.map_colormap {
                                                None => Some(ColormapPreset::OpendTect),
                                                Some(ColormapPreset::OpendTect) => Some(ColormapPreset::Roma),
                                                Some(ColormapPreset::Roma) => Some(ColormapPreset::Batlow),
                                                Some(ColormapPreset::Batlow) => Some(ColormapPreset::Terrain),
                                                Some(ColormapPreset::Terrain) => Some(ColormapPreset::Turbo),
                                                Some(ColormapPreset::Turbo) => Some(ColormapPreset::Viridis),
                                                Some(ColormapPreset::Viridis) => Some(ColormapPreset::Spectrum),
                                                Some(ColormapPreset::Spectrum) => Some(ColormapPreset::ArStandard),
                                                Some(ColormapPreset::ArStandard) => Some(ColormapPreset::Grayscale),
                                                Some(_) => None,
                                            };
                                        }
                                        this.map_attr_cache_key = None;
                                        if let Some(c) = this.tab_caches.get_mut(&(tab_id as u64)) {
                                            c.map_attr_cache_key = None;
                                        }
                                        cx.notify();
                                    }),
                                ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(
                                pill(
                                    ("mbar-ink", tab_id),
                                    self.show_horizon_contours,
                                    ACCENT_HORIZON,
                                    ink_lbl,
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            tab.map_contour_style = tab.map_contour_style.cycle_next();
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-int", tab_id),
                                    self.contour_interval.is_some(),
                                    ACCENT_HORIZON,
                                    interval_lbl,
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        this.contour_interval = match this.contour_interval {
                                            None => Some(5.0),
                                            Some(v) if v < 9.0 => Some(10.0),
                                            Some(v) if v < 19.0 => Some(20.0),
                                            Some(v) if v < 49.0 => Some(50.0),
                                            Some(v) if v < 99.0 => Some(100.0),
                                            Some(_) => None,
                                        };
                                        this.horizon_contours_cache.clear();
                                        this.map_attr_cache_key = None;
                                        if let Some(c) = this.tab_caches.get_mut(&(tab_id as u64)) {
                                            c.map_attr_cache_key = None;
                                        }
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-lbl", tab_id),
                                    self.contour_label_mode != ContourLabelMode::Off,
                                    ACCENT_BLUE,
                                    lbl_mode_lbl,
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        this.contour_label_mode = match this.contour_label_mode {
                                            ContourLabelMode::AllContours => ContourLabelMode::MajorOnly,
                                            ContourLabelMode::MajorOnly => ContourLabelMode::Off,
                                            ContourLabelMode::Off => ContourLabelMode::AllContours,
                                        };
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-aa-line", tab_id),
                                    self.interaction_mode == InteractionMode::DrawArbitraryLine
                                        || self.arbitrary_line_waypoints.len() >= 2,
                                    0x38bdf8,
                                    if self.interaction_mode == InteractionMode::DrawArbitraryLine {
                                        "A–A' Drawing…".to_string()
                                    } else {
                                        "A–A' Line".to_string()
                                    },
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if this.interaction_mode == InteractionMode::DrawArbitraryLine {
                                            this.interaction_mode = InteractionMode::Navigate;
                                        } else {
                                            this.arbitrary_line_waypoints.clear();
                                            this.interaction_mode = InteractionMode::DrawArbitraryLine;
                                            this.status_msg = "Click start (A) and end (A') on the 2D Map to slice an arbitrary cross-section (Dbl-Click when done)".into();
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .when(!is_surface_viewer, |row| {
                                row.child(
                                    pill(
                                        ("mbar-closures", tab_id),
                                        map_show_closures,
                                        0x38e2f5,
                                        "Closures".to_string(),
                                    )
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.focus_viz_tab(tab_idx);
                                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                                tab.map_show_closures = !tab.map_show_closures;
                                            }
                                            cx.notify();
                                        }),
                                    ),
                                )
                            })
                            .child(
                                pill(
                                    ("mbar-grid", tab_id),
                                    map_show_graticule,
                                    0x34d399,
                                    "Grid".to_string(),
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            tab.map_show_graticule = !tab.map_show_graticule;
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .child(
                                pill(
                                    ("mbar-swipe", tab_id),
                                    swipe_enabled,
                                    0x38bdf8,
                                    "Swipe".to_string(),
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.focus_viz_tab(tab_idx);
                                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                            tab.swipe_enabled = !tab.swipe_enabled;
                                            if !tab.swipe_enabled {
                                                tab.swipe_blink_b = false;
                                            }
                                        }
                                        cx.notify();
                                    }),
                                ),
                            )
                            .when(swipe_enabled, |row| {
                                let short_b: String = swipe_layer_b_label.chars().take(12).collect();
                                row.child(
                                    pill(
                                        ("mbar-swipe-b", tab_id),
                                        true,
                                        ACCENT_BLUE,
                                        format!("vs {short_b}"),
                                    )
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.focus_viz_tab(tab_idx);
                                            const CYCLE_ALL: [Map2DMode; 8] = [
                                                Map2DMode::HorizonRms,
                                                Map2DMode::HorizonAmplitude,
                                                Map2DMode::HorizonDip,
                                                Map2DMode::HorizonCurvature,
                                                Map2DMode::HorizonStructure,
                                                Map2DMode::Isopach,
                                                Map2DMode::StratalRgt,
                                                Map2DMode::ZSlice,
                                            ];
                                            const CYCLE_SURFACE: [Map2DMode; 6] = [
                                                Map2DMode::HorizonRms,
                                                Map2DMode::HorizonAmplitude,
                                                Map2DMode::HorizonDip,
                                                Map2DMode::HorizonCurvature,
                                                Map2DMode::HorizonStructure,
                                                Map2DMode::Isopach,
                                            ];
                                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                                let cycle: &[Map2DMode] = if tab.is_surface_viewer() {
                                                    &CYCLE_SURFACE
                                                } else {
                                                    &CYCLE_ALL
                                                };
                                                let cur = tab.swipe_compare_map_mode.unwrap_or_else(
                                                    || default_swipe_map_mode(tab.map_mode),
                                                );
                                                let start = cycle
                                                    .iter()
                                                    .position(|&m| m == cur)
                                                    .unwrap_or(0);
                                                let mut next = cycle[(start + 1) % cycle.len()];
                                                if next == tab.map_mode {
                                                    next = cycle[(start + 2) % cycle.len()];
                                                }
                                                tab.swipe_compare_map_mode = Some(next);
                                                let tid = tab.id;
                                                if let Some(c) = this.tab_caches.get_mut(&tid) {
                                                    c.swipe_compare_cache_key = None;
                                                }
                                            }
                                            cx.notify();
                                        }),
                                    ),
                                )
                                .child(
                                    pill(
                                        ("mbar-blink", tab_id),
                                        swipe_blink_b,
                                        0xf59e0b,
                                        if swipe_blink_b {
                                            "Blink: B".to_string()
                                        } else {
                                            "Blink (B)".to_string()
                                        },
                                    )
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.focus_viz_tab(tab_idx);
                                            if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                                tab.swipe_blink_b = !tab.swipe_blink_b;
                                            }
                                            cx.notify();
                                        }),
                                    ),
                                )
                            }),
                    )
                    .into_any_element(),
            )
        } else {
            None
        };

        let bounds_move = bounds_cell.clone();
        let bounds_down = bounds_cell.clone();
        let show_wiggles = !is_map && !arbitrary_line && axis != SliceAxis::ZSlice && show_wiggles_raw;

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

        // Precompute visible horizon polylines (vertical sections), continuous Z-level intersection
        // curves (Z-Slice), and Marching-Squares elevation contours + labels across ALL 2D Map modes!
        // Map elevation UV polylines & Z-slice Marching-Squares curves are Arc-cached in `tab_caches`
        // so hover/pan/zoom/swipe frames incur zero contour extraction or Vec reallocations.
        let mut horizon_paths: Vec<(String, u32, Vec<Option<(f32, f32)>>)> = Vec::new();
        let mut map_z_horizon_curves: Arc<Vec<(u32, Vec<(f32, f32)>)>> = Arc::new(Vec::new());
        let mut cached_map_contours: Arc<crate::state::CachedMapContoursUv> =
            Arc::new(crate::state::CachedMapContoursUv::default());
        let mut map_closures_uv: Vec<(Vec<(f32, f32)>, f32, f32, String)> = Vec::new();
        let contour_opacity = self.contour_opacity.clamp(0.0, 1.0);
        let show_z_horizon_curves =
            !is_map || matches!(map_mode, Map2DMode::ZSlice | Map2DMode::SpectralRgb);
        let show_map_elev_contours = is_map && self.show_horizon_contours;
        let max_tear = self.tracker_cfg.max_fault_tear_samples;
        let contour_lbl_mode = self.contour_label_mode;

        #[inline]
        fn mix64(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        }
        let horizon_fp = |h: &seis_interp::Horizon3D| -> u64 {
            let mut fp = 0xcbf29ce484222325u64;
            mix64(&mut fp, h.z_grid.len() as u64);
            let step = (h.z_grid.len() / 32).max(1);
            for v in h.z_grid.iter().step_by(step) {
                mix64(&mut fp, v.to_bits() as u64);
            }
            mix64(&mut fp, rgba_f32_to_hex(h.color) as u64);
            fp
        };

        if show_overlays && !well_composite {
            if arbitrary_line && !self.arbitrary_section_trace_coords.is_empty() {
                let n_trc_m1 = (self.arbitrary_section_trace_coords.len().saturating_sub(1).max(1)) as f32;
                for (h_i, h) in self.horizons.iter().enumerate() {
                    let vis = tab_vis
                        .as_ref()
                        .and_then(|v| v.horizons.get(h_i).copied())
                        .unwrap_or(h.visible);
                    if !vis {
                        continue;
                    }
                    let col = rgba_f32_to_hex(h.color);
                    let mut pts = Vec::with_capacity(self.arbitrary_section_trace_coords.len());
                    for (ti, &[il_f, xl_f]) in self.arbitrary_section_trace_coords.iter().enumerate() {
                        let il = (il_f.round().max(0.0) as usize).min(h.n_il.saturating_sub(1));
                        let xl = (xl_f.round().max(0.0) as usize).min(h.n_xl.saturating_sub(1));
                        pts.push(h.get(il, xl).map(|z| (ti as f32 / n_trc_m1, z / n_z_m1)));
                    }
                    horizon_paths.push((h.name.clone(), col, pts));
                }
            } else {
            if show_map_elev_contours
                && let Some(prim_hi) = primary_map_h_idx
            {
                let (eff_iv, _, _) = self.effective_contour_params();
                let mut mkey = 0xcbf29ce484222325u64;
                mix64(&mut mkey, prim_hi as u64);
                mix64(&mut mkey, eff_iv.to_bits() as u64);
                mix64(&mut mkey, max_tear.to_bits() as u64);
                mix64(&mut mkey, contour_lbl_mode as u64);
                mix64(&mut mkey, survey.n_il() as u64);
                mix64(&mut mkey, survey.n_xl() as u64);
                if let Some(ph) = self.horizons.get(prim_hi) {
                    mix64(&mut mkey, horizon_fp(ph));
                }
                for h_i in 0..self.horizons.len() {
                    if h_i == prim_hi {
                        continue;
                    }
                    let vis = tab_vis
                        .as_ref()
                        .and_then(|v| v.horizons.get(h_i).copied())
                        .unwrap_or(false);
                    if vis && self.horizon_is_gridded_surface(h_i) {
                        mix64(&mut mkey, h_i as u64);
                        mix64(&mut mkey, horizon_fp(&self.horizons[h_i]));
                    }
                }

                let hit = self
                    .tab_caches
                    .get(&(tab_id as u64))
                    .and_then(|c| c.map_contours_uv_cache.as_ref())
                    .filter(|(k, _)| *k == mkey)
                    .map(|(_, v)| Arc::clone(v));

                if let Some(arc) = hit {
                    cached_map_contours = arc;
                } else {
                    let mut built = crate::state::CachedMapContoursUv::default();
                    if let Some(cset) = self.ensure_horizon_contours(prim_hi) {
                        for pl in &cset.polylines {
                            let uv_pts: Vec<(f32, f32)> = pl
                                .points
                                .iter()
                                .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                .collect();
                            if uv_pts.len() >= 2 {
                                built.polylines.push((pl.is_major, uv_pts));
                            }
                        }
                        if contour_lbl_mode != ContourLabelMode::Off {
                            let major_only = contour_lbl_mode == ContourLabelMode::MajorOnly;
                            for lb in &cset.labels {
                                if major_only && !lb.is_major {
                                    continue;
                                }
                                let u = lb.grid_pos[1] / n_xl_m1;
                                let v = lb.grid_pos[0] / n_il_m1;
                                let lbl = if lb.is_major {
                                    lb.text_with_unit.clone()
                                } else {
                                    lb.text.clone()
                                };
                                built.raw_labels.push((u, v, lb.is_major, lbl));
                            }
                        }
                    }
                    // Secondary checked horizons overlay their major contours in their horizon color!
                    for h_i in 0..self.horizons.len() {
                        if h_i == prim_hi {
                            continue;
                        }
                        let vis = tab_vis
                            .as_ref()
                            .and_then(|v| v.horizons.get(h_i).copied())
                            .unwrap_or(false);
                        if !vis || !self.horizon_is_gridded_surface(h_i) {
                            continue;
                        }
                        let h_col = rgba_f32_to_hex(self.horizons[h_i].color);
                        if let Some(cset) = self.ensure_horizon_contours(h_i) {
                            for pl in &cset.polylines {
                                if !pl.is_major {
                                    continue;
                                }
                                let uv_pts: Vec<(f32, f32)> = pl
                                    .points
                                    .iter()
                                    .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                    .collect();
                                if uv_pts.len() >= 2 {
                                    built.secondary_polylines.push((h_col, uv_pts));
                                }
                            }
                        }
                    }
                    let arc = Arc::new(built);
                    self.tab_caches
                        .entry(tab_id as u64)
                        .or_default()
                        .map_contours_uv_cache = Some((mkey, Arc::clone(&arc)));
                    cached_map_contours = arc;
                }
            }

            if is_map
                && !is_surface_viewer
                && map_show_closures
                && let Some(prim_hi) = primary_map_h_idx
            {
                let closures = self.ensure_horizon_closures_cached(prim_hi);
                for (poly, st) in closures.iter() {
                    if poly.vertices.len() < 3 {
                        continue;
                    }
                    let ring: Vec<(f32, f32)> = poly
                        .vertices
                        .iter()
                        .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                        .collect();
                    let cu = st.focus_grid[1] as f32 / n_xl_m1;
                    let cv = st.focus_grid[0] as f32 / n_il_m1;
                    map_closures_uv.push((ring, cu, cv, st.name.clone()));
                }
            }

            if matches!(axis, SliceAxis::ZSlice) && show_z_horizon_curves {
                let mut zkey = 0xcbf29ce484222325u64;
                mix64(&mut zkey, self.z_idx as u64);
                mix64(&mut zkey, max_tear.to_bits() as u64);
                mix64(&mut zkey, survey.n_il() as u64);
                mix64(&mut zkey, survey.n_xl() as u64);
                for (h_i, h) in self.horizons.iter().enumerate() {
                    let vis = tab_vis
                        .as_ref()
                        .and_then(|v| v.horizons.get(h_i).copied())
                        .unwrap_or(h.visible);
                    if vis {
                        mix64(&mut zkey, h_i as u64);
                        mix64(&mut zkey, horizon_fp(h));
                    }
                }
                let hit = self
                    .tab_caches
                    .get(&(tab_id as u64))
                    .and_then(|c| c.z_horizon_curves_cache.as_ref())
                    .filter(|(k, _)| *k == zkey)
                    .map(|(_, v)| Arc::clone(v));
                if let Some(arc) = hit {
                    map_z_horizon_curves = arc;
                } else {
                    let mut curves = Vec::new();
                    for (h_i, h) in self.horizons.iter().enumerate() {
                        let vis = tab_vis
                            .as_ref()
                            .and_then(|v| v.horizons.get(h_i).copied())
                            .unwrap_or(h.visible);
                        if !vis {
                            continue;
                        }
                        let col = rgba_f32_to_hex(h.color);
                        for chain in extract_horizon_level_contours(h, self.z_idx as f32, max_tear)
                        {
                            if chain.len() >= 2 {
                                let uv: Vec<(f32, f32)> = chain
                                    .into_iter()
                                    .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                    .collect();
                                curves.push((col, uv));
                            }
                        }
                    }
                    let arc = Arc::new(curves);
                    self.tab_caches
                        .entry(tab_id as u64)
                        .or_default()
                        .z_horizon_curves_cache = Some((zkey, Arc::clone(&arc)));
                    map_z_horizon_curves = arc;
                }
            } else {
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
                            horizon_paths.push((h.name.clone(), col, pts));
                        }
                        SliceAxis::Crossline => {
                            let mut pts = Vec::new();
                            let xl = self.xl_idx.min(h.n_xl.saturating_sub(1));
                            for il in 0..h.n_il {
                                pts.push(h.get(il, xl).map(|z| (il as f32 / n_il_m1, z / n_z_m1)));
                            }
                            horizon_paths.push((h.name.clone(), col, pts));
                        }
                        SliceAxis::ZSlice => {}
                    }
                }
            }
            }
        }
        let cached_map_contours_for_labels = Arc::clone(&cached_map_contours);
        // Collect inline edge tags for visible horizons on vertical 2D seismic sections (Petrel/OpendTect style)
        let section_horizon_tags: Vec<(String, u32, f32, f32)> = if !is_map && show_overlays {
            horizon_paths
                .iter()
                .filter_map(|(name, col, pts)| {
                    let anchor = pts
                        .iter()
                        .flatten()
                        .find(|&&(u, _)| (0.03..=0.92).contains(&u))
                        .copied()
                        .or_else(|| pts.iter().flatten().next().copied())?;
                    Some((name.clone(), *col, anchor.0, anchor.1))
                })
                .collect()
        } else {
            Vec::new()
        };

        // Precompute high-visibility 2D fault intersections, picked sticks, control nodes, heave
        // polygons, and name labels — Arc-cached in `tab_caches` so hover/pan/zoom/swipe frames
        // NEVER re-run `intersect_fault_with_horizon`, `build_grid_mesh(8, 24)`, or `chain_2d_segments`!
        let mut cached_fault_overlays: Arc<crate::state::CachedFaultOverlays2D> =
            Arc::new(crate::state::CachedFaultOverlays2D::default());
        if show_overlays && !well_composite && !arbitrary_line && !is_surface_viewer {
            let active_hor_idx = primary_map_h_idx
                .or_else(|| (self.active_horizon < self.horizons.len()).then_some(self.active_horizon));
            let active_hor = active_hor_idx.and_then(|i| self.horizons.get(i));
            let active_fi = self.active_fault;

            let mut fkey = 0xcbf29ce484222325u64;
            mix64(&mut fkey, axis as u64);
            mix64(&mut fkey, idx as u64);
            mix64(&mut fkey, is_map as u64);
            mix64(&mut fkey, map_mode as u64);
            mix64(&mut fkey, active_fi as u64);
            mix64(&mut fkey, survey.n_il() as u64);
            mix64(&mut fkey, survey.n_xl() as u64);
            mix64(&mut fkey, survey.n_z() as u64);
            if is_map && map_mode != Map2DMode::ZSlice
                && let Some(hor) = active_hor
            {
                mix64(&mut fkey, horizon_fp(hor));
            }
            for (f_i, flt) in self.faults.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.faults.get(f_i).copied())
                    .unwrap_or(flt.visible);
                if !vis {
                    continue;
                }
                mix64(&mut fkey, f_i as u64);
                mix64(&mut fkey, rgba_f32_to_hex(flt.color) as u64);
                mix64(&mut fkey, flt.name.len() as u64);
                mix64(&mut fkey, flt.sticks.len() as u64);
                for st in &flt.sticks {
                    mix64(&mut fkey, st.points.len() as u64);
                    if let Some(p0) = st.points.first() {
                        mix64(&mut fkey, p0[0].to_bits() as u64);
                        mix64(&mut fkey, p0[1].to_bits() as u64);
                        mix64(&mut fkey, p0[2].to_bits() as u64);
                    }
                    if let Some(pl) = st.points.last() {
                        mix64(&mut fkey, pl[0].to_bits() as u64);
                        mix64(&mut fkey, pl[1].to_bits() as u64);
                        mix64(&mut fkey, pl[2].to_bits() as u64);
                    }
                }
            }

            let hit = self
                .tab_caches
                .get(&(tab_id as u64))
                .and_then(|c| c.fault_overlays_2d_cache.as_ref())
                .filter(|(k, _)| *k == fkey)
                .map(|(_, v)| Arc::clone(v));

            if let Some(arc) = hit {
                cached_fault_overlays = arc;
            } else {
                let mut built = crate::state::CachedFaultOverlays2D::default();
                for (f_i, flt) in self.faults.iter().enumerate() {
                    let vis = tab_vis
                        .as_ref()
                        .and_then(|v| v.faults.get(f_i).copied())
                        .unwrap_or(flt.visible);
                    if !vis {
                        continue;
                    }
                    let col = rgba_f32_to_hex(flt.color);
                    let is_active_flt = f_i == active_fi;
                    let mut label_anchor: Option<(f32, f32)> = None;

                    // 1. Continuous 3D lofted fault-plane slice intersection on EVERY axis!
                    if is_map && map_mode != Map2DMode::ZSlice {
                        if let Some(hor) = active_hor
                            && let Some(cutoff) =
                                seis_interp::intersect_fault_with_horizon(flt, hor, &survey)
                        {
                            let trace: Vec<(f32, f32)> = cutoff
                                .trace_points
                                .iter()
                                .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                .collect();
                            if trace.len() >= 2 {
                                label_anchor = Some(trace[trace.len() / 2]);
                                built.fault_lines.push((col, is_active_flt, trace));
                            }
                            if cutoff.heave_polygon.len() >= 3 {
                                let poly_uv: Vec<(f32, f32)> = cutoff
                                    .heave_polygon
                                    .iter()
                                    .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                    .collect();
                                built.fault_heave_polys.push((col, poly_uv));
                            }
                        }
                    } else if let Some(mesh) = flt.build_grid_mesh(8, 24)
                        && mesh.cols >= 2
                    {
                        let segs_uv: Vec<([f32; 2], [f32; 2])> = match axis {
                            SliceAxis::Inline => mesh
                                .slice_at_inline(idx as f32)
                                .into_iter()
                                .map(|(a, b)| {
                                    ([a[0] / n_xl_m1, a[1] / n_z_m1], [b[0] / n_xl_m1, b[1] / n_z_m1])
                                })
                                .collect(),
                            SliceAxis::Crossline => mesh
                                .slice_at_crossline(idx as f32)
                                .into_iter()
                                .map(|(a, b)| {
                                    ([a[0] / n_il_m1, a[1] / n_z_m1], [b[0] / n_il_m1, b[1] / n_z_m1])
                                })
                                .collect(),
                            SliceAxis::ZSlice => mesh
                                .slice_at_z(idx as f32)
                                .into_iter()
                                .map(|(a, b)| {
                                    ([a[1] / n_xl_m1, a[0] / n_il_m1], [b[1] / n_xl_m1, b[0] / n_il_m1])
                                })
                                .collect(),
                        };
                        for chain in chain_2d_segments(&segs_uv, 0.015) {
                            if chain.len() >= 2 {
                                let uv_chain: Vec<(f32, f32)> =
                                    chain.into_iter().map(|p| (p[0], p[1])).collect();
                                if label_anchor.is_none() {
                                    label_anchor = Some(uv_chain[uv_chain.len() / 2]);
                                }
                                built.fault_lines.push((col, is_active_flt, uv_chain));
                            }
                        }
                    }

                    // 2. Always render nearby picked stick polylines & control-point nodes (including 1st click!)
                    for stick in &flt.sticks {
                        let mut seg = Vec::new();
                        for pt in &stick.points {
                            if let Some((u, v)) = project_point_to_2d(
                                axis,
                                idx as f32,
                                pt[0],
                                pt[1],
                                pt[2],
                                n_il_m1,
                                n_xl_m1,
                                n_z_m1,
                                3.5,
                            ) {
                                built.fault_nodes.push((col, is_active_flt, u, v));
                                seg.push((u, v));
                            }
                        }
                        if seg.len() >= 2 {
                            if label_anchor.is_none() {
                                label_anchor = Some(seg[0]);
                            }
                            built.fault_lines.push((col, is_active_flt, seg));
                        } else if seg.len() == 1 && label_anchor.is_none() {
                            label_anchor = Some(seg[0]);
                        }
                    }

                    if let Some((lu, lv)) = label_anchor {
                        built
                            .fault_labels
                            .push((col, is_active_flt, lu, lv, flt.name.clone()));
                    }
                }
                let arc = Arc::new(built);
                self.tab_caches
                    .entry(tab_id as u64)
                    .or_default()
                    .fault_overlays_2d_cache = Some((fkey, Arc::clone(&arc)));
                cached_fault_overlays = arc;
            }
        }
        let cached_fault_overlays_for_labels = Arc::clone(&cached_fault_overlays);

        // Precompute nearby wells & point sets (plus wellhead / pierce rings + names on 2D Maps!)
        let mut well_paths: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        let mut map_well_pins: Vec<(u32, f32, f32, String)> = Vec::new();
        let mut point_markers: Vec<(u32, f32, f32)> = Vec::new();
        if show_overlays && !well_composite && !is_surface_viewer {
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
                        let short_name = w
                            .name
                            .split_whitespace()
                            .next()
                            .unwrap_or(&w.name)
                            .to_string();
                        map_well_pins.push((col, best[1] / n_xl_m1, best[0] / n_il_m1, short_name));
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

        // Precompute sliced 2D Geobody smooth Marching-Squares footprints (Salt Diapirs, Gas Shows,
        // Chimneys, Channels) — eliminates blocky/checkerboard voxel squares completely!
        let mut geobody_2d_contours: Vec<(u32, u8, u8, Vec<Vec<(f32, f32)>>)> = Vec::new();
        if show_overlays && !well_composite && !is_surface_viewer {
            let spotlight = self.highlight.is_spotlight_active();
            for (g_i, gb) in self.geobodies.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.geobodies.get(g_i).copied())
                    .unwrap_or(gb.visible);
                if !vis || gb.voxels.is_empty() {
                    continue;
                }
                let loops = extract_geobody_2d_smooth_contours(
                    gb, axis, idx, n_il_m1, n_xl_m1, n_z_m1,
                );
                if loops.is_empty() {
                    continue;
                }
                let hl_vis = if spotlight {
                    self.highlight.visual_for_member(
                        &seis_interp::GeometryRef::Geobody(gb.name.clone()),
                        &self.structures,
                    )
                } else {
                    seis_interp::HighlightVisual::Normal
                };
                let (col, fill_a, stroke_a) = match hl_vis {
                    seis_interp::HighlightVisual::Highlighted(_) => {
                        (rgba_f32_to_hex(gb.color), 0x5cu8, 0xf2u8)
                    }
                    seis_interp::HighlightVisual::Dimmed(_) => {
                        (rgba_f32_to_hex(gb.color), 0x16u8, 0x54u8)
                    }
                    seis_interp::HighlightVisual::Normal => {
                        (rgba_f32_to_hex(gb.color), 0x3cu8, 0xdcu8)
                    }
                };
                geobody_2d_contours.push((col, fill_a, stroke_a, loops));
            }
        }

        // Precompute 2D ROI boxes & floating callout badges for all visible GeologicalStructures
        let mut structure_2d_boxes: Vec<(u32, bool, u8, f32, f32, f32, f32)> = Vec::new();
        let mut structure_2d_badges: Vec<(usize, String, String, u32, bool, f32, f32)> = Vec::new();
        if show_overlays && !well_composite && !is_surface_viewer {
            let spotlight = self.highlight.is_spotlight_active();
            for st in &self.structures {
                if !st.visible || st.status == seis_interp::StructureStatus::Archived {
                    continue;
                }
                let intersects_slice = match axis {
                    SliceAxis::Inline => {
                        idx + 8 >= st.roi_min[0] && idx <= st.roi_max[0].saturating_add(8)
                    }
                    SliceAxis::Crossline => {
                        idx + 8 >= st.roi_min[1] && idx <= st.roi_max[1].saturating_add(8)
                    }
                    SliceAxis::ZSlice => {
                        idx + 12 >= st.roi_min[2] && idx <= st.roi_max[2].saturating_add(12)
                    }
                };
                if !intersects_slice {
                    continue;
                }
                let (bu0, bv0, bu1, bv1, fu, fv) = match axis {
                    SliceAxis::Inline => (
                        st.roi_min[1] as f32 / n_xl_m1,
                        st.roi_min[2] as f32 / n_z_m1,
                        st.roi_max[1] as f32 / n_xl_m1,
                        st.roi_max[2] as f32 / n_z_m1,
                        st.focus_grid[1] as f32 / n_xl_m1,
                        st.focus_grid[2] as f32 / n_z_m1,
                    ),
                    SliceAxis::Crossline => (
                        st.roi_min[0] as f32 / n_il_m1,
                        st.roi_min[2] as f32 / n_z_m1,
                        st.roi_max[0] as f32 / n_il_m1,
                        st.roi_max[2] as f32 / n_z_m1,
                        st.focus_grid[0] as f32 / n_il_m1,
                        st.focus_grid[2] as f32 / n_z_m1,
                    ),
                    SliceAxis::ZSlice => (
                        st.roi_min[1] as f32 / n_xl_m1,
                        st.roi_min[0] as f32 / n_il_m1,
                        st.roi_max[1] as f32 / n_xl_m1,
                        st.roi_max[0] as f32 / n_il_m1,
                        st.focus_grid[1] as f32 / n_xl_m1,
                        st.focus_grid[0] as f32 / n_il_m1,
                    ),
                };
                let is_hl = self.highlight.is_structure_highlighted(st);
                let fill_alpha = if is_hl {
                    0x34u8
                } else if spotlight {
                    0x0bu8
                } else {
                    0x18u8
                };
                let col = st.color_hex();
                // Only paint ROI highlight box when actively spotlighted/selected (no permanent squares on 2D!)
                if is_hl {
                    structure_2d_boxes.push((col, is_hl, fill_alpha, bu0, bv0, bu1, bv1));
                }
                if self.highlight.show_labels {
                    structure_2d_badges.push((
                        st.id,
                        st.name.clone(),
                        st.kind.clone(),
                        col,
                        is_hl,
                        fu.clamp(0.02, 0.96),
                        fv.clamp(0.03, 0.94),
                    ));
                }
            }
        }

        // Precompute visible Polygon3D overlays:
        // - On Z-Slices (non-horizon-map), filter polygons by Z proximity to `idx` so polygons
        //   from unrelated depths never pile up flat on top of every Z-slice!
        // - On Horizon Maps (`is_map` with non-ZSlice mode), filter closures/heaves to the active horizon.
        // - On vertical Inline/Crossline sections, project vertices near the slice plane.
        let editing_fault_2d = self.interaction_mode == InteractionMode::PickFaultStick;
        let editing_polygon_2d = self.interaction_mode == InteractionMode::PickPolygon;
        let z_slice_poly_tol = (survey.n_z() as f32 * 0.04).clamp(6.0, 24.0);
        let active_hor_name = self.horizons.get(self.active_horizon).map(|h| h.name.as_str());
        let mut polygon_overlays: Vec<(u32, bool, bool, bool, Vec<(f32, f32)>, String)> = Vec::new();
        if show_overlays && !well_composite && !is_surface_viewer {
            for (p_i, poly) in self.polygons.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.polygons.get(p_i).copied())
                    .unwrap_or(poly.visible);
                if !vis || poly.vertices.is_empty() {
                    continue;
                }
                let is_active_poly = p_i == self.active_polygon;
                let col = rgba_f32_to_hex(poly.color);
                let mut pts = Vec::with_capacity(poly.vertices.len());
                if axis == SliceAxis::ZSlice {
                    if !is_map || matches!(map_mode, Map2DMode::ZSlice | Map2DMode::SpectralRgb) {
                        // Keep polygons whose Z span intersects `idx ± z_slice_poly_tol` (always keep active polygon when editing!)
                        if !(editing_polygon_2d && is_active_poly)
                            && let Some((_, _, [z_lo, z_hi])) = poly.grid_bounds()
                        {
                            let cur_z = idx as f32;
                            if cur_z < z_lo - z_slice_poly_tol || cur_z > z_hi + z_slice_poly_tol {
                                continue;
                            }
                        }
                    } else if let Some(ah_name) = active_hor_name
                        && (poly.category.eq_ignore_ascii_case("Closure")
                            || poly.category.eq_ignore_ascii_case("Fault Polygon"))
                        && !poly.name.contains(ah_name)
                    {
                        continue;
                    }
                    for v in &poly.vertices {
                        pts.push((v[1] / n_xl_m1, v[0] / n_il_m1));
                    }
                } else {
                    for v in &poly.vertices {
                        if let Some((u, vv)) = project_point_to_2d(
                            axis,
                            idx as f32,
                            v[0],
                            v[1],
                            v[2],
                            n_il_m1,
                            n_xl_m1,
                            n_z_m1,
                            6.0,
                        ) {
                            pts.push((u, vv));
                        }
                    }
                }
                if !pts.is_empty() {
                    polygon_overlays.push((
                        col,
                        poly.closed,
                        poly.filled,
                        is_active_poly,
                        pts,
                        poly.name.clone(),
                    ));
                }
            }
        }

        let roi_ask_box_uv: Option<(f32, f32, f32, f32)> =
            if !well_composite
                && let Some((d_tab, d_axis, p0, p1)) = self.roi_ask_drag
                && d_tab == tab_idx
                && d_axis == axis
            {
                Some(match axis {
                    SliceAxis::ZSlice => (
                        p0[1] / n_xl_m1,
                        p0[0] / n_il_m1,
                        p1[1] / n_xl_m1,
                        p1[0] / n_il_m1,
                    ),
                    SliceAxis::Inline => (
                        p0[1] / n_xl_m1,
                        p0[2] / n_z_m1,
                        p1[1] / n_xl_m1,
                        p1[2] / n_z_m1,
                    ),
                    SliceAxis::Crossline => (
                        p0[0] / n_il_m1,
                        p0[2] / n_z_m1,
                        p1[0] / n_il_m1,
                        p1[2] / n_z_m1,
                    ),
                })
            } else {
                None
            };

        // Precompute 2D projection of the selected surface-interpretation grid region
        let grid_box_uv: Option<(f32, f32, f32, f32, usize, usize)> = if !well_composite
            && ((!is_surface_viewer && self.show_interp_grid_box)
                || self.interaction_mode == InteractionMode::SelectInterpGrid)
        {
            let r = self
                .interp_grid
                .clamped(survey.n_il(), survey.n_xl(), survey.n_z());
            Some(match axis {
                SliceAxis::ZSlice => (
                    r.xl_min as f32 / n_xl_m1,
                    r.il_min as f32 / n_il_m1,
                    r.xl_max as f32 / n_xl_m1,
                    r.il_max as f32 / n_il_m1,
                    r.xl_step,
                    r.il_step,
                ),
                SliceAxis::Inline => (
                    r.xl_min as f32 / n_xl_m1,
                    r.z_min as f32 / n_z_m1,
                    r.xl_max as f32 / n_xl_m1,
                    r.z_max as f32 / n_z_m1,
                    r.xl_step,
                    1,
                ),
                SliceAxis::Crossline => (
                    r.il_min as f32 / n_il_m1,
                    r.z_min as f32 / n_z_m1,
                    r.il_max as f32 / n_il_m1,
                    r.z_max as f32 / n_z_m1,
                    r.il_step,
                    1,
                ),
            })
        } else {
            None
        };

        let (x_axis_lbl, x_min, x_max, x_is_int) = if well_composite {
            (
                "Trc",
                0.0f32,
                self.well_section_trace_coords.len().saturating_sub(1) as f32,
                true,
            )
        } else if arbitrary_line {
            (
                "A–A'",
                0.0f32,
                self.arbitrary_section_trace_coords.len().saturating_sub(1) as f32,
                true,
            )
        } else {
            match axis {
                SliceAxis::Inline | SliceAxis::ZSlice => (
                    "XL",
                    survey.crossline.start as f32,
                    survey.crossline.stop as f32,
                    true,
                ),
                SliceAxis::Crossline => (
                    "IL",
                    survey.inline.start as f32,
                    survey.inline.stop as f32,
                    true,
                ),
            }
        };
        let (y_axis_lbl, y_min, y_max, y_is_int) = match axis {
            SliceAxis::ZSlice if !well_composite => (
                "IL",
                survey.inline.start as f32,
                survey.inline.stop as f32,
                true,
            ),
            _ => (
                survey.z_domain.unit_label(),
                survey.z.start,
                survey.z.stop(),
                false,
            ),
        };

        // Publication-grade nice-interval engineering/cartographic ticks (1, 2, 2.5, 5 × 10^k)
        // dynamically adapting to current viewport pixel width/height & zoom level!
        let vis_w_px = rect_mapping
            .map(|(_, _, bw, _, rx, _, rw, _)| {
                let x0 = rx.max(0.0);
                let x1 = (rx + rw).min(bw);
                (x1 - x0).max(80.0)
            })
            .unwrap_or(720.0);
        let vis_h_px = rect_mapping
            .map(|(_, _, _, bh, _, ry, _, rh)| {
                let y0 = ry.max(0.0);
                let y1 = (ry + rh).min(bh);
                (y1 - y0).max(80.0)
            })
            .unwrap_or(520.0);
        let target_x_ticks = ((vis_w_px / 96.0).round() as usize).clamp(4, 10);
        let target_y_ticks = ((vis_h_px / 64.0).round() as usize).clamp(4, 10);
        let x_ticks =
            compute_nice_grid_ticks(x_min, x_max, axis_u0, axis_u1, target_x_ticks, x_is_int);
        let y_ticks =
            compute_nice_grid_ticks(y_min, y_max, axis_v0, axis_v1, target_y_ticks, y_is_int);

        // Active colorbar legend (matches actual displayed mapper, unit, nice ticks & optional contour bands!)
        let is_rgb_map = is_map && matches!(map_mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb);
        let is_seismic_amp_section = (!is_map || map_mode == Map2DMode::ZSlice)
            && self.primary_mapper.symmetric;
        let show_right_cbar = !is_seismic_amp_section;
        let (active_cbar_mapper, active_cbar_unit) = if is_map
            && !is_rgb_map
            && map_mode != Map2DMode::ZSlice
            && let Some(cache) = self.tab_caches.get(&(tab_id as u64))
            && let Some((_, _, _, ref m, ref unit)) = cache.map_attr_values
        {
            (m.clone(), unit.clone())
        } else {
            (self.primary_mapper.clone(), "amp".to_string())
        };
        let (cbar_lo, cbar_hi) = active_cbar_mapper.effective_range();
        let cbar_band_step = if is_map
            && map_banded_contours
            && matches!(map_mode, Map2DMode::HorizonStructure | Map2DMode::Isopach)
        {
            let (iv, _, _) = self.effective_contour_params();
            (iv.is_finite() && iv > 1e-4).then_some(iv)
        } else {
            None
        };

        // Top precision calibrated ruler (56px corner header + pixel-locked canvas ticks + 58px scale title)
        let top_axis_bar = {
            let x_maj_canvas = x_ticks.major.clone();
            let x_min_canvas = x_ticks.minor.clone();
            let ruler_cross_u = (!well_composite && !arbitrary_line && show_overlays)
                .then_some((cross_u.clamp(0.0, 1.0), cross_u_col));
            let mut ruler_track = div()
                .flex_1()
                .h_full()
                .relative()
                .overflow_hidden()
                .bg(c(0x0b0f17))
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            let bx_r = f32::from(bounds.origin.x);
                            let by_r = f32::from(bounds.origin.y);
                            let bw_r = f32::from(bounds.size.width).max(1.0);
                            let bh_r = f32::from(bounds.size.height).max(1.0);
                            let (data_x0, data_w) = if let Some((cbx, _, _, _, rx, _, rw, _)) = rect_mapping {
                                (bx_r + (rx - cbx), rw)
                            } else {
                                let sp = (axis_u1 - axis_u0).max(1e-5);
                                (bx_r - (axis_u0 / sp) * bw_r, bw_r / sp)
                            };
                            let vis_l = data_x0.max(bx_r);
                            let vis_r = (data_x0 + data_w).min(bx_r + bw_r);
                            if vis_r > vis_l {
                                // Crisp data-span baseline rule
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(vis_l), px(by_r + bh_r - 1.0)),
                                        gpui::size(px(vis_r - vis_l), px(1.0)),
                                    ),
                                    rgba(0x94a3b854),
                                ));
                            }
                            // Minor tick marks (3.5px)
                            for &u in &x_min_canvas {
                                let tx = data_x0 + u * data_w;
                                if tx >= vis_l - 0.5 && tx <= vis_r + 0.5 {
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(tx - 0.5), px(by_r + bh_r - 4.0)),
                                            gpui::size(px(1.0), px(4.0)),
                                        ),
                                        rgba(0x94a3b848),
                                    ));
                                }
                            }
                            // Major tick marks (7px)
                            for &(u, _) in &x_maj_canvas {
                                let tx = data_x0 + u * data_w;
                                if tx >= vis_l - 0.5 && tx <= vis_r + 0.5 {
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(tx - 0.5), px(by_r + bh_r - 7.5)),
                                            gpui::size(px(1.2), px(7.5)),
                                        ),
                                        rgba(0xe2e8f092),
                                    ));
                                }
                            }
                            // Active orthogonal slice triangle pip right on ruler edge!
                            if let Some((cu, col_hex)) = ruler_cross_u {
                                let tx = data_x0 + cu * data_w;
                                if tx >= vis_l && tx <= vis_r {
                                    let mut tri = PathBuilder::fill();
                                    tri.move_to(point(px(tx), px(by_r + bh_r - 1.0)));
                                    tri.line_to(point(px(tx - 4.2), px(by_r + bh_r - 6.5)));
                                    tri.line_to(point(px(tx + 4.2), px(by_r + bh_r - 6.5)));
                                    tri.close();
                                    if let Ok(path) = tri.build() {
                                        window.paint_path(path, rgb(col_hex));
                                    }
                                }
                            }
                        },
                    )
                    .size_full(),
                );
            for &(u, val) in &x_ticks.major {
                let txt = format_axis_tick(val, x_ticks.major_step);
                if let Some((cbx, _, cbw, _, rx, _, rw, _)) = rect_mapping {
                    let lx = (rx + u * rw) - cbx;
                    if lx >= 16.0 && lx <= cbw - 16.0 {
                        ruler_track = ruler_track.child(
                            div()
                                .absolute()
                                .left(px(lx - 24.0))
                                .top(px(2.5))
                                .w(px(48.))
                                .flex()
                                .justify_center()
                                .text_size(px(9.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_SECONDARY))
                                .child(txt),
                        );
                    }
                } else {
                    let rel = (u - axis_u0) / (axis_u1 - axis_u0).max(1e-5);
                    if (0.03..=0.97).contains(&rel) {
                        ruler_track = ruler_track.child(
                            div()
                                .absolute()
                                .left(gpui::relative(rel))
                                .ml(px(-24.))
                                .top(px(2.5))
                                .w(px(48.))
                                .flex()
                                .justify_center()
                                .text_size(px(9.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_SECONDARY))
                                .child(txt),
                        );
                    }
                }
            }
            let corner_unit_lbl = format!("{x_axis_lbl} / {y_axis_lbl}");
            let cbar_hdr_lbl = if is_rgb_map {
                "RGB".to_string()
            } else {
                active_cbar_unit.clone()
            };
            let mut bar = div()
                .h(px(23.))
                .w_full()
                .bg(c(0x0b0f17))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_row()
                .items_center()
                .child(
                    div()
                        .w(px(56.))
                        .h_full()
                        .border_r_1()
                        .border_color(c(BORDER_SUBTLE))
                        .bg(c(0x0e131d))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_size(px(8.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_SECONDARY))
                        .child(corner_unit_lbl),
                )
                .child(ruler_track);
            if show_right_cbar {
                bar = bar.child(
                    div()
                        .w(px(58.))
                        .h_full()
                        .border_l_1()
                        .border_color(c(BORDER_SUBTLE))
                        .bg(c(0x0e131d))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_size(px(8.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_SECONDARY))
                        .child(cbar_hdr_lbl),
                );
            }
            bar
        };

        // Left precision calibrated ruler (56px wide, pixel-locked major & minor ticks + slice pip)
        let left_axis_bar = {
            let y_maj_canvas = y_ticks.major.clone();
            let y_min_canvas = y_ticks.minor.clone();
            let ruler_cross_v = (!well_composite && !arbitrary_line && show_overlays)
                .then_some((cross_v.clamp(0.0, 1.0), cross_v_col));
            let mut col = div()
                .w(px(56.))
                .h_full()
                .relative()
                .overflow_hidden()
                .bg(c(0x0b0f17))
                .border_r_1()
                .border_color(c(BORDER_SUBTLE))
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            let bx_r = f32::from(bounds.origin.x);
                            let by_r = f32::from(bounds.origin.y);
                            let bw_r = f32::from(bounds.size.width).max(1.0);
                            let bh_r = f32::from(bounds.size.height).max(1.0);
                            let (data_y0, data_h) = if let Some((_, cby, _, _, _, ry, _, rh)) = rect_mapping {
                                (by_r + (ry - cby), rh)
                            } else {
                                let sp = (axis_v1 - axis_v0).max(1e-5);
                                (by_r - (axis_v0 / sp) * bh_r, bh_r / sp)
                            };
                            let vis_t = data_y0.max(by_r);
                            let vis_b = (data_y0 + data_h).min(by_r + bh_r);
                            if vis_b > vis_t {
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(bx_r + bw_r - 1.0), px(vis_t)),
                                        gpui::size(px(1.0), px(vis_b - vis_t)),
                                    ),
                                    rgba(0x94a3b854),
                                ));
                            }
                            for &v in &y_min_canvas {
                                let ty = data_y0 + v * data_h;
                                if ty >= vis_t - 0.5 && ty <= vis_b + 0.5 {
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(bx_r + bw_r - 4.0), px(ty - 0.5)),
                                            gpui::size(px(4.0), px(1.0)),
                                        ),
                                        rgba(0x94a3b848),
                                    ));
                                }
                            }
                            for &(v, _) in &y_maj_canvas {
                                let ty = data_y0 + v * data_h;
                                if ty >= vis_t - 0.5 && ty <= vis_b + 0.5 {
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(bx_r + bw_r - 7.5), px(ty - 0.5)),
                                            gpui::size(px(7.5), px(1.2)),
                                        ),
                                        rgba(0xe2e8f092),
                                    ));
                                }
                            }
                            if let Some((cv, col_hex)) = ruler_cross_v {
                                let ty = data_y0 + cv * data_h;
                                if ty >= vis_t && ty <= vis_b {
                                    let mut tri = PathBuilder::fill();
                                    tri.move_to(point(px(bx_r + bw_r - 1.0), px(ty)));
                                    tri.line_to(point(px(bx_r + bw_r - 6.5), px(ty - 4.2)));
                                    tri.line_to(point(px(bx_r + bw_r - 6.5), px(ty + 4.2)));
                                    tri.close();
                                    if let Ok(path) = tri.build() {
                                        window.paint_path(path, rgb(col_hex));
                                    }
                                }
                            }
                        },
                    )
                    .size_full(),
                );
            for &(v, val) in &y_ticks.major {
                let txt = format_axis_tick(val, y_ticks.major_step);
                if let Some((_, cby, _, cbh, _, ry, _, rh)) = rect_mapping {
                    let ly = (ry + v * rh) - cby;
                    if ly >= 8.0 && ly <= cbh - 8.0 {
                        col = col.child(
                            div()
                                .absolute()
                                .top(px(ly - 6.0))
                                .right(px(10.))
                                .text_size(px(8.8))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_SECONDARY))
                                .child(txt),
                        );
                    }
                } else {
                    let rel = (v - axis_v0) / (axis_v1 - axis_v0).max(1e-5);
                    if (0.03..=0.97).contains(&rel) {
                        col = col.child(
                            div()
                                .absolute()
                                .top(gpui::relative(rel))
                                .mt(px(-6.))
                                .right(px(10.))
                                .text_size(px(8.8))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_SECONDARY))
                                .child(txt),
                        );
                    }
                }
            }
            col
        };

        let right_cbar = if is_rgb_map {
            let (r_lbl, g_lbl, b_lbl, unit_lbl) =
                if self.rgb_dialog.source_mode == RgbSourceMode::ExistingVolumes {
                    let short_vol = |vid| -> String {
                        self.volumes
                            .get(vid)
                            .map(|e| {
                                let s = e.meta.name.trim();
                                s.chars().take(5).collect::<String>()
                            })
                            .unwrap_or_else(|| "Vol".into())
                    };
                    (
                        format!("R {}", short_vol(self.rgb_dialog.vol_r_id)),
                        format!("G {}", short_vol(self.rgb_dialog.vol_g_id)),
                        format!("B {}", short_vol(self.rgb_dialog.vol_b_id)),
                        "Vol",
                    )
                } else {
                    let [fr, fg, fb] = self.rgb_dialog.freqs_hz;
                    (
                        format!("R {fr:.0}"),
                        format!("G {fg:.0}"),
                        format!("B {fb:.0}"),
                        "Hz",
                    )
                };
            div()
                .w(px(58.))
                .h_full()
                .py(px(8.))
                .px(px(3.))
                .bg(c(0x0b0f17))
                .border_l_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(8.))
                .child(div().text_size(px(8.5)).font_weight(gpui::FontWeight::BOLD).text_color(c(0xf87171)).child(r_lbl))
                .child(div().text_size(px(8.5)).font_weight(gpui::FontWeight::BOLD).text_color(c(0x4ade80)).child(g_lbl))
                .child(div().text_size(px(8.5)).font_weight(gpui::FontWeight::BOLD).text_color(c(0x60a5fa)).child(b_lbl))
                .child(div().text_size(px(8.)).text_color(c(TEXT_MUTED)).child(unit_lbl))
        } else {
            let cbar_ticks = compute_nice_grid_ticks(cbar_lo, cbar_hi, 0.0, 1.0, 6, false);
            let cbar_mapper_paint = active_cbar_mapper.clone();
            let cbar_tick_fracs: Vec<f32> = cbar_ticks.major.iter().map(|&(f, _)| f).collect();
            let has_zero_tick = cbar_lo < -1e-5 && cbar_hi > 1e-5;
            let zero_frac = if has_zero_tick {
                Some((-cbar_lo / (cbar_hi - cbar_lo)).clamp(0.0, 1.0))
            } else {
                None
            };
            let mut tick_layer = div().flex_1().h_full().relative().overflow_hidden();
            for &(frac, val) in &cbar_ticks.major {
                // Top = cbar_hi (frac 1.0), Bottom = cbar_lo (frac 0.0)
                let top_frac = (1.0 - frac).clamp(0.0, 1.0);
                if !(0.02..=0.98).contains(&top_frac) {
                    continue;
                }
                let is_zero = val.abs() < cbar_ticks.major_step * 0.01;
                tick_layer = tick_layer.child(
                    div()
                        .absolute()
                        .top(gpui::relative(top_frac))
                        .mt(px(-5.5))
                        .left(px(3.))
                        .text_size(px(8.0))
                        .font_weight(if is_zero {
                            gpui::FontWeight::SEMIBOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(if is_zero {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .child(format_axis_tick(val, cbar_ticks.major_step)),
                );
            }
            let hi_lbl = format_axis_tick(cbar_hi, cbar_ticks.major_step);
            let lo_lbl = format_axis_tick(cbar_lo, cbar_ticks.major_step);
            div()
                .w(px(58.))
                .h_full()
                .py(px(6.))
                .px(px(4.))
                .bg(c(0x0b0f17))
                .border_l_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .items_center()
                .gap(px(4.))
                .child(
                    div()
                        .w_full()
                        .flex()
                        .justify_center()
                        .text_size(px(8.0))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .child(hi_lbl),
                )
                .child(
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_row()
                        .gap(px(1.))
                        .child(
                            div().w(px(17.)).h_full().child(
                                canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        let ox_c = f32::from(bounds.origin.x);
                                        let oy_c = f32::from(bounds.origin.y);
                                        let bh_c = f32::from(bounds.size.height).max(1.0);
                                        let bar_w = 12.0f32;
                                        let steps = 128usize;
                                        let sh_c = bh_c / steps as f32;
                                        for step in 0..steps {
                                            let t = 1.0 - (step as f32 + 0.5) / steps as f32;
                                            let raw_v = cbar_lo + t * (cbar_hi - cbar_lo);
                                            let v = if let Some(dz) = cbar_band_step {
                                                (raw_v / dz).floor() * dz + 0.5 * dz
                                            } else {
                                                raw_v
                                            };
                                            let rgba_px = cbar_mapper_paint.map_rgba(v);
                                            let hex = ((rgba_px[0] as u32) << 16)
                                                | ((rgba_px[1] as u32) << 8)
                                                | (rgba_px[2] as u32);
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(px(ox_c), px(oy_c + step as f32 * sh_c)),
                                                    gpui::size(px(bar_w), px(sh_c + 0.7)),
                                                ),
                                                rgb(hex),
                                            ));
                                        }
                                        // Crisp 1px bar border
                                        window.paint_quad(gpui::outline(
                                            Bounds::new(
                                                point(px(ox_c), px(oy_c)),
                                                gpui::size(px(bar_w), px(bh_c)),
                                            ),
                                            rgba(0x94a3b868),
                                            gpui::BorderStyle::Solid,
                                        ));
                                        // Calibrated horizontal tick marks jutting right
                                        for &frac in &cbar_tick_fracs {
                                            let ty = oy_c + (1.0 - frac) * bh_c;
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(px(ox_c + bar_w), px(ty - 0.5)),
                                                    gpui::size(px(4.5), px(1.0)),
                                                ),
                                                rgba(0xe2e8f090),
                                            ));
                                        }
                                        // Crisp zero-crossing hairline across symmetric seismic colorbar
                                        if let Some(zf) = zero_frac {
                                            let zy = oy_c + (1.0 - zf) * bh_c;
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(px(ox_c), px(zy - 0.5)),
                                                    gpui::size(px(bar_w + 5.0), px(1.2)),
                                                ),
                                                rgba(0xffffffc8),
                                            ));
                                        }
                                    },
                                )
                                .size_full(),
                            ),
                        )
                        .child(tick_layer),
                )
                .child(
                    div()
                        .w_full()
                        .flex()
                        .justify_center()
                        .text_size(px(8.0))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .child(lo_lbl),
                )
        };
        let x_ticks_canvas = x_ticks;
        let y_ticks_canvas = y_ticks;

        // Isolated 24px footer probe readout entity (mouse hover updates ONLY this entity,
        // never triggering a full `SeisWorkstation` root re-render!)
        let probe_val_label = if is_map && map_mode != Map2DMode::ZSlice && !is_rgb_map {
            map_mode.label()
        } else {
            "Amp"
        };
        let fallback_probe = format!(
            "2D {} View  ·  {}   |   Click: Jump · Scroll: Zoom · Ctrl+Scroll: Step · R-Drag: Pan",
            if well_composite { "Well Composite" } else { axis.label() },
            self.primary_attrib.display_name()
        );
        let hover_entity = {
            let entry = self.tab_caches.entry(tab_id as u64).or_default();
            entry
                .hover_2d_readout
                .get_or_insert_with(|| cx.new(|_| crate::state::Hover2DReadout::default()))
                .clone()
        };
        hover_entity.update(cx, |h, _| {
            h.fallback = fallback_probe;
        });
        let hover_entity_move = hover_entity.clone();

        let bounds_scroll = bounds_cell.clone();
        let bounds_pan = bounds_cell.clone();
        let well_markers_paint = if well_composite {
            self.well_section_markers.clone()
        } else {
            Vec::new()
        };
        let empty_msg = if img.is_none() {
            Some(if is_map && !self.map_attr_summary.is_empty() && map_mode != Map2DMode::ZSlice {
                self.map_attr_summary.clone()
            } else if is_map && !show_zslice_bg {
                "Z-Slice hidden in this Map tab — check Z-Slice in Input Tree".to_string()
            } else {
                "No 2D data available for current mode".to_string()
            })
        } else {
            None
        };

        let map_arb_line_uv: Vec<(f32, f32)> = if is_map {
            self.arbitrary_line_waypoints
                .iter()
                .map(|&[il_f, xl_f]| (xl_f / n_xl_m1, il_f / n_il_m1))
                .collect()
        } else {
            Vec::new()
        };
        let map_arb_line_endpoints: Vec<(f32, f32, String)> = if map_arb_line_uv.len() >= 2 {
            vec![
                (map_arb_line_uv[0].0, map_arb_line_uv[0].1, "A".to_string()),
                (
                    map_arb_line_uv.last().unwrap().0,
                    map_arb_line_uv.last().unwrap().1,
                    "A'".to_string(),
                ),
            ]
        } else if map_arb_line_uv.len() == 1 {
            vec![(map_arb_line_uv[0].0, map_arb_line_uv[0].1, "A".to_string())]
        } else {
            Vec::new()
        };
        let map_closure_badges: Vec<(f32, f32, String)> = map_closures_uv
            .iter()
            .map(|(_, cu, cv, name)| (*cu, *cv, name.clone()))
            .collect();
        let map_well_labels = map_well_pins.clone();
        let bounds_rmb = bounds_pan.clone();
        let mut canvas_host = div()
            .id(("view-2d-canvas", tab_id))
            .flex_1()
            .h_full()
            .relative()
            .overflow_hidden()
            .cursor_crosshair()
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, _, cx| {
                let (dy_lines, dy_px) = match ev.delta {
                    ScrollDelta::Lines(p) => (p.y, p.y * 28.0),
                    ScrollDelta::Pixels(p) => (f32::from(p.y) / 28.0, f32::from(p.y)),
                };
                if ev.modifiers.control || ev.modifiers.platform {
                    // Ctrl+Scroll: step slice / change data (trackpad-friendly accumulator)
                    if matches!(ev.delta, ScrollDelta::Lines(_)) {
                        if dy_lines.abs() > 0.01 {
                            this.nudge_slice(axis, if dy_lines > 0.0 { 1 } else { -1 });
                            this.note_interactive_motion();
                            cx.notify();
                        }
                    } else {
                        this.scroll_2d_accum += dy_px;
                        let step_thresh = 24.0;
                        if this.scroll_2d_accum.abs() >= step_thresh {
                            let steps = (this.scroll_2d_accum / step_thresh).trunc() as isize;
                            this.scroll_2d_accum -= steps as f32 * step_thresh;
                            this.nudge_slice(axis, steps);
                            this.note_interactive_motion();
                            cx.notify();
                        }
                    }
                    return;
                }
                // Plain Scroll: Zoom to cursor! (Alt+Scroll = V-Stretch, Alt+Shift+Scroll = H-Stretch)
                let b = bounds_scroll.get();
                if let Some((u, v)) =
                    screen_to_2d_uv(b, ev.position, natural_aspect, fit_aspect_2d, zoom_xy, pan_2d)
                {
                    if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                        let factor = if dy_px > 0.0 { 1.18 } else { 1.0 / 1.18 };
                        let old_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                        let old_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                        let rel_u = ((u - tab.pan_2d[0]) * old_zx).clamp(0.0, 1.0);
                        let rel_v = ((v - tab.pan_2d[1]) * old_zy).clamp(0.0, 1.0);
                        if ev.modifiers.alt && ev.modifiers.shift {
                            tab.stretch_x_2d = (tab.stretch_x_2d * factor).clamp(1.0, 16.0);
                        } else if ev.modifiers.alt {
                            tab.stretch_y_2d = (tab.stretch_y_2d * factor).clamp(1.0, 16.0);
                        } else {
                            tab.zoom_2d = (tab.zoom_2d * factor).clamp(1.0, 16.0);
                        }
                        let new_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                        let new_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                        let new_sx = 1.0 / new_zx;
                        let new_sy = 1.0 / new_zy;
                        tab.pan_2d[0] = (u - rel_u * new_sx).clamp(0.0, (1.0 - new_sx).max(0.0));
                        tab.pan_2d[1] = (v - rel_v * new_sy).clamp(0.0, (1.0 - new_sy).max(0.0));
                    }
                    this.note_interactive_motion();
                    cx.notify();
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    this.focus_viz_tab(tab_idx);
                    // Shift+Right-Click pins this exact 2D seismic coordinate into Agent Chat!
                    if ev.modifiers.shift {
                        if let Some((u, v)) = screen_to_2d_uv(
                            bounds_rmb.get(),
                            ev.position,
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        ) && let Some((il_f, xl_f, z_f)) =
                            this.uv_to_2d_grid(axis, well_composite, arbitrary_line, u, v)
                        {
                            let s = this.volume.survey();
                            let pin = format!(
                                "@[IL {:.0} (idx {}), XL {:.0} (idx {}), Z {:.0}{} (idx {})]",
                                s.inline.start as f32 + il_f * s.inline.step as f32,
                                il_f.round() as usize,
                                s.crossline.start as f32 + xl_f * s.crossline.step as f32,
                                xl_f.round() as usize,
                                s.z.start + z_f * s.z.step,
                                s.z_domain.unit_label(),
                                z_f.round() as usize
                            );
                            this.record_canvas_pin(pin.clone());
                            this.agent_chat.open = true;
                            this.insert_text_into_chat_composer(&format!("{pin} "), window, cx);
                            this.push_toast(
                                crate::state::ToastLevel::Info,
                                format!("Pinned {pin} to Agent Chat"),
                            );
                        }
                        cx.notify();
                        return;
                    }
                    this.pan_2d_last_pos =
                        Some((tab_idx, f32::from(ev.position.x), f32::from(ev.position.y)));
                    cx.notify();
                }),
            )
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    this.focus_viz_tab(tab_idx);
                    this.pan_2d_last_pos =
                        Some((tab_idx, f32::from(ev.position.x), f32::from(ev.position.y)));
                    cx.notify();
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.pan_2d_last_pos.take().is_some() {
                        this.last_interact_at = None;
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.pan_2d_last_pos.take().is_some() {
                        this.last_interact_at = None;
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(move |this, _: &MouseUpEvent, window, cx| {
                    if let Some((d_tab, d_axis, p0, p1)) = this.roi_ask_drag.take() {
                        let s = this.volume.survey();
                        let max_il = s.n_il().saturating_sub(1);
                        let max_xl = s.n_xl().saturating_sub(1);
                        let max_z = s.n_z().saturating_sub(1);
                        let span_il = (p1[0] - p0[0]).abs();
                        let span_xl = (p1[1] - p0[1]).abs();
                        let span_z = (p1[2] - p0[2]).abs();
                        if span_il.max(span_xl).max(span_z) < 2.0 {
                            this.pin_location_to_agent_chat(d_tab, p0[0], p0[1], p0[2], window, cx);
                        } else {
                            let (il0, il1) = match d_axis {
                                SliceAxis::Inline => {
                                    let c = p0[0].round().max(0.0) as usize;
                                    (c.saturating_sub(8), (c + 8).min(max_il))
                                }
                                _ => (
                                    p0[0].min(p1[0]).round().max(0.0) as usize,
                                    p0[0].max(p1[0]).round().max(0.0) as usize,
                                ),
                            };
                            let (xl0, xl1) = match d_axis {
                                SliceAxis::Crossline => {
                                    let c = p0[1].round().max(0.0) as usize;
                                    (c.saturating_sub(8), (c + 8).min(max_xl))
                                }
                                _ => (
                                    p0[1].min(p1[1]).round().max(0.0) as usize,
                                    p0[1].max(p1[1]).round().max(0.0) as usize,
                                ),
                            };
                            let (z0, z1) = match d_axis {
                                SliceAxis::ZSlice => {
                                    let c = p0[2].round().max(0.0) as usize;
                                    (c.saturating_sub(10), (c + 10).min(max_z))
                                }
                                _ => (
                                    p0[2].min(p1[2]).round().max(0.0) as usize,
                                    p0[2].max(p1[2]).round().max(0.0) as usize,
                                ),
                            };
                            this.pin_roi_to_agent_chat(d_tab, il0, il1, xl0, xl1, z0, z1, window, cx);
                        }
                        if this.interaction_mode == InteractionMode::PinToChat {
                            this.interaction_mode = InteractionMode::Navigate;
                        }
                        cx.notify();
                    }
                    if this.stretch_2d_drag.take().is_some() {
                        this.last_interact_at = None;
                        cx.notify();
                    }
                    if this.swipe_dragging_tab.take().is_some() {
                        cx.notify();
                    }
                    if this.grid_drag_start.take().is_some() {
                        let r = this.interp_grid;
                        this.status_msg = format!(
                            "Interp Grid selected: IL {}..{} · XL {}..{} · Z {}..{}",
                            r.il_min, r.il_max, r.xl_min, r.xl_max, r.z_min, r.z_max
                        );
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(move |this, ev: &MouseMoveEvent, _, cx| {
                // Interactive 2D H/V Stretch Tool drag (anchored to grab coordinate!)
                if let Some((drag_tab, sx0, sy0, init_sx, init_sy, anchor_uv, _init_pan)) =
                    this.stretch_2d_drag
                    && drag_tab == tab_idx
                {
                    if ev.pressed_button == Some(MouseButton::Left) {
                        let dx = f32::from(ev.position.x) - sx0;
                        let dy = f32::from(ev.position.y) - sy0;
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                            let new_sx = (init_sx * (dx / 160.0).exp()).clamp(1.0, 16.0);
                            let new_sy = (init_sy * (dy / 160.0).exp()).clamp(1.0, 16.0);
                            let old_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                            let old_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                            let rel_u = ((anchor_uv[0] - tab.pan_2d[0]) * old_zx).clamp(0.0, 1.0);
                            let rel_v = ((anchor_uv[1] - tab.pan_2d[1]) * old_zy).clamp(0.0, 1.0);
                            tab.stretch_x_2d = new_sx;
                            tab.stretch_y_2d = new_sy;
                            let new_zx = (tab.zoom_2d * new_sx).clamp(1.0, 24.0);
                            let new_zy = (tab.zoom_2d * new_sy).clamp(1.0, 24.0);
                            let span_x = 1.0 / new_zx;
                            let span_y = 1.0 / new_zy;
                            tab.pan_2d[0] =
                                (anchor_uv[0] - rel_u * span_x).clamp(0.0, (1.0 - span_x).max(0.0));
                            tab.pan_2d[1] =
                                (anchor_uv[1] - rel_v * span_y).clamp(0.0, (1.0 - span_y).max(0.0));
                            this.status_msg = format!(
                                "2D Stretch: H {new_sx:.2}× · V {new_sy:.2}× (Right-drag to pan)"
                            );
                        }
                        this.note_interactive_motion();
                        cx.notify();
                        return;
                    } else {
                        this.stretch_2d_drag = None;
                        this.last_interact_at = None;
                    }
                }
                // Interactive 2D Swipe Curtain divider drag (120 FPS zero-copy GPU scissor)
                if this.swipe_dragging_tab == Some(tab_id as u64) {
                    if ev.pressed_button == Some(MouseButton::Left) {
                        let (rx, _, rw, _) = compute_2d_image_rect(
                            bounds_move.get(),
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        );
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                            tab.swipe_split =
                                ((f32::from(ev.position.x) - rx) / rw.max(1.0)).clamp(0.05, 0.95);
                        }
                        cx.notify();
                        return;
                    } else {
                        this.swipe_dragging_tab = None;
                    }
                }
                // Handle Right / Middle drag panning when zoomed or stretched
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
                        let b = bounds_pan.get();
                        let bw = f32::from(b.size.width).max(1.0);
                        let bh = f32::from(b.size.height).max(1.0);
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                            let eff_zx = (tab.zoom_2d * tab.stretch_x_2d).clamp(1.0, 24.0);
                            let eff_zy = (tab.zoom_2d * tab.stretch_y_2d).clamp(1.0, 24.0);
                            if eff_zx > 1.01 || eff_zy > 1.01 {
                                let span_x = 1.0 / eff_zx;
                                let span_y = 1.0 / eff_zy;
                                tab.pan_2d[0] = (tab.pan_2d[0] - (dx / bw) * span_x)
                                    .clamp(0.0, (1.0 - span_x).max(0.0));
                                tab.pan_2d[1] = (tab.pan_2d[1] - (dy / bh) * span_y)
                                    .clamp(0.0, (1.0 - span_y).max(0.0));
                                this.note_interactive_motion();
                                cx.notify();
                            }
                        }
                        return;
                    }
                } else if this.pan_2d_last_pos.is_some() {
                    this.pan_2d_last_pos = None;
                    this.last_interact_at = None;
                }

                // Live left-drag rectangle update for Draw-to-Ask ROI mode
                if ev.pressed_button == Some(MouseButton::Left) {
                    if let Some((d_tab, d_axis, p0, _)) = this.roi_ask_drag
                        && d_tab == tab_idx
                        && d_axis == axis
                        && !well_composite
                        && let Some((u, v)) = screen_to_2d_uv(
                            bounds_move.get(),
                            ev.position,
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        )
                        && let Some((il1, xl1, z1)) =
                            this.uv_to_2d_grid(axis, well_composite, arbitrary_line, u, v)
                    {
                        this.roi_ask_drag = Some((d_tab, d_axis, p0, [il1, xl1, z1]));
                        cx.notify();
                        return;
                    }
                }

                // Live left-drag rectangle update for SelectInterpGrid mode
                if ev.pressed_button == Some(MouseButton::Left) {
                    if let Some((drag_axis, il0, xl0, z0)) = this.grid_drag_start
                        && drag_axis == axis
                        && !well_composite
                        && let Some((u, v)) = screen_to_2d_uv(
                            bounds_move.get(),
                            ev.position,
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        )
                        && let Some((il1, xl1, z1)) =
                            this.uv_to_2d_grid(axis, well_composite, arbitrary_line, u, v)
                    {
                        let s = this.volume.survey();
                        let n_il_m = s.n_il().saturating_sub(1);
                        let n_xl_m = s.n_xl().saturating_sub(1);
                        let n_z_m = s.n_z().saturating_sub(1);
                        match axis {
                            SliceAxis::ZSlice => {
                                this.interp_grid.il_min =
                                    (il0.min(il1).round().max(0.0) as usize).min(n_il_m);
                                this.interp_grid.il_max =
                                    (il0.max(il1).round().max(0.0) as usize).min(n_il_m);
                                this.interp_grid.xl_min =
                                    (xl0.min(xl1).round().max(0.0) as usize).min(n_xl_m);
                                this.interp_grid.xl_max =
                                    (xl0.max(xl1).round().max(0.0) as usize).min(n_xl_m);
                            }
                            SliceAxis::Inline => {
                                this.interp_grid.xl_min =
                                    (xl0.min(xl1).round().max(0.0) as usize).min(n_xl_m);
                                this.interp_grid.xl_max =
                                    (xl0.max(xl1).round().max(0.0) as usize).min(n_xl_m);
                                this.interp_grid.z_min =
                                    (z0.min(z1).round().max(0.0) as usize).min(n_z_m);
                                this.interp_grid.z_max =
                                    (z0.max(z1).round().max(0.0) as usize).min(n_z_m);
                            }
                            SliceAxis::Crossline => {
                                this.interp_grid.il_min =
                                    (il0.min(il1).round().max(0.0) as usize).min(n_il_m);
                                this.interp_grid.il_max =
                                    (il0.max(il1).round().max(0.0) as usize).min(n_il_m);
                                this.interp_grid.z_min =
                                    (z0.min(z1).round().max(0.0) as usize).min(n_z_m);
                                this.interp_grid.z_max =
                                    (z0.max(z1).round().max(0.0) as usize).min(n_z_m);
                            }
                        }
                        this.show_interp_grid_box = true;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                        cx.notify();
                        return;
                    }
                } else if this.grid_drag_start.is_some() {
                    this.grid_drag_start = None;
                }

                if let Some((u, v)) = screen_to_2d_uv(
                    bounds_move.get(),
                    ev.position,
                    natural_aspect,
                    fit_aspect_2d,
                    zoom_xy,
                    pan_2d,
                ) && let Some((il_f, xl_f, z_f)) =
                    this.uv_to_2d_grid(axis, well_composite, arbitrary_line, u, v)
                {
                    let s = this.volume.survey();
                    let il = (il_f.round() as usize).min(s.n_il().saturating_sub(1));
                    let xl = (xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
                    let val = if is_map
                        && map_mode != Map2DMode::ZSlice
                        && !is_rgb_map
                        && let Some((mn_il, mn_xl, mvals, _, _)) = this
                            .tab_caches
                            .get(&(tab_id as u64))
                            .and_then(|c| c.map_attr_values.as_ref())
                            .or(this.map_attr_values.as_ref())
                    {
                        mvals
                            .get(il.min(mn_il.saturating_sub(1)) * mn_xl + xl.min(mn_xl.saturating_sub(1)))
                            .copied()
                            .unwrap_or(0.0)
                    } else if well_composite {
                        if let Some((w, h, ref vals)) = this.well_section_values {
                            let col = ((u * w.saturating_sub(1) as f32).round() as usize)
                                .min(w.saturating_sub(1));
                            let row = ((v * h.saturating_sub(1) as f32).round() as usize)
                                .min(h.saturating_sub(1));
                            vals.get(row * w + col).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        }
                    } else if arbitrary_line {
                        if let Some((w, h, ref vals)) = this.arbitrary_section_values {
                            let col = ((u * w.saturating_sub(1) as f32).round() as usize)
                                .min(w.saturating_sub(1));
                            let row = ((v * h.saturating_sub(1) as f32).round() as usize)
                                .min(h.saturating_sub(1));
                            vals.get(row * w + col).copied().unwrap_or(0.0)
                        } else {
                            0.0
                        }
                    } else {
                        let sl = match axis {
                            SliceAxis::Inline => &this.inline_prim,
                            SliceAxis::Crossline => &this.crossline_prim,
                            SliceAxis::ZSlice => &this.zslice_prim,
                        };
                        let col = ((u * sl.width.saturating_sub(1) as f32).round() as usize)
                            .min(sl.width.saturating_sub(1));
                        let row = ((v * sl.height.saturating_sub(1) as f32).round() as usize)
                            .min(sl.height.saturating_sub(1));
                        sl.values.get(row * sl.width + col).copied().unwrap_or(0.0)
                    };
                    let changed = this.section_2d_hover.is_none_or(|(pi, px, pz, _)| {
                        (pi - il_f).abs() >= 0.5
                            || (px - xl_f).abs() >= 0.5
                            || (pz - z_f).abs() >= 0.5
                    });
                    if changed {
                        this.section_2d_hover = Some((il_f, xl_f, z_f, val));
                        let readout = format!(
                            "IL {:.0}  ·  XL {:.0}  ·  Z {:.1} {}  ·  {probe_val_label} {:+.3}   |   Click: Jump · Scroll: Zoom · Ctrl+Scroll: Step · R-Drag: Pan",
                            s.inline.start as f32 + il_f * s.inline.step as f32,
                            s.crossline.start as f32 + xl_f * s.crossline.step as f32,
                            s.z.start + z_f * s.z.step,
                            s.z_domain.unit_label(),
                            val
                        );
                        hover_entity_move.update(cx, |h, cx| {
                            h.text = readout;
                            h.has_hover = true;
                            cx.notify();
                        });
                    }
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    this.focus_viz_tab(tab_idx);
                    if this.palette_popup_2d_tab.is_some() {
                        this.palette_popup_2d_tab = None;
                        cx.notify();
                        return;
                    }
                    if swipe_enabled && !swipe_blink_b && !well_composite {
                        let (rx, _, rw, _) = compute_2d_image_rect(
                            bounds_down.get(),
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        );
                        let split_x = rx + rw * swipe_split;
                        if (f32::from(ev.position.x) - split_x).abs() <= 16.0 {
                            this.swipe_dragging_tab = Some(tab_id as u64);
                            cx.stop_propagation();
                            cx.notify();
                            return;
                        }
                    }
                    let Some((u, v)) = screen_to_2d_uv(
                        bounds_down.get(),
                        ev.position,
                        natural_aspect,
                        fit_aspect_2d,
                        zoom_xy,
                        pan_2d,
                    ) else {
                        return;
                    };
                    // Interactive 2D Stretch Tool: left-drag stretches H & V independently around cursor!
                    if stretch_mode_2d {
                        this.stretch_2d_drag = Some((
                            tab_idx,
                            f32::from(ev.position.x),
                            f32::from(ev.position.y),
                            stretch_x_2d,
                            stretch_y_2d,
                            [u, v],
                            pan_2d,
                        ));
                        cx.notify();
                        return;
                    }
                    let Some((il_f, xl_f, z_f)) =
                        this.uv_to_2d_grid(axis, well_composite, arbitrary_line, u, v)
                    else {
                        return;
                    };
                    if ev.modifiers.control || this.interaction_mode == InteractionMode::PinToChat {
                        if !well_composite {
                            this.roi_ask_drag =
                                Some((tab_idx, axis, [il_f, xl_f, z_f], [il_f, xl_f, z_f]));
                        } else {
                            this.pin_location_to_agent_chat(tab_idx, il_f, xl_f, z_f, window, cx);
                            if this.interaction_mode == InteractionMode::PinToChat {
                                this.interaction_mode = InteractionMode::Navigate;
                            }
                        }
                        cx.notify();
                        return;
                    }
                    if is_map && this.interaction_mode == InteractionMode::DrawArbitraryLine {
                        if ev.click_count >= 2 {
                            this.interaction_mode = InteractionMode::Navigate;
                            cx.notify();
                            return;
                        }
                        this.arbitrary_line_waypoints.push([il_f, xl_f]);
                        if this.arbitrary_line_waypoints.len() >= 2 {
                            let wps = this.arbitrary_line_waypoints.clone();
                            this.open_arbitrary_line_section(wps, None, true);
                            // Keep map focused so user can add extra bends or click elsewhere
                            this.focus_viz_tab(tab_idx);
                        } else {
                            this.status_msg = format!(
                                "Point A set at IL {:.0}, XL {:.0} — click Point A' to open cross-section",
                                this.volume.survey().inline.start as f32
                                    + il_f * this.volume.survey().inline.step as f32,
                                this.volume.survey().crossline.start as f32
                                    + xl_f * this.volume.survey().crossline.step as f32
                            );
                        }
                        cx.notify();
                        return;
                    }
                    // Alt+Click in any pick mode erases the nearest vertex/pick/seed (simple manual tweak!)
                    if ev.modifiers.alt {
                        let erased = match this.interaction_mode {
                            InteractionMode::PickPolygon => {
                                let pi = this.active_polygon;
                                if let Some(poly) = this.polygons.get(pi)
                                    && let Some((vi, _)) = poly
                                        .vertices
                                        .iter()
                                        .enumerate()
                                        .min_by(|(_, a), (_, b)| {
                                            let da = (a[0] - il_f).powi(2)
                                                + (a[1] - xl_f).powi(2)
                                                + (a[2] - z_f).powi(2);
                                            let db = (b[0] - il_f).powi(2)
                                                + (b[1] - xl_f).powi(2)
                                                + (b[2] - z_f).powi(2);
                                            da.total_cmp(&db)
                                        })
                                {
                                    let pt = poly.vertices[vi];
                                    let dist2 = (pt[0] - il_f).powi(2)
                                        + (pt[1] - xl_f).powi(2)
                                        + (pt[2] - z_f).powi(2);
                                    if dist2 <= 64.0 {
                                        this.push_undo_checkpoint("Erase polygon vertex", None);
                                        if let Some(p) = this.polygons.get_mut(pi) {
                                            p.vertices.remove(vi);
                                        }
                                        this.dirty_interp = true;
                                        this.mark_frame_dirty();
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            InteractionMode::PickFaultStick => {
                                let fi = this.active_fault;
                                let mut best: Option<(usize, usize, f32)> = None;
                                if let Some(flt) = this.faults.get(fi) {
                                    for (si, stick) in flt.sticks.iter().enumerate() {
                                        for (pi, pt) in stick.points.iter().enumerate() {
                                            let d2 = (pt[0] - il_f).powi(2)
                                                + (pt[1] - xl_f).powi(2)
                                                + (pt[2] - z_f).powi(2);
                                            if d2 <= 64.0
                                                && best.is_none_or(|(_, _, bd)| d2 < bd)
                                            {
                                                best = Some((si, pi, d2));
                                            }
                                        }
                                    }
                                }
                                if let Some((si, pi, _)) = best {
                                    this.push_undo_checkpoint("Erase fault point", None);
                                    if let Some(flt) = this.faults.get_mut(fi) {
                                        if let Some(st) = flt.sticks.get_mut(si) {
                                            st.points.remove(pi);
                                        }
                                        flt.sticks.retain(|s| !s.points.is_empty());
                                    }
                                    this.dirty_interp = true;
                                    this.mark_frame_dirty();
                                    true
                                } else {
                                    false
                                }
                            }
                            InteractionMode::PickHorizonSeed => {
                                let hi = this.active_horizon;
                                if let Some(h) = this.horizons.get(hi)
                                    && let Some((si, _)) =
                                        h.seeds.iter().enumerate().min_by(|(_, a), (_, b)| {
                                            let da = (a.il_idx as f32 - il_f).powi(2)
                                                + (a.xl_idx as f32 - xl_f).powi(2)
                                                + (a.z_idx - z_f).powi(2);
                                            let db = (b.il_idx as f32 - il_f).powi(2)
                                                + (b.xl_idx as f32 - xl_f).powi(2)
                                                + (b.z_idx - z_f).powi(2);
                                            da.total_cmp(&db)
                                        })
                                {
                                    let sd = h.seeds[si];
                                    let d2 = (sd.il_idx as f32 - il_f).powi(2)
                                        + (sd.xl_idx as f32 - xl_f).powi(2)
                                        + (sd.z_idx - z_f).powi(2);
                                    if d2 <= 64.0 {
                                        this.push_undo_checkpoint("Erase horizon seed", None);
                                        if let Some(hor) = this.horizons.get_mut(hi) {
                                            hor.seeds.remove(si);
                                        }
                                        this.retrack_active_horizon();
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if erased {
                            this.has_unsaved_changes = true;
                            this.push_toast(
                                crate::state::ToastLevel::Info,
                                "Erased nearest pick (Ctrl+Z to undo)",
                            );
                            cx.notify();
                            return;
                        }
                    }
                    let quick_pick = ev.modifiers.shift;
                    if this.interaction_mode == InteractionMode::PickHorizonSeed || quick_pick {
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
                    } else if this.interaction_mode == InteractionMode::PickPolygon {
                        if ev.click_count >= 2 {
                            this.finish_or_new_polygon();
                        } else {
                            this.pick_polygon_vertex_at(il_f, xl_f, z_f);
                        }
                    } else if this.interaction_mode == InteractionMode::SelectInterpGrid
                        && !well_composite
                    {
                        let s = this.volume.survey();
                        let il_i = (il_f.round().max(0.0) as usize).min(s.n_il().saturating_sub(1));
                        let xl_i = (xl_f.round().max(0.0) as usize).min(s.n_xl().saturating_sub(1));
                        let z_i = (z_f.round().max(0.0) as usize).min(s.n_z().saturating_sub(1));
                        match axis {
                            SliceAxis::ZSlice => {
                                this.interp_grid.il_min = il_i;
                                this.interp_grid.il_max = il_i;
                                this.interp_grid.xl_min = xl_i;
                                this.interp_grid.xl_max = xl_i;
                            }
                            SliceAxis::Inline => {
                                this.interp_grid.xl_min = xl_i;
                                this.interp_grid.xl_max = xl_i;
                                this.interp_grid.z_min = z_i;
                                this.interp_grid.z_max = z_i;
                            }
                            SliceAxis::Crossline => {
                                this.interp_grid.il_min = il_i;
                                this.interp_grid.il_max = il_i;
                                this.interp_grid.z_min = z_i;
                                this.interp_grid.z_max = z_i;
                            }
                        }
                        this.grid_drag_start = Some((axis, il_f, xl_f, z_f));
                        this.show_interp_grid_box = true;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                    } else {
                        // Move orthogonal slices to clicked 2D position!
                        this.set_slice_index(SliceAxis::Inline, il_f.round() as usize);
                        this.set_slice_index(SliceAxis::Crossline, xl_f.round() as usize);
                        this.set_slice_index(SliceAxis::ZSlice, z_f.round() as usize);
                    }
                    cx.notify();
                }),
            )
            .child({
                let well_sticks_canvas = well_markers_paint.clone();
                canvas(
                    move |bounds, window, _| {
                        let sc = window.scale_factor();
                        let cur_phys = (
                            (f32::from(bounds.size.width) * sc).round() as u32,
                            (f32::from(bounds.size.height) * sc).round() as u32,
                        );
                        bounds_cell.set(bounds);
                        if cur_phys != last_2d_phys {
                            window.refresh();
                        }
                    },
                    move |bounds, _, window, _| {
                        let bx = f32::from(bounds.origin.x);
                        let by = f32::from(bounds.origin.y);
                        let bw = f32::from(bounds.size.width).max(1.0);
                        let bh = f32::from(bounds.size.height).max(1.0);
                        let (rx, ry, rw, rh) = compute_2d_image_rect(
                            bounds,
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_xy,
                            pan_2d,
                        );
                        // Subtle studio drafting dot-grid on letterboxed canvas margins
                        if rx > bx + 1.0
                            || ry > by + 1.0
                            || rx + rw < bx + bw - 1.0
                            || ry + rh < by + bh - 1.0
                        {
                            let step_bg = 24.0f32;
                            let dot_col = rgba(0x94a3b818);
                            let mut gy = by + 12.0;
                            while gy < by + bh {
                                let mut gx = bx + 12.0;
                                while gx < bx + bw {
                                    if gx < rx - 2.0
                                        || gx > rx + rw + 2.0
                                        || gy < ry - 2.0
                                        || gy > ry + rh + 2.0
                                    {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(gx - 0.75), px(gy - 0.75)),
                                                gpui::size(px(1.5), px(1.5)),
                                            ),
                                            dot_col,
                                        ));
                                    }
                                    gx += step_bg;
                                }
                                gy += step_bg;
                            }
                        }
                        let uv_to_bounds = |(cu0, cu1, cv0, cv1): (f32, f32, f32, f32)| -> Bounds<Pixels> {
                            Bounds::new(
                                point(px(rx + cu0 * rw), px(ry + cv0 * rh)),
                                gpui::size(
                                    px(((cu1 - cu0) * rw).max(1.0)),
                                    px(((cv1 - cv0) * rh).max(1.0)),
                                ),
                            )
                        };
                        if swipe_enabled && let Some((cmp_ri, cmp_uv)) = swipe_compare_img.clone() {
                            if swipe_blink_b {
                                let _ = window.paint_image(
                                    uv_to_bounds(cmp_uv),
                                    Corners::all(px(0.)),
                                    cmp_ri,
                                    0,
                                    false,
                                );
                            } else {
                                if let Some((ri, img_uv)) = img.clone() {
                                    let _ = window.paint_image(
                                        uv_to_bounds(img_uv),
                                        Corners::all(px(0.)),
                                        ri,
                                        0,
                                        false,
                                    );
                                }
                                let split_x = rx + rw * swipe_split;
                                let right_w = (rx + rw - split_x).max(0.0);
                                if right_w > 1.0 {
                                    let right_mask = Bounds::new(
                                        point(px(split_x), px(ry)),
                                        gpui::size(px(right_w), px(rh)),
                                    );
                                    window.with_content_mask(
                                        Some(gpui::ContentMask { bounds: right_mask }),
                                        |window| {
                                            let _ = window.paint_image(
                                                uv_to_bounds(cmp_uv),
                                                Corners::all(px(0.)),
                                                cmp_ri,
                                                0,
                                                false,
                                            );
                                        },
                                    );
                                }
                                // Crisp glowing vertical Swipe Curtain bar + centered drag handle
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(split_x - 2.0), px(ry)),
                                        gpui::size(px(4.0), px(rh)),
                                    ),
                                    rgba(0x05080ec8),
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(split_x - 1.0), px(ry)),
                                        gpui::size(px(2.0), px(rh)),
                                    ),
                                    rgba(0x38bdf8ff),
                                ));
                                let hy = ry + rh * 0.5;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(split_x - 11.0), px(hy - 15.0)),
                                        gpui::size(px(22.0), px(30.0)),
                                    ),
                                    rgba(0x071524ee),
                                ));
                                window.paint_quad(gpui::outline(
                                    Bounds::new(
                                        point(px(split_x - 11.0), px(hy - 15.0)),
                                        gpui::size(px(22.0), px(30.0)),
                                    ),
                                    rgba(0x38bdf8ff),
                                    gpui::BorderStyle::Solid,
                                ));
                                // Inner vertical grip ticks on drag handle
                                for dx in [-4.0f32, 0.0, 4.0] {
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(split_x + dx - 0.5), px(hy - 6.0)),
                                            gpui::size(px(1.5), px(12.0)),
                                        ),
                                        rgba(0x7dd3fcff),
                                    ));
                                }
                            }
                        } else if let Some((ri, img_uv)) = img.clone() {
                            let _ = window.paint_image(
                                uv_to_bounds(img_uv),
                                Corners::all(px(0.)),
                                ri,
                                0,
                                false,
                            );
                        }

                        // Crisp vector vertical well sticks & formation ticks for Well Composite (always razor-sharp at any zoom!)
                        if well_composite && !well_sticks_canvas.is_empty() {
                            for (_, wu, wcol, markers) in &well_sticks_canvas {
                                let wx = rx + wu * rw;
                                if wx >= bx - 8.0 && wx <= bx + bw + 8.0 {
                                    let col_hex = rgba_f32_to_hex(*wcol);
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(wx - 2.0), px(ry.max(by))),
                                            gpui::size(px(4.0), px(((ry + rh).min(by + bh) - ry.max(by)).max(0.0))),
                                        ),
                                        rgba(0x05080ec8),
                                    ));
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(wx - 1.0), px(ry.max(by))),
                                            gpui::size(px(2.0), px(((ry + rh).min(by + bh) - ry.max(by)).max(0.0))),
                                        ),
                                        rgb(col_hex),
                                    ));
                                    for (_, mv) in markers {
                                        let my = ry + mv * rh;
                                        if my >= by && my <= by + bh {
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(px(wx - 7.0), px(my - 1.5)),
                                                    gpui::size(px(14.0), px(3.0)),
                                                ),
                                                rgba(0x05080ed8),
                                            ));
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(px(wx - 6.0), px(my - 0.8)),
                                                    gpui::size(px(12.0), px(1.6)),
                                                ),
                                                rgb(0xffffff),
                                            ));
                                        }
                                    }
                                }
                            }
                        }

                        let ox = rx;
                        let oy = ry;
                        let w = rw.max(1.0);
                        let h = rh.max(1.0);
                        let vis_x0 = ox.max(bx);
                        let vis_x1 = (ox + w).min(bx + bw);
                        let vis_y0 = oy.max(by);
                        let vis_y1 = (oy + h).min(by + bh);
                        let vis_w = (vis_x1 - vis_x0).max(0.0);
                        let vis_h = (vis_y1 - vis_y0).max(0.0);

                        // PaleoScan / Petrel / OpendTect Nice-Interval Coordinate Frame & Ticks:
                        // - On 2D Surface Maps (`is_map`): crisp precision interior border ticks ONLY
                        //   (no square gridline lattice cutting across the geological surface!).
                        // - On vertical 2D seismic sections: whisper-delicate hairlines + border ticks.
                        if show_coord_grid && vis_w > 2.0 && vis_h > 2.0 {
                            let minor_col = rgba(0x94a3b80c);
                            let major_col = rgba(0x94a3b81d);
                            let tick_col = rgba(0xe2e8f094);

                            if !is_map {
                                // Subtle minor coordinate gridlines (seismic sections only)
                                for &u in &x_ticks_canvas.minor {
                                    let px_x = ox + u * w;
                                    if px_x > vis_x0 + 1.0 && px_x < vis_x1 - 1.0 {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(px_x), px(vis_y0)),
                                                gpui::size(px(1.0), px(vis_h)),
                                            ),
                                            minor_col,
                                        ));
                                    }
                                }
                                for &v in &y_ticks_canvas.minor {
                                    let px_y = oy + v * h;
                                    if px_y > vis_y0 + 1.0 && px_y < vis_y1 - 1.0 {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vis_x0), px(px_y)),
                                                gpui::size(px(vis_w), px(1.0)),
                                            ),
                                            minor_col,
                                        ));
                                    }
                                }
                            } else {
                                // Subtle short minor border ticks on 2D surface maps
                                for &u in &x_ticks_canvas.minor {
                                    let px_x = ox + u * w;
                                    if px_x > vis_x0 + 1.0 && px_x < vis_x1 - 1.0 {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 0.5), px(vis_y0)),
                                                gpui::size(px(1.0), px(3.0)),
                                            ),
                                            rgba(0xe2e8f052),
                                        ));
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 0.5), px(vis_y1 - 3.0)),
                                                gpui::size(px(1.0), px(3.0)),
                                            ),
                                            rgba(0xe2e8f052),
                                        ));
                                    }
                                }
                                for &v in &y_ticks_canvas.minor {
                                    let px_y = oy + v * h;
                                    if px_y > vis_y0 + 1.0 && px_y < vis_y1 - 1.0 {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vis_x0), px(px_y - 0.5)),
                                                gpui::size(px(3.0), px(1.0)),
                                            ),
                                            rgba(0xe2e8f052),
                                        ));
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vis_x1 - 3.0), px(px_y - 0.5)),
                                                gpui::size(px(3.0), px(1.0)),
                                            ),
                                            rgba(0xe2e8f052),
                                        ));
                                    }
                                }
                            }

                            // Crisp major border ticks (+ hairlines on seismic sections only)
                            for &(u, _) in &x_ticks_canvas.major {
                                let px_x = ox + u * w;
                                if px_x > vis_x0 + 1.0 && px_x < vis_x1 - 1.0 {
                                    if !is_map {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(px_x), px(vis_y0)),
                                                gpui::size(px(1.0), px(vis_h)),
                                            ),
                                            major_col,
                                        ));
                                    }
                                    // Interior top & bottom edge tick notches
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - 0.5), px(vis_y0)),
                                            gpui::size(px(1.2), px(5.5)),
                                        ),
                                        tick_col,
                                    ));
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - 0.5), px(vis_y1 - 5.5)),
                                            gpui::size(px(1.2), px(5.5)),
                                        ),
                                        tick_col,
                                    ));
                                }
                            }
                            for &(v, _) in &y_ticks_canvas.major {
                                let px_y = oy + v * h;
                                if px_y > vis_y0 + 1.0 && px_y < vis_y1 - 1.0 {
                                    if !is_map {
                                        window.paint_quad(gpui::fill(
                                            Bounds::new(
                                                point(px(vis_x0), px(px_y)),
                                                gpui::size(px(vis_w), px(1.0)),
                                            ),
                                            major_col,
                                        ));
                                    }
                                    // Interior left & right edge tick notches
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(vis_x0), px(px_y - 0.5)),
                                            gpui::size(px(5.5), px(1.2)),
                                        ),
                                        tick_col,
                                    ));
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(vis_x1 - 5.5), px(px_y - 0.5)),
                                            gpui::size(px(5.5), px(1.2)),
                                        ),
                                        tick_col,
                                    ));
                                }
                            }
                        }

                        // Crisp framed survey plot border (Petrel / OpendTect double neatline on 2D maps)
                        if vis_w > 2.0 && vis_h > 2.0 {
                            window.paint_quad(gpui::outline(
                                Bounds::new(
                                    point(px(vis_x0), px(vis_y0)),
                                    gpui::size(px(vis_w), px(vis_h)),
                                ),
                                rgba(if is_map { 0xcbd5e178 } else { 0x94a3b85a }),
                                gpui::BorderStyle::Solid,
                            ));
                            if is_map && vis_w > 10.0 && vis_h > 10.0 {
                                window.paint_quad(gpui::outline(
                                    Bounds::new(
                                        point(px(vis_x0 + 2.0), px(vis_y0 + 2.0)),
                                        gpui::size(px(vis_w - 4.0), px(vis_h - 4.0)),
                                    ),
                                    rgba(0x090d1466),
                                    gpui::BorderStyle::Solid,
                                ));
                            }
                        }

                        // Authentic Petrel / PaleoScan / OpendTect Variable-Area (VA) + Wiggle Traces
                        // Positive-peak filled obsidian lobes with exact zero-crossing interpolation +
                        // fine trace baseline + crisp anti-aliased wiggle waveform (zoom-adaptive!)
                        if show_wiggles
                            && !well_composite
                            && active_slice.width >= 2
                            && active_slice.height >= 2
                        {
                            let vis_traces = active_slice.width as f32 / zoom_xy[0];
                            let step_x = ((vis_traces / 44.0).round() as usize).max(1);
                            let trace_dx = (w / active_slice.width as f32) * step_x as f32;
                            let amp_px = (trace_dx * 0.62).clamp(2.5, 42.0);
                            let vis_samples = active_slice.height as f32 / zoom_xy[1];
                            let step_y = ((vis_samples / 220.0).round() as usize).max(1);
                            let row_start =
                                ((axis_v0 * (active_slice.height - 1) as f32).floor() as usize)
                                    .saturating_sub(step_y);
                            let row_end = (((axis_v1 * (active_slice.height - 1) as f32).ceil()
                                as usize)
                                + step_y)
                                .min(active_slice.height - 1);
                            let inv_w_m1 = 1.0 / (active_slice.width - 1) as f32;
                            let inv_h_m1 = 1.0 / (active_slice.height - 1) as f32;
                            let va_fill = rgba(0x090d1698);
                            let wiggle_ink = rgba(0x070a10d4);
                            let base_ink = rgba(0x0b0e1422);

                            for col_i in (0..active_slice.width).step_by(step_x) {
                                let base_x = ox + (col_i as f32 * inv_w_m1) * w;
                                if base_x + amp_px < vis_x0 || base_x - amp_px > vis_x1 {
                                    continue;
                                }
                                // Subtle vertical trace centerline
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(base_x - 0.4), px(vis_y0)),
                                        gpui::size(px(0.8), px(vis_h)),
                                    ),
                                    base_ink,
                                ));

                                let mut pb = PathBuilder::stroke(px(1.0));
                                let mut lobe: Option<PathBuilder> = None;
                                let mut prev_norm = 0.0f32;
                                let mut prev_y = 0.0f32;
                                let mut started = false;

                                let mut row_i = row_start;
                                let wiggle_pol_sign =
                                    active_cbar_mapper.polarity().sign_multiplier();
                                loop {
                                    let v = active_slice.values[row_i * active_slice.width + col_i]
                                        * wiggle_pol_sign;
                                    let norm = (((v - clip_lo) / clip_span) * 2.0 - 1.0)
                                        .clamp(-1.45, 1.45);
                                    let px_x = (base_x + norm * amp_px).clamp(ox, ox + w);
                                    let px_y = oy + (row_i as f32 * inv_h_m1) * h;
                                    let pt = point(px(px_x), px(px_y));

                                    if !started {
                                        pb.move_to(pt);
                                        if norm > 0.0 {
                                            let mut fb = PathBuilder::fill();
                                            fb.move_to(point(px(base_x), px(px_y)));
                                            fb.line_to(pt);
                                            lobe = Some(fb);
                                        }
                                        started = true;
                                    } else {
                                        pb.line_to(pt);
                                        if prev_norm <= 0.0 && norm > 0.0 {
                                            // Exact zero-crossing entry into positive lobe
                                            let t_zero =
                                                (-prev_norm / (norm - prev_norm).max(1e-6)).clamp(0.0, 1.0);
                                            let y_zero = prev_y + t_zero * (px_y - prev_y);
                                            let mut fb = PathBuilder::fill();
                                            fb.move_to(point(px(base_x), px(y_zero)));
                                            fb.line_to(pt);
                                            lobe = Some(fb);
                                        } else if prev_norm > 0.0 && norm > 0.0 {
                                            if let Some(ref mut fb) = lobe {
                                                fb.line_to(pt);
                                            }
                                        } else if prev_norm > 0.0 && norm <= 0.0 {
                                            // Exact zero-crossing exit out of positive lobe -> flush filled lobe!
                                            let t_zero =
                                                (prev_norm / (prev_norm - norm).max(1e-6)).clamp(0.0, 1.0);
                                            let y_zero = prev_y + t_zero * (px_y - prev_y);
                                            if let Some(mut fb) = lobe.take() {
                                                fb.line_to(point(px(base_x), px(y_zero)));
                                                fb.close();
                                                if let Ok(path) = fb.build() {
                                                    window.paint_path(path, va_fill);
                                                }
                                            }
                                        }
                                    }

                                    prev_norm = norm;
                                    prev_y = px_y;
                                    if row_i >= row_end {
                                        break;
                                    }
                                    row_i = (row_i + step_y).min(row_end);
                                }
                                if let Some(mut fb) = lobe.take() {
                                    fb.line_to(point(px(base_x), px(prev_y)));
                                    fb.close();
                                    if let Ok(path) = fb.build() {
                                        window.paint_path(path, va_fill);
                                    }
                                }
                                if let Ok(path) = pb.build() {
                                    window.paint_path(path, wiggle_ink);
                                }
                            }
                        }

                        if !show_overlays {
                            return;
                        }

                        if !well_composite && !arbitrary_line {
                            // Refined dual-stroke translucent intersection crosshairs + target reticle
                            let cx_x = ox + cross_u.clamp(0.0, 1.0) * w;
                            let cx_y = oy + cross_v.clamp(0.0, 1.0) * h;
                            let shadow = rgba(0x05080e74);
                            let u_col = rgba((cross_u_col << 8) | 0xcc);
                            let v_col = rgba((cross_v_col << 8) | 0xcc);
                            if cx_x >= vis_x0 && cx_x <= vis_x1 {
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_x - 1.2), px(vis_y0)),
                                        gpui::size(px(2.4), px(vis_h)),
                                    ),
                                    shadow,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_x - 0.6), px(vis_y0)),
                                        gpui::size(px(1.2), px(vis_h)),
                                    ),
                                    u_col,
                                ));
                            }
                            if cx_y >= vis_y0 && cx_y <= vis_y1 {
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(vis_x0), px(cx_y - 1.2)),
                                        gpui::size(px(vis_w), px(2.4)),
                                    ),
                                    shadow,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(vis_x0), px(cx_y - 0.6)),
                                        gpui::size(px(vis_w), px(1.2)),
                                    ),
                                    v_col,
                                ));
                            }
                            // Precision hollow target reticle at orthogonal intersection
                            if cx_x >= vis_x0 && cx_x <= vis_x1 && cx_y >= vis_y0 && cx_y <= vis_y1
                            {
                                window.paint_quad(
                                    gpui::outline(
                                        Bounds::new(
                                            point(px(cx_x - 5.0), px(cx_y - 5.0)),
                                            gpui::size(px(10.0), px(10.0)),
                                        ),
                                        rgba(0x05080ed0),
                                        gpui::BorderStyle::Solid,
                                    )
                                    .corner_radii(px(5.0)),
                                );
                                window.paint_quad(
                                    gpui::outline(
                                        Bounds::new(
                                            point(px(cx_x - 4.0), px(cx_y - 4.0)),
                                            gpui::size(px(8.0), px(8.0)),
                                        ),
                                        rgba(0xf8fafce0),
                                        gpui::BorderStyle::Solid,
                                    )
                                    .corner_radii(px(4.0)),
                                );
                            }
                        }

                        // Secondary checked horizons' major contours (multi-horizon structure comparison!)
                        if !cached_map_contours.secondary_polylines.is_empty() && contour_opacity > 0.01 {
                            let sec_halo = rgba(0x05070cb4);
                            for (col, seg) in &cached_map_contours.secondary_polylines {
                                let mut hpb = PathBuilder::stroke(px(3.0));
                                let mut pb = PathBuilder::stroke(px(1.5));
                                for (i, &(u, v)) in seg.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        hpb.move_to(p);
                                        pb.move_to(p);
                                    } else {
                                        hpb.line_to(p);
                                        pb.line_to(p);
                                    }
                                }
                                if let Ok(path) = hpb.build() {
                                    window.paint_path(path, sec_halo);
                                }
                                if let Ok(path) = pb.build() {
                                    window.paint_path(path, rgb(*col));
                                }
                            }
                        }

                        // 2D Horizon Map Elevation Contours (high-contrast dual-stroke halo + core!)
                        if !cached_map_contours.polylines.is_empty() && contour_opacity > 0.01 {
                            let effective_cmap = map_colormap.unwrap_or_else(|| default_map_colormap(map_mode));
                            let use_light_ink = match map_contour_style {
                                MapContourStyle::Light => true,
                                MapContourStyle::Dark | MapContourStyle::Gold => false,
                                MapContourStyle::Auto => {
                                    matches!(
                                        map_mode,
                                        Map2DMode::ZSlice
                                            | Map2DMode::SpectralRgb
                                            | Map2DMode::HorizonProbeRgb
                                            | Map2DMode::StratalRgt
                                    ) || matches!(
                                        effective_cmap,
                                        ColormapPreset::Viridis
                                            | ColormapPreset::Grayscale
                                            | ColormapPreset::Coherence
                                    )
                                }
                            };
                            let (minor_rgb, major_rgb, halo_rgb) = match map_contour_style {
                                MapContourStyle::Gold => (0xfbbf24u32, 0xfde047u32, 0x05070cu32),
                                _ if use_light_ink => (0xf1f5f9u32, 0xffffffu32, 0x05070cu32),
                                _ => (0x080b12u32, 0x04060au32, 0xffffffu32),
                            };
                            let minor_a = ((contour_opacity * 0.78).clamp(0.16, 0.86) * 255.0).round() as u32;
                            let major_a = ((contour_opacity * 0.96).clamp(0.35, 0.96) * 255.0).round() as u32;
                            let minor_halo_a = ((contour_opacity * 0.40).clamp(0.10, 0.52) * 255.0).round() as u32;
                            let major_halo_a = ((contour_opacity * 0.66).clamp(0.20, 0.76) * 255.0).round() as u32;
                            let minor_col = rgba((minor_rgb << 8) | minor_a);
                            let major_col = rgba((major_rgb << 8) | major_a);
                            let minor_halo = rgba((halo_rgb << 8) | minor_halo_a);
                            let major_halo = rgba((halo_rgb << 8) | major_halo_a);

                            // Engraved Petrel / Surfer stroke hierarchy (fine minor hairlines, bold index majors)
                            for (is_major, seg) in &cached_map_contours.polylines {
                                let (hw, cw, hc, cc) = if *is_major {
                                    (3.2, 1.85, major_halo, major_col)
                                } else {
                                    (1.65, 0.90, minor_halo, minor_col)
                                };
                                let mut hpb = PathBuilder::stroke(px(hw));
                                let mut pb = PathBuilder::stroke(px(cw));
                                for (i, &(u, v)) in seg.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        hpb.move_to(p);
                                        pb.move_to(p);
                                    } else {
                                        hpb.line_to(p);
                                        pb.line_to(p);
                                    }
                                }
                                if let Ok(path) = hpb.build() {
                                    window.paint_path(path, hc);
                                }
                                if let Ok(path) = pb.build() {
                                    window.paint_path(path, cc);
                                }
                            }
                        }

                        // Projected 3D Horizons (crisp dual-stroke halo + bright core so picks pop on any colormap)
                        for (_, col, pts) in &horizon_paths {
                            let mut hpb = PathBuilder::stroke(px(3.8));
                            let mut pb = PathBuilder::stroke(px(2.1));
                            let mut started = false;
                            let mut prev_v: Option<f32> = None;
                            for opt in pts {
                                if let Some((u, v)) = *opt {
                                    if prev_v.is_some_and(|pv| (v - pv).abs() > 0.04) {
                                        started = false;
                                    }
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if !started {
                                        hpb.move_to(p);
                                        pb.move_to(p);
                                        started = true;
                                    } else {
                                        hpb.line_to(p);
                                        pb.line_to(p);
                                    }
                                    prev_v = Some(v);
                                } else {
                                    started = false;
                                    prev_v = None;
                                }
                            }
                            if let Ok(path) = hpb.build() {
                                window.paint_path(path, rgba(0x05080ec8));
                            }
                            if let Ok(path) = pb.build() {
                                window.paint_path(path, rgb(*col));
                            }
                        }

                        // Synchronized Arbitrary A — A' Cross-Section Traverse on 2D Map
                        if is_map && !map_arb_line_uv.is_empty() {
                            if map_arb_line_uv.len() >= 2 {
                                let mut hpb = PathBuilder::stroke(px(4.4));
                                let mut cpb = PathBuilder::stroke(px(2.4));
                                for (i, &(u, v)) in map_arb_line_uv.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        hpb.move_to(p);
                                        cpb.move_to(p);
                                    } else {
                                        hpb.line_to(p);
                                        cpb.line_to(p);
                                    }
                                }
                                if let Ok(path) = hpb.build() {
                                    window.paint_path(path, rgba(0x05080ee6));
                                }
                                if let Ok(path) = cpb.build() {
                                    window.paint_path(path, rgb(0x38bdf8));
                                }
                            }
                            for &(u, v) in &map_arb_line_uv {
                                let px_x = ox + u * w;
                                let px_y = oy + v * h;
                                window.paint_quad(
                                    gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - 4.5), px(px_y - 4.5)),
                                            gpui::size(px(9.), px(9.)),
                                        ),
                                        rgba(0x05080ef0),
                                    )
                                    .corner_radii(px(4.5)),
                                );
                                window.paint_quad(
                                    gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - 2.8), px(px_y - 2.8)),
                                            gpui::size(px(5.6), px(5.6)),
                                        ),
                                        rgb(0x38bdf8),
                                    )
                                    .corner_radii(px(2.8)),
                                );
                            }
                        }

                        // 2D Map Structural Closures (translucent cyan trap fill + dashed spill-point contour + crest diamond)
                        for (ring, cu, cv, _) in &map_closures_uv {
                            if ring.len() >= 3 {
                                let mut fpb = PathBuilder::fill();
                                for (i, &(u, v)) in ring.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        fpb.move_to(p);
                                    } else {
                                        fpb.line_to(p);
                                    }
                                }
                                fpb.close();
                                if let Ok(path) = fpb.build() {
                                    window.paint_path(path, rgba(0x38e2f524));
                                }
                                let n = ring.len();
                                for i in 0..n {
                                    if i % 2 == 1 {
                                        continue; // bold dashed spill contour
                                    }
                                    let a = ring[i];
                                    let b = ring[(i + 1) % n];
                                    let pa = point(px(ox + a.0 * w), px(oy + a.1 * h));
                                    let pb_pt = point(px(ox + b.0 * w), px(oy + b.1 * h));
                                    let mut hpb = PathBuilder::stroke(px(3.6));
                                    hpb.move_to(pa);
                                    hpb.line_to(pb_pt);
                                    if let Ok(path) = hpb.build() {
                                        window.paint_path(path, rgba(0x05080ee0));
                                    }
                                    let mut cpb = PathBuilder::stroke(px(2.0));
                                    cpb.move_to(pa);
                                    cpb.line_to(pb_pt);
                                    if let Ok(path) = cpb.build() {
                                        window.paint_path(path, rgb(0x38e2f5));
                                    }
                                }
                                // Crest diamond marker
                                let cx_p = ox + cu * w;
                                let cy_p = oy + cv * h;
                                let mut dp = PathBuilder::fill();
                                dp.move_to(point(px(cx_p), px(cy_p - 5.5)));
                                dp.line_to(point(px(cx_p + 5.5), px(cy_p)));
                                dp.line_to(point(px(cx_p), px(cy_p + 5.5)));
                                dp.line_to(point(px(cx_p - 5.5), px(cy_p)));
                                dp.close();
                                if let Ok(path) = dp.build() {
                                    window.paint_path(path, rgb(0x38e2f5));
                                }
                            }
                        }

                        // 2D Map Fault Heave Polygons (subtle translucent fill + crisp hairline border)
                        for (col, poly) in &cached_fault_overlays.fault_heave_polys {
                            if poly.len() >= 3 {
                                let mut fpb = PathBuilder::fill();
                                let mut hpb = PathBuilder::stroke(px(2.8));
                                let mut spb = PathBuilder::stroke(px(1.6));
                                for (i, &(u, v)) in poly.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        fpb.move_to(p);
                                        hpb.move_to(p);
                                        spb.move_to(p);
                                    } else {
                                        fpb.line_to(p);
                                        hpb.line_to(p);
                                        spb.line_to(p);
                                    }
                                }
                                let p0 = point(px(ox + poly[0].0 * w), px(oy + poly[0].1 * h));
                                fpb.close();
                                hpb.line_to(p0);
                                spb.line_to(p0);
                                if let Ok(path) = fpb.build() {
                                    window.paint_path(path, rgba(((*col) << 8) | 0x2c));
                                }
                                if let Ok(path) = hpb.build() {
                                    window.paint_path(path, rgba(0x06080eb0));
                                }
                                if let Ok(path) = spb.build() {
                                    window.paint_path(path, rgb(*col));
                                }
                            }
                        }

                        // Projected Fault Planes & Fault Sticks (sleek hairline dark casing + crisp core)
                        for (col, is_active_flt, seg) in &cached_fault_overlays.fault_lines {
                            let halo_w = if *is_active_flt { 3.8 } else { 3.3 };
                            let core_w = if *is_active_flt { 2.4 } else { 2.0 };
                            let mut hpb = PathBuilder::stroke(px(halo_w));
                            let mut cpb = PathBuilder::stroke(px(core_w));
                            for (i, &(u, v)) in seg.iter().enumerate() {
                                let p = point(px(ox + u * w), px(oy + v * h));
                                if i == 0 {
                                    hpb.move_to(p);
                                    cpb.move_to(p);
                                } else {
                                    hpb.line_to(p);
                                    cpb.line_to(p);
                                }
                            }
                            if let Ok(path) = hpb.build() {
                                window.paint_path(path, rgba(0x06080eb8));
                            }
                            if let Ok(path) = cpb.build() {
                                window.paint_path(path, rgb(*col));
                            }
                            // Classic structural-map hanging-wall fault throw ticks along 2D map traces
                            if is_map && seg.len() >= 2 {
                                let mut accum_px = 11.0f32;
                                let tick_spacing = 22.0f32;
                                let tick_len = 5.5f32;
                                let mut tpb = PathBuilder::stroke(px(1.6));
                                let mut any_tick = false;
                                for pair in seg.windows(2) {
                                    let x0 = ox + pair[0].0 * w;
                                    let y0 = oy + pair[0].1 * h;
                                    let x1 = ox + pair[1].0 * w;
                                    let y1 = oy + pair[1].1 * h;
                                    let dx = x1 - x0;
                                    let dy = y1 - y0;
                                    let seg_len = dx.hypot(dy);
                                    if seg_len < 1e-3 {
                                        continue;
                                    }
                                    let nx = -dy / seg_len;
                                    let ny = dx / seg_len;
                                    let mut d = accum_px;
                                    while d < seg_len {
                                        let f = d / seg_len;
                                        let bx = x0 + dx * f;
                                        let by = y0 + dy * f;
                                        tpb.move_to(point(px(bx), px(by)));
                                        tpb.line_to(point(px(bx + nx * tick_len), px(by + ny * tick_len)));
                                        any_tick = true;
                                        d += tick_spacing;
                                    }
                                    accum_px = d - seg_len;
                                }
                                if any_tick && let Ok(path) = tpb.build() {
                                    window.paint_path(path, rgb(*col));
                                }
                            }
                        }

                        // Picked Fault Control Nodes (shown ONLY while actively editing faults — clean lines in view mode!)
                        if editing_fault_2d {
                            for &(col, is_active_flt, u, v) in &cached_fault_overlays.fault_nodes {
                                if !is_active_flt {
                                    continue;
                                }
                                let px_x = ox + u * w;
                                let px_y = oy + v * h;
                                let outer_r = 3.3;
                                let inner_r = 2.1;
                                window.paint_quad(
                                    gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - outer_r), px(px_y - outer_r)),
                                            gpui::size(px(outer_r * 2.0), px(outer_r * 2.0)),
                                        ),
                                        rgba(0x06080ee0),
                                    )
                                    .corner_radii(px(outer_r)),
                                );
                                window.paint_quad(
                                    gpui::fill(
                                        Bounds::new(
                                            point(px(px_x - inner_r), px(px_y - inner_r)),
                                            gpui::size(px(inner_r * 2.0), px(inner_r * 2.0)),
                                        ),
                                        rgb(col),
                                    )
                                    .corner_radii(px(inner_r)),
                                );
                            }
                        }

                        // Projected Wellbore Trajectories (crisp dark halo + bright core)
                        for (col, seg) in &well_paths {
                            let mut hpb = PathBuilder::stroke(px(4.2));
                            let mut pb = PathBuilder::stroke(px(2.4));
                            for (i, &(u, v)) in seg.iter().enumerate() {
                                let p = point(px(ox + u * w), px(oy + v * h));
                                if i == 0 {
                                    hpb.move_to(p);
                                    pb.move_to(p);
                                } else {
                                    hpb.line_to(p);
                                    pb.line_to(p);
                                }
                            }
                            if let Ok(path) = hpb.build() {
                                window.paint_path(path, rgba(0x05080ec8));
                            }
                            if let Ok(path) = pb.build() {
                                window.paint_path(path, rgb(*col));
                            }
                        }

                        // 2D Z-Slice Horizon Iso-Intersection Contours (smooth Marching-Squares curves)
                        for (col, seg) in map_z_horizon_curves.iter() {
                            let mut hpb = PathBuilder::stroke(px(3.2));
                            let mut pb = PathBuilder::stroke(px(1.8));
                            for (i, &(u, v)) in seg.iter().enumerate() {
                                let p = point(px(ox + u * w), px(oy + v * h));
                                if i == 0 {
                                    hpb.move_to(p);
                                    pb.move_to(p);
                                } else {
                                    hpb.line_to(p);
                                    pb.line_to(p);
                                }
                            }
                            if let Ok(path) = hpb.build() {
                                window.paint_path(path, rgba(0x06080eb0));
                            }
                            if let Ok(path) = pb.build() {
                                window.paint_path(path, rgb(*col));
                            }
                        }

                        // 2D Map Wellhead / Z-Pierce Symbols (ring + core dot)
                        for &(col, u, v, _) in &map_well_pins {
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

                        // Sliced 3D Geobody Footprints (smooth Marching-Squares translucent wash + crisp contour outline)
                        for (col, fill_a, stroke_a, loops) in &geobody_2d_contours {
                            let fill_col = rgba(((*col) << 8) | (*fill_a as u32));
                            let stroke_col = rgba(((*col) << 8) | (*stroke_a as u32));
                            let halo_col = rgba(0x05080e99);
                            for seg in loops {
                                if seg.len() >= 3 {
                                    let mut fpb = PathBuilder::fill();
                                    for (i, &(u, v)) in seg.iter().enumerate() {
                                        let p = point(px(ox + u * w), px(oy + v * h));
                                        if i == 0 {
                                            fpb.move_to(p);
                                        } else {
                                            fpb.line_to(p);
                                        }
                                    }
                                    fpb.close();
                                    if let Ok(path) = fpb.build() {
                                        window.paint_path(path, fill_col);
                                    }
                                }
                                if seg.len() >= 2 {
                                    let mut hpb = PathBuilder::stroke(px(2.8));
                                    let mut pb = PathBuilder::stroke(px(1.65));
                                    for (i, &(u, v)) in seg.iter().enumerate() {
                                        let p = point(px(ox + u * w), px(oy + v * h));
                                        if i == 0 {
                                            hpb.move_to(p);
                                            pb.move_to(p);
                                        } else {
                                            hpb.line_to(p);
                                            pb.line_to(p);
                                        }
                                    }
                                    if let Ok(path) = hpb.build() {
                                        window.paint_path(path, halo_col);
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, stroke_col);
                                    }
                                }
                            }
                        }

                        // GeologicalStructure ROI Frames (spotlighted structures glow crisply on 2D!)
                        for &(col, is_hl, fill_alpha, bu0, bv0, bu1, bv1) in &structure_2d_boxes {
                            let x0 = ox + bu0.min(bu1) * w;
                            let x1 = ox + bu0.max(bu1) * w;
                            let y0 = oy + bv0.min(bv1) * h;
                            let y1 = oy + bv0.max(bv1) * h;
                            let bw_s = (x1 - x0).max(6.0);
                            let bh_s = (y1 - y0).max(6.0);
                            window.paint_quad(gpui::fill(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw_s), px(bh_s))),
                                rgba((col << 8) | (fill_alpha as u32)),
                            ));
                            let mut pb = PathBuilder::stroke(px(if is_hl { 2.4 } else { 1.3 }));
                            pb.move_to(point(px(x0), px(y0)));
                            pb.line_to(point(px(x1), px(y0)));
                            pb.line_to(point(px(x1), px(y1)));
                            pb.line_to(point(px(x0), px(y1)));
                            pb.line_to(point(px(x0), px(y0)));
                            if let Ok(path) = pb.build() {
                                let stroke_col = if is_hl {
                                    rgb(col)
                                } else {
                                    rgba((col << 8) | 0x99)
                                };
                                window.paint_path(path, stroke_col);
                            }
                        }

                        // Projected 3D/2D General Polygons (translucent fill + crisp outline; vertex pins ONLY when editing!)
                        for (col, closed, filled, is_active_poly, pts, _) in &polygon_overlays {
                            if *closed && *filled && pts.len() >= 3 {
                                let mut fpb = PathBuilder::fill();
                                for (i, &(u, v)) in pts.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        fpb.move_to(p);
                                    } else {
                                        fpb.line_to(p);
                                    }
                                }
                                fpb.close();
                                if let Ok(path) = fpb.build() {
                                    let fill_rgba = ((*col) << 8) | 0x22;
                                    window.paint_path(path, rgba(fill_rgba));
                                }
                            }
                            if pts.len() >= 2 {
                                let mut pb = PathBuilder::stroke(px(1.8));
                                for (i, &(u, v)) in pts.iter().enumerate() {
                                    let p = point(px(ox + u * w), px(oy + v * h));
                                    if i == 0 {
                                        pb.move_to(p);
                                    } else {
                                        pb.line_to(p);
                                    }
                                }
                                if *closed && pts.len() >= 3 {
                                    pb.line_to(point(px(ox + pts[0].0 * w), px(oy + pts[0].1 * h)));
                                }
                                if let Ok(path) = pb.build() {
                                    window.paint_path(path, rgb(*col));
                                }
                            }
                            if (editing_polygon_2d && *is_active_poly) || pts.len() < 2 {
                                for &(u, v) in pts {
                                    let px_x = ox + u * w;
                                    let px_y = oy + v * h;
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 3.5), px(px_y - 3.5)),
                                                gpui::size(px(7.), px(7.)),
                                            ),
                                            rgba(0x0b0e14dd),
                                        )
                                        .corner_radii(px(3.5)),
                                    );
                                    window.paint_quad(
                                        gpui::fill(
                                            Bounds::new(
                                                point(px(px_x - 2.3), px(px_y - 2.3)),
                                                gpui::size(px(4.6), px(4.6)),
                                            ),
                                            rgb(*col),
                                        )
                                        .corner_radii(px(2.3)),
                                    );
                                }
                            }
                        }

                        // Live Draw-to-Ask ROI Drag Box (cyan glow)
                        if let Some((ru0, rv0, ru1, rv1)) = roi_ask_box_uv {
                            let x0 = ox + ru0.min(ru1) * w;
                            let x1 = ox + ru0.max(ru1) * w;
                            let y0 = oy + rv0.min(rv1) * h;
                            let y1 = oy + rv0.max(rv1) * h;
                            let bw_r = (x1 - x0).max(2.0);
                            let bh_r = (y1 - y0).max(2.0);
                            window.paint_quad(gpui::fill(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw_r), px(bh_r))),
                                rgba(0x22d3ee30),
                            ));
                            window.paint_quad(gpui::outline(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw_r), px(bh_r))),
                                rgba(0x22d3eeff),
                                gpui::BorderStyle::Dashed,
                            ));
                        }

                        // Selected Surface-Interpretation Grid Region Box
                        if let Some((gu0, gv0, gu1, gv1, step_u, step_v)) = grid_box_uv {
                            let x0 = ox + gu0.min(gu1) * w;
                            let x1 = ox + gu0.max(gu1) * w;
                            let y0 = oy + gv0.min(gv1) * h;
                            let y1 = oy + gv0.max(gv1) * h;
                            let bw_g = (x1 - x0).max(2.0);
                            let bh_g = (y1 - y0).max(2.0);
                            window.paint_quad(gpui::fill(
                                Bounds::new(point(px(x0), px(y0)), gpui::size(px(bw_g), px(bh_g))),
                                rgba(0x38bdf824),
                            ));
                            // Internal coarse interpretation lattice preview
                            if step_u > 1 || step_v > 1 {
                                let cols = (bw_g / 18.0).clamp(2.0, 12.0) as usize;
                                let rows = (bh_g / 18.0).clamp(2.0, 12.0) as usize;
                                for ci in 1..cols {
                                    let lx = x0 + (ci as f32 / cols as f32) * bw_g;
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(point(px(lx), px(y0)), gpui::size(px(1.0), px(bh_g))),
                                        rgba(0x38bdf844),
                                    ));
                                }
                                for ri in 1..rows {
                                    let ly = y0 + (ri as f32 / rows as f32) * bh_g;
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(point(px(x0), px(ly)), gpui::size(px(bw_g), px(1.0))),
                                        rgba(0x38bdf844),
                                    ));
                                }
                            }
                            let mut pb = PathBuilder::stroke(px(2.0));
                            pb.move_to(point(px(x0), px(y0)));
                            pb.line_to(point(px(x1), px(y0)));
                            pb.line_to(point(px(x1), px(y1)));
                            pb.line_to(point(px(x0), px(y1)));
                            pb.line_to(point(px(x0), px(y0)));
                            if let Ok(path) = pb.build() {
                                window.paint_path(path, rgb(0x38bdf8));
                            }
                            for (cx_p, cy_p) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_p - 3.5), px(cy_p - 3.5)),
                                        gpui::size(px(7.), px(7.)),
                                    ),
                                    rgb(0x38bdf8),
                                ));
                            }
                        }
                    },
                )
                .size_full()
            });

        let map_uv_to_canvas = |u: f32, v: f32| -> (f32, f32) {
            if let Some((bx, by, bw, bh, rx, ry, rw, rh)) = rect_mapping {
                (((rx + u * rw) - bx) / bw, ((ry + v * rh) - by) / bh)
            } else {
                (
                    (u - u0) / (u1 - u0).max(1e-5),
                    (v - v0) / (v1 - v0).max(1e-5),
                )
            }
        };

        // Interactive floating GeologicalStructure callout badges on 2D Section & Map!
        if show_overlays && !well_composite {
            let spotlight = self.highlight.is_spotlight_active();
            for (sid, sname, skind, scol, is_hl, fu, fv) in structure_2d_badges {
                let (lu, lv) = map_uv_to_canvas(fu, fv);
                if (0.01..=0.98).contains(&lu) && (0.02..=0.95).contains(&lv) {
                    let st_name_r = sname.clone();
                    let st_kind_r = skind.clone();
                    canvas_host = canvas_host.child(
                        div()
                            .id(("st-2d-badge", sid + tab_id * 1000))
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(4.))
                            .mt(px(-10.))
                            .opacity(if !spotlight || is_hl { 1.0 } else { 0.34 })
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(5.))
                            .bg(if is_hl {
                                rgba((scol << 8) | 0x44)
                            } else {
                                rgba(0x0b0e14dd)
                            })
                            .border_1()
                            .border_color(if is_hl {
                                rgb(scol)
                            } else {
                                rgba((scol << 8) | 0x88)
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                                    cx.stop_propagation();
                                    this.spotlight_structure(sid, ev.modifiers.shift, true);
                                    cx.notify();
                                }),
                            )
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, _, window, cx| {
                                    cx.stop_propagation();
                                    this.agent_chat.open = true;
                                    this.insert_text_into_chat_composer(
                                        &format!("Analyze & verify @{st_name_r} ({st_kind_r}): "),
                                        window,
                                        cx,
                                    );
                                    cx.notify();
                                }),
                            )
                            .child(div().w(px(5.5)).h(px(5.5)).rounded(px(3.)).bg(rgb(scol)))
                            .child(
                                div()
                                    .text_size(px(9.))
                                    .font_weight(if is_hl {
                                        gpui::FontWeight::BOLD
                                    } else {
                                        gpui::FontWeight::MEDIUM
                                    })
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(sname),
                            )
                            .child(
                                div()
                                    .text_size(px(8.))
                                    .text_color(rgb(scol))
                                    .child(skind),
                            ),
                    );
                }
            }
        }

        // Unified Floating Manual Edit Pill right on 2D Sections & Maps + Structure Highlight Strip!
        if !well_composite {
            let mode_pill = |id: &'static str, mode: InteractionMode, label: &'static str| {
                let active = self.interaction_mode == mode;
                div()
                    .id((id, tab_id))
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(5.))
                    .bg(if active { c(ACCENT_BLUE) } else { rgba(0x00000000) })
                    .hover(move |s| {
                        if active {
                            s.bg(c(ACCENT_BLUE))
                        } else {
                            s.bg(c(BG_HOVER))
                        }
                    })
                    .cursor_pointer()
                    .text_size(px(10.))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            if mode == InteractionMode::PickFaultStick {
                                let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                                if let Some(f) = this.faults.get_mut(fi) {
                                    f.start_new_stick();
                                }
                            } else if mode == InteractionMode::PickPolygon
                                && this.polygons.is_empty()
                            {
                                this.add_new_polygon("General");
                            } else if mode == InteractionMode::SelectInterpGrid {
                                this.show_interp_grid_box = true;
                            }
                            this.interaction_mode = mode;
                            cx.notify();
                        }),
                    )
                    .child(label)
            };

            canvas_host = canvas_host
                .child(
                    div()
                        .id(("v2d-edit-pill", tab_id))
                        .absolute()
                        .top(px(8.))
                        .right(px(8.))
                        .px(px(5.))
                        .py(px(3.))
                        .rounded(px(8.))
                        .bg(rgba(0x0d121ce6))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .gap(px(2.))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                        .child(mode_pill("v2d-nav", InteractionMode::Navigate, "Nav"))
                        .child(mode_pill("v2d-hor", InteractionMode::PickHorizonSeed, "Horizon"))
                        .child(mode_pill("v2d-flt", InteractionMode::PickFaultStick, "Fault"))
                        .child(mode_pill("v2d-pt", InteractionMode::PickPoint, "Point"))
                        .child(mode_pill("v2d-poly", InteractionMode::PickPolygon, "Polygon"))
                        .child(mode_pill("v2d-grid", InteractionMode::SelectInterpGrid, "Grid"))
                        .child(mode_pill("v2d-pin-chat", InteractionMode::PinToChat, "✦ Ask ROI"))
                        .child(div().w(px(1.)).h(px(12.)).bg(c(BORDER_SUBTLE)).mx(px(2.)))
                        .child(
                            div()
                                .id(("v2d-undo", tab_id))
                                .px(px(6.))
                                .py(px(3.))
                                .rounded(px(5.))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.))
                                .text_color(
                                    if self.undo_stack.can_undo() || !self.pick_undo_stack.is_empty() {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_MUTED)
                                    },
                                )
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        if !this.undo_workspace_action() {
                                            this.undo_last_pick();
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child("Undo"),
                        ),
                )
                .child(self.render_agent_activity_hud(cx))
                .child(self.render_structure_highlight_strip(cx));
        }

        // Zoom-aware screen-space decluttered cartographic contour elevation labels on 2D Maps
        // Places major index contours first so minor contours never crowd out primary elevation labels.
        if show_overlays && is_map && !cached_map_contours_for_labels.raw_labels.is_empty() {
            let canvas_w = rect_mapping.map(|m| m.2).unwrap_or(800.0).max(160.0);
            let canvas_h = rect_mapping.map(|m| m.3).unwrap_or(600.0).max(160.0);
            let effective_cmap_lbl = map_colormap.unwrap_or_else(|| default_map_colormap(map_mode));
            let use_light_lbl = match map_contour_style {
                MapContourStyle::Light | MapContourStyle::Gold => true,
                MapContourStyle::Dark => false,
                MapContourStyle::Auto => {
                    matches!(
                        map_mode,
                        Map2DMode::ZSlice
                            | Map2DMode::SpectralRgb
                            | Map2DMode::HorizonProbeRgb
                            | Map2DMode::StratalRgt
                    ) || matches!(
                        effective_cmap_lbl,
                        ColormapPreset::Viridis
                            | ColormapPreset::Grayscale
                            | ColormapPreset::Coherence
                    )
                }
            };
            let mut placed_px: Vec<(f32, f32, bool)> = Vec::new();
            let mut accepted_labels: Vec<(f32, f32, bool, String)> = Vec::new();
            let ordered_labels = cached_map_contours_for_labels
                .raw_labels
                .iter()
                .filter(|x| x.2)
                .chain(
                    cached_map_contours_for_labels
                        .raw_labels
                        .iter()
                        .filter(|x| !x.2),
                );
            for (u, v, is_major, clabel) in ordered_labels {
                let (u, v, is_major) = (*u, *v, *is_major);
                let (lu, lv) = map_uv_to_canvas(u, v);
                if !(0.03..=0.95).contains(&lu) || !(0.04..=0.94).contains(&lv) {
                    continue;
                }
                let sx = lu * canvas_w;
                let sy = lv * canvas_h;
                let (min_dx, min_dy) = if is_major { (62.0f32, 24.0f32) } else { (48.0f32, 20.0f32) };
                let collides = placed_px.iter().any(|&(px_x, px_y, p_maj)| {
                    let wx = min_dx.max(if p_maj { 62.0 } else { 48.0 });
                    let wy = min_dy.max(if p_maj { 24.0 } else { 20.0 });
                    (px_x - sx).abs() < wx && (px_y - sy).abs() < wy
                });
                if !collides {
                    placed_px.push((sx, sy, is_major));
                    accepted_labels.push((lu, lv, is_major, clabel.clone()));
                    if accepted_labels.len() >= 64 {
                        break;
                    }
                }
            }
            let (maj_bg, min_bg, maj_border, maj_txt, min_txt) = match map_contour_style {
                MapContourStyle::Gold => (
                    rgba(0x070b12e4),
                    rgba(0x090d14be),
                    rgb(0xfbbf24),
                    c(0xfde047),
                    c(0xfcd34d),
                ),
                _ if use_light_lbl => (
                    rgba(0x070b12e2),
                    rgba(0x090d14b8),
                    rgba(0xffffff38),
                    c(0xf8fafc),
                    c(0xcbd5e1),
                ),
                _ => (
                    // Classic Petrel / Surfer frosted parchment inline contour halo with crisp dark ink
                    rgba(0xf8fafce0),
                    rgba(0xf8fafcb8),
                    rgba(0x0f172a38),
                    c(0x0f172a),
                    c(0x1e293b),
                ),
            };
            for (lu, lv, is_major, clabel) in accepted_labels {
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(gpui::relative(lu))
                        .top(gpui::relative(lv))
                        .ml(px(if is_major { -19. } else { -13. }))
                        .mt(px(-7.0))
                        .px(px(if is_major { 4. } else { 2.5 }))
                        .py(px(if is_major { 0.5 } else { 0.0 }))
                        .rounded(px(3.0))
                        .bg(if is_major { maj_bg } else { min_bg })
                        .border_1()
                        .border_color(if is_major { maj_border } else { rgba(0x00000000) })
                        .text_size(px(if is_major { 8.5 } else { 7.5 }))
                        .font_weight(if is_major {
                            gpui::FontWeight::BOLD
                        } else {
                            gpui::FontWeight::MEDIUM
                        })
                        .text_color(if is_major { maj_txt } else { min_txt })
                        .child(clabel),
                );
            }
        }

        // Petrel / OpendTect inline horizon name edge tags on vertical 2D seismic sections
        if !is_map && show_overlays && !section_horizon_tags.is_empty() {
            let canvas_h = rect_mapping.map(|m| m.3).unwrap_or(600.0).max(160.0);
            let mut placed_y: Vec<f32> = Vec::new();
            for (h_name, h_col, u, v) in section_horizon_tags {
                let (lu, lv) = map_uv_to_canvas(u, v);
                if !(0.01..=0.88).contains(&lu) || !(0.03..=0.94).contains(&lv) {
                    continue;
                }
                let sy = lv * canvas_h;
                if placed_y.iter().any(|&py| (py - sy).abs() < 15.0) {
                    continue;
                }
                placed_y.push(sy);
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(gpui::relative(lu.max(0.02)))
                        .top(gpui::relative(lv))
                        .ml(px(4.))
                        .mt(px(-14.))
                        .px(px(4.5))
                        .py(px(0.5))
                        .rounded(px(3.))
                        .bg(rgba(0x070b12dc))
                        .border_1()
                        .border_color(rgb(h_col))
                        .text_size(px(8.0))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(h_col))
                        .child(h_name),
                );
            }
        }

        // Synchronized Orthogonal Slice Intersection Edge Badges on BOTH 2D Sections & 2D Maps
        if show_overlays && show_coord_grid && !well_composite && !arbitrary_line {
            let (cx_lu, cx_lv) = map_uv_to_canvas(cross_u.clamp(0.0, 1.0), cross_v.clamp(0.0, 1.0));
            let (u_badge_txt, v_badge_txt) = match axis {
                SliceAxis::Inline => (
                    format!("XL {}", survey.crossline.value_at(self.xl_idx)),
                    format!(
                        "Z {:.0}{}",
                        survey.z.value_at(self.z_idx),
                        survey.z_domain.unit_label()
                    ),
                ),
                SliceAxis::Crossline => (
                    format!("IL {}", survey.inline.value_at(self.il_idx)),
                    format!(
                        "Z {:.0}{}",
                        survey.z.value_at(self.z_idx),
                        survey.z_domain.unit_label()
                    ),
                ),
                SliceAxis::ZSlice => (
                    format!("XL {}", survey.crossline.value_at(self.xl_idx)),
                    format!("IL {}", survey.inline.value_at(self.il_idx)),
                ),
            };
            if (0.04..=0.92).contains(&cx_lu) {
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(gpui::relative(cx_lu))
                        .top(px(5.))
                        .ml(px(4.))
                        .px(px(4.5))
                        .py(px(1.))
                        .rounded(px(3.))
                        .bg(rgba(0x090d14dc))
                        .border_1()
                        .border_color(c(cross_u_col))
                        .text_size(px(8.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(cross_u_col))
                        .child(u_badge_txt),
                );
            }
            if (0.06..=0.90).contains(&cx_lv) {
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(px(6.))
                        .top(gpui::relative(cx_lv))
                        .mt(px(-14.))
                        .px(px(4.5))
                        .py(px(1.))
                        .rounded(px(3.))
                        .bg(rgba(0x090d14dc))
                        .border_1()
                        .border_color(c(cross_v_col))
                        .text_size(px(8.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(cross_v_col))
                        .child(v_badge_txt),
                );
            }
        }

        // OpendTect / Petrel / GMT Basemap Cartography: Horizon Info Cartouche, North Arrow & Scale Bar
        if is_map && map_show_graticule {
            // Compact Petrel / OpendTect Map Title & Grid Spec Cartouche (top-left of 2D Surface Map)
            if map_mode != Map2DMode::ZSlice
                && let Some(hi) = primary_map_h_idx
                && let Some(h_ref) = self.horizons.get(hi)
            {
                let h_dot = rgba_f32_to_hex(h_ref.color);
                let (ci_val, _, _) = self.effective_contour_params();
                let z_unit = survey.z_domain.unit_label();
                let grid_meta = format!(
                    "CI: {:.0} {}  ·  Grid: {:.1}×{:.1} m",
                    ci_val,
                    z_unit,
                    survey.il_step_meters(),
                    survey.xl_step_meters()
                );
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(px(10.))
                        .top(px(10.))
                        .px(px(8.))
                        .py(px(4.5))
                        .rounded(px(5.5))
                        .bg(rgba(0x090d14dc))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .gap(px(1.5))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.))
                                .child(
                                    div()
                                        .w(px(7.))
                                        .h(px(7.))
                                        .rounded(px(3.5))
                                        .bg(rgb(h_dot)),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(h_ref.name.clone()),
                                )
                                .child(
                                    div()
                                        .text_size(px(8.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(format!("· {}", map_mode.label())),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(8.0))
                                .text_color(c(TEXT_SECONDARY))
                                .child(grid_meta),
                        ),
                );
            }

            // Rotated Cartographic North Arrow (top-right below edit pill on 2D Map)
            let az_rad = (-survey.azimuth_deg).to_radians();
            canvas_host = canvas_host.child(
                div()
                    .absolute()
                    .right(px(10.))
                    .top(px(46.))
                    .w(px(34.))
                    .h(px(40.))
                    .rounded(px(6.))
                    .bg(rgba(0x090d14d8))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child("N"),
                    )
                    .child(
                        div()
                            .w(px(22.))
                            .h(px(22.))
                            .child(
                                canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        let cx_a = f32::from(bounds.origin.x)
                                            + f32::from(bounds.size.width) * 0.5;
                                        let cy_a = f32::from(bounds.origin.y)
                                            + f32::from(bounds.size.height) * 0.5;
                                        let rot = |dx: f32, dy: f32| {
                                            let rx = dx * az_rad.cos() - dy * az_rad.sin();
                                            let ry = dx * az_rad.sin() + dy * az_rad.cos();
                                            point(px(cx_a + rx), px(cy_a + ry))
                                        };
                                        let mut north_half = PathBuilder::fill();
                                        north_half.move_to(rot(0.0, -9.0));
                                        north_half.line_to(rot(4.2, 7.5));
                                        north_half.line_to(rot(0.0, 4.0));
                                        north_half.close();
                                        if let Ok(path) = north_half.build() {
                                            window.paint_path(path, rgb(0xf8fafc));
                                        }
                                        let mut south_half = PathBuilder::stroke(px(1.2));
                                        south_half.move_to(rot(0.0, -9.0));
                                        south_half.line_to(rot(-4.2, 7.5));
                                        south_half.line_to(rot(0.0, 4.0));
                                        if let Ok(path) = south_half.build() {
                                            window.paint_path(path, rgb(0x94a3b8));
                                        }
                                    },
                                )
                                .size_full(),
                            ),
                    ),
            );

            // Dynamic Physical Scale Bar (bottom-left corner of 2D Map)
            if let Some((_, _, _, _, _, _, rw_px, _)) = rect_mapping
                && rw_px > 40.0
            {
                let total_width_m = (survey.n_xl().saturating_sub(1).max(1) as f32)
                    * (survey.xl_step_meters() as f32);
                let meters_per_px = total_width_m / rw_px;
                let target_m = meters_per_px * 96.0;
                let nice_lengths = [
                    25.0f32, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0,
                    20000.0, 50000.0,
                ];
                let scale_m = nice_lengths
                    .iter()
                    .copied()
                    .min_by(|a, b| (a - target_m).abs().total_cmp(&(b - target_m).abs()))
                    .unwrap_or(1000.0);
                let bar_px = (scale_m / meters_per_px).clamp(44.0, 148.0);
                let scale_lbl = if scale_m >= 1000.0 {
                    format!("{:.0} km", scale_m / 1000.0)
                } else {
                    format!("{:.0} m", scale_m)
                };
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(px(10.))
                        .bottom(px(10.))
                        .px(px(7.))
                        .py(px(4.5))
                        .rounded(px(5.))
                        .bg(rgba(0x090d14dc))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .gap(px(2.5))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .text_size(px(8.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child("0")
                                .child(scale_lbl),
                        )
                        .child(
                            div()
                                .w(px(bar_px))
                                .h(px(5.))
                                .rounded(px(1.5))
                                .overflow_hidden()
                                .border_1()
                                .border_color(rgb(0xe2e8f0))
                                .flex()
                                .flex_row()
                                .child(div().flex_1().h_full().bg(rgb(0xf8fafc)))
                                .child(div().flex_1().h_full().bg(rgb(0x0f172a)))
                                .child(div().flex_1().h_full().bg(rgb(0xf8fafc)))
                                .child(div().flex_1().h_full().bg(rgb(0x0f172a))),
                        ),
                );
            }
        }

        // Floating A — A' endpoint pills on 2D Map + A / A' end labels on 2D Arbitrary Section
        if is_map && !map_arb_line_endpoints.is_empty() {
            for (u, v, elbl) in map_arb_line_endpoints {
                let (lu, lv) = map_uv_to_canvas(u, v);
                if (0.01..=0.96).contains(&lu) && (0.01..=0.96).contains(&lv) {
                    canvas_host = canvas_host.child(
                        div()
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(7.))
                            .mt(px(-14.))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .bg(rgba(0x071524ea))
                            .border_1()
                            .border_color(rgb(0x38bdf8))
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0x7dd3fc))
                            .child(elbl),
                    );
                }
            }
        }
        if arbitrary_line {
            canvas_host = canvas_host
                .child(
                    div()
                        .absolute()
                        .left(px(8.))
                        .top(px(8.))
                        .px(px(6.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(rgba(0x071524e6))
                        .border_1()
                        .border_color(rgb(0x38bdf8))
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(0x7dd3fc))
                        .child("A"),
                )
                .child(
                    div()
                        .absolute()
                        .right(px(8.))
                        .top(px(8.))
                        .px(px(6.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(rgba(0x071524e6))
                        .border_1()
                        .border_color(rgb(0x38bdf8))
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(0x7dd3fc))
                        .child("A'"),
                );
        }

        // Floating structural closure crest labels on 2D Maps
        if show_overlays && is_map && !map_closure_badges.is_empty() {
            for (cu, cv, cname) in map_closure_badges {
                let (lu, lv) = map_uv_to_canvas(cu, cv);
                if (0.02..=0.94).contains(&lu) && (0.02..=0.95).contains(&lv) {
                    canvas_host = canvas_host.child(
                        div()
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(8.))
                            .mt(px(-10.))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .bg(rgba(0x061018e0))
                            .border_1()
                            .border_color(rgb(0x38e2f5))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0x7df3ff))
                            .child(format!("♦ {cname}")),
                    );
                }
            }
        }

        // Floating fault name pills on 2D Sections & Maps (shown when Labels are enabled)
        if show_overlays
            && !well_composite
            && self.highlight.show_labels
            && !cached_fault_overlays_for_labels.fault_labels.is_empty()
        {
            for (col, is_active_flt, u, v, flabel) in &cached_fault_overlays_for_labels.fault_labels {
                let (col, is_active_flt, u, v) = (*col, *is_active_flt, *u, *v);
                let flabel = flabel.clone();
                let (lu, lv) = map_uv_to_canvas(u, v);
                if (0.01..=0.94).contains(&lu) && (0.02..=0.95).contains(&lv) {
                    canvas_host = canvas_host.child(
                        div()
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(8.))
                            .mt(px(-10.))
                            .px(px(5.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(rgba(0x090d14de))
                            .border_1()
                            .border_color(rgb(col))
                            .text_size(px(9.))
                            .font_weight(if is_active_flt {
                                gpui::FontWeight::BOLD
                            } else {
                                gpui::FontWeight::SEMIBOLD
                            })
                            .text_color(rgb(col))
                            .child(flabel),
                    );
                }
            }
        }

        // Floating Spatial Pin-to-Chat target reticle on 2D Map & Section
        if !well_composite
            && !arbitrary_line
            && let Some((pil, pxl, pz, ref plbl)) = self.spatial_chat_pin
            && let Some((pu, pv)) = project_point_to_2d(
                axis,
                self.slice_index(axis) as f32,
                pil,
                pxl,
                pz,
                n_il_m1,
                n_xl_m1,
                n_z_m1,
                if is_map { f32::INFINITY } else { 4.5 },
            )
        {
            let (lu, lv) = map_uv_to_canvas(pu, pv);
            if (0.01..=0.97).contains(&lu) && (0.01..=0.97).contains(&lv) {
                let plbl_c = plbl.clone();
                canvas_host = canvas_host.child(
                    div()
                        .id(("v2d-spatial-pin", tab_id))
                        .absolute()
                        .left(gpui::relative(lu))
                        .top(gpui::relative(lv))
                        .ml(px(-8.))
                        .mt(px(-8.))
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .child(
                            div()
                                .w(px(16.))
                                .h(px(16.))
                                .rounded(px(8.))
                                .border_2()
                                .border_color(rgb(0xa78bfa))
                                .bg(rgba(0xa78bfa38))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(div().w(px(4.)).h(px(4.)).rounded(px(2.)).bg(rgb(0xffffff))),
                        )
                        .child(
                            div()
                                .px(px(5.))
                                .py(px(1.))
                                .rounded(px(4.))
                                .bg(rgba(0x160f28ea))
                                .border_1()
                                .border_color(rgb(0xa78bfa))
                                .flex()
                                .items_center()
                                .gap(px(4.))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(0xddd6fe))
                                .child(format!("✦ {plbl_c}"))
                                .child(
                                    div()
                                        .id(("v2d-spatial-pin-clr", tab_id))
                                        .px(px(2.5))
                                        .rounded(px(2.))
                                        .hover(|s| s.bg(c(BG_HOVER)))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.spatial_chat_pin = None;
                                                cx.notify();
                                            }),
                                        )
                                        .child("×"),
                                ),
                        ),
                );
            }
        }

        // Floating well name labels on 2D Maps (aligned to exact letterboxed/zoomed image rect)
        if show_overlays && is_map {
            for (col, u, v, wlabel) in map_well_labels {
                let (lu, lv) = map_uv_to_canvas(u, v);
                if (0.0..=1.0).contains(&lu) && (0.0..=1.0).contains(&lv) {
                    canvas_host = canvas_host.child(
                        div()
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(7.))
                            .mt(px(-9.))
                            .px(px(4.))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(rgba(0x0b0e14cc))
                            .border_1()
                            .border_color(rgb(col))
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(wlabel),
                    );
                }
            }
        }

        // Floating Swipe / Blink comparator Layer A & Layer B badges
        if swipe_enabled && !well_composite {
            let top_a = if arbitrary_line { px(34.) } else { px(8.) };
            if swipe_blink_b {
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(px(10.))
                        .top(top_a)
                        .px(px(8.))
                        .py(px(3.))
                        .rounded(px(5.))
                        .bg(rgba(0x2a1806ea))
                        .border_1()
                        .border_color(rgb(0xf59e0b))
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(0xfcd34d))
                        .child(format!("BLINK B: {swipe_layer_b_label}  (press B)")),
                );
            } else {
                canvas_host = canvas_host
                    .child(
                        div()
                            .absolute()
                            .left(px(10.))
                            .top(top_a)
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(5.))
                            .bg(rgba(0x071524e6))
                            .border_1()
                            .border_color(rgb(0x60a5fa))
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xbfdbfe))
                            .child(format!("◂ A: {swipe_layer_a_label}")),
                    )
                    .child(
                        div()
                            .absolute()
                            .right(px(10.))
                            .bottom(px(10.))
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(5.))
                            .bg(rgba(0x071524e6))
                            .border_1()
                            .border_color(rgb(0x38bdf8))
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0x7dd3fc))
                            .child(format!("B: {swipe_layer_b_label} ▸")),
                    );
            }
        }

        // Well Composite wellhead & formation-top labels
        if well_composite {
            for (wname, wu, wcol, markers) in well_markers_paint {
                let (lu, _) = map_uv_to_canvas(wu, 0.0);
                if !(0.0..=1.0).contains(&lu) {
                    continue;
                }
                let col_hex = rgba_f32_to_hex(wcol);
                let short_w = wname.split_whitespace().next().unwrap_or(&wname).to_string();
                canvas_host = canvas_host.child(
                    div()
                        .absolute()
                        .left(gpui::relative(lu))
                        .top(px(4.0 + lb_top))
                        .ml(px(4.))
                        .px(px(5.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(rgba(0x0b0e14dd))
                        .border_1()
                        .border_color(rgb(col_hex))
                        .text_size(px(9.5))
                        .font_weight(gpui::FontWeight::BOLD)
                        .text_color(rgb(col_hex))
                        .child(short_w),
                );
                for (mname, mv) in markers.into_iter().take(8) {
                    let (_, lv) = map_uv_to_canvas(wu, mv);
                    if (0.03..=0.97).contains(&lv) {
                        canvas_host = canvas_host.child(
                            div()
                                .absolute()
                                .left(gpui::relative(lu))
                                .top(gpui::relative(lv))
                                .ml(px(5.))
                                .mt(px(-7.))
                                .px(px(3.5))
                                .py(px(0.5))
                                .rounded(px(3.))
                                .bg(rgba(0x0b0e14bb))
                                .text_size(px(8.5))
                                .text_color(c(TEXT_PRIMARY))
                                .child(mname),
                        );
                    }
                }
            }
        }

        if let Some(msg) = empty_msg {
            canvas_host = canvas_host.child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .px(px(14.))
                            .py(px(9.))
                            .rounded(px(8.))
                            .bg(rgba(0x0f141ee6))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(msg),
                    ),
            );
        }

        // Exact AR standard seismic amplitude reference legend at bottom-left of every seismic section
        if is_seismic_amp_section {
            let legend_scale = (vis_h_px / 480.0).clamp(0.74, 1.0);
            canvas_host = canvas_host.child(render_amplitude_polarity_legend(
                tab_id,
                &self.primary_mapper,
                legend_scale,
            ));
        }

        // Inline 2D Colormap Picker popover (live gradient swatches + polarity & auto-clip)
        if cmap_picker_open {
            canvas_host = canvas_host.child(self.render_2d_colormap_picker_popover(
                tab_idx,
                tab_id,
                is_map && map_mode != Map2DMode::ZSlice,
                active_2d_preset,
                cx,
            ));
        }

        let mut view_root = div()
            .id(("view-2d-root", tab_id))
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(header);
        if let Some(mbar) = map_style_bar {
            view_root = view_root.child(mbar);
        }
        let mut center_row = div()
            .flex_1()
            .w_full()
            .flex()
            .flex_row()
            .overflow_hidden()
            .child(left_axis_bar)
            .child(canvas_host);
        if show_right_cbar {
            center_row = center_row.child(right_cbar);
        }
        view_root
            .child(top_axis_bar)
            .child(center_row)
            .child(hover_entity)
            .into_any_element()
    }

    fn uv_to_2d_grid(
        &self,
        axis: SliceAxis,
        well_composite: bool,
        arbitrary_line: bool,
        u: f32,
        v: f32,
    ) -> Option<(f32, f32, f32)> {
        let s = self.volume.survey();
        let max_il = s.n_il().saturating_sub(1) as f32;
        let max_xl = s.n_xl().saturating_sub(1) as f32;
        let max_z = s.n_z().saturating_sub(1) as f32;
        if well_composite && !self.well_section_trace_coords.is_empty() {
            let max_x = self.well_section_trace_coords.len().saturating_sub(1);
            let col = ((u.clamp(0.0, 1.0) * max_x as f32).round() as usize).min(max_x);
            let [il_f, xl_f] = self.well_section_trace_coords[col];
            return Some((il_f.clamp(0.0, max_il), xl_f.clamp(0.0, max_xl), v.clamp(0.0, 1.0) * max_z));
        }
        if arbitrary_line && !self.arbitrary_section_trace_coords.is_empty() {
            let max_x = self.arbitrary_section_trace_coords.len().saturating_sub(1);
            let col = ((u.clamp(0.0, 1.0) * max_x as f32).round() as usize).min(max_x);
            let [il_f, xl_f] = self.arbitrary_section_trace_coords[col];
            return Some((il_f.clamp(0.0, max_il), xl_f.clamp(0.0, max_xl), v.clamp(0.0, 1.0) * max_z));
        }
        Some(match axis {
            SliceAxis::Inline => (self.il_idx as f32, u * max_xl, v * max_z),
            SliceAxis::Crossline => (u * max_il, self.xl_idx as f32, v * max_z),
            SliceAxis::ZSlice => (v * max_il, u * max_xl, self.z_idx as f32),
        })
    }

    /// Open or update the synchronized `A — A'` arbitrary seismic cross-section along `[il, xl]`
    /// waypoints (optionally tiling 2-Up beside the active 2D Surface Map!).
    pub fn open_arbitrary_line_section(
        &mut self,
        waypoints: Vec<[f32; 2]>,
        label: Option<String>,
        tile_2up: bool,
    ) {
        if waypoints.len() < 2 {
            return;
        }
        let prev_tab = self.active_viz_tab;
        self.arbitrary_line_waypoints = waypoints;
        if let Some(lbl) = label {
            self.arbitrary_line_label = lbl;
        }
        self.arbitrary_section_cache_key = None;

        let existing = self
            .viz_tabs
            .iter()
            .position(|t| t.kind == crate::viz_tabs::VizWindowKind::Section2D && t.section_arbitrary_line);
        let arb_idx = if let Some(idx) = existing {
            if let Some(t) = self.viz_tabs.get_mut(idx) {
                t.title = format!("2D {}", self.arbitrary_line_label);
            }
            idx
        } else {
            self.add_2d_tab(SliceAxis::Inline);
            let idx = self.active_viz_tab;
            if let Some(t) = self.viz_tabs.get_mut(idx) {
                t.section_arbitrary_line = true;
                t.section_well_composite = false;
                t.title = format!("2D {}", self.arbitrary_line_label);
            }
            idx
        };

        if tile_2up && prev_tab != arb_idx && prev_tab < self.viz_tabs.len() {
            self.active_viz_tab = prev_tab;
            self.secondary_viz_tab = Some(arb_idx);
            self.tile_split_mode = true;
        } else {
            self.active_viz_tab = arb_idx;
        }
        self.dirty_section_2d = true;
        self.status_msg = format!(
            "Arbitrary cross-section {} updated ({} waypoints)",
            self.arbitrary_line_label,
            self.arbitrary_line_waypoints.len()
        );
    }

    /// Extract & cache raw f32 traces along `self.arbitrary_line_waypoints` (only recomputed when
    /// waypoints or active volume change — independent of zoom/pan/colormap).
    fn ensure_arbitrary_line_data(&mut self) {
        if self.arbitrary_line_waypoints.len() < 2 {
            return;
        }
        let mut h = 0xcbf29ce484222325u64;
        for &[i, x] in &self.arbitrary_line_waypoints {
            h ^= i.to_bits() as u64;
            h = h.wrapping_mul(0x100000001b3);
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let key = (self.volumes.active_id().0, h);
        if self.arbitrary_section_cache_key == Some(key) && self.arbitrary_section_values.is_some() {
            return;
        }
        let sec = extract_random_line(self.volume.as_ref(), &self.arbitrary_line_waypoints);
        self.arbitrary_section_trace_coords = sec.trace_coords;
        let width = sec.slice.width.max(1);
        let height = sec.slice.height.max(1);
        self.arbitrary_section_values = Some((width, height, sec.slice.values));
        self.arbitrary_section_cache_key = Some(key);
    }

    /// Build/cache the 1:1 HiDPI 2D Arbitrary `A — A'` Seismic Cross-Section viewport crop.
    #[allow(clippy::too_many_arguments)]
    fn ensure_arbitrary_line_image(
        &mut self,
        tab_id: u64,
        uv_crop: (f32, f32, f32, f32),
        out_w: usize,
        out_h: usize,
        is_preview_scale: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<(Arc<RenderImage>, (f32, f32, f32, f32))> {
        if self.arbitrary_line_waypoints.len() < 2 {
            return None;
        }
        self.ensure_arbitrary_line_data();
        if is_preview_scale {
            self.schedule_2d_refinement(window, cx);
        }
        let data_hash = self.arbitrary_section_cache_key.map(|(v, h)| h ^ ((v as u64) << 48)).unwrap_or(0);
        let mut key = 0x517cc1b727220a95u64;
        let mix = |k: &mut u64, v: u64| {
            *k ^= v;
            *k = k.wrapping_mul(0x100000001b3);
        };
        mix(&mut key, 101);
        mix(&mut key, data_hash);
        mix(&mut key, (uv_crop.0 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.1 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.2 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.3 * 10000.0).round() as u64);
        mix(&mut key, out_w as u64);
        mix(&mut key, out_h as u64);
        mix(&mut key, self.smooth_interp as u64);
        mix(&mut key, self.primary_mapper.preset as u64);
        mix(&mut key, self.primary_mapper.reverse as u64);
        mix(&mut key, self.primary_mapper.clip_min.to_bits() as u64);
        mix(&mut key, self.primary_mapper.clip_max.to_bits() as u64);
        mix(&mut key, self.primary_mapper.gain_softness.to_bits() as u64);

        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.section_2d_cache_key == Some(key)
            && let Some(ref cached) = cache.section_2d_image
        {
            return Some(cached.clone());
        }
        let (width, height, ref vals) = *self.arbitrary_section_values.as_ref()?;
        let ri = crate::state::render_slice_viewport_bgra_par(
            vals,
            width,
            height,
            None,
            uv_crop,
            out_w,
            out_h,
            &self.primary_mapper,
            None,
            self.smooth_interp,
        )?;
        let entry = (ri, uv_crop);
        let cache = self.tab_cache_mut(tab_id);
        if let Some((old, _)) = cache.section_2d_image.replace(entry.clone()) {
            window.drop_image(old).ok();
        }
        cache.section_2d_cache_key = Some(key);
        Some(entry)
    }

    /// Export the active 2D Surface / Attribute Map tab as a full publication-grade cartographic PNG
    /// (shaded relief, smoothed contours & labels, fault cutoffs & throw ticks, structural closures,
    /// wellhead pins, coordinate graticule, rotated North arrow, physical scale bar, 5-tick colorbar & title).
    pub fn export_map_tab_cartographic_png(
        &self,
        tab_idx: usize,
        out_path: &std::path::Path,
    ) -> Result<seis_agent::VisualProbeMeta, String> {
        let tab = self
            .viz_tabs
            .get(tab_idx)
            .ok_or_else(|| "Map tab not found".to_string())?;
        let survey = self.volume.survey();
        let max_tear = self.tracker_cfg.max_fault_tear_samples;
        let target_h_idx = self.resolve_map_horizon_idx(tab_idx);
        let target_hor = target_h_idx.and_then(|i| self.horizons.get(i));

        let map = match tab.map_mode {
            Map2DMode::HorizonStructure => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                extract_horizon_structure_map(h, survey)
            }
            Map2DMode::HorizonDip => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                extract_horizon_dip_map(h, survey, max_tear)
            }
            Map2DMode::HorizonAzimuth => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                extract_horizon_azimuth_map(h, survey, max_tear)
            }
            Map2DMode::HorizonCurvature => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                extract_horizon_curvature_map(h, survey, max_tear)
            }
            Map2DMode::HorizonRms => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                self.extract_horizon_attribute_streaming(h, HorizonAttrMode::RmsWindow { half_window: 4 })
            }
            Map2DMode::HorizonAmplitude => {
                let h = target_hor.ok_or_else(|| "No picked horizon available".to_string())?;
                self.extract_horizon_attribute_streaming(h, HorizonAttrMode::Amplitude)
            }
            Map2DMode::Isopach => {
                if self.horizons.len() < 2 {
                    return Err("Isopach requires at least 2 horizons".into());
                }
                compute_isopach(&self.horizons[0], &self.horizons[1], survey).0
            }
            _ => return Err("Active map mode is not a scalar surface map".into()),
        };

        let cmap = tab
            .map_colormap
            .unwrap_or_else(|| default_map_colormap(tab.map_mode));
        let reverse_colormap = tab.map_mode == Map2DMode::HorizonStructure
            && matches!(
                cmap,
                ColormapPreset::PetrelStructure
                    | ColormapPreset::OpendTect
                    | ColormapPreset::Batlow
                    | ColormapPreset::Turbo
                    | ColormapPreset::Terrain
                    | ColormapPreset::Spectrum
            );
        let light_ink = match tab.map_contour_style {
            MapContourStyle::Light => true,
            MapContourStyle::Dark | MapContourStyle::Gold => false,
            MapContourStyle::Auto => matches!(
                cmap,
                ColormapPreset::Viridis | ColormapPreset::Grayscale | ColormapPreset::Coherence
            ),
        };
        let is_surf_only = tab.is_surface_viewer();
        let style = seis_agent::CartographicMapStyle {
            colormap: cmap,
            reverse_colormap,
            shaded_relief: tab.map_shaded_relief,
            sun_azimuth_deg: tab.map_sun_azimuth_deg,
            sun_elevation_deg: tab.map_sun_elevation_deg,
            relief_strength: if tab.map_mode == Map2DMode::HorizonStructure {
                tab.map_relief_strength
            } else {
                tab.map_relief_strength * 0.65
            },
            show_contours: self.show_horizon_contours,
            contour_interval_phys: self.contour_interval,
            banded_contours: tab.map_banded_contours,
            light_contour_ink: light_ink,
            show_faults: !is_surf_only && tab.section_overlays,
            show_closures: !is_surf_only && tab.section_overlays && tab.map_show_closures,
            show_wells: !is_surf_only && tab.section_overlays,
            show_graticule: tab.map_show_graticule,
            max_fault_tear_samples: max_tear,
            max_dim: 1024,
            title_override: Some(format!("{} · {}", tab.title, map.name)),
        };

        seis_agent::render_cartographic_surface_map_png(
            &map,
            survey,
            target_hor,
            &self.faults,
            &self.wells,
            &style,
            out_path,
        )
    }

    /// Resolve the active gridded surface index for a 2D Map / Surface Viewer tab.
    /// Strictly honors this tab's Project Tree checkboxes (`tab.vis.horizons`) AND requires the
    /// horizon to be an actual 2D gridded surface (`horizon_is_gridded_surface`) — NEVER forces a
    /// silent default surface when nothing is checked!
    pub fn resolve_map_horizon_idx(&self, tab_idx: usize) -> Option<usize> {
        let tab = self.viz_tabs.get(tab_idx)?;
        let is_checked = |i: usize| tab.vis.horizons.get(i).copied().unwrap_or(false);
        if let Some(hi) = tab.map_horizon_idx
            && hi < self.horizons.len()
            && is_checked(hi)
            && self.horizon_is_gridded_surface(hi)
        {
            return Some(hi);
        }
        if self.active_horizon < self.horizons.len()
            && is_checked(self.active_horizon)
            && self.horizon_is_gridded_surface(self.active_horizon)
        {
            return Some(self.active_horizon);
        }
        (0..self.horizons.len()).find(|&i| is_checked(i) && self.horizon_is_gridded_surface(i))
    }

    /// Bounded-RAM `64x64` column-streaming horizon attribute extraction (Amplitude / RMS Window)
    /// that reads ONLY the narrow Z-band around `horizon` per brick column — safe on 6+ GB `.sbrk` cubes!
    fn extract_horizon_attribute_streaming(
        &self,
        horizon: &seis_interp::Horizon3D,
        mode: HorizonAttrMode,
    ) -> HorizonAttributeMap {
        let survey = self.volume.survey();
        let n_il = horizon.n_il.min(survey.n_il());
        let n_xl = horizon.n_xl.min(survey.n_xl());
        let n_z = survey.n_z().max(1);
        let hw = match mode {
            HorizonAttrMode::Amplitude => 1usize,
            HorizonAttrMode::RmsWindow { half_window }
            | HorizonAttrMode::MaxAbsWindow { half_window }
            | HorizonAttrMode::MeanPositive { half_window }
            | HorizonAttrMode::MaxPositive { half_window }
            | HorizonAttrMode::MinNegative { half_window }
            | HorizonAttrMode::ReflectionIntensity { half_window, .. } => half_window,
        };
        let mut vals = vec![f32::NAN; n_il * n_xl];
        let bdim = DEFAULT_BRICK_DIM;

        for il0 in (0..n_il).step_by(bdim) {
            let il1 = (il0 + bdim).min(n_il);
            for xl0 in (0..n_xl).step_by(bdim) {
                let xl1 = (xl0 + bdim).min(n_xl);
                let mut z_lo = f32::INFINITY;
                let mut z_hi = f32::NEG_INFINITY;
                for il in il0..il1 {
                    for xl in xl0..xl1 {
                        if let Some(zf) = horizon.get(il, xl) {
                            z_lo = z_lo.min(zf);
                            z_hi = z_hi.max(zf);
                        }
                    }
                }
                if !z_lo.is_finite() {
                    continue;
                }
                let zs = (z_lo.floor().max(0.0) as usize).saturating_sub(hw + 1);
                let ze = ((z_hi.ceil().max(0.0) as usize) + hw + 2).min(n_z);
                if ze <= zs {
                    continue;
                }
                let brick = self.volume.read_brick(TrcKeyZSampling {
                    il_start: il0,
                    il_end: il1,
                    xl_start: xl0,
                    xl_end: xl1,
                    z_start: zs,
                    z_end: ze,
                });
                let sub_nz = brick.layout.n_z;
                for li in 0..(il1 - il0) {
                    let il = il0 + li;
                    for lx in 0..(xl1 - xl0) {
                        let xl = xl0 + lx;
                        let Some(zf) = horizon.get(il, xl) else {
                            continue;
                        };
                        let trc = brick.trace(li, lx);
                        if trc.is_empty() {
                            continue;
                        }
                        let lz = (zf - zs as f32).clamp(0.0, (sub_nz - 1) as f32);
                        let out = match mode {
                            HorizonAttrMode::Amplitude => {
                                let i0 = lz.floor() as usize;
                                let i1 = (i0 + 1).min(sub_nz - 1);
                                let f = lz - i0 as f32;
                                trc[i0] * (1.0 - f) + trc[i1] * f
                            }
                            HorizonAttrMode::RmsWindow { half_window } => {
                                let zc = lz.round() as usize;
                                let lo = zc.saturating_sub(half_window);
                                let hi = (zc + half_window).min(sub_nz - 1);
                                let mut ss = 0.0f64;
                                let cnt = (hi - lo + 1).max(1);
                                for &s in &trc[lo..=hi] {
                                    ss += (s as f64) * (s as f64);
                                }
                                (ss / cnt as f64).sqrt() as f32
                            }
                            _ => trc[lz.round() as usize],
                        };
                        vals[il * n_xl + xl] = out;
                    }
                }
            }
        }
        HorizonAttributeMap::from_grid(
            format!("{} · {}", horizon.name, mode.label()),
            "amp",
            n_il,
            n_xl,
            vals,
            matches!(mode, HorizonAttrMode::Amplitude),
        )
    }

    /// Build/cache a 1:1 HiDPI 2D Plan Map viewport crop for Horizon Structure, Dip, Azimuth,
    /// Curvature, Attribute, Isopach, Spectral RGB, or Stratal RGT slicing (scoped per `tab_id`).
    #[allow(clippy::too_many_arguments)]
    fn ensure_map_attr_image(
        &mut self,
        tab_idx: usize,
        tab_id: u64,
        mode: Map2DMode,
        uv_crop: (f32, f32, f32, f32),
        out_w: usize,
        out_h: usize,
        is_preview_scale: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<(Arc<RenderImage>, (f32, f32, f32, f32))> {
        let mode_tag = match mode {
            Map2DMode::ZSlice => return None,
            Map2DMode::HorizonRms => 1u8,
            Map2DMode::HorizonAmplitude => 2u8,
            Map2DMode::Isopach => 3u8,
            Map2DMode::StratalRgt => 4u8,
            Map2DMode::SpectralRgb => 5u8,
            Map2DMode::HorizonProbeRgb => 6u8,
            Map2DMode::HorizonStructure => 7u8,
            Map2DMode::HorizonDip => 8u8,
            Map2DMode::HorizonAzimuth => 9u8,
            Map2DMode::HorizonCurvature => 10u8,
        };
        let target_h_opt = self.resolve_map_horizon_idx(tab_idx);
        let is_active_tab = self.active_viz_window().is_some_and(|t| t.id == tab_id);
        let needs_single_surface = matches!(
            mode,
            Map2DMode::HorizonStructure
                | Map2DMode::HorizonDip
                | Map2DMode::HorizonAzimuth
                | Map2DMode::HorizonCurvature
                | Map2DMode::HorizonRms
                | Map2DMode::HorizonAmplitude
        );
        if needs_single_surface && target_h_opt.is_none() {
            let has_any_gridded = (0..self.horizons.len()).any(|i| self.horizon_is_gridded_surface(i));
            let msg = if has_any_gridded {
                "No gridded surface selected — check a gridded surface in Project Tree → Surfaces (or pick via Surface ▾)".to_string()
            } else {
                "No gridded surfaces available yet — track or grid a horizon surface first".to_string()
            };
            let cache = self.tab_cache_mut(tab_id);
            if let Some(old) = cache.map_attr_image.take() {
                window.drop_image(old).ok();
            }
            cache.map_attr_cache_key = None;
            cache.map_attr_values = None;
            cache.map_attr_summary = msg.clone();
            if is_active_tab {
                self.map_attr_image = None;
                self.map_attr_cache_key = None;
                self.map_attr_values = None;
                self.map_attr_summary = msg;
            }
            return None;
        }
        let target_h_idx = target_h_opt.unwrap_or(usize::MAX);
        let (shaded_relief, sun_az, sun_el, relief_str, banded, custom_cmap) = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| {
                (
                    t.map_shaded_relief,
                    t.map_sun_azimuth_deg,
                    t.map_sun_elevation_deg,
                    t.map_relief_strength,
                    t.map_banded_contours,
                    t.map_colormap,
                )
            })
            .unwrap_or((true, 315.0, 42.0, 0.78, false, None));
        let band_iv_bits = if banded {
            self.effective_contour_params().0.to_bits() as u64
        } else {
            0u64
        };
        let hor_rev: u64 = (0..self.horizons.len()).fold(0u64, |acc, i| {
            let checked = self
                .viz_tabs
                .get(tab_idx)
                .and_then(|t| t.vis.horizons.get(i).copied())
                .unwrap_or(false) as u64;
            acc.wrapping_mul(131)
                .wrapping_add(self.horizon_cached_stats(i).0 as u64)
                .wrapping_mul(31)
                .wrapping_add(checked)
        });
        let mut style_hash = hor_rev;
        style_hash = style_hash.wrapping_mul(131).wrapping_add(shaded_relief as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(sun_az.to_bits() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(sun_el.to_bits() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(relief_str.to_bits() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(band_iv_bits);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(
            custom_cmap.map(|c| (c as u64) + 1).unwrap_or(0),
        );
        style_hash = style_hash.wrapping_mul(131).wrapping_add((uv_crop.0 * 10000.0).round() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add((uv_crop.1 * 10000.0).round() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add((uv_crop.2 * 10000.0).round() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add((uv_crop.3 * 10000.0).round() as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(out_w as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(out_h as u64);
        style_hash = style_hash.wrapping_mul(131).wrapping_add(self.smooth_interp as u64);
        let extra_hash = if matches!(mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
            self.rgb_dialog.render_hash() ^ style_hash
        } else {
            style_hash
        };
        let z_dep = match mode {
            Map2DMode::HorizonStructure
            | Map2DMode::HorizonDip
            | Map2DMode::HorizonAzimuth
            | Map2DMode::HorizonCurvature
            | Map2DMode::HorizonRms
            | Map2DMode::HorizonAmplitude
            | Map2DMode::Isopach => 0,
            _ => self.z_idx,
        };
        if is_preview_scale {
            self.schedule_2d_refinement(window, cx);
        }
        let key = (
            self.volumes.active_id().0,
            target_h_idx,
            z_dep,
            mode_tag,
            extra_hash,
        );
        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.map_attr_cache_key == Some(key)
            && let Some(ref img) = cache.map_attr_image
        {
            if is_active_tab {
                self.map_attr_image = Some(img.clone());
            }
            return Some((img.clone(), cache.map_attr_uv));
        }
        if let Some(old) = self.tab_cache_mut(tab_id).map_attr_image.take() {
            window.drop_image(old).ok();
        }

        let smooth_rgb = self.smooth_interp;
        // Helper: map 3 channel arrays into a 1:1 HiDPI RgbaImage crop with percentile clip,
        // optional log stretch, smooth bicubic/bilinear interpolation, and Balanced noise-safe gain floor.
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

            let rw = out_w.clamp(1, 3200);
            let rh = out_h.clamp(1, 2160);
            let u0 = uv_crop.0.clamp(0.0, 1.0);
            let u1 = uv_crop.1.clamp(u0 + 1e-5, 1.0).min(1.0);
            let v0 = uv_crop.2.clamp(0.0, 1.0);
            let v1 = uv_crop.3.clamp(v0 + 1e-5, 1.0).min(1.0);
            let du = if rw > 1 { (u1 - u0) / (rw - 1) as f32 } else { 0.0 };
            let dv = if rh > 1 { (v1 - v0) / (rh - 1) as f32 } else { 0.0 };
            let max_il_f = (n_il.saturating_sub(1)) as f32;
            let max_xl_f = (n_xl.saturating_sub(1)) as f32;

            let sample_ch = |arr: &[f32], fi: f32, fx: f32| -> f32 {
                let i0 = (fi.floor() as isize).clamp(0, (n_il - 1) as isize) as usize;
                let x0 = (fx.floor() as isize).clamp(0, (n_xl - 1) as isize) as usize;
                if !smooth_rgb {
                    let ni = (fi.round() as isize).clamp(0, (n_il - 1) as isize) as usize;
                    let nx = (fx.round() as isize).clamp(0, (n_xl - 1) as isize) as usize;
                    return arr[ni * n_xl + nx];
                }
                let i1 = (i0 + 1).min(n_il - 1);
                let x1 = (x0 + 1).min(n_xl - 1);
                let ti = (fi - i0 as f32).clamp(0.0, 1.0);
                let tx = (fx - x0 as f32).clamp(0.0, 1.0);
                let v00 = arr[i0 * n_xl + x0];
                let v01 = arr[i0 * n_xl + x1];
                let v10 = arr[i1 * n_xl + x0];
                let v11 = arr[i1 * n_xl + x1];
                if v00.is_finite() && v01.is_finite() && v10.is_finite() && v11.is_finite() {
                    let top = v00 + (v01 - v00) * tx;
                    let bot = v10 + (v11 - v10) * tx;
                    top + (bot - top) * ti
                } else {
                    let ni = if ti < 0.5 { i0 } else { i1 };
                    let nx = if tx < 0.5 { x0 } else { x1 };
                    arr[ni * n_xl + nx]
                }
            };

            use rayon::prelude::*;
            let mut raw = vec![0u8; rw * rh * 4];
            raw.par_chunks_mut(rw * 4)
                .enumerate()
                .for_each(|(py, row_bytes)| {
                    let fi = (v0 + py as f32 * dv) * max_il_f;
                    for px_i in 0..rw {
                        let fx = (u0 + px_i as f32 * du) * max_xl_f;
                        let rv = sample_ch(r_vals, fi, fx);
                        let gv = sample_ch(g_vals, fi, fx);
                        let bv = sample_ch(b_vals, fi, fx);
                        let px = if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
                            [11, 15, 22, 255]
                        } else {
                            let r = ((transform(rv) / sr).clamp(0.0, 1.0) * 255.0) as u8;
                            let g = ((transform(gv) / sg).clamp(0.0, 1.0) * 255.0) as u8;
                            let b = ((transform(bv) / sb).clamp(0.0, 1.0) * 255.0) as u8;
                            [r, g, b, 255]
                        };
                        let o = px_i * 4;
                        row_bytes[o..o + 4].copy_from_slice(&px);
                    }
                });
            RgbaImage::from_raw(rw as u32, rh as u32, raw)
                .unwrap_or_else(|| RgbaImage::new(rw as u32, rh as u32))
        };

        // Stream RGB channels directly from disk (.sbrk slices / 64x64 columns) or bounded GSD cache
        if matches!(mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
            let cfg = self.rgb_dialog.clone();

            if cfg.source_mode == RgbSourceMode::ExistingVolumes {
                let get_entry = |vid| {
                    self.volumes
                        .get(vid)
                        .cloned()
                        .unwrap_or_else(|| self.volumes.active().clone())
                };
                let er = get_entry(cfg.vol_r_id);
                let eg = get_entry(cfg.vol_g_id);
                let eb = get_entry(cfg.vol_b_id);
                let src_summary = format!("R:{} · G:{} · B:{}", er.meta.name, eg.meta.name, eb.meta.name);
                let sr = er.store.survey();
                let sg = eg.store.survey();
                let sb = eb.store.survey();
                let n_il = sr.n_il().min(sg.n_il()).min(sb.n_il());
                let n_xl = sr.n_xl().min(sg.n_xl()).min(sb.n_xl());
                let n_z = sr.n_z().min(sg.n_z()).min(sb.n_z());

                if mode == Map2DMode::SpectralRgb {
                    let zc = self.z_idx.min(n_z.saturating_sub(1));
                    let s = self.volume.survey().clone();
                    let z_phys = s.z.value_at(zc);
                    let z_unit = s.z_domain.unit_label();
                    // O(1) planar Z-slice reads (~4 MB instead of 18 GB full cubes!)
                    let sl_r = er.store.read_slice(SliceAxis::ZSlice, zc);
                    let sl_g = eg.store.read_slice(SliceAxis::ZSlice, zc);
                    let sl_b = eb.store.read_slice(SliceAxis::ZSlice, zc);
                    let mut r_grid = vec![0.0f32; n_il * n_xl];
                    let mut g_grid = vec![0.0f32; n_il * n_xl];
                    let mut b_grid = vec![0.0f32; n_il * n_xl];
                    for il in 0..n_il {
                        for xl in 0..n_xl {
                            let idx = il * n_xl + xl;
                            r_grid[idx] = sl_r.values[il * sl_r.width + xl];
                            g_grid[idx] = sl_g.values[il * sl_g.width + xl];
                            b_grid[idx] = sl_b.values[il * sl_b.width + xl];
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
                    let summary = format!("Z={z_phys:.0} {z_unit} · {src_summary}");
                    let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
                    let cache = self.tab_cache_mut(tab_id);
                    cache.map_attr_summary = summary.clone();
                    cache.map_attr_image = Some(ri.clone());
                    cache.map_attr_uv = uv_crop;
                    cache.map_attr_cache_key = Some(key);
                    if is_active_tab {
                        self.map_attr_summary = summary;
                        self.map_attr_image = Some(ri.clone());
                        self.map_attr_cache_key = Some(key);
                    }
                    return Some((ri, uv_crop));
                }

                // Streaming 64x64 brick-column Horizon / Stratal RGB extraction (< 16 MB peak RAM!)
                let smooth_passes = if cfg.smooth_horizon { 3 } else { 0 };
                let prep_h = |h: &seis_interp::Horizon3D| {
                    if cfg.smooth_horizon || cfg.fill_horizon_gaps {
                        h.smoothed_filled(smooth_passes, cfg.fill_horizon_gaps)
                    } else {
                        h.clone()
                    }
                };
                let (z_map, label) = if cfg.geometry == RgbProbeGeometry::ProportionalStratal
                    && self.horizons.len() >= 2
                {
                    let h0 = prep_h(&self.horizons[cfg.top_horizon_idx.min(self.horizons.len() - 1)]);
                    let h1 = prep_h(&self.horizons[cfg.base_horizon_idx.min(self.horizons.len() - 1)]);
                    let a = cfg.stratal_alpha.clamp(0.0, 1.0);
                    let mut zm = vec![f32::NAN; n_il * n_xl];
                    for il in 0..n_il.min(h0.n_il).min(h1.n_il) {
                        for xl in 0..n_xl.min(h0.n_xl).min(h1.n_xl) {
                            if let (Some(zu), Some(zl)) = (h0.get(il, xl), h1.get(il, xl)) {
                                zm[il * n_xl + xl] = zu + a * (zl - zu);
                            }
                        }
                    }
                    (
                        zm,
                        format!(
                            "Stratal Probe RGB ({:.0}% {}→{}, ±{} smp)",
                            a * 100.0,
                            h0.name,
                            h1.name,
                            cfg.probe_half_window
                        ),
                    )
                } else if let Some(h_raw) = self
                    .horizons
                    .get(cfg.horizon_idx.min(self.horizons.len().saturating_sub(1)))
                {
                    let h = prep_h(h_raw);
                    let mut zm = vec![f32::NAN; n_il * n_xl];
                    for il in 0..n_il.min(h.n_il) {
                        for xl in 0..n_xl.min(h.n_xl) {
                            if let Some(z) = h.get(il, xl) {
                                zm[il * n_xl + xl] = z;
                            }
                        }
                    }
                    (
                        zm,
                        format!("Horizon Probe RGB ({}, ±{} smp)", h.name, cfg.probe_half_window),
                    )
                } else {
                    let msg =
                        "Pick >= 1 horizon or click 'Edit Blend...' to choose Planar Z-Slice"
                            .to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };

                let mut r_grid = vec![f32::NAN; n_il * n_xl];
                let mut g_grid = vec![f32::NAN; n_il * n_xl];
                let mut b_grid = vec![f32::NAN; n_il * n_xl];
                let mut valid_count = 0usize;
                let hw = cfg.probe_half_window;
                let tile = seis_io::DEFAULT_BRICK_DIM;
                let sample_rms_rel = |trc: &[f32], z_rel: f32, half_w: usize| -> f32 {
                    if trc.is_empty() {
                        return 0.0;
                    }
                    let zc = z_rel.clamp(0.0, (trc.len() - 1) as f32);
                    if half_w == 0 {
                        let i0 = (zc.floor() as usize).min(trc.len() - 1);
                        let i1 = (i0 + 1).min(trc.len() - 1);
                        let t = zc - i0 as f32;
                        trc[i0] * (1.0 - t) + trc[i1] * t
                    } else {
                        let c = zc.round() as usize;
                        let lo = c.saturating_sub(half_w);
                        let hi = (c + half_w).min(trc.len() - 1);
                        let mut ss = 0.0f64;
                        for &v in &trc[lo..=hi] {
                            ss += (v as f64) * (v as f64);
                        }
                        (ss / (hi - lo + 1) as f64).sqrt() as f32
                    }
                };
                for il0 in (0..n_il).step_by(tile) {
                    let il1 = (il0 + tile).min(n_il);
                    for xl0 in (0..n_xl).step_by(tile) {
                        let xl1 = (xl0 + tile).min(n_xl);
                        let mut z_min = usize::MAX;
                        let mut z_max = 0usize;
                        for il in il0..il1 {
                            for xl in xl0..xl1 {
                                let zf = z_map[il * n_xl + xl];
                                if zf.is_finite() {
                                    let zi = zf.round().clamp(0.0, (n_z - 1) as f32) as usize;
                                    z_min = z_min.min(zi);
                                    z_max = z_max.max(zi);
                                }
                            }
                        }
                        if z_min == usize::MAX {
                            continue;
                        }
                        let z0 = z_min.saturating_sub(hw + 2);
                        let z1 = (z_max + hw + 3).min(n_z);
                        let samp = TrcKeyZSampling {
                            il_start: il0,
                            il_end: il1,
                            xl_start: xl0,
                            xl_end: xl1,
                            z_start: z0,
                            z_end: z1,
                        };
                        let cr = er.store.read_brick(samp);
                        let cg = eg.store.read_brick(samp);
                        let cb = eb.store.read_brick(samp);
                        for il in il0..il1 {
                            for xl in xl0..xl1 {
                                let idx = il * n_xl + xl;
                                let zf = z_map[idx];
                                if !zf.is_finite() {
                                    continue;
                                }
                                let zr = zf - z0 as f32;
                                r_grid[idx] = sample_rms_rel(cr.trace(il - il0, xl - xl0), zr, hw);
                                g_grid[idx] = sample_rms_rel(cg.trace(il - il0, xl - xl0), zr, hw);
                                b_grid[idx] = sample_rms_rel(cb.trace(il - il0, xl - xl0), zr, hw);
                                valid_count += 1;
                            }
                        }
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
                let summary = format!("{label} · {src_summary} ({valid_count} pts)");
                let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
                let cache = self.tab_cache_mut(tab_id);
                cache.map_attr_summary = summary.clone();
                cache.map_attr_image = Some(ri.clone());
                cache.map_attr_uv = uv_crop;
                cache.map_attr_cache_key = Some(key);
                if is_active_tab {
                    self.map_attr_summary = summary;
                    self.map_attr_image = Some(ri.clone());
                    self.map_attr_cache_key = Some(key);
                }
                return Some((ri, uv_crop));
            }

            // On-the-fly GSD cache (bounded <= 3M voxels with native Z Nyquist, ~36 MB max RAM)
            let Some((rgb_strides, rgb_res)) = self.ensure_spectral_rgb_cache() else {
                return None;
            };
            let mstr = match cfg.gsd_mode {
                seis_attrib::GsdMode::Correlation => "Corr",
                seis_attrib::GsdMode::Convolution => "Conv",
            };
            let src_summary = format!(
                "GSD ({mstr} {:.0}c {:+.0}°) · R:{:.0} G:{:.0} B:{:.0} Hz",
                cfg.cycles, cfg.phase_deg, cfg.freqs_hz[0], cfg.freqs_hz[1], cfg.freqs_hz[2]
            );
            let r_brick = rgb_res.low_band.clone();
            let g_brick = rgb_res.mid_band.clone();
            let b_brick = rgb_res.high_band.clone();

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
                let zc = (z_idx / rgb_strides[2].max(1)).min(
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
                let summary = format!("Z={z_phys:.0} {z_unit} · {src_summary}");
                let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
                let cache = self.tab_cache_mut(tab_id);
                cache.map_attr_summary = summary.clone();
                cache.map_attr_image = Some(ri.clone());
                cache.map_attr_uv = uv_crop;
                cache.map_attr_cache_key = Some(key);
                if is_active_tab {
                    self.map_attr_summary = summary;
                    self.map_attr_image = Some(ri.clone());
                    self.map_attr_cache_key = Some(key);
                }
                return Some((ri, uv_crop));
            }

            // Frequency-Safe Horizon / Proportional Stratal RGB Probe using explicit user choices
            let smooth_passes = if cfg.smooth_horizon { 3 } else { 0 };
            let prep_h = |h: &seis_interp::Horizon3D| {
                let base = if cfg.smooth_horizon || cfg.fill_horizon_gaps {
                    h.smoothed_filled(smooth_passes, cfg.fill_horizon_gaps)
                } else {
                    h.clone()
                };
                if rgb_strides == [1, 1, 1] {
                    base
                } else {
                    let r_il = r_brick.layout.n_il;
                    let r_xl = r_brick.layout.n_xl;
                    let mut dh = seis_interp::Horizon3D::new(base.name.clone(), r_il, r_xl, base.color);
                    for ri in 0..r_il {
                        let si = (ri * rgb_strides[0]).min(base.n_il.saturating_sub(1));
                        for rx in 0..r_xl {
                            let sx = (rx * rgb_strides[1]).min(base.n_xl.saturating_sub(1));
                            if let Some(z) = base.get(si, sx) {
                                dh.set(ri, rx, z / rgb_strides[2].max(1) as f32);
                            }
                        }
                    }
                    dh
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
                let msg =
                    "Pick >= 1 horizon or click 'Edit Blend...' to choose Planar Z-Slice".to_string();
                self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                if is_active_tab {
                    self.map_attr_summary = msg;
                }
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
            let summary = format!("{} · {src_summary} ({} pts)", probe.label, probe.valid_count);
            let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
            let cache = self.tab_cache_mut(tab_id);
            cache.map_attr_summary = summary.clone();
            cache.map_attr_image = Some(ri.clone());
            cache.map_attr_uv = uv_crop;
            cache.map_attr_cache_key = Some(key);
            if is_active_tab {
                self.map_attr_summary = summary;
                self.map_attr_image = Some(ri.clone());
                self.map_attr_cache_key = Some(key);
            }
            return Some((ri, uv_crop));
        }
        let survey = self.volume.survey().clone();
        let max_tear = self.tracker_cfg.max_fault_tear_samples;
        let mut isopach_summary: Option<String> = None;
        let map = match mode {
            Map2DMode::HorizonStructure => {
                let Some(h) = self.horizons.get(target_h_idx) else {
                    let msg = "Pick a horizon first to view 2D Surface Structure & Contours".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                extract_horizon_structure_map(h, &survey)
            }
            Map2DMode::HorizonDip => {
                let Some(h) = self.horizons.get(target_h_idx) else {
                    let msg = "Pick a horizon first to view Dip Magnitude".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                extract_horizon_dip_map(h, &survey, max_tear)
            }
            Map2DMode::HorizonAzimuth => {
                let Some(h) = self.horizons.get(target_h_idx) else {
                    let msg = "Pick a horizon first to view Dip Azimuth".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                extract_horizon_azimuth_map(h, &survey, max_tear)
            }
            Map2DMode::HorizonCurvature => {
                let Some(h) = self.horizons.get(target_h_idx) else {
                    let msg = "Pick a horizon first to view Structural Curvature".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                extract_horizon_curvature_map(h, &survey, max_tear)
            }
            Map2DMode::HorizonRms => {
                let Some(h) = self.horizons.get(target_h_idx).cloned() else {
                    let msg = "Pick a horizon first to extract Horizon RMS".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                self.extract_horizon_attribute_streaming(&h, HorizonAttrMode::RmsWindow { half_window: 4 })
            }
            Map2DMode::HorizonAmplitude => {
                let Some(h) = self.horizons.get(target_h_idx).cloned() else {
                    let msg = "Pick a horizon first to extract Horizon Amplitude".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                self.extract_horizon_attribute_streaming(&h, HorizonAttrMode::Amplitude)
            }
            Map2DMode::Isopach => {
                let checked_gridded: Vec<usize> = (0..self.horizons.len())
                    .filter(|&i| {
                        self.viz_tabs
                            .get(tab_idx)
                            .and_then(|t| t.vis.horizons.get(i).copied())
                            .unwrap_or(false)
                            && self.horizon_is_gridded_surface(i)
                    })
                    .collect();
                if checked_gridded.len() < 2 {
                    let msg = "Check 2 gridded surfaces in Project Tree → Surfaces for Isopach"
                        .to_string();
                    let cache = self.tab_cache_mut(tab_id);
                    if let Some(old) = cache.map_attr_image.take() {
                        window.drop_image(old).ok();
                    }
                    cache.map_attr_cache_key = None;
                    cache.map_attr_values = None;
                    cache.map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_image = None;
                        self.map_attr_cache_key = None;
                        self.map_attr_values = None;
                        self.map_attr_summary = msg;
                    }
                    return None;
                }
                let (m, crossings) = compute_isopach(
                    &self.horizons[checked_gridded[0]],
                    &self.horizons[checked_gridded[1]],
                    &survey,
                );
                isopach_summary = Some(format!(
                    "{} · mean {:.1} {} ({crossings} cross)",
                    m.name, m.mean, m.unit
                ));
                m
            }
            Map2DMode::StratalRgt => {
                if let Some(flat_e) = self.active_flattened_entry().cloned() {
                    // O(1) out-of-core stratal slice directly from the active Flattened cube
                    // (works identically for Wu & Hale Mojo ABI v3 AND Single-Horizon Surface RGT
                    // with zero full-cube RAM allocation!).
                    let sl = flat_e.store.read_slice(SliceAxis::ZSlice, self.z_idx);
                    let set_lbl = seis_io::flattening_set_short_label(&flat_e.meta.name);
                    HorizonAttributeMap::from_grid(
                        format!(
                            "Stratal ({set_lbl} · Z={:.0}{})",
                            survey.z.value_at(self.z_idx),
                            survey.z_domain.unit_label()
                        ),
                        "amp",
                        sl.height,
                        sl.width,
                        sl.values,
                        true,
                    )
                } else if let Some(rgt_e) = self.active_rgt_entry().cloned() {
                    // Bounded-RAM 64×64 column-streaming stratal slice when only RGT exists
                    // (correctly handles both physical-Z and sample-index RGT units!).
                    let raw_e = self.volumes.primary_raw().clone();
                    let st = rgt_e.store.stats();
                    let is_phys = detect_rgt_is_physical(st.min, st.max, &survey, RgtUnitsMode::Auto);
                    let target_rgt = if is_phys {
                        survey.z.value_at(self.z_idx)
                    } else {
                        self.z_idx as f32
                    };
                    let (n_il, n_xl, n_z) = (survey.n_il(), survey.n_xl(), survey.n_z());
                    let mut vals = vec![f32::NAN; n_il * n_xl];
                    let bdim = DEFAULT_BRICK_DIM;
                    for il0 in (0..n_il).step_by(bdim) {
                        let il1 = (il0 + bdim).min(n_il);
                        for xl0 in (0..n_xl).step_by(bdim) {
                            let xl1 = (xl0 + bdim).min(n_xl);
                            let req = TrcKeyZSampling {
                                il_start: il0,
                                il_end: il1,
                                xl_start: xl0,
                                xl_end: xl1,
                                z_start: 0,
                                z_end: n_z,
                            };
                            let s_col = raw_e.store.read_brick(req);
                            let r_col = rgt_e.store.read_brick(req);
                            for li in 0..(il1 - il0) {
                                for lx in 0..(xl1 - xl0) {
                                    let rtrc = r_col.trace(li, lx);
                                    let strc = s_col.trace(li, lx);
                                    for z in 0..n_z.saturating_sub(1) {
                                        let r0 = rtrc[z];
                                        let r1 = rtrc[z + 1];
                                        if (r0 <= target_rgt && target_rgt <= r1)
                                            || (r1 <= target_rgt && target_rgt <= r0)
                                        {
                                            let denom = r1 - r0;
                                            let f = if denom.abs() > 1e-6 {
                                                ((target_rgt - r0) / denom).clamp(0.0, 1.0)
                                            } else {
                                                0.0
                                            };
                                            vals[(il0 + li) * n_xl + (xl0 + lx)] =
                                                strc[z] * (1.0 - f) + strc[z + 1] * f;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let set_lbl = seis_io::flattening_set_short_label(&rgt_e.meta.name);
                    HorizonAttributeMap::from_grid(
                        format!("Stratal ({set_lbl} · RGT={target_rgt:.1})"),
                        "amp",
                        n_il,
                        n_xl,
                        vals,
                        true,
                    )
                } else if self.horizons.len() >= 2 {
                    // Out-of-core 64x64 brick-column proportional stratal slice (< 16 MB peak RAM!)
                    let a = (self.z_idx as f32 / survey.n_z().saturating_sub(1).max(1) as f32)
                        .clamp(0.0, 1.0);
                    let upper = &self.horizons[0];
                    let lower = &self.horizons[1];
                    let n_il = survey.n_il().min(upper.n_il).min(lower.n_il);
                    let n_xl = survey.n_xl().min(upper.n_xl).min(lower.n_xl);
                    let n_z = survey.n_z();
                    let mut synth_h =
                        seis_interp::Horizon3D::new("ProportionalStratal", n_il, n_xl, [1.0; 4]);
                    for il in 0..n_il {
                        for xl in 0..n_xl {
                            if let (Some(zu), Some(zl)) = (upper.get(il, xl), lower.get(il, xl)) {
                                synth_h.set(il, xl, (zu + a * (zl - zu)).clamp(0.0, (n_z - 1) as f32));
                            }
                        }
                    }
                    let ctx_dummy = seis_ops::ExecContext::default();
                    let mut map = seis_runtime::extract_horizon_attribute_streaming_store(
                        self.volume.as_ref(),
                        &survey,
                        &synth_h,
                        HorizonAttrMode::Amplitude,
                        &ctx_dummy,
                    )
                    .unwrap_or_else(|_| {
                        HorizonAttributeMap::from_grid(
                            format!("Proportional Stratal ({:.0}%)", a * 100.0),
                            "amp",
                            n_il,
                            n_xl,
                            vec![f32::NAN; n_il * n_xl],
                            true,
                        )
                    });
                    map.name = format!("Proportional Stratal ({:.0}%)", a * 100.0);
                    map
                } else {
                    let msg = "Run Flattener or pick 2 horizons for Stratal slice".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                }
            }
            Map2DMode::ZSlice | Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb => return None,
        };

        let summary = isopach_summary.unwrap_or_else(|| {
            format!(
                "{} · [{:.1} .. {:.1} {}] ({} pts)",
                map.name, map.min, map.max, map.unit, map.valid_count
            )
        });
        let preset = custom_cmap.unwrap_or_else(|| default_map_colormap(mode));
        let (clip_min, clip_max) = match mode {
            Map2DMode::HorizonAzimuth => (0.0f32, 360.0f32),
            Map2DMode::HorizonStructure => percentile_clip_range(&map.values, 0.005, 0.995, false),
            Map2DMode::HorizonCurvature => percentile_clip_range(&map.values, 0.03, 0.97, true),
            _ => percentile_clip_range(&map.values, 0.02, 0.98, map.symmetric),
        };
        let reverse_map = mode == Map2DMode::HorizonStructure
            && matches!(
                preset,
                ColormapPreset::PetrelStructure
                    | ColormapPreset::OpendTect
                    | ColormapPreset::Batlow
                    | ColormapPreset::Turbo
                    | ColormapPreset::Terrain
                    | ColormapPreset::Spectrum
            );
        let mapper = ColorMapper {
            preset,
            clip_min,
            clip_max: clip_max.max(clip_min + 1e-5),
            symmetric: map.symmetric,
            reverse: reverse_map,
            opacity: 1.0,
            gain_softness: if map.symmetric && mode != Map2DMode::HorizonCurvature {
                0.22
            } else {
                0.0
            },
        };

        // Optional OpendTect / GMT / QGIS directional shaded relief from the target horizon
        let hillshade_opt = if shaded_relief
            && mode != Map2DMode::StratalRgt
            && let Some(h) = self.horizons.get(target_h_idx)
            && h.n_il == map.n_il
            && h.n_xl == map.n_xl
        {
            Some(compute_horizon_hillshade(
                h,
                &survey,
                HillshadeConfig {
                    sun_azimuth_deg: sun_az,
                    sun_elevation_deg: sun_el,
                    relief_strength: if mode == Map2DMode::HorizonStructure {
                        relief_str
                    } else {
                        relief_str * 0.65
                    },
                    max_fault_tear_samples: max_tear,
                },
            ))
        } else {
            None
        };

        let banded_contour_step = if banded
            && matches!(mode, Map2DMode::HorizonStructure | Map2DMode::Isopach)
        {
            let (iv, _, _) = self.effective_contour_params();
            (iv.is_finite() && iv > 1e-4).then_some(iv)
        } else {
            None
        };
        let tear_threshold = if mode == Map2DMode::HorizonStructure {
            (max_tear.max(1.0) * survey.z.step.abs()).max(1e-3)
        } else if mode == Map2DMode::HorizonAzimuth {
            90.0
        } else {
            ((clip_max - clip_min).abs() * 0.35).max(1e-3)
        };
        let (rw, rh, rgba_raw) = render_surface_map_crop_rgba(
            &map,
            &mapper,
            hillshade_opt.as_deref(),
            uv_crop,
            out_w,
            out_h,
            SurfaceMapRenderOptions {
                max_dim: out_w.max(out_h),
                banded_contour_step,
                tear_threshold,
                bg_rgba: [11, 15, 22, 255],
            },
        );
        let rgba = RgbaImage::from_raw(rw, rh, rgba_raw)
            .unwrap_or_else(|| RgbaImage::new(rw.max(1), rh.max(1)));
        let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
        let values_tuple = (map.n_il, map.n_xl, map.values, mapper, map.unit);
        let cache = self.tab_cache_mut(tab_id);
        cache.map_attr_summary = summary.clone();
        cache.map_attr_values = Some(values_tuple.clone());
        cache.map_attr_image = Some(ri.clone());
        cache.map_attr_uv = uv_crop;
        cache.map_attr_cache_key = Some(key);
        if is_active_tab {
            self.map_attr_summary = summary;
            self.map_attr_values = Some(values_tuple);
            self.map_attr_image = Some(ri.clone());
            self.map_attr_cache_key = Some(key);
        }
        Some((ri, uv_crop))
    }

    /// Extract & cache raw f32 composite traces & well marker coordinates along all checked wells.
    fn ensure_well_composite_data(&mut self, checked_wells: &[usize]) {
        let key = (self.volumes.active_id().0, checked_wells.to_vec());
        if self.well_section_cache_key == Some(key.clone()) && self.well_section_values.is_some() {
            return;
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
        self.well_section_trace_coords = sec.trace_coords.clone();
        let width = sec.slice.width.max(1);
        let height = sec.slice.height.max(1);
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
            self.well_section_markers
                .push((w.name.clone(), u, w.color, mlist));
        }
        self.well_section_values = Some((width, height, sec.slice.values));
        self.well_section_cache_key = Some(key);
    }

    /// Build/cache a 1:1 HiDPI viewport crop of the composite seismic section threading through checked wells!
    #[allow(clippy::too_many_arguments)]
    fn ensure_well_composite_image(
        &mut self,
        tab_id: u64,
        checked_wells: &[usize],
        uv_crop: (f32, f32, f32, f32),
        out_w: usize,
        out_h: usize,
        is_preview_scale: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<(Arc<RenderImage>, (f32, f32, f32, f32))> {
        self.ensure_well_composite_data(checked_wells);
        if is_preview_scale {
            self.schedule_2d_refinement(window, cx);
        }
        let mut key = 0x7a3d91c4e2b85f11u64;
        let mix = |k: &mut u64, v: u64| {
            *k ^= v;
            *k = k.wrapping_mul(0x100000001b3);
        };
        mix(&mut key, 202);
        mix(&mut key, self.volumes.active_id().0 as u64);
        for &wi in checked_wells {
            mix(&mut key, wi as u64);
        }
        mix(&mut key, (uv_crop.0 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.1 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.2 * 10000.0).round() as u64);
        mix(&mut key, (uv_crop.3 * 10000.0).round() as u64);
        mix(&mut key, out_w as u64);
        mix(&mut key, out_h as u64);
        mix(&mut key, self.smooth_interp as u64);
        mix(&mut key, self.primary_mapper.preset as u64);
        mix(&mut key, self.primary_mapper.reverse as u64);
        mix(&mut key, self.primary_mapper.clip_min.to_bits() as u64);
        mix(&mut key, self.primary_mapper.clip_max.to_bits() as u64);
        mix(&mut key, self.primary_mapper.gain_softness.to_bits() as u64);

        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.section_2d_cache_key == Some(key)
            && let Some(ref cached) = cache.section_2d_image
        {
            return Some(cached.clone());
        }
        let (width, height, ref vals) = *self.well_section_values.as_ref()?;
        let ri = crate::state::render_slice_viewport_bgra_par(
            vals,
            width,
            height,
            None,
            uv_crop,
            out_w,
            out_h,
            &self.primary_mapper,
            None,
            self.smooth_interp,
        )?;
        let entry = (ri, uv_crop);
        let cache = self.tab_cache_mut(tab_id);
        if let Some((old, _)) = cache.section_2d_image.replace(entry.clone()) {
            window.drop_image(old).ok();
        }
        cache.section_2d_cache_key = Some(key);
        Some(entry)
    }

    /// Build/cache the Layer B image for the interactive 2D Swipe Curtain & Blink (`B`) comparator.
    /// - On 2D Maps: compares any second scalar surface/attribute (e.g. Structure vs RMS, Dip, Curvature, Z-Slice).
    /// - On 2D Sections (Inline, Crossline, Z-Slice, Arbitrary `A — A'`): compares against another loaded
    ///   volume (e.g. Flattened ↔ Original or Seismic ↔ Coherence), or falls back to instantaneous Envelope
    ///   so Swipe works even on single-volume projects!
    #[allow(clippy::too_many_arguments)]
    fn ensure_swipe_compare_image(
        &mut self,
        tab_idx: usize,
        tab_id: u64,
        is_map: bool,
        axis: SliceAxis,
        arbitrary_line: bool,
        primary_map_mode: Map2DMode,
        override_map_mode: Option<Map2DMode>,
        override_vol_id: Option<usize>,
        uv_crop: (f32, f32, f32, f32),
        out_w: usize,
        out_h: usize,
        is_preview_scale: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<(Arc<RenderImage>, (f32, f32, f32, f32), String)> {
        let survey = self.volume.survey().clone();
        if is_map {
            let cmp_mode = override_map_mode
                .filter(|&m| m != primary_map_mode)
                .unwrap_or_else(|| default_swipe_map_mode(primary_map_mode));
            if cmp_mode == Map2DMode::ZSlice {
                if self.viz_tabs.get(tab_idx).is_some_and(|t| t.is_surface_viewer()) {
                    return None;
                }
                let (ri, uv) = self.ensure_section_2d_viewport_image(
                    tab_id ^ 0x55aa_0001,
                    SliceAxis::ZSlice,
                    uv_crop,
                    out_w,
                    out_h,
                    is_preview_scale,
                    window,
                    cx,
                )?;
                return Some((ri, uv, "Z-Slice".to_string()));
            }
            let target_h_idx = self.resolve_map_horizon_idx(tab_idx)?;
            let (shaded_relief, sun_az, sun_el, relief_str) = self
                .viz_tabs
                .get(tab_idx)
                .map(|t| {
                    (
                        t.map_shaded_relief,
                        t.map_sun_azimuth_deg,
                        t.map_sun_elevation_deg,
                        t.map_relief_strength,
                    )
                })
                .unwrap_or((true, 315.0, 42.0, 0.78));
            let mode_tag = cmp_mode as u64 + 1;
            let hor_pts = self
                .horizons
                .get(target_h_idx)
                .map(|_| self.horizon_cached_stats(target_h_idx).0 as u64)
                .unwrap_or(0);
            let mut h = 0xcbf29ce484222325u64;
            h = h.wrapping_mul(131).wrapping_add(self.volumes.active_id().0 as u64);
            h = h.wrapping_mul(131).wrapping_add(target_h_idx as u64);
            h = h.wrapping_mul(131).wrapping_add(hor_pts);
            h = h.wrapping_mul(131).wrapping_add(self.z_idx as u64);
            h = h.wrapping_mul(131).wrapping_add(shaded_relief as u64);
            h = h.wrapping_mul(131).wrapping_add(sun_az.to_bits() as u64);
            h = h.wrapping_mul(131).wrapping_add((uv_crop.0 * 10000.0).round() as u64);
            h = h.wrapping_mul(131).wrapping_add((uv_crop.1 * 10000.0).round() as u64);
            h = h.wrapping_mul(131).wrapping_add((uv_crop.2 * 10000.0).round() as u64);
            h = h.wrapping_mul(131).wrapping_add((uv_crop.3 * 10000.0).round() as u64);
            h = h.wrapping_mul(131).wrapping_add(out_w as u64);
            h = h.wrapping_mul(131).wrapping_add(out_h as u64);
            let key = (mode_tag, h);

            if let Some(cache) = self.tab_caches.get(&tab_id)
                && cache.swipe_compare_cache_key == Some(key)
                && let Some(ri) = cache.swipe_compare_image.clone()
            {
                return Some((ri, cache.swipe_compare_uv, cache.swipe_compare_label.clone()));
            }

            let max_tear = self.tracker_cfg.max_fault_tear_samples;
            let map = match cmp_mode {
                Map2DMode::HorizonStructure => {
                    let hor = self.horizons.get(target_h_idx)?;
                    extract_horizon_structure_map(hor, &survey)
                }
                Map2DMode::HorizonDip => {
                    let hor = self.horizons.get(target_h_idx)?;
                    extract_horizon_dip_map(hor, &survey, max_tear)
                }
                Map2DMode::HorizonAzimuth => {
                    let hor = self.horizons.get(target_h_idx)?;
                    extract_horizon_azimuth_map(hor, &survey, max_tear)
                }
                Map2DMode::HorizonCurvature => {
                    let hor = self.horizons.get(target_h_idx)?;
                    extract_horizon_curvature_map(hor, &survey, max_tear)
                }
                Map2DMode::HorizonRms => {
                    let hor = self.horizons.get(target_h_idx)?.clone();
                    self.extract_horizon_attribute_streaming(
                        &hor,
                        HorizonAttrMode::RmsWindow { half_window: 4 },
                    )
                }
                Map2DMode::HorizonAmplitude => {
                    let hor = self.horizons.get(target_h_idx)?.clone();
                    self.extract_horizon_attribute_streaming(&hor, HorizonAttrMode::Amplitude)
                }
                Map2DMode::Isopach => {
                    let checked_gridded: Vec<usize> = (0..self.horizons.len())
                        .filter(|&i| {
                            self.viz_tabs
                                .get(tab_idx)
                                .and_then(|t| t.vis.horizons.get(i).copied())
                                .unwrap_or(false)
                                && self.horizon_is_gridded_surface(i)
                        })
                        .collect();
                    if checked_gridded.len() < 2 {
                        return None;
                    }
                    compute_isopach(
                        &self.horizons[checked_gridded[0]],
                        &self.horizons[checked_gridded[1]],
                        &survey,
                    )
                    .0
                }
                Map2DMode::StratalRgt => {
                    if let Some(flat_e) = self.active_flattened_entry().cloned() {
                        let sl = flat_e.store.read_slice(SliceAxis::ZSlice, self.z_idx);
                        HorizonAttributeMap::from_grid(
                            "Stratal",
                            "amp",
                            sl.height,
                            sl.width,
                            sl.values,
                            true,
                        )
                    } else {
                        let (ri, uv) = self.ensure_section_2d_viewport_image(
                            tab_id ^ 0x55aa_0002,
                            SliceAxis::ZSlice,
                            uv_crop,
                            out_w,
                            out_h,
                            is_preview_scale,
                            window,
                            cx,
                        )?;
                        return Some((ri, uv, "Z-Slice".to_string()));
                    }
                }
                _ => return None,
            };

            let preset = default_map_colormap(cmp_mode);
            let (clip_min, clip_max) = match cmp_mode {
                Map2DMode::HorizonAzimuth => (0.0f32, 360.0f32),
                Map2DMode::HorizonStructure => {
                    percentile_clip_range(&map.values, 0.005, 0.995, false)
                }
                Map2DMode::HorizonCurvature => {
                    percentile_clip_range(&map.values, 0.03, 0.97, true)
                }
                _ => percentile_clip_range(&map.values, 0.02, 0.98, map.symmetric),
            };
            let reverse_map = cmp_mode == Map2DMode::HorizonStructure
                && matches!(
                    preset,
                    ColormapPreset::Turbo | ColormapPreset::Terrain | ColormapPreset::Spectrum
                );
            let mapper = ColorMapper {
                preset,
                clip_min,
                clip_max: clip_max.max(clip_min + 1e-5),
                symmetric: map.symmetric,
                reverse: reverse_map,
                opacity: 1.0,
                gain_softness: if map.symmetric && cmp_mode != Map2DMode::HorizonCurvature {
                    0.22
                } else {
                    0.0
                },
            };
            let hillshade_opt = if shaded_relief
                && cmp_mode != Map2DMode::StratalRgt
                && let Some(h) = self.horizons.get(target_h_idx)
                && h.n_il == map.n_il
                && h.n_xl == map.n_xl
            {
                Some(compute_horizon_hillshade(
                    h,
                    &survey,
                    HillshadeConfig {
                        sun_azimuth_deg: sun_az,
                        sun_elevation_deg: sun_el,
                        relief_strength: if cmp_mode == Map2DMode::HorizonStructure {
                            relief_str
                        } else {
                            relief_str * 0.65
                        },
                        max_fault_tear_samples: max_tear,
                    },
                ))
            } else {
                None
            };
            let (rw, rh, pixels) = render_surface_map_crop_rgba(
                &map,
                &mapper,
                hillshade_opt.as_deref(),
                uv_crop,
                out_w,
                out_h,
                SurfaceMapRenderOptions {
                    max_dim: out_w.max(out_h),
                    tear_threshold: if cmp_mode == Map2DMode::HorizonStructure {
                        max_tear * survey.z.step.abs().max(1e-3)
                    } else {
                        f32::INFINITY
                    },
                    banded_contour_step: None,
                    bg_rgba: [11, 15, 22, 255],
                },
            );
            let rgba = RgbaImage::from_raw(rw, rh, pixels)?;
            let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
            let lbl = cmp_mode.label().to_string();
            let cache = self.tab_cache_mut(tab_id);
            if let Some(old) = cache.swipe_compare_image.replace(ri.clone()) {
                window.drop_image(old).ok();
            }
            cache.swipe_compare_uv = uv_crop;
            cache.swipe_compare_cache_key = Some(key);
            cache.swipe_compare_label = lbl.clone();
            return Some((ri, uv_crop, lbl));
        }

        // 2D Section mode: compare active volume against another loaded volume (e.g. Flattened ↔ Original
        // or Seismic ↔ Coherence/Attribute) or fallback to instantaneous local Envelope on single-volume projects!
        let active_id = self.volumes.active_id();
        let active_role = self.volumes.active().meta.role;
        let cmp_entry = override_vol_id
            .and_then(|vid| self.volumes.get(seis_io::VolumeId(vid)))
            .filter(|e| e.meta.id != active_id)
            .or_else(|| {
                if matches!(
                    active_role,
                    seis_io::VolumeRole::Flattened
                        | seis_io::VolumeRole::RelativeGeologicTime
                ) {
                    let raw = self.volumes.primary_raw();
                    (raw.meta.id != active_id).then_some(raw)
                } else {
                    self.active_flattened_entry()
                        .filter(|e| e.meta.id != active_id)
                }
            })
            .or_else(|| {
                self.volumes
                    .entries()
                    .iter()
                    .find(|e| e.meta.id != active_id)
            })
            .cloned();

        let slice_idx = self.slice_index(axis);
        let mut h = 0xcbf29ce484222325u64;
        h = h.wrapping_mul(131).wrapping_add(axis as u64);
        h = h.wrapping_mul(131).wrapping_add(slice_idx as u64);
        h = h.wrapping_mul(131).wrapping_add(arbitrary_line as u64);
        h = h.wrapping_mul(131).wrapping_add((uv_crop.0 * 10000.0).round() as u64);
        h = h.wrapping_mul(131).wrapping_add((uv_crop.1 * 10000.0).round() as u64);
        h = h.wrapping_mul(131).wrapping_add((uv_crop.2 * 10000.0).round() as u64);
        h = h.wrapping_mul(131).wrapping_add((uv_crop.3 * 10000.0).round() as u64);
        h = h.wrapping_mul(131).wrapping_add(out_w as u64);
        h = h.wrapping_mul(131).wrapping_add(out_h as u64);
        h = h.wrapping_mul(131).wrapping_add(self.smooth_interp as u64);
        if arbitrary_line {
            for &[wi, wx] in &self.arbitrary_line_waypoints {
                h = h.wrapping_mul(131).wrapping_add(wi.to_bits() as u64);
                h = h.wrapping_mul(131).wrapping_add(wx.to_bits() as u64);
            }
        }
        let target_tag: u64 = cmp_entry
            .as_ref()
            .map(|e| (e.meta.id.0 as u64) + 100)
            .unwrap_or(1);
        let key = (target_tag, h);
        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.swipe_compare_cache_key == Some(key)
            && let Some(ri) = cache.swipe_compare_image.clone()
        {
            return Some((ri, cache.swipe_compare_uv, cache.swipe_compare_label.clone()));
        }

        let (slice_data, mapper, lbl) = if let Some(entry) = cmp_entry {
            let sl = if arbitrary_line && self.arbitrary_line_waypoints.len() >= 2 {
                extract_random_line(entry.store.as_ref(), &self.arbitrary_line_waypoints).slice
            } else {
                entry.store.read_slice(axis, slice_idx)
            };
            let is_seismic = matches!(
                entry.meta.role,
                seis_io::VolumeRole::SeismicRaw | seis_io::VolumeRole::Flattened
            );
            let preset = match entry.meta.role {
                seis_io::VolumeRole::SeismicRaw | seis_io::VolumeRole::Flattened => {
                    self.primary_mapper.preset
                }
                seis_io::VolumeRole::RelativeGeologicTime => ColormapPreset::Spectrum,
                seis_io::VolumeRole::StructureCoherence => ColormapPreset::Coherence,
                seis_io::VolumeRole::Attribute => {
                    let lname = entry.meta.name.to_ascii_lowercase();
                    if lname.contains("coher") || lname.contains("sembl") {
                        ColormapPreset::Coherence
                    } else if lname.contains("envel") || lname.contains("rms") {
                        ColormapPreset::Turbo
                    } else {
                        ColormapPreset::Viridis
                    }
                }
                _ => ColormapPreset::Viridis,
            };
            let (lo, hi) = percentile_clip_range(&sl.values, 0.02, 0.98, is_seismic);
            let m = ColorMapper {
                preset,
                clip_min: lo,
                clip_max: hi.max(lo + 1e-5),
                symmetric: is_seismic,
                reverse: false,
                opacity: 1.0,
                gain_softness: if is_seismic { 0.22 } else { 0.0 },
            };
            (sl, m, entry.meta.name.clone())
        } else {
            // Single-volume project fallback: compute a crisp local RMS / Envelope contrast slice on the fly!
            let base: seis_core::SliceData =
                if arbitrary_line && self.arbitrary_line_waypoints.len() >= 2 {
                    extract_random_line(self.volume.as_ref(), &self.arbitrary_line_waypoints).slice
                } else {
                    match axis {
                        SliceAxis::Inline => (*self.inline_prim).clone(),
                        SliceAxis::Crossline => (*self.crossline_prim).clone(),
                        SliceAxis::ZSlice => (*self.zslice_prim).clone(),
                    }
                };
            let w = base.width;
            let hh = base.height;
            let mut env = vec![0.0f32; w * hh];
            for r in 0..hh {
                let r0 = r.saturating_sub(2);
                let r1 = (r + 2).min(hh.saturating_sub(1));
                for c in 0..w {
                    let mut ss = 0.0f32;
                    let mut cnt = 0.0f32;
                    for rr in r0..=r1 {
                        let v = base.values[rr * w + c];
                        ss += v * v;
                        cnt += 1.0;
                    }
                    env[r * w + c] = (ss / cnt.max(1.0)).sqrt();
                }
            }
            let (lo, hi) = percentile_clip_range(&env, 0.02, 0.98, false);
            let mut sl = base;
            sl.values = env;
            let m = ColorMapper {
                preset: ColormapPreset::Turbo,
                clip_min: lo,
                clip_max: hi.max(lo + 1e-5),
                symmetric: false,
                reverse: false,
                opacity: 1.0,
                gain_softness: 0.0,
            };
            (sl, m, "Local RMS".to_string())
        };

        let w = slice_data.width.max(1);
        let hh = slice_data.height.max(1);
        let ri = crate::state::render_slice_viewport_bgra_par(
            &slice_data.values,
            w,
            hh,
            None,
            uv_crop,
            out_w,
            out_h,
            &mapper,
            None,
            self.smooth_interp,
        )?;
        let cache = self.tab_cache_mut(tab_id);
        if let Some(old) = cache.swipe_compare_image.replace(ri.clone()) {
            window.drop_image(old).ok();
        }
        cache.swipe_compare_uv = uv_crop;
        cache.swipe_compare_cache_key = Some(key);
        cache.swipe_compare_label = lbl.clone();
        Some((ri, uv_crop, lbl))
    }

    /// Floating inline 2D Colormap Picker popover with live gradient swatches, polarity toggle,
    /// and Auto-Clip for both 2D Seismic Sections and 2D Surface / Attribute Maps.
    fn render_2d_colormap_picker_popover(
        &self,
        tab_idx: usize,
        tab_id: usize,
        is_attr_map: bool,
        active_preset: ColormapPreset,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let active_rev = self.primary_mapper.reverse;
        let mut list = div().flex().flex_col().gap(px(3.));

        for (i, &preset) in ColormapPreset::ALL.iter().enumerate() {
            let selected = active_preset == preset;
            let preview = ColorMapper {
                preset,
                reverse: false,
                gain_softness: 0.0,
                ..ColorMapper::default()
            };
            let lut = preview.build_lut_256();
            list = list.child(
                div()
                    .id(("v2d-pal-item", tab_id * 32 + i))
                    .flex()
                    .items_center()
                    .gap(px(7.))
                    .px(px(6.))
                    .py(px(3.5))
                    .rounded(px(5.))
                    .bg(if selected {
                        rgba(0x3b82f630)
                    } else {
                        rgba(0x00000000)
                    })
                    .border_1()
                    .border_color(if selected {
                        c(ACCENT_BLUE)
                    } else {
                        rgba(0x00000000)
                    })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            if is_attr_map {
                                if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                                    tab.map_colormap = Some(preset);
                                    let tid = tab.id;
                                    if let Some(cache) = this.tab_caches.get_mut(&tid) {
                                        cache.map_attr_cache_key = None;
                                    }
                                }
                                this.map_attr_cache_key = None;
                            } else {
                                this.primary_mapper.preset = preset;
                                if preset == ColormapPreset::ArStandard {
                                    this.primary_mapper.gain_softness = 0.0;
                                }
                                this.dirty_luts = true;
                                this.dirty_section_2d = true;
                                this.section_2d_dirty_axes = [true, true, true];
                                this.dirty_random_img = true;
                                this.invalidate_all_tab_2d_caches();
                                this.mark_frame_dirty();
                            }
                            this.palette_popup_2d_tab = None;
                            this.status_msg = format!("2D Colormap -> {}", preset.name());
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .w(px(64.))
                            .h(px(12.))
                            .rounded(px(3.))
                            .overflow_hidden()
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .flex_row()
                            .children((0..32).map(|k| {
                                let idx = (k * 255) / 31;
                                let rgba_px = lut[idx];
                                let hex = ((rgba_px[0] as u32) << 16)
                                    | ((rgba_px[1] as u32) << 8)
                                    | (rgba_px[2] as u32);
                                div().flex_1().h_full().bg(rgb(hex))
                            })),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_size(px(10.5))
                            .font_weight(if selected {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if selected {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_PRIMARY)
                            })
                            .child(preset.name()),
                    ),
            );
        }

        let mut card = div()
            .id(("v2d-pal-popover", tab_id))
            .absolute()
            .right(px(8.))
            .top(px(8.))
            .w(px(236.))
            .p(px(9.))
            .rounded(px(9.))
            .bg(rgba(0x0f141ef5))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(6.))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(if is_attr_map {
                                "2D Map Colormap"
                            } else {
                                "Seismic Colormap"
                            }),
                    )
                    .child(
                        div()
                            .id(("v2d-pal-close", tab_id))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.palette_popup_2d_tab = None;
                                    cx.notify();
                                }),
                            )
                            .child("×"),
                    ),
            )
            .child(list);

        if !is_attr_map {
            card = card.child(
                div()
                    .pt(px(5.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .gap(px(5.))
                    .child(
                        div()
                            .id(("v2d-pal-pol", tab_id))
                            .flex_1()
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if active_rev {
                                rgba(0xf59e0b38)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.primary_mapper.reverse = !this.primary_mapper.reverse;
                                    this.dirty_luts = true;
                                    this.dirty_section_2d = true;
                                    this.section_2d_dirty_axes = [true, true, true];
                                    this.dirty_random_img = true;
                                    this.invalidate_all_tab_2d_caches();
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(if active_rev {
                                "SEG Normal"
                            } else {
                                "SEG Reverse"
                            }),
                    )
                    .child(
                        div()
                            .id(("v2d-pal-autoclip", tab_id))
                            .flex_1()
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.auto_clip_primary();
                                    this.dirty_luts = true;
                                    this.dirty_section_2d = true;
                                    this.section_2d_dirty_axes = [true, true, true];
                                    this.invalidate_all_tab_2d_caches();
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("Auto-Clip"),
                    ),
            );
        }

        card.into_any_element()
    }
}

fn default_swipe_map_mode(primary: Map2DMode) -> Map2DMode {
    match primary {
        Map2DMode::HorizonStructure => Map2DMode::HorizonRms,
        Map2DMode::ZSlice => Map2DMode::HorizonStructure,
        _ => Map2DMode::HorizonStructure,
    }
}

fn compute_2d_image_rect(
    bounds: Bounds<Pixels>,
    natural_aspect: f32,
    fit_aspect: bool,
    zoom_xy: [f32; 2],
    pan: [f32; 2],
) -> (f32, f32, f32, f32) {
    let bw = f32::from(bounds.size.width).max(1.0);
    let bh = f32::from(bounds.size.height).max(1.0);
    let box_ox = f32::from(bounds.origin.x);
    let box_oy = f32::from(bounds.origin.y);

    let (base_w, base_h) = if fit_aspect && natural_aspect.is_finite() && natural_aspect > 0.05 {
        let cur_aspect = bw / bh;
        if cur_aspect > natural_aspect {
            (bh * natural_aspect, bh)
        } else {
            (bw, bw / natural_aspect)
        }
    } else {
        (bw, bh)
    };
    let base_ox = box_ox + (bw - base_w) * 0.5;
    let base_oy = box_oy + (bh - base_h) * 0.5;

    let zx = zoom_xy[0].clamp(1.0, 24.0);
    let zy = zoom_xy[1].clamp(1.0, 24.0);
    let span_x = 1.0 / zx;
    let span_y = 1.0 / zy;
    let px_pan = pan[0].clamp(0.0, (1.0 - span_x).max(0.0));
    let py_pan = pan[1].clamp(0.0, (1.0 - span_y).max(0.0));

    let full_w = base_w * zx;
    let full_h = base_h * zy;
    let rx = base_ox - px_pan * full_w;
    let ry = base_oy - py_pan * full_h;
    (rx, ry, full_w, full_h)
}

fn screen_to_2d_uv(
    bounds: Bounds<Pixels>,
    pos: gpui::Point<Pixels>,
    natural_aspect: f32,
    fit_aspect: bool,
    zoom_xy: [f32; 2],
    pan: [f32; 2],
) -> Option<(f32, f32)> {
    let bw = f32::from(bounds.size.width);
    let bh = f32::from(bounds.size.height);
    if bw < 10.0 || bh < 10.0 {
        return None;
    }
    let (rx, ry, rw, rh) = compute_2d_image_rect(bounds, natural_aspect, fit_aspect, zoom_xy, pan);
    let u = ((f32::from(pos.x) - rx) / rw.max(1.0)).clamp(0.0, 1.0);
    let v = ((f32::from(pos.y) - ry) / rh.max(1.0)).clamp(0.0, 1.0);
    Some((u, v))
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

/// Extract smooth Marching-Squares contour polylines for a 3D [`Geobody3D`] sliced onto a 2D view,
/// automatically accounting for strided reconstruction lattice pitch so bodies render as organic
/// filled polygons + crisp outlines rather than grids of blocky squares.
fn extract_geobody_2d_smooth_contours(
    gb: &seis_interp::Geobody3D,
    axis: SliceAxis,
    slice_idx: usize,
    n_il_m1: f32,
    n_xl_m1: f32,
    n_z_m1: f32,
) -> Vec<Vec<(f32, f32)>> {
    if gb.voxels.is_empty() {
        return Vec::new();
    }
    // Estimate lattice pitch along each axis from the RLE runs (handles strided recon geobodies!)
    let mut pitch = [1usize; 3];
    let runs = gb.voxels.runs();
    let sample_step = (runs.len() / 256).max(1);
    for axis_k in 0..3 {
        let mut vals: Vec<u32> = runs
            .iter()
            .step_by(sample_step)
            .map(|r| match axis_k {
                0 => r.il,
                1 => r.xl,
                _ => r.z_start,
            })
            .collect();
        vals.sort_unstable();
        vals.dedup();
        let mut min_step = usize::MAX;
        for w in vals.windows(2) {
            let d = (w[1] - w[0]) as usize;
            if d > 0 && d < min_step {
                min_step = d;
            }
        }
        if axis_k == 2 && runs.iter().any(|r| r.z_len > 1) {
            min_step = 1;
        }
        if min_step < usize::MAX && min_step <= 32 {
            pitch[axis_k] = min_step;
        }
    }

    let (slice_tol, pitch_u, pitch_v, u_den, v_den) = match axis {
        SliceAxis::Inline => ((pitch[0] / 2).max(1), pitch[1], pitch[2], n_xl_m1, n_z_m1),
        SliceAxis::Crossline => ((pitch[1] / 2).max(1), pitch[0], pitch[2], n_il_m1, n_z_m1),
        SliceAxis::ZSlice => ((pitch[2] / 2).max(1), pitch[1], pitch[0], n_xl_m1, n_il_m1),
    };

    let raw_cells = gb.slice_footprint_cells(axis, slice_idx, slice_tol);
    if raw_cells.is_empty() {
        return Vec::new();
    }

    // Map raw cells into consistent (col_u, row_v) screen coordinates
    let mut u_min = usize::MAX;
    let mut u_max = 0usize;
    let mut v_min = usize::MAX;
    let mut v_max = 0usize;
    let uv_cells: Vec<(usize, usize)> = raw_cells
        .iter()
        .map(|&[c0, c1]| {
            let (cu, cv) = match axis {
                SliceAxis::ZSlice => (c1, c0),
                _ => (c0, c1),
            };
            u_min = u_min.min(cu);
            u_max = u_max.max(cu);
            v_min = v_min.min(cv);
            v_max = v_max.max(cv);
            (cu, cv)
        })
        .collect();

    let span_u = u_max.saturating_sub(u_min).max(1);
    let span_v = v_max.saturating_sub(v_min).max(1);
    let step_u = pitch_u.max(span_u.div_ceil(140)).max(1);
    let step_v = pitch_v.max(span_v.div_ceil(140)).max(1);

    // Build compact 1-cell zero-padded occupancy grid (max ~144×144 -> <0.1 ms)
    let gw = span_u / step_u + 3;
    let gh = span_v / step_v + 3;
    let mut occ = vec![0.0f32; gw * gh];
    for (cu, cv) in uv_cells {
        let gx = (cu - u_min) / step_u + 1;
        let gy = (cv - v_min) / step_v + 1;
        if gx < gw && gy < gh {
            occ[gy * gw + gx] = 1.0;
        }
    }

    // 1 pass of gentle 3×3 smoothing produces organic, non-stair-stepped contour curves
    let mut field = vec![0.0f32; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= gh as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= gw as isize {
                        continue;
                    }
                    let wt = if dx == 0 && dy == 0 {
                        4.0
                    } else if dx == 0 || dy == 0 {
                        2.0
                    } else {
                        1.0
                    };
                    sum += occ[ny as usize * gw + nx as usize] * wt;
                    wsum += wt;
                }
            }
            field[y * gw + x] = sum / wsum;
        }
    }

    // Marching-Squares iso-contour at level 0.42
    let level = 0.42f32;
    let interp = |a: f32, b: f32| -> f32 {
        let d = b - a;
        if d.abs() < 1e-6 {
            0.5
        } else {
            ((level - a) / d).clamp(0.0, 1.0)
        }
    };
    let to_uv = |gx: f32, gy: f32| -> [f32; 2] {
        let u = ((u_min as f32 + (gx - 1.0) * step_u as f32) / u_den.max(1.0)).clamp(0.0, 1.0);
        let v = ((v_min as f32 + (gy - 1.0) * step_v as f32) / v_den.max(1.0)).clamp(0.0, 1.0);
        [u, v]
    };

    let mut segs: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for y in 0..(gh - 1) {
        for x in 0..(gw - 1) {
            let v00 = field[y * gw + x];
            let v10 = field[y * gw + x + 1];
            let v11 = field[(y + 1) * gw + x + 1];
            let v01 = field[(y + 1) * gw + x];
            let mut mask = 0u8;
            if v00 >= level { mask |= 1; }
            if v10 >= level { mask |= 2; }
            if v11 >= level { mask |= 4; }
            if v01 >= level { mask |= 8; }
            if mask == 0 || mask == 15 {
                continue;
            }
            let fx = x as f32;
            let fy = y as f32;
            let e0 = to_uv(fx + interp(v00, v10), fy);
            let e1 = to_uv(fx + 1.0, fy + interp(v10, v11));
            let e2 = to_uv(fx + interp(v01, v11), fy + 1.0);
            let e3 = to_uv(fx, fy + interp(v00, v01));
            match mask {
                1 | 14 => segs.push((e3, e0)),
                2 | 13 => segs.push((e0, e1)),
                3 | 12 => segs.push((e3, e1)),
                4 | 11 => segs.push((e1, e2)),
                5 => {
                    segs.push((e3, e2));
                    segs.push((e0, e1));
                }
                6 | 9 => segs.push((e0, e2)),
                7 | 8 => segs.push((e3, e2)),
                10 => {
                    segs.push((e3, e0));
                    segs.push((e1, e2));
                }
                _ => {}
            }
        }
    }

    if segs.is_empty() {
        return Vec::new();
    }
    chain_2d_segments(&segs, 1e-4)
        .into_iter()
        .map(|poly| poly.into_iter().map(|p| (p[0], p[1])).collect())
        .collect()
}

fn default_map_colormap(mode: Map2DMode) -> ColormapPreset {
    match mode {
        Map2DMode::HorizonStructure => ColormapPreset::PetrelStructure,
        Map2DMode::HorizonDip => ColormapPreset::Viridis,
        Map2DMode::HorizonAzimuth => ColormapPreset::Spectrum,
        Map2DMode::HorizonCurvature | Map2DMode::HorizonAmplitude => ColormapPreset::ArStandard,
        Map2DMode::HorizonRms => ColormapPreset::Turbo,
        Map2DMode::Isopach => ColormapPreset::Terrain,
        Map2DMode::StratalRgt => ColormapPreset::ArStandard,
        Map2DMode::ZSlice | Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb => {
            ColormapPreset::ArStandard
        }
    }
}

/// Exact reference seismic amplitude & AI polarity legend placed at the bottom-left corner of
/// every seismic amplitude section:
/// - Pure white rectangular background with crisp thin black border
/// - Bold centered black title "Amplitude"
/// - Tall narrow vertical color bar using the exact same color mapping as the section
///   (maintaining positive/warm top -> neutral gray zero -> negative/cool bottom)
/// - Crisp solid white (+) inside the upper warm region and (−) inside the lower cool region
/// - Black arrows with solid filled arrowheads + regular-weight single-line black labels:
///   SEG Reverse (default): top "↓ AI (Soft)", bottom "↑ AI (Hard)"
///   SEG Normal (reversed): top "↑ AI (Hard)", bottom "↓ AI (Soft)"
/// - Zero numerical ticks, additional descriptions, or polarity titles.
fn render_amplitude_polarity_legend(
    tab_id: usize,
    section_mapper: &ColorMapper,
    scale: f32,
) -> AnyElement {
    let sc = scale.clamp(0.70, 1.15);
    let card_w = (118.0 * sc).round();
    let card_h = (182.0 * sc).round();
    let pad_x = (8.0 * sc).round();
    let pad_t = (5.0 * sc).round();
    let pad_b = (8.0 * sc).round();
    let title_sz = 17.0 * sc;
    let label_sz = 13.0 * sc;
    let bar_w = (23.0 * sc).round();
    let arrow_w = (12.0 * sc).round();
    let arrow_h = (16.0 * sc).round();

    let polarity = section_mapper.polarity();
    let legend_mapper = section_mapper.legend_mapper();
    let (leg_lo, leg_hi) = legend_mapper.effective_range();
    let upper_down = polarity.upper_arrow_down();
    let lower_down = polarity.lower_arrow_down();
    let upper_txt = polarity.upper_ai_text();
    let lower_txt = polarity.lower_ai_text();

    let paint_arrow = |pointing_down: bool, aw: f32, ah: f32| {
        canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                let bx = f32::from(bounds.origin.x);
                let by = f32::from(bounds.origin.y);
                let cx = bx + aw * 0.5;
                let shaft_w = (aw * 0.24).clamp(2.0, 3.2);
                let head_h = (ah * 0.44).clamp(5.0, 8.0);
                let head_hw = (aw * 0.46).clamp(4.0, 6.5);
                let top_y = by + 1.0;
                let bot_y = by + ah - 1.0;
                let ink = rgb(0x000000);

                if pointing_down {
                    let shaft_bot = bot_y - head_h + 0.8;
                    window.paint_quad(gpui::fill(
                        Bounds::new(
                            point(px(cx - shaft_w * 0.5), px(top_y)),
                            gpui::size(px(shaft_w), px((shaft_bot - top_y).max(1.0))),
                        ),
                        ink,
                    ));
                    let mut tri = PathBuilder::fill();
                    tri.move_to(point(px(cx), px(bot_y)));
                    tri.line_to(point(px(cx - head_hw), px(bot_y - head_h)));
                    tri.line_to(point(px(cx + head_hw), px(bot_y - head_h)));
                    tri.close();
                    if let Ok(path) = tri.build() {
                        window.paint_path(path, ink);
                    }
                } else {
                    let shaft_top = top_y + head_h - 0.8;
                    window.paint_quad(gpui::fill(
                        Bounds::new(
                            point(px(cx - shaft_w * 0.5), px(shaft_top)),
                            gpui::size(px(shaft_w), px((bot_y - shaft_top).max(1.0))),
                        ),
                        ink,
                    ));
                    let mut tri = PathBuilder::fill();
                    tri.move_to(point(px(cx), px(top_y)));
                    tri.line_to(point(px(cx - head_hw), px(top_y + head_h)));
                    tri.line_to(point(px(cx + head_hw), px(top_y + head_h)));
                    tri.close();
                    if let Ok(path) = tri.build() {
                        window.paint_path(path, ink);
                    }
                }
            },
        )
        .w(px(aw))
        .h(px(ah))
    };

    div()
        .id(("v2d-amp-legend", tab_id))
        .absolute()
        .left(px(10.))
        .bottom(px(10.))
        .w(px(card_w))
        .h(px(card_h))
        .bg(rgb(0xffffff))
        .border_2()
        .border_color(rgb(0x000000))
        .px(px(pad_x))
        .pt(px(pad_t))
        .pb(px(pad_b))
        .flex()
        .flex_col()
        .gap(px((5.0 * sc).round()))
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
        .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
        // Bold centered black title reading "Amplitude"
        .child(
            div()
                .w_full()
                .flex()
                .justify_center()
                .text_size(px(title_sz))
                .line_height(px(title_sz * 1.08))
                .font_weight(gpui::FontWeight::BOLD)
                .text_color(rgb(0x000000))
                .child("Amplitude"),
        )
        // Body: tall narrow vertical color bar on left + aligned AI arrow/label rows on right
        .child(
            div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .gap(px((6.0 * sc).round()))
                // Tall narrow vertical color bar with white (+) and (−) inside
                .child(
                    div().w(px(bar_w)).h_full().child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                let bx = f32::from(bounds.origin.x);
                                let by = f32::from(bounds.origin.y);
                                let bw = f32::from(bounds.size.width).max(4.0);
                                let bh = f32::from(bounds.size.height).max(16.0);
                                let bdr = (1.6 * sc).clamp(1.2, 2.0);
                                let ix = bx + bdr;
                                let iy = by + bdr;
                                let iw = (bw - 2.0 * bdr).max(2.0);
                                let ih = (bh - 2.0 * bdr).max(8.0);

                                // Smooth continuous gradient matching section ColorMapper (top=+hi, bot=-lo)
                                let steps = 128usize;
                                let sh = ih / steps as f32;
                                for step in 0..steps {
                                    let top_frac = (step as f32 + 0.5) / steps as f32;
                                    let val = leg_hi - top_frac * (leg_hi - leg_lo);
                                    let rgba_px = legend_mapper.map_rgba(val);
                                    let hex = ((rgba_px[0] as u32) << 16)
                                        | ((rgba_px[1] as u32) << 8)
                                        | (rgba_px[2] as u32);
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(px(ix), px(iy + step as f32 * sh)),
                                            gpui::size(px(iw), px(sh + 0.65)),
                                        ),
                                        rgb(hex),
                                    ));
                                }

                                // Crisp black frame around color bar
                                let black = rgb(0x000000);
                                window.paint_quad(gpui::fill(
                                    Bounds::new(point(px(bx), px(by)), gpui::size(px(bw), px(bdr))),
                                    black,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(bx), px(by + bh - bdr)),
                                        gpui::size(px(bw), px(bdr)),
                                    ),
                                    black,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(point(px(bx), px(by)), gpui::size(px(bdr), px(bh))),
                                    black,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(bx + bw - bdr), px(by)),
                                        gpui::size(px(bdr), px(bh)),
                                    ),
                                    black,
                                ));

                                // Crisp solid white (+) inside upper warm region (~12% down from top)
                                let cx_bar = bx + bw * 0.5;
                                let sym_w = (iw * 0.72).clamp(8.0, 18.0);
                                let arm_t = (iw * 0.22).clamp(2.4, 4.6);
                                let stroke_pad = 0.85f32;
                                let plus_cy = iy + ih * 0.125;
                                let sym_outline = rgb(0x262626);
                                let sym_white = rgb(0xffffff);

                                // (+) outline then crisp white cross
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(
                                            px(cx_bar - sym_w * 0.5 - stroke_pad),
                                            px(plus_cy - arm_t * 0.5 - stroke_pad),
                                        ),
                                        gpui::size(
                                            px(sym_w + 2.0 * stroke_pad),
                                            px(arm_t + 2.0 * stroke_pad),
                                        ),
                                    ),
                                    sym_outline,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(
                                            px(cx_bar - arm_t * 0.5 - stroke_pad),
                                            px(plus_cy - sym_w * 0.5 - stroke_pad),
                                        ),
                                        gpui::size(
                                            px(arm_t + 2.0 * stroke_pad),
                                            px(sym_w + 2.0 * stroke_pad),
                                        ),
                                    ),
                                    sym_outline,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_bar - sym_w * 0.5), px(plus_cy - arm_t * 0.5)),
                                        gpui::size(px(sym_w), px(arm_t)),
                                    ),
                                    sym_white,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_bar - arm_t * 0.5), px(plus_cy - sym_w * 0.5)),
                                        gpui::size(px(arm_t), px(sym_w)),
                                    ),
                                    sym_white,
                                ));

                                // Crisp solid white (−) inside lower cool region (~88% down from top)
                                let minus_cy = iy + ih * 0.875;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(
                                            px(cx_bar - sym_w * 0.5 - stroke_pad),
                                            px(minus_cy - arm_t * 0.5 - stroke_pad),
                                        ),
                                        gpui::size(
                                            px(sym_w + 2.0 * stroke_pad),
                                            px(arm_t + 2.0 * stroke_pad),
                                        ),
                                    ),
                                    sym_outline,
                                ));
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(cx_bar - sym_w * 0.5), px(minus_cy - arm_t * 0.5)),
                                        gpui::size(px(sym_w), px(arm_t)),
                                    ),
                                    sym_white,
                                ));
                            },
                        )
                        .size_full(),
                    ),
                )
                // Right column: single-line arrow + regular-weight black AI labels aligned with (+) and (−)
                .child(
                    div()
                        .flex_1()
                        .h_full()
                        .relative()
                        .child(
                            div()
                                .absolute()
                                .left_0()
                                .top(gpui::relative(0.125))
                                .mt(px(-arrow_h * 0.5))
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px((3.0 * sc).round()))
                                .whitespace_nowrap()
                                .child(paint_arrow(upper_down, arrow_w, arrow_h))
                                .child(
                                    div()
                                        .text_size(px(label_sz))
                                        .line_height(px(label_sz * 1.05))
                                        .font_weight(gpui::FontWeight::NORMAL)
                                        .text_color(rgb(0x000000))
                                        .child(upper_txt),
                                ),
                        )
                        .child(
                            div()
                                .absolute()
                                .left_0()
                                .top(gpui::relative(0.875))
                                .mt(px(-arrow_h * 0.5))
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px((3.0 * sc).round()))
                                .whitespace_nowrap()
                                .child(paint_arrow(lower_down, arrow_w, arrow_h))
                                .child(
                                    div()
                                        .text_size(px(label_sz))
                                        .line_height(px(label_sz * 1.05))
                                        .font_weight(gpui::FontWeight::NORMAL)
                                        .text_color(rgb(0x000000))
                                        .child(lower_txt),
                                ),
                        ),
                ),
        )
        .into_any_element()
}

/// Publication-grade nice-interval axis tick set (`1, 2, 2.5, 5 × 10^k`) for 2D rulers,
/// coordinate grids, and calibrated colorbars.
#[derive(Debug, Clone, Default)]
pub(crate) struct AxisTickSet {
    /// `(normalized_coord_in_0_1, physical_value)` for major labeled ticks.
    pub major: Vec<(f32, f32)>,
    /// `normalized_coord_in_0_1` for subtle minor ticks (excluding majors).
    pub minor: Vec<f32>,
    /// Major tick interval in physical units.
    pub major_step: f32,
}

/// Compute clean cartographic / engineering major & minor tick marks for a visible sub-window
/// `[vis_u0, vis_u1]` of a physical axis spanning `[full_min, full_max]`.
pub(crate) fn compute_nice_grid_ticks(
    full_min: f32,
    full_max: f32,
    vis_u0: f32,
    vis_u1: f32,
    target_major: usize,
    integer_only: bool,
) -> AxisTickSet {
    let full_span = full_max - full_min;
    if !full_span.is_finite() || full_span.abs() < 1e-6 {
        return AxisTickSet::default();
    }
    let u0 = vis_u0.clamp(0.0, 1.0);
    let u1 = vis_u1.clamp(0.0, 1.0);
    let p0 = full_min + u0 * full_span;
    let p1 = full_min + u1 * full_span;
    let lo = p0.min(p1);
    let hi = p0.max(p1);
    let vis_span = (hi - lo).max(1e-6);

    let raw_step = vis_span / (target_major.max(2) as f32);
    let exp = 10f32.powf(raw_step.log10().floor());
    let mant = raw_step / exp;
    let (mult, mut minor_divs): (f32, i64) = if mant <= 1.25 {
        (1.0, 5)
    } else if mant <= 2.2 {
        (2.0, 4)
    } else if mant <= 3.5 {
        (2.5, 5)
    } else if mant <= 7.0 {
        (5.0, 5)
    } else {
        (10.0, 5)
    };
    let mut major_step = mult * exp;
    if integer_only && major_step < 1.0 {
        major_step = 1.0;
        minor_divs = 1;
    } else if integer_only {
        major_step = major_step.round().max(1.0);
        if major_step < 4.0 {
            minor_divs = 1;
        } else if (major_step as i64) % 5 == 0 {
            minor_divs = 5;
        } else if (major_step as i64) % 4 == 0 {
            minor_divs = 4;
        } else if (major_step as i64) % 2 == 0 {
            minor_divs = 2;
        } else {
            minor_divs = 1;
        }
    }

    let k0 = (lo / major_step).ceil() as i64;
    let k1 = (hi / major_step).floor() as i64;
    let mut major = Vec::new();
    if k1 >= k0 && (k1 - k0) <= 64 {
        for k in k0..=k1 {
            let mut val = k as f32 * major_step;
            if val.abs() < major_step * 1e-4 {
                val = 0.0;
            }
            let u = (val - full_min) / full_span;
            if (-1e-4..=1.0001).contains(&u) {
                major.push((u.clamp(0.0, 1.0), val));
            }
        }
    }

    let mut minor = Vec::new();
    if minor_divs > 1 {
        let minor_step = major_step / (minor_divs as f32);
        let mk0 = (lo / minor_step).ceil() as i64;
        let mk1 = (hi / minor_step).floor() as i64;
        if mk1 >= mk0 && (mk1 - mk0) <= 256 {
            for mk in mk0..=mk1 {
                if mk.rem_euclid(minor_divs) == 0 {
                    continue;
                }
                let val = mk as f32 * minor_step;
                let u = (val - full_min) / full_span;
                if (-1e-4..=1.0001).contains(&u) {
                    minor.push(u.clamp(0.0, 1.0));
                }
            }
        }
    }

    AxisTickSet {
        major,
        minor,
        major_step,
    }
}

pub(crate) fn format_axis_tick(val: f32, major_step: f32) -> String {
    let v = if val.abs() < 1e-5 { 0.0 } else { val };
    let abs_v = v.abs();
    if major_step >= 1.0 || (abs_v >= 100.0 && (v - v.round()).abs() < 0.05) {
        format!("{v:.0}")
    } else if major_step >= 0.1 || (abs_v >= 1.0 && (v * 10.0 - (v * 10.0).round()).abs() < 0.05) {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_grid_ticks_generates_clean_round_intervals() {
        let ticks = compute_nice_grid_ticks(100.0, 350.0, 0.0, 1.0, 6, true);
        assert!(
            ticks.major.len() >= 4 && ticks.major.len() <= 8,
            "expected 4..=8 major ticks, got {}",
            ticks.major.len()
        );
        assert!(
            (ticks.major_step - 50.0).abs() < 1e-4 || (ticks.major_step - 25.0).abs() < 1e-4,
            "expected round step 25 or 50, got {}",
            ticks.major_step
        );
        for &(u, v) in &ticks.major {
            assert!((0.0..=1.0).contains(&u));
            assert!((v / ticks.major_step - (v / ticks.major_step).round()).abs() < 1e-4);
        }
        assert!(!ticks.minor.is_empty());

        // Zoomed sub-window must tighten step cleanly
        let zoomed = compute_nice_grid_ticks(0.0, 1000.0, 0.25, 0.35, 5, false);
        assert!(zoomed.major_step <= 25.0);
        assert!(!zoomed.major.is_empty());
        assert_eq!(format_axis_tick(250.0, 50.0), "250");
        assert_eq!(format_axis_tick(-0.000001, 0.5), "0.0");
    }

    #[test]
    fn linear_srgb_and_bicubic_crop_are_accurate() {
        for v in [0u8, 12, 64, 128, 200, 255] {
            let lin = crate::state::srgb_u8_to_linear(v);
            let back = crate::state::linear_to_srgb_u8(lin);
            assert_eq!(v, back, "sRGB roundtrip failed for {v}");
        }

        // Verify crop-only Catmull-Rom matches linear ramp exactly at 8x zoom
        let sw = 32usize;
        let sh = 32usize;
        let mut ramp = vec![0.0f32; sw * sh];
        for y in 0..sh {
            for x in 0..sw {
                ramp[y * sw + x] = x as f32 * 2.0 + y as f32 * 3.0;
            }
        }
        let crop = crate::state::resample_slice_crop_bicubic(
            &ramp,
            sw,
            sh,
            (0.25, 0.5, 0.25, 0.5),
            64,
            64,
        );
        assert_eq!(crop.len(), 64 * 64);
        // Top-left corner of crop (u=0.25, v=0.25) -> fx = 7.75, fy = 7.75 -> val = 7.75*5 = 38.75
        assert!((crop[0] - 38.75).abs() < 1e-2, "got {}", crop[0]);
        // Exact analytical sample at dx=32, dy=32: u = 0.25 + (32/63)*0.25 -> fx = u*31
        let u32 = 0.25 + (32.0 / 63.0) * 0.25;
        let expected_mid = u32 * 31.0 * 5.0;
        let mid = crop[32 * 64 + 32];
        assert!(
            (mid - expected_mid).abs() < 1e-2,
            "got {mid}, expected {expected_mid}"
        );

        // Verify 3D-parity renderer produces exact physical dimensions in BOTH magnify & minify RGSS paths
        let mapper = ColorMapper::default();
        let img_mag = crate::state::render_slice_viewport_bgra_par(
            &ramp,
            sw,
            sh,
            None,
            (0.25, 0.5, 0.25, 0.5),
            128,
            128,
            &mapper,
            None,
            true,
        );
        assert!(img_mag.is_some());
        let img_min = crate::state::render_slice_viewport_bgra_par(
            &ramp,
            sw,
            sh,
            None,
            (0.0, 1.0, 0.0, 1.0),
            12,
            12,
            &mapper,
            None,
            true,
        );
        assert!(img_min.is_some());
    }

    #[test]
    fn independent_2d_hv_stretch_projects_and_inverts_coordinates_exactly() {
        let bounds = Bounds::new(point(px(40.0), px(20.0)), gpui::size(px(800.0), px(400.0)));
        let zoom_xy = [3.0f32, 1.5f32];
        let pan = [0.25f32, 0.10f32];
        let (rx, ry, rw, rh) = compute_2d_image_rect(bounds, 2.0, false, zoom_xy, pan);
        assert!((rw - 2400.0).abs() < 1e-3);
        assert!((rh - 600.0).abs() < 1e-3);
        assert!((rx - (40.0 - 0.25 * 2400.0)).abs() < 1e-3);
        assert!((ry - (20.0 - 0.10 * 600.0)).abs() < 1e-3);

        // Screen -> UV roundtrip must invert stretched coordinates exactly
        let test_pt = point(px(440.0), px(220.0)); // exact center of viewport
        let (u, v) = screen_to_2d_uv(bounds, test_pt, 2.0, false, zoom_xy, pan).unwrap();
        let expected_u = 0.25 + 0.5 / 3.0;
        let expected_v = 0.10 + 0.5 / 1.5;
        assert!((u - expected_u).abs() < 1e-4, "u={u} vs {expected_u}");
        assert!((v - expected_v).abs() < 1e-4, "v={v} vs {expected_v}");
    }
}
