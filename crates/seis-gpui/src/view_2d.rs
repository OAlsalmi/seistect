use std::sync::Arc;

use gpui::{
    AnyElement, Bounds, Context, Corners, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Pixels, RenderImage,
    ScrollDelta, ScrollWheelEvent, Styled, Window, canvas, div, point, px, rgb, rgba,
};
use image::RgbaImage;
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, TrcKeyZSampling};
use seis_interp::{
    HorizonAttrMode, HorizonAttributeMap, RgtUnitsMode, chain_2d_segments, compute_isopach,
    detect_rgt_is_physical, extract_horizon_attribute, extract_horizon_level_contours,
    extract_horizon_rgb_probe, extract_horizon_structure_map, extract_proportional_stratal_slice,
    extract_stratal_rgb_probe,
};
use seis_io::{DEFAULT_BRICK_DIM, extract_random_line};

use crate::flattener_ui::FlattenDisplayMode;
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
        let (
            tab_id,
            axis,
            show_wiggles_raw,
            show_overlays,
            well_composite,
            map_mode,
            zoom_2d,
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
                    if is_map { t.map_mode } else { Map2DMode::ZSlice },
                    t.zoom_2d.clamp(1.0, 16.0),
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
                Map2DMode::ZSlice,
                1.0,
                [0.0, 0.0],
                is_map,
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
            self.ensure_map_attr_image(tab_id as u64, map_mode, window)
        } else if show_zslice_bg {
            self.ensure_section_2d_image_for(axis, window, cx)
        } else {
            None
        };

        let survey = self.volume.survey().clone();
        let idx = self.slice_index(axis);
        let tab_map_summary = self
            .tab_caches
            .get(&(tab_id as u64))
            .map(|c| c.map_attr_summary.clone())
            .unwrap_or_default();
        let title = if well_composite {
            format!("Well Composite ({} wells)", checked_wells_for_comp.len())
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
            let active = !well_composite && axis == target;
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
                Map2DMode::HorizonStructure,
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
                        .id(("map-mode-btn", (tab_id << 4) | mi))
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

        let mut right_controls = div().flex().items_center().gap(px(5.));
        right_controls = right_controls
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
                    .bg(if zoom_2d > 1.01 {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if zoom_2d > 1.01 {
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
            .child(left_controls)
            .child(right_controls);

        // Per-pane persistent bounds so two 2D tiles side-by-side each hit-test and align overlays accurately!
        let bounds_cell = self.tab_cache_mut(tab_id as u64).viewport_bounds.clone();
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

        // Precompute visible horizon polylines (vertical sections), continuous Z-level intersection
        // curves (Z-Slice), and Marching-Squares elevation contours + labels (2D Horizon Maps!)
        let mut horizon_paths: Vec<(u32, Vec<Option<(f32, f32)>>)> = Vec::new();
        let mut map_z_horizon_curves: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        let mut map_contour_polylines: Vec<(bool, Vec<(f32, f32)>)> = Vec::new();
        let mut map_contour_labels: Vec<(f32, f32, bool, String)> = Vec::new();
        let contour_opacity = self.contour_opacity.clamp(0.0, 1.0);
        let show_z_horizon_curves =
            !is_map || matches!(map_mode, Map2DMode::ZSlice | Map2DMode::SpectralRgb);
        let show_map_elev_contours = is_map
            && self.show_horizon_contours
            && !matches!(map_mode, Map2DMode::ZSlice | Map2DMode::SpectralRgb);
        let max_tear = self.tracker_cfg.max_fault_tear_samples;
        let contour_lbl_mode = self.contour_label_mode;

        if show_overlays && !well_composite {
            if show_map_elev_contours
                && let Some(cset) = self.ensure_active_horizon_contours()
            {
                for pl in &cset.polylines {
                    let uv_pts: Vec<(f32, f32)> = pl
                        .points
                        .iter()
                        .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                        .collect();
                    if uv_pts.len() >= 2 {
                        map_contour_polylines.push((pl.is_major, uv_pts));
                    }
                }
                if contour_lbl_mode != crate::state::ContourLabelMode::Off {
                    let major_only = contour_lbl_mode == crate::state::ContourLabelMode::MajorOnly;
                    let mut placed_uv: Vec<(f32, f32)> = Vec::new();
                    for lb in &cset.labels {
                        if major_only && !lb.is_major {
                            continue;
                        }
                        if placed_uv.len() >= 48 {
                            break;
                        }
                        let u = lb.grid_pos[1] / n_xl_m1;
                        let v = lb.grid_pos[0] / n_il_m1;
                        let min_d = if lb.is_major { 0.085 } else { 0.062 };
                        if (0.03..=0.95).contains(&u)
                            && (0.03..=0.95).contains(&v)
                            && placed_uv
                                .iter()
                                .all(|&(pu, pv)| (pu - u).hypot(pv - v) >= min_d)
                        {
                            placed_uv.push((u, v));
                            let lbl = if lb.is_major {
                                lb.text_with_unit.clone()
                            } else {
                                lb.text.clone()
                            };
                            map_contour_labels.push((u, v, lb.is_major, lbl));
                        }
                    }
                }
            }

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
                    SliceAxis::ZSlice if show_z_horizon_curves => {
                        // Crisp Marching-Squares iso-contour where this horizon cuts the current Z-slice
                        for chain in extract_horizon_level_contours(h, self.z_idx as f32, max_tear) {
                            if chain.len() >= 2 {
                                let uv: Vec<(f32, f32)> = chain
                                    .into_iter()
                                    .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                    .collect();
                                map_z_horizon_curves.push((col, uv));
                            }
                        }
                    }
                    SliceAxis::ZSlice => {}
                }
            }
        }

        // Precompute high-visibility 2D fault intersections, picked sticks, control nodes, heave
        // polygons, and name labels across ALL axes (Inline, Crossline, Z-Slice, and Horizon Maps)!
        let mut fault_lines: Vec<(u32, bool, Vec<(f32, f32)>)> = Vec::new();
        let mut fault_heave_polys: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        let mut fault_nodes: Vec<(u32, bool, f32, f32)> = Vec::new();
        let mut fault_labels: Vec<(u32, bool, f32, f32, String)> = Vec::new();
        if show_overlays && !well_composite {
            let active_hor = self.horizons.get(self.active_horizon);
            let active_fi = self.active_fault;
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
                            fault_lines.push((col, is_active_flt, trace));
                        }
                        if cutoff.heave_polygon.len() >= 3 {
                            let poly_uv: Vec<(f32, f32)> = cutoff
                                .heave_polygon
                                .iter()
                                .map(|p| (p[1] / n_xl_m1, p[0] / n_il_m1))
                                .collect();
                            fault_heave_polys.push((col, poly_uv));
                        }
                    }
                } else if let Some(mesh) = flt.build_grid_mesh(8, 24)
                    && mesh.cols >= 2
                {
                    let segs_uv: Vec<([f32; 2], [f32; 2])> = match axis {
                        SliceAxis::Inline => mesh
                            .slice_at_inline(idx as f32)
                            .into_iter()
                            .map(|(a, b)| ([a[0] / n_xl_m1, a[1] / n_z_m1], [b[0] / n_xl_m1, b[1] / n_z_m1]))
                            .collect(),
                        SliceAxis::Crossline => mesh
                            .slice_at_crossline(idx as f32)
                            .into_iter()
                            .map(|(a, b)| ([a[0] / n_il_m1, a[1] / n_z_m1], [b[0] / n_il_m1, b[1] / n_z_m1]))
                            .collect(),
                        SliceAxis::ZSlice => mesh
                            .slice_at_z(idx as f32)
                            .into_iter()
                            .map(|(a, b)| ([a[1] / n_xl_m1, a[0] / n_il_m1], [b[1] / n_xl_m1, b[0] / n_il_m1]))
                            .collect(),
                    };
                    for chain in chain_2d_segments(&segs_uv, 0.015) {
                        if chain.len() >= 2 {
                            let uv_chain: Vec<(f32, f32)> =
                                chain.into_iter().map(|p| (p[0], p[1])).collect();
                            if label_anchor.is_none() {
                                label_anchor = Some(uv_chain[uv_chain.len() / 2]);
                            }
                            fault_lines.push((col, is_active_flt, uv_chain));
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
                            fault_nodes.push((col, is_active_flt, u, v));
                            seg.push((u, v));
                        }
                    }
                    if seg.len() >= 2 {
                        if label_anchor.is_none() {
                            label_anchor = Some(seg[0]);
                        }
                        fault_lines.push((col, is_active_flt, seg));
                    } else if seg.len() == 1 && label_anchor.is_none() {
                        label_anchor = Some(seg[0]);
                    }
                }

                if let Some((lu, lv)) = label_anchor {
                    fault_labels.push((col, is_active_flt, lu, lv, flt.name.clone()));
                }
            }
        }

        // Precompute nearby wells & point sets (plus wellhead / pierce rings + names on 2D Maps!)
        let mut well_paths: Vec<(u32, Vec<(f32, f32)>)> = Vec::new();
        let mut map_well_pins: Vec<(u32, f32, f32, String)> = Vec::new();
        let mut point_markers: Vec<(u32, f32, f32)> = Vec::new();
        if show_overlays && !well_composite {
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

        // Precompute sliced 2D Geobody footprints (Salt Diapirs, Gas Shows, Chimneys, Channels)
        // obeying live `HighlightState` spotlighting & dimming so 3D bodies appear crisply in 2D!
        let mut geobody_2d_cells: Vec<(u32, u8, f32, f32, Vec<(f32, f32)>)> = Vec::new();
        if show_overlays && !well_composite {
            let spotlight = self.highlight.is_spotlight_active();
            let (u_den, v_den) = match axis {
                SliceAxis::Inline => (n_xl_m1, n_z_m1),
                SliceAxis::Crossline => (n_il_m1, n_z_m1),
                SliceAxis::ZSlice => (n_xl_m1, n_il_m1),
            };
            let cell_du = (1.0 / u_den.max(1.0)).max(0.004);
            let cell_dv = (1.0 / v_den.max(1.0)).max(0.004);
            for (g_i, gb) in self.geobodies.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.geobodies.get(g_i).copied())
                    .unwrap_or(gb.visible);
                if !vis || gb.voxels.is_empty() {
                    continue;
                }
                let cells = gb.slice_footprint_cells(axis, idx, 1);
                if cells.is_empty() {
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
                let (col, alpha_u8) = match hl_vis {
                    seis_interp::HighlightVisual::Highlighted(_) => (rgba_f32_to_hex(gb.color), 0xb8u8),
                    seis_interp::HighlightVisual::Dimmed(_) => (rgba_f32_to_hex(gb.color), 0x26u8),
                    seis_interp::HighlightVisual::Normal => (rgba_f32_to_hex(gb.color), 0x72u8),
                };
                let stride = (cells.len() / 2400).max(1);
                let mut uvs = Vec::with_capacity(cells.len() / stride + 1);
                for &[cu, cv] in cells.iter().step_by(stride) {
                    let (u, v) = match axis {
                        SliceAxis::ZSlice => (cv as f32 / n_xl_m1, cu as f32 / n_il_m1),
                        _ => (cu as f32 / u_den, cv as f32 / v_den),
                    };
                    uvs.push((u, v));
                }
                geobody_2d_cells.push((col, alpha_u8, cell_du, cell_dv, uvs));
            }
        }

        // Precompute 2D ROI boxes & floating callout badges for all visible GeologicalStructures
        let mut structure_2d_boxes: Vec<(u32, bool, u8, f32, f32, f32, f32)> = Vec::new();
        let mut structure_2d_badges: Vec<(usize, String, String, u32, bool, f32, f32)> = Vec::new();
        if show_overlays && !well_composite {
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
                // Only paint ROI frame when spotlighted or for non-horizon localized structures
                if is_hl || !st.kind.eq_ignore_ascii_case("Horizon") {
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

        // Precompute visible Polygon3D overlays (all polygons projected in plan-view on Map/ZSlice,
        // or vertices near the current Inline/Crossline section).
        let mut polygon_overlays: Vec<(u32, bool, bool, Vec<(f32, f32)>, String)> = Vec::new();
        if show_overlays && !well_composite {
            for (p_i, poly) in self.polygons.iter().enumerate() {
                let vis = tab_vis
                    .as_ref()
                    .and_then(|v| v.polygons.get(p_i).copied())
                    .unwrap_or(poly.visible);
                if !vis || poly.vertices.is_empty() {
                    continue;
                }
                let col = rgba_f32_to_hex(poly.color);
                let mut pts = Vec::with_capacity(poly.vertices.len());
                if axis == SliceAxis::ZSlice {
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
                    polygon_overlays.push((col, poly.closed, poly.filled, pts, poly.name.clone()));
                }
            }
        }

        // Precompute 2D projection of the selected surface-interpretation grid region
        let grid_box_uv: Option<(f32, f32, f32, f32, usize, usize)> = if !well_composite
            && (self.show_interp_grid_box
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

        // Natural data aspect ratio for 1:1 mode
        let natural_aspect = if well_composite {
            (self.well_section_trace_coords.len().max(1) as f32) / (survey.n_z().max(1) as f32)
        } else {
            match axis {
                SliceAxis::Inline => survey.n_xl().max(1) as f32 / survey.n_z().max(1) as f32,
                SliceAxis::Crossline => survey.n_il().max(1) as f32 / survey.n_z().max(1) as f32,
                SliceAxis::ZSlice => survey.n_xl().max(1) as f32 / survey.n_il().max(1) as f32,
            }
        };

        // Visible normalized window [u0..u1, v0..v1] + letterbox offsets matching `compute_2d_image_rect`
        let inv_z = 1.0 / zoom_2d;
        let u0 = pan_2d[0].clamp(0.0, 1.0 - inv_z);
        let u1 = (u0 + inv_z).min(1.0);
        let v0 = pan_2d[1].clamp(0.0, 1.0 - inv_z);
        let v1 = (v0 + inv_z).min(1.0);

        let prev_bounds = bounds_cell.get();
        let prev_bw = f32::from(prev_bounds.size.width);
        let prev_bh = f32::from(prev_bounds.size.height);
        let (lb_left, lb_right, lb_top, lb_bottom, axis_u0, axis_u1, axis_v0, axis_v1, rect_mapping) =
            if prev_bw > 10.0 && prev_bh > 10.0 {
                let (rx, ry, rw, rh) = compute_2d_image_rect(
                    prev_bounds,
                    natural_aspect,
                    fit_aspect_2d,
                    zoom_2d,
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

        let (x_axis_lbl, x_min, x_max) = if well_composite {
            (
                "Trace",
                0.0f32,
                self.well_section_trace_coords.len().saturating_sub(1) as f32,
            )
        } else {
            match axis {
                SliceAxis::Inline | SliceAxis::ZSlice => (
                    "XL",
                    survey.crossline.start as f32,
                    survey.crossline.stop as f32,
                ),
                SliceAxis::Crossline => ("IL", survey.inline.start as f32, survey.inline.stop as f32),
            }
        };
        let (y_axis_lbl, y_min, y_max) = match axis {
            SliceAxis::ZSlice if !well_composite => {
                ("IL", survey.inline.start as f32, survey.inline.stop as f32)
            }
            _ => (
                survey.z_domain.unit_label(),
                survey.z.start,
                survey.z.stop(),
            ),
        };

        let top_axis_bar = {
            let mut row = div()
                .h(px(18.))
                .w_full()
                .pl(px(46.0 + lb_left))
                .pr(px(44.0 + lb_right))
                .bg(c(0x0d1119))
                .border_b_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .justify_between()
                .text_size(px(9.5))
                .text_color(c(TEXT_MUTED));
            for i in 0..5 {
                let f = i as f32 / 4.0;
                let u = axis_u0 + f * (axis_u1 - axis_u0);
                let val = x_min + u * (x_max - x_min);
                let txt = if i == 0 {
                    format!("{x_axis_lbl} {val:.0}")
                } else {
                    format!("{val:.0}")
                };
                row = row.child(div().child(txt));
            }
            row
        };

        let left_axis_bar = {
            let mut col = div()
                .w(px(46.))
                .h_full()
                .pt(px(4.0 + lb_top))
                .pb(px(4.0 + lb_bottom))
                .px(px(3.))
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
                let f = i as f32 / 4.0;
                let v = axis_v0 + f * (axis_v1 - axis_v0);
                let val = y_min + v * (y_max - y_min);
                let txt = if i == 0 {
                    format!("{val:.0} {y_axis_lbl}")
                } else {
                    format!("{val:.0}")
                };
                col = col.child(div().child(txt));
            }
            col
        };

        // Active colorbar legend (matches actual displayed mapper or R/G/B bands!)
        let is_rgb_map = is_map && matches!(map_mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb);
        let active_cbar_mapper = if is_map
            && !is_rgb_map
            && map_mode != Map2DMode::ZSlice
            && let Some(cache) = self.tab_caches.get(&(tab_id as u64))
            && let Some((_, _, _, ref m, _)) = cache.map_attr_values
        {
            m.clone()
        } else {
            self.primary_mapper.clone()
        };
        let (cbar_lo, cbar_hi) = active_cbar_mapper.effective_range();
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
                .w(px(44.))
                .h_full()
                .py(px(8.))
                .px(px(3.))
                .bg(c(0x0d1119))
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
            let mut strips = div()
                .flex_1()
                .w(px(12.))
                .rounded(px(3.))
                .overflow_hidden()
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col();
            for step in 0..24 {
                let t = 1.0 - (step as f32 / 23.0);
                let v = cbar_lo + t * (cbar_hi - cbar_lo);
                let rgba_px = active_cbar_mapper.map_rgba(v);
                let hex = ((rgba_px[0] as u32) << 16)
                    | ((rgba_px[1] as u32) << 8)
                    | (rgba_px[2] as u32);
                strips = strips.child(div().flex_1().w_full().bg(rgb(hex)));
            }
            div()
                .w(px(44.))
                .h_full()
                .py(px(5.))
                .px(px(3.))
                .bg(c(0x0d1119))
                .border_l_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .items_center()
                .justify_between()
                .gap(px(3.))
                .child(div().text_size(px(8.5)).text_color(c(TEXT_SECONDARY)).child(format!("{cbar_hi:.2}")))
                .child(strips)
                .child(div().text_size(px(8.5)).text_color(c(TEXT_SECONDARY)).child(format!("{cbar_lo:.2}")))
        };

        // Footer probe readout
        let probe_val_label = if is_map && map_mode != Map2DMode::ZSlice && !is_rgb_map {
            map_mode.label()
        } else {
            "Amp"
        };
        let probe = if let Some((il_f, xl_f, z_f, val)) = self.section_2d_hover {
            format!(
                "IL {:.0}  ·  XL {:.0}  ·  Z {:.1} {}  ·  {probe_val_label} {:+.3}   |   Click: Jump · Scroll: Step · Ctrl+Scroll: Zoom · R-Drag: Pan",
                survey.inline.start as f32 + il_f * survey.inline.step as f32,
                survey.crossline.start as f32 + xl_f * survey.crossline.step as f32,
                survey.z.start + z_f * survey.z.step,
                survey.z_domain.unit_label(),
                val
            )
        } else {
            format!(
                "2D {} View  ·  {}   |   Click: Jump · Scroll: Step · Ctrl+Scroll: Zoom · R-Drag: Pan",
                if well_composite { "Well Composite" } else { axis.label() },
                self.primary_attrib.display_name()
            )
        };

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
                if ev.modifiers.control || ev.modifiers.platform || ev.modifiers.shift {
                    // Zoom-to-cursor!
                    let b = bounds_scroll.get();
                    if let Some((u, v)) =
                        screen_to_2d_uv(b, ev.position, natural_aspect, fit_aspect_2d, zoom_2d, pan_2d)
                    {
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx) {
                            let factor = if dy_px > 0.0 { 1.18 } else { 1.0 / 1.18 };
                            let new_zoom = (tab.zoom_2d * factor).clamp(1.0, 16.0);
                            let old_span = 1.0 / tab.zoom_2d;
                            let new_span = 1.0 / new_zoom;
                            let rel_u = ((u - tab.pan_2d[0]) / old_span).clamp(0.0, 1.0);
                            let rel_v = ((v - tab.pan_2d[1]) / old_span).clamp(0.0, 1.0);
                            tab.zoom_2d = new_zoom;
                            tab.pan_2d[0] = (u - rel_u * new_span).clamp(0.0, (1.0 - new_span).max(0.0));
                            tab.pan_2d[1] = (v - rel_v * new_span).clamp(0.0, (1.0 - new_span).max(0.0));
                        }
                        cx.notify();
                    }
                    return;
                }
                // Trackpad-friendly slice step accumulator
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
                            zoom_2d,
                            pan_2d,
                        ) && let Some((il_f, xl_f, z_f)) =
                            this.uv_to_2d_grid(axis, well_composite, u, v)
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
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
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
                // Handle Right / Middle drag panning when zoomed in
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
                        if let Some(tab) = this.viz_tabs.get_mut(tab_idx)
                            && tab.zoom_2d > 1.01
                        {
                            let span = 1.0 / tab.zoom_2d;
                            tab.pan_2d[0] = (tab.pan_2d[0] - (dx / bw) * span)
                                .clamp(0.0, (1.0 - span).max(0.0));
                            tab.pan_2d[1] = (tab.pan_2d[1] - (dy / bh) * span)
                                .clamp(0.0, (1.0 - span).max(0.0));
                            cx.notify();
                        }
                        return;
                    }
                } else if this.pan_2d_last_pos.is_some() {
                    this.pan_2d_last_pos = None;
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
                            zoom_2d,
                            pan_2d,
                        )
                        && let Some((il1, xl1, z1)) =
                            this.uv_to_2d_grid(axis, well_composite, u, v)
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
                    zoom_2d,
                    pan_2d,
                ) && let Some((il_f, xl_f, z_f)) =
                    this.uv_to_2d_grid(axis, well_composite, u, v)
                {
                    let s = this.volume.survey();
                    let il = (il_f.round() as usize).min(s.n_il().saturating_sub(1));
                    let xl = (xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
                    let z = (z_f.round() as usize).min(s.n_z().saturating_sub(1));
                    let val = if is_map
                        && map_mode != Map2DMode::ZSlice
                        && !is_rgb_map
                        && let Some((mn_il, mn_xl, ref mvals, _, _)) = this.map_attr_values
                    {
                        mvals
                            .get(il.min(mn_il.saturating_sub(1)) * mn_xl + xl.min(mn_xl.saturating_sub(1)))
                            .copied()
                            .unwrap_or(0.0)
                    } else if well_composite {
                        this.volume.read_trace(il, xl).get(z).copied().unwrap_or(0.0)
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
                        cx.notify();
                    }
                }
            }))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _, cx| {
                    this.focus_viz_tab(tab_idx);
                    let Some((u, v)) = screen_to_2d_uv(
                        bounds_down.get(),
                        ev.position,
                        natural_aspect,
                        fit_aspect_2d,
                        zoom_2d,
                        pan_2d,
                    ) else {
                        return;
                    };
                    let Some((il_f, xl_f, z_f)) = this.uv_to_2d_grid(axis, well_composite, u, v)
                    else {
                        return;
                    };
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
            .child(
                canvas(
                    move |bounds, _, _| {
                        bounds_cell.set(bounds);
                    },
                    move |bounds, _, window, _| {
                        let (rx, ry, rw, rh) = compute_2d_image_rect(
                            bounds,
                            natural_aspect,
                            fit_aspect_2d,
                            zoom_2d,
                            pan_2d,
                        );
                        let img_bounds = Bounds::new(
                            point(px(rx), px(ry)),
                            gpui::size(px(rw), px(rh)),
                        );
                        if let Some(ri) = img.clone() {
                            let _ = window.paint_image(
                                img_bounds,
                                Corners::all(px(0.)),
                                ri,
                                0,
                                false,
                            );
                        }

                        let ox = rx;
                        let oy = ry;
                        let w = rw.max(1.0);
                        let h = rh.max(1.0);

                        // Optional seismic wiggle traces drawn over color density
                        if show_wiggles
                            && !well_composite
                            && active_slice.width >= 2
                            && active_slice.height >= 2
                        {
                            let step_x = (active_slice.width / 36).max(1);
                            let trace_dx = (w / active_slice.width as f32) * step_x as f32;
                            let amp_px = trace_dx * 0.48;
                            let step_y = (active_slice.height / 140).max(1);

                            for col_i in (0..active_slice.width).step_by(step_x) {
                                let base_x =
                                    ox + (col_i as f32 / (active_slice.width - 1) as f32) * w;
                                let mut pb = PathBuilder::stroke(px(1.0));
                                let mut started = false;
                                for row_i in (0..active_slice.height).step_by(step_y) {
                                    let v =
                                        active_slice.values[row_i * active_slice.width + col_i];
                                    let norm = ((v - clip_lo) / clip_span) * 2.0 - 1.0;
                                    let px_x =
                                        (base_x + norm.clamp(-1.3, 1.3) * amp_px).clamp(ox, ox + w);
                                    let px_y =
                                        oy + (row_i as f32 / (active_slice.height - 1) as f32) * h;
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

                        if !well_composite {
                            // Intersection crosshairs (where the orthogonal slices cross this 2D window)
                            let cx_x = ox + cross_u.clamp(0.0, 1.0) * w;
                            let cx_y = oy + cross_v.clamp(0.0, 1.0) * h;
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(cx_x), px(oy)),
                                    gpui::size(px(1.2), px(h)),
                                ),
                                c(cross_u_col),
                            ));
                            window.paint_quad(gpui::fill(
                                Bounds::new(
                                    point(px(ox), px(cx_y)),
                                    gpui::size(px(w), px(1.2)),
                                ),
                                c(cross_v_col),
                            ));
                        }

                        // 2D Horizon Map Elevation Contours (minor + bold major index contours)
                        if !map_contour_polylines.is_empty() && contour_opacity > 0.01 {
                            let minor_a = ((contour_opacity * 0.68).clamp(0.10, 0.82) * 255.0).round() as u32;
                            let major_a = ((contour_opacity * 0.96).clamp(0.25, 0.96) * 255.0).round() as u32;
                            let halo_a = ((contour_opacity * 0.28).clamp(0.06, 0.36) * 255.0).round() as u32;
                            let minor_col = rgba(0x070a1000 | minor_a);
                            let major_col = rgba(0x05070c00 | major_a);
                            let major_halo = rgba(0xffffff00 | halo_a);

                            for (is_major, seg) in &map_contour_polylines {
                                if *is_major {
                                    // Subtle pale halo + crisp bold dark ink for major index contours
                                    let mut hpb = PathBuilder::stroke(px(3.2));
                                    let mut pb = PathBuilder::stroke(px(1.9));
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
                                        window.paint_path(path, major_halo);
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, major_col);
                                    }
                                } else {
                                    let mut pb = PathBuilder::stroke(px(1.05));
                                    for (i, &(u, v)) in seg.iter().enumerate() {
                                        let p = point(px(ox + u * w), px(oy + v * h));
                                        if i == 0 {
                                            pb.move_to(p);
                                        } else {
                                            pb.line_to(p);
                                        }
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, minor_col);
                                    }
                                }
                            }
                        }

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

                        // 2D Map Fault Heave Polygons (subtle translucent fill + crisp hairline border)
                        for (col, poly) in &fault_heave_polys {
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
                        for (col, is_active_flt, seg) in &fault_lines {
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
                        }

                        // Picked Fault Control Nodes (crisp minimal vector pins — visible from pick #1)
                        for &(col, is_active_flt, u, v) in &fault_nodes {
                            let px_x = ox + u * w;
                            let px_y = oy + v * h;
                            let outer_r = if is_active_flt { 3.3 } else { 2.8 };
                            let inner_r = if is_active_flt { 2.1 } else { 1.8 };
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

                        // 2D Z-Slice Horizon Iso-Intersection Contours (smooth Marching-Squares curves)
                        for (col, seg) in &map_z_horizon_curves {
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

                        // Sliced 3D Geobody Footprints (Salt Diapirs, Gas Shows, Chimneys, Channels)
                        for (col, alpha_u8, cdu, cdv, uvs) in &geobody_2d_cells {
                            let cw = (cdu * w * 1.15).max(3.0);
                            let ch = (cdv * h * 1.15).max(3.0);
                            let fill_col = rgba(((*col) << 8) | (*alpha_u8 as u32));
                            for &(u, v) in uvs {
                                let px_x = ox + u * w;
                                let px_y = oy + v * h;
                                window.paint_quad(gpui::fill(
                                    Bounds::new(
                                        point(px(px_x - cw * 0.5), px(px_y - ch * 0.5)),
                                        gpui::size(px(cw), px(ch)),
                                    ),
                                    fill_col,
                                ));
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

                        // Projected 3D/2D General Polygons (translucent fill + crisp outline + vertex nodes)
                        for (col, closed, filled, pts, _) in &polygon_overlays {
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
                                    let fill_rgba = ((*col) << 8) | 0x36;
                                    window.paint_path(path, rgba(fill_rgba));
                                }
                            }
                            if pts.len() >= 2 {
                                let mut pb = PathBuilder::stroke(px(2.2));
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
                .size_full(),
            );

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

        // Floating cartographic contour elevation labels (major + minor) on 2D Horizon Maps
        if show_overlays && is_map && !map_contour_labels.is_empty() {
            for (u, v, is_major, clabel) in map_contour_labels {
                let (lu, lv) = map_uv_to_canvas(u, v);
                if (0.02..=0.95).contains(&lu) && (0.02..=0.95).contains(&lv) {
                    canvas_host = canvas_host.child(
                        div()
                            .absolute()
                            .left(gpui::relative(lu))
                            .top(gpui::relative(lv))
                            .ml(px(if is_major { -18. } else { -13. }))
                            .mt(px(-7.))
                            .px(px(if is_major { 4. } else { 3. }))
                            .py(px(0.5))
                            .rounded(px(3.))
                            .bg(rgba(if is_major { 0x090d14dc } else { 0x090d14b0 }))
                            .text_size(px(if is_major { 8.5 } else { 7.5 }))
                            .font_weight(if is_major {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::MEDIUM
                            })
                            .text_color(if is_major {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .child(clabel),
                    );
                }
            }
        }

        // Floating fault name pills on 2D Sections & Maps (shown when Labels are enabled)
        if show_overlays && !well_composite && self.highlight.show_labels && !fault_labels.is_empty() {
            for (col, is_active_flt, u, v, flabel) in fault_labels {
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

        div()
            .id(("view-2d-root", tab_id))
            .flex_1()
            .h_full()
            .bg(c(0x0a0d13))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(header)
            .child(top_axis_bar)
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .flex()
                    .flex_row()
                    .overflow_hidden()
                    .child(left_axis_bar)
                    .child(canvas_host)
                    .child(right_cbar),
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

    fn uv_to_2d_grid(
        &self,
        axis: SliceAxis,
        well_composite: bool,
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
        Some(match axis {
            SliceAxis::Inline => (self.il_idx as f32, u * max_xl, v * max_z),
            SliceAxis::Crossline => (u * max_il, self.xl_idx as f32, v * max_z),
            SliceAxis::ZSlice => (v * max_il, u * max_xl, self.z_idx as f32),
        })
    }

    /// Build/cache a 2D Plan Map image for Horizon Attribute, Isopach, or Stratal RGT slicing
    /// (scoped per `tab_id` so two tiled 2D Map tabs never overwrite each other's image cache).
    fn ensure_map_attr_image(
        &mut self,
        tab_id: u64,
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
            Map2DMode::HorizonStructure => 7u8,
        };
        let hor_rev: u64 = (0..self.horizons.len()).fold(0u64, |acc, i| {
            acc.wrapping_mul(131)
                .wrapping_add(self.horizon_cached_stats(i).0 as u64)
        });
        let extra_hash = if matches!(mode, Map2DMode::SpectralRgb | Map2DMode::HorizonProbeRgb) {
            self.rgb_dialog.render_hash() ^ hor_rev
        } else {
            hor_rev
        };
        let z_dep = match mode {
            Map2DMode::HorizonStructure
            | Map2DMode::HorizonRms
            | Map2DMode::HorizonAmplitude
            | Map2DMode::Isopach => 0,
            _ => self.z_idx,
        };
        let key = (
            self.volumes.active_id().0,
            self.active_horizon,
            z_dep,
            mode_tag,
            extra_hash,
        );
        let is_active_tab = self.active_viz_window().is_some_and(|t| t.id == tab_id);
        if let Some(cache) = self.tab_caches.get(&tab_id)
            && cache.map_attr_cache_key == Some(key)
            && let Some(ref img) = cache.map_attr_image
        {
            if is_active_tab {
                self.map_attr_image = Some(img.clone());
            }
            return Some(img.clone());
        }
        if let Some(old) = self.tab_cache_mut(tab_id).map_attr_image.take() {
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
                let summary = format!("Z={z_phys:.0} {z_unit} · {src_summary}");
                let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
                let cache = self.tab_cache_mut(tab_id);
                cache.map_attr_summary = summary.clone();
                cache.map_attr_image = Some(ri.clone());
                cache.map_attr_cache_key = Some(key);
                if is_active_tab {
                    self.map_attr_summary = summary;
                    self.map_attr_image = Some(ri.clone());
                    self.map_attr_cache_key = Some(key);
                }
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
            cache.map_attr_cache_key = Some(key);
            if is_active_tab {
                self.map_attr_summary = summary;
                self.map_attr_image = Some(ri.clone());
                self.map_attr_cache_key = Some(key);
            }
            return Some(ri);
        }
        let survey = self.volume.survey().clone();
        let mut isopach_summary: Option<String> = None;
        let map = match mode {
            Map2DMode::HorizonStructure => {
                let Some(h) = self.horizons.get(self.active_horizon) else {
                    let msg = "Pick a horizon first to view Structure & Elevation Contours".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                extract_horizon_structure_map(h, &survey)
            }
            Map2DMode::HorizonRms => {
                let Some(h) = self.horizons.get(self.active_horizon) else {
                    let msg = "Pick a horizon first to extract Horizon RMS".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                let raw_brick = self.volume.read_brick(TrcKeyZSampling::full(&survey));
                extract_horizon_attribute(&raw_brick, h, HorizonAttrMode::RmsWindow { half_window: 4 })
            }
            Map2DMode::HorizonAmplitude => {
                let Some(h) = self.horizons.get(self.active_horizon) else {
                    let msg = "Pick a horizon first to extract Horizon Amplitude".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                };
                let raw_brick = self.volume.read_brick(TrcKeyZSampling::full(&survey));
                extract_horizon_attribute(&raw_brick, h, HorizonAttrMode::Amplitude)
            }
            Map2DMode::Isopach => {
                if self.horizons.len() < 2 {
                    let msg = "Isopach requires >= 2 horizons".to_string();
                    self.tab_cache_mut(tab_id).map_attr_summary = msg.clone();
                    if is_active_tab {
                        self.map_attr_summary = msg;
                    }
                    return None;
                }
                let (m, crossings) = compute_isopach(&self.horizons[0], &self.horizons[1], &survey);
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
                    let raw_brick = self.volume.read_brick(TrcKeyZSampling::full(&survey));
                    let alpha = self.z_idx as f32 / survey.n_z().saturating_sub(1).max(1) as f32;
                    extract_proportional_stratal_slice(
                        &raw_brick,
                        &self.horizons[0],
                        &self.horizons[1],
                        alpha,
                    )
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
                "{} · [{:.2} .. {:.2}] ({} pts)",
                map.name, map.min, map.max, map.valid_count
            )
        });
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
            reverse: mode == Map2DMode::HorizonStructure,
            opacity: 1.0,
            gain_softness: if map.symmetric { 0.25 } else { 0.0 },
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
        let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
        let values_tuple = (map.n_il, map.n_xl, map.values, mapper, map.unit);
        let cache = self.tab_cache_mut(tab_id);
        cache.map_attr_summary = summary.clone();
        cache.map_attr_values = Some(values_tuple.clone());
        cache.map_attr_image = Some(ri.clone());
        cache.map_attr_cache_key = Some(key);
        if is_active_tab {
            self.map_attr_summary = summary;
            self.map_attr_values = Some(values_tuple);
            self.map_attr_image = Some(ri.clone());
            self.map_attr_cache_key = Some(key);
        }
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
        self.well_section_trace_coords = sec.trace_coords.clone();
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

        let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba);
        self.well_section_image = Some(ri.clone());
        self.well_section_cache_key = Some(key);
        Some(ri)
    }
}

fn compute_2d_image_rect(
    bounds: Bounds<Pixels>,
    natural_aspect: f32,
    fit_aspect: bool,
    zoom: f32,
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

    let z = zoom.clamp(1.0, 16.0);
    let span = 1.0 / z;
    let px_pan = pan[0].clamp(0.0, (1.0 - span).max(0.0));
    let py_pan = pan[1].clamp(0.0, (1.0 - span).max(0.0));

    let full_w = base_w * z;
    let full_h = base_h * z;
    let rx = base_ox - px_pan * full_w;
    let ry = base_oy - py_pan * full_h;
    (rx, ry, full_w, full_h)
}

fn screen_to_2d_uv(
    bounds: Bounds<Pixels>,
    pos: gpui::Point<Pixels>,
    natural_aspect: f32,
    fit_aspect: bool,
    zoom: f32,
    pan: [f32; 2],
) -> Option<(f32, f32)> {
    let bw = f32::from(bounds.size.width);
    let bh = f32::from(bounds.size.height);
    if bw < 10.0 || bh < 10.0 {
        return None;
    }
    let (rx, ry, rw, rh) = compute_2d_image_rect(bounds, natural_aspect, fit_aspect, zoom, pan);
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

fn rgba_f32_to_hex(c: [f32; 4]) -> u32 {
    let r = (c[0].clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c[1].clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c[2].clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

// Keep unused-import-free references if needed
#[allow(dead_code)]
const _ACCENTS: [u32; 2] = [ACCENT_HORIZON, ACCENT_FAULT];
