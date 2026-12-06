use egui::{Align2, Area, Color32, CornerRadius, FontId, Frame, Margin, Order, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use seis_core::{ColormapPreset, SliceAxis};
use seis_interp::{HorizonTracker, SeedPoint};
use seis_render::{RenderFrameParams, SlicePickHit};

use crate::app::{InteractionMode, SeisTectApp};
use crate::viewport::SeismicViewportCallback;

/// State for direct 3D viewport interactions (dragging slices, live hover readout, context menu).
#[derive(Default)]
pub struct ViewportInteraction {
    pub hovered_hit: Option<SlicePickHit>,
    pub hovered_amp: Option<f32>,
    pub dragging_slice: Option<(SliceAxis, f32)>,
    pub context_menu_pos: Option<Pos2>,
    pub context_menu_hit: Option<SlicePickHit>,
    pub rmb_press_pos: Option<Pos2>,
}

impl SeisTectApp {
    pub(crate) fn draw_viewport_3d(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
        let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);

        // Compute normalized device coords for pointer if inside viewport.
        let pointer_pos = ui.input(|i| i.pointer.hover_pos());
        let in_viewport = pointer_pos.is_some_and(|p| rect.contains(p)) && !self.vp_interact.context_menu_pos.is_some();

        // Update continuous 3D hover raycast on active slices.
        if in_viewport && let Some(ptr) = pointer_pos {
            let ndc_x = ((ptr.x - rect.min.x) / rect.width().max(1.0)) * 2.0 - 1.0;
            let ndc_y = 1.0 - ((ptr.y - rect.min.y) / rect.height().max(1.0)) * 2.0;
            let hit = self.camera.pick_active_slice(
                ndc_x,
                ndc_y,
                aspect,
                self.volume.survey(),
                self.il_idx,
                self.xl_idx,
                self.z_idx,
                self.z_exaggeration,
                self.show_inline,
                self.show_crossline,
                self.show_zslice,
            );
            self.vp_interact.hovered_hit = hit;
            self.vp_interact.hovered_amp = hit.map(|h| self.sample_volume_at_hit(&h));
        } else if self.vp_interact.dragging_slice.is_none() {
            self.vp_interact.hovered_hit = None;
            self.vp_interact.hovered_amp = None;
        }

        // Keyboard shortcuts when viewport is hovered (1/2/3/4 layers, M slide mode, R reset, [ / ] nudge).
        if response.hovered() && !ui.ctx().egui_wants_keyboard_input() {
            ui.input(|i| {
                if i.key_pressed(egui::Key::Num1) {
                    self.show_inline = !self.show_inline;
                }
                if i.key_pressed(egui::Key::Num2) {
                    self.show_crossline = !self.show_crossline;
                }
                if i.key_pressed(egui::Key::Num3) {
                    self.show_zslice = !self.show_zslice;
                }
                if i.key_pressed(egui::Key::Num4) {
                    self.vol_render.enabled = !self.vol_render.enabled;
                }
                if i.key_pressed(egui::Key::R) {
                    self.camera.reset_isometric();
                }
                if i.key_pressed(egui::Key::M) {
                    self.interaction_mode = if self.interaction_mode == InteractionMode::SlideSlice {
                        InteractionMode::Navigate
                    } else {
                        InteractionMode::SlideSlice
                    };
                }
                if i.key_pressed(egui::Key::OpenBracket)
                    && let Some(h) = self.vp_interact.hovered_hit
                {
                    self.nudge_slice(h.axis, -1);
                }
                if i.key_pressed(egui::Key::CloseBracket)
                    && let Some(h) = self.vp_interact.hovered_hit
                {
                    self.nudge_slice(h.axis, 1);
                }
            });
        }

        // Handle right-click context menu trigger (only when RMB clicked without dragging to pan).
        if response.hovered() && ui.input(|i| i.pointer.secondary_pressed()) {
            self.vp_interact.rmb_press_pos = pointer_pos;
        }
        if response.secondary_clicked() {
            let moved = match (self.vp_interact.rmb_press_pos, pointer_pos) {
                (Some(a), Some(b)) => a.distance(b) > 6.0,
                _ => false,
            };
            if !moved && let Some(pos) = pointer_pos {
                self.vp_interact.context_menu_pos = Some(pos);
                self.vp_interact.context_menu_hit = self.vp_interact.hovered_hit;
            }
        }

        // Close context menu on primary click inside viewport.
        if response.clicked_by(egui::PointerButton::Primary) {
            self.vp_interact.context_menu_pos = None;
        }

        // Double-click on a slice -> focus camera target onto that exact 3D geological feature!
        if response.double_clicked()
            && let Some(hit) = self.vp_interact.hovered_hit
        {
            let target = seis_interp::grid_to_scene(
                self.volume.survey(),
                hit.il_f,
                hit.xl_f,
                hit.z_f,
                self.z_exaggeration,
            );
            self.camera.target = target;
            self.status_msg = format!(
                "Focused camera on {} (IL {:.0}, XL {:.0}, Z {:.0} {})",
                hit.axis.label(),
                self.volume.survey().inline.start as f32
                    + hit.il_f * self.volume.survey().inline.step as f32,
                self.volume.survey().crossline.start as f32
                    + hit.xl_f * self.volume.survey().crossline.step as f32,
                self.volume.survey().z.start + hit.z_f * self.volume.survey().z.step,
                self.volume.survey().z_domain.unit_label()
            );
        }

        let modifiers = ui.input(|i| i.modifiers);

        // Direct 3D Slice Dragging (SlideSlice mode OR Ctrl + Left-Drag anytime!)
        let slide_drag_active =
            self.interaction_mode == InteractionMode::SlideSlice || modifiers.ctrl || modifiers.command;

        if response.drag_started_by(egui::PointerButton::Primary) && slide_drag_active {
            if let Some(hit) = self.vp_interact.hovered_hit {
                let start_idx = self.slice_index(hit.axis) as f32;
                self.vp_interact.dragging_slice = Some((hit.axis, start_idx));
            }
        }

        if response.dragged_by(egui::PointerButton::Primary) {
            let d = response.drag_delta();
            if let Some((axis, accum_idx)) = self.vp_interact.dragging_slice {
                let frac_delta = self.camera.project_slice_drag(
                    axis,
                    d.x,
                    d.y,
                    rect.width(),
                    rect.height(),
                    self.volume.survey(),
                    self.z_exaggeration,
                );
                let max_idx = self.slice_max_index(axis) as f32;
                let next_accum = (accum_idx + frac_delta * max_idx).clamp(0.0, max_idx);
                self.vp_interact.dragging_slice = Some((axis, next_accum));
                self.set_slice_index(axis, next_accum.round() as usize);
            } else {
                // Standard orbit
                self.camera.orbit(d.x, d.y);
            }
        } else {
            self.vp_interact.dragging_slice = None;
        }

        // Right-drag or Middle-drag: Pan camera
        if response.dragged_by(egui::PointerButton::Secondary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            let d = response.drag_delta();
            self.camera.pan(d.x, d.y);
        }

        // Scroll: Shift/Alt + Scroll nudges the hovered slice directly; plain scroll zooms camera!
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                if (modifiers.shift || modifiers.alt)
                    && let Some(hit) = self.vp_interact.hovered_hit
                {
                    let step = if scroll > 0.0 { 1 } else { -1 };
                    self.nudge_slice(hit.axis, step);
                } else {
                    self.camera.zoom(scroll);
                }
            }
        }

        // Click to drop Horizon Seed or Fault Point (Shift+Click in Navigate, or Left-Click in Pick modes)
        let want_pick = response.clicked_by(egui::PointerButton::Primary)
            && !response.double_clicked()
            && (matches!(
                self.interaction_mode,
                InteractionMode::PickHorizonSeed | InteractionMode::PickFaultStick
            ) || modifiers.shift);

        if want_pick && let Some(hit) = self.vp_interact.hovered_hit {
            let pick_fault =
                self.interaction_mode == InteractionMode::PickFaultStick && !modifiers.shift;
            if pick_fault {
                self.pick_fault_at_hit(hit);
            } else {
                self.pick_horizon_seed_at_hit(hit);
            }
        }

        // Set helpful visual cursor icon based on active interaction.
        if self.vp_interact.dragging_slice.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        } else if response.hovered() && slide_drag_active && self.vp_interact.hovered_hit.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        } else if response.hovered()
            && (matches!(
                self.interaction_mode,
                InteractionMode::PickHorizonSeed | InteractionMode::PickFaultStick
            ) || modifiers.shift)
        {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }

        // Determine which slice border glows in 3D.
        let highlighted_slice = self
            .vp_interact
            .dragging_slice
            .map(|(axis, _)| axis)
            .or_else(|| {
                if slide_drag_active || response.hovered() {
                    self.vp_interact.hovered_hit.map(|h| h.axis)
                } else {
                    None
                }
            });

        // Submit zero-copy wgpu 3D render callback.
        let ppp = ui.pixels_per_point();
        let px_w = ((rect.width() * ppp).round() as u32).max(16);
        let px_h = ((rect.height() * ppp).round() as u32).max(16);

        let sync = self.take_gpu_sync();
        let mut vol_params = self.vol_render.clone();
        vol_params.survey_half = self.volume.survey().scene_half_extents(self.z_exaggeration);
        let params = RenderFrameParams {
            camera: self.camera.clone(),
            show_inline: self.show_inline,
            show_crossline: self.show_crossline,
            show_zslice: self.show_zslice,
            show_bbox: self.show_bbox,
            smooth_interp: self.smooth_interp,
            highlighted_slice,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            overlay_enabled: self.overlay_enabled,
            volume: vol_params,
            background: [0.055, 0.068, 0.088],
        };

        let cb = egui_wgpu::Callback::new_paint_callback(
            rect,
            SeismicViewportCallback {
                params,
                sync,
                viewport_px: (px_w, px_h),
            },
        );
        ui.painter().add(cb);

        // Draw floating interactive HUD overlays directly inside the 3D viewport!
        self.draw_hud_top_left_chips(ui, rect);
        self.draw_hud_top_right_modes(ui, rect);
        self.draw_hud_right_colorbar(ui, rect);
        self.draw_hud_bottom_bar(ui, rect);
        self.draw_viewport_context_menu(ui);
    }

    fn draw_hud_top_left_chips(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let survey = self.volume.survey().clone();
        let area_pos = rect.min + Vec2::new(10.0, 10.0);

        Area::new(egui::Id::unique("hud_top_left_chips"))
            .fixed_pos(area_pos)
            .order(Order::Foreground)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                hud_glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;

                        // Inline chip (click to toggle, scroll on chip to scrub!)
                        let il_label = format!("IL {}", survey.inline.value_at(self.il_idx));
                        let il_resp = slice_chip(
                            ui,
                            &il_label,
                            self.show_inline,
                            Color32::from_rgb(242, 95, 82),
                        );
                        if il_resp.clicked() {
                            self.show_inline = !self.show_inline;
                        }
                        if il_resp.hovered() {
                            let s = ui.input(|i| i.smooth_scroll_delta.y);
                            if s.abs() > 0.0 {
                                self.nudge_slice(SliceAxis::Inline, if s > 0.0 { 1 } else { -1 });
                            }
                        }

                        // Crossline chip
                        let xl_label = format!("XL {}", survey.crossline.value_at(self.xl_idx));
                        let xl_resp = slice_chip(
                            ui,
                            &xl_label,
                            self.show_crossline,
                            Color32::from_rgb(70, 215, 120),
                        );
                        if xl_resp.clicked() {
                            self.show_crossline = !self.show_crossline;
                        }
                        if xl_resp.hovered() {
                            let s = ui.input(|i| i.smooth_scroll_delta.y);
                            if s.abs() > 0.0 {
                                self.nudge_slice(SliceAxis::Crossline, if s > 0.0 { 1 } else { -1 });
                            }
                        }

                        // Z-Slice chip
                        let z_label = format!(
                            "Z {:.0}{}",
                            survey.z.value_at(self.z_idx),
                            survey.z_domain.unit_label()
                        );
                        let z_resp = slice_chip(
                            ui,
                            &z_label,
                            self.show_zslice,
                            Color32::from_rgb(75, 175, 252),
                        );
                        if z_resp.clicked() {
                            self.show_zslice = !self.show_zslice;
                        }
                        if z_resp.hovered() {
                            let s = ui.input(|i| i.smooth_scroll_delta.y);
                            if s.abs() > 0.0 {
                                self.nudge_slice(SliceAxis::ZSlice, if s > 0.0 { 1 } else { -1 });
                            }
                        }

                        ui.separator();

                        // Quick layer toggles
                        let vol_resp = slice_chip(
                            ui,
                            "3D Cloud",
                            self.vol_render.enabled,
                            Color32::from_rgb(200, 140, 255),
                        );
                        if vol_resp.clicked() {
                            self.vol_render.enabled = !self.vol_render.enabled;
                        }

                        let hor_vis = self.horizons.first().is_some_and(|h| h.visible);
                        let hor_resp = slice_chip(
                            ui,
                            "Horizon",
                            hor_vis,
                            Color32::from_rgb(255, 200, 75),
                        );
                        if hor_resp.clicked() {
                            for h in &mut self.horizons {
                                h.visible = !hor_vis;
                            }
                            self.dirty_interp = true;
                        }

                        let well_vis = self.wells.first().is_some_and(|w| w.visible);
                        let well_resp = slice_chip(
                            ui,
                            "Well",
                            well_vis,
                            Color32::from_rgb(255, 235, 95),
                        );
                        if well_resp.clicked() {
                            for w in &mut self.wells {
                                w.visible = !well_vis;
                            }
                            self.dirty_interp = true;
                        }

                        let coh_resp = slice_chip(
                            ui,
                            "Coherence",
                            self.overlay_enabled,
                            Color32::from_rgb(255, 115, 145),
                        );
                        if coh_resp.clicked() {
                            self.overlay_enabled = !self.overlay_enabled;
                            self.refresh_all_slices();
                            if self.overlay_enabled {
                                self.auto_clip_overlay();
                            }
                        }
                    });
                });
            });
    }

    fn draw_hud_top_right_modes(&mut self, ui: &mut egui::Ui, rect: Rect) {
        let anchor = Pos2::new(rect.max.x - 10.0, rect.min.y + 10.0);

        Area::new(egui::Id::unique("hud_top_right_modes"))
            .pivot(Align2::RIGHT_TOP)
            .fixed_pos(anchor)
            .order(Order::Foreground)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                hud_glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        mode_pill(ui, &mut self.interaction_mode, InteractionMode::Navigate, "Orbit", "Left-drag to rotate camera (Ctrl+drag slides slices)");
                        mode_pill(ui, &mut self.interaction_mode, InteractionMode::SlideSlice, "Slide Slice", "Drag any 3D slice directly along its axis (shortcut: M)");
                        mode_pill(ui, &mut self.interaction_mode, InteractionMode::PickHorizonSeed, "Seed", "Click any slice to drop a horizon seed & auto-track");
                        mode_pill(ui, &mut self.interaction_mode, InteractionMode::PickFaultStick, "Fault", "Click along a fault plane on slices to pick fault sticks");
                    });
                });
            });
    }

    fn draw_hud_right_colorbar(&mut self, ui: &mut egui::Ui, rect: Rect) {
        if rect.height() < 260.0 || rect.width() < 280.0 {
            return;
        }
        let anchor = Pos2::new(rect.max.x - 10.0, rect.center().y);

        Area::new(egui::Id::unique("hud_right_colorbar"))
            .pivot(Align2::RIGHT_CENTER)
            .fixed_pos(anchor)
            .order(Order::Foreground)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                hud_glass_frame().show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        let (lo, hi) = self.primary_mapper.effective_range();
                        ui.label(
                            RichText::new(format!("{hi:.2}"))
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(220, 230, 242)),
                        );

                        // Interactive vertical colorbar: drag up/down to change gain/clip, double-click to auto-clip!
                        let bar_size = Vec2::new(18.0, (rect.height() * 0.36).clamp(110.0, 220.0));
                        let (bar_rect, bar_resp) =
                            ui.allocate_exact_size(bar_size, Sense::click_and_drag());

                        if bar_resp.dragged() {
                            let dy = bar_resp.drag_delta().y;
                            let factor = (dy * 0.008).exp();
                            if self.primary_mapper.symmetric {
                                let b = (self.primary_mapper.clip_max.abs() * factor).clamp(1e-4, 1e9);
                                self.primary_mapper.clip_min = -b;
                                self.primary_mapper.clip_max = b;
                            } else {
                                let mid = 0.5 * (self.primary_mapper.clip_min + self.primary_mapper.clip_max);
                                let half = (0.5 * (self.primary_mapper.clip_max - self.primary_mapper.clip_min) * factor)
                                    .max(1e-4);
                                self.primary_mapper.clip_min = mid - half;
                                self.primary_mapper.clip_max = mid + half;
                            }
                            self.dirty_random_tex = true;
                        }
                        if bar_resp.double_clicked() {
                            self.auto_clip_primary();
                            self.dirty_random_tex = true;
                        }

                        let lut = self.primary_mapper.build_lut_256();
                        let painter = ui.painter();
                        let steps = 48usize;
                        let step_h = bar_rect.height() / steps as f32;
                        for s in 0..steps {
                            let idx = 255 - (s * 255) / (steps - 1);
                            let c = lut[idx];
                            let r = Rect::from_min_size(
                                Pos2::new(bar_rect.min.x, bar_rect.min.y + s as f32 * step_h),
                                Vec2::new(bar_rect.width(), step_h + 0.5),
                            );
                            painter.rect_filled(r, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
                        }
                        painter.rect_stroke(
                            bar_rect,
                            CornerRadius::same(2),
                            Stroke::new(1.0, Color32::from_gray(120)),
                            StrokeKind::Inside,
                        );
                        bar_resp.on_hover_text(
                            "Drag vertically to adjust Gain/Clip\nDouble-click for Auto-Clip (P98)",
                        );

                        ui.label(
                            RichText::new(format!("{lo:.2}"))
                                .monospace()
                                .size(10.0)
                                .color(Color32::from_rgb(220, 230, 242)),
                        );

                        // Click to cycle colormap preset right from the 3D viewport!
                        let short = match self.primary_mapper.preset {
                            ColormapPreset::SeismicRwb => "RWB",
                            ColormapPreset::SeismicBwr => "BWR",
                            ColormapPreset::Grayscale => "Gray",
                            ColormapPreset::Spectrum => "Spec",
                            ColormapPreset::Viridis => "Viri",
                            ColormapPreset::Turbo => "Turb",
                            ColormapPreset::Coherence => "Coh",
                        };
                        if ui
                            .small_button(short)
                            .on_hover_text("Click to cycle colormap preset")
                            .clicked()
                        {
                            let cur = ColormapPreset::ALL
                                .iter()
                                .position(|&p| p == self.primary_mapper.preset)
                                .unwrap_or(0);
                            self.primary_mapper.preset =
                                ColormapPreset::ALL[(cur + 1) % ColormapPreset::ALL.len()];
                            self.dirty_luts = true;
                        }
                    });
                });
            });
    }

    fn draw_hud_bottom_bar(&mut self, ui: &mut egui::Ui, rect: Rect) {
        // Bottom-left: live cursor probe readout + concise control hint
        let bl = Pos2::new(rect.min.x + 10.0, rect.max.y - 10.0);
        let survey = self.volume.survey();
        let probe_line = if let Some(hit) = self.vp_interact.hovered_hit {
            let il_v = survey.inline.start as f32 + hit.il_f * survey.inline.step as f32;
            let xl_v = survey.crossline.start as f32 + hit.xl_f * survey.crossline.step as f32;
            let z_v = survey.z.start + hit.z_f * survey.z.step;
            let amp_str = self
                .vp_interact
                .hovered_amp
                .map(|a| format!("  |  Amp: {a:+.3}"))
                .unwrap_or_default();
            format!(
                "{}  |  IL {:.0}  XL {:.0}  Z {:.1} {}{amp_str}",
                hit.axis.label(),
                il_v,
                xl_v,
                z_v,
                survey.z_domain.unit_label()
            )
        } else {
            format!(
                "{}  |  Ctrl+Drag: Slide Slice  •  Shift+Click: Horizon Seed  •  Right-Click: Menu  •  Dbl-Click: Focus",
                self.primary_attrib.display_name()
            )
        };

        Area::new(egui::Id::unique("hud_bottom_left_probe"))
            .pivot(Align2::LEFT_BOTTOM)
            .fixed_pos(bl)
            .order(Order::Foreground)
            .interactable(false)
            .show(ui.ctx(), |ui| {
                hud_glass_frame().show(ui, |ui| {
                    ui.label(
                        RichText::new(probe_line)
                            .font(FontId::monospace(11.5))
                            .color(Color32::from_rgb(228, 236, 246)),
                    );
                });
            });

        // Bottom-right: quick camera orientation buttons right on the 3D canvas
        let br = Pos2::new(rect.max.x - 10.0, rect.max.y - 10.0);
        Area::new(egui::Id::unique("hud_bottom_right_cam"))
            .pivot(Align2::RIGHT_BOTTOM)
            .fixed_pos(br)
            .order(Order::Foreground)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                hud_glass_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        if ui.small_button("Iso").on_hover_text("Isometric 3D view (R)").clicked() {
                            self.camera.reset_isometric();
                        }
                        if ui.small_button("Top").on_hover_text("Top-down map view").clicked() {
                            self.camera.view_top_down();
                        }
                        if ui.small_button("IL").on_hover_text("Face Inline section").clicked() {
                            self.camera.view_inline();
                        }
                        if ui.small_button("XL").on_hover_text("Face Crossline section").clicked() {
                            self.camera.view_crossline();
                        }
                    });
                });
            });
    }

    fn draw_viewport_context_menu(&mut self, ui: &mut egui::Ui) {
        let Some(pos) = self.vp_interact.context_menu_pos else {
            return;
        };
        let hit = self.vp_interact.context_menu_hit;
        let mut close_menu = false;

        Area::new(egui::Id::unique("viewport_context_menu"))
            .fixed_pos(pos)
            .order(Order::Tooltip)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                Frame::popup(ui.style())
                    .fill(Color32::from_rgb(22, 27, 36))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(75, 95, 125)))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_min_width(195.0);

                        if let Some(h) = hit {
                            let s = self.volume.survey();
                            ui.label(
                                RichText::new(format!(
                                    "{} (IL {:.0}, XL {:.0}, Z {:.0}{})",
                                    h.axis.label(),
                                    s.inline.start as f32 + h.il_f * s.inline.step as f32,
                                    s.crossline.start as f32 + h.xl_f * s.crossline.step as f32,
                                    s.z.start + h.z_f * s.z.step,
                                    s.z_domain.unit_label()
                                ))
                                .small()
                                .strong()
                                .color(Color32::from_rgb(135, 200, 255)),
                            );
                            ui.separator();

                            if ui.button("Move All Slices Here").clicked() {
                                self.set_slice_index(SliceAxis::Inline, h.il_f.round() as usize);
                                self.set_slice_index(SliceAxis::Crossline, h.xl_f.round() as usize);
                                self.set_slice_index(SliceAxis::ZSlice, h.z_f.round() as usize);
                                close_menu = true;
                            }
                            if ui.button("Drop Horizon Seed & Track").clicked() {
                                self.pick_horizon_seed_at_hit(h);
                                close_menu = true;
                            }
                            if ui.button("Add Fault Stick Point").clicked() {
                                self.pick_fault_at_hit(h);
                                close_menu = true;
                            }
                            if ui.button("Focus Camera Here").clicked() {
                                self.camera.target = seis_interp::grid_to_scene(
                                    self.volume.survey(),
                                    h.il_f,
                                    h.xl_f,
                                    h.z_f,
                                    self.z_exaggeration,
                                );
                                close_menu = true;
                            }
                            ui.separator();
                            if ui.button(format!("Solo {}", h.axis.label())).clicked() {
                                self.show_inline = h.axis == SliceAxis::Inline;
                                self.show_crossline = h.axis == SliceAxis::Crossline;
                                self.show_zslice = h.axis == SliceAxis::ZSlice;
                                close_menu = true;
                            }
                            if ui.button(format!("Hide {}", h.axis.label())).clicked() {
                                match h.axis {
                                    SliceAxis::Inline => self.show_inline = false,
                                    SliceAxis::Crossline => self.show_crossline = false,
                                    SliceAxis::ZSlice => self.show_zslice = false,
                                }
                                close_menu = true;
                            }
                        }

                        if ui.button("Show All 3 Slices").clicked() {
                            self.show_inline = true;
                            self.show_crossline = true;
                            self.show_zslice = true;
                            close_menu = true;
                        }
                        if ui.button("Toggle 3D Volume Cloud").clicked() {
                            self.vol_render.enabled = !self.vol_render.enabled;
                            close_menu = true;
                        }
                        if ui.button("Reset Camera (Iso)").clicked() {
                            self.camera.reset_isometric();
                            close_menu = true;
                        }
                    });
            });

        if close_menu || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.vp_interact.context_menu_pos = None;
        }
    }

    pub(crate) fn slice_index(&self, axis: SliceAxis) -> usize {
        match axis {
            SliceAxis::Inline => self.il_idx,
            SliceAxis::Crossline => self.xl_idx,
            SliceAxis::ZSlice => self.z_idx,
        }
    }

    pub(crate) fn slice_max_index(&self, axis: SliceAxis) -> usize {
        let s = self.volume.survey();
        match axis {
            SliceAxis::Inline => s.n_il().saturating_sub(1),
            SliceAxis::Crossline => s.n_xl().saturating_sub(1),
            SliceAxis::ZSlice => s.n_z().saturating_sub(1),
        }
    }

    pub(crate) fn set_slice_index(&mut self, axis: SliceAxis, idx: usize) {
        let clamped = idx.min(self.slice_max_index(axis));
        let changed = match axis {
            SliceAxis::Inline => {
                let c = self.il_idx != clamped;
                self.il_idx = clamped;
                c
            }
            SliceAxis::Crossline => {
                let c = self.xl_idx != clamped;
                self.xl_idx = clamped;
                c
            }
            SliceAxis::ZSlice => {
                let c = self.z_idx != clamped;
                self.z_idx = clamped;
                c
            }
        };
        if changed {
            self.refresh_slice(axis);
            self.dirty_geom = true;
        }
    }

    pub(crate) fn nudge_slice(&mut self, axis: SliceAxis, delta: isize) {
        let cur = self.slice_index(axis) as isize;
        let max = self.slice_max_index(axis) as isize;
        let next = (cur + delta).clamp(0, max) as usize;
        self.set_slice_index(axis, next);
    }

    fn sample_volume_at_hit(&self, hit: &SlicePickHit) -> f32 {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let z = (hit.z_f.round() as usize).min(s.n_z().saturating_sub(1));
        let trc = self.volume.read_trace(il, xl);
        trc.get(z).copied().unwrap_or(0.0)
    }

    fn pick_horizon_seed_at_hit(&mut self, hit: SlicePickHit) {
        let s = self.volume.survey();
        let il = (hit.il_f.round() as usize).min(s.n_il().saturating_sub(1));
        let xl = (hit.xl_f.round() as usize).min(s.n_xl().saturating_sub(1));
        let brick = self.volume.read_brick(s.full_sampling());
        let snapped = HorizonTracker::snap_seed(&brick, il, xl, hit.z_f, &self.tracker_cfg);
        if let Some(hor) = self.horizons.get_mut(self.active_horizon) {
            hor.visible = true;
            hor.seeds.push(SeedPoint {
                il_idx: il,
                xl_idx: xl,
                z_idx: snapped,
            });
        }
        self.retrack_active_horizon();
    }

    fn pick_fault_at_hit(&mut self, hit: SlicePickHit) {
        if let Some(flt) = self.faults.first_mut() {
            flt.visible = true;
            flt.add_pick(hit.il_f, hit.xl_f, hit.z_f);
            self.dirty_interp = true;
            let s = self.volume.survey();
            self.status_msg = format!(
                "Picked fault point on {} at IL {:.0}, XL {:.0}, Z {:.1} {}",
                hit.axis.label(),
                s.inline.start as f32 + hit.il_f * s.inline.step as f32,
                s.crossline.start as f32 + hit.xl_f * s.crossline.step as f32,
                s.z.start + hit.z_f * s.z.step,
                s.z_domain.unit_label()
            );
        }
    }
}

fn hud_glass_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(14, 18, 26, 208))
        .stroke(Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(85, 110, 145, 130),
        ))
        .corner_radius(CornerRadius::same(7))
        .inner_margin(Margin::symmetric(8, 5))
}

fn slice_chip(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32) -> egui::Response {
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r() / 4, accent.g() / 4, accent.b() / 4, 220)
    } else {
        Color32::from_rgba_unmultiplied(28, 34, 44, 180)
    };
    let text_col = if active {
        Color32::from_rgb(240, 245, 252)
    } else {
        Color32::from_gray(135)
    };
    let stroke = if active {
        Stroke::new(1.0, accent)
    } else {
        Stroke::new(1.0, Color32::from_gray(65))
    };

    let btn = egui::Button::new(RichText::new(label).size(11.5).color(text_col))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(5));
    ui.add(btn)
        .on_hover_text("Click to toggle visibility • Scroll on slice chips to step")
}

fn mode_pill(
    ui: &mut egui::Ui,
    current: &mut InteractionMode,
    target: InteractionMode,
    label: &str,
    tip: &str,
) {
    let selected = *current == target;
    let fill = if selected {
        Color32::from_rgb(44, 112, 198)
    } else {
        Color32::from_rgba_unmultiplied(30, 36, 48, 190)
    };
    let text_col = if selected {
        Color32::WHITE
    } else {
        Color32::from_rgb(190, 200, 215)
    };
    let btn = egui::Button::new(RichText::new(label).size(11.5).color(text_col))
        .fill(fill)
        .corner_radius(CornerRadius::same(5));
    if ui.add(btn).on_hover_text(tip).clicked() {
        *current = target;
    }
}
