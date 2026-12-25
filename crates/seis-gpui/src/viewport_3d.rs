use gpui::prelude::FluentBuilder as _;
use gpui::{
    AnyElement, Bounds, Context, Corners, ElementId, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, ScrollDelta,
    ScrollWheelEvent, SharedString, Styled, Window, canvas, div, point, px, rgb, rgba,
};
use seis_core::{ColormapPreset, SliceAxis};
use seis_render::{MultiSlicePickHit, SliceRef};

use crate::flattener_ui::FlattenDisplayMode;
use crate::icons::{Icon, icon};
use crate::state::{
    ContourLabelMode, DragAction, InteractionMode, ProjectedContourLabel, SeisWorkstation,
    TreeSelection,
};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_CONTROL, BG_HOVER, BORDER_STRONG, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, c, glass_chip_bg, glass_chip_border, hud_bg, hud_border,
};

impl SeisWorkstation {
    pub fn render_viewport_3d(
        &mut self,
        tab_idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if !self.project_selected {
            return div().flex_1().h_full().bg(c(0x0a0d13)).into_any_element();
        }
        if !self.has_loaded_volume {
            return self.render_blank_project_canvas(cx);
        }
        // Sync dirty GPU buffers & render BGRA frame for this specific 3D tab if anything changed.
        self.ensure_rendered_frame_for_tab(tab_idx, window, cx);
        // Warm cached Marching-Squares elevation contour annotations for all visible 3D grids.
        self.ensure_visible_horizon_contours();

        let tab_id = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| t.id)
            .unwrap_or(tab_idx as u64);
        let (bounds_cell, last_logical, frame_img) = {
            let cache = self.tab_cache_mut(tab_id);
            (
                cache.viewport_bounds.clone(),
                cache.last_logical_px,
                cache.frame_image.clone(),
            )
        };
        let in_pick_mode = matches!(
            self.interaction_mode,
            InteractionMode::PickHorizonSeed
                | InteractionMode::PickFaultStick
                | InteractionMode::PickPoint
                | InteractionMode::PickPolygon
        );
        let is_dragging = self.drag_action.is_some();

        let mut container = div()
            .id(("viewport-3d-root", tab_id as usize))
            .flex_1()
            .h_full()
            .relative()
            .overflow_hidden()
            .bg(c(0x0a0d13));
        container = if in_pick_mode {
            container.cursor_crosshair()
        } else if is_dragging {
            container.cursor_grabbing()
        } else {
            container.cursor_grab()
        };
        let mut container = container
            // 3D Mouse Down: Alt+Drag always orbits; double-click focuses; picks commit on MouseUp
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    window.focus(&this.focus_handle);
                    this.clear_tree_search_focus();
                    if this.active_viz_tab != tab_idx {
                        this.focus_viz_tab(tab_idx);
                    }
                    if let Some(cache) = this.tab_caches.get(&tab_id) {
                        this.viewport_bounds.set(cache.viewport_bounds.get());
                    }
                    this.context_menu_pos = None;
                    this.last_mouse_pos = Some(ev.position);
                    this.pending_pick_down = None;
                    let mhit = this.raycast_viewport_pos(ev.position);
                    this.hovered_slice = mhit.map(|m| m.slice);
                    this.hovered_hit = mhit.map(|m| m.hit);

                    // Double-click finishes polygon in PickPolygon mode; otherwise focuses camera!
                    if ev.click_count >= 2 {
                        if this.interaction_mode == InteractionMode::PickPolygon {
                            this.finish_or_new_polygon();
                            cx.notify();
                            return;
                        }
                        if let Some(m) = mhit {
                            let h = m.hit;
                            this.camera.target = seis_interp::grid_to_scene(
                                this.volume.survey(),
                                h.il_f,
                                h.xl_f,
                                h.z_f,
                                this.z_exaggeration,
                            );
                            this.sync_camera_to_active_3d_tab();
                            this.status_msg =
                                format!("Focused camera on {} feature", h.axis.label());
                            this.mark_frame_dirty();
                            cx.notify();
                        }
                        return;
                    }

                    // Alt+Left-Drag ALWAYS orbits the 3D camera — even inside pick modes!
                    if ev.modifiers.alt {
                        this.drag_action = Some(DragAction::Orbit);
                        return;
                    }

                    // Explicit interpretation pick modes OR Shift+Click quick-pick (committed on MouseUp)
                    let is_pick_mode = matches!(
                        this.interaction_mode,
                        InteractionMode::PickHorizonSeed
                            | InteractionMode::PickFaultStick
                            | InteractionMode::PickPoint
                            | InteractionMode::PickPolygon
                    );
                    if is_pick_mode || ev.modifiers.shift {
                        if let Some(m) = mhit {
                            this.pending_pick_down =
                                Some((ev.position, m.hit, !is_pick_mode && ev.modifiers.shift));
                        } else {
                            // Dragging empty space always orbits smoothly (even in pick mode or
                            // if Wayland left Shift stale after a workspace hotkey switch).
                            this.drag_action = Some(DragAction::Orbit);
                        }
                        return;
                    }

                    // Orbit-only mode forces camera orbit; Navigate allows direct slice drag
                    let force_orbit = this.interaction_mode == InteractionMode::SlideSlice;
                    if !force_orbit && let Some(m) = mhit {
                        let start_idx = match m.slice {
                            SliceRef::Primary(ax) => {
                                this.selected_node = TreeSelection::Slice(ax);
                                this.slice_index(ax)
                            }
                            SliceRef::Extra(id) => {
                                this.selected_node = TreeSelection::ExtraSlice(id);
                                this.extra_slices
                                    .iter()
                                    .find(|s| s.id == id)
                                    .map(|s| s.index)
                                    .unwrap_or(0)
                            }
                        };
                        this.drag_accum_f = start_idx as f32;
                        this.drag_action = Some(DragAction::SlideSlice {
                            target: m.slice,
                            axis: m.hit.axis,
                        });
                        this.mark_frame_dirty();
                        cx.notify();
                        return;
                    }

                    this.drag_action = Some(DragAction::Orbit);
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, ev: &MouseDownEvent, window, _cx| {
                    window.focus(&this.focus_handle);
                    this.clear_tree_search_focus();
                    if this.active_viz_tab != tab_idx {
                        this.focus_viz_tab(tab_idx);
                    }
                    if let Some(cache) = this.tab_caches.get(&tab_id) {
                        this.viewport_bounds.set(cache.viewport_bounds.get());
                    }
                    this.last_mouse_pos = Some(ev.position);
                    this.rmb_down_pos = Some(ev.position);
                    this.drag_action = Some(DragAction::Pan);
                }),
            )
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(move |this, ev: &MouseDownEvent, window, _cx| {
                    window.focus(&this.focus_handle);
                    this.clear_tree_search_focus();
                    if this.active_viz_tab != tab_idx {
                        this.focus_viz_tab(tab_idx);
                    }
                    if let Some(cache) = this.tab_caches.get(&tab_id) {
                        this.viewport_bounds.set(cache.viewport_bounds.get());
                    }
                    this.last_mouse_pos = Some(ev.position);
                    this.drag_action = Some(DragAction::Pan);
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, ev: &MouseUpEvent, _window, cx| {
                    if let Some((down_pos, hit, shift_quick)) = this.pending_pick_down.take() {
                        let dx = f32::from(ev.position.x - down_pos.x);
                        let dy = f32::from(ev.position.y - down_pos.y);
                        if dx * dx + dy * dy <= 25.0 {
                            if shift_quick
                                || this.interaction_mode == InteractionMode::PickHorizonSeed
                            {
                                this.pick_horizon_seed_at_hit(hit);
                            } else if this.interaction_mode == InteractionMode::PickFaultStick {
                                this.pick_fault_at_hit(hit);
                            } else if this.interaction_mode == InteractionMode::PickPoint {
                                this.pick_point_at(hit.il_f, hit.xl_f, hit.z_f);
                            } else if this.interaction_mode == InteractionMode::PickPolygon {
                                this.pick_polygon_vertex_at(hit.il_f, hit.xl_f, hit.z_f);
                            }
                            cx.notify();
                            return;
                        }
                    }
                    let was_busy = this.drag_action.is_some() || this.colorbar_dragging;
                    this.drag_action = None;
                    this.colorbar_dragging = false;
                    if was_busy {
                        // Immediately fire full-resolution 100% HiDPI refinement frame on release!
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|this, ev: &MouseUpEvent, _window, cx| {
                    let was_panning = this.drag_action.is_some();
                    this.drag_action = None;
                    if was_panning {
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    if let Some(down) = this.rmb_down_pos.take() {
                        let dx = f32::from(ev.position.x - down.x);
                        let dy = f32::from(ev.position.y - down.y);
                        if dx * dx + dy * dy < 36.0 {
                            let b = this.viewport_bounds.get();
                            this.context_menu_pos = Some(point(
                                ev.position.x - b.origin.x,
                                ev.position.y - b.origin.y,
                            ));
                            let mhit = this.raycast_viewport_pos(ev.position);
                            this.context_menu_slice = mhit.map(|m| m.slice);
                            this.context_menu_hit = mhit.map(|m| m.hit);
                            cx.notify();
                        }
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, _ev: &MouseUpEvent, _window, cx| {
                    if this.drag_action.is_some() {
                        this.drag_action = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _ev: &MouseUpEvent, _window, cx| {
                    let was_busy = this.drag_action.is_some()
                        || this.colorbar_dragging
                        || this.pending_pick_down.is_some();
                    this.drag_action = None;
                    this.colorbar_dragging = false;
                    this.pending_pick_down = None;
                    this.last_mouse_pos = None;
                    if was_busy {
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Right,
                cx.listener(|this, _ev: &MouseUpEvent, _window, cx| {
                    let was_busy = this.drag_action.is_some() || this.rmb_down_pos.is_some();
                    this.drag_action = None;
                    this.rmb_down_pos = None;
                    this.last_mouse_pos = None;
                    if was_busy {
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Middle,
                cx.listener(|this, _ev: &MouseUpEvent, _window, cx| {
                    if this.drag_action.is_some() {
                        this.drag_action = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _window, cx| {
                // Promote a dragged Shift-click / pick-down (>5 px) into smooth camera Orbit
                // so a stale Shift modifier or accidental slice drag never locks the camera.
                if let Some((down_pos, _, _)) = this.pending_pick_down {
                    if ev.pressed_button == Some(MouseButton::Left) {
                        let dx = f32::from(ev.position.x - down_pos.x);
                        let dy = f32::from(ev.position.y - down_pos.y);
                        if dx * dx + dy * dy > 25.0 {
                            this.pending_pick_down = None;
                            this.last_mouse_pos = Some(ev.position);
                            this.drag_action = Some(DragAction::Orbit);
                        }
                    } else {
                        this.pending_pick_down = None;
                    }
                }

                // Handle colorbar vertical gain drag if active
                if this.colorbar_dragging && ev.pressed_button == Some(MouseButton::Left) {
                    let y = f32::from(ev.position.y);
                    let dy = y - this.colorbar_last_y;
                    this.colorbar_last_y = y;
                    if dy.abs() > 0.1 {
                        let factor = (dy * 0.009).exp();
                        if this.primary_mapper.symmetric {
                            let b = (this.primary_mapper.clip_max.abs() * factor).clamp(1e-4, 1e9);
                            this.primary_mapper.clip_min = -b;
                            this.primary_mapper.clip_max = b;
                        } else {
                            let mid =
                                0.5 * (this.primary_mapper.clip_min + this.primary_mapper.clip_max);
                            let half = (0.5
                                * (this.primary_mapper.clip_max - this.primary_mapper.clip_min)
                                * factor)
                                .max(1e-4);
                            this.primary_mapper.clip_min = mid - half;
                            this.primary_mapper.clip_max = mid + half;
                        }
                        this.dirty_luts = true;
                        this.dirty_random_img = true;
                        this.dirty_section_2d = true;
                        this.section_2d_dirty_axes = [true, true, true];
                        this.note_interactive_motion();
                        cx.notify();
                    }
                    return;
                } else if ev.pressed_button != Some(MouseButton::Left) && this.colorbar_dragging {
                    this.colorbar_dragging = false;
                    this.last_interact_at = None;
                    this.mark_frame_dirty();
                    cx.notify();
                }

                // Active camera / 3D slice drag
                if let Some(action) = this.drag_action {
                    let expected_btn = match action {
                        DragAction::Orbit | DragAction::SlideSlice { .. } => {
                            ev.pressed_button == Some(MouseButton::Left)
                        }
                        DragAction::Pan => matches!(
                            ev.pressed_button,
                            Some(MouseButton::Right) | Some(MouseButton::Middle)
                        ),
                    };
                    if !expected_btn {
                        this.drag_action = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    } else if let Some(prev) = this.last_mouse_pos {
                        let dx = f32::from(ev.position.x - prev.x);
                        let dy = f32::from(ev.position.y - prev.y);
                        this.last_mouse_pos = Some(ev.position);
                        match action {
                            DragAction::Orbit => {
                                this.camera.orbit(dx, dy);
                                this.sync_camera_to_active_3d_tab();
                                this.note_interactive_motion();
                                cx.notify();
                            }
                            DragAction::Pan => {
                                let bh = f32::from(this.viewport_bounds.get().size.height);
                                this.camera.pan_viewport(dx, dy, bh);
                                this.sync_camera_to_active_3d_tab();
                                this.note_interactive_motion();
                                cx.notify();
                            }
                            DragAction::SlideSlice { target, axis } => {
                                let b = this.viewport_bounds.get();
                                let frac_delta = this.camera.project_slice_drag(
                                    axis,
                                    dx,
                                    dy,
                                    f32::from(b.size.width).max(1.0),
                                    f32::from(b.size.height).max(1.0),
                                    this.volume.survey(),
                                    this.z_exaggeration,
                                );
                                let max_idx = this.slice_max_index(axis) as f32;
                                this.drag_accum_f =
                                    (this.drag_accum_f + frac_delta * max_idx).clamp(0.0, max_idx);
                                let next_idx = this.drag_accum_f.round() as usize;
                                match target {
                                    SliceRef::Primary(ax) => this.set_slice_index(ax, next_idx),
                                    SliceRef::Extra(id) => this.set_extra_slice_index(id, next_idx),
                                }
                                this.note_interactive_motion();
                                cx.notify();
                            }
                        }
                        return;
                    } else {
                        this.last_mouse_pos = Some(ev.position);
                        return;
                    }
                }

                // Track cursor position inside the 3D viewport for live footer X/Y readout
                let b = this.viewport_bounds.get();
                let lx = f32::from(ev.position.x - b.origin.x);
                let ly = f32::from(ev.position.y - b.origin.y);
                let bw = f32::from(b.size.width);
                let bh = f32::from(b.size.height);
                let new_cursor = if bw > 16.0 && bh > 16.0 && lx >= 0.0 && ly >= 0.0 && lx <= bw && ly <= bh {
                    Some((lx, ly))
                } else {
                    None
                };
                this.viewport_cursor_xy = new_cursor;

                // Throttled hover raycast: only repaint when rounded voxel or hovered slice changes!
                if this.context_menu_pos.is_none() {
                    let prev_slice = this.hovered_slice;
                    let prev_voxel = this.hovered_voxel;
                    let mhit = this.raycast_viewport_pos(ev.position);
                    let new_slice = mhit.map(|m| m.slice);
                    let new_voxel = mhit.map(|m| {
                        (
                            m.slice,
                            m.hit.il_f.round() as usize,
                            m.hit.xl_f.round() as usize,
                            m.hit.z_f.round() as usize,
                        )
                    });
                    this.hovered_slice = new_slice;
                    this.hovered_hit = mhit.map(|m| m.hit);
                    if new_voxel != prev_voxel || prev_slice != new_slice {
                        this.hovered_voxel = new_voxel;
                        this.hovered_amp = mhit.map(|m| this.sample_volume_at_hit(&m.hit));
                        if prev_slice != new_slice {
                            this.mark_frame_dirty();
                        }
                        cx.notify();
                    }
                }
            }))
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, _window, cx| {
                let (dy_lines, dy_px) = match ev.delta {
                    ScrollDelta::Lines(p) => (p.y, p.y * 28.0),
                    ScrollDelta::Pixels(p) => (f32::from(p.y) / 28.0, f32::from(p.y)),
                };
                if dy_px.abs() < 0.01 {
                    return;
                }
                if this.active_viz_tab != tab_idx {
                    this.focus_viz_tab(tab_idx);
                }
                if (ev.modifiers.shift || ev.modifiers.alt)
                    && let Some(sl_ref) = this.hovered_slice
                {
                    let step = if matches!(ev.delta, ScrollDelta::Lines(_)) {
                        if dy_lines > 0.0 { 1 } else { -1 }
                    } else {
                        this.scroll_3d_accum += dy_px;
                        if this.scroll_3d_accum.abs() < 24.0 {
                            return;
                        }
                        let s = (this.scroll_3d_accum / 24.0).trunc() as isize;
                        this.scroll_3d_accum -= s as f32 * 24.0;
                        s
                    };
                    match sl_ref {
                        SliceRef::Primary(ax) => this.nudge_slice(ax, step),
                        SliceRef::Extra(id) => this.nudge_extra_slice(id, step),
                    }
                    this.note_interactive_motion();
                } else {
                    let cursor_world = this.hovered_hit.map(|h| {
                        seis_interp::grid_to_scene(
                            this.volume.survey(),
                            h.il_f,
                            h.xl_f,
                            h.z_f,
                            this.z_exaggeration,
                        )
                    });
                    this.camera.zoom_toward(dy_px, cursor_world);
                    this.sync_camera_to_active_3d_tab();
                    this.note_interactive_motion();
                }
                cx.notify();
            }))
            // Live GPU-rendered 3D seismic canvas
            .child(
                canvas(
                    move |bounds, window, _cx| {
                        let scale = window.scale_factor();
                        let bw = ((f32::from(bounds.size.width) * scale).round() as u32).clamp(64, 3840);
                        let bh = ((f32::from(bounds.size.height) * scale).round() as u32).clamp(64, 2160);
                        bounds_cell.set(bounds);
                        if (bw, bh) != last_logical {
                            window.refresh();
                        }
                    },
                    move |bounds, _, window, _cx| {
                        if let Some(img) = frame_img.clone() {
                            let _ = window.paint_image(
                                bounds,
                                Corners::all(px(0.)),
                                img,
                                0,
                                false,
                            );
                        }
                    },
                )
                .size_full(),
            );

        // If wgpu failed to init, show clear error card
        if let Some(err) = &self.renderer_err {
            container = container.child(
                div()
                    .absolute()
                    .top(px(64.))
                    .left(px(24.))
                    .p(px(14.))
                    .rounded(px(8.))
                    .bg(rgb(0x3a1218))
                    .border_1()
                    .border_color(rgb(0xf87171))
                    .text_color(rgb(0xffffff))
                    .child(format!("3D Renderer Error: {err}")),
            );
        }

        // Empty-canvas onboarding callout when all 3D layers are currently hidden
        let anything_visible = self.show_inline
            || self.show_crossline
            || self.show_zslice
            || self.vol_render.enabled
            || self.extra_slices.iter().any(|s| s.visible)
            || self.horizons.iter().any(|h| h.visible)
            || self.faults.iter().any(|f| f.visible)
            || self.point_sets.iter().any(|p| p.visible)
            || self.polygons.iter().any(|p| p.visible)
            || self.show_interp_grid_box
            || self.wells.iter().any(|w| w.visible)
            || self.geobodies.iter().any(|g| g.visible);
        if !anything_visible && self.renderer_err.is_none() {
            container = container.child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .px(px(18.))
                            .py(px(14.))
                            .rounded(px(10.))
                            .bg(hud_bg())
                            .border_1()
                            .border_color(c(BORDER_STRONG))
                            .flex()
                            .flex_col()
                            .items_center()
                            .gap(px(8.))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                            .child(
                                div()
                                    .text_size(px(13.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("3D Canvas Ready — No Layers Checked"),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("Check volumes or slices in the Input Tree, press [1][2][3], or click below:"),
                            )
                            .child(
                                div()
                                    .id("empty-3d-show-slices")
                                    .px(px(12.))
                                    .py(px(6.))
                                    .rounded(px(6.))
                                    .bg(c(ACCENT_BLUE))
                                    .hover(|s| s.bg(c(crate::theme::ACCENT_BLUE_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            cx.stop_propagation();
                                            this.show_inline = true;
                                            this.show_crossline = true;
                                            this.sync_runtime_into_active_tab();
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Show Inline + Crossline"),
                            ),
                    ),
            );
        }

        // Active Pick Mode target badge (top-center)
        if in_pick_mode || self.interaction_mode == InteractionMode::SelectInterpGrid {
            let pick_label = match self.interaction_mode {
                InteractionMode::PickHorizonSeed => {
                    let h_name = self
                        .horizons
                        .get(self.active_horizon)
                        .map(|h| h.name.as_str())
                        .unwrap_or("Horizon");
                    format!(
                        "Picking Horizon: {h_name}  ·  Snap: {}  ·  Alt+Drag: Orbit  ·  Esc: Done",
                        self.tracker_cfg.event.name()
                    )
                }
                InteractionMode::PickFaultStick => {
                    let f_name = self
                        .faults
                        .get(self.active_fault)
                        .map(|f| f.name.as_str())
                        .unwrap_or("Fault");
                    format!("Picking Fault Stick: {f_name}  ·  Alt+Drag: Orbit  ·  Esc: Done")
                }
                InteractionMode::PickPoint => {
                    let p_name = self
                        .point_sets
                        .get(self.active_pointset)
                        .map(|p| p.name.as_str())
                        .unwrap_or("Points");
                    format!("Picking 3D Point: {p_name}  ·  Alt+Drag: Orbit  ·  Esc: Done")
                }
                InteractionMode::PickPolygon => {
                    let p_name = self
                        .polygons
                        .get(self.active_polygon)
                        .map(|p| p.name.as_str())
                        .unwrap_or("Polygon");
                    format!(
                        "Drawing Polygon: {p_name}  ·  Click Slice: Vertex  ·  Enter/Dbl-Click: Finish  ·  Esc: Done"
                    )
                }
                InteractionMode::SelectInterpGrid => {
                    let r = self.interp_grid;
                    format!(
                        "Grid Select: IL {}..{} · XL {}..{} · Z {}..{}  ·  Drag box in 2D Map/Section or run in Inspector  ·  Esc: Done",
                        r.il_min, r.il_max, r.xl_min, r.xl_max, r.z_min, r.z_max
                    )
                }
                _ => String::new(),
            };
            container = container.child(
                div()
                    .absolute()
                    .top(px(54.))
                    .left(px(12.))
                    .px(px(10.))
                    .py(px(4.))
                    .rounded(px(7.))
                    .bg(rgba(0x1d3458ee))
                    .border_1()
                    .border_color(c(ACCENT_BLUE))
                    .text_size(px(10.5))
                    .font_weight(gpui::FontWeight::MEDIUM)
                    .text_color(rgb(0xffffff))
                    .child(pick_label),
            );
        }

        // Active Flattened / RGT Domain HUD Banner (always visible in 3D when viewing a flattened or RGT cube!)
        if self.flatten_display_mode != FlattenDisplayMode::Original {
            let is_flat = self.flatten_display_mode == FlattenDisplayMode::Flattened;
            let accent = if is_flat { 0x34d399u32 } else { 0xf59e0bu32 };
            let set_lbl = self.active_flatten_set_short_label();
            let mode_lbl = if is_flat {
                format!("FLATTENED · {set_lbl}")
            } else {
                format!("RGT · {set_lbl}")
            };
            let has_rgt = self.active_rgt_entry().is_some();
            let mut dom_banner = div()
                .absolute()
                .top(px(54.))
                .right(px(12.))
                .px(px(9.))
                .py(px(5.))
                .rounded(px(8.))
                .bg(hud_bg())
                .border_1()
                .border_color(c(accent))
                .flex()
                .items_center()
                .gap(px(7.))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
                .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(accent)))
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .child(mode_lbl),
                )
                .child(
                    div()
                        .id("hud-unflatten-orig")
                        .px(px(7.))
                        .py(px(2.5))
                        .rounded(px(5.))
                        .bg(c(ACCENT_BLUE))
                        .hover(|s| s.bg(c(crate::theme::ACCENT_BLUE_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.set_flatten_display_mode(FlattenDisplayMode::Original);
                                cx.notify();
                            }),
                        )
                        .child("Unflatten → Original"),
                );
            if has_rgt {
                dom_banner = dom_banner.child(
                    div()
                        .id("hud-unflatten-interps")
                        .px(px(7.))
                        .py(px(2.5))
                        .rounded(px(5.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(BORDER_STRONG))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                cx.stop_propagation();
                                this.transform_interps_via_active_rgt(None, true, true, cx);
                                cx.notify();
                            }),
                        )
                        .child("Return Interps → Original"),
                );
            }
            container = container.child(dom_banner);
        }

        // Floating Zed-glass HUD overlays directly on the 3D scene
        container = container
            .child(self.render_3d_bbox_axis_labels(tab_idx, tab_id))
            .child(self.render_3d_contour_annotations(tab_idx, tab_id))
            .child(self.render_3d_structure_callouts(tab_idx, tab_id, cx))
            .child(self.render_hud_top_left(cx))
            .child(self.render_hud_top_right(cx))
            .child(self.render_agent_activity_hud(cx))
            .child(self.render_structure_highlight_strip(cx))
            .child(self.render_hud_right_colorbar(cx))
            .child(self.render_hud_orientation_triad(tab_idx, tab_id))
            .child(self.render_hud_bottom_left())
            .child(self.render_hud_bottom_right(tab_idx, tab_id, cx));

        if let Some(menu) = self.render_context_menu(cx) {
            container = container.child(menu);
        }

        container.into_any_element()
    }

    fn raycast_viewport_pos(&self, pos: gpui::Point<Pixels>) -> Option<MultiSlicePickHit> {
        let b = self.viewport_bounds.get();
        let w = f32::from(b.size.width);
        let h = f32::from(b.size.height);
        if w < 16.0 || h < 16.0 {
            return None;
        }
        let lx = f32::from(pos.x - b.origin.x);
        let ly = f32::from(pos.y - b.origin.y);
        if lx < 0.0 || ly < 0.0 || lx > w || ly > h {
            return None;
        }
        let ndc_x = (lx / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (ly / h) * 2.0;
        let mut candidates = Vec::with_capacity(3 + self.extra_slices.len());
        if self.show_inline {
            candidates.push((
                SliceRef::Primary(SliceAxis::Inline),
                SliceAxis::Inline,
                self.il_idx,
            ));
        }
        if self.show_crossline {
            candidates.push((
                SliceRef::Primary(SliceAxis::Crossline),
                SliceAxis::Crossline,
                self.xl_idx,
            ));
        }
        if self.show_zslice {
            candidates.push((
                SliceRef::Primary(SliceAxis::ZSlice),
                SliceAxis::ZSlice,
                self.z_idx,
            ));
        }
        for sl in &self.extra_slices {
            if sl.visible {
                candidates.push((SliceRef::Extra(sl.id), sl.axis, sl.index));
            }
        }
        self.camera.pick_slices(
            ndc_x,
            ndc_y,
            w / h,
            self.volume.survey(),
            self.z_exaggeration,
            &candidates,
        )
    }

    fn render_hud_top_left(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.volume.survey();
        let il_lbl = format!("IL {}", s.inline.value_at(self.il_idx));
        let xl_lbl = format!("XL {}", s.crossline.value_at(self.xl_idx));
        let z_lbl = format!(
            "Z {:.0}{}",
            s.z.value_at(self.z_idx),
            s.z_domain.unit_label()
        );
        let hor_vis = self.horizons.iter().any(|h| h.visible);
        let flt_vis = self.faults.iter().any(|f| f.visible);
        let gb_vis = self.geobodies.iter().any(|g| g.visible);
        let poly_vis = self.polygons.iter().any(|p| p.visible);
        let well_vis = self.wells.iter().any(|w| w.visible);
        let hor_glass = self.horizon_opacity_3d < 0.85;
        let show_contours = self.show_horizon_contours;
        let has_horizon_diff = self.horizons.iter().any(|h| h.prev_z_grid.is_some());
        let show_hdiff = self.show_horizon_diff_3d;
        let proposed_count = self
            .structures
            .iter()
            .filter(|s| s.visible && s.status == seis_interp::StructureStatus::Proposed)
            .count();
        let show_branch_chip = !self.scenarios.is_default_single_branch();
        let active_branch_name = self.scenarios.active_branch.clone();
        let branch_count = self.scenarios.branches.len().max(1);

        div()
            .absolute()
            .top(px(12.))
            .left(px(12.))
            .flex()
            .items_center()
            .gap(px(5.))
            .px(px(8.))
            .py(px(6.))
            .rounded(px(9.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(self.hud_slice_chip(
                "chip-il",
                il_lbl,
                self.show_inline,
                ACCENT_INLINE,
                Some(SliceAxis::Inline),
                cx,
            ))
            .child(self.hud_slice_chip(
                "chip-xl",
                xl_lbl,
                self.show_crossline,
                ACCENT_CROSSLINE,
                Some(SliceAxis::Crossline),
                cx,
            ))
            .child(self.hud_slice_chip(
                "chip-z",
                z_lbl,
                self.show_zslice,
                ACCENT_ZSLICE,
                Some(SliceAxis::ZSlice),
                cx,
            ))
            .child(
                div()
                    .id("chip-add-slice")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(c(BG_CONTROL))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(3.))
                    .text_size(px(11.))
                    .text_color(c(ACCENT_ZSLICE))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.open_add_slice_dialog(SliceAxis::Inline, None);
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Plus, 10.5, ACCENT_ZSLICE))
                    .child("Slice"),
            )
            .child(div().w(px(1.)).h(px(14.)).bg(rgba(0xffffff22)).mx(px(2.)))
            .child(
                div()
                    .id("chip-cloud")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_CLOUD, self.vol_render.enabled))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_CLOUD, self.vol_render.enabled))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if self.vol_render.enabled {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.vol_render.enabled = !this.vol_render.enabled;
                            this.sync_runtime_into_active_tab();
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("3D Cloud"),
            )
            .child(
                div()
                    .id("chip-hor")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_HORIZON, hor_vis))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_HORIZON, hor_vis))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if hor_vis {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            for h in &mut this.horizons {
                                h.visible = !hor_vis;
                            }
                            this.sync_runtime_into_active_tab();
                            this.dirty_interp = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Horizon"),
            )
            .child(
                div()
                    .id("chip-hor-glass")
                    .px(px(7.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_HORIZON, hor_glass))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_HORIZON, hor_glass))
                    .cursor_pointer()
                    .text_size(px(11.))
                    .text_color(if hor_glass {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.horizon_opacity_3d = if this.horizon_opacity_3d < 0.85 {
                                1.0
                            } else {
                                0.68
                            };
                            this.dirty_interp = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child(if hor_glass { "Glass" } else { "Solid" }),
            )
            .when(has_horizon_diff, |el| {
                el.child(
                    div()
                        .id("chip-horizon-diff")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .bg(glass_chip_bg(0x38bdf8, show_hdiff))
                        .border_1()
                        .border_color(glass_chip_border(0x38bdf8, show_hdiff))
                        .cursor_pointer()
                        .text_size(px(11.))
                        .text_color(if show_hdiff {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.show_horizon_diff_3d = !this.show_horizon_diff_3d;
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        )
                        .child("ΔZ Diff"),
                )
            })
            .when(proposed_count > 0, |el| {
                el.child(
                    div()
                        .id("chip-accept-drafts")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .bg(glass_chip_bg(0x34d399, true))
                        .border_1()
                        .border_color(glass_chip_border(0x34d399, true))
                        .cursor_pointer()
                        .text_size(px(11.))
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                let mut n = 0usize;
                                for st in &mut this.structures {
                                    if st.status == seis_interp::StructureStatus::Proposed {
                                        st.status = seis_interp::StructureStatus::Confirmed;
                                        n += 1;
                                    }
                                }
                                for h in &mut this.hypotheses {
                                    if h.status == seis_interp::FindingStatus::Proposed {
                                        h.status = seis_interp::FindingStatus::Accepted;
                                    }
                                }
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                this.push_toast(
                                    crate::state::ToastLevel::Success,
                                    format!("Accepted {n} proposed draft structure(s)"),
                                );
                                cx.notify();
                            }),
                        )
                        .child(format!("✓ Accept Drafts ({proposed_count})")),
                )
            })
            .when(show_branch_chip, |d| {
                d.child(
                    div()
                        .id("chip-scenario-branch")
                        .px(px(8.))
                        .py(px(3.))
                        .rounded(px(6.))
                        .cursor_pointer()
                        .bg(rgba(0x7c3aed44))
                        .border_1()
                        .border_color(rgba(0xa78bfa99))
                        .hover(|s| s.bg(rgba(0x7c3aed66)))
                        .text_size(px(11.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if this.scenarios.branches.len() >= 2 {
                                    let cur_idx = this
                                        .scenarios
                                        .branches
                                        .iter()
                                        .position(|b| {
                                            b.name.eq_ignore_ascii_case(&this.scenarios.active_branch)
                                        })
                                        .unwrap_or(0);
                                    let next_name = this.scenarios.branches
                                        [(cur_idx + 1) % this.scenarios.branches.len()]
                                    .name
                                    .clone();
                                    let live = this.snapshot_workspace();
                                    if let Ok(restored) =
                                        this.scenarios.switch_branch(&next_name, &live)
                                    {
                                        this.push_undo_checkpoint(
                                            format!("Switch branch -> {next_name}"),
                                            None,
                                        );
                                        this.restore_workspace_snapshot(restored);
                                        this.push_toast(
                                            crate::state::ToastLevel::Info,
                                            format!("Switched to scenario branch '{next_name}'"),
                                        );
                                    }
                                }
                                cx.notify();
                            }),
                        )
                        .child(format!("⎇ {active_branch_name} ({branch_count})")),
                )
            })
            .child(
                div()
                    .id("chip-contours")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_HORIZON, show_contours))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_HORIZON, show_contours))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if show_contours {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.show_horizon_contours = !this.show_horizon_contours;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Contours"),
            )
            .child(
                div()
                    .id("chip-flt")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_FAULT, flt_vis))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_FAULT, flt_vis))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if flt_vis {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            for f in &mut this.faults {
                                f.visible = !flt_vis;
                            }
                            this.sync_runtime_into_active_tab();
                            this.dirty_interp = true;
                            this.dirty_section_2d = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Fault"),
            )
            .child(
                div()
                    .id("chip-gb")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(0xd946ef, gb_vis))
                    .border_1()
                    .border_color(glass_chip_border(0xd946ef, gb_vis))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if gb_vis {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            for g in &mut this.geobodies {
                                g.visible = !gb_vis;
                            }
                            this.sync_runtime_into_active_tab();
                            this.dirty_interp = true;
                            this.dirty_slice_interp = true;
                            this.dirty_section_2d = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Bodies"),
            )
            .child(
                div()
                    .id("chip-poly")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(0xfb923c, poly_vis))
                    .border_1()
                    .border_color(glass_chip_border(0xfb923c, poly_vis))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if poly_vis {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            for p in &mut this.polygons {
                                p.visible = !poly_vis;
                            }
                            this.sync_runtime_into_active_tab();
                            this.dirty_interp = true;
                            this.dirty_section_2d = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Polys"),
            )
            .child(
                div()
                    .id("chip-well")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_WELL, well_vis))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_WELL, well_vis))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if well_vis {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            for w in &mut this.wells {
                                w.visible = !well_vis;
                            }
                            this.sync_runtime_into_active_tab();
                            this.dirty_interp = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child("Well"),
            )
            .child(
                div()
                    .id("chip-coh")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(ACCENT_FAULT, self.overlay_enabled))
                    .border_1()
                    .border_color(glass_chip_border(ACCENT_FAULT, self.overlay_enabled))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .text_color(if self.overlay_enabled {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.overlay_enabled = !this.overlay_enabled;
                            this.refresh_all_slices();
                            if this.overlay_enabled {
                                this.auto_clip_overlay();
                            }
                            cx.notify();
                        }),
                    )
                    .child("Coherence"),
            )
            .child(div().w(px(1.)).h(px(14.)).bg(rgba(0xffffff22)).mx(px(2.)))
            .child({
                let has_flat = self.active_flattened_entry().is_some();
                let is_flat = self.flatten_display_mode == FlattenDisplayMode::Flattened;
                let lbl = if is_flat {
                    "Flattened ✓"
                } else if has_flat {
                    "Unflattened ⇄"
                } else {
                    "Flatten…"
                };
                div()
                    .id("chip-flatten-toggle")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(6.))
                    .bg(glass_chip_bg(0x34d399, is_flat))
                    .border_1()
                    .border_color(glass_chip_border(0x34d399, is_flat || has_flat))
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(11.5))
                    .font_weight(if is_flat {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if is_flat {
                        c(0x34d399)
                    } else if has_flat {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_flattened_view();
                            cx.notify();
                        }),
                    )
                    .child(lbl)
            })
            .into_any_element()
    }

    fn hud_slice_chip(
        &self,
        id: &'static str,
        label: String,
        active: bool,
        accent: u32,
        axis: Option<SliceAxis>,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .id(id)
            .flex()
            .items_center()
            .gap(px(5.))
            .px(px(8.))
            .py(px(3.))
            .rounded(px(6.))
            .bg(glass_chip_bg(accent, active))
            .border_1()
            .border_color(glass_chip_border(accent, active))
            .cursor_pointer()
            .text_size(px(11.5))
            .text_color(if active {
                c(TEXT_PRIMARY)
            } else {
                c(TEXT_MUTED)
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    if let Some(ax) = axis {
                        match ax {
                            SliceAxis::Inline => this.show_inline = !this.show_inline,
                            SliceAxis::Crossline => this.show_crossline = !this.show_crossline,
                            SliceAxis::ZSlice => this.show_zslice = !this.show_zslice,
                        }
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_scroll_wheel(cx.listener(move |this, ev: &ScrollWheelEvent, _, cx| {
                cx.stop_propagation();
                if let Some(ax) = axis {
                    let dy = match ev.delta {
                        ScrollDelta::Lines(p) => p.y,
                        ScrollDelta::Pixels(p) => f32::from(p.y),
                    };
                    if dy.abs() > 0.01 {
                        this.nudge_slice(ax, if dy > 0.0 { 1 } else { -1 });
                        cx.notify();
                    }
                }
            }))
            .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(c(accent)))
            .child(label)
            .into_any_element()
    }

    fn render_hud_top_right(&self, cx: &mut Context<Self>) -> AnyElement {
        div()
            .absolute()
            .top(px(12.))
            .right(px(12.))
            .flex()
            .items_center()
            .gap(px(4.))
            .p(px(5.))
            .rounded(px(9.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(self.mode_chip("mode-orbit", InteractionMode::Navigate, Icon::MoveSlice, "Drag Slice", cx))
            .child(self.mode_chip("mode-slide", InteractionMode::SlideSlice, Icon::Orbit, "Orbit", cx))
            .child(self.mode_chip("mode-seed", InteractionMode::PickHorizonSeed, Icon::Horizon, "Seed", cx))
            .child(self.mode_chip("mode-fault", InteractionMode::PickFaultStick, Icon::Fault, "Fault", cx))
            .child(self.mode_chip("mode-point", InteractionMode::PickPoint, Icon::TargetPin, "Point", cx))
            .child(self.mode_chip("mode-polygon", InteractionMode::PickPolygon, Icon::Polygon, "Polygon", cx))
            .child(self.mode_chip("mode-grid", InteractionMode::SelectInterpGrid, Icon::GridBox, "Grid", cx))
            .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_STRONG)).mx(px(2.)))
            .child(
                div()
                    .id("hud-undo-pick")
                    .px(px(6.))
                    .py(px(4.))
                    .rounded(px(6.))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(11.))
                    .text_color(
                        if self.pick_undo_stack.is_empty() && !self.undo_stack.can_undo() {
                            c(TEXT_MUTED)
                        } else {
                            c(TEXT_PRIMARY)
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
                    .child(icon(
                        Icon::Undo,
                        12.5,
                        if self.pick_undo_stack.is_empty() && !self.undo_stack.can_undo() {
                            TEXT_MUTED
                        } else {
                            ACCENT_HORIZON
                        },
                    ))
                    .child("Undo"),
            )
            .child(
                div()
                    .id("hud-snap-png")
                    .px(px(6.))
                    .py(px(4.))
                    .rounded(px(6.))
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
                            this.export_3d_png_dialog();
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Camera, 12.5, ACCENT_ZSLICE))
                    .child("PNG"),
            )
            .into_any_element()
    }

    fn mode_chip(
        &self,
        id: &'static str,
        mode: InteractionMode,
        ic: Icon,
        label: &'static str,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let active = self.interaction_mode == mode;
        div()
            .id(id)
            .px(px(8.))
            .py(px(4.))
            .rounded(px(6.))
            .bg(if active { c(ACCENT_BLUE) } else { rgba(0x00000000) })
            .hover(move |s| {
                if active {
                    s.bg(c(ACCENT_BLUE))
                } else {
                    s.bg(c(BG_HOVER))
                }
            })
            .cursor_pointer()
            .flex()
            .items_center()
            .gap(px(4.))
            .text_size(px(11.5))
            .font_weight(if active {
                gpui::FontWeight::MEDIUM
            } else {
                gpui::FontWeight::NORMAL
            })
            .text_color(if active {
                rgb(0xffffff)
            } else {
                c(TEXT_SECONDARY)
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    if mode == InteractionMode::PickFaultStick {
                        let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                        if let Some(f) = this.faults.get_mut(fi) {
                            f.start_new_stick();
                        }
                    } else if mode == InteractionMode::PickPolygon && this.polygons.is_empty() {
                        this.add_new_polygon("General");
                    } else if mode == InteractionMode::SelectInterpGrid {
                        this.show_interp_grid_box = true;
                        this.dirty_interp = true;
                        this.mark_frame_dirty();
                    }
                    this.interaction_mode = mode;
                    cx.notify();
                }),
            )
            .child(icon(ic, 12.5, if active { 0xffffff } else { TEXT_SECONDARY }))
            .child(label)
            .into_any_element()
    }

    fn render_hud_right_colorbar(&self, cx: &mut Context<Self>) -> AnyElement {
        let (lo, hi) = self.primary_mapper.effective_range();
        let lut = self.primary_mapper.build_lut_256();
        let preset_short = match self.primary_mapper.preset {
            ColormapPreset::ArStandard => "AR Std",
            ColormapPreset::PetrelRwb => "Petrel",
            ColormapPreset::SeismicRwb => "RWB",
            ColormapPreset::SeismicBwr => "BWR",
            ColormapPreset::Grayscale => "Gray",
            ColormapPreset::Spectrum => "Spec",
            ColormapPreset::Viridis => "Viri",
            ColormapPreset::Turbo => "Turb",
            ColormapPreset::Coherence => "Coh",
            ColormapPreset::Terrain => "Terr",
            ColormapPreset::Roma => "Roma",
            ColormapPreset::PetrelStructure => "PetStr",
            ColormapPreset::OpendTect => "OpTect",
            ColormapPreset::Batlow => "Batlow",
        };

        div()
            .absolute()
            .right(px(12.))
            .top(px(64.))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(5.))
            .px(px(7.))
            .py(px(8.))
            .rounded(px(9.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!("{hi:.2}")),
            )
            .child(
                div()
                    .id("hud-colorbar-drag")
                    .w(px(16.))
                    .h(px(164.))
                    .rounded(px(4.))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .cursor_ns_resize()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                            cx.stop_propagation();
                            if ev.click_count >= 2 {
                                this.auto_clip_primary();
                                cx.notify();
                                return;
                            }
                            this.colorbar_dragging = true;
                            this.colorbar_last_y = f32::from(ev.position.y);
                        }),
                    )
                    .child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                let steps = 64usize;
                                let sh = f32::from(bounds.size.height) / steps as f32;
                                for s in 0..steps {
                                    let idx = 255 - (s * 255) / (steps - 1);
                                    let col = lut[idx];
                                    let hex = ((col[0] as u32) << 16)
                                        | ((col[1] as u32) << 8)
                                        | (col[2] as u32);
                                    window.paint_quad(gpui::fill(
                                        Bounds::new(
                                            point(
                                                bounds.origin.x,
                                                bounds.origin.y + px(s as f32 * sh),
                                            ),
                                            gpui::size(bounds.size.width, px(sh + 0.6)),
                                        ),
                                        rgb(hex),
                                    ));
                                }
                            },
                        )
                        .size_full(),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!("{lo:.2}")),
            )
            .child(
                div()
                    .id("hud-cycle-cmap")
                    .px(px(6.))
                    .py(px(2.5))
                    .rounded(px(4.))
                    .bg(if self.palette_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.))
                    .text_color(c(TEXT_PRIMARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.palette_menu_open = !this.palette_menu_open;
                            cx.notify();
                        }),
                    )
                    .child(format!("{preset_short} ▾")),
            )
            .into_any_element()
    }

    /// Resolve the live camera owning `tab_idx` (matches `ensure_rendered_frame_for_tab`).
    fn camera_for_3d_tab(&self, tab_idx: usize) -> &seis_render::OrbitCamera {
        if tab_idx == self.active_viz_tab {
            &self.camera
        } else {
            self.viz_tabs
                .get(tab_idx)
                .and_then(|t| t.camera.as_ref())
                .unwrap_or(&self.camera)
        }
    }

    /// Resolve the exact camera that rendered `tab_id`'s currently displayed GPU framebuffer,
    /// keeping 3D labels, contour elevations, and triad locked 1:1 to the painted cube pixels.
    fn rendered_camera_for_3d_tab(&self, tab_idx: usize, tab_id: u64) -> &seis_render::OrbitCamera {
        self.tab_caches
            .get(&tab_id)
            .and_then(|c| c.rendered_camera.as_ref())
            .unwrap_or_else(|| self.camera_for_3d_tab(tab_idx))
    }

    /// Interactive 3D Orientation Triad & North Arrow honoring survey azimuth and the exact
    /// 3D view rotation of `tab_idx`'s rendered cube.
    fn render_hud_orientation_triad(&self, tab_idx: usize, tab_id: u64) -> AnyElement {
        let cam = self.rendered_camera_for_3d_tab(tab_idx, tab_id);
        let az = self.volume.survey().azimuth_deg.to_radians();
        let view_rot =
            glam::Mat3::from_mat4(glam::Mat4::look_at_rh(cam.eye(), cam.target, glam::Vec3::Y));
        // Survey axes in scene coordinates: +X = XL, -Z = IL, -Y = Depth down
        let north_world = glam::Vec3::new(az.sin(), 0.0, -az.cos());
        let east_world = glam::Vec3::new(az.cos(), 0.0, az.sin());
        let down_world = glam::Vec3::new(0.0, -1.0, 0.0);
        let pn = view_rot * north_world;
        let pe = view_rot * east_world;
        let pz = view_rot * down_world;

        div()
            .absolute()
            .bottom(px(82.))
            .left(px(12.))
            .w(px(58.))
            .h(px(58.))
            .rounded(px(9.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .child(
                canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let cx = f32::from(bounds.origin.x) + f32::from(bounds.size.width) * 0.5;
                        let cy = f32::from(bounds.origin.y) + f32::from(bounds.size.height) * 0.5;
                        let rad = 20.0f32;
                        let axes = [
                            (pn, rgb(0xf87171)), // North (Red)
                            (pe, rgb(0x34d399)), // East (Green)
                            (pz, rgb(0x38bdf8)), // Depth/Z (Blue)
                        ];
                        for (v, col) in axes {
                            let ex = cx + v.x * rad;
                            let ey = cy - v.y * rad;
                            let mut pb = gpui::PathBuilder::stroke(px(2.0));
                            pb.move_to(point(px(cx), px(cy)));
                            pb.line_to(point(px(ex), px(ey)));
                            if let Ok(path) = pb.build() {
                                window.paint_path(path, col);
                            }
                            window.paint_quad(
                                gpui::fill(
                                    Bounds::new(
                                        point(px(ex - 2.5), px(ey - 2.5)),
                                        gpui::size(px(5.), px(5.)),
                                    ),
                                    col,
                                )
                                .corner_radii(px(2.5)),
                            );
                        }
                    },
                )
                .size_full(),
            )
            .child(
                div()
                    .absolute()
                    .top(px(2.))
                    .left(px(5.))
                    .text_size(px(8.5))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(c(ACCENT_INLINE))
                    .child("N"),
            )
            .child(
                div()
                    .absolute()
                    .bottom(px(2.))
                    .right(px(5.))
                    .text_size(px(8.))
                    .text_color(c(ACCENT_ZSLICE))
                    .child("Z"),
            )
            .into_any_element()
    }

    fn render_hud_bottom_left(&self) -> AnyElement {
        let s = self.volume.survey();
        let narrow = f32::from(self.viewport_bounds.get().size.width) < 760.0;
        let probe = if let Some(h) = self.hovered_hit {
            let il_v = s.inline.start as f32 + h.il_f * s.inline.step as f32;
            let xl_v = s.crossline.start as f32 + h.xl_f * s.crossline.step as f32;
            let z_v = s.z.start + h.z_f * s.z.step;
            let slice_lbl = match self.hovered_slice {
                Some(SliceRef::Extra(id)) => self
                    .extra_slices
                    .iter()
                    .find(|sl| sl.id == id)
                    .map(|sl| sl.name.clone())
                    .unwrap_or_else(|| h.axis.label().to_string()),
                _ => h.axis.label().to_string(),
            };
            let amp = self
                .hovered_amp
                .map(|a| format!("  ·  Amp {a:+.3}"))
                .unwrap_or_default();
            format!(
                "{slice_lbl}  ·  IL {il_v:.0}  XL {xl_v:.0}  Z {z_v:.1} {}{amp}",
                s.z_domain.unit_label()
            )
        } else if narrow {
            format!("{} · Alt+Drag: Orbit", self.primary_attrib.display_name())
        } else {
            format!(
                "{}  ·  Drag Slice: Move  ·  Alt+Drag: Orbit  ·  Shift+Click: Pick Seed  ·  Dbl-Click: Focus",
                self.primary_attrib.display_name()
            )
        };

        div()
            .absolute()
            .bottom(px(12.))
            .left(px(12.))
            .max_w(px(if narrow { 300. } else { 620. }))
            .overflow_hidden()
            .px(px(10.))
            .py(px(5.))
            .rounded(px(8.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .text_size(px(11.))
            .text_color(c(TEXT_PRIMARY))
            .child(probe)
            .into_any_element()
    }

    fn render_hud_bottom_right(
        &self,
        tab_idx: usize,
        tab_id: u64,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let tid = tab_id as usize;
        let cam_btn = |id: &'static str,
                       label: &'static str,
                       cb: Box<dyn Fn(&mut SeisWorkstation)>| {
            div()
                .id((id, tid))
                .px(px(7.))
                .py(px(3.))
                .rounded(px(5.))
                .bg(rgba(0x00000000))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(11.))
                .text_color(c(TEXT_PRIMARY))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        if this.active_viz_tab != tab_idx {
                            this.focus_viz_tab(tab_idx);
                        }
                        cb(this);
                        this.sync_camera_to_active_3d_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }),
                )
                .child(label)
        };

        div()
            .absolute()
            .bottom(px(12.))
            .right(px(12.))
            .flex()
            .items_center()
            .gap(px(2.))
            .p(px(4.))
            .rounded(px(8.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation())
            .child(cam_btn("cam-iso", "Iso", Box::new(|w| w.camera.reset_isometric())))
            .child(cam_btn("cam-top", "Top", Box::new(|w| w.camera.view_top_down())))
            .child(cam_btn("cam-il", "IL", Box::new(|w| w.camera.view_inline())))
            .child(cam_btn("cam-xl", "XL", Box::new(|w| w.camera.view_crossline())))
            .child(cam_btn("cam-fit", "Fit", Box::new(|w| w.camera.fit_all())))
            .into_any_element()
    }

    /// Sleek floating Live Canvas Agent Activity HUD pill shown while the AI Agent or
    /// auto-interpretation pipeline is scanning, picking, or inspecting the scene.
    pub fn render_agent_activity_hud(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(act) = self.agent_activity.as_ref() else {
            return div().into_any_element();
        };
        let elapsed = act.updated_at.elapsed().as_secs_f32();
        if !act.active && elapsed > 3.5 {
            return div().into_any_element();
        }
        let dot_col = if act.active { 0x22d3ee } else { 0x34d399 };
        let focus_pt = act.focus_grid;
        let mut pill = div()
            .id("agent-live-canvas-hud")
            .absolute()
            .top(px(46.))
            .right(px(62.))
            .px(px(9.))
            .py(px(4.))
            .rounded(px(999.))
            .bg(rgba(0x0c1424e6))
            .border_1()
            .border_color(c(dot_col))
            .flex()
            .items_center()
            .gap(px(6.))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(dot_col)));
        if !act.tool_name.is_empty() {
            pill = pill.child(
                div()
                    .px(px(5.))
                    .py(px(1.))
                    .rounded(px(4.))
                    .bg(c(0x132033))
                    .text_size(px(8.5))
                    .text_color(c(0x7dd3fc))
                    .child(act.tool_name.clone()),
            );
        }
        pill = pill.child(
            div()
                .text_size(px(9.5))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(c(TEXT_PRIMARY))
                .child(act.label.clone()),
        );

        if let Some(pt) = focus_pt {
            pill = pill.child(
                div()
                    .id("agent-hud-jump")
                    .px(px(5.))
                    .py(px(1.))
                    .rounded(px(4.))
                    .bg(c(0x162235))
                    .hover(|s| s.bg(c(ACCENT_BLUE)))
                    .cursor_pointer()
                    .text_size(px(8.5))
                    .text_color(c(0x7dd3fc))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.focus_grid_point(pt);
                            cx.notify();
                        }),
                    )
                    .child("Focus"),
            );
        }
        pill.into_any_element()
    }

    /// Unified On-Canvas Geological Structure Spotlight Strip shared by BOTH 3D and 2D views!
    /// Displays `[All]` + one pill per structure category present in the survey + `[Labels]`
    /// plus a 5-second "Sketch & Tag" bar whenever a polygon is active.
    pub fn render_structure_highlight_strip(&self, cx: &mut Context<Self>) -> AnyElement {
        let cats = seis_interp::summarize_structure_categories(&self.structures);
        let active_cat = self.highlight.category_filter.as_deref();
        let any_hl = self.highlight.is_spotlight_active();

        let mut bar = div()
            .id("canvas-structure-strip")
            .absolute()
            .bottom(px(46.))
            .left(px(12.))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(4.))
            .px(px(6.))
            .py(px(4.))
            .rounded(px(8.))
            .bg(hud_bg())
            .border_1()
            .border_color(hud_border())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation());

        // [All] chip
        bar = bar.child(
            div()
                .id("hl-cat-all")
                .px(px(7.))
                .py(px(2.5))
                .rounded(px(5.))
                .bg(if !any_hl {
                    c(ACCENT_BLUE)
                } else {
                    c(BG_CONTROL)
                })
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(10.))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(if !any_hl {
                    rgb(0xffffff)
                } else {
                    c(TEXT_SECONDARY)
                })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.spotlight_category(None);
                        cx.notify();
                    }),
                )
                .child("All"),
        );

        // Dynamic geological category spotlight pills (Fault, Salt Diapir, Gas Show, Horizon, Custom...)
        for (idx, (kind, count, accent)) in cats.into_iter().enumerate() {
            let is_sel = active_cat.is_some_and(|c| c.eq_ignore_ascii_case(&kind));
            let k_click = kind.clone();
            bar = bar.child(
                div()
                    .id(("hl-cat-pill", idx))
                    .px(px(7.))
                    .py(px(2.5))
                    .rounded(px(5.))
                    .bg(if is_sel {
                        rgba((accent << 8) | 0x38)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(if is_sel {
                        rgb(accent)
                    } else {
                        rgba(0x00000000)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(10.))
                    .font_weight(if is_sel {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if is_sel {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.spotlight_category(Some(k_click.clone()));
                            cx.notify();
                        }),
                    )
                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(rgb(accent)))
                    .child(format!("{kind} · {count}")),
            );
        }

        // [Labels] toggle pill + 1-click 3D View Presets + Polygon 3D Rim/Tint/Fill style toggle
        bar = bar
            .child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_STRONG)).mx(px(2.)))
            .child(
                div()
                    .id("hl-poly-style")
                    .px(px(6.5))
                    .py(px(2.5))
                    .rounded(px(5.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.polygon_style_3d = this.polygon_style_3d.cycle_next();
                            this.dirty_interp = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child(format!("Poly: {}", self.polygon_style_3d.label())),
            );
        for (pi, preset) in crate::viz_tabs::Scene3dPreset::ALL.into_iter().enumerate() {
            let active = self.scene_3d_preset == preset;
            bar = bar.child(
                div()
                    .id(("scene-preset-pill", pi))
                    .px(px(6.5))
                    .py(px(2.5))
                    .rounded(px(5.))
                    .bg(if active {
                        rgba(0x38bdf834)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(if active {
                        c(ACCENT_ZSLICE)
                    } else {
                        rgba(0x00000000)
                    })
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(if active {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if active {
                        c(TEXT_PRIMARY)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.apply_3d_scene_preset(preset);
                            cx.notify();
                        }),
                    )
                    .child(preset.short_label()),
            );
        }
        bar = bar.child(
            div()
                .id("hl-toggle-labels")
                .px(px(7.))
                .py(px(2.5))
                .rounded(px(5.))
                .bg(if self.highlight.show_labels {
                    rgba(0x38bdf828)
                } else {
                    c(BG_CONTROL)
                })
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(10.))
                .text_color(if self.highlight.show_labels {
                    c(ACCENT_ZSLICE)
                } else {
                    c(TEXT_MUTED)
                })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.highlight.show_labels = !this.highlight.show_labels;
                        this.mark_frame_dirty();
                        cx.notify();
                    }),
                )
                .child(if self.highlight.show_labels {
                    "Labels ON"
                } else {
                    "Labels"
                }),
        );

        // 5-second "Sketch & Tag" inline bar when user is drawing/selecting a polygon with >= 3 vertices
        if let Some(poly) = self.polygons.get(self.active_polygon)
            && poly.vertices.len() >= 3
            && self.interaction_mode == InteractionMode::PickPolygon
        {
            let pi = self.active_polygon;
            let pname = poly.name.clone();
            bar = bar.child(div().w(px(1.)).h(px(14.)).bg(c(BORDER_STRONG)).mx(px(2.)));
            bar = bar.child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Tag:"),
            );
            for (ti, tag) in ["Salt Diapir", "Gas Show", "Fault", "Channel", "Closure"]
                .into_iter()
                .enumerate()
            {
                let acc = seis_interp::structure_kind_accent_hex(tag);
                let pname_c = pname.clone();
                bar = bar.child(
                    div()
                        .id(("sketch-tag-btn", ti))
                        .px(px(6.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(rgba((acc << 8) | 0x26))
                        .hover(|s| s.bg(rgb(acc)))
                        .cursor_pointer()
                        .text_size(px(9.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                if let Some(sid) = this.promote_polygon_to_structure(pi, tag) {
                                    this.push_toast(
                                        crate::state::ToastLevel::Success,
                                        format!("Tagged '{pname_c}' as {tag} (#{sid})"),
                                    );
                                }
                                cx.notify();
                            }),
                        )
                        .child(tag),
                );
            }
            let p_ext = poly.name.clone();
            let p_cat = poly.category.clone();
            bar = bar.child(
                div()
                    .id("sketch-extend-3d")
                    .px(px(7.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(c(ACCENT_BLUE))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xffffff))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            this.agent_chat.open = true;
                            let prompt = format!(
                                "Use my sketched polygon '{p_ext}' (category '{p_cat}') as a 3D mask to run seistect_seismic_structure_scan (choose the best attribute—e.g. Coherence/Chaos for Salt Diapir or Sweetness/Amplitude for Gas Show), extract the full 3D structure, register it with seistect_manage_structures, and spotlight it with seistect_highlight_structures."
                            );
                            this.submit_agent_chat_prompt(prompt, window, cx);
                            cx.notify();
                        }),
                    )
                    .child("✦ Extend 3D"),
            );
        }

        bar.into_any_element()
    }

    /// Projected PaleoScan / Petrel / OpendTect 3D Survey Bounding-Box Coordinate Tick Labels.
    /// Automatically attaches XL, IL, and Depth/TWT ticks to the camera-facing exterior cube edges
    /// with screen-space collision culling so labels stay crisp and legible from every orbit angle.
    fn render_3d_bbox_axis_labels(&self, tab_idx: usize, tab_id: u64) -> AnyElement {
        if !self.show_bbox {
            return div().into_any_element();
        }
        let b = self
            .tab_caches
            .get(&tab_id)
            .map(|c| c.viewport_bounds.get())
            .unwrap_or_else(|| self.viewport_bounds.get());
        let vw = f32::from(b.size.width);
        let vh = f32::from(b.size.height);
        if vw < 120.0 || vh < 120.0 {
            return div().into_any_element();
        }

        let survey = self.volume.survey();
        let h = survey.scene_half_extents(self.z_exaggeration);
        let cam = self.rendered_camera_for_3d_tab(tab_idx, tab_id);
        let aspect = vw / vh;
        let vp = cam.view_proj(aspect);
        let eye = cam.eye();

        let project = |world: glam::Vec3| -> Option<(f32, f32)> {
            let clip = vp * glam::Vec4::new(world.x, world.y, world.z, 1.0);
            if clip.w <= 0.05 {
                return None;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x < -0.95
                || ndc.x > 0.95
                || ndc.y < -0.92
                || ndc.y > 0.92
                || ndc.z < 0.0
                || ndc.z > 1.0
            {
                return None;
            }
            let sx = (ndc.x * 0.5 + 0.5) * vw;
            let sy = (0.5 - ndc.y * 0.5) * vh;
            if sx < 24.0 || sx > vw - 66.0 || sy < 52.0 || sy > vh - 38.0 {
                return None;
            }
            Some((sx, sy))
        };

        let mut placed: Vec<(f32, f32)> = Vec::new();
        let mut ticks_out: Vec<(f32, f32, String, u32, bool)> = Vec::new();
        let mut emit_tick = |sx: f32, sy: f32, txt: String, col_hex: u32, is_header: bool| {
            let overlaps = placed
                .iter()
                .any(|&(px_x, px_y)| (px_x - sx).abs() < 46.0 && (px_y - sy).abs() < 16.0);
            if overlaps {
                return;
            }
            placed.push((sx, sy));
            ticks_out.push((sx, sy, txt, col_hex, is_header));
        };

        let tick_out = h.x.min(h.z) * 0.075;
        let xl_edge_z = if eye.z >= 0.0 { h.z + tick_out } else { -h.z - tick_out };
        let il_edge_x = if eye.x >= 0.0 { h.x + tick_out } else { -h.x - tick_out };

        // Crossline ticks along the camera-facing bottom XL edge
        let xl_ticks = crate::view_2d::compute_nice_grid_ticks(
            survey.crossline.start as f32,
            survey.crossline.stop as f32,
            0.0,
            1.0,
            6,
            true,
        );
        for (i, &(u, val)) in xl_ticks.major.iter().enumerate() {
            let gx = (u * 2.0 - 1.0) * h.x;
            if let Some((sx, sy)) = project(glam::Vec3::new(gx, -h.y - 0.008, xl_edge_z)) {
                let lbl = if i == 0 {
                    format!("XL {}", crate::view_2d::format_axis_tick(val, xl_ticks.major_step))
                } else {
                    crate::view_2d::format_axis_tick(val, xl_ticks.major_step)
                };
                emit_tick(sx, sy, lbl, ACCENT_CROSSLINE, i == 0);
            }
        }

        // Inline ticks along the camera-facing bottom IL edge
        let il_ticks = crate::view_2d::compute_nice_grid_ticks(
            survey.inline.start as f32,
            survey.inline.stop as f32,
            0.0,
            1.0,
            6,
            true,
        );
        for (i, &(u, val)) in il_ticks.major.iter().enumerate() {
            let gz = (u * 2.0 - 1.0) * h.z;
            if let Some((sx, sy)) = project(glam::Vec3::new(il_edge_x, -h.y - 0.008, gz)) {
                let lbl = if i == 0 {
                    format!("IL {}", crate::view_2d::format_axis_tick(val, il_ticks.major_step))
                } else {
                    crate::view_2d::format_axis_tick(val, il_ticks.major_step)
                };
                emit_tick(sx, sy, lbl, ACCENT_INLINE, i == 0);
            }
        }

        // Pick the leftmost screen-space vertical Z pillar so depth/TWT ticks sit cleanly on the cube exterior!
        let corners = [
            (-1.0f32, -1.0f32),
            (1.0, -1.0),
            (-1.0, 1.0),
            (1.0, 1.0),
        ];
        let best_pillar = corners
            .iter()
            .filter_map(|&(sx_s, sz_s)| {
                let mid_p = glam::Vec3::new(sx_s * h.x, 0.0, sz_s * h.z);
                project(mid_p).map(|(px_s, _)| (px_s, sx_s, sz_s))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));

        if let Some((_, psx, psz)) = best_pillar {
            let z_unit = survey.z_domain.unit_label();
            let z_ticks = crate::view_2d::compute_nice_grid_ticks(
                survey.z.start,
                survey.z.stop(),
                0.0,
                1.0,
                5,
                false,
            );
            for (i, &(uz, val)) in z_ticks.major.iter().enumerate() {
                let gy = (1.0 - uz * 2.0) * h.y;
                let world = glam::Vec3::new(
                    psx * (h.x + tick_out * 0.9),
                    gy,
                    psz * (h.z + tick_out * 0.9),
                );
                if let Some((sx, sy)) = project(world) {
                    let num = crate::view_2d::format_axis_tick(val, z_ticks.major_step);
                    let lbl = if i == 0 {
                        format!("{num} {z_unit}")
                    } else {
                        num
                    };
                    emit_tick(sx - 12.0, sy, lbl, ACCENT_ZSLICE, i == 0);
                }
            }
        }

        let mut layer = div().absolute().inset_0();
        for (sx, sy, txt, col_hex, is_header) in ticks_out {
            layer = layer.child(
                div()
                    .absolute()
                    .left(px(sx - 20.0))
                    .top(px(sy - 7.5))
                    .px(px(4.))
                    .py(px(0.5))
                    .rounded(px(3.))
                    .bg(rgba(0x080c14c8))
                    .border_1()
                    .border_color(rgba((col_hex << 8) | if is_header { 0x88 } else { 0x38 }))
                    .text_size(px(if is_header { 8.5 } else { 8.0 }))
                    .font_weight(if is_header {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::MEDIUM
                    })
                    .text_color(if is_header {
                        rgb(col_hex)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .child(txt),
            );
        }
        layer.into_any_element()
    }

    /// Projected 3D cartographic elevation annotations placed cleanly along each contour level
    /// of every visible 3D horizon grid (major index contours with physical units + minor contours
    /// wherever screen-space clearance permits; pointer-transparent so orbiting & picking stay fluid).
    fn render_3d_contour_annotations(&self, tab_idx: usize, tab_id: u64) -> AnyElement {
        if !self.show_horizon_contours
            || self.contour_label_mode == ContourLabelMode::Off
            || self.contour_opacity <= 0.02
            || self.horizons.is_empty()
        {
            return div().into_any_element();
        }
        let b = self
            .tab_caches
            .get(&tab_id)
            .map(|c| c.viewport_bounds.get())
            .unwrap_or_else(|| self.viewport_bounds.get());
        let vw = f32::from(b.size.width);
        let vh = f32::from(b.size.height);
        if vw < 120.0 || vh < 120.0 {
            return div().into_any_element();
        }

        let tab_cam = self.rendered_camera_for_3d_tab(tab_idx, tab_id);
        let tab_vis = self.viz_tabs.get(tab_idx).map(|t| &t.vis);
        let survey = self.volume.survey();
        let spotlight = self.highlight.is_spotlight_active();
        let is_interacting = tab_idx == self.active_viz_tab && self.is_actively_interacting();
        // During active camera/slice drags, show only major index contour elevations (capped at 18)
        // for silky 60 FPS orbiting, then immediately restore full major+minor annotations on settle.
        let major_only = is_interacting || self.contour_label_mode == ContourLabelMode::MajorOnly;
        let max_labels = if is_interacting { 18usize } else { 64usize };

        #[inline]
        fn mix_u64(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        }

        let mut cache_key = 0xcbf29ce484222325u64;
        mix_u64(&mut cache_key, tab_cam.yaw.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.pitch.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.distance.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.target.x.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.target.y.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.target.z.to_bits() as u64);
        mix_u64(&mut cache_key, tab_cam.fov_y_rad.to_bits() as u64);
        mix_u64(&mut cache_key, vw.round() as u64);
        mix_u64(&mut cache_key, vh.round() as u64);
        mix_u64(&mut cache_key, self.contour_label_mode as u64);
        mix_u64(&mut cache_key, self.contour_opacity.to_bits() as u64);
        mix_u64(&mut cache_key, major_only as u64);
        mix_u64(&mut cache_key, max_labels as u64);
        mix_u64(&mut cache_key, self.z_exaggeration.to_bits() as u64);
        mix_u64(&mut cache_key, survey.n_il() as u64);
        mix_u64(&mut cache_key, survey.n_xl() as u64);
        mix_u64(&mut cache_key, survey.n_z() as u64);
        mix_u64(&mut cache_key, spotlight as u64);

        let mut vis_horizons: Vec<(usize, u32, f32)> = Vec::new();
        for (h_idx, h) in self.horizons.iter().enumerate() {
            let vis = tab_vis
                .and_then(|v| v.horizons.get(h_idx).copied())
                .unwrap_or(h.visible);
            if !vis {
                continue;
            }
            let Some((ck, _)) = self.horizon_contours_cache.get(&h_idx) else {
                continue;
            };
            let hl_op = if spotlight {
                let gref = seis_interp::GeometryRef::Horizon(h.name.clone());
                match self.highlight.visual_for_member(&gref, &self.structures) {
                    seis_interp::HighlightVisual::Dimmed(d) => d.clamp(0.22, 0.45),
                    _ => 1.0f32,
                }
            } else {
                1.0f32
            };
            let hor_col = (((h.color[0].clamp(0.0, 1.0) * 255.0) as u32) << 16)
                | (((h.color[1].clamp(0.0, 1.0) * 255.0) as u32) << 8)
                | ((h.color[2].clamp(0.0, 1.0) * 255.0) as u32);
            mix_u64(&mut cache_key, h_idx as u64);
            mix_u64(&mut cache_key, ck.0 as u64);
            mix_u64(&mut cache_key, ck.1 as u64);
            mix_u64(&mut cache_key, ck.2 as u64);
            mix_u64(&mut cache_key, ck.3 as u64);
            mix_u64(&mut cache_key, ck.4 as u64);
            mix_u64(&mut cache_key, ck.5);
            mix_u64(&mut cache_key, hl_op.to_bits() as u64);
            mix_u64(&mut cache_key, hor_col as u64);
            vis_horizons.push((h_idx, hor_col, hl_op));
        }

        if vis_horizons.is_empty() {
            return div().into_any_element();
        }

        let render_labels = |labels: &[ProjectedContourLabel]| -> AnyElement {
            if labels.is_empty() {
                return div().into_any_element();
            }
            let mut layer = div().absolute().inset_0();
            for lb in labels {
                if lb.is_major {
                    layer = layer.child(
                        div()
                            .absolute()
                            .left(px(lb.sx))
                            .top(px(lb.sy))
                            .ml(px(-22.))
                            .mt(px(-8.))
                            .opacity(lb.opacity)
                            .px(px(4.5))
                            .py(px(1.))
                            .rounded(px(3.5))
                            .bg(rgba(0x090d14dc))
                            .border_l_2()
                            .border_color(rgb(lb.hor_col))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child(lb.text.clone()),
                    );
                } else {
                    layer = layer.child(
                        div()
                            .absolute()
                            .left(px(lb.sx))
                            .top(px(lb.sy))
                            .ml(px(-15.))
                            .mt(px(-6.5))
                            .opacity(lb.opacity * 0.88)
                            .px(px(3.))
                            .py(px(0.5))
                            .rounded(px(2.5))
                            .bg(rgba(0x090d14b2))
                            .text_size(px(7.5))
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(c(TEXT_SECONDARY))
                            .child(lb.text.clone()),
                    );
                }
            }
            layer.into_any_element()
        };

        if let Some(cache) = self.tab_caches.get(&tab_id) {
            let borrow = cache.contour_labels_cache.borrow();
            if let Some((cached_key, cached_labels)) = borrow.as_ref()
                && *cached_key == cache_key
            {
                return render_labels(cached_labels);
            }
        }

        let aspect = vw / vh;
        let vp = tab_cam.view_proj(aspect);
        let eye = tab_cam.eye();

        struct LabelCandidate {
            sx: f32,
            sy: f32,
            dist: f32,
            is_major: bool,
            level_key: i32,
            hor_col: u32,
            opacity: f32,
            h_idx: usize,
            lb_idx: usize,
        }

        let mut cands: Vec<LabelCandidate> = Vec::new();
        for &(h_idx, hor_col, hl_op) in &vis_horizons {
            let Some((_, cset)) = self.horizon_contours_cache.get(&h_idx) else {
                continue;
            };
            for (lb_idx, lb) in cset.labels.iter().enumerate() {
                if major_only && !lb.is_major {
                    continue;
                }
                let world = seis_interp::grid_to_scene(
                    survey,
                    lb.grid_pos[0],
                    lb.grid_pos[1],
                    lb.grid_pos[2],
                    self.z_exaggeration,
                ) + glam::Vec3::Y * 0.003;
                let clip = vp * glam::Vec4::new(world.x, world.y, world.z, 1.0);
                if clip.w <= 0.05 {
                    continue;
                }
                let ndc = clip.truncate() / clip.w;
                if ndc.x < -0.94
                    || ndc.x > 0.94
                    || ndc.y < -0.88
                    || ndc.y > 0.88
                    || ndc.z < 0.0
                    || ndc.z > 1.0
                {
                    continue;
                }
                let sx = (ndc.x * 0.5 + 0.5) * vw;
                let sy = (0.5 - ndc.y * 0.5) * vh;
                if sx < 26.0 || sx > vw - 66.0 || sy < 48.0 || sy > vh - 48.0 {
                    continue;
                }
                let dist = (world - eye).length();
                // Gentle perspective distance fade so foreground contours read crisply
                let dist_fade = (1.15 - (dist - 1.2).max(0.0) * 0.14).clamp(0.45, 1.0);
                cands.push(LabelCandidate {
                    sx,
                    sy,
                    dist,
                    is_major: lb.is_major,
                    level_key: (lb.level_phys * 100.0).round() as i32,
                    hor_col,
                    opacity: (hl_op * dist_fade * (0.45 + 0.55 * self.contour_opacity))
                        .clamp(0.22, 0.98),
                    h_idx,
                    lb_idx,
                });
            }
        }

        // Priority order: Major index contours closest-to-camera first, then minor contours
        cands.sort_by(|a, b| {
            b.is_major
                .cmp(&a.is_major)
                .then_with(|| a.dist.total_cmp(&b.dist))
        });

        // Screen-space decluttering: guarantee one clean label per visible contour level first,
        // then allow repeated labels along wide contours where screen space is clear!
        let mut accepted: Vec<LabelCandidate> = Vec::with_capacity(max_labels);
        let mut seen_levels: std::collections::HashSet<(usize, i32)> =
            std::collections::HashSet::new();
        let mut deferred: Vec<LabelCandidate> = Vec::new();

        let overlaps = |x: f32, y: f32, is_major: bool, placed: &[LabelCandidate]| -> bool {
            let (dx_min, dy_min) = if is_major { (46.0f32, 17.0f32) } else { (38.0f32, 14.5f32) };
            placed.iter().any(|p| {
                let wx = dx_min.max(if p.is_major { 46.0 } else { 38.0 });
                let wy = dy_min.max(if p.is_major { 17.0 } else { 14.5 });
                (p.sx - x).abs() < wx && (p.sy - y).abs() < wy
            })
        };

        // Pass 1: First representative for every (horizon, contour level)
        for cand in cands {
            let key = (cand.h_idx, cand.level_key);
            if !seen_levels.contains(&key) {
                if !overlaps(cand.sx, cand.sy, cand.is_major, &accepted) {
                    seen_levels.insert(key);
                    accepted.push(cand);
                } else {
                    deferred.push(cand);
                }
            } else {
                deferred.push(cand);
            }
            if accepted.len() >= max_labels {
                break;
            }
        }
        // Pass 2: Fill remaining clear slots with repeated labels along long contours
        for cand in deferred {
            if accepted.len() >= max_labels {
                break;
            }
            if !overlaps(cand.sx, cand.sy, cand.is_major, &accepted) {
                accepted.push(cand);
            }
        }

        let projected: Vec<ProjectedContourLabel> = accepted
            .into_iter()
            .filter_map(|cand| {
                let (_, cset) = self.horizon_contours_cache.get(&cand.h_idx)?;
                let lb = cset.labels.get(cand.lb_idx)?;
                let text: SharedString = if lb.is_major {
                    lb.text_with_unit.clone().into()
                } else {
                    lb.text.clone().into()
                };
                Some(ProjectedContourLabel {
                    sx: cand.sx,
                    sy: cand.sy,
                    is_major: cand.is_major,
                    text,
                    hor_col: cand.hor_col,
                    opacity: cand.opacity,
                })
            })
            .collect();

        let elem = render_labels(&projected);
        if let Some(cache) = self.tab_caches.get(&tab_id) {
            *cache.contour_labels_cache.borrow_mut() = Some((cache_key, projected));
        }
        elem
    }

    /// Projected 3D floating callout badges for visible `GeologicalStructure`s with priority
    /// ranking and 2D screen-space bounding-box collision culling so labels never overlap into a wall.
    /// Actively spotlighted structures always show clean badges even when global `Labels` is OFF.
    fn render_3d_structure_callouts(
        &self,
        tab_idx: usize,
        tab_id: u64,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let spotlight = self.highlight.is_spotlight_active();
        if (!self.highlight.show_labels && !spotlight) || self.structures.is_empty() {
            return div().into_any_element();
        }
        let b = self
            .tab_caches
            .get(&tab_id)
            .map(|c| c.viewport_bounds.get())
            .unwrap_or_else(|| self.viewport_bounds.get());
        let vw = f32::from(b.size.width);
        let vh = f32::from(b.size.height);
        if vw < 80.0 || vh < 80.0 {
            return div().into_any_element();
        }
        let aspect = vw / vh;
        let cam = self.rendered_camera_for_3d_tab(tab_idx, tab_id);
        let vp = cam.view_proj(aspect);
        let eye = cam.eye();
        let survey = self.volume.survey();

        let kind_priority = |k: &str| -> u8 {
            let kl = k.to_ascii_lowercase();
            if kl.contains("salt") || kl.contains("unconform") {
                6
            } else if kl.contains("channel") || kl.contains("chimney") {
                5
            } else if kl.contains("fault") && !kl.contains("polygonal") {
                4
            } else if kl.contains("mound") || kl.contains("gas show") {
                3
            } else if kl.contains("horizon") {
                2
            } else {
                1
            }
        };

        struct CalloutCand {
            sid: usize,
            sx: f32,
            sy: f32,
            est_w: f32,
            dist: f32,
            prio: u8,
            is_hl: bool,
            col: u32,
            name: String,
            kind: String,
        }

        let mut cands: Vec<CalloutCand> = Vec::new();
        for st in &self.structures {
            if !st.visible || st.status == seis_interp::StructureStatus::Archived {
                continue;
            }
            let is_hl = self.highlight.is_structure_highlighted(st);
            // When global Labels is OFF, only show actively spotlighted structures!
            if !self.highlight.show_labels && !is_hl {
                continue;
            }
            let world = seis_interp::grid_to_scene(
                survey,
                st.focus_grid[0] as f32,
                st.focus_grid[1] as f32,
                st.focus_grid[2] as f32,
                self.z_exaggeration,
            );
            let clip = vp * glam::Vec4::new(world.x, world.y, world.z, 1.0);
            if clip.w <= 0.05 {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x < -0.92
                || ndc.x > 0.92
                || ndc.y < -0.88
                || ndc.y > 0.88
                || ndc.z < 0.0
                || ndc.z > 1.0
            {
                continue;
            }
            let sx = ((ndc.x * 0.5 + 0.5) * vw).clamp(16.0, (vw - 170.0).max(16.0));
            let sy = ((0.5 - ndc.y * 0.5) * vh).clamp(56.0, (vh - 88.0).max(56.0));
            let est_w = (28.0 + (st.name.len() + st.kind.len()) as f32 * 5.6).clamp(84.0, 210.0);
            cands.push(CalloutCand {
                sid: st.id,
                sx,
                sy,
                est_w,
                dist: (world - eye).length(),
                prio: kind_priority(&st.kind),
                is_hl,
                col: st.color_hex(),
                name: st.name.clone(),
                kind: st.kind.clone(),
            });
        }

        // Priority order: spotlighted first, then major geological features, then closest to camera
        cands.sort_by(|a, b| {
            b.is_hl
                .cmp(&a.is_hl)
                .then_with(|| b.prio.cmp(&a.prio))
                .then_with(|| a.dist.total_cmp(&b.dist))
        });

        let max_badges = if spotlight { 16usize } else { 12usize };
        let mut placed: Vec<(f32, f32, f32)> = Vec::new(); // (sx, sy, est_w)
        let mut layer = div().absolute().inset_0();
        for cand in cands {
            if placed.len() >= max_badges {
                break;
            }
            let overlaps = placed.iter().any(|&(px_x, px_y, pw)| {
                let x_sep = 0.5 * (pw + cand.est_w) + 8.0;
                (px_x - cand.sx).abs() < x_sep && (px_y - cand.sy).abs() < 24.0
            });
            if overlaps && !cand.is_hl {
                continue;
            }
            placed.push((cand.sx, cand.sy, cand.est_w));

            let is_hl = cand.is_hl;
            let col = cand.col;
            let sid = cand.sid;
            let st_name = cand.name.clone();
            let st_kind = cand.kind.clone();
            let alpha_op = if !spotlight || is_hl { 0.96 } else { 0.30 };

            layer = layer.child(
                div()
                    .id(("st-3d-badge", sid))
                    .absolute()
                    .left(px(cand.sx))
                    .top(px(cand.sy))
                    .opacity(alpha_op)
                    .px(px(6.))
                    .py(px(2.5))
                    .rounded(px(6.))
                    .bg(if is_hl {
                        rgba((col << 8) | 0x44)
                    } else {
                        rgba(0x0b0e14d6)
                    })
                    .border_1()
                    .border_color(if is_hl { rgb(col) } else { rgba((col << 8) | 0x88) })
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
                                &format!("Analyze & verify @{st_name} ({st_kind}): "),
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    )
                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(rgb(col)))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(if is_hl {
                                gpui::FontWeight::BOLD
                            } else {
                                gpui::FontWeight::MEDIUM
                            })
                            .text_color(c(TEXT_PRIMARY))
                            .child(cand.name),
                    )
                    .child(
                        div()
                            .text_size(px(8.5))
                            .text_color(rgb(col))
                            .child(cand.kind),
                    ),
            );
        }
        layer.into_any_element()
    }

    fn render_context_menu(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let pos = self.context_menu_pos?;
        let hit = self.context_menu_hit;
        let b = self.viewport_bounds.get();
        let max_x = (f32::from(b.size.width) - 220.0).max(8.0);
        let max_y = (f32::from(b.size.height) - 280.0).max(8.0);
        let mx = f32::from(pos.x).clamp(8.0, max_x);
        let my = f32::from(pos.y).clamp(8.0, max_y);

        let mut menu = div()
            .id("viewport-ctx-menu")
            .absolute()
            .left(px(mx))
            .top(px(my))
            .w(px(210.))
            .flex()
            .flex_col()
            .gap(px(2.))
            .p(px(6.))
            .rounded(px(9.))
            .bg(c(0x161c28))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .on_scroll_wheel(|_, _, cx| cx.stop_propagation());

        if let Some(h) = hit {
            let s = self.volume.survey();
            let clicked_extra_id = match self.context_menu_slice {
                Some(SliceRef::Extra(id)) => Some(id),
                _ => None,
            };
            let clicked_title = clicked_extra_id
                .and_then(|id| self.extra_slices.iter().find(|sl| sl.id == id))
                .map(|sl| sl.name.clone())
                .unwrap_or_else(|| h.axis.label().to_string());
            let click_idx = match h.axis {
                SliceAxis::Inline => h.il_f.round() as usize,
                SliceAxis::Crossline => h.xl_f.round() as usize,
                SliceAxis::ZSlice => h.z_f.round() as usize,
            };
            let phys_il = s.inline.start as f32 + h.il_f * s.inline.step as f32;
            let phys_xl = s.crossline.start as f32 + h.xl_f * s.crossline.step as f32;
            let phys_z = s.z.start + h.z_f * s.z.step;
            let z_unit = s.z_domain.unit_label();
            let pin_tag = format!(
                "@[IL {:.0} (idx {}), XL {:.0} (idx {}), Z {:.0}{} (idx {})]",
                phys_il,
                h.il_f.round() as usize,
                phys_xl,
                h.xl_f.round() as usize,
                phys_z,
                z_unit,
                h.z_f.round() as usize
            );
            let ask_pin = pin_tag.clone();
            let ref_pin = pin_tag.clone();
            menu = menu
                .child(
                    div()
                        .px(px(8.))
                        .py(px(4.))
                        .text_size(px(11.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(ACCENT_ZSLICE))
                        .child(format!(
                            "{} · IL {:.0} XL {:.0} Z {:.0}{}",
                            clicked_title, phys_il, phys_xl, phys_z, z_unit
                        )),
                )
                .child(div().h(px(1.)).bg(c(0x283244)).my(px(2.)))
                .child(
                    div()
                        .id("ctx-ask-agent-here")
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(5.))
                        .bg(rgba(0x2563eb2a))
                        .hover(|s| s.bg(c(ACCENT_BLUE)))
                        .cursor_pointer()
                        .text_size(px(11.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.context_menu_pos = None;
                                this.record_canvas_pin(ask_pin.clone());
                                this.agent_chat.open = true;
                                this.insert_text_into_chat_composer(
                                    &format!("Inspect & interpret the geological structure at {ask_pin}: "),
                                    window,
                                    cx,
                                );
                                cx.notify();
                            }),
                        )
                        .child("✦ Ask Agent About This Spot"),
                )
                .child(
                    div()
                        .id("ctx-pin-agent-here")
                        .px(px(8.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(11.))
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.context_menu_pos = None;
                                this.record_canvas_pin(ref_pin.clone());
                                this.agent_chat.open = true;
                                this.insert_text_into_chat_composer(&format!("{ref_pin} "), window, cx);
                                cx.notify();
                            }),
                        )
                        .child("Pin Coordinate to Chat"),
                )
                .child(div().h(px(1.)).bg(c(0x283244)).my(px(2.)))
                .child(ctx_item(
                    "ctx-add-slice-here",
                    "Add New Slice Here",
                    cx,
                    move |this| {
                        this.open_add_slice_dialog(h.axis, Some(click_idx));
                    },
                ))
                .child(ctx_item(
                    "ctx-open-2d",
                    format!("Open 2D {} Window", h.axis.label()),
                    cx,
                    move |this| {
                        this.open_2d_window_for(h.axis);
                    },
                ))
                .child(ctx_item("ctx-move-here", "Move Primary Slices Here", cx, move |this| {
                    this.set_slice_index(SliceAxis::Inline, h.il_f.round() as usize);
                    this.set_slice_index(SliceAxis::Crossline, h.xl_f.round() as usize);
                    this.set_slice_index(SliceAxis::ZSlice, h.z_f.round() as usize);
                }))
                .child(ctx_item("ctx-seed", "Drop Horizon Seed & Track", cx, move |this| {
                    this.pick_horizon_seed_at_hit(h);
                }))
                .child(ctx_item("ctx-point", "Add 3D Point Here", cx, move |this| {
                    this.pick_point_at(h.il_f, h.xl_f, h.z_f);
                }))
                .child(ctx_item("ctx-fault", "Add Fault Stick Point", cx, move |this| {
                    this.pick_fault_at_hit(h);
                }))
                .child(ctx_item("ctx-focus", "Focus Camera Here", cx, move |this| {
                    this.camera.target = seis_interp::grid_to_scene(
                        this.volume.survey(),
                        h.il_f,
                        h.xl_f,
                        h.z_f,
                        this.z_exaggeration,
                    );
                    this.sync_camera_to_active_3d_tab();
                    this.mark_frame_dirty();
                }))
                .child(div().h(px(1.)).bg(c(0x283244)).my(px(2.)));

            if let Some(eid) = clicked_extra_id {
                menu = menu
                    .child(ctx_item("ctx-extra-cmap", "Cycle Slice Colormap", cx, move |this| {
                        this.cycle_extra_slice_colormap(eid);
                    }))
                    .child(ctx_item("ctx-extra-hide", "Hide This Slice", cx, move |this| {
                        if let Some(sl) = this.extra_slices.iter_mut().find(|s| s.id == eid) {
                            sl.visible = false;
                        }
                        this.sync_runtime_into_active_tab();
                        this.dirty_extra_slices = true;
                        this.mark_frame_dirty();
                    }))
                    .child(ctx_item("ctx-extra-rm", "Remove This Slice", cx, move |this| {
                        this.remove_extra_slice(eid);
                    }));
            } else {
                menu = menu
                    .child(ctx_item(
                        "ctx-solo",
                        format!("Solo {}", h.axis.label()),
                        cx,
                        move |this| {
                            this.show_inline = h.axis == SliceAxis::Inline;
                            this.show_crossline = h.axis == SliceAxis::Crossline;
                            this.show_zslice = h.axis == SliceAxis::ZSlice;
                            this.sync_runtime_into_active_tab();
                            this.mark_frame_dirty();
                        },
                    ))
                    .child(ctx_item(
                        "ctx-hide",
                        format!("Hide {}", h.axis.label()),
                        cx,
                        move |this| {
                            match h.axis {
                                SliceAxis::Inline => this.show_inline = false,
                                SliceAxis::Crossline => this.show_crossline = false,
                                SliceAxis::ZSlice => this.show_zslice = false,
                            }
                            this.sync_runtime_into_active_tab();
                            this.mark_frame_dirty();
                        },
                    ));
            }
        }

        menu = menu
            .child(ctx_item("ctx-show-all", "Show All 3 Slices", cx, |this| {
                this.show_inline = true;
                this.show_crossline = true;
                this.show_zslice = true;
                this.sync_runtime_into_active_tab();
                this.mark_frame_dirty();
            }))
            .child(ctx_item("ctx-cloud", "Toggle 3D Volume Cloud", cx, |this| {
                this.vol_render.enabled = !this.vol_render.enabled;
                this.sync_runtime_into_active_tab();
                this.mark_frame_dirty();
            }))
            .child(ctx_item("ctx-reset", "Reset Camera (Iso)", cx, |this| {
                this.camera.reset_isometric();
                this.sync_camera_to_active_3d_tab();
                this.mark_frame_dirty();
            }));

        Some(menu.into_any_element())
    }

    /// Intentional Color Palette selector popover (with live color-ramp swatches, Reverse, and Auto-Clip).
    pub fn render_palette_popover(&self, cx: &mut Context<Self>) -> AnyElement {
        let selected_extra = match self.selected_node {
            TreeSelection::ExtraSlice(id) => self.extra_slices.iter().find(|s| s.id == id),
            _ => None,
        };
        let active_preset = selected_extra
            .map(|s| s.mapper.preset)
            .unwrap_or(self.primary_mapper.preset);
        let active_reverse = selected_extra
            .map(|s| s.mapper.reverse)
            .unwrap_or(self.primary_mapper.reverse);
        let extra_id_opt = selected_extra.map(|s| s.id);
        let target_label = selected_extra
            .map(|s| format!("Slice: {}", s.name))
            .unwrap_or_else(|| "Primary Seismic (3D & 2D)".to_string());

        let mut list = div().flex().flex_col().gap(px(4.));
        let all_presets = ColormapPreset::ALL;
        for (i, &preset) in all_presets.iter().enumerate() {
            let selected = active_preset == preset;
            let preview_mapper = seis_core::ColorMapper {
                preset,
                reverse: active_reverse,
                ..seis_core::ColorMapper::default()
            };
            let lut = preview_mapper.build_lut_256();
            list = list.child(
                div()
                    .id(("pal-opt", i))
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if selected {
                        c(0x1b2b44)
                    } else {
                        c(0x111722)
                    })
                    .border_1()
                    .border_color(if selected {
                        c(ACCENT_BLUE)
                    } else {
                        c(0x232d3f)
                    })
                    .hover(|st| st.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            if let Some(eid) = extra_id_opt {
                                if let Some(sl) = this.extra_slices.iter_mut().find(|s| s.id == eid) {
                                    sl.mapper.preset = preset;
                                }
                                this.dirty_extra_slices = true;
                                this.dirty_frame = true;
                                this.status_msg = format!("Slice palette -> {}", preset.name());
                            } else {
                                this.set_primary_colormap(preset);
                            }
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(11.))
                            .font_weight(if selected {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(if selected {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .child(preset.name())
                            .child(if selected { "✓" } else { "" }),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(10.))
                            .rounded(px(3.))
                            .overflow_hidden()
                            .border_1()
                            .border_color(rgba(0xffffff22))
                            .child(
                                canvas(
                                    |_, _, _| {},
                                    move |bounds, _, window, _| {
                                        let steps = 48usize;
                                        let sw = f32::from(bounds.size.width) / steps as f32;
                                        for s in 0..steps {
                                            let idx = (s * 255) / (steps - 1);
                                            let col = lut[idx];
                                            let hex = ((col[0] as u32) << 16)
                                                | ((col[1] as u32) << 8)
                                                | (col[2] as u32);
                                            window.paint_quad(gpui::fill(
                                                Bounds::new(
                                                    point(
                                                        bounds.origin.x + px(s as f32 * sw),
                                                        bounds.origin.y,
                                                    ),
                                                    gpui::size(px(sw + 0.6), bounds.size.height),
                                                ),
                                                rgb(hex),
                                            ));
                                        }
                                    },
                                )
                                .size_full(),
                            ),
                    ),
            );
        }

        let card = div()
            .id("palette-popover-card")
            .w(px(270.))
            .p(px(12.))
            .rounded(px(10.))
            .bg(c(0x141a26))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .flex()
            .flex_col()
            .gap(px(8.))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pb(px(6.))
                    .border_b_1()
                    .border_color(c(0x232d3f))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(icon(Icon::Palette, 14.0, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child("Color Palette"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(9.5))
                                            .text_color(c(TEXT_MUTED))
                                            .child(target_label),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .id("pal-close-x")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.palette_menu_open = false;
                                    cx.notify();
                                }),
                            )
                            .child("×"),
                    ),
            )
            .child(list)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .pt(px(6.))
                    .border_t_1()
                    .border_color(c(0x232d3f))
                    .child(
                        div()
                            .id("pal-reverse-btn")
                            .flex_1()
                            .py(px(4.5))
                            .rounded(px(5.))
                            .bg(if active_reverse {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Some(eid) = extra_id_opt {
                                        if let Some(sl) =
                                            this.extra_slices.iter_mut().find(|s| s.id == eid)
                                        {
                                            sl.mapper.reverse = !sl.mapper.reverse;
                                        }
                                        this.dirty_extra_slices = true;
                                        this.dirty_frame = true;
                                    } else {
                                        this.primary_mapper.reverse = !this.primary_mapper.reverse;
                                        this.dirty_luts = true;
                                        this.dirty_section_2d = true;
                                        this.section_2d_dirty_axes = [true, true, true];
                                        this.dirty_random_img = true;
                                        this.invalidate_all_tab_2d_caches();
                                        this.dirty_frame = true;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(if active_reverse {
                                "Polarity: SEG Norm"
                            } else {
                                "Polarity: SEG Rev"
                            }),
                    )
                    .child(
                        div()
                            .id("pal-autoclip-btn")
                            .flex_1()
                            .py(px(4.5))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    if let Some(id) = extra_id_opt {
                                        if let Some(sl) =
                                            this.extra_slices.iter_mut().find(|s| s.id == id)
                                        {
                                            if sl.mapper.symmetric {
                                                let m = seis_core::ColorMapper::recommended_symmetric_clip(
                                                    sl.data.rms,
                                                    sl.data.p98_abs,
                                                );
                                                sl.mapper.clip_min = -m;
                                                sl.mapper.clip_max = m;
                                            } else {
                                                sl.mapper.clip_min = sl.data.min;
                                                sl.mapper.clip_max =
                                                    sl.data.max.max(sl.data.min + 1e-5);
                                            }
                                            this.dirty_extra_slices = true;
                                            this.dirty_frame = true;
                                        }
                                    } else {
                                        this.auto_clip_primary();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("RMS Clip"),
                    )
                    .child(
                        div()
                            .id("pal-softgain-btn")
                            .flex_1()
                            .py(px(4.5))
                            .rounded(px(5.))
                            .bg(if self.primary_mapper.gain_softness > 0.05 {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|st| st.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_size(px(10.0))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    let next_soft = |cur: f32| -> f32 {
                                        if cur < 0.05 {
                                            0.32
                                        } else if cur < 0.55 {
                                            0.72
                                        } else {
                                            0.0
                                        }
                                    };
                                    if let Some(id) = extra_id_opt {
                                        if let Some(sl) =
                                            this.extra_slices.iter_mut().find(|s| s.id == id)
                                        {
                                            sl.mapper.gain_softness =
                                                next_soft(sl.mapper.gain_softness);
                                            this.dirty_extra_slices = true;
                                            this.dirty_frame = true;
                                        }
                                    } else {
                                        this.primary_mapper.gain_softness =
                                            next_soft(this.primary_mapper.gain_softness);
                                        this.dirty_luts = true;
                                        this.dirty_section_2d = true;
                                        this.dirty_random_img = true;
                                        this.dirty_frame = true;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(if self.primary_mapper.gain_softness < 0.05 {
                                "Gain: Lin"
                            } else if self.primary_mapper.gain_softness < 0.55 {
                                "Gain: Petrel"
                            } else {
                                "Gain: AGC"
                            }),
                    ),
            );

        div()
            .id("palette-popover-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x04070d66))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    cx.stop_propagation();
                    this.palette_menu_open = false;
                    cx.notify();
                }),
            )
            .child(card)
            .into_any_element()
    }
}

fn ctx_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    cx: &mut Context<SeisWorkstation>,
    action: impl Fn(&mut SeisWorkstation) + 'static,
) -> AnyElement {
    div()
        .id(id.into())
        .px(px(8.))
        .py(px(5.))
        .rounded(px(5.))
        .hover(|s| s.bg(c(BG_HOVER)))
        .cursor_pointer()
        .text_size(px(12.))
        .text_color(c(TEXT_PRIMARY))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, _, _, cx| {
                cx.stop_propagation();
                this.context_menu_pos = None;
                action(this);
                cx.notify();
            }),
        )
        .child(label.into())
        .into_any_element()
}
