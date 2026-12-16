use gpui::{
    AnyElement, Bounds, Context, Corners, ElementId, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Pixels, ScrollDelta,
    ScrollWheelEvent, SharedString, Styled, Window, canvas, div, point, px, rgb, rgba,
};
use seis_core::{ColormapPreset, SliceAxis};
use seis_render::{MultiSlicePickHit, SliceRef};

use crate::icons::{Icon, icon};
use crate::state::{DragAction, InteractionMode, SeisWorkstation, TreeSelection};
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
        // Sync dirty GPU buffers & render BGRA frame for this specific 3D tab if anything changed.
        self.ensure_rendered_frame_for_tab(tab_idx, window, cx);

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
                    this.tree_search_focused = false;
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
                    this.tree_search_focused = false;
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
                    this.tree_search_focused = false;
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

        // Floating Zed-glass HUD overlays directly on the 3D scene
        container = container
            .child(self.render_hud_top_left(cx))
            .child(self.render_hud_top_right(cx))
            .child(self.render_hud_right_colorbar(cx))
            .child(self.render_hud_orientation_triad())
            .child(self.render_hud_bottom_left())
            .child(self.render_hud_bottom_right(tab_idx, cx));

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
        let well_vis = self.wells.iter().any(|w| w.visible);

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
                    .text_color(if self.pick_undo_stack.is_empty() {
                        c(TEXT_MUTED)
                    } else {
                        c(TEXT_PRIMARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.undo_last_pick();
                            cx.notify();
                        }),
                    )
                    .child(icon(
                        Icon::Undo,
                        12.5,
                        if self.pick_undo_stack.is_empty() {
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
            ColormapPreset::SeismicRwb => "RWB",
            ColormapPreset::SeismicBwr => "BWR",
            ColormapPreset::Grayscale => "Gray",
            ColormapPreset::Spectrum => "Spec",
            ColormapPreset::Viridis => "Viri",
            ColormapPreset::Turbo => "Turb",
            ColormapPreset::Coherence => "Coh",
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

    /// Interactive 3D Orientation Triad & North Arrow honoring survey azimuth and live camera rotation.
    fn render_hud_orientation_triad(&self) -> AnyElement {
        let yaw = self.camera.yaw;
        let pitch = self.camera.pitch;
        let az = self.volume.survey().azimuth_deg.to_radians();
        let view_rot = glam::Mat3::from_rotation_x(-pitch) * glam::Mat3::from_rotation_y(-yaw);
        // Survey axes in scene coordinates: +X = XL, -Z = IL, -Y = Depth down
        let north_world = glam::Vec3::new(az.sin(), 0.0, -az.cos());
        let east_world = glam::Vec3::new(az.cos(), 0.0, az.sin());
        let down_world = glam::Vec3::new(0.0, -1.0, 0.0);
        let pn = view_rot * north_world;
        let pe = view_rot * east_world;
        let pz = view_rot * down_world;

        div()
            .absolute()
            .bottom(px(46.))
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

    fn render_hud_bottom_right(&self, tab_idx: usize, cx: &mut Context<Self>) -> AnyElement {
        let cam_btn = |id: &'static str,
                       label: &'static str,
                       cb: Box<dyn Fn(&mut SeisWorkstation)>| {
            div()
                .id(id)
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
                            clicked_title,
                            s.inline.start as f32 + h.il_f * s.inline.step as f32,
                            s.crossline.start as f32 + h.xl_f * s.crossline.step as f32,
                            s.z.start + h.z_f * s.z.step,
                            s.z_domain.unit_label()
                        )),
                )
                .child(div().h(px(1.)).bg(c(0x283244)).my(px(2.)))
                .child(ctx_item(
                    "ctx-add-slice-here",
                    "Add New Slice Here...",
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

        let mut list = div().flex().flex_col().gap(px(5.));
        let all_presets = [
            ColormapPreset::SeismicRwb,
            ColormapPreset::SeismicBwr,
            ColormapPreset::Grayscale,
            ColormapPreset::Spectrum,
            ColormapPreset::Viridis,
            ColormapPreset::Turbo,
            ColormapPreset::Coherence,
        ];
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
                                        this.dirty_random_img = true;
                                        this.dirty_frame = true;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("Reverse"),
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
                                                let m = sl.data.p98_abs.max(1e-5);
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
                            .child("Auto Clip"),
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
