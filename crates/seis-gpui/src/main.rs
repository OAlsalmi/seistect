mod agent_bridge;
mod agent_chat;
mod attribute_dialog;
mod chat_markdown;
mod command_palette;
mod crossplot_view;
mod export_hub;
mod f3_dataset;
mod flattener_ui;
mod headless;
mod icons;
mod job_runtime;
mod log_view;
mod mojo_studio;
mod object_tree;
mod panels;
mod project_gate;
mod project_io;
mod render_worker;
mod rgb_blend_dialog;
mod ribbon;
mod slice_dialog;
mod state;
mod theme;
mod view_2d;
mod viewport_3d;
mod viz_tabs;
mod wheeler_view;
mod widgets;

use gpui::{
    App, AppContext, Application, Bounds, Context, InteractiveElement, IntoElement, KeyDownEvent,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render, Styled,
    TitlebarOptions, Window, WindowBounds, WindowOptions, div, px, size,
};
use gpui_component::WindowExt as _;

use state::{InteractionMode, PaneResizeHandle, SeisWorkstation};
use theme::{ACCENT_BLUE, BG_APP, TEXT_PRIMARY, c};

impl Render for SeisWorkstation {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Keep OS window title synchronized with active project name & unsaved indicator.
        let desired_title = if !self.project_selected {
            "SeisTect — Select a Project".to_string()
        } else {
            format!(
                "SeisTect — {}{}",
                self.project.name(),
                if self.has_unsaved_changes { " *" } else { "" }
            )
        };
        if self.last_window_title != desired_title {
            window.set_window_title(&desired_title);
            self.last_window_title = desired_title;
        }

        // Lightweight debounced 60 s metadata/layout autosave for saved projects when dirty.
        if self.project_selected
            && self.has_unsaved_changes
            && !self.project.is_scratch()
            && self
                .last_autosave_at
                .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(60))
        {
            self.write_autosave_snapshot();
        }

        // Schedule automatic toast dismissal so expired banners vanish even while the app is idle.
        if let Some(ref toast) = self.toast {
            let created_at = toast.created_at;
            if self.toast_timer_scheduled_at != Some(created_at) {
                self.toast_timer_scheduled_at = Some(created_at);
                let remaining = std::time::Duration::from_secs_f32(
                    (6.05 - created_at.elapsed().as_secs_f32()).max(0.05),
                );
                self.toast_dismiss_task = Some(cx.spawn_in(window, async move |this, cx| {
                    cx.background_executor().timer(remaining).await;
                    let _ = this.update_in(cx, |this, _, cx| {
                        if this
                            .toast
                            .as_ref()
                            .is_some_and(|t| t.created_at == created_at)
                        {
                            this.toast = None;
                            this.toast_timer_scheduled_at = None;
                            cx.notify();
                        }
                    });
                }));
            }
        } else {
            self.toast_timer_scheduled_at = None;
            self.toast_dismiss_task = None;
        }

        // Clamp open side panes against the current viewport width so the central stage always
        // keeps at least 320 px of usable width even on narrow screens.
        let vw = f32::from(window.viewport_size().width).max(320.0);
        let min_stage = 320.0f32;
        let open_sashes = (self.sidebar_open as usize
            + self.inspector_open as usize
            + self.agent_chat.open as usize) as f32
            * 4.0;
        let avail_side = (vw - min_stage - open_sashes).max(0.0);
        let sum_side = (if self.sidebar_open { self.sidebar_width } else { 0.0 })
            + (if self.inspector_open { self.inspector_width } else { 0.0 })
            + (if self.agent_chat.open { self.agent_chat.width } else { 0.0 });
        if sum_side > avail_side && sum_side > 1.0 {
            let scale = avail_side / sum_side;
            if self.sidebar_open {
                self.sidebar_width = (self.sidebar_width * scale).max(140.0);
            }
            if self.inspector_open {
                self.inspector_width = (self.inspector_width * scale).max(160.0);
            }
            if self.agent_chat.open {
                self.agent_chat.width = (self.agent_chat.width * scale).max(200.0);
            }
        }

        // Fan out any global 3D dirty flags into every open tab cache once per render pass and
        // clear `dirty_frame` so a non-active 3D pane in 2-Up split mode never triggers an
        // infinite GPU re-render loop.
        if self.dirty_frame
            || self.dirty_luts
            || self.dirty_inline
            || self.dirty_crossline
            || self.dirty_zslice
            || self.dirty_extra_slices
            || self.dirty_interp
            || self.dirty_slice_interp
            || self.dirty_geom
        {
            self.mark_frame_dirty();
            self.dirty_frame = false;
        }

        let tab_bar = self.render_viz_tab_bar(cx);
        let stage = self.render_viz_stage(window, cx);

        let mut main_area = div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    window.focus(&this.focus_handle);
                    if this.is_tree_search_focused() {
                        this.clear_tree_search_focus();
                        cx.notify();
                    }
                }),
            )
            .child(tab_bar)
            .child(stage);

        if self.drawer_open {
            let dr_active = self.active_resize == Some(PaneResizeHandle::Drawer);
            main_area = main_area
                .child(
                    div()
                        .id("sash-drawer")
                        .w_full()
                        .h(px(4.))
                        .flex_shrink_0()
                        .cursor_row_resize()
                        .bg(if dr_active { c(ACCENT_BLUE) } else { c(0x161d29) })
                        .hover(|s| s.bg(c(ACCENT_BLUE)))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                if ev.click_count >= 2 {
                                    this.drawer_height = 230.0;
                                    this.active_resize = None;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                    return;
                                }
                                this.active_resize = Some(PaneResizeHandle::Drawer);
                                this.resize_start_px = f32::from(ev.position.y);
                                this.resize_start_val = this.drawer_height;
                                cx.notify();
                            }),
                        ),
                )
                .child(self.render_bottom_drawer(window, cx));
        }

        let mut body = div().flex_1().w_full().flex().flex_row().overflow_hidden();
        if self.sidebar_open {
            let sb_active = self.active_resize == Some(PaneResizeHandle::Sidebar);
            body = body
                .child(
                    div()
                        .h_full()
                        .flex()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                window.focus(&this.focus_handle);
                                if this.is_tree_search_focused() {
                                    this.clear_tree_search_focus();
                                    cx.notify();
                                }
                            }),
                        )
                        .child(self.render_input_tree_pane(cx)),
                )
                .child(
                    div()
                        .id("sash-sidebar")
                        .w(px(4.))
                        .h_full()
                        .flex_shrink_0()
                        .cursor_col_resize()
                        .bg(if sb_active { c(ACCENT_BLUE) } else { c(0x161d29) })
                        .hover(|s| s.bg(c(ACCENT_BLUE)))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                if ev.click_count >= 2 {
                                    this.sidebar_width = 286.0;
                                    this.active_resize = None;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                    return;
                                }
                                this.active_resize = Some(PaneResizeHandle::Sidebar);
                                this.resize_start_px = f32::from(ev.position.x);
                                this.resize_start_val = this.sidebar_width;
                                cx.notify();
                            }),
                        ),
                );
        }
        body = body.child(main_area);
        if self.inspector_open {
            let in_active = self.active_resize == Some(PaneResizeHandle::Inspector);
            body = body
                .child(
                    div()
                        .id("sash-inspector")
                        .w(px(4.))
                        .h_full()
                        .flex_shrink_0()
                        .cursor_col_resize()
                        .bg(if in_active { c(ACCENT_BLUE) } else { c(0x161d29) })
                        .hover(|s| s.bg(c(ACCENT_BLUE)))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                if ev.click_count >= 2 {
                                    this.inspector_width = 304.0;
                                    this.active_resize = None;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                    return;
                                }
                                this.active_resize = Some(PaneResizeHandle::Inspector);
                                this.resize_start_px = f32::from(ev.position.x);
                                this.resize_start_val = this.inspector_width;
                                cx.notify();
                            }),
                        ),
                )
                .child(
                    div()
                        .h_full()
                        .flex()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                window.focus(&this.focus_handle);
                                if this.is_tree_search_focused() {
                                    this.clear_tree_search_focus();
                                    cx.notify();
                                }
                            }),
                        )
                        .child(self.render_inspector_pane(cx)),
                );
        }
        if self.agent_chat.open {
            let chat_active = self.active_resize == Some(PaneResizeHandle::AgentChat);
            body = body
                .child(
                    div()
                        .id("sash-agent-chat")
                        .w(px(4.))
                        .h_full()
                        .flex_shrink_0()
                        .cursor_col_resize()
                        .bg(if chat_active { c(ACCENT_BLUE) } else { c(0x161d29) })
                        .hover(|s| s.bg(c(ACCENT_BLUE)))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                if ev.click_count >= 2 {
                                    this.agent_chat.width = 380.0;
                                    this.active_resize = None;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                    return;
                                }
                                this.active_resize = Some(PaneResizeHandle::AgentChat);
                                this.resize_start_px = f32::from(ev.position.x);
                                this.resize_start_val = this.agent_chat.width;
                                cx.notify();
                            }),
                        ),
                )
                .child(self.render_agent_chat_pane(window, cx));
        }

        let mut root = div()
            .track_focus(&self.focus_handle)
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .bg(c(BG_APP))
            .text_color(c(TEXT_PRIMARY))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, window, cx| {
                // If an active 3D drag left the viewport onto a neighboring pane, keep it
                // responsive or cleanly release it if the mouse button is no longer held.
                if let Some(action) = this.drag_action {
                    let expected_btn = match action {
                        state::DragAction::Orbit | state::DragAction::SlideSlice { .. } => {
                            ev.pressed_button == Some(MouseButton::Left)
                        }
                        state::DragAction::Pan => matches!(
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
                    }
                }
                if this.colorbar_dragging && ev.pressed_button != Some(MouseButton::Left) {
                    this.colorbar_dragging = false;
                    this.last_interact_at = None;
                    this.mark_frame_dirty();
                    cx.notify();
                }
                let Some(handle) = this.active_resize else {
                    return;
                };
                if ev.pressed_button != Some(MouseButton::Left) {
                    this.active_resize = None;
                    cx.notify();
                    return;
                }
                let vw = f32::from(window.viewport_size().width).max(320.0);
                let min_stage = 320.0f32;
                let sb_w = if this.sidebar_open { this.sidebar_width + 4.0 } else { 0.0 };
                let in_w = if this.inspector_open { this.inspector_width + 4.0 } else { 0.0 };
                let ac_w = if this.agent_chat.open { this.agent_chat.width + 4.0 } else { 0.0 };
                match handle {
                    PaneResizeHandle::Sidebar => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        let max_w = (vw - min_stage - in_w - ac_w - 4.0).clamp(200.0, 480.0);
                        this.sidebar_width = (this.resize_start_val + dx).clamp(200.0, max_w);
                    }
                    PaneResizeHandle::Inspector => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        let max_w = (vw - min_stage - sb_w - ac_w - 4.0).clamp(220.0, 500.0);
                        this.inspector_width = (this.resize_start_val - dx).clamp(220.0, max_w);
                    }
                    PaneResizeHandle::AgentChat => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        let max_w = (vw - min_stage - sb_w - in_w - 4.0).clamp(290.0, 680.0);
                        this.agent_chat.width = (this.resize_start_val - dx).clamp(290.0, max_w);
                    }
                    PaneResizeHandle::Drawer => {
                        let dy = f32::from(ev.position.y) - this.resize_start_px;
                        this.drawer_height = (this.resize_start_val - dy).clamp(140.0, 460.0);
                    }
                    PaneResizeHandle::Split2Up => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        let sw = this.stage_width_px.get().max(240.0);
                        this.split_ratio = (this.resize_start_val + dx / sw).clamp(0.25, 0.75);
                    }
                }
                this.mark_frame_dirty();
                cx.notify();
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    let was_busy = this.active_resize.is_some()
                        || this.drag_action.is_some()
                        || this.colorbar_dragging
                        || this.pending_pick_down.is_some()
                        || this.swipe_dragging_tab.is_some();
                    if was_busy {
                        this.active_resize = None;
                        this.drag_action = None;
                        this.colorbar_dragging = false;
                        this.pending_pick_down = None;
                        this.swipe_dragging_tab = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.drag_action.is_some() || this.rmb_down_pos.is_some() {
                        this.drag_action = None;
                        this.rmb_down_pos = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.drag_action.is_some() {
                        this.drag_action = None;
                        this.last_mouse_pos = None;
                        this.last_interact_at = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                // Always allow Ctrl/Cmd+L to toggle the Agent Chat dock, even while an input is focused.
                let key = ev.keystroke.key.as_str();
                let mods = &ev.keystroke.modifiers;
                let cmd = mods.control || mods.platform;

                // While no project is selected, block all workstation shortcuts except Open/New/Quit.
                if !this.project_selected {
                    if cmd && !mods.alt {
                        match key.to_ascii_lowercase().as_str() {
                            "q" => {
                                this.request_quit_app(window, cx);
                            }
                            "n" => {
                                this.create_blank_project_dialog();
                                cx.notify();
                            }
                            "o" => {
                                this.open_project_dialog();
                                cx.notify();
                            }
                            _ => {}
                        }
                    }
                    return;
                }

                if cmd && key.eq_ignore_ascii_case("l") {
                    this.toggle_agent_chat(window, cx);
                    return;
                }
                if cmd && key.eq_ignore_ascii_case("k") {
                    this.toggle_command_palette();
                    window.focus(&this.focus_handle);
                    cx.notify();
                    return;
                }

                // Do not steal keystrokes while any gpui-component Input (chat composer/settings) has focus.
                if window.has_focused_input(cx) {
                    if key == "escape" && this.agent_chat.slash_menu_open {
                        this.agent_chat.slash_menu_open = false;
                        cx.notify();
                    }
                    return;
                }

                // Dispatch modal/dialog/popover keys in strict reverse visual z-order (topmost first).
                // 1. Confirmation modal (visual top)
                if let Some(action) = this.pending_confirm {
                    if key == "escape" {
                        this.pending_confirm = None;
                        cx.notify();
                    } else if key == "enter" || key == "return" {
                        this.execute_confirmed_action(action, window, cx);
                        cx.notify();
                    }
                    return;
                }

                // 1b. Non-intrusive Algorithm Math & Reference popover ("Learn more")
                if this.algo_doc_modal_op_id.is_some() {
                    if key == "escape" {
                        this.algo_doc_modal_op_id = None;
                        cx.notify();
                    }
                    return;
                }

                // 2. Command Palette (Ctrl+K)
                if this.cmd_palette_open {
                    if this.handle_command_palette_key(ev, window, cx) {
                        cx.notify();
                    }
                    return;
                }

                // 3. Popovers & context menus
                if this.tree_context_menu.is_some()
                    || this.jobs_popover_open
                    || this.palette_menu_open
                    || this.new_window_menu_open
                    || this.project_menu_open
                    || this.display_menu_open
                    || this.auto_interp_menu_open
                {
                    if key == "escape" {
                        if this.tree_context_menu.is_some() {
                            this.tree_context_menu = None;
                        } else if this.jobs_popover_open {
                            this.jobs_popover_open = false;
                        } else if this.palette_menu_open {
                            this.palette_menu_open = false;
                        } else if this.new_window_menu_open {
                            this.new_window_menu_open = false;
                        } else if this.project_menu_open {
                            this.project_menu_open = false;
                        } else if this.display_menu_open {
                            this.display_menu_open = false;
                        } else if this.auto_interp_menu_open {
                            this.auto_interp_menu_open = false;
                        }
                        cx.notify();
                    }
                    return;
                }

                // 4. Backdrop modals (topmost to bottommost: Agent -> Guide -> Export)
                if this.agent_modal_open || this.guide_modal_open || this.export_modal_open {
                    if key == "escape" {
                        if this.agent_modal_open {
                            this.agent_modal_open = false;
                        } else if this.guide_modal_open {
                            this.guide_modal_open = false;
                        } else if this.export_modal_open {
                            this.export_modal_open = false;
                        }
                        window.focus(&this.focus_handle);
                        cx.notify();
                    }
                    return;
                }

                // 5. Inline tree search / rename
                if this.handle_tree_key(ev) {
                    cx.notify();
                    return;
                }

                // Command / Ctrl shortcuts
                if cmd && !mods.alt {
                    match key.to_ascii_lowercase().as_str() {
                        "z" => {
                            if mods.shift {
                                if !this.redo_workspace_action() {
                                    this.redo_last_pick();
                                }
                            } else if !this.undo_workspace_action() {
                                this.undo_last_pick();
                            }
                            cx.notify();
                            return;
                        }
                        "y" => {
                            if !this.redo_workspace_action() {
                                this.redo_last_pick();
                            }
                            cx.notify();
                            return;
                        }
                        "s" => {
                            if mods.shift {
                                this.save_project_as_dialog();
                            } else {
                                this.save_project_dialog();
                            }
                            cx.notify();
                            return;
                        }
                        "n" => {
                            this.request_confirm_or_run(
                                state::PendingConfirm::NewProject,
                                window,
                                cx,
                            );
                            cx.notify();
                            return;
                        }
                        "o" => {
                            this.request_confirm_or_run(
                                state::PendingConfirm::OpenProject,
                                window,
                                cx,
                            );
                            cx.notify();
                            return;
                        }
                        "q" => {
                            this.request_quit_app(window, cx);
                            return;
                        }
                        "w" => {
                            let idx = this.active_viz_tab;
                            this.close_viz_tab(idx);
                            cx.notify();
                            return;
                        }
                        "tab" => {
                            if this.viz_tabs.len() > 1 {
                                let n = this.viz_tabs.len();
                                let next = if mods.shift {
                                    (this.active_viz_tab + n - 1) % n
                                } else {
                                    (this.active_viz_tab + 1) % n
                                };
                                this.focus_viz_tab(next);
                                cx.notify();
                            }
                            return;
                        }
                        "b" => {
                            this.sidebar_open = !this.sidebar_open;
                            this.mark_frame_dirty();
                            cx.notify();
                            return;
                        }
                        "i" => {
                            this.inspector_open = !this.inspector_open;
                            this.mark_frame_dirty();
                            cx.notify();
                            return;
                        }
                        "j" => {
                            this.drawer_open = !this.drawer_open;
                            this.mark_frame_dirty();
                            cx.notify();
                            return;
                        }
                        "\\" => {
                            if this.viz_tabs.len() >= 2 {
                                this.tile_split_mode = !this.tile_split_mode;
                                if this.tile_split_mode {
                                    let (l, r) = this.resolved_split_slots();
                                    this.split_left_tab = Some(l);
                                    this.split_right_tab = Some(r);
                                }
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                            return;
                        }
                        _ => return,
                    }
                }

                // Guard bare single-key bindings against Alt/Ctrl/Platform modifiers
                if cmd || mods.alt {
                    return;
                }

                let is_3d_active = this.active_viz_kind() == Some(viz_tabs::VizWindowKind::Scene3D);
                match key {
                    "1" if is_3d_active => {
                        this.show_inline = !this.show_inline;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "2" if is_3d_active => {
                        this.show_crossline = !this.show_crossline;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "3" if is_3d_active => {
                        this.show_zslice = !this.show_zslice;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "4" if is_3d_active => {
                        this.vol_render.enabled = !this.vol_render.enabled;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "r" => {
                        this.camera.reset_isometric();
                        this.sync_camera_to_3d_tabs();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "f" => {
                        this.toggle_flattened_view();
                        cx.notify();
                    }
                    "b" => {
                        if let Some(tab) = this.viz_tabs.get_mut(this.active_viz_tab)
                            && matches!(
                                tab.kind,
                                viz_tabs::VizWindowKind::Map2D | viz_tabs::VizWindowKind::Section2D
                            )
                        {
                            if !tab.swipe_enabled {
                                tab.swipe_enabled = true;
                                tab.swipe_blink_b = true;
                            } else {
                                tab.swipe_blink_b = !tab.swipe_blink_b;
                            }
                            let showing_b = tab.swipe_blink_b;
                            this.status_msg = if showing_b {
                                "Blink Comparator -> Layer B (press B to toggle back)".into()
                            } else {
                                "Blink Comparator -> Layer A / Swipe Curtain (press B to blink)".into()
                            };
                            cx.notify();
                        }
                    }
                    "m" => {
                        this.interaction_mode =
                            if this.interaction_mode == InteractionMode::SlideSlice {
                                InteractionMode::Navigate
                            } else {
                                InteractionMode::SlideSlice
                            };
                        cx.notify();
                    }
                    "[" | "]" => {
                        let delta = if key == "]" { 1 } else { -1 };
                        let ax = this
                            .active_viz_window()
                            .map(|t| t.section_axis)
                            .unwrap_or(seis_core::SliceAxis::Inline);
                        this.nudge_slice(ax, delta);
                        this.note_interactive_motion();
                        cx.notify();
                    }
                    "delete" | "backspace" => {
                        if let state::TreeSelection::ExtraSlice(id) = this.selected_node {
                            this.remove_extra_slice(id);
                            cx.notify();
                        }
                    }
                    "enter" | "return"
                        if this.interaction_mode == InteractionMode::PickFaultStick =>
                    {
                        let fi = this.active_fault.min(this.faults.len().saturating_sub(1));
                        if let Some(f) = this.faults.get_mut(fi) {
                            f.start_new_stick();
                            this.status_msg = format!("Started new stick on '{}'", f.name);
                            cx.notify();
                        }
                    }
                    "enter" | "return"
                        if this.interaction_mode == InteractionMode::PickPolygon =>
                    {
                        this.finish_or_new_polygon();
                        cx.notify();
                    }
                    "escape" => {
                        // Layered Escape: close one overlay/state per press
                        if this.context_menu_pos.is_some() {
                            this.context_menu_pos = None;
                        } else if this.tree_context_menu.is_some() {
                            this.tree_context_menu = None;
                        } else if this.xplot_brush.is_some() {
                            this.xplot_brush = None;
                            this.xplot_dragging = false;
                        } else if this.drag_action.is_some() || this.colorbar_dragging {
                            this.drag_action = None;
                            this.colorbar_dragging = false;
                        } else if this.interaction_mode != InteractionMode::Navigate {
                            this.interaction_mode = InteractionMode::Navigate;
                        }
                        cx.notify();
                    }
                    _ => {}
                }
            }))
            .child(
                div()
                    .w_full()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            window.focus(&this.focus_handle);
                            if this.is_tree_search_focused() {
                                this.clear_tree_search_focus();
                                cx.notify();
                            }
                        }),
                    )
                    .child(self.render_ribbon(cx)),
            )
            .child(body)
            .child(self.render_status_bar(cx));

        if !self.project_selected {
            root = root.child(self.render_project_gate_overlay(cx));
        } else {
            if self.export_modal_open {
                root = root.child(self.render_export_modal(cx));
            }
            if self.guide_modal_open {
                root = root.child(self.render_guide_modal(cx));
            }
            if self.agent_modal_open {
                root = root.child(self.render_agent_modal(cx));
            }
            if self.project_menu_open {
                root = root.child(self.render_project_menu_popover(cx));
            }
            if self.auto_interp_menu_open {
                root = root.child(self.render_auto_interpret_menu_popover(cx));
            }
            if self.display_menu_open {
                root = root.child(self.render_display_menu_popover(cx));
            }
            if self.new_window_menu_open {
                root = root.child(self.render_new_window_popover(cx));
            }
            if self.palette_menu_open {
                root = root.child(self.render_palette_popover(cx));
            }
            if self.jobs_popover_open {
                root = root.child(self.render_jobs_popover(cx));
            }
            if self.cmd_palette_open {
                root = root.child(self.render_command_palette(cx));
            }
            if self.tree_context_menu.is_some() {
                root = root.child(self.render_tree_context_menu(window, cx));
            }
            if self.algo_doc_modal_op_id.is_some() {
                root = root.child(self.render_algo_doc_modal(cx));
            }
            if self.pending_autosave_recovery {
                root = root.child(
                    div()
                        .id("autosave-recovery-banner")
                        .absolute()
                        .top(px(44.))
                        .right(px(14.))
                        .px(px(12.))
                        .py(px(8.))
                        .rounded(px(8.))
                        .bg(theme::c(0x1f1910))
                        .border_1()
                        .border_color(theme::c(0xf59e0b))
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme::c(0xfde68a))
                                .child("Crash-recovery autosave found for this project."),
                        )
                        .child(
                            div()
                                .id("autosave-restore-btn")
                                .px(px(8.))
                                .py(px(3.))
                                .rounded(px(4.))
                                .bg(theme::c(0xf59e0b))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(gpui::rgb(0x0b0e14))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.restore_autosave_snapshot();
                                        cx.notify();
                                    }),
                                )
                                .child("Restore"),
                        )
                        .child(
                            div()
                                .id("autosave-discard-btn")
                                .px(px(7.))
                                .py(px(3.))
                                .rounded(px(4.))
                                .bg(theme::c(theme::BG_CONTROL))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(theme::c(theme::TEXT_SECONDARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        cx.stop_propagation();
                                        this.discard_autosave_snapshot();
                                        cx.notify();
                                    }),
                                )
                                .child("Discard"),
                        ),
                );
            }
        }
        if let Some(toast_el) = self.render_toast_overlay(cx) {
            root = root.child(toast_el);
        }
        if let Some(confirm_el) = self.render_confirm_modal(cx) {
            root = root.child(confirm_el);
        }
        root
    }
}

fn main() {
    env_logger::init();

    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.iter().skip(1).any(|a| a == "--verify-plugin") {
        let code = seis_ops::run_verify_plugin_cli(&cli_args);
        std::process::exit(code);
    }
    if headless::should_run_headless_cli(&cli_args) {
        let code = headless::run_cli(&cli_args);
        std::process::exit(code);
    }

    Application::new()
        .with_assets(gpui_component_assets::Assets)
        .run(|cx: &mut App| {
        gpui_component::init(cx);
        gpui_component::Theme::change(gpui_component::ThemeMode::Dark, None, cx);
        {
            let th = gpui_component::Theme::global_mut(cx);
            th.mono_font_size = px(11.5);
            th.radius = px(6.);
            th.colors.background = theme::c(theme::BG_APP).into();
            th.colors.foreground = theme::c(theme::TEXT_PRIMARY).into();
            th.colors.muted = theme::c(theme::BG_CARD).into();
            th.colors.muted_foreground = theme::c(theme::TEXT_SECONDARY).into();
            th.colors.input = theme::c(theme::BORDER_STRONG).into();
            th.colors.border = theme::c(theme::BORDER_SUBTLE).into();
            th.colors.ring = theme::c(theme::ACCENT_BLUE).into();
            th.colors.primary = theme::c(theme::ACCENT_BLUE).into();
            th.colors.secondary = theme::c(theme::BG_CONTROL).into();
            th.colors.secondary_hover = theme::c(theme::BG_HOVER).into();
            th.colors.popover = theme::c(theme::BG_CARD).into();
            th.colors.popover_foreground = theme::c(theme::TEXT_PRIMARY).into();
        }

        // Always exit the GPUI application cleanly once the last OS window closes (Linux/macOS/Windows).
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(1480.), px(920.)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("SeisTect — 3D Seismic Workstation (GPUI + wgpu)".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        cx.open_window(options, |window, cx| {
            let workstation = cx.new(|cx| SeisWorkstation::new(window, cx));
            let ws_weak = workstation.downgrade();
            window.on_window_should_close(cx, move |_window, cx| {
                let Some(ws) = ws_weak.upgrade() else {
                    return true;
                };
                ws.update(cx, |this, cx| {
                    if this.has_unsaved_changes && !this.allow_close_without_prompt {
                        this.pending_confirm = Some(state::PendingConfirm::QuitApp);
                        cx.notify();
                        false
                    } else {
                        this.prepare_for_shutdown();
                        true
                    }
                })
            });
            cx.new(|cx| gpui_component::Root::new(workstation, window, cx))
        })
        .expect("failed to open SeisTect GPUI window");
        cx.activate(true);
    });
}
