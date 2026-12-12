mod agent_bridge;
mod attribute_dialog;
mod crossplot_view;
mod export_hub;
mod f3_dataset;
mod flattener_ui;
mod icons;
mod log_view;
mod mojo_studio;
mod object_tree;
mod panels;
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

use state::{InteractionMode, PaneResizeHandle, SeisWorkstation};
use theme::{ACCENT_BLUE, BG_APP, TEXT_PRIMARY, c};

impl Render for SeisWorkstation {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tab_bar = self.render_viz_tab_bar(cx);
        let stage = self.render_viz_stage(window, cx);

        let mut main_area = div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .overflow_hidden()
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
                .child(self.render_input_tree_pane(cx))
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
                .child(self.render_inspector_pane(cx));
        }

        let mut root = div()
            .track_focus(&self.focus_handle)
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .bg(c(BG_APP))
            .text_color(c(TEXT_PRIMARY))
            .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                let Some(handle) = this.active_resize else {
                    return;
                };
                if ev.pressed_button != Some(MouseButton::Left) {
                    this.active_resize = None;
                    cx.notify();
                    return;
                }
                match handle {
                    PaneResizeHandle::Sidebar => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        this.sidebar_width = (this.resize_start_val + dx).clamp(200.0, 480.0);
                    }
                    PaneResizeHandle::Inspector => {
                        let dx = f32::from(ev.position.x) - this.resize_start_px;
                        this.inspector_width = (this.resize_start_val - dx).clamp(220.0, 500.0);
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
                this.dirty_section_2d = true;
                this.mark_frame_dirty();
                cx.notify();
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                    if this.active_resize.is_some() {
                        this.active_resize = None;
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                }),
            )
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                if this.handle_attribute_dialog_key(ev, window, cx)
                    || this.handle_rgb_blend_dialog_key(ev, window, cx)
                    || this.handle_slice_dialog_key(ev)
                    || this.handle_tree_key(ev)
                {
                    cx.notify();
                    return;
                }

                let key = ev.keystroke.key.as_str();
                let mods = &ev.keystroke.modifiers;
                let cmd = mods.control || mods.platform;

                // Handle confirmation modal keys first
                if let Some(action) = this.pending_confirm {
                    if key == "escape" {
                        this.pending_confirm = None;
                        cx.notify();
                    } else if key == "enter" || key == "return" {
                        this.execute_confirmed_action(action);
                        cx.notify();
                    }
                    return;
                }

                // Swallow all keys behind open modal overlays (Escape closes the topmost one).
                let any_modal = this.export_modal_open
                    || this.guide_modal_open
                    || this.agent_modal_open
                    || this.palette_menu_open
                    || this.new_window_menu_open;
                if any_modal {
                    if key == "escape" {
                        if this.palette_menu_open {
                            this.palette_menu_open = false;
                        } else if this.new_window_menu_open {
                            this.new_window_menu_open = false;
                        } else if this.export_modal_open {
                            this.export_modal_open = false;
                        } else if this.guide_modal_open {
                            this.guide_modal_open = false;
                        } else if this.agent_modal_open {
                            this.agent_modal_open = false;
                        }
                        cx.notify();
                    }
                    return;
                }

                // Command / Ctrl shortcuts
                if cmd && !mods.alt {
                    match key.to_ascii_lowercase().as_str() {
                        "z" => {
                            if mods.shift {
                                this.redo_last_pick();
                            } else {
                                this.undo_last_pick();
                            }
                            cx.notify();
                            return;
                        }
                        "y" => {
                            this.redo_last_pick();
                            cx.notify();
                            return;
                        }
                        "s" => {
                            this.save_project_dialog();
                            cx.notify();
                            return;
                        }
                        "o" => {
                            this.open_project_dialog();
                            cx.notify();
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
                        this.mark_frame_dirty();
                        cx.notify();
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
            .child(self.render_ribbon(cx))
            .child(body)
            .child(self.render_status_bar(cx));

        if self.export_modal_open {
            root = root.child(self.render_export_modal(cx));
        }
        if self.guide_modal_open {
            root = root.child(self.render_guide_modal(cx));
        }
        if self.agent_modal_open {
            root = root.child(self.render_agent_modal(cx));
        }
        if self.attr_dialog.open {
            root = root.child(self.render_attribute_dialog(cx));
        }
        if self.rgb_dialog.open {
            root = root.child(self.render_rgb_blend_dialog(cx));
        }
        if self.slice_dialog.open {
            root = root.child(self.render_slice_dialog(cx));
        }
        if self.new_window_menu_open {
            root = root.child(self.render_new_window_popover(cx));
        }
        if self.palette_menu_open {
            root = root.child(self.render_palette_popover(cx));
        }
        if self.tree_context_menu.is_some() {
            root = root.child(self.render_tree_context_menu(cx));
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

    Application::new().run(|cx: &mut App| {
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
            cx.new(|cx| SeisWorkstation::new(window, cx))
        })
        .expect("failed to open SeisTect GPUI window");
        cx.activate(true);
    });
}
