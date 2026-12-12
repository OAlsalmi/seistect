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
    ParentElement, Render, Styled, TitlebarOptions, Window, WindowBounds, WindowOptions, div, px,
    size,
};

use state::{InteractionMode, SeisWorkstation};
use theme::{BG_APP, TEXT_PRIMARY, c};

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
            main_area = main_area.child(self.render_bottom_drawer(window, cx));
        }

        let mut body = div().flex_1().w_full().flex().flex_row().overflow_hidden();
        if self.sidebar_open {
            body = body.child(self.render_input_tree_pane(cx));
        }
        body = body.child(main_area);
        if self.inspector_open {
            body = body.child(self.render_inspector_pane(cx));
        }

        let mut root = div()
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .bg(c(BG_APP))
            .text_color(c(TEXT_PRIMARY))
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, _window, cx| {
                if this.handle_attribute_dialog_key(ev)
                    || this.handle_rgb_blend_dialog_key(ev)
                    || this.handle_slice_dialog_key(ev)
                    || this.handle_tree_key(ev)
                {
                    cx.notify();
                    return;
                }
                if (ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform)
                    && ev.keystroke.key.eq_ignore_ascii_case("z")
                {
                    this.undo_last_pick();
                    cx.notify();
                    return;
                }
                match ev.keystroke.key.as_str() {
                    "1" => {
                        this.show_inline = !this.show_inline;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "2" => {
                        this.show_crossline = !this.show_crossline;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "3" => {
                        this.show_zslice = !this.show_zslice;
                        this.sync_runtime_into_active_tab();
                        this.mark_frame_dirty();
                        cx.notify();
                    }
                    "4" => {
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
                    "escape" => {
                        this.context_menu_pos = None;
                        this.tree_context_menu = None;
                        this.tree_rename_target = None;
                        this.tree_search_focused = false;
                        this.export_modal_open = false;
                        this.guide_modal_open = false;
                        this.agent_modal_open = false;
                        this.attr_dialog.open = false;
                        this.rgb_dialog.open = false;
                        this.slice_dialog.open = false;
                        this.new_window_menu_open = false;
                        this.palette_menu_open = false;
                        this.interaction_mode = InteractionMode::Navigate;
                        cx.notify();
                    }
                    _ => {}
                }
            }))
            .child(self.render_ribbon(cx))
            .child(body)
            .child(self.render_status_bar());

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
