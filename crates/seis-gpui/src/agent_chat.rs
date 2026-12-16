use std::io::Cursor;
use std::sync::{Arc, mpsc};

use base64::Engine;
use gpui::{
    AnyElement, App, AppContext as _, ClipboardItem, Context, Corners, Entity, InteractiveElement,
    IntoElement, KeyDownEvent, MouseButton, ParentElement, RenderImage, ScrollHandle, SharedString,
    StatefulInteractiveElement, Styled, Subscription, Task, Window, canvas, div, px, rgb, rgba,
};
use gpui_component::IndexPath;
use gpui_component::Sizable as _;
use gpui_component::input::{Input, InputEvent, InputState};
use gpui_component::scroll::ScrollableElement as _;
use gpui_component::select::{Select, SelectDelegate, SelectEvent, SelectItem, SelectState};
use image::ImageFormat;
use seis_agent::chat::{
    AcpHarnessBackend, AcpLaunchContext, AcpPreset, AgentBackend, BackendKind, ChatConfig,
    ChatEvent, ChatImage, LlmProvider, LocalCommandExecutor, NativeRustBackend,
    PermissionDecision, PlanItem, SessionConfigGroup, SessionOption, SlashCommandInfo,
    ToolCallUpdatePayload, ToolDiffBlock, ToolLocation, ToolTerminalOutput, UserPrompt,
};
use seis_agent::{LiveBridgeRequest, LiveBridgeResponse};
use serde_json::Value;

use crate::agent_bridge::IncomingBridgeCall;
use crate::chat_markdown::{render_diff_block, render_markdown, render_terminal_block};
use crate::export_hub::render_image_to_rgba;
use crate::icons::{Icon, icon};
use crate::state::{SeisWorkstation, ToastLevel};
use crate::theme::{
    ACCENT_BLUE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CARD,
    BG_CONTROL, BG_HEADER, BG_HOVER, BG_SIDEBAR, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::{Map2DMode, VizWindowKind};
use seis_core::SliceAxis;

#[derive(Clone)]
pub struct UiChatImage {
    pub label: String,
    pub render_image: Option<Arc<RenderImage>>,
    pub width: u32,
    pub height: u32,
    pub raw: ChatImage,
}

impl UiChatImage {
    pub fn from_chat_image(raw: ChatImage) -> Self {
        let label = raw
            .label
            .clone()
            .unwrap_or_else(|| "Viewport Capture".to_string());
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&raw.data_base64)
            .ok()
            .and_then(|bytes| image::load_from_memory(&bytes).ok())
            .map(|img| img.to_rgba8());

        if let Some(rgba_img) = decoded {
            let (w, h) = rgba_img.dimensions();
            let ri = crate::export_hub::rgba_image_to_gpui_render_image(rgba_img);
            Self {
                label,
                render_image: Some(ri),
                width: w,
                height: h,
                raw,
            }
        } else {
            Self {
                label,
                render_image: None,
                width: 0,
                height: 0,
                raw,
            }
        }
    }
}

#[derive(Clone)]
pub struct UiToolCall {
    pub call_id: String,
    pub name: String,
    pub kind: Option<String>,
    pub source: String,
    pub arguments_preview: String,
    pub ok: Option<bool>,
    pub summary: String,
    pub output_pretty: String,
    pub expanded: bool,
    pub focus_grid: Option<[usize; 3]>,
    pub locations: Vec<ToolLocation>,
    pub diffs: Vec<ToolDiffBlock>,
    pub terminal: Option<ToolTerminalOutput>,
}

#[derive(Clone)]
pub enum UiChatMessage {
    User {
        text: String,
        images: Vec<UiChatImage>,
    },
    Assistant {
        backend: String,
        text: String,
        thinking: String,
        show_thinking: bool,
        plan: Vec<PlanItem>,
        tool_calls: Vec<UiToolCall>,
        images: Vec<UiChatImage>,
        error: Option<String>,
    },
}

#[derive(Clone)]
pub struct PendingPermissionPrompt {
    pub request_id: String,
    pub tool_name: String,
    pub summary: String,
    pub arguments_preview: String,
}

#[derive(Default, Clone)]
pub struct AgentUsageSummary {
    pub context_used: Option<u64>,
    pub context_size: Option<u64>,
    pub cost_usd: Option<f64>,
}

/// Searchable dropdown item representing an ACP model, mode, or config option.
#[derive(Debug, Clone)]
pub struct AcpSelectItem {
    pub id: String,
    pub label: String,
    pub group: Option<String>,
    pub description: Option<String>,
    search_blob: String,
}

impl AcpSelectItem {
    pub fn from_option(opt: &SessionOption) -> Self {
        let mut blob = format!("{} {}", opt.label, opt.id);
        if let Some(g) = &opt.group {
            blob.push(' ');
            blob.push_str(g);
        }
        if let Some(d) = &opt.description {
            blob.push(' ');
            blob.push_str(d);
        }
        Self {
            id: opt.id.clone(),
            label: opt.label.clone(),
            group: opt.group.clone(),
            description: opt.description.clone(),
            search_blob: blob.to_ascii_lowercase(),
        }
    }

    pub fn matches_query(&self, query: &str) -> bool {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return true;
        }
        q.split_whitespace().all(|tok| self.search_blob.contains(tok))
    }
}

impl SelectItem for AcpSelectItem {
    type Value = String;

    fn title(&self) -> SharedString {
        let text = if let Some(ref grp) = self.group {
            if self
                .label
                .to_ascii_lowercase()
                .contains(&grp.to_ascii_lowercase())
            {
                self.label.clone()
            } else {
                format!("{grp} / {}", self.label)
            }
        } else {
            self.label.clone()
        };
        SharedString::from(text)
    }

    fn display_title(&self) -> Option<AnyElement> {
        // Return `None` so `gpui_component::select::Select::title_prefix(...)` composes cleanly
        // with `title()` on the trigger button.
        None
    }

    fn render(&self, _: &mut Window, _: &mut App) -> impl IntoElement {
        let show_sub_id = self.id != self.label;
        let sub_text = match (show_sub_id, self.description.as_deref()) {
            (true, Some(desc)) if !desc.is_empty() => Some(format!("{} · {desc}", self.id)),
            (true, _) => Some(self.id.clone()),
            (false, Some(desc)) if !desc.is_empty() => Some(desc.to_string()),
            _ => None,
        };

        let mut row = div().flex().flex_col().gap(px(1.)).py(px(1.));
        let mut title_line = div().flex().items_center().gap(px(5.));
        if let Some(ref grp) = self.group {
            title_line = title_line.child(
                div()
                    .px(px(4.))
                    .py(px(0.5))
                    .rounded(px(3.))
                    .bg(c(0x162235))
                    .text_size(px(8.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(0x7dd3fc))
                    .child(grp.clone()),
            );
        }
        title_line = title_line.child(
            div()
                .text_size(px(10.5))
                .font_weight(gpui::FontWeight::MEDIUM)
                .text_color(c(TEXT_PRIMARY))
                .child(self.label.clone()),
        );
        row = row.child(title_line);

        if let Some(sub) = sub_text {
            row = row.child(
                div()
                    .text_size(px(8.5))
                    .text_color(c(TEXT_MUTED))
                    .child(sub),
            );
        }
        row
    }

    fn value(&self) -> &Self::Value {
        &self.id
    }

    fn matches(&self, query: &str) -> bool {
        self.matches_query(query)
    }
}

/// Multi-token searchable delegate for `gpui_component::select::Select`.
#[derive(Debug, Clone, Default)]
pub struct AcpOptionDelegate {
    all: Vec<AcpSelectItem>,
    matched: Vec<AcpSelectItem>,
}

impl AcpOptionDelegate {
    pub fn from_options(options: &[SessionOption]) -> Self {
        let items: Vec<AcpSelectItem> = options.iter().map(AcpSelectItem::from_option).collect();
        Self {
            matched: items.clone(),
            all: items,
        }
    }

    pub fn filter(&mut self, query: &str) {
        self.matched = self
            .all
            .iter()
            .filter(|it| it.matches_query(query))
            .cloned()
            .collect();
    }
}

impl SelectDelegate for AcpOptionDelegate {
    type Item = AcpSelectItem;

    fn items_count(&self, _: usize) -> usize {
        self.matched.len()
    }

    fn item(&self, ix: IndexPath) -> Option<&Self::Item> {
        self.matched.get(ix.row)
    }

    fn position<V>(&self, value: &V) -> Option<IndexPath>
    where
        Self::Item: SelectItem<Value = V>,
        V: PartialEq,
    {
        self.matched
            .iter()
            .position(|it| it.value() == value)
            .map(|row| IndexPath::default().row(row))
    }

    fn perform_search(
        &mut self,
        query: &str,
        _window: &mut Window,
        _cx: &mut Context<SelectState<Self>>,
    ) -> Task<()> {
        self.filter(query);
        Task::ready(())
    }
}

pub struct AcpConfigSelectEntry {
    pub label: String,
    pub is_model_selector: bool,
    pub searchable: bool,
    pub state: Entity<SelectState<AcpOptionDelegate>>,
}

/// Complete UI & runtime state for the dedicated right-hand Agent Chat dock,
/// backed by `gpui-component` native inputs, searchable selects, scrollbars, and GFM Markdown views.
pub struct AgentChatState {
    pub open: bool,
    pub width: f32,
    pub config: ChatConfig,
    pub acp_args_buf: String,
    pub settings_open: bool,
    pub slash_menu_open: bool,
    pub input_text: String,
    pub composer_input: Entity<InputState>,
    pub base_url_input: Entity<InputState>,
    pub model_input: Entity<InputState>,
    pub api_key_input: Entity<InputState>,
    pub acp_cmd_input: Entity<InputState>,
    pub acp_args_input: Entity<InputState>,
    pub model_select: Entity<SelectState<AcpOptionDelegate>>,
    pub mode_select: Entity<SelectState<AcpOptionDelegate>>,
    pub config_selects: Vec<AcpConfigSelectEntry>,
    pub config_select_subs: Vec<Subscription>,
    pub feed_scroll: ScrollHandle,
    pub pending_images: Vec<UiChatImage>,
    pub messages: Vec<UiChatMessage>,
    pub session_gen: u64,
    pub is_streaming: bool,
    pub stopping: bool,
    pub status_line: String,
    pub pending_permission: Option<PendingPermissionPrompt>,
    // Cached ACP PATH/npx probe results (computed on settings open/change, never per-frame)
    pub acp_preset_dots: Vec<u32>,
    pub acp_resolved_hint: String,
    // Live native-harness metadata populated via ACP handshake & session updates
    pub agent_display_name: Option<String>,
    pub available_modes: Vec<SessionOption>,
    pub current_mode: Option<String>,
    pub available_models: Vec<SessionOption>,
    pub current_model: Option<String>,
    pub config_options: Vec<SessionConfigGroup>,
    pub available_commands: Vec<SlashCommandInfo>,
    pub usage: AgentUsageSummary,
    pub backend: Option<Box<dyn AgentBackend>>,
    pub event_task: Option<Task<()>>,
    _subscriptions: Vec<Subscription>,
}

impl AgentChatState {
    pub fn new(window: &mut Window, cx: &mut Context<SeisWorkstation>) -> Self {
        let config = ChatConfig::load_or_default();
        let acp_args_buf = config.acp_args.join(" ");

        let composer_input = cx.new(|cx| {
            InputState::new(window, cx)
                .auto_grow(2, 6)
                .soft_wrap(true)
                .placeholder("Ask SeisTect copilot or type / for commands… (Enter send, Shift+Enter newline)")
        });
        let base_url_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx).placeholder("https://api.openai.com/v1");
            s.set_value(config.base_url.clone(), window, cx);
            s
        });
        let model_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx).placeholder("gpt-4o");
            s.set_value(config.model.clone(), window, cx);
            s
        });
        let api_key_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx)
                .masked(true)
                .placeholder("Paste key or leave blank to use env var");
            s.set_value(config.api_key.clone(), window, cx);
            s
        });
        let acp_cmd_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx).placeholder("opencode");
            s.set_value(config.acp_command.clone(), window, cx);
            s
        });
        let acp_args_input = cx.new(|cx| {
            let mut s = InputState::new(window, cx).placeholder("acp");
            s.set_value(acp_args_buf.clone(), window, cx);
            s
        });
        let model_select = cx.new(|cx| {
            SelectState::new(AcpOptionDelegate::default(), None, window, cx).searchable(true)
        });
        let mode_select = cx.new(|cx| {
            SelectState::new(AcpOptionDelegate::default(), None, window, cx).searchable(false)
        });

        let mut subs = Vec::new();

        subs.push(cx.subscribe_in(
            &model_select,
            window,
            |this, entity, ev: &SelectEvent<AcpOptionDelegate>, window, cx| {
                if let SelectEvent::Confirm(Some(model_id)) = ev {
                    let chosen = model_id.clone();
                    let full_del =
                        AcpOptionDelegate::from_options(&this.agent_chat.available_models);
                    entity.update(cx, |s, cx| {
                        s.set_items(full_del, window, cx);
                        s.set_selected_value(&chosen, window, cx);
                    });
                    this.agent_chat.current_model = Some(chosen.clone());
                    this.agent_chat.status_line = format!("Switching model -> {chosen}…");
                    if let Some(b) = &this.agent_chat.backend {
                        b.set_model(&chosen);
                    }
                    cx.notify();
                }
            },
        ));

        subs.push(cx.subscribe_in(
            &mode_select,
            window,
            |this, entity, ev: &SelectEvent<AcpOptionDelegate>, window, cx| {
                if let SelectEvent::Confirm(Some(mode_id)) = ev {
                    let chosen = mode_id.clone();
                    let full_del =
                        AcpOptionDelegate::from_options(&this.agent_chat.available_modes);
                    entity.update(cx, |s, cx| {
                        s.set_items(full_del, window, cx);
                        s.set_selected_value(&chosen, window, cx);
                    });
                    this.agent_chat.current_mode = Some(chosen.clone());
                    if let Some(b) = &this.agent_chat.backend {
                        b.set_mode(&chosen);
                    }
                    cx.notify();
                }
            },
        ));

        subs.push(cx.subscribe_in(
            &composer_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    this.agent_chat.input_text = entity.read(cx).value().to_string();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    if this.agent_chat.is_streaming {
                        return;
                    }
                    let raw = entity.read(cx).value().to_string();
                    let trimmed = raw.trim().to_string();
                    if !trimmed.is_empty() || !this.agent_chat.pending_images.is_empty() {
                        entity.update(cx, |s, cx| s.set_value("", window, cx));
                        this.agent_chat.input_text.clear();
                        this.submit_agent_chat_prompt(trimmed, window, cx);
                    } else {
                        entity.update(cx, |s, cx| s.set_value("", window, cx));
                        this.agent_chat.input_text.clear();
                    }
                }
                _ => {}
            },
        ));

        subs.push(cx.subscribe_in(
            &base_url_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    this.agent_chat.config.base_url = entity.read(cx).value().to_string();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => this.save_and_apply_chat_settings(window, cx),
                _ => {}
            },
        ));

        subs.push(cx.subscribe_in(
            &model_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    this.agent_chat.config.model = entity.read(cx).value().to_string();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => this.save_and_apply_chat_settings(window, cx),
                _ => {}
            },
        ));

        subs.push(cx.subscribe_in(
            &api_key_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    this.agent_chat.config.api_key = entity.read(cx).value().to_string();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => this.save_and_apply_chat_settings(window, cx),
                _ => {}
            },
        ));

        subs.push(cx.subscribe_in(
            &acp_cmd_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    this.agent_chat.config.acp_command = entity.read(cx).value().to_string();
                    this.refresh_acp_probe_cache();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => this.save_and_apply_chat_settings(window, cx),
                _ => {}
            },
        ));

        subs.push(cx.subscribe_in(
            &acp_args_input,
            window,
            |this, entity, ev: &InputEvent, window, cx| match ev {
                InputEvent::Change => {
                    let s = entity.read(cx).value().to_string();
                    this.agent_chat.acp_args_buf = s.clone();
                    this.agent_chat.config.acp_args =
                        s.split_whitespace().map(|p| p.to_string()).collect();
                    this.refresh_acp_probe_cache();
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => this.save_and_apply_chat_settings(window, cx),
                _ => {}
            },
        ));

        Self {
            open: false,
            width: 420.0,
            config,
            acp_args_buf,
            settings_open: false,
            slash_menu_open: false,
            input_text: String::new(),
            composer_input,
            base_url_input,
            model_input,
            api_key_input,
            acp_cmd_input,
            acp_args_input,
            model_select,
            mode_select,
            config_selects: Vec::new(),
            config_select_subs: Vec::new(),
            feed_scroll: ScrollHandle::new(),
            pending_images: Vec::new(),
            messages: Vec::new(),
            session_gen: 1,
            is_streaming: false,
            stopping: false,
            status_line: "Ready".to_string(),
            pending_permission: None,
            acp_preset_dots: Vec::new(),
            acp_resolved_hint: String::new(),
            agent_display_name: None,
            available_modes: Vec::new(),
            current_mode: None,
            available_models: Vec::new(),
            current_model: None,
            config_options: Vec::new(),
            available_commands: Vec::new(),
            usage: AgentUsageSummary::default(),
            backend: None,
            event_task: None,
            _subscriptions: subs,
        }
    }
}

impl SeisWorkstation {
    /// Toggle the dedicated Agent Chat right dock (wired to header button & `Ctrl+L`).
    pub fn toggle_agent_chat(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.agent_chat.open = !self.agent_chat.open;
        if self.agent_chat.open {
            if self.agent_chat.backend.is_none() {
                self.restart_agent_chat_backend(window, cx);
            }
            self.agent_chat
                .composer_input
                .update(cx, |s, cx| s.focus(window, cx));
        } else {
            window.focus(&self.focus_handle);
        }
        self.mark_frame_dirty();
        cx.notify();
    }

    /// Build a direct in-process [`LocalCommandExecutor`] that routes `AgentCommand`s through
    /// `LiveBridgeHandle.call_tx` straight onto GPUI's foreground receiver (zero IPC hop).
    fn build_in_process_executor(&self) -> Option<LocalCommandExecutor> {
        let bridge = self.agent_bridge.as_ref()?;
        let call_tx = bridge.call_tx.clone();
        Some(Arc::new(move |actor, command| {
            let (reply_tx, reply_rx) = mpsc::sync_channel::<LiveBridgeResponse>(1);
            let req = LiveBridgeRequest {
                id: 0,
                actor: actor.to_string(),
                command,
            };
            call_tx
                .send_blocking(IncomingBridgeCall { req, reply_tx })
                .map_err(|_| "SeisTect desktop window is shutting down".to_string())?;
            let resp = reply_rx
                .recv()
                .map_err(|_| "SeisTect desktop dropped in-process tool reply channel".to_string())?;
            if resp.ok {
                Ok(resp.data.unwrap_or_else(|| serde_json::json!({ "ok": true })))
            } else {
                Err(resp
                    .error
                    .unwrap_or_else(|| "Workspace command failed".to_string()))
            }
        }))
    }

    /// Probe ACP preset binaries & resolved command once (called on settings open or edit, never per-frame).
    pub fn refresh_acp_probe_cache(&mut self) {
        self.agent_chat.acp_preset_dots = AcpPreset::ALL
            .into_iter()
            .map(|pr| match pr.resolve_launch() {
                Ok((_, _, false)) => 0x34d399,
                Ok((_, _, true)) => 0x38bdf8,
                Err(_) => {
                    if pr == AcpPreset::Custom {
                        TEXT_MUTED
                    } else {
                        0xf43f5e
                    }
                }
            })
            .collect();
        self.agent_chat.acp_resolved_hint = match self.agent_chat.config.resolved_acp_command() {
            Ok((cmd, args, used_npx)) => {
                let line = if args.is_empty() {
                    cmd
                } else {
                    format!("{cmd} {}", args.join(" "))
                };
                if used_npx {
                    format!("Resolved (npx auto-fallback): `{line}`")
                } else {
                    format!("Resolved: `{line}`")
                }
            }
            Err(e) => e,
        };
    }

    fn ensure_assistant_message(&mut self) -> &mut UiChatMessage {
        let need_new = !matches!(
            self.agent_chat.messages.last(),
            Some(UiChatMessage::Assistant { .. })
        );
        if need_new {
            let label = self
                .agent_chat
                .agent_display_name
                .clone()
                .unwrap_or_else(|| self.agent_chat.config.active_backend.label().to_string());
            self.agent_chat.messages.push(UiChatMessage::Assistant {
                backend: label,
                text: String::new(),
                thinking: String::new(),
                show_thinking: false,
                plan: Vec::new(),
                tool_calls: Vec::new(),
                images: Vec::new(),
                error: None,
            });
        }
        self.agent_chat.messages.last_mut().unwrap()
    }

    /// (Re)start the active [`AgentBackend`] (`NativeRust` or `AcpHarness`) and bind its event stream
    /// to GPUI's foreground executor.
    pub fn restart_agent_chat_backend(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.agent_chat.event_task = None;
        self.agent_chat.backend = None;
        self.agent_chat.is_streaming = false;
        self.agent_chat.stopping = false;
        self.agent_chat.session_gen = self.agent_chat.session_gen.wrapping_add(1);
        self.agent_chat.pending_permission = None;
        self.agent_chat.agent_display_name = None;
        self.agent_chat.available_modes.clear();
        self.agent_chat.current_mode = None;
        self.agent_chat.available_models.clear();
        self.agent_chat.current_model = None;
        self.agent_chat.config_options.clear();
        self.agent_chat.config_selects.clear();
        self.agent_chat.config_select_subs.clear();
        self.agent_chat.available_commands.clear();
        self.agent_chat.model_select.update(cx, |s, cx| {
            s.set_items(AcpOptionDelegate::default(), window, cx);
            s.set_selected_index(None, window, cx);
        });
        self.agent_chat.mode_select.update(cx, |s, cx| {
            s.set_items(AcpOptionDelegate::default(), window, cx);
            s.set_selected_index(None, window, cx);
        });
        self.agent_chat.usage = AgentUsageSummary::default();

        let cfg = self.agent_chat.config.clone();
        let ro_flag = self.agent_read_only_flag.clone();
        let backend_box: Option<Box<dyn AgentBackend>> = match cfg.active_backend {
            BackendKind::NativeRust => {
                if let Some(exec) = self.build_in_process_executor() {
                    self.agent_chat.status_line = format!("Native Rust · {}", cfg.model);
                    Some(Box::new(NativeRustBackend::spawn_with_read_only(
                        cfg, exec, ro_flag,
                    )))
                } else {
                    self.agent_chat.status_line = "Live bridge unavailable".to_string();
                    None
                }
            }
            BackendKind::AcpHarness => {
                let bridge_env = self
                    .agent_bridge
                    .as_ref()
                    .map(|b| b.child_env.clone())
                    .unwrap_or_default();
                let workspace_root = if !self.project.is_scratch() {
                    self.project.root().to_path_buf()
                } else {
                    std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
                };
                self.agent_chat.status_line =
                    format!("Connecting {}…", cfg.acp_preset.label());
                Some(Box::new(AcpHarnessBackend::spawn(
                    cfg,
                    AcpLaunchContext {
                        workspace_root,
                        bridge_env,
                        read_only: ro_flag,
                    },
                )))
            }
        };

        if let Some(b) = backend_box {
            let rx = b.events();
            self.agent_chat.backend = Some(b);
            let task = cx.spawn_in(window, async move |this, cx| {
                while let Ok(ev) = rx.recv().await {
                    let ok = this.update_in(cx, |this, window, cx| {
                        this.apply_agent_chat_event(ev, window, cx);
                        cx.notify();
                    });
                    if ok.is_err() {
                        break;
                    }
                }
            });
            self.agent_chat.event_task = Some(task);
        }
    }

    fn sync_acp_config_selects(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.agent_chat.config_selects.clear();
        self.agent_chat.config_select_subs.clear();

        let groups = self.agent_chat.config_options.clone();
        for grp in groups {
            if grp.options.is_empty() {
                continue;
            }
            let is_model_selector = grp.category.as_deref() == Some("model")
                || grp.id.to_ascii_lowercase().contains("model");
            let searchable = is_model_selector || grp.options.len() >= 6;
            let delegate = AcpOptionDelegate::from_options(&grp.options);
            let cur_val = grp.current_value.clone();
            let select_state = cx.new(|cx| {
                let mut s = SelectState::new(delegate, None, window, cx).searchable(searchable);
                if !cur_val.is_empty() {
                    s.set_selected_value(&cur_val, window, cx);
                }
                s
            });

            let cid = grp.id.clone();
            let lbl = grp.label.clone();
            let grp_options = grp.options.clone();
            let sub = cx.subscribe_in(
                &select_state,
                window,
                move |this, entity, ev: &SelectEvent<AcpOptionDelegate>, window, cx| {
                    if let SelectEvent::Confirm(Some(val)) = ev {
                        let chosen = val.clone();
                        let full_del = AcpOptionDelegate::from_options(&grp_options);
                        entity.update(cx, |s, cx| {
                            s.set_items(full_del, window, cx);
                            s.set_selected_value(&chosen, window, cx);
                        });
                        if let Some(g) = this
                            .agent_chat
                            .config_options
                            .iter_mut()
                            .find(|g| g.id == cid)
                        {
                            g.current_value = chosen.clone();
                        }
                        this.agent_chat.status_line = format!("{lbl}: {chosen}");
                        if let Some(b) = &this.agent_chat.backend {
                            b.set_config_option(&cid, &chosen);
                        }
                        cx.notify();
                    }
                },
            );

            self.agent_chat.config_select_subs.push(sub);
            self.agent_chat.config_selects.push(AcpConfigSelectEntry {
                label: grp.label,
                is_model_selector,
                searchable,
                state: select_state,
            });
        }
    }

    fn apply_agent_chat_event(
        &mut self,
        ev: ChatEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mut auto_scroll = false;
        match ev {
            ChatEvent::AgentInfo { name, version, .. } => {
                self.agent_chat.agent_display_name = Some(match version {
                    Some(v) if !v.is_empty() => format!("{name} v{v}"),
                    _ => name,
                });
            }
            ChatEvent::SessionCapabilities {
                modes,
                current_mode,
                models,
                current_model,
                config_options,
            } => {
                self.agent_chat.available_modes = modes;
                self.agent_chat.current_mode = current_mode;
                self.agent_chat.available_models = models;
                self.agent_chat.current_model = current_model;
                self.agent_chat.config_options = config_options;

                let model_del = AcpOptionDelegate::from_options(&self.agent_chat.available_models);
                let cur_m = self.agent_chat.current_model.clone();
                self.agent_chat.model_select.update(cx, |s, cx| {
                    s.set_items(model_del, window, cx);
                    if let Some(ref m) = cur_m {
                        s.set_selected_value(m, window, cx);
                    }
                });

                let mode_del = AcpOptionDelegate::from_options(&self.agent_chat.available_modes);
                let cur_md = self.agent_chat.current_mode.clone();
                self.agent_chat.mode_select.update(cx, |s, cx| {
                    s.set_items(mode_del, window, cx);
                    if let Some(ref m) = cur_md {
                        s.set_selected_value(m, window, cx);
                    }
                });

                self.sync_acp_config_selects(window, cx);
            }
            ChatEvent::ModeChanged(mode_id) => {
                self.agent_chat.current_mode = Some(mode_id.clone());
                let full_del = AcpOptionDelegate::from_options(&self.agent_chat.available_modes);
                self.agent_chat.mode_select.update(cx, |s, cx| {
                    s.set_items(full_del, window, cx);
                    s.set_selected_value(&mode_id, window, cx);
                });
            }
            ChatEvent::ModelChanged(model_id) => {
                self.agent_chat.current_model = Some(model_id.clone());
                let full_del = AcpOptionDelegate::from_options(&self.agent_chat.available_models);
                self.agent_chat.model_select.update(cx, |s, cx| {
                    s.set_items(full_del, window, cx);
                    s.set_selected_value(&model_id, window, cx);
                });
            }
            ChatEvent::ConfigOptionsUpdated(groups) => {
                self.agent_chat.config_options = groups;
                self.sync_acp_config_selects(window, cx);
            }
            ChatEvent::CommandsUpdated(cmds) => {
                self.agent_chat.available_commands = cmds;
            }
            ChatEvent::UsageUpdated {
                context_used,
                context_size,
                cost_usd,
                ..
            } => {
                if context_used.is_some() {
                    self.agent_chat.usage.context_used = context_used;
                }
                if context_size.is_some() {
                    self.agent_chat.usage.context_size = context_size;
                }
                if cost_usd.is_some() {
                    self.agent_chat.usage.cost_usd = cost_usd;
                }
            }
            ChatEvent::PlanUpdated(entries) => {
                if let UiChatMessage::Assistant { plan, .. } = self.ensure_assistant_message() {
                    *plan = entries;
                    auto_scroll = true;
                }
            }
            ChatEvent::TurnStarted { backend } => {
                self.agent_chat.is_streaming = true;
                self.agent_chat.stopping = false;
                let label = self
                    .agent_chat
                    .agent_display_name
                    .clone()
                    .unwrap_or(backend);
                self.agent_chat.status_line = format!("Working ({label})…");
                self.agent_chat.messages.push(UiChatMessage::Assistant {
                    backend: label,
                    text: String::new(),
                    thinking: String::new(),
                    show_thinking: false,
                    plan: Vec::new(),
                    tool_calls: Vec::new(),
                    images: Vec::new(),
                    error: None,
                });
                auto_scroll = true;
            }
            ChatEvent::TextDelta(chunk) => {
                if let UiChatMessage::Assistant { text, .. } = self.ensure_assistant_message() {
                    text.push_str(&chunk);
                    auto_scroll = true;
                }
            }
            ChatEvent::ThinkingDelta(chunk) => {
                if let UiChatMessage::Assistant { thinking, .. } = self.ensure_assistant_message() {
                    thinking.push_str(&chunk);
                }
            }
            ChatEvent::ToolCallStarted {
                call_id,
                name,
                kind,
                arguments,
                source,
                locations,
            } => {
                self.agent_chat.status_line = format!("Running {name}…");
                let focus_grid = extract_focus_grid(&arguments);
                let arguments_preview = serde_json::to_string(&arguments).unwrap_or_default();
                if let UiChatMessage::Assistant { tool_calls, .. } = self.ensure_assistant_message()
                {
                    if let Some(existing) = tool_calls.iter_mut().find(|t| t.call_id == call_id) {
                        existing.name = name;
                        if kind.is_some() {
                            existing.kind = kind;
                        }
                        if !locations.is_empty() {
                            existing.locations = locations;
                        }
                        if focus_grid.is_some() {
                            existing.focus_grid = focus_grid;
                        }
                    } else {
                        tool_calls.push(UiToolCall {
                            call_id,
                            name,
                            kind,
                            source,
                            arguments_preview,
                            ok: None,
                            summary: "Running…".to_string(),
                            output_pretty: String::new(),
                            expanded: false,
                            focus_grid,
                            locations,
                            diffs: Vec::new(),
                            terminal: None,
                        });
                    }
                    auto_scroll = true;
                }
            }
            ChatEvent::ToolCallUpdated(upd) => {
                self.apply_tool_call_update(upd);
                auto_scroll = true;
            }
            ChatEvent::ToolCallFinished {
                call_id,
                name,
                ok,
                summary,
                output,
                image,
            } => {
                let out_focus = extract_focus_grid(&output);
                let pretty = serde_json::to_string_pretty(&output).unwrap_or_default();
                if let UiChatMessage::Assistant {
                    tool_calls, images, ..
                } = self.ensure_assistant_message()
                {
                    if let Some(tc) = tool_calls
                        .iter_mut()
                        .rev()
                        .find(|t| t.call_id == call_id || (t.name == name && t.ok.is_none()))
                    {
                        tc.ok = Some(ok);
                        tc.summary = summary;
                        tc.output_pretty = pretty;
                        if tc.focus_grid.is_none() {
                            tc.focus_grid = out_focus;
                        }
                    }
                    if let Some(img) = image {
                        images.push(UiChatImage::from_chat_image(img));
                    }
                    auto_scroll = true;
                }
            }
            ChatEvent::PermissionRequested {
                request_id,
                tool_name,
                summary,
                arguments,
            } => {
                self.agent_chat.status_line = format!("Awaiting approval: {tool_name}");
                self.agent_chat.pending_permission = Some(PendingPermissionPrompt {
                    request_id,
                    tool_name,
                    summary,
                    arguments_preview: serde_json::to_string(&arguments).unwrap_or_default(),
                });
                auto_scroll = true;
            }
            ChatEvent::Status(msg) => {
                self.agent_chat.status_line = msg;
            }
            ChatEvent::TurnFinished { finish_reason } => {
                self.agent_chat.is_streaming = false;
                self.agent_chat.stopping = false;
                self.agent_chat.pending_permission = None;
                self.agent_chat.status_line = match finish_reason.as_str() {
                    "aborted" | "cancelled" => "Cancelled".to_string(),
                    "error" => "Error".to_string(),
                    _ => "Ready".to_string(),
                };
                if !self.project.is_scratch() {
                    let _ = crate::project_io::save_chat_history(
                        &self.project,
                        &self.agent_chat.messages,
                    );
                }
                auto_scroll = true;
            }
            ChatEvent::Error(err) => {
                self.agent_chat.is_streaming = false;
                self.agent_chat.stopping = false;
                self.agent_chat.pending_permission = None;
                self.agent_chat.status_line = "Error".to_string();
                if let UiChatMessage::Assistant { error, .. } = self.ensure_assistant_message() {
                    *error = Some(err);
                }
                auto_scroll = true;
            }
        }
        if auto_scroll {
            self.agent_chat.feed_scroll.scroll_to_bottom();
        }
    }

    fn apply_tool_call_update(&mut self, upd: ToolCallUpdatePayload) {
        let UiChatMessage::Assistant {
            tool_calls, images, ..
        } = self.ensure_assistant_message()
        else {
            return;
        };

        if let Some(img) = upd.image {
            images.push(UiChatImage::from_chat_image(img));
            if upd.call_id == "acp-inline-img" {
                return;
            }
        }

        let target = if let Some(idx) = tool_calls.iter().rposition(|t| t.call_id == upd.call_id) {
            &mut tool_calls[idx]
        } else {
            let name = upd.title.clone().unwrap_or_else(|| "tool".to_string());
            tool_calls.push(UiToolCall {
                call_id: upd.call_id.clone(),
                name,
                kind: upd.kind.clone(),
                source: "acp".to_string(),
                arguments_preview: upd
                    .arguments
                    .as_ref()
                    .and_then(|v| serde_json::to_string(v).ok())
                    .unwrap_or_default(),
                ok: None,
                summary: "Running…".to_string(),
                output_pretty: String::new(),
                expanded: false,
                focus_grid: upd.arguments.as_ref().and_then(extract_focus_grid),
                locations: Vec::new(),
                diffs: Vec::new(),
                terminal: None,
            });
            tool_calls.last_mut().unwrap()
        };

        if let Some(title) = upd.title
            && !title.is_empty()
        {
            target.name = title;
        }
        if upd.kind.is_some() {
            target.kind = upd.kind;
        }
        if let Some(status) = upd.status.as_deref() {
            match status {
                "completed" => target.ok = Some(true),
                "failed" | "error" => target.ok = Some(false),
                _ => {}
            }
        }
        if let Some(summary) = upd.summary {
            target.summary = summary;
        }
        if let Some(args) = upd.arguments {
            if target.focus_grid.is_none() {
                target.focus_grid = extract_focus_grid(&args);
            }
            target.arguments_preview = serde_json::to_string(&args).unwrap_or_default();
        }
        if let Some(out) = upd.output {
            if target.focus_grid.is_none() {
                target.focus_grid = extract_focus_grid(&out);
            }
            target.output_pretty = serde_json::to_string_pretty(&out).unwrap_or_default();
        }
        if !upd.locations.is_empty() {
            target.locations = upd.locations;
        }
        if !upd.diffs.is_empty() {
            target.diffs = upd.diffs;
        }
        if let Some(term) = upd.terminal {
            target.terminal = Some(term);
        }
    }

    /// Build a compact live workstation snapshot attached automatically to every user prompt.
    fn live_chat_context_summary(&self) -> String {
        let s = self.volume.survey();
        let active_vol = self.volumes.active().meta.name.clone();
        let tab_title = self
            .active_viz_window()
            .map(|t| t.title.clone())
            .unwrap_or_else(|| "Workspace".into());
        format!(
            "Project='{}' ({}), Tab='{tab_title}', Volume='{active_vol}', IL={}/{}, XL={}/{}, Z={}/{}, Horizons={}, Wells={}, ReadOnly={}",
            self.project.name(),
            self.project.root().display(),
            self.il_idx,
            s.n_il().saturating_sub(1),
            self.xl_idx,
            s.n_xl().saturating_sub(1),
            self.z_idx,
            s.n_z().saturating_sub(1),
            self.horizons.len(),
            self.wells.len(),
            self.agent_read_only
        )
    }

    /// Capture the currently focused tab's rendered viewport into a PNG and attach it to the next prompt.
    pub fn attach_live_viewport_to_chat(&mut self) {
        let active_kind = self.active_viz_kind().unwrap_or(VizWindowKind::Scene3D);
        let tab_img = match active_kind {
            VizWindowKind::Scene3D => self.frame_image.as_ref(),
            VizWindowKind::Section2D => {
                let tab = self.active_viz_window();
                if tab.is_some_and(|t| t.section_well_composite) {
                    self.well_section_image.as_ref()
                } else {
                    let ax = tab.map(|t| t.section_axis).unwrap_or(SliceAxis::Inline);
                    self.section_2d_images[ax as usize].as_ref()
                }
            }
            VizWindowKind::Map2D => {
                let tab = self.active_viz_window();
                if tab.is_some_and(|t| t.map_mode != Map2DMode::ZSlice) {
                    self.map_attr_image.as_ref()
                } else {
                    self.section_2d_images[SliceAxis::ZSlice as usize].as_ref()
                }
            }
            VizWindowKind::Wheeler => self.wheeler_image.as_ref(),
            _ => self.frame_image.as_ref(),
        };
        let img_opt = tab_img
            .or_else(|| self.frame_image.as_ref())
            .or_else(|| self.section_2d_images.iter().flatten().next())
            .or_else(|| self.map_attr_image.as_ref());
        let Some(ri) = img_opt else {
            self.push_toast(
                ToastLevel::Warning,
                "No rendered viewport frame available yet to attach",
            );
            return;
        };
        let Some(rgba_img) = render_image_to_rgba(ri) else {
            self.push_toast(ToastLevel::Warning, "Failed to read live viewport image");
            return;
        };
        let mut png_bytes = Vec::new();
        if image::DynamicImage::ImageRgba8(rgba_img)
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .is_err()
        {
            self.push_toast(ToastLevel::Error, "PNG encode failed for viewport attach");
            return;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
        let tab_label = self
            .active_viz_window()
            .map(|t| format!("{} (IL {} / XL {})", t.title, self.il_idx, self.xl_idx))
            .unwrap_or_else(|| "Live Viewport".into());
        let raw = ChatImage {
            mime_type: "image/png".to_string(),
            data_base64: b64,
            label: Some(tab_label),
            file_path: None,
        };
        self.agent_chat
            .pending_images
            .push(UiChatImage::from_chat_image(raw));
    }

    /// Submit a prompt (either from the composer or from a quick starter pill / slash command).
    pub fn submit_agent_chat_prompt(
        &mut self,
        prompt_text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let trimmed = prompt_text.trim().to_string();
        if trimmed.is_empty() && self.agent_chat.pending_images.is_empty() {
            return;
        }
        if self.agent_chat.is_streaming {
            return;
        }
        self.agent_chat.slash_menu_open = false;
        if self.agent_chat.backend.is_none() {
            self.restart_agent_chat_backend(window, cx);
        }

        let attached_ui = std::mem::take(&mut self.agent_chat.pending_images);
        let attached_raw: Vec<ChatImage> = attached_ui.iter().map(|i| i.raw.clone()).collect();
        self.agent_chat.messages.push(UiChatMessage::User {
            text: trimmed.clone(),
            images: attached_ui,
        });
        self.agent_chat.feed_scroll.scroll_to_bottom();

        let context_summary = if trimmed.starts_with('/') {
            None
        } else {
            Some(self.live_chat_context_summary())
        };

        if let Some(backend) = &self.agent_chat.backend {
            if let Err(err) = backend.send_prompt(UserPrompt {
                text: trimmed,
                context_summary,
                images: attached_raw,
            }) {
                self.apply_agent_chat_event(ChatEvent::Error(err), window, cx);
            }
        } else {
            self.apply_agent_chat_event(
                ChatEvent::Error(
                    "No active agent backend. Open Chat Settings to configure Native Rust or ACP."
                        .to_string(),
                ),
                window,
                cx,
            );
        }
        cx.notify();
    }

    pub fn save_and_apply_chat_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.agent_chat.config.base_url = self.agent_chat.base_url_input.read(cx).value().to_string();
        self.agent_chat.config.model = self.agent_chat.model_input.read(cx).value().to_string();
        self.agent_chat.config.api_key = self.agent_chat.api_key_input.read(cx).value().to_string();
        self.agent_chat.config.acp_command =
            self.agent_chat.acp_cmd_input.read(cx).value().to_string();
        let args_str = self.agent_chat.acp_args_input.read(cx).value().to_string();
        self.agent_chat.acp_args_buf = args_str.clone();
        self.agent_chat.config.acp_args = args_str
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();

        match self.agent_chat.config.save() {
            Ok(()) => {
                self.push_toast(ToastLevel::Success, "Saved Agent Chat settings");
            }
            Err(e) => {
                self.push_toast(ToastLevel::Warning, format!("Settings save warning: {e}"));
            }
        }
        self.agent_chat.settings_open = false;
        self.restart_agent_chat_backend(window, cx);
        self.agent_chat
            .composer_input
            .update(cx, |s, cx| s.focus(window, cx));
        cx.notify();
    }

    /// Render the dedicated right-hand Agent Chat dock with `gpui-component` native widgets.
    pub fn render_agent_chat_pane(
        &self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let streaming = self.agent_chat.is_streaming;
        let backend_badge = match self.agent_chat.config.active_backend {
            BackendKind::NativeRust => "Native".to_string(),
            BackendKind::AcpHarness => self
                .agent_chat
                .agent_display_name
                .clone()
                .unwrap_or_else(|| self.agent_chat.config.acp_preset.label().to_string()),
        };

        let header = div()
            .h(px(32.))
            .px(px(10.))
            .bg(c(BG_HEADER))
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
                    .child(icon(
                        Icon::Bolt,
                        12.5,
                        if streaming { 0x34d399 } else { ACCENT_BLUE },
                    ))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child("AGENT CHAT"),
                    )
                    .child(
                        div()
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .bg(c(0x162235))
                            .border_1()
                            .border_color(c(0x274060))
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0x7dd3fc))
                            .child(backend_badge),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child(
                        div()
                            .id("chat-settings-btn")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(if self.agent_chat.settings_open {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .text_color(if self.agent_chat.settings_open {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_chat.settings_open = !this.agent_chat.settings_open;
                                    if this.agent_chat.settings_open {
                                        this.refresh_acp_probe_cache();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("Settings"),
                    )
                    .child(
                        div()
                            .id("chat-clear-btn")
                            .px(px(5.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    for msg in this.agent_chat.messages.drain(..) {
                                        let imgs = match msg {
                                            UiChatMessage::User { images, .. }
                                            | UiChatMessage::Assistant { images, .. } => images,
                                        };
                                        for img in imgs {
                                            if let Some(ri) = img.render_image {
                                                cx.drop_image(ri, Some(window));
                                            }
                                        }
                                    }
                                    this.agent_chat.session_gen =
                                        this.agent_chat.session_gen.wrapping_add(1);
                                    this.agent_chat.pending_permission = None;
                                    this.agent_chat.is_streaming = false;
                                    this.agent_chat.stopping = false;
                                    if let Some(b) = &this.agent_chat.backend {
                                        b.clear_history();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("New"),
                    )
                    .child(
                        div()
                            .id("chat-close-btn")
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    this.toggle_agent_chat(window, cx);
                                }),
                            )
                            .child("✕"),
                    ),
            );

        let mut root = div()
            .w(px(self.agent_chat.width))
            .flex_shrink_0()
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(header);

        // Live ACP Session Bar (Modes, Models, Config Options, Context Usage)
        if let Some(session_bar) = self.render_live_session_bar(cx) {
            root = root.child(session_bar);
        }

        if self.agent_chat.settings_open {
            root = root.child(self.render_chat_settings_panel(cx));
        }

        // Scrollable message timeline with gpui-component vertical scrollbar & auto-scroll
        let mut feed = div()
            .id("agent-chat-feed")
            .size_full()
            .overflow_y_scroll()
            .track_scroll(&self.agent_chat.feed_scroll)
            .p(px(10.))
            .flex()
            .flex_col()
            .gap(px(8.));

        if self.agent_chat.messages.is_empty() {
            feed = feed.child(self.render_chat_empty_state(cx));
        } else {
            for (mi, msg) in self.agent_chat.messages.iter().enumerate() {
                feed = feed.child(self.render_chat_message(mi, msg, window, cx));
            }
        }

        root = root.child(
            div()
                .relative()
                .flex_1()
                .overflow_hidden()
                .child(feed)
                .vertical_scrollbar(&self.agent_chat.feed_scroll),
        );

        if let Some(perm) = &self.agent_chat.pending_permission {
            root = root.child(self.render_permission_banner(perm, cx));
        }

        if let Some(slash_bar) = self.render_slash_commands_bar(cx) {
            root = root.child(slash_bar);
        }

        root = root.child(self.render_chat_composer(cx));
        root.into_any_element()
    }

    /// Render the live ACP session toolbar (Modes, Searchable Models, Config Options, and Context/Cost meter).
    /// Placed right below the header so dropdown popovers always open downward with ample vertical space.
    fn render_live_session_bar(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let has_modes = !self.agent_chat.available_modes.is_empty();
        let has_legacy_models = !self.agent_chat.available_models.is_empty();
        let has_config_selects = !self.agent_chat.config_selects.is_empty();
        let has_usage = self.agent_chat.usage.context_used.is_some()
            || self.agent_chat.usage.cost_usd.is_some();

        if !has_modes && !has_legacy_models && !has_config_selects && !has_usage {
            return None;
        }

        let mut bar = div()
            .px(px(8.))
            .py(px(5.))
            .bg(c(0x0d1320))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(5.));

        if has_modes || has_usage {
            let mut top_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(5.));

            let mut left = div().flex().flex_wrap().items_center().gap(px(4.));

            if has_modes {
                if self.agent_chat.available_modes.len() <= 3 {
                    let cur = self.agent_chat.current_mode.as_deref();
                    for (i, m) in self.agent_chat.available_modes.iter().enumerate() {
                        let active = cur == Some(m.id.as_str());
                        let mid = m.id.clone();
                        left = left.child(
                            div()
                                .id(("acp-mode", i))
                                .px(px(6.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                                .hover(move |s| {
                                    if active {
                                        s.bg(c(ACCENT_BLUE))
                                    } else {
                                        s.bg(c(BG_HOVER))
                                    }
                                })
                                .cursor_pointer()
                                .text_size(px(9.))
                                .font_weight(if active {
                                    gpui::FontWeight::SEMIBOLD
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
                                    cx.listener(move |this, _, window, cx| {
                                        this.agent_chat.current_mode = Some(mid.clone());
                                        let full_del = AcpOptionDelegate::from_options(
                                            &this.agent_chat.available_modes,
                                        );
                                        this.agent_chat.mode_select.update(cx, |s, cx| {
                                            s.set_items(full_del, window, cx);
                                            s.set_selected_value(&mid, window, cx);
                                        });
                                        if let Some(b) = &this.agent_chat.backend {
                                            b.set_mode(&mid);
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(m.label.clone()),
                        );
                    }
                } else {
                    left = left.child(
                        div().w(px(150.)).child(
                            Select::new(&self.agent_chat.mode_select)
                                .xsmall()
                                .title_prefix("Mode: ")
                                .placeholder("Select mode…")
                                .menu_width(px(220.)),
                        ),
                    );
                }
            }

            top_row = top_row.child(left);

            if has_usage {
                let mut parts = Vec::new();
                if let Some(used) = self.agent_chat.usage.context_used {
                    if let Some(size) = self.agent_chat.usage.context_size {
                        parts.push(format!(
                            "{:.1}k/{:.0}k",
                            used as f64 / 1000.0,
                            size as f64 / 1000.0
                        ));
                    } else {
                        parts.push(format!("{:.1}k tok", used as f64 / 1000.0));
                    }
                }
                if let Some(cost) = self.agent_chat.usage.cost_usd {
                    parts.push(format!("${cost:.3}"));
                }
                top_row = top_row.child(
                    div()
                        .text_size(px(8.5))
                        .text_color(c(TEXT_MUTED))
                        .child(parts.join(" · ")),
                );
            }

            bar = bar.child(top_row);
        }

        if has_legacy_models || has_config_selects {
            let mut picker_row = div().flex().flex_wrap().items_center().gap(px(5.));

            // 1. Legacy ACP `models` searchable dropdown
            if has_legacy_models {
                picker_row = picker_row.child(
                    div().flex_1().min_w(px(170.)).child(
                        Select::new(&self.agent_chat.model_select)
                            .xsmall()
                            .placeholder("Select model…")
                            .search_placeholder("Search models (name or provider)…")
                            .menu_width(px(330.)),
                    ),
                );
            }

            // 2. Modern ACP v1 `configOptions` dropdowns (model selectors first & wide, others compact)
            for entry in self
                .agent_chat
                .config_selects
                .iter()
                .filter(|e| e.is_model_selector)
            {
                let mut sel = Select::new(&entry.state)
                    .xsmall()
                    .placeholder(format!("Select {}…", entry.label))
                    .menu_width(px(330.));
                if entry.searchable {
                    sel = sel.search_placeholder("Search models (name or provider)…");
                }
                picker_row = picker_row.child(div().flex_1().min_w(px(170.)).child(sel));
            }
            for entry in self
                .agent_chat
                .config_selects
                .iter()
                .filter(|e| !e.is_model_selector)
            {
                let mut sel = Select::new(&entry.state)
                    .xsmall()
                    .title_prefix(format!("{}: ", entry.label))
                    .placeholder(entry.label.clone())
                    .menu_width(px(230.));
                if entry.searchable {
                    sel = sel.search_placeholder(format!("Filter {}…", entry.label));
                }
                picker_row = picker_row.child(div().min_w(px(110.)).max_w(px(180.)).child(sel));
            }

            bar = bar.child(picker_row);
        }

        Some(bar.into_any_element())
    }

    /// Render the interactive Slash Command autocomplete bar above the composer.
    fn render_slash_commands_bar(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if self.agent_chat.available_commands.is_empty() {
            return None;
        }
        let typing_slash = self.agent_chat.input_text.starts_with('/');
        if !self.agent_chat.slash_menu_open && !typing_slash {
            return None;
        }
        let query = self
            .agent_chat
            .input_text
            .strip_prefix('/')
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        let matches: Vec<&SlashCommandInfo> = self
            .agent_chat
            .available_commands
            .iter()
            .filter(|c| {
                query.is_empty()
                    || c.name.to_ascii_lowercase().contains(&query)
                    || c.description.to_ascii_lowercase().contains(&query)
            })
            .take(6)
            .collect();

        if matches.is_empty() {
            return None;
        }

        let mut box_el = div()
            .mx(px(8.))
            .mb(px(4.))
            .p(px(5.))
            .rounded(px(7.))
            .bg(c(0x0d1320))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .flex()
            .flex_col()
            .gap(px(2.));

        for (ci, cmd_info) in matches.into_iter().enumerate() {
            let name_clean = cmd_info.name.trim_start_matches('/').to_string();
            let has_hint = cmd_info.input_hint.is_some();
            let label_cmd = format!("/{name_clean}");
            let desc = cmd_info.description.clone();

            box_el = box_el.child(
                div()
                    .id(("chat-slash-item", ci))
                    .px(px(7.))
                    .py(px(4.))
                    .rounded(px(5.))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, window, cx| {
                            this.agent_chat.slash_menu_open = false;
                            if has_hint {
                                let prefill = format!("/{name_clean} ");
                                this.agent_chat.input_text = prefill.clone();
                                this.agent_chat.composer_input.update(cx, |s, cx| {
                                    s.set_value(prefill, window, cx);
                                    s.focus(window, cx);
                                });
                                cx.notify();
                            } else {
                                this.agent_chat.input_text.clear();
                                this.agent_chat
                                    .composer_input
                                    .update(cx, |s, cx| s.set_value("", window, cx));
                                this.submit_agent_chat_prompt(format!("/{name_clean}"), window, cx);
                            }
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(ACCENT_ZSLICE))
                            .child(label_cmd),
                    )
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(desc),
                    ),
            );
        }

        Some(box_el.into_any_element())
    }

    fn render_chat_empty_state(&self, cx: &mut Context<Self>) -> AnyElement {
        let starters: [(&'static str, &'static str); 3] = [
            (
                "chat-start-0",
                "Inspect the active workspace and summarize the survey, volumes, horizons, and wells.",
            ),
            (
                "chat-start-1",
                "Run spectrum QC on the active volume and recommend non-harmonic RGB frequencies.",
            ),
            (
                "chat-start-2",
                "Run an autonomous discovery scan and summarize the highest-confidence anomalies.",
            ),
        ];

        let api_ready = self.agent_chat.config.active_backend == BackendKind::AcpHarness
            || !self.agent_chat.config.resolved_api_key().is_empty()
            || self.agent_chat.config.base_url.contains("localhost")
            || self.agent_chat.config.base_url.contains("127.0.0.1");

        let mut box_el = div()
            .p(px(10.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(7.))
            .child(
                div()
                    .text_size(px(11.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_PRIMARY))
                    .child("SeisTect Embedded Geoscience Copilot"),
            )
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!(
                        "Backend: {} · {} external MCP servers configured.",
                        match self.agent_chat.config.active_backend {
                            BackendKind::NativeRust =>
                                format!("Native Rust ({})", self.agent_chat.config.model),
                            BackendKind::AcpHarness =>
                                format!("ACP ({})", self.agent_chat.config.acp_preset.label()),
                        },
                        self.agent_chat
                            .config
                            .mcp_servers
                            .iter()
                            .filter(|s| s.enabled)
                            .count()
                    )),
            );

        if !api_ready {
            box_el = box_el.child(
                div()
                    .id("chat-open-settings-hint")
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(rgba(0xf59e0b22))
                    .border_1()
                    .border_color(c(0xf59e0b))
                    .cursor_pointer()
                    .text_size(px(10.))
                    .text_color(c(0xfbbf24))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.settings_open = true;
                            this.refresh_acp_probe_cache();
                            cx.notify();
                        }),
                    )
                    .child("No API key detected — click Settings to enter a key, point at Ollama, or switch to OpenCode / Pi ACP."),
            );
        }

        for (id, prompt) in starters {
            box_el = box_el.child(
                div()
                    .id(id)
                    .px(px(8.))
                    .py(px(6.))
                    .rounded(px(6.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_PRIMARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, window, cx| {
                            this.submit_agent_chat_prompt(prompt.to_string(), window, cx);
                        }),
                    )
                    .child(format!("▸ {prompt}")),
            );
        }

        box_el.into_any_element()
    }

    fn render_chat_message(
        &self,
        mi: usize,
        msg: &UiChatMessage,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match msg {
            UiChatMessage::User { text, images } => {
                let mut card = div()
                    .p(px(9.))
                    .rounded(px(8.))
                    .bg(c(0x162235))
                    .border_1()
                    .border_color(c(0x284366))
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(0x7dd3fc))
                            .child("YOU"),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(TEXT_PRIMARY))
                            .child(text.clone()),
                    );
                for img in images {
                    card = card.child(render_chat_thumbnail(img));
                }
                card.into_any_element()
            }
            UiChatMessage::Assistant {
                backend,
                text,
                thinking,
                show_thinking,
                plan,
                tool_calls,
                images,
                error,
            } => {
                let mut card = div()
                    .p(px(9.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(ACCENT_ZSLICE))
                            .child(backend.to_uppercase()),
                    );

                if !plan.is_empty() {
                    let mut plan_box = div()
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(0x23344f))
                        .flex()
                        .flex_col()
                        .gap(px(3.))
                        .child(
                            div()
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(c(0x93c5fd))
                                .child("PLAN"),
                        );
                    for item in plan {
                        let (sym, col) = match item.status.as_str() {
                            "completed" => ("✓", 0x34d399),
                            "in_progress" => ("◐", ACCENT_BLUE),
                            _ => ("○", TEXT_MUTED),
                        };
                        plan_box = plan_box.child(
                            div()
                                .flex()
                                .items_start()
                                .gap(px(5.))
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(c(col))
                                        .child(sym),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .text_size(px(10.))
                                        .text_color(c(if item.status == "completed" {
                                            TEXT_MUTED
                                        } else {
                                            TEXT_PRIMARY
                                        }))
                                        .child(item.content.clone()),
                                ),
                        );
                    }
                    card = card.child(plan_box);
                }

                if !thinking.is_empty() {
                    let expanded = *show_thinking;
                    card = card.child(
                        div()
                            .id(("chat-think-tog", mi))
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(0x0d121b))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .cursor_pointer()
                            .flex()
                            .flex_col()
                            .gap(px(3.))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(UiChatMessage::Assistant { show_thinking, .. }) =
                                        this.agent_chat.messages.get_mut(mi)
                                    {
                                        *show_thinking = !*show_thinking;
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child(if expanded {
                                        "▾ Reasoning"
                                    } else {
                                        "▸ Reasoning (click to inspect)"
                                    }),
                            )
                            .children(expanded.then(|| {
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(thinking.clone())
                            })),
                    );
                }

                for (ti, tc) in tool_calls.iter().enumerate() {
                    let badge_col = match tc.ok {
                        None => ACCENT_BLUE,
                        Some(true) => 0x34d399,
                        Some(false) => ACCENT_FAULT,
                    };
                    let badge_sym = match tc.ok {
                        None => "◐",
                        Some(true) => "✓",
                        Some(false) => "✕",
                    };
                    let (kind_lbl, kind_col) = tool_kind_badge(tc.kind.as_deref(), &tc.source);
                    let focus_pt = tc.focus_grid;

                    let mut row = div()
                        .id(("chat-tc", mi * 1000 + ti))
                        .px(px(7.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .hover(|s| s.bg(c(0x131b29)))
                        .cursor_pointer()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if let Some(UiChatMessage::Assistant { tool_calls, .. }) =
                                    this.agent_chat.messages.get_mut(mi)
                                    && let Some(item) = tool_calls.get_mut(ti)
                                {
                                    item.expanded = !item.expanded;
                                }
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.))
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(badge_col))
                                                .child(badge_sym),
                                        )
                                        .child(
                                            div()
                                                .px(px(4.))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(c(0x162032))
                                                .text_size(px(8.))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(kind_col))
                                                .child(kind_lbl),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(c(ACCENT_HORIZON))
                                                .child(tc.name.clone()),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.))
                                        .children(focus_pt.map(|pt| {
                                            div()
                                                .id(("chat-tc-focus", mi * 1000 + ti))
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
                                                .child("Focus")
                                        }))
                                        .child(
                                            div()
                                                .text_size(px(8.5))
                                                .text_color(c(TEXT_MUTED))
                                                .child(tc.source.clone()),
                                        ),
                                ),
                        );

                    if !tc.locations.is_empty() {
                        let mut locs = div().flex().flex_wrap().gap(px(4.));
                        for loc in &tc.locations {
                            let loc_txt = match loc.line {
                                Some(l) => format!("{}:{l}", loc.path),
                                None => loc.path.clone(),
                            };
                            locs = locs.child(
                                div()
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(c(0x111723))
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .text_size(px(8.5))
                                    .text_color(c(0x93c5fd))
                                    .child(loc_txt),
                            );
                        }
                        row = row.child(locs);
                    }

                    if !tc.summary.is_empty() {
                        row = row.child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child(tc.summary.clone()),
                        );
                    }

                    for diff in &tc.diffs {
                        row = row.child(render_diff_block(diff));
                    }

                    if let Some(ref term) = tc.terminal {
                        row = row.child(render_terminal_block(term));
                    }

                    if tc.expanded {
                        row = row.child(
                            div()
                                .pt(px(3.))
                                .border_t_1()
                                .border_color(c(BORDER_SUBTLE))
                                .text_size(px(9.))
                                .text_color(c(TEXT_MUTED))
                                .child(format!(
                                    "Args: {}\n{}",
                                    tc.arguments_preview, tc.output_pretty
                                )),
                        );
                    }
                    card = card.child(row);
                }

                for img in images {
                    card = card.child(render_chat_thumbnail(img));
                }

                if !text.is_empty() {
                    card = card.child(render_markdown(
                        text,
                        self.agent_chat.session_gen,
                        mi,
                        window,
                        cx,
                    ));
                }

                if let Some(err) = error {
                    card = card.child(
                        div()
                            .p(px(7.))
                            .rounded(px(6.))
                            .bg(rgba(0xf43f5e20))
                            .border_1()
                            .border_color(c(0xf43f5e))
                            .text_size(px(10.))
                            .text_color(c(0xfca5a5))
                            .child(err.clone()),
                    );
                }

                card.into_any_element()
            }
        }
    }

    fn render_permission_banner(
        &self,
        perm: &PendingPermissionPrompt,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let req_id_1 = perm.request_id.clone();
        let req_id_2 = perm.request_id.clone();
        let req_id_3 = perm.request_id.clone();

        div()
            .mx(px(8.))
            .mb(px(6.))
            .p(px(8.))
            .rounded(px(8.))
            .bg(rgba(0xf59e0b1f))
            .border_1()
            .border_color(c(0xf59e0b))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(
                div()
                    .text_size(px(10.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(0xfbbf24))
                    .child(format!("{} · {}", perm.tool_name, perm.summary)),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(perm.arguments_preview.clone()),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.))
                    .child(
                        div()
                            .id("chat-perm-allow")
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(0x16a34a))
                            .hover(|s| s.bg(c(0x22c55e)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(b) = &this.agent_chat.backend {
                                        b.resolve_permission(
                                            &req_id_1,
                                            PermissionDecision::AllowOnce,
                                        );
                                    }
                                    this.agent_chat.pending_permission = None;
                                    cx.notify();
                                }),
                            )
                            .child("Allow Once"),
                    )
                    .child(
                        div()
                            .id("chat-perm-session")
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(ACCENT_BLUE))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(b) = &this.agent_chat.backend {
                                        b.resolve_permission(
                                            &req_id_2,
                                            PermissionDecision::AllowSession,
                                        );
                                    }
                                    this.agent_chat.pending_permission = None;
                                    cx.notify();
                                }),
                            )
                            .child("Allow Session"),
                    )
                    .child(
                        div()
                            .id("chat-perm-deny")
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(0x7f1d1d))
                            .hover(|s| s.bg(c(0x991b1b)))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(b) = &this.agent_chat.backend {
                                        b.resolve_permission(&req_id_3, PermissionDecision::Deny);
                                    }
                                    this.agent_chat.pending_permission = None;
                                    cx.notify();
                                }),
                            )
                            .child("Deny"),
                    ),
            )
            .into_any_element()
    }

    fn render_chat_settings_panel(&self, cx: &mut Context<Self>) -> AnyElement {
        let cfg = &self.agent_chat.config;

        let labeled_input = |label: &'static str, input: Input| {
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_size(px(9.))
                        .text_color(c(TEXT_MUTED))
                        .child(label),
                )
                .child(input)
        };

        let mut panel = div()
            .p(px(9.))
            .bg(c(0x0e141f))
            .border_b_1()
            .border_color(c(BORDER_STRONG))
            .flex()
            .flex_col()
            .gap(px(7.))
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(
                        div()
                            .id("chat-be-native")
                            .flex_1()
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if cfg.active_backend == BackendKind::NativeRust {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .flex()
                            .justify_center()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if cfg.active_backend == BackendKind::NativeRust {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_chat.config.active_backend = BackendKind::NativeRust;
                                    cx.notify();
                                }),
                            )
                            .child("Native Rust + MCP"),
                    )
                    .child(
                        div()
                            .id("chat-be-acp")
                            .flex_1()
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if cfg.active_backend == BackendKind::AcpHarness {
                                c(ACCENT_BLUE)
                            } else {
                                c(BG_CONTROL)
                            })
                            .cursor_pointer()
                            .flex()
                            .justify_center()
                            .text_size(px(10.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if cfg.active_backend == BackendKind::AcpHarness {
                                rgb(0xffffff)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_chat.config.active_backend = BackendKind::AcpHarness;
                                    this.refresh_acp_probe_cache();
                                    cx.notify();
                                }),
                            )
                            .child("ACP Harness"),
                    ),
            );

        match cfg.active_backend {
            BackendKind::NativeRust => {
                let mut prov_row = div().flex().gap(px(4.));
                for (pi, p) in LlmProvider::ALL.into_iter().enumerate() {
                    let active = cfg.provider == p;
                    prov_row = prov_row.child(
                        div()
                            .id(("chat-prov", pi))
                            .flex_1()
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(if active { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                            .border_1()
                            .border_color(if active {
                                c(ACCENT_BLUE)
                            } else {
                                c(BORDER_SUBTLE)
                            })
                            .cursor_pointer()
                            .flex()
                            .justify_center()
                            .text_size(px(9.5))
                            .text_color(if active {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.agent_chat.config.provider = p;
                                    let url = p.default_base_url().to_string();
                                    let model = p.default_model().to_string();
                                    this.agent_chat.config.base_url = url.clone();
                                    this.agent_chat.config.model = model.clone();
                                    this.agent_chat
                                        .base_url_input
                                        .update(cx, |s, cx| s.set_value(url, window, cx));
                                    this.agent_chat
                                        .model_input
                                        .update(cx, |s, cx| s.set_value(model, window, cx));
                                    cx.notify();
                                }),
                            )
                            .child(p.label()),
                    );
                }

                let env_key_note = if cfg.api_key.is_empty() && !cfg.resolved_api_key().is_empty() {
                    "API KEY (loaded from env var — paste to override)"
                } else {
                    "API KEY (optional for Ollama; Ctrl+V paste, eye icon to reveal)"
                };

                panel = panel
                    .child(prov_row)
                    .child(labeled_input(
                        "BASE URL (OpenAI / OpenRouter / Ollama http://localhost:11434/v1)",
                        Input::new(&self.agent_chat.base_url_input).xsmall(),
                    ))
                    .child(labeled_input(
                        "MODEL",
                        Input::new(&self.agent_chat.model_input).xsmall(),
                    ))
                    .child(labeled_input(
                        env_key_note,
                        Input::new(&self.agent_chat.api_key_input)
                            .xsmall()
                            .mask_toggle(),
                    ))
                    .child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .child(
                                div()
                                    .id("chat-cfg-auto")
                                    .flex_1()
                                    .px(px(6.))
                                    .py(px(3.))
                                    .rounded(px(4.))
                                    .bg(if cfg.auto_approve_mutating {
                                        c(BG_ACTIVE_TINT)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_PRIMARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_chat.config.auto_approve_mutating =
                                                !this.agent_chat.config.auto_approve_mutating;
                                            cx.notify();
                                        }),
                                    )
                                    .child(if cfg.auto_approve_mutating {
                                        "☑ Auto-Approve Tools"
                                    } else {
                                        "☐ Ask Before Mutating"
                                    }),
                            )
                            .child(
                                div()
                                    .id("chat-cfg-alltools")
                                    .flex_1()
                                    .px(px(6.))
                                    .py(px(3.))
                                    .rounded(px(4.))
                                    .bg(if cfg.load_all_tools {
                                        c(BG_ACTIVE_TINT)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_PRIMARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_chat.config.load_all_tools =
                                                !this.agent_chat.config.load_all_tools;
                                            cx.notify();
                                        }),
                                    )
                                    .child(if cfg.load_all_tools {
                                        "All 38 Tools"
                                    } else {
                                        "Progressive Tools"
                                    }),
                            ),
                    );
            }
            BackendKind::AcpHarness => {
                let mut preset_row = div().flex().flex_wrap().gap(px(4.));
                for (i, pr) in AcpPreset::ALL.into_iter().enumerate() {
                    let active = cfg.acp_preset == pr;
                    let dot_col = self
                        .agent_chat
                        .acp_preset_dots
                        .get(i)
                        .copied()
                        .unwrap_or(TEXT_MUTED);
                    preset_row = preset_row.child(
                        div()
                            .id(("chat-acp-pr", i))
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(if active { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                            .border_1()
                            .border_color(if active {
                                c(ACCENT_BLUE)
                            } else {
                                c(BORDER_SUBTLE)
                            })
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .text_size(px(9.5))
                            .text_color(if active {
                                c(TEXT_PRIMARY)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.agent_chat.config.acp_preset = pr;
                                    let (cmd, args) = pr.default_command_and_args();
                                    let cmd_s = cmd.to_string();
                                    let args_s = args.join(" ");
                                    this.agent_chat.config.acp_command = cmd_s.clone();
                                    this.agent_chat.config.acp_args = args;
                                    this.agent_chat.acp_args_buf = args_s.clone();
                                    this.agent_chat
                                        .acp_cmd_input
                                        .update(cx, |s, cx| s.set_value(cmd_s, window, cx));
                                    this.agent_chat
                                        .acp_args_input
                                        .update(cx, |s, cx| s.set_value(args_s, window, cx));
                                    this.refresh_acp_probe_cache();
                                    cx.notify();
                                }),
                            )
                            .child(div().w(px(5.5)).h(px(5.5)).rounded(px(3.)).bg(c(dot_col)))
                            .child(pr.label()),
                    );
                }

                let resolved_hint = if self.agent_chat.acp_resolved_hint.is_empty() {
                    format!("Preset: {}", cfg.acp_preset.label())
                } else {
                    self.agent_chat.acp_resolved_hint.clone()
                };

                panel = panel
                    .child(preset_row)
                    .child(
                        div()
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(c(0x0b0e14))
                            .text_size(px(9.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(resolved_hint),
                    )
                    .child(labeled_input(
                        "ACP COMMAND (leave default for smart PATH + npx auto-resolution)",
                        Input::new(&self.agent_chat.acp_cmd_input).xsmall(),
                    ))
                    .child(labeled_input(
                        "ARGS (space-separated)",
                        Input::new(&self.agent_chat.acp_args_input).xsmall(),
                    ))
                    .child(
                        div()
                            .id("chat-acp-auto-perm")
                            .px(px(6.))
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(if cfg.auto_approve_mutating {
                                c(BG_ACTIVE_TINT)
                            } else {
                                c(BG_CONTROL)
                            })
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_PRIMARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_chat.config.auto_approve_mutating =
                                        !this.agent_chat.config.auto_approve_mutating;
                                    cx.notify();
                                }),
                            )
                            .child(if cfg.auto_approve_mutating {
                                "☑ Auto-Approve ACP Tool Permissions"
                            } else {
                                "☐ Prompt Before ACP Tool Actions"
                            }),
                    );
            }
        }

        let cfg_path_str = ChatConfig::config_path().display().to_string();
        panel = panel.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .pt(px(2.))
                .child(
                    div()
                        .id("chat-copy-cfg-path")
                        .px(px(6.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .text_color(c(TEXT_MUTED))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(
                                    cfg_path_str.clone(),
                                ));
                                this.push_toast(
                                    ToastLevel::Info,
                                    "Copied agent_chat.json path (add external MCPs there)",
                                );
                                cx.notify();
                            }),
                        )
                        .child("Copy Config Path"),
                )
                .child(
                    div()
                        .id("chat-save-apply")
                        .px(px(10.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(c(ACCENT_BLUE))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                this.save_and_apply_chat_settings(window, cx);
                            }),
                        )
                        .child("Save & Apply"),
                ),
        );

        panel.into_any_element()
    }

    fn render_chat_composer(&self, cx: &mut Context<Self>) -> AnyElement {
        let streaming = self.agent_chat.is_streaming;
        let read_only = self.agent_read_only;
        let has_slash_cmds = !self.agent_chat.available_commands.is_empty();
        let ctx_chip = format!(
            "{} · IL {} XL {} Z {}",
            self.volumes.active().meta.name, self.il_idx, self.xl_idx, self.z_idx
        );

        let mut pending_row = div().flex().flex_wrap().gap(px(4.));
        for (ii, img) in self.agent_chat.pending_images.iter().enumerate() {
            pending_row = pending_row.child(
                div()
                    .px(px(6.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(c(0x162235))
                    .border_1()
                    .border_color(c(0x284366))
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(9.))
                    .text_color(c(0x7dd3fc))
                    .child(format!("🖼 {}", img.label))
                    .child(
                        div()
                            .id(("chat-rm-img", ii))
                            .cursor_pointer()
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    if ii < this.agent_chat.pending_images.len() {
                                        let removed = this.agent_chat.pending_images.remove(ii);
                                        if let Some(ri) = removed.render_image {
                                            cx.drop_image(ri, Some(window));
                                        }
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            );
        }

        let mut controls = div().flex().items_center().gap(px(4.));
        if has_slash_cmds {
            controls = controls.child(
                div()
                    .id("chat-slash-toggle")
                    .px(px(5.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if self.agent_chat.slash_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(if self.agent_chat.slash_menu_open {
                        rgb(0xffffff)
                    } else {
                        c(ACCENT_ZSLICE)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.slash_menu_open = !this.agent_chat.slash_menu_open;
                            cx.notify();
                        }),
                    )
                    .child("/"),
            );
        }
        controls = controls
            .child(
                div()
                    .id("chat-attach-view")
                    .px(px(6.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(c(BG_CONTROL))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap(px(3.))
                    .text_size(px(9.))
                    .text_color(c(TEXT_SECONDARY))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.attach_live_viewport_to_chat();
                            cx.notify();
                        }),
                    )
                    .child(icon(Icon::Camera, 10.0, ACCENT_ZSLICE))
                    .child("View"),
            )
            .child(
                div()
                    .id("chat-ro-toggle")
                    .px(px(6.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if read_only { c(0xf59e0b) } else { c(BG_CONTROL) })
                    .cursor_pointer()
                    .text_size(px(9.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if read_only {
                        rgb(0x0b0e14)
                    } else {
                        c(0x34d399)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            let next = !this.agent_read_only;
                            this.set_agent_read_only(next);
                            cx.notify();
                        }),
                    )
                    .child(if read_only { "RO Lock" } else { "Live R/W" }),
            );

        let mut composer = div()
            .p(px(8.))
            .bg(c(BG_HEADER))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.))
                    .child(
                        div()
                            .overflow_hidden()
                            .text_size(px(9.))
                            .text_color(c(TEXT_MUTED))
                            .child(ctx_chip),
                    )
                    .child(controls),
            );

        if !self.agent_chat.pending_images.is_empty() {
            composer = composer.child(pending_row);
        }

        // Real gpui-component multi-line Input with cursor, selection, undo/redo, copy/paste, IME.
        // Capture Enter before InputState::enter inserts a newline at cursor; Shift+Enter inserts newline.
        let composer_input_wrap = div()
            .capture_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                let key = ev.keystroke.key.as_str();
                if key == "enter" || key == "return" {
                    if ev.keystroke.modifiers.shift {
                        cx.stop_propagation();
                        this.agent_chat
                            .composer_input
                            .update(cx, |s, cx| s.insert("\n", window, cx));
                    } else if !ev.keystroke.modifiers.alt {
                        cx.stop_propagation();
                        if this.agent_chat.is_streaming {
                            return;
                        }
                        let raw = this
                            .agent_chat
                            .composer_input
                            .read(cx)
                            .value()
                            .to_string();
                        let trimmed = raw.trim().to_string();
                        if !trimmed.is_empty() || !this.agent_chat.pending_images.is_empty() {
                            this.agent_chat
                                .composer_input
                                .update(cx, |s, cx| s.set_value("", window, cx));
                            this.agent_chat.input_text.clear();
                            this.submit_agent_chat_prompt(trimmed, window, cx);
                        }
                    }
                }
            }))
            .child(Input::new(&self.agent_chat.composer_input).small());

        let stopping = self.agent_chat.stopping;
        composer = composer.child(composer_input_wrap).child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .overflow_hidden()
                        .text_size(px(9.))
                        .text_color(c(TEXT_MUTED))
                        .child(self.agent_chat.status_line.clone()),
                )
                .child(if streaming {
                    div()
                        .id("chat-abort-btn")
                        .px(px(10.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(if stopping { c(0x991b1b) } else { c(0xdc2626) })
                        .hover(|s| s.bg(c(0xef4444)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                if this.agent_chat.stopping {
                                    // Second click while already stopping force-restarts a stuck backend.
                                    this.restart_agent_chat_backend(window, cx);
                                    this.agent_chat.status_line = "Backend restarted".to_string();
                                } else {
                                    this.agent_chat.stopping = true;
                                    this.agent_chat.status_line =
                                        "Stopping… (click again to force reset)".to_string();
                                    if let Some(b) = &this.agent_chat.backend {
                                        b.abort();
                                    }
                                }
                                cx.notify();
                            }),
                        )
                        .child(if stopping { "Force Reset" } else { "Stop" })
                } else {
                    div()
                        .id("chat-send-btn")
                        .px(px(11.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(c(ACCENT_BLUE))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                if this.agent_chat.is_streaming {
                                    return;
                                }
                                let text = this
                                    .agent_chat
                                    .composer_input
                                    .read(cx)
                                    .value()
                                    .to_string();
                                let trimmed = text.trim().to_string();
                                if trimmed.is_empty() && this.agent_chat.pending_images.is_empty() {
                                    return;
                                }
                                this.agent_chat.input_text.clear();
                                this.agent_chat
                                    .composer_input
                                    .update(cx, |s, cx| s.set_value("", window, cx));
                                this.submit_agent_chat_prompt(trimmed, window, cx);
                            }),
                        )
                        .child("Send ↵")
                }),
        );

        composer.into_any_element()
    }
}

fn tool_kind_badge(kind: Option<&str>, source: &str) -> (&'static str, u32) {
    match kind.map(|k| k.to_ascii_lowercase()).as_deref() {
        Some("read") => ("READ", 0x7dd3fc),
        Some("edit") => ("EDIT", ACCENT_HORIZON),
        Some("delete") => ("DEL", ACCENT_FAULT),
        Some("execute") => ("EXEC", 0x34d399),
        Some("search") => ("FIND", ACCENT_ZSLICE),
        Some("think") => ("THINK", ACCENT_WELL),
        Some("fetch") => ("WEB", ACCENT_BLUE),
        _ if source == "seistect" => ("SEIS", ACCENT_ZSLICE),
        _ if source.starts_with("mcp:") => ("MCP", ACCENT_WELL),
        _ => ("TOOL", TEXT_SECONDARY),
    }
}

fn render_chat_thumbnail(img: &UiChatImage) -> AnyElement {
    let aspect = if img.width > 0 && img.height > 0 {
        (img.height as f32 / img.width as f32).clamp(0.4, 0.9)
    } else {
        0.58
    };
    let h = (290.0 * aspect).clamp(110.0, 210.0);
    let ri = img.render_image.clone();

    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .w_full()
                .h(px(h))
                .rounded(px(6.))
                .overflow_hidden()
                .bg(c(0x0b0e14))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, _| {
                            if let Some(ref image_rc) = ri {
                                let _ = window.paint_image(
                                    bounds,
                                    Corners::all(px(5.)),
                                    image_rc.clone(),
                                    0,
                                    false,
                                );
                            }
                        },
                    )
                    .size_full(),
                ),
        )
        .child(
            div()
                .text_size(px(8.5))
                .text_color(c(TEXT_MUTED))
                .child(img.label.clone()),
        )
        .into_any_element()
}

/// Extract `[il, xl, z]` grid coordinates from tool arguments or outputs when present so the
/// chat card can render a one-click `Focus` jump button.
fn extract_focus_grid(val: &Value) -> Option<[usize; 3]> {
    if let Some(arr) = val.get("focus_grid").and_then(|v| v.as_array())
        && arr.len() >= 3
    {
        return Some([
            arr[0].as_u64()? as usize,
            arr[1].as_u64()? as usize,
            arr[2].as_u64()? as usize,
        ]);
    }
    if let (Some(il), Some(xl), Some(z)) = (
        val.get("il_idx").and_then(|v| v.as_u64()),
        val.get("xl_idx").and_then(|v| v.as_u64()),
        val.get("z_idx").and_then(|v| v.as_u64()),
    ) {
        return Some([il as usize, xl as usize, z as usize]);
    }
    if let (Some(il), Some(xl), Some(z)) = (
        val.get("seed_il").and_then(|v| v.as_u64()),
        val.get("seed_xl").and_then(|v| v.as_u64()),
        val.get("seed_z").and_then(|v| v.as_f64()),
    ) {
        return Some([il as usize, xl as usize, z.max(0.0).round() as usize]);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acp_option_delegate_filters_models_by_provider_label_and_multi_token_query() {
        let options = vec![
            SessionOption {
                id: "anthropic/claude-sonnet-4-5".into(),
                label: "Claude Sonnet 4.5".into(),
                description: Some("Fast balanced coding model".into()),
                group: Some("anthropic".into()),
            },
            SessionOption {
                id: "openai/gpt-5.2-codex".into(),
                label: "GPT-5.2 Codex".into(),
                description: Some("Agentic coding".into()),
                group: Some("openai".into()),
            },
            SessionOption {
                id: "google/gemini-2.5-pro".into(),
                label: "Gemini 2.5 Pro".into(),
                description: None,
                group: Some("google".into()),
            },
        ];

        let mut del = AcpOptionDelegate::from_options(&options);
        assert_eq!(del.items_count(0), 3);

        // Multi-token search across provider + model name
        del.filter("anth son 4");
        assert_eq!(del.items_count(0), 1);
        assert_eq!(
            del.item(IndexPath::default().row(0)).unwrap().id,
            "anthropic/claude-sonnet-4-5"
        );

        // Provider-only filter
        del.filter("google");
        assert_eq!(del.items_count(0), 1);
        assert_eq!(
            del.item(IndexPath::default().row(0)).unwrap().id,
            "google/gemini-2.5-pro"
        );

        // Clearing query restores full list
        del.filter("");
        assert_eq!(del.items_count(0), 3);
    }
}
