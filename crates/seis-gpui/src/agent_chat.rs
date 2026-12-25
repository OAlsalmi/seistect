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
    pub show_raw_json: bool,
    pub focus_grid: Option<[usize; 3]>,
    pub locations: Vec<ToolLocation>,
    pub diffs: Vec<ToolDiffBlock>,
    pub terminal: Option<ToolTerminalOutput>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AgentPaneTab {
    Chat,
    Structures,
    History,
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
        show_tool_calls: bool,
        plan: Vec<PlanItem>,
        tool_calls: Vec<UiToolCall>,
        images: Vec<UiChatImage>,
        error: Option<String>,
        turn_id: Option<u64>,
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
    pub active_tab: AgentPaneTab,
    pub auto_vision: bool,
    pub mention_menu_open: bool,
    pub missions_strip_open: bool,
    pub next_turn_id: u64,
    pub active_turn_id: Option<u64>,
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
    /// Per-message cached structure-spotlight matches `(sig, structure_ids)` eliminating
    /// per-frame lowercasing & substring scans across every message + tool output.
    pub mentions_cache: std::cell::RefCell<std::collections::HashMap<usize, (u64, Vec<usize>)>>,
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
            open: true,
            width: 390.0,
            active_tab: AgentPaneTab::Chat,
            auto_vision: false,
            mention_menu_open: false,
            missions_strip_open: false,
            next_turn_id: 1,
            active_turn_id: None,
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
            mentions_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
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
                show_tool_calls: false,
                plan: Vec::new(),
                tool_calls: Vec::new(),
                images: Vec::new(),
                error: None,
                turn_id: self.agent_chat.active_turn_id,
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
                let (bridge_env, mcp_http_url, mcp_http_token) = self
                    .agent_bridge
                    .as_ref()
                    .map(|b| {
                        (
                            b.child_env.clone(),
                            b.http_mcp_url.clone(),
                            b.http_mcp_token.clone(),
                        )
                    })
                    .unwrap_or_default();
                let raw_ws = if !self.project.is_scratch() {
                    self.project.root().join("agent_workspace")
                } else {
                    std::env::temp_dir().join("seistect_acp_workspace")
                };
                let workspace_root =
                    seis_agent::chat::acp::sanitize_acp_interpreter_workspace(&raw_ws);
                self.agent_chat.status_line =
                    format!("Connecting {}…", cfg.acp_preset.label());
                Some(Box::new(AcpHarnessBackend::spawn(
                    cfg,
                    AcpLaunchContext {
                        workspace_root,
                        bridge_env,
                        read_only: ro_flag,
                        mcp_http_url,
                        mcp_http_token,
                        allow_host_fs_and_terminal: false,
                    },
                )))
            }
        };

        if let Some(b) = backend_box {
            let rx = b.events();
            self.agent_chat.backend = Some(b);
            let task = cx.spawn_in(window, async move |this, cx| {
                // Coalesce bursts of TextDelta / ThinkingDelta tokens at ~30 Hz (33 ms) so high-speed
                // LLM streaming never triggers 200+ full-window GPUI repaints per second, while
                // flushing all structural/tool/done events immediately.
                let min_delta_interval = std::time::Duration::from_millis(33);
                let mut last_notify = std::time::Instant::now() - min_delta_interval;
                let mut batch: Vec<ChatEvent> = Vec::with_capacity(32);

                while let Ok(first) = rx.recv().await {
                    batch.clear();
                    let mut has_urgent = !matches!(
                        first,
                        ChatEvent::TextDelta(_) | ChatEvent::ThinkingDelta(_)
                    );
                    batch.push(first);
                    while let Ok(ev) = rx.try_recv() {
                        if !matches!(ev, ChatEvent::TextDelta(_) | ChatEvent::ThinkingDelta(_)) {
                            has_urgent = true;
                        }
                        batch.push(ev);
                        if batch.len() >= 128 {
                            break;
                        }
                    }
                    if !has_urgent {
                        let elapsed = last_notify.elapsed();
                        if elapsed < min_delta_interval {
                            cx.background_executor()
                                .timer(min_delta_interval - elapsed)
                                .await;
                            while let Ok(ev) = rx.try_recv() {
                                batch.push(ev);
                                if batch.len() >= 256 {
                                    break;
                                }
                            }
                        }
                    }
                    let drained: Vec<ChatEvent> = batch.drain(..).collect();
                    let ok = this.update_in(cx, |this, window, cx| {
                        for ev in drained {
                            this.apply_agent_chat_event(ev, window, cx);
                        }
                        cx.notify();
                    });
                    last_notify = std::time::Instant::now();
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
                let tid = self.agent_chat.next_turn_id;
                self.agent_chat.next_turn_id = self.agent_chat.next_turn_id.saturating_add(1);
                self.agent_chat.active_turn_id = Some(tid);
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
                    show_tool_calls: false,
                    plan: Vec::new(),
                    tool_calls: Vec::new(),
                    images: Vec::new(),
                    error: None,
                    turn_id: Some(tid),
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
                            show_raw_json: false,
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
                self.agent_chat.active_turn_id = None;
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
                self.agent_chat.active_turn_id = None;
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
                show_raw_json: false,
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

    /// Build a zero-roundtrip structured live workstation snapshot attached automatically to every user prompt.
    fn live_chat_context_summary(&self) -> String {
        let s = self.volume.survey();
        let active_vol_id = self.volumes.active_id();
        let vols: Vec<String> = self
            .volumes
            .entries()
            .iter()
            .map(|e| {
                let mark = if e.meta.id == active_vol_id { "*" } else { "" };
                format!(
                    "{mark}#{} '{}' ({})",
                    e.meta.id.0,
                    e.meta.name,
                    e.meta.role.short_badge()
                )
            })
            .collect();

        let tab_desc = self
            .active_viz_window()
            .map(|t| format!("'{}' ({:?})", t.title, t.kind))
            .unwrap_or_else(|| "Workspace".into());

        let selected_desc = match self.selected_node {
            crate::state::TreeSelection::Survey => "Survey".to_string(),
            crate::state::TreeSelection::Slice(ax) => format!("Slice({ax:?})"),
            crate::state::TreeSelection::ExtraSlice(id) => format!("ExtraSlice({id})"),
            crate::state::TreeSelection::VolumeCloud => "VolumeCloud".to_string(),
            crate::state::TreeSelection::Horizon(i) => self
                .horizons
                .get(i)
                .map(|h| format!("Horizon[{i}] '{}'", h.name))
                .unwrap_or_else(|| format!("Horizon[{i}]")),
            crate::state::TreeSelection::Fault(i) => self
                .faults
                .get(i)
                .map(|f| format!("Fault[{i}] '{}'", f.name))
                .unwrap_or_else(|| format!("Fault[{i}]")),
            crate::state::TreeSelection::PointSet(i) => self
                .point_sets
                .get(i)
                .map(|p| format!("PointSet[{i}] '{}'", p.name))
                .unwrap_or_else(|| format!("PointSet[{i}]")),
            crate::state::TreeSelection::Polygon(i) => self
                .polygons
                .get(i)
                .map(|p| format!("Polygon[{i}] '{}' ({} pts)", p.name, p.vertices.len()))
                .unwrap_or_else(|| format!("Polygon[{i}]")),
            crate::state::TreeSelection::Well(i) => self
                .wells
                .get(i)
                .map(|w| format!("Well[{i}] '{}'", w.name))
                .unwrap_or_else(|| format!("Well[{i}]")),
            crate::state::TreeSelection::WellLog(wi, ci) => format!("WellLog[{wi},{ci}]"),
            crate::state::TreeSelection::Geobody(i) => self
                .geobodies
                .get(i)
                .map(|g| format!("Geobody[{i}] '{}'", g.name))
                .unwrap_or_else(|| format!("Geobody[{i}]")),
            crate::state::TreeSelection::Structure(i) => self
                .structures
                .get(i)
                .map(|st| format!("Structure#{} '{}' ({})", st.id, st.name, st.kind))
                .unwrap_or_else(|| format!("Structure[{i}]")),
        };

        let hor_list: Vec<String> = self
            .horizons
            .iter()
            .enumerate()
            .take(8)
            .map(|(i, h)| {
                let act = if i == self.active_horizon { "*" } else { "" };
                format!("{act}{i}:'{}'({}pts)", h.name, h.pick_count())
            })
            .collect();

        let flt_list: Vec<String> = self
            .faults
            .iter()
            .enumerate()
            .take(6)
            .map(|(i, f)| format!("{i}:'{}'({}st)", f.name, f.sticks.len()))
            .collect();

        let poly_list: Vec<String> = self
            .polygons
            .iter()
            .enumerate()
            .take(6)
            .map(|(i, p)| {
                let act = if i == self.active_polygon { "*" } else { "" };
                format!("{act}{i}:'{}'[{}]({}v)", p.name, p.category, p.vertices.len())
            })
            .collect();

        let gb_list: Vec<String> = self
            .geobodies
            .iter()
            .enumerate()
            .take(6)
            .map(|(i, g)| format!("{i}:'{}'({}vox)", g.name, g.voxel_count()))
            .collect();

        let struct_list: Vec<String> = self
            .structures
            .iter()
            .take(12)
            .map(|st| {
                format!(
                    "#{}'{}'[{},{},focus={:?}]",
                    st.id,
                    st.name,
                    st.kind,
                    st.status.label(),
                    st.focus_grid
                )
            })
            .collect();

        let spotlight = if !self.highlight.active_structure_ids.is_empty() {
            format!("ids={:?}", self.highlight.active_structure_ids)
        } else if let Some(ref cat) = self.highlight.category_filter {
            format!("category='{cat}'")
        } else {
            "All".to_string()
        };

        let mut lines = vec![
            format!(
                "Project='{}' ({}) | ReadOnly={} | Tab={} | Camera(yaw={:.2},pitch={:.2},dist={:.2})",
                self.project.name(),
                self.project.root().display(),
                self.agent_read_only,
                tab_desc,
                self.camera.yaw,
                self.camera.pitch,
                self.camera.distance,
            ),
            format!(
                "Survey='{}' dims={}x{}x{} | Slice idx=({},{},{}) phys=(IL {}, XL {}, Z {:.0}{}) | Selected={}",
                s.name,
                s.n_il(),
                s.n_xl(),
                s.n_z(),
                self.il_idx,
                self.xl_idx,
                self.z_idx,
                s.inline.value_at(self.il_idx),
                s.crossline.value_at(self.xl_idx),
                s.z.value_at(self.z_idx),
                s.z_domain.unit_label(),
                selected_desc,
            ),
            format!("Volumes=[{}]", vols.join(", ")),
            format!(
                "Horizons=[{}] | Faults=[{}] | Polygons=[{}] | Geobodies=[{}] | Wells={}",
                hor_list.join(", "),
                flt_list.join(", "),
                poly_list.join(", "),
                gb_list.join(", "),
                self.wells.len(),
            ),
            format!(
                "Structures({})=[{}] | Spotlight={spotlight}",
                self.structures.len(),
                struct_list.join(", ")
            ),
        ];

        if self.show_interp_grid_box {
            let r = self.interp_grid;
            lines.push(format!(
                "ActiveInterpGrid=IL {}..{} XL {}..{} Z {}..{} step=({},{})",
                r.il_min, r.il_max, r.xl_min, r.xl_max, r.z_min, r.z_max, r.il_step, r.xl_step
            ));
        }
        if !self.synthesis.summary.trim().is_empty() {
            lines.push(format!("Synthesis='{}'", self.synthesis.summary.trim()));
        }
        if let Some(mem_block) = self.geology_memory.format_for_prompt(24) {
            lines.push(mem_block);
        }
        if !self.recent_canvas_pins.is_empty() {
            lines.push(format!(
                "RecentCanvasPins=[{}]",
                self.recent_canvas_pins.join("; ")
            ));
        }
        lines.join("\n")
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
                } else if tab.is_some_and(|t| t.section_arbitrary_line) {
                    self.arbitrary_section_image.as_ref()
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
        let (mime_type, compact_bytes) =
            seis_agent::chat::tools::compact_vision_image_bytes(&png_bytes);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&compact_bytes);
        let tab_label = self
            .active_viz_window()
            .map(|t| format!("{} (IL {} / XL {})", t.title, self.il_idx, self.xl_idx))
            .unwrap_or_else(|| "Live Viewport".into());
        let raw = ChatImage {
            mime_type: mime_type.to_string(),
            data_base64: b64,
            label: Some(tab_label),
            file_path: None,
        };
        self.agent_chat
            .pending_images
            .push(UiChatImage::from_chat_image(raw));
    }

    /// Spatial Pin-to-Chat ("Click & Ask"): drops a highlighted marker at `(il_f, xl_f, z_f)`,
    /// attaches an annotated PNG snapshot (cartographic 2D surface map when in a surface tab, or
    /// live viewport frame), and inserts exact physical coordinates + local ROI into Agent Chat.
    pub fn pin_location_to_agent_chat(
        &mut self,
        tab_idx: usize,
        il_f: f32,
        xl_f: f32,
        z_f: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let s = self.volume.survey().clone();
        let il_i = (il_f.round().max(0.0) as usize).min(s.n_il().saturating_sub(1));
        let xl_i = (xl_f.round().max(0.0) as usize).min(s.n_xl().saturating_sub(1));
        let z_i = (z_f.round().max(0.0) as usize).min(s.n_z().saturating_sub(1));
        let il_phys = s.inline.start as f32 + il_f * s.inline.step as f32;
        let xl_phys = s.crossline.start as f32 + xl_f * s.crossline.step as f32;
        let z_phys = s.z.start + z_f * s.z.step;
        let unit = s.z_domain.unit_label();

        let il0 = il_i.saturating_sub(16);
        let il1 = (il_i + 16).min(s.n_il().saturating_sub(1));
        let xl0 = xl_i.saturating_sub(16);
        let xl1 = (xl_i + 16).min(s.n_xl().saturating_sub(1));
        let z0 = z_i.saturating_sub(12);
        let z1 = (z_i + 12).min(s.n_z().saturating_sub(1));

        let pin_lbl = format!("IL {il_phys:.0} / XL {xl_phys:.0}");
        self.spatial_chat_pin = Some((il_f, xl_f, z_f, pin_lbl.clone()));
        self.set_slice_index(SliceAxis::Inline, il_i);
        self.set_slice_index(SliceAxis::Crossline, xl_i);
        self.set_slice_index(SliceAxis::ZSlice, z_i);

        let tab_info = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| (t.id, t.kind, t.map_mode, t.title.clone()));
        let mut attached_carto = false;
        if let Some((_, VizWindowKind::Map2D, mm, title)) = &tab_info
            && mm.is_surface_mode()
            && !matches!(mm, Map2DMode::HorizonProbeRgb)
        {
            let tmp_png = std::env::temp_dir().join(format!(
                "seistect_pin_chat_{}_{}_{}.png",
                il_i, xl_i, z_i
            ));
            if self.export_map_tab_cartographic_png(tab_idx, &tmp_png).is_ok()
                && let Ok(bytes) = std::fs::read(&tmp_png)
            {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                let raw = ChatImage {
                    mime_type: "image/png".to_string(),
                    data_base64: b64,
                    label: Some(format!("{title} · Pin {pin_lbl}")),
                    file_path: Some(tmp_png.to_string_lossy().to_string()),
                };
                self.agent_chat
                    .pending_images
                    .push(UiChatImage::from_chat_image(raw));
                attached_carto = true;
            }
        }
        if !attached_carto {
            self.attach_live_viewport_to_chat();
        }

        let map_val_clause = tab_info
            .as_ref()
            .and_then(|(tid, _, _, _)| self.tab_caches.get(tid))
            .and_then(|c| c.map_attr_values.as_ref())
            .and_then(|(mn_il, mn_xl, vals, _, u)| {
                let v = vals
                    .get(il_i.min(mn_il.saturating_sub(1)) * mn_xl + xl_i.min(mn_xl.saturating_sub(1)))
                    .copied()?;
                v.is_finite().then(|| format!(", surface={v:.2} {u}"))
            })
            .unwrap_or_default();

        let prompt = format!(
            "Inspect feature pinned at IL {il_phys:.0}, XL {xl_phys:.0}, Z {z_phys:.1} {unit}{map_val_clause} (grid [{il_i}, {xl_i}, {z_i}], local ROI IL {il0}..{il1}, XL {xl0}..{xl1}, Z {z0}..{z1}): "
        );
        self.insert_text_into_chat_composer(&prompt, window, cx);
        self.status_msg = format!("Pinned {pin_lbl} to Agent Chat with viewport snapshot");
    }

    /// Attach a user-drawn 2D canvas ROI box ("Draw-to-Ask") directly into Agent Chat with exact
    /// physical & grid bounds, intersecting wells/structures, live 3D spotlight frame, and snapshot PNG.
    #[allow(clippy::too_many_arguments)]
    pub fn pin_roi_to_agent_chat(
        &mut self,
        tab_idx: usize,
        il0: usize,
        il1: usize,
        xl0: usize,
        xl1: usize,
        z0: usize,
        z1: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let s = self.volume.survey().clone();
        let max_il = s.n_il().saturating_sub(1);
        let max_xl = s.n_xl().saturating_sub(1);
        let max_z = s.n_z().saturating_sub(1);
        let (il_lo, il_hi) = (il0.min(il1).min(max_il), il0.max(il1).min(max_il));
        let (xl_lo, xl_hi) = (xl0.min(xl1).min(max_xl), xl0.max(xl1).min(max_xl));
        let (z_lo, z_hi) = (z0.min(z1).min(max_z), z0.max(z1).min(max_z));
        let il_mid = (il_lo + il_hi) / 2;
        let xl_mid = (xl_lo + xl_hi) / 2;
        let z_mid = (z_lo + z_hi) / 2;

        let il_p0 = s.inline.value_at(il_lo);
        let il_p1 = s.inline.value_at(il_hi);
        let xl_p0 = s.crossline.value_at(xl_lo);
        let xl_p1 = s.crossline.value_at(xl_hi);
        let z_p0 = s.z.value_at(z_lo);
        let z_p1 = s.z.value_at(z_hi);
        let unit = s.z_domain.unit_label();

        self.spatial_chat_pin = Some((
            il_mid as f32,
            xl_mid as f32,
            z_mid as f32,
            format!("ROI IL {il_p0}-{il_p1} / XL {xl_p0}-{xl_p1}"),
        ));
        self.set_agent_canvas_activity(
            "draw_to_ask_roi",
            format!("User ROI: IL {il_p0}–{il_p1}, XL {xl_p0}–{xl_p1}, Z {z_p0:.0}–{z_p1:.0} {unit}"),
            Some([il_mid, xl_mid, z_mid]),
            Some(([il_lo, xl_lo, z_lo], [il_hi, xl_hi, z_hi])),
            false,
        );
        self.dirty_interp = true;
        self.mark_frame_dirty();

        // Collect nearby / intersecting structures & wells for zero-hallucination context.
        let mut nearby_structs: Vec<String> = self
            .structures
            .iter()
            .filter(|st| {
                st.visible
                    && st.roi_max[0] >= il_lo
                    && st.roi_min[0] <= il_hi
                    && st.roi_max[1] >= xl_lo
                    && st.roi_min[1] <= xl_hi
                    && st.roi_max[2] >= z_lo
                    && st.roi_min[2] <= z_hi
            })
            .take(5)
            .map(|st| format!("{} ({})", st.name, st.kind))
            .collect();
        nearby_structs.dedup();
        let nearby_wells: Vec<String> = self
            .wells
            .iter()
            .filter(|w| {
                w.visible
                    && w.trajectory.iter().any(|p| {
                        let wi = p[0].round().max(0.0) as usize;
                        let wx = p[1].round().max(0.0) as usize;
                        wi >= il_lo && wi <= il_hi && wx >= xl_lo && wx <= xl_hi
                    })
            })
            .take(4)
            .map(|w| w.name.clone())
            .collect();

        // Attach annotated viewport snapshot to Agent Chat.
        let tab_info = self
            .viz_tabs
            .get(tab_idx)
            .map(|t| (t.kind, t.map_mode, t.title.clone()));
        let mut attached = false;
        if let Some((VizWindowKind::Map2D, mm, title)) = &tab_info
            && mm.is_surface_mode()
            && !matches!(mm, Map2DMode::HorizonProbeRgb)
        {
            let tmp_png = std::env::temp_dir().join(format!(
                "seistect_roi_ask_{il_lo}_{il_hi}_{xl_lo}_{xl_hi}.png"
            ));
            if self.export_map_tab_cartographic_png(tab_idx, &tmp_png).is_ok()
                && let Ok(bytes) = std::fs::read(&tmp_png)
            {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                let raw = ChatImage {
                    mime_type: "image/png".to_string(),
                    data_base64: b64,
                    label: Some(format!("{title} · ROI IL {il_p0}-{il_p1}")),
                    file_path: Some(tmp_png.to_string_lossy().to_string()),
                };
                self.agent_chat
                    .pending_images
                    .push(UiChatImage::from_chat_image(raw));
                attached = true;
            }
        }
        if !attached {
            self.attach_live_viewport_to_chat();
        }

        let mut context_bits = Vec::new();
        if !nearby_structs.is_empty() {
            context_bits.push(format!("structures=[{}]", nearby_structs.join(", ")));
        }
        if !nearby_wells.is_empty() {
            context_bits.push(format!("wells=[{}]", nearby_wells.join(", ")));
        }
        let ctx_suffix = if context_bits.is_empty() {
            String::new()
        } else {
            format!(" ({})", context_bits.join("; "))
        };
        let prompt = format!(
            "Analyze drawn ROI IL {il_p0}–{il_p1}, XL {xl_p0}–{xl_p1}, Z {z_p0:.0}–{z_p1:.0} {unit} (grid IL {il_lo}..{il_hi}, XL {xl_lo}..{xl_hi}, Z {z_lo}..{z_hi}){ctx_suffix}: "
        );
        self.insert_text_into_chat_composer(&prompt, window, cx);
        self.status_msg = format!(
            "Sent drawn ROI (IL {il_p0}–{il_p1}, XL {xl_p0}–{xl_p1}) to Agent Chat"
        );
    }

    /// Open the Agent Chat dock (if closed), switch to the Chat tab, append/insert `text` into the composer, and focus it.
    pub fn insert_text_into_chat_composer(
        &mut self,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.agent_chat.open = true;
        self.agent_chat.active_tab = AgentPaneTab::Chat;
        let current = self
            .agent_chat
            .composer_input
            .read(cx)
            .value()
            .to_string();
        let next = if current.trim().is_empty() {
            text.to_string()
        } else if current.ends_with(' ') || current.ends_with('\n') {
            format!("{current}{text}")
        } else {
            format!("{current} {text}")
        };
        self.agent_chat.input_text = next.clone();
        self.agent_chat.composer_input.update(cx, |s, cx| {
            s.set_value(next, window, cx);
            s.focus(window, cx);
        });
        cx.notify();
    }

    /// Handle post-job automation hooks (e.g., posting structured 1-click whole-volume run
    /// summaries directly into Agent Chat and optionally chaining an AI visual critique turn).
    pub fn handle_post_job_action(
        &mut self,
        action: crate::state::PostJobAction,
        report: &Value,
        summary_line: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match action {
            crate::state::PostJobAction::SummarizeInChat {
                preset_label,
                chain_ai_review,
            } => {
                let n_attrs = report["attributes_saved_count"].as_u64().unwrap_or(0);
                let n_flt = report["fault_count"].as_u64().unwrap_or(0);
                let n_rej = report["rejected_fault_candidates"].as_u64().unwrap_or(0);
                let n_hor = report["horizon_count"].as_u64().unwrap_or(0);
                let n_unc = report["unconformity_count"].as_u64().unwrap_or(0);
                let n_chan = report["channel_count"].as_u64().unwrap_or(0);
                let n_clos = report["closure_count"].as_u64().unwrap_or(0);
                let n_salt = report["salt_count"].as_u64().unwrap_or(0);
                let n_gas = report["gas_dhi_count"].as_u64().unwrap_or(0);
                let n_ties = report["well_tie_count"].as_u64().unwrap_or(0);
                let oracle_pct = report["framework_oracle"]["score"]
                    .as_f64()
                    .map(|s| s * 100.0)
                    .unwrap_or(0.0);
                let oracle_ok = report["framework_oracle"]["passed"]
                    .as_bool()
                    .unwrap_or(false);
                let elapsed_s = report["elapsed_ms"].as_f64().unwrap_or(0.0) / 1000.0;
                let computed_list: Vec<&str> = report["attributes_computed"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();
                let reused_list: Vec<&str> = report["attributes_reused"]
                    .as_array()
                    .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                    .unwrap_or_default();

                let mut md = format!(
                    "### ✦ {preset_label} Complete ({elapsed_s:.1}s)\n\
                    - **Attributes:** {n_attrs} saved ({}{})\n\
                    - **Surfaces:** {n_hor} horizon(s) ({n_unc} unconformity)\n\
                    - **3D Faults:** {n_flt} verified ({n_rej} non-fault candidate(s) rejected)\n\
                    - **3D Channels:** {n_chan} channel system(s) & thalweg centerline(s)\n\
                    - **Traps & Fluids:** {n_clos} closure(s) · {n_salt} salt · {n_gas} soft-kick DHI(s)\n",
                    if computed_list.is_empty() {
                        "none newly computed".to_string()
                    } else {
                        format!("computed: {}", computed_list.join(", "))
                    },
                    if reused_list.is_empty() {
                        String::new()
                    } else {
                        format!("; reused: {}", reused_list.join(", "))
                    },
                );
                if n_ties > 0 {
                    md.push_str(&format!("- **Well-Top Auto-Ties:** {n_ties} marker match(es)\n"));
                }
                md.push_str(&format!(
                    "- **Framework Oracle:** {:.0}% ({})\n\n{}",
                    oracle_pct,
                    if oracle_ok { "PASSED ✓" } else { "NEEDS REVIEW ⚠" },
                    summary_line
                ));

                self.agent_chat.messages.push(UiChatMessage::Assistant {
                    backend: "SeisTect Auto-Pipeline".to_string(),
                    text: md,
                    thinking: String::new(),
                    show_thinking: false,
                    show_tool_calls: false,
                    plan: Vec::new(),
                    tool_calls: Vec::new(),
                    images: Vec::new(),
                    error: None,
                    turn_id: None,
                });
                self.agent_chat.status_line = "Ready".to_string();
                self.agent_chat.feed_scroll.scroll_to_bottom();

                if chain_ai_review && !self.agent_chat.is_streaming {
                    let review_prompt = format!(
                        "The 1-click '{preset_label}' whole-volume pipeline just finished ({n_attrs} derived attrs, {n_hor} horizons, {n_flt} faults, {n_chan} channels, {n_clos} closures, {n_ties} well ties, Framework Oracle {oracle_pct:.0}%). Please:\n\
                        1. Run `seistect_verify_framework` and render annotated visual probes (`seistect_render_visual_probe`) across the most important horizon/fault/channel intersections.\n\
                        2. Cross-check results against any loaded wells and Project Geological Memory, archiving any false/weak structures and promoting verified ones to `Confirmed`.\n\
                        3. Save key durable findings (verified horizons, channel trends, structural style) in `seistect_manage_memory`, refine the 5-chapter `GeologicalStory`, and open a 2D Surface Map (`seistect_open_window`) on the primary gridded horizon if available."
                    );
                    self.submit_agent_chat_prompt(review_prompt, window, cx);
                }
                cx.notify();
            }
        }
    }

    /// Execute built-in universal SeisTect geoscience slash commands (`/interpret`, `/channels`,
    /// `/surfaces`, `/faults`, `/attributes`, `/verify`, `/story`, `/memory`, `/report`, `/clear`).
    /// Returns `true` if handled directly (skipping raw LLM submission).
    fn try_handle_builtin_slash_command(
        &mut self,
        trimmed: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        use crate::state::AutoInterpretPreset;

        let Some(rest) = trimmed.strip_prefix('/') else {
            return false;
        };
        let mut parts = rest.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let arg = parts.next().unwrap_or("").trim();

        match cmd.as_str() {
            "interpret" | "auto" => {
                let a = arg.to_ascii_lowercase();
                let preset = if a.is_empty() || a == "all" || a == "full" {
                    AutoInterpretPreset::WholeVolumeAll
                } else if a.starts_with("surf") || a.starts_with("hor") {
                    AutoInterpretPreset::SurfacesOnly
                } else if a.starts_with("fault") || a.starts_with("flt") {
                    AutoInterpretPreset::FaultsOnly
                } else if a.starts_with("chan") {
                    AutoInterpretPreset::ChannelsOnly
                } else if a.starts_with("attr") {
                    AutoInterpretPreset::AttributesSuiteOnly
                } else if a.starts_with("trap") || a.starts_with("clos") || a.starts_with("dhi") {
                    AutoInterpretPreset::TrapsAndDhiOnly
                } else if a.starts_with("rgt") || a.starts_with("flat") || a.starts_with("wheel") {
                    AutoInterpretPreset::RgtWheelerOnly
                } else {
                    AutoInterpretPreset::WholeVolumeAll
                };
                self.launch_agent_interpret_mission(preset, window, cx);
                true
            }
            "fast" | "offline" => {
                let a = arg.to_ascii_lowercase();
                let preset = if a.is_empty() || a == "all" || a == "full" {
                    AutoInterpretPreset::WholeVolumeAll
                } else if a.starts_with("surf") || a.starts_with("hor") {
                    AutoInterpretPreset::SurfacesOnly
                } else if a.starts_with("fault") || a.starts_with("flt") {
                    AutoInterpretPreset::FaultsOnly
                } else if a.starts_with("chan") {
                    AutoInterpretPreset::ChannelsOnly
                } else if a.starts_with("attr") {
                    AutoInterpretPreset::AttributesSuiteOnly
                } else if a.starts_with("trap") || a.starts_with("clos") || a.starts_with("dhi") {
                    AutoInterpretPreset::TrapsAndDhiOnly
                } else {
                    AutoInterpretPreset::WholeVolumeAll
                };
                self.run_deterministic_pipeline_preset(preset, window, cx);
                true
            }
            "surfaces" | "horizons" => {
                self.launch_agent_interpret_mission(AutoInterpretPreset::SurfacesOnly, window, cx);
                true
            }
            "faults" => {
                self.launch_agent_interpret_mission(AutoInterpretPreset::FaultsOnly, window, cx);
                true
            }
            "channels" => {
                self.launch_agent_interpret_mission(AutoInterpretPreset::ChannelsOnly, window, cx);
                true
            }
            "attributes" | "attrs" => {
                self.launch_agent_interpret_mission(
                    AutoInterpretPreset::AttributesSuiteOnly,
                    window,
                    cx,
                );
                true
            }
            "rgt" | "flatten" | "wheeler" => {
                self.launch_agent_interpret_mission(AutoInterpretPreset::RgtWheelerOnly, window, cx);
                true
            }
            "report" => {
                self.export_geological_report_dialog();
                true
            }
            "memory" => {
                if arg.is_empty() {
                    let list = if self.geology_memory.entries.is_empty() {
                        "Project Geological Memory is currently empty. Use `/memory <fact>` to save survey polarity, verified markers, velocity notes, or rejected false positives.".to_string()
                    } else {
                        let mut s = format!(
                            "### Project Geological Memory ({} entries)\n",
                            self.geology_memory.entries.len()
                        );
                        for e in &self.geology_memory.entries {
                            s.push_str(&format!("- **[#{} {}]** {}\n", e.id, e.category, e.fact));
                        }
                        s
                    };
                    self.agent_chat.messages.push(UiChatMessage::Assistant {
                        backend: "SeisTect Memory".into(),
                        text: list,
                        thinking: String::new(),
                        show_thinking: false,
                        show_tool_calls: false,
                        plan: Vec::new(),
                        tool_calls: Vec::new(),
                        images: Vec::new(),
                        error: None,
                        turn_id: None,
                    });
                    self.agent_chat.feed_scroll.scroll_to_bottom();
                } else {
                    let entry = self
                        .geology_memory
                        .add("convention", arg, "user", None);
                    self.has_unsaved_changes = true;
                    if !self.project.is_scratch() {
                        let _ = crate::project_io::save_geology_memory(
                            &self.project,
                            &self.geology_memory,
                        );
                    }
                    self.agent_chat.messages.push(UiChatMessage::Assistant {
                        backend: "SeisTect Memory".into(),
                        text: format!(
                            "Saved to Project Geological Memory (**#{}**): _{}_",
                            entry.id, entry.fact
                        ),
                        thinking: String::new(),
                        show_thinking: false,
                        show_tool_calls: false,
                        plan: Vec::new(),
                        tool_calls: Vec::new(),
                        images: Vec::new(),
                        error: None,
                        turn_id: None,
                    });
                    self.agent_chat.feed_scroll.scroll_to_bottom();
                }
                cx.notify();
                true
            }
            "verify" => {
                self.submit_agent_chat_prompt(
                    "Run `seistect_verify_framework` and render annotated visual probes (`seistect_render_visual_probe`) across key inline, crossline, and Z-slice intersections. Critique every interpreted fault, horizon, channel, and DHI anomaly, archive weak ones, and promote verified structures with grounded evidence.".to_string(),
                    window,
                    cx,
                );
                true
            }
            "story" => {
                self.submit_agent_chat_prompt(
                    "Review all interpreted structures, horizons, faults, channels, and well ties, then author or update the 5-chapter interactive GeologicalStory via `seistect_manage_story` with navigable Story Beats pointing to exact [il, xl, z] coordinates.".to_string(),
                    window,
                    cx,
                );
                true
            }
            "clear" => {
                for msg in self.agent_chat.messages.drain(..) {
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
                self.agent_chat.session_gen = self.agent_chat.session_gen.wrapping_add(1);
                self.agent_chat.pending_permission = None;
                self.agent_chat.is_streaming = false;
                self.agent_chat.stopping = false;
                if let Some(b) = &self.agent_chat.backend {
                    b.clear_history();
                }
                cx.notify();
                true
            }
            _ => false,
        }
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
        self.agent_chat.slash_menu_open = false;
        self.agent_chat.mention_menu_open = false;
        self.agent_chat.active_tab = AgentPaneTab::Chat;
        if trimmed.starts_with('/') && self.try_handle_builtin_slash_command(&trimmed, window, cx) {
            return;
        }
        if self.agent_chat.is_streaming {
            return;
        }
        if self.agent_chat.auto_vision
            && self.agent_chat.pending_images.is_empty()
            && !trimmed.starts_with('/')
        {
            self.attach_live_viewport_to_chat();
        }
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

        // Unified Agent Co-Pilot Sub-Tab Bar: Chat | Structures (N) | History (M)
        let active_tab = self.agent_chat.active_tab;
        let sub_tabs = [
            ("copilot-tab-chat", "Chat".to_string(), AgentPaneTab::Chat),
            (
                "copilot-tab-struct",
                format!("Structures ({})", self.structures.len()),
                AgentPaneTab::Structures,
            ),
            (
                "copilot-tab-hist",
                format!("History ({})", self.agent_provenance.len()),
                AgentPaneTab::History,
            ),
        ];
        let mut tab_bar = div()
            .px(px(8.))
            .py(px(4.))
            .bg(c(0x0d121b))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .gap(px(4.));
        for (id, label, target_tab) in sub_tabs {
            let active = active_tab == target_tab;
            tab_bar = tab_bar.child(
                div()
                    .id(id)
                    .flex_1()
                    .py(px(3.))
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
                    .flex()
                    .justify_center()
                    .text_size(px(9.5))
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
                        cx.listener(move |this, _, _, cx| {
                            this.agent_chat.active_tab = target_tab;
                            cx.notify();
                        }),
                    )
                    .child(label),
            );
        }
        root = root.child(tab_bar);

        // Live Background Compute / Interpretation Stage Progress Strip (with 1-click Cancel)
        if let Some((rec, queued)) = self.job_manager.footer_summary() {
            let job_id = rec.id;
            let pct = rec.percent_u32();
            let frac = rec.fraction().unwrap_or(0.35).clamp(0.05, 1.0);
            let elapsed = rec.elapsed_secs();
            let stage_txt = if !rec.stage.is_empty() {
                rec.stage.clone()
            } else {
                rec.label.clone()
            };
            let pct_lbl = match pct {
                Some(p) => format!("{p}% · {elapsed:.1}s"),
                None => format!("{elapsed:.1}s"),
            };
            let q_badge = if queued > 0 {
                format!(" (+{queued} queued)")
            } else {
                String::new()
            };
            root = root.child(
                div()
                    .mx(px(8.))
                    .mt(px(6.))
                    .p(px(7.))
                    .rounded(px(6.))
                    .bg(c(0x0b221c))
                    .border_1()
                    .border_color(c(0x1f6b53))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.))
                            .child(
                                div()
                                    .flex_1()
                                    .overflow_hidden()
                                    .text_size(px(9.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0x6ee7b7))
                                    .child(format!("◐ {}{q_badge}", rec.label)),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .text_size(px(8.5))
                                            .text_color(c(0xa7f3d0))
                                            .child(pct_lbl),
                                    )
                                    .child(
                                        div()
                                            .id("copilot-cancel-job")
                                            .px(px(5.))
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(c(0x3f151b))
                                            .hover(|s| s.bg(c(0x991b1b)))
                                            .cursor_pointer()
                                            .text_size(px(8.5))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(0xfca5a5))
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, _, cx| {
                                                    this.job_manager.cancel(job_id);
                                                    cx.notify();
                                                }),
                                            )
                                            .child("Cancel"),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(8.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(stage_txt),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(4.))
                            .rounded(px(2.))
                            .bg(c(0x091613))
                            .overflow_hidden()
                            .child(
                                div()
                                    .h_full()
                                    .w(gpui::relative(frac))
                                    .bg(c(0x34d399)),
                            ),
                    ),
            );
        }

        // Actionable Launch Guard Banner when an Agent-First mission awaits Live Edit or AI Settings
        if let Some(pending_preset) = self.pending_agent_mission {
            let needs_unlock = self.agent_read_only;
            let needs_backend = !self.agent_backend_is_ready();
            let reason = match (needs_unlock, needs_backend) {
                (true, true) => format!(
                    "\"{}\" needs Live Edit mode and an AI backend (API key, local Ollama, or ACP harness).",
                    pending_preset.label()
                ),
                (true, false) => format!(
                    "\"{}\" is paused because Ask (Read-Only) Lock is active. Unlock Live Edit to let the AI compute attributes & interpret.",
                    pending_preset.label()
                ),
                (false, true) => format!(
                    "\"{}\" requires an AI backend — open Settings to add an API key, connect Ollama, or choose an ACP harness (OpenCode/Pi/Claude/Codex).",
                    pending_preset.label()
                ),
                (false, false) => format!(
                    "Ready to launch \"{}\".",
                    pending_preset.label()
                ),
            };
            let mut action_row = div().flex().flex_wrap().gap(px(4.));
            if !needs_unlock && !needs_backend {
                action_row = action_row.child(
                    div()
                        .id("copilot-guard-launch-ready")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(c(0x7c3aed))
                        .hover(|s| s.bg(c(0x8b5cf6)))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.launch_agent_interpret_mission(pending_preset, window, cx);
                                cx.notify();
                            }),
                        )
                        .child("✦ Launch AI Mission"),
                );
            }
            if needs_unlock && !needs_backend {
                action_row = action_row.child(
                    div()
                        .id("copilot-guard-unlock-run")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(c(0x7c3aed))
                        .hover(|s| s.bg(c(0x8b5cf6)))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.set_agent_read_only(false);
                                this.launch_agent_interpret_mission(pending_preset, window, cx);
                                cx.notify();
                            }),
                        )
                        .child("🔓 Unlock Live Edit & Launch AI"),
                );
            }
            if needs_backend {
                action_row = action_row.child(
                    div()
                        .id("copilot-guard-settings")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(c(ACCENT_BLUE))
                        .hover(|s| s.bg(c(0x3b82f6)))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.agent_chat.settings_open = true;
                                this.refresh_acp_probe_cache();
                                cx.notify();
                            }),
                        )
                        .child("⚙ Configure AI Backend"),
                );
            }
            action_row = action_row
                .child(
                    div()
                        .id("copilot-guard-offline")
                        .px(px(7.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .text_color(c(TEXT_SECONDARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.run_deterministic_pipeline_preset(pending_preset, window, cx);
                                cx.notify();
                            }),
                        )
                        .child("⚙ Offline Engine (No LLM)"),
                )
                .child(
                    div()
                        .id("copilot-guard-dismiss")
                        .px(px(5.))
                        .py(px(3.))
                        .rounded(px(4.))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(9.))
                        .text_color(c(TEXT_MUTED))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.pending_agent_mission = None;
                                cx.notify();
                            }),
                        )
                        .child("✕"),
                );

            root = root.child(
                div()
                    .mx(px(8.))
                    .mt(px(6.))
                    .p(px(8.))
                    .rounded(px(6.))
                    .bg(c(0x241936))
                    .border_1()
                    .border_color(c(0x7c3aed))
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0xe9d5ff))
                            .child(reason),
                    )
                    .child(action_row),
            );
        }

        if self.agent_chat.settings_open {
            root = root.child(self.render_chat_settings_panel(cx));
        }

        match active_tab {
            AgentPaneTab::Chat => {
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
            }
            AgentPaneTab::Structures => {
                root = root.child(self.render_structures_copilot_tab(cx));
            }
            AgentPaneTab::History => {
                root = root.child(self.render_history_copilot_tab(cx));
            }
        }
        root.into_any_element()
    }

    /// Unified `Structures` Co-Pilot sub-tab: Geological Synthesis card + dynamic category filters
    /// + full structure review/highlight/confirm/refine list + legacy hypothesis promotion.
    fn render_structures_copilot_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let mut body = div()
            .id("copilot-structures-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p(px(10.))
            .flex()
            .flex_col()
            .gap(px(8.));

        // 1. Geological Synthesis Card
        let synth_summary = if self.synthesis.summary.trim().is_empty() {
            "Ask the Agent to synthesize all interpreted faults, salt diapirs, gas shows & horizons into a cohesive basin conclusion.".to_string()
        } else {
            self.synthesis.summary.clone()
        };
        let mut synth_card = div()
            .p(px(9.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(0x3b2f63))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(0xa78bfa))
                            .child("SEISMIC GEOLOGICAL SYNTHESIS"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(
                                div()
                                    .id("copilot-auto-full")
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(0x14332a))
                                    .hover(|s| s.bg(c(0x16a34a)))
                                    .border_1()
                                    .border_color(c(0x22c55e))
                                    .cursor_pointer()
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0x86efac))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            this.run_full_survey_interpretation_async(window, cx);
                                            cx.notify();
                                        }),
                                    )
                                    .child("✦ AI Interpret"),
                            )
                            .child(
                                div()
                                    .id("copilot-export-rep")
                                    .px(px(5.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(8.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.export_geological_report_dialog();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Report"),
                            )
                            .child(
                                div()
                                    .id("copilot-refresh-synth")
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(0x2d234a))
                                    .hover(|s| s.bg(c(ACCENT_BLUE)))
                                    .cursor_pointer()
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0xe9d5ff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            this.submit_agent_chat_prompt(
                                                "Run `seistect_verify_framework` and render annotated visual probes (`seistect_render_visual_probe`) across key inline, crossline, and Z-slice intersections. Critique every interpreted fault (verify bedding cross-cut & throw), horizon (verify continuity & classified terminations), and anomaly (falsify weak salt/DHI claims). Archive any flawed structures, promote verified ones with grounded evidence, and refine the 5-chapter GeologicalStory via `seistect_manage_story`.".to_string(),
                                                window,
                                                cx,
                                            );
                                        }),
                                    )
                                    .child("✦ Critique & Story"),
                            ),
                    ),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_PRIMARY))
                    .child(synth_summary),
            );
        if !self.synthesis.structural_style.is_empty() {
            synth_card = synth_card.child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!("Style: {}", self.synthesis.structural_style)),
            );
        }
        if !self.synthesis.fluid_and_dhi_notes.is_empty() {
            synth_card = synth_card.child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(0xfbbf24))
                    .child(format!("Fluids / DHI: {}", self.synthesis.fluid_and_dhi_notes)),
            );
        }
        if !self.synthesis.uncertainties.is_empty() {
            for u in self.synthesis.uncertainties.iter().take(3) {
                synth_card = synth_card.child(
                    div()
                        .text_size(px(9.0))
                        .text_color(c(0xfca5a5))
                        .child(format!("⚠ {u}")),
                );
            }
        }
        if !self.synthesis.recommended_next_steps.is_empty() {
            for step in self.synthesis.recommended_next_steps.iter().take(3) {
                synth_card = synth_card.child(
                    div()
                        .text_size(px(9.5))
                        .text_color(c(TEXT_MUTED))
                        .child(format!("→ {step}")),
                );
            }
        }
        body = body.child(synth_card);

        // 1A. Persistent Project Geological Memory (auto-injected into every agent turn & saved across restarts)
        let mem_count = self.geology_memory.entries.len();
        let mut mem_card = div()
            .p(px(9.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(0x1f3a4d))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(0x38bdf8))
                                    .child("PROJECT GEOLOGICAL MEMORY"),
                            )
                            .child(
                                div()
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(4.))
                                    .bg(c(0x0c2438))
                                    .text_size(px(8.5))
                                    .text_color(c(0x7dd3fc))
                                    .child(format!("{mem_count}")),
                            ),
                    )
                    .child(
                        div()
                            .id("copilot-add-memory")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x0f2a3f))
                            .hover(|s| s.bg(c(0x0284c7)))
                            .border_1()
                            .border_color(c(0x38bdf8))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0xbae6fd))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    let starter = "Remember in project memory (`seistect_manage_memory`): ";
                                    this.agent_chat.active_tab = AgentPaneTab::Chat;
                                    this.agent_chat.input_text = starter.to_string();
                                    this.agent_chat.composer_input.update(cx, |s, cx| {
                                        s.set_value(starter, window, cx);
                                        s.focus(window, cx);
                                    });
                                    cx.notify();
                                }),
                            )
                            .child("+ Remember"),
                    ),
            );
        if self.geology_memory.entries.is_empty() {
            mem_card = mem_card.child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child("No saved survey conventions yet. Save polarity, verified markers, velocity notes, or rejected false positives so the AI remembers them across sessions."),
            );
        } else {
            for entry in self.geology_memory.entries.iter().rev().take(12) {
                let eid = entry.id;
                let (cat_bg, cat_fg) = match entry.category.as_str() {
                    "polarity" => (0x3b1f47_u32, 0xe879f9_u32),
                    "stratigraphy" => (0x3b2a0b_u32, 0xfbbf24_u32),
                    "structure" => (0x14332a_u32, 0x34d399_u32),
                    "well" => (0x102a45_u32, 0x60a5fa_u32),
                    "rejected" => (0x3f151b_u32, 0xf87171_u32),
                    _ => (0x1e293b_u32, 0x94a3b8_u32),
                };
                let meta_lbl = if let Some(cf) = entry.confidence {
                    format!("{} · {:.0}%", entry.source, cf * 100.0)
                } else {
                    entry.source.clone()
                };
                mem_card = mem_card.child(
                    div()
                        .px(px(6.))
                        .py(px(4.))
                        .rounded(px(5.))
                        .bg(c(0x0d131e))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_start()
                        .justify_between()
                        .gap(px(5.))
                        .child(
                            div()
                                .flex_1()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .child(
                                            div()
                                                .px(px(4.5))
                                                .py(px(0.5))
                                                .rounded(px(3.))
                                                .bg(c(cat_bg))
                                                .text_size(px(8.))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(cat_fg))
                                                .child(entry.category.to_ascii_uppercase()),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(8.))
                                                .text_color(c(TEXT_MUTED))
                                                .child(meta_lbl),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(entry.fact.clone()),
                                ),
                        )
                        .child(
                            div()
                                .id(("copilot-mem-del", eid as usize))
                                .px(px(4.))
                                .py(px(1.))
                                .rounded(px(3.))
                                .hover(|s| s.bg(c(0x3f151b)))
                                .cursor_pointer()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        cx.stop_propagation();
                                        if this.geology_memory.remove(eid) {
                                            this.has_unsaved_changes = true;
                                            if !this.project.is_scratch() {
                                                let _ = crate::project_io::save_geology_memory(
                                                    &this.project,
                                                    &this.geology_memory,
                                                );
                                            }
                                            this.status_msg = format!("Removed geological memory #{eid}");
                                            cx.notify();
                                        }
                                    }),
                                )
                                .child("×"),
                        ),
                );
            }
        }
        body = body.child(mem_card);

        // 1B. Interactive Geological Story Tour (click any Story Beat to fly slices + spotlight!)
        if let Some(story) = self.synthesis.story.clone() {
            let oracle_badge = match (story.framework_oracle_passed, story.framework_oracle_score) {
                (Some(true), Some(sc)) => (
                    format!("✓ Oracle {:.0}%", sc * 100.0),
                    0x064e3b_u32,
                    0x6ee7b7_u32,
                ),
                (Some(false), Some(sc)) => (
                    format!("⚠ Oracle {:.0}%", sc * 100.0),
                    0x451a03_u32,
                    0xfcd34d_u32,
                ),
                _ => ("Story".to_string(), 0x1e293b_u32, 0x93c5fd_u32),
            };
            let mut story_card = div()
                .p(px(9.))
                .rounded(px(8.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(0x1e3a5f))
                .flex()
                .flex_col()
                .gap(px(6.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(gpui::FontWeight::BOLD)
                                .text_color(c(0x7dd3fc))
                                .child(format!(
                                    "GEOLOGICAL STORY TOUR ({} beats)",
                                    story.total_beats()
                                )),
                        )
                        .child(
                            div()
                                .px(px(5.))
                                .py(px(1.5))
                                .rounded(px(4.))
                                .bg(c(oracle_badge.1))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(oracle_badge.2))
                                .child(oracle_badge.0),
                        ),
                );

            let mut beat_uid = 0usize;
            for ch in &story.chapters {
                let mut ch_box = div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .pt(px(3.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0xe2e8f0))
                            .child(ch.heading.clone()),
                    );
                if !ch.narrative.trim().is_empty() {
                    ch_box = ch_box.child(
                        div()
                            .text_size(px(9.0))
                            .text_color(c(TEXT_SECONDARY))
                            .child(ch.narrative.clone()),
                    );
                }
                for beat in &ch.beats {
                    let b_id = beat_uid;
                    beat_uid += 1;
                    let b_focus = beat.focus_grid;
                    let b_links = beat.linked_structure_names.clone();
                    let b_verified = beat.oracle_verified;
                    let border_col = if b_verified { 0x10b981 } else { 0x38bdf8 };
                    let mut beat_row = div()
                        .id(("story-beat", b_id))
                        .pl(px(7.))
                        .pr(px(6.))
                        .py(px(5.))
                        .rounded(px(5.))
                        .bg(c(0x0f172a))
                        .hover(|s| s.bg(c(0x162238)))
                        .border_l_2()
                        .border_color(c(border_col))
                        .cursor_pointer()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.focus_grid_point(b_focus);
                                if let Some(first_name) = b_links.first()
                                    && let Some(st) = this
                                        .structures
                                        .iter()
                                        .find(|s| s.name.eq_ignore_ascii_case(first_name))
                                {
                                    let sid = st.id;
                                    this.spotlight_structure(sid, false, false);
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
                                        .text_size(px(9.5))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("▸ {}", beat.title)),
                                )
                                .child(
                                    div()
                                        .text_size(px(8.0))
                                        .text_color(c(if b_verified { 0x34d399 } else { 0xfbbf24 }))
                                        .child(format!(
                                            "{} {:.0}%",
                                            if b_verified { "✓" } else { "○" },
                                            beat.confidence * 100.0
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(8.8))
                                .text_color(c(TEXT_SECONDARY))
                                .child(beat.claim.clone()),
                        );
                    if let Some(alt) = beat.alternative_hypotheses.first() {
                        beat_row = beat_row.child(
                            div()
                                .text_size(px(8.2))
                                .text_color(c(0xfbbf24))
                                .child(format!("Alt: {alt}")),
                        );
                    }
                    ch_box = ch_box.child(beat_row);
                }
                story_card = story_card.child(ch_box);
            }
            body = body.child(story_card);
        }

        // 2. Category Spotlight Filter Bar
        let cats = seis_interp::summarize_structure_categories(&self.structures);
        if !cats.is_empty() {
            let is_all = !self.highlight.is_spotlight_active();
            let mut cat_row = div().flex().flex_wrap().gap(px(4.)).child(
                div()
                    .id("copilot-cat-all")
                    .px(px(6.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if is_all { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                    .cursor_pointer()
                    .text_size(px(9.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if is_all { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.highlight.clear();
                            this.dirty_interp = true;
                            this.dirty_section_2d = true;
                            this.mark_frame_dirty();
                            cx.notify();
                        }),
                    )
                    .child(format!("All ({})", self.structures.len())),
            );
            for (ci, (kind_lbl, count, accent)) in cats.into_iter().enumerate() {
                let active = self
                    .highlight
                    .category_filter
                    .as_deref()
                    .is_some_and(|c_str| c_str.eq_ignore_ascii_case(&kind_lbl));
                let kind_click = kind_lbl.clone();
                cat_row = cat_row.child(
                    div()
                        .id(("copilot-cat", ci))
                        .px(px(6.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(if active { c(accent) } else { c(BG_CONTROL) })
                        .border_1()
                        .border_color(if active { c(accent) } else { c(BORDER_SUBTLE) })
                        .cursor_pointer()
                        .text_size(px(9.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_PRIMARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if active {
                                    this.spotlight_category(None);
                                } else {
                                    this.spotlight_category(Some(kind_click.clone()));
                                }
                                cx.notify();
                            }),
                        )
                        .child(format!("{kind_lbl} ({count})")),
                );
            }
            body = body.child(cat_row);
        }

        // 3. Structure Cards
        if self.structures.is_empty() {
            body = body.child(
                div()
                    .p(px(10.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child("No geological structures registered yet."),
                    )
                    .child(
                        div()
                            .id("copilot-struct-empty-scan")
                            .px(px(8.))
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
                                    this.submit_agent_chat_prompt(
                                        "Interpret faults, salt diapirs, bright spots/gas shows, and major horizons directly from the seismic volume, register them as GeologicalStructures, and spotlight them on the canvas.".to_string(),
                                        window,
                                        cx,
                                    );
                                }),
                            )
                            .child("✦ Interpret Structures from Seismic"),
                    ),
            );
        } else {
            for (si, st) in self.structures.iter().enumerate() {
                let st_id = st.id;
                let col_hex = st.color_hex();
                let is_spot = self.highlight.is_structure_highlighted(st);
                let kind_lbl = seis_interp::canonical_kind_label(&st.kind);
                let st_name = st.name.clone();
                let st_name_ask = st.name.clone();
                let kind_ask = kind_lbl.clone();
                let status_lbl = st.status.label();
                let status_col = st.status.accent_hex();
                let is_confirmed = st.status == seis_interp::StructureStatus::Confirmed;

                let mut card = div()
                    .id(("copilot-st-card", si))
                    .p(px(8.))
                    .rounded(px(7.))
                    .bg(if is_spot { c(BG_ACTIVE_TINT) } else { c(BG_CARD) })
                    .border_1()
                    .border_color(if is_spot { c(col_hex) } else { c(BORDER_SUBTLE) })
                    .flex()
                    .flex_col()
                    .gap(px(5.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(5.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.))
                                    .overflow_hidden()
                                    .child(
                                        div()
                                            .w(px(8.))
                                            .h(px(8.))
                                            .flex_shrink_0()
                                            .rounded(px(4.))
                                            .bg(c(col_hex)),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(st_name),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(3.))
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .px(px(4.))
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(c(0x162235))
                                            .text_size(px(8.5))
                                            .text_color(c(col_hex))
                                            .child(kind_lbl),
                                    )
                                    .child(
                                        div()
                                            .px(px(4.))
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(rgba((status_col << 8) | 0x26))
                                            .text_size(px(8.))
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(c(status_col))
                                            .child(format!(
                                                "{status_lbl} {:.0}%",
                                                st.confidence * 100.0
                                            )),
                                    ),
                            ),
                    );

                let desc = if !st.conclusion.is_empty() {
                    st.conclusion.clone()
                } else {
                    st.summary.clone()
                };
                if !desc.is_empty() {
                    card = card.child(
                        div()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(desc),
                    );
                }

                card = card.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(4.))
                        .child(
                            div()
                                .id(("cp-st-spot", si))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(if is_spot { c(col_hex) } else { c(BG_CONTROL) })
                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(if is_spot {
                                    rgb(0x0b0e14)
                                } else {
                                    c(TEXT_PRIMARY)
                                })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, ev: &gpui::MouseDownEvent, _, cx| {
                                        let multi = ev.modifiers.shift || ev.modifiers.control;
                                        this.spotlight_structure(st_id, multi, true);
                                        cx.notify();
                                    }),
                                )
                                .child(if is_spot { "★ Spotlighted" } else { "Spotlight" }),
                        )
                        .child(
                            div()
                                .id(("cp-st-conf", si))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .text_color(if is_confirmed {
                                    c(TEXT_MUTED)
                                } else {
                                    c(0x34d399)
                                })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Some(s) = this.structures.get_mut(si) {
                                            s.status = if s.status
                                                == seis_interp::StructureStatus::Confirmed
                                            {
                                                seis_interp::StructureStatus::Archived
                                            } else {
                                                seis_interp::StructureStatus::Confirmed
                                            };
                                            this.has_unsaved_changes = true;
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(if is_confirmed { "Archive" } else { "Confirm ✓" }),
                        )
                        .child(
                            div()
                                .id(("cp-st-rmode", si))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(if st.render_mode != seis_interp::StructureRenderMode::Solid {
                                    c(0x162a42)
                                } else {
                                    c(BG_CONTROL)
                                })
                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .text_color(if st.render_mode != seis_interp::StructureRenderMode::Solid {
                                    c(0x7dd3fc)
                                } else {
                                    c(TEXT_SECONDARY)
                                })
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Some(s) = this.structures.get_mut(si) {
                                            s.render_mode = s.render_mode.cycle_next();
                                            this.has_unsaved_changes = true;
                                            this.dirty_interp = true;
                                            this.mark_frame_dirty();
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(st.render_mode.label()),
                        )
                        .child(
                            div()
                                .id(("cp-st-ask", si))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(0x1f1938))
                                .hover(|s| s.bg(c(ACCENT_BLUE)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .text_color(c(0xc4b5fd))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, window, cx| {
                                        this.insert_text_into_chat_composer(
                                            &format!(
                                                "Refine structure \"{st_name_ask}\" ({kind_ask}) from seismic attributes and update its conclusion:"
                                            ),
                                            window,
                                            cx,
                                        );
                                    }),
                                )
                                .child("✦ Refine"),
                        )
                        .child(
                            div()
                                .id(("cp-st-props", si))
                                .px(px(5.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(9.))
                                .text_color(c(TEXT_MUTED))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.selected_node =
                                            crate::state::TreeSelection::Structure(si);
                                        this.inspector_view = crate::state::InspectorView::Object;
                                        this.inspector_open = true;
                                        cx.notify();
                                    }),
                                )
                                .child("Props"),
                        ),
                );
                body = body.child(card);
            }
        }

        // 4. Pending Autonomous Discovery Hypotheses (1-click Promote to Structure)
        let pending_hyps: Vec<(usize, &seis_interp::GeologicalHypothesis)> = self
            .hypotheses
            .iter()
            .enumerate()
            .filter(|(_, h)| h.status == seis_interp::FindingStatus::Proposed)
            .collect();
        if !pending_hyps.is_empty() {
            body = body.child(
                div()
                    .pt(px(4.))
                    .text_size(px(9.))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(c(TEXT_MUTED))
                    .child(format!("DISCOVERY PROPOSALS ({})", pending_hyps.len())),
            );
            for (hi, hyp) in pending_hyps {
                let h_title = hyp.title.clone();
                let h_cls = hyp.classification.clone();
                let h_claim = hyp.claim.clone();
                let h_focus = hyp.focus_grid;
                body = body.child(
                    div()
                        .id(("cp-hyp-card", hi))
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(c(0x111723))
                        .border_1()
                        .border_color(c(0x283548))
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(h_title),
                                )
                                .child(
                                    div()
                                        .text_size(px(8.5))
                                        .text_color(c(0xfbbf24))
                                        .child(h_cls),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child(h_claim),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .id(("cp-hyp-promote", hi))
                                        .px(px(6.))
                                        .py(px(2.))
                                        .rounded(px(4.))
                                        .bg(c(0x16a34a))
                                        .cursor_pointer()
                                        .text_size(px(9.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xffffff))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                if let Some(h) = this.hypotheses.get_mut(hi) {
                                                    h.status = seis_interp::FindingStatus::Accepted;
                                                    let mut st =
                                                        seis_interp::GeologicalStructure::from_hypothesis(h);
                                                    let next_id = this
                                                        .structures
                                                        .iter()
                                                        .map(|s| s.id)
                                                        .max()
                                                        .unwrap_or(0)
                                                        + 1;
                                                    st.id = next_id;
                                                    st.status =
                                                        seis_interp::StructureStatus::Confirmed;
                                                    let sid = st.id;
                                                    this.structures.push(st);
                                                    this.has_unsaved_changes = true;
                                                    this.spotlight_structure(sid, false, true);
                                                }
                                                cx.notify();
                                            }),
                                        )
                                        .child("Promote to Structure"),
                                )
                                .child(
                                    div()
                                        .id(("cp-hyp-focus", hi))
                                        .px(px(6.))
                                        .py(px(2.))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|s| s.bg(c(BG_HOVER)))
                                        .cursor_pointer()
                                        .text_size(px(9.))
                                        .text_color(c(TEXT_SECONDARY))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                this.focus_grid_point(h_focus);
                                                cx.notify();
                                            }),
                                        )
                                        .child("Focus"),
                                ),
                        ),
                );
            }
        }

        body.into_any_element()
    }

    /// Unified `History` Co-Pilot sub-tab: Workspace Undo/Redo controls + replayable Provenance timeline.
    fn render_history_copilot_tab(&self, cx: &mut Context<Self>) -> AnyElement {
        let can_undo = self.undo_stack.can_undo();
        let can_redo = self.undo_stack.can_redo();
        let last_lbl = self
            .undo_stack
            .last_undo_label()
            .unwrap_or("No reversible edits yet")
            .to_string();

        let undo_bar = div()
            .p(px(8.))
            .rounded(px(7.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(5.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!(
                                "UNIFIED UNDO ({} undo · {} redo)",
                                self.undo_stack.undo_len(),
                                self.undo_stack.redo_len()
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(
                                div()
                                    .id("hist-undo-btn")
                                    .px(px(7.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(if can_undo {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(if can_undo {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_MUTED)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.undo_workspace_action();
                                            cx.notify();
                                        }),
                                    )
                                    .child("↶ Undo"),
                            )
                            .child(
                                div()
                                    .id("hist-redo-btn")
                                    .px(px(7.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(if can_redo {
                                        c(BG_ACTIVE_TINT)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(if can_redo {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_MUTED)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.redo_workspace_action();
                                            cx.notify();
                                        }),
                                    )
                                    .child("↷ Redo"),
                            ),
                    ),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("Latest checkpoint: {last_lbl}")),
            );

        let mut list = div()
            .id("copilot-history-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p(px(10.))
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(undo_bar)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(2.))
                    .child(
                        div()
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child(format!(
                                "AGENT PROVENANCE ({} ops)",
                                self.agent_provenance.len()
                            )),
                    )
                    .child(
                        div()
                            .id("hist-clear-prov")
                            .px(px(5.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_provenance.clear();
                                    cx.notify();
                                }),
                            )
                            .child("Clear Log"),
                    ),
            );

        if self.agent_provenance.is_empty() {
            list = list.child(
                div()
                    .p(px(10.))
                    .rounded(px(6.))
                    .bg(c(BG_CARD))
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child("No agent operations recorded yet."),
            );
        } else {
            for (pi, entry) in self.agent_provenance.iter().rev().take(60).enumerate() {
                list = list.child(
                    div()
                        .id(("hist-prov-row", pi))
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(ACCENT_HORIZON))
                                        .child(format!("#{} {}", entry.seq, entry.command_name)),
                                )
                                .child(
                                    div()
                                        .text_size(px(8.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(format!(
                                            "{} · {:.0} ms",
                                            entry.actor, entry.elapsed_ms
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child(entry.summary.clone()),
                        ),
                );
            }
        }

        list.into_any_element()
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

    /// Render the interactive Slash Command autocomplete bar above the composer, merging
    /// SeisTect's built-in 1-click geoscience slash commands with any ACP harness commands.
    fn render_slash_commands_bar(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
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

        let mut all_cmds = builtin_geoscience_slash_commands();
        for acp_cmd in &self.agent_chat.available_commands {
            let acp_clean = acp_cmd.name.trim_start_matches('/');
            if !all_cmds
                .iter()
                .any(|b| b.name.eq_ignore_ascii_case(acp_clean))
            {
                all_cmds.push(acp_cmd.clone());
            }
        }

        let matches: Vec<SlashCommandInfo> = all_cmds
            .into_iter()
            .filter(|c| {
                query.is_empty()
                    || c.name.to_ascii_lowercase().contains(&query)
                    || c.description.to_ascii_lowercase().contains(&query)
            })
            .take(8)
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
            let label_cmd = if let Some(ref hint) = cmd_info.input_hint {
                format!("/{name_clean} {hint}")
            } else {
                format!("/{name_clean}")
            };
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
                            .flex_shrink_0()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(ACCENT_ZSLICE))
                            .child(label_cmd),
                    )
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .text_size(px(9.0))
                            .text_color(c(TEXT_MUTED))
                            .child(desc),
                    ),
            );
        }

        Some(box_el.into_any_element())
    }

    fn render_chat_empty_state(&self, cx: &mut Context<Self>) -> AnyElement {
        use crate::state::AutoInterpretPreset;

        let api_ready = self.agent_backend_is_ready();

        let n_vols = self.volumes.len();
        let n_wells = self.wells.len();
        let n_hor = self.horizons.len();
        let n_flt = self.faults.len();
        let data_badge = if self.has_loaded_volume {
            format!(
                "Workspace ready · {n_vols} vol · {n_wells} well(s) · {n_hor} hor · {n_flt} fault(s)"
            )
        } else {
            "Load or import a 3D seismic volume to activate autonomous AI missions".to_string()
        };

        let target_btn = |id: &'static str,
                          sym: &'static str,
                          title: &'static str,
                          sub: &'static str,
                          accent: u32,
                          preset: AutoInterpretPreset| {
            div()
                .id(id)
                .flex_1()
                .p(px(7.))
                .rounded(px(6.))
                .bg(c(0x0f1522))
                .hover(|s| s.bg(c(BG_HOVER)))
                .border_1()
                .border_color(rgba((accent << 8) | 0x4d))
                .cursor_pointer()
                .flex()
                .flex_col()
                .gap(px(2.))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        this.launch_agent_interpret_mission(preset, window, cx);
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(accent))
                        .child(sym)
                        .child(title),
                )
                .child(
                    div()
                        .text_size(px(8.5))
                        .text_color(c(TEXT_MUTED))
                        .child(sub),
                )
        };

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
                    .child("SeisTect Agent-First Geoscience Copilot"),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!(
                        "{data_badge}\nBackend: {}",
                        match self.agent_chat.config.active_backend {
                            BackendKind::NativeRust =>
                                format!("Native Rust ({})", self.agent_chat.config.model),
                            BackendKind::AcpHarness =>
                                format!("ACP ({})", self.agent_chat.config.acp_preset.label()),
                        },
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
                    .text_size(px(9.5))
                    .text_color(c(0xfbbf24))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.settings_open = true;
                            this.refresh_acp_probe_cache();
                            cx.notify();
                        }),
                    )
                    .child("Configure AI Backend (API key, Ollama, or OpenCode/Pi/Claude ACP) in Settings — or use the offline fallback below."),
            );
        }

        box_el = box_el
            .child(
                div()
                    .text_size(px(8.5))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(c(0xc4b5fd))
                    .child("1-CLICK AUTONOMOUS AI MISSIONS (VISUAL RECON → ADAPTIVE PLAN → VERIFY)"),
            )
            .child(
                div()
                    .id("chat-mission-whole-vol")
                    .p(px(8.))
                    .rounded(px(7.))
                    .bg(c(0x1f163b))
                    .hover(|s| s.bg(c(0x2d1f57)))
                    .border_1()
                    .border_color(c(0x8b5cf6))
                    .cursor_pointer()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            this.launch_agent_interpret_mission(
                                AutoInterpretPreset::WholeVolumeAll,
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(0xe9d5ff))
                            .child("✦ 1-Click AI Whole-Volume Interpretation"),
                    )
                    .child(
                        div()
                            .text_size(px(8.8))
                            .text_color(c(0xc4b5fd))
                            .child("Agent visually inspects seismic & wells, selects tailored attributes, interprets surfaces/faults/channels/traps, critiques visually & builds Story + 2D Map"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(target_btn(
                        "chat-mission-surf",
                        "◫",
                        "AI Surfaces",
                        "Horizons, unconf & well ties",
                        ACCENT_HORIZON,
                        AutoInterpretPreset::SurfacesOnly,
                    ))
                    .child(target_btn(
                        "chat-mission-flt",
                        "⚡",
                        "AI 3D Faults",
                        "Adaptive fault attrs & cutoffs",
                        ACCENT_FAULT,
                        AutoInterpretPreset::FaultsOnly,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(target_btn(
                        "chat-mission-chan",
                        "〰",
                        "AI Channels",
                        "Sweetness, k_neg, RGB & thalweg",
                        0x22d3ee,
                        AutoInterpretPreset::ChannelsOnly,
                    ))
                    .child(target_btn(
                        "chat-mission-attrs",
                        "◈",
                        "AI Attributes",
                        "QC-gated attrs & spectral RGB",
                        ACCENT_BLUE,
                        AutoInterpretPreset::AttributesSuiteOnly,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(target_btn(
                        "chat-mission-traps",
                        "◎",
                        "AI Traps/DHI",
                        "Closures & DHI falsification",
                        0xf59e0b,
                        AutoInterpretPreset::TrapsAndDhiOnly,
                    ))
                    .child(target_btn(
                        "chat-mission-rgt",
                        "▤",
                        "AI RGT/Wheeler",
                        "Flattening & stratal slices",
                        0x34d399,
                        AutoInterpretPreset::RgtWheelerOnly,
                    )),
            )
            .child(
                div()
                    .id("chat-offline-fallback")
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(c(0x0c1320))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(9.))
                    .text_color(c(TEXT_MUTED))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            this.run_deterministic_pipeline_preset(
                                AutoInterpretPreset::WholeVolumeAll,
                                window,
                                cx,
                            );
                            cx.notify();
                        }),
                    )
                    .child("⚙ Offline Deterministic Pipeline (No LLM)")
                    .child("Fast Batch →"),
            )
            .child(
                div()
                    .text_size(px(8.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Tip: Type / for AI commands (/interpret, /channels, /faults, /surfaces, /rgt, /verify, /memory, /fast) or Ctrl+Click any 2D view to pin coordinates."),
            );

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
                show_tool_calls,
                plan,
                tool_calls,
                images,
                error,
                turn_id,
            } => {
                let can_undo_turn = turn_id.is_some_and(|tid| self.undo_stack.has_turn(tid));
                let mut hdr = div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(ACCENT_ZSLICE))
                            .child(backend.to_uppercase()),
                    );
                if let Some(tid) = *turn_id
                    && can_undo_turn
                {
                    hdr = hdr.child(
                        div()
                            .id(("chat-undo-turn", mi))
                            .px(px(6.))
                            .py(px(1.5))
                            .rounded(px(4.))
                            .bg(c(0x2a1f14))
                            .hover(|s| s.bg(c(0xf59e0b)))
                            .border_1()
                            .border_color(c(0xb45309))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0xfbbf24))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if this.undo_agent_turn(tid) {
                                        this.push_toast(
                                            ToastLevel::Info,
                                            format!("Undid agent turn #{tid}"),
                                        );
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("↶ Undo Turn"),
                    );
                }

                let mut card = div()
                    .p(px(9.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(hdr);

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

                if !tool_calls.is_empty() {
                    let n_total = tool_calls.len();
                    let n_ok = tool_calls.iter().filter(|t| t.ok == Some(true)).count();
                    let n_err = tool_calls.iter().filter(|t| t.ok == Some(false)).count();
                    let n_run = tool_calls.iter().filter(|t| t.ok.is_none()).count();
                    let active_title = tool_calls
                        .iter()
                        .rev()
                        .find(|t| t.ok.is_none())
                        .map(|t| pretty_tool_title(&t.name, &t.arguments_preview));

                    let (grp_sym, grp_col, grp_border) = if n_run > 0 {
                        ("◐", ACCENT_BLUE, 0x2563eb_u32)
                    } else if n_err > 0 {
                        ("⚠", 0xf59e0b, 0xb45309_u32)
                    } else {
                        ("✓", 0x34d399, 0x1e4d3b_u32)
                    };

                    let count_noun = if n_total == 1 { "tool call" } else { "tool calls" };
                    let headline = if let Some(ref running_name) = active_title {
                        format!("{n_total} {count_noun} · Running {running_name}…")
                    } else {
                        format!("{n_total} {count_noun}")
                    };
                    let group_open = *show_tool_calls;

                    let mut status_pills = div()
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .flex_shrink_0();
                    if n_ok > 0 {
                        status_pills = status_pills.child(
                            div()
                                .px(px(4.5))
                                .py(px(0.5))
                                .rounded(px(3.))
                                .bg(rgba(0x10b98122))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(0x34d399))
                                .child(format!("{n_ok} ✓")),
                        );
                    }
                    if n_run > 0 {
                        status_pills = status_pills.child(
                            div()
                                .px(px(4.5))
                                .py(px(0.5))
                                .rounded(px(3.))
                                .bg(rgba(0x3b82f626))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(0x93c5fd))
                                .child(format!("{n_run} ◐")),
                        );
                    }
                    if n_err > 0 {
                        status_pills = status_pills.child(
                            div()
                                .px(px(4.5))
                                .py(px(0.5))
                                .rounded(px(3.))
                                .bg(rgba(0xf43f5e26))
                                .text_size(px(8.5))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(0xfca5a5))
                                .child(format!("{n_err} ✕")),
                        );
                    }
                    status_pills = status_pills.child(
                        div()
                            .text_size(px(8.5))
                            .text_color(c(TEXT_MUTED))
                            .child(if group_open { "Hide" } else { "Inspect" }),
                    );

                    let mut group_wrap = div()
                        .rounded(px(6.))
                        .bg(c(0x0b1019))
                        .border_1()
                        .border_color(if group_open {
                            c(BORDER_STRONG)
                        } else {
                            rgba((grp_border << 8) | 0x88)
                        })
                        .flex()
                        .flex_col()
                        .child(
                            div()
                                .id(("chat-tc-group", mi))
                                .px(px(8.))
                                .py(px(5.5))
                                .rounded(px(6.))
                                .hover(|s| s.bg(c(0x131c2b)))
                                .cursor_pointer()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Some(UiChatMessage::Assistant {
                                            show_tool_calls,
                                            ..
                                        }) = this.agent_chat.messages.get_mut(mi)
                                        {
                                            *show_tool_calls = !*show_tool_calls;
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .text_color(c(TEXT_MUTED))
                                                .child(if group_open { "▾" } else { "▸" }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(grp_col))
                                                .child(grp_sym),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                                .text_color(c(TEXT_PRIMARY))
                                                .overflow_hidden()
                                                .child(headline),
                                        ),
                                )
                                .child(status_pills),
                        );

                    if group_open {
                        let mut list_box = div()
                            .px(px(6.))
                            .pb(px(6.))
                            .pt(px(2.))
                            .border_t_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .flex_col()
                            .gap(px(4.));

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
                            let (kind_lbl, kind_col) =
                                tool_kind_badge(tc.kind.as_deref(), &tc.source);
                            let focus_pt = tc.focus_grid;
                            let display_title =
                                pretty_tool_title(&tc.name, &tc.arguments_preview);
                            let display_summary = clean_tool_summary(
                                &tc.name,
                                tc.ok,
                                &tc.summary,
                                &tc.output_pretty,
                            );

                            let mut row = div()
                                .id(("chat-tc", mi * 1000 + ti))
                                .px(px(7.))
                                .py(px(5.))
                                .rounded(px(5.))
                                .bg(c(0x0f1623))
                                .border_1()
                                .border_color(if tc.expanded {
                                    c(BORDER_STRONG)
                                } else {
                                    c(BORDER_SUBTLE)
                                })
                                .hover(|s| s.bg(c(0x141e2f)))
                                .cursor_pointer()
                                .flex()
                                .flex_col()
                                .gap(px(4.))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        if let Some(UiChatMessage::Assistant {
                                            tool_calls, ..
                                        }) = this.agent_chat.messages.get_mut(mi)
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
                                                .gap(px(5.))
                                                .overflow_hidden()
                                                .child(
                                                    div()
                                                        .text_size(px(9.5))
                                                        .font_weight(gpui::FontWeight::BOLD)
                                                        .text_color(c(badge_col))
                                                        .child(badge_sym),
                                                )
                                                .child(
                                                    div()
                                                        .px(px(4.))
                                                        .py(px(0.5))
                                                        .rounded(px(3.))
                                                        .bg(c(0x162235))
                                                        .text_size(px(7.8))
                                                        .font_weight(gpui::FontWeight::BOLD)
                                                        .text_color(c(kind_col))
                                                        .child(kind_lbl),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.))
                                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                                        .text_color(c(TEXT_PRIMARY))
                                                        .overflow_hidden()
                                                        .child(display_title),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(4.))
                                                .flex_shrink_0()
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
                                                        .child(if tc.expanded { "▾" } else { "▸" }),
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

                            if !display_summary.is_empty() {
                                row = row.child(
                                    div()
                                        .pl(px(14.))
                                        .text_size(px(9.2))
                                        .text_color(if tc.ok == Some(false) {
                                            c(0xfca5a5)
                                        } else {
                                            c(TEXT_SECONDARY)
                                        })
                                        .child(display_summary),
                                );
                            }

                            for diff in &tc.diffs {
                                row = row.child(render_diff_block(diff));
                            }

                            if let Some(ref term) = tc.terminal {
                                row = row.child(render_terminal_block(term));
                            }

                            if tc.expanded {
                                let mut details = div()
                                    .mt(px(2.))
                                    .pt(px(5.))
                                    .border_t_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.))
                                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                        cx.stop_propagation();
                                    });

                                if let Some(params_el) =
                                    render_tool_params_chips(&tc.arguments_preview)
                                {
                                    details = details.child(params_el);
                                }

                                if let Some(result_el) =
                                    render_structured_tool_output(&tc.output_pretty)
                                {
                                    details = details.child(result_el);
                                }

                                // Subtle footer: Raw JSON toggle + Copy Output + raw tool id
                                let raw_payload = if tc.output_pretty.trim().is_empty() {
                                    tc.arguments_preview.clone()
                                } else {
                                    format!(
                                        "// Tool: {}\n// Args: {}\n{}",
                                        tc.name, tc.arguments_preview, tc.output_pretty
                                    )
                                };
                                let raw_for_copy = raw_payload.clone();
                                let show_raw = tc.show_raw_json;
                                details = details.child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(6.))
                                        .pt(px(2.))
                                        .child(
                                            div()
                                                .text_size(px(8.0))
                                                .text_color(c(TEXT_MUTED))
                                                .child(format!("{} · {}", tc.name, tc.source)),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(4.))
                                                .child(
                                                    div()
                                                        .id(("chat-tc-raw", mi * 1000 + ti))
                                                        .px(px(5.))
                                                        .py(px(1.5))
                                                        .rounded(px(3.))
                                                        .bg(c(BG_CONTROL))
                                                        .hover(|s| s.bg(c(BG_HOVER)))
                                                        .cursor_pointer()
                                                        .text_size(px(8.2))
                                                        .text_color(c(TEXT_SECONDARY))
                                                        .on_mouse_down(
                                                            MouseButton::Left,
                                                            cx.listener(move |this, _, _, cx| {
                                                                cx.stop_propagation();
                                                                if let Some(
                                                                    UiChatMessage::Assistant {
                                                                        tool_calls,
                                                                        ..
                                                                    },
                                                                ) = this
                                                                    .agent_chat
                                                                    .messages
                                                                    .get_mut(mi)
                                                                    && let Some(item) =
                                                                        tool_calls.get_mut(ti)
                                                                {
                                                                    item.show_raw_json =
                                                                        !item.show_raw_json;
                                                                }
                                                                cx.notify();
                                                            }),
                                                        )
                                                        .child(if show_raw {
                                                            "▾ Raw JSON"
                                                        } else {
                                                            "▸ Raw JSON"
                                                        }),
                                                )
                                                .child(
                                                    div()
                                                        .id(("chat-tc-copy", mi * 1000 + ti))
                                                        .px(px(5.))
                                                        .py(px(1.5))
                                                        .rounded(px(3.))
                                                        .bg(c(BG_CONTROL))
                                                        .hover(|s| s.bg(c(BG_HOVER)))
                                                        .cursor_pointer()
                                                        .text_size(px(8.2))
                                                        .text_color(c(TEXT_SECONDARY))
                                                        .on_mouse_down(
                                                            MouseButton::Left,
                                                            cx.listener(move |this, _, _, cx| {
                                                                cx.stop_propagation();
                                                                cx.write_to_clipboard(
                                                                    ClipboardItem::new_string(
                                                                        raw_for_copy.clone(),
                                                                    ),
                                                                );
                                                                this.push_toast(
                                                                    ToastLevel::Info,
                                                                    "Copied tool call payload",
                                                                );
                                                                cx.notify();
                                                            }),
                                                        )
                                                        .child("Copy"),
                                                ),
                                        ),
                                );

                                if show_raw {
                                    details = details.child(
                                        div()
                                            .p(px(6.))
                                            .rounded(px(4.))
                                            .bg(c(0x080c14))
                                            .border_1()
                                            .border_color(c(BORDER_SUBTLE))
                                            .text_size(px(8.5))
                                            .text_color(c(TEXT_MUTED))
                                            .child(truncate_ui_str(&raw_payload, 3500)),
                                    );
                                }

                                row = row.child(details);
                            }
                            list_box = list_box.child(row);
                        }
                        group_wrap = group_wrap.child(list_box);
                    }
                    card = card.child(group_wrap);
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

                // Interactive inline Structure Spotlight Pills (cached per message signature so
                // redraws/hovers never re-lowercase message text + 20 tool outputs every frame!)
                if !self.structures.is_empty() {
                    let mut msig = 0xcbf29ce484222325u64;
                    let mix = |h: &mut u64, v: u64| {
                        *h ^= v;
                        *h = h.wrapping_mul(0x100000001b3);
                    };
                    mix(&mut msig, self.agent_chat.session_gen);
                    mix(&mut msig, text.len() as u64);
                    mix(&mut msig, tool_calls.len() as u64);
                    for tc in tool_calls {
                        mix(&mut msig, tc.summary.len() as u64);
                        mix(&mut msig, tc.output_pretty.len() as u64);
                    }
                    mix(&mut msig, self.structures.len() as u64);
                    for st in &self.structures {
                        mix(&mut msig, st.id as u64);
                        mix(&mut msig, st.name.len() as u64);
                    }

                    let matched_ids: Vec<usize> = {
                        let mut cache = self.agent_chat.mentions_cache.borrow_mut();
                        if let Some((prev_sig, ids)) = cache.get(&mi)
                            && *prev_sig == msig
                        {
                            ids.clone()
                        } else {
                            let mut haystack = text.to_ascii_lowercase();
                            for tc in tool_calls {
                                haystack.push(' ');
                                haystack.push_str(&tc.summary.to_ascii_lowercase());
                                haystack.push(' ');
                                haystack.push_str(&tc.output_pretty.to_ascii_lowercase());
                            }
                            let ids: Vec<usize> = self
                                .structures
                                .iter()
                                .filter(|st| {
                                    let n = st.name.trim().to_ascii_lowercase();
                                    n.len() >= 3 && haystack.contains(&n)
                                })
                                .take(6)
                                .map(|st| st.id)
                                .collect();
                            cache.insert(mi, (msig, ids.clone()));
                            ids
                        }
                    };

                    let mentioned: Vec<(usize, String, String, u32, bool)> = matched_ids
                        .iter()
                        .filter_map(|&sid| self.structures.iter().find(|s| s.id == sid))
                        .map(|st| {
                            (
                                st.id,
                                st.name.clone(),
                                seis_interp::canonical_kind_label(&st.kind),
                                st.color_hex(),
                                self.highlight.is_structure_highlighted(st),
                            )
                        })
                        .collect();

                    if !mentioned.is_empty() {
                        let mut pill_row = div().flex().flex_wrap().gap(px(4.)).pt(px(2.));
                        for (pi, (sid, sname, skind, scol, is_spot)) in
                            mentioned.into_iter().enumerate()
                        {
                            pill_row = pill_row.child(
                                div()
                                    .id(("chat-st-pill", mi * 100 + pi))
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(999.))
                                    .bg(if is_spot {
                                        c(scol)
                                    } else {
                                        rgba((scol << 8) | 0x22)
                                    })
                                    .border_1()
                                    .border_color(c(scol))
                                    .hover(|s| s.bg(c(scol)))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.))
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(if is_spot {
                                        rgb(0x0b0e14)
                                    } else {
                                        c(TEXT_PRIMARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, ev: &gpui::MouseDownEvent, _, cx| {
                                            let multi = ev.modifiers.shift || ev.modifiers.control;
                                            this.spotlight_structure(sid, multi, true);
                                            cx.notify();
                                        }),
                                    )
                                    .child(format!("★ {sname} · {skind}")),
                            );
                        }
                        card = card.child(pill_row);
                    }
                }

                // Clickable Spatial Evidence & Workflow Action Chips (Fly-to hotspot, Switch Branch, Toggle ΔZ Diff)
                {
                    let mut focus_chips: Vec<[usize; 3]> = Vec::new();
                    for tc in tool_calls {
                        if let Some(pt) = tc.focus_grid
                            && !focus_chips.contains(&pt)
                            && focus_chips.len() < 4
                        {
                            focus_chips.push(pt);
                        }
                    }
                    let has_diff = self.horizons.iter().any(|h| h.prev_z_grid.is_some());
                    let text_lc = text.to_ascii_lowercase();
                    let branch_chips: Vec<String> = self
                        .scenarios
                        .branches
                        .iter()
                        .filter(|b| {
                            !b.name.eq_ignore_ascii_case(&self.scenarios.active_branch)
                                && text_lc.contains(&b.name.to_ascii_lowercase())
                        })
                        .take(3)
                        .map(|b| b.name.clone())
                        .collect();
                    let show_diff_chip = has_diff
                        && (text_lc.contains("diff")
                            || text_lc.contains("retrack")
                            || text_lc.contains("smooth")
                            || text_lc.contains("Δz"));

                    if !focus_chips.is_empty() || !branch_chips.is_empty() || show_diff_chip {
                        let survey_ref = self.volume.survey();
                        let mut ev_row = div().flex().flex_wrap().gap(px(4.)).pt(px(2.));
                        for (ci, pt) in focus_chips.into_iter().enumerate() {
                            let il_v = survey_ref.inline.value_at(pt[0].min(survey_ref.n_il().saturating_sub(1)));
                            let xl_v = survey_ref.crossline.value_at(pt[1].min(survey_ref.n_xl().saturating_sub(1)));
                            let z_v = survey_ref.z.value_at(pt[2].min(survey_ref.n_z().saturating_sub(1)));
                            let z_u = survey_ref.z_domain.unit_label();
                            ev_row = ev_row.child(
                                div()
                                    .id(("chat-ev-fly", mi * 100 + ci))
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(5.))
                                    .bg(rgba(0x38bdf822))
                                    .border_1()
                                    .border_color(rgba(0x38bdf888))
                                    .hover(|s| s.bg(rgba(0x38bdf844)))
                                    .cursor_pointer()
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0x7dd3fc))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            let sv = this.volume.survey().clone();
                                            this.focus_grid_point(pt);
                                            this.camera.target = seis_interp::grid_to_scene(
                                                &sv,
                                                pt[0] as f32,
                                                pt[1] as f32,
                                                pt[2] as f32,
                                                this.z_exaggeration,
                                            );
                                            this.sync_camera_to_3d_tabs();
                                            this.set_agent_canvas_activity(
                                                "evidence_chip",
                                                format!("Focused IL {il_v} · XL {xl_v} · {z_v:.0} {z_u}"),
                                                Some(pt),
                                                None,
                                                false,
                                            );
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child(format!("⌖ IL {il_v} · XL {xl_v} · {z_v:.0} {z_u}")),
                            );
                        }
                        for (bi, bname) in branch_chips.into_iter().enumerate() {
                            let bn_click = bname.clone();
                            ev_row = ev_row.child(
                                div()
                                    .id(("chat-ev-branch", mi * 100 + bi))
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(5.))
                                    .bg(rgba(0x7c3aed28))
                                    .border_1()
                                    .border_color(rgba(0xa78bfa88))
                                    .hover(|s| s.bg(rgba(0x7c3aed55)))
                                    .cursor_pointer()
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0xd8b4fe))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            let live = this.snapshot_workspace();
                                            if let Ok(restored) =
                                                this.scenarios.switch_branch(&bn_click, &live)
                                            {
                                                this.push_undo_checkpoint(
                                                    format!("Switch branch -> {bn_click}"),
                                                    None,
                                                );
                                                this.restore_workspace_snapshot(restored);
                                                this.push_toast(
                                                    ToastLevel::Info,
                                                    format!("Switched to branch '{bn_click}'"),
                                                );
                                            }
                                            cx.notify();
                                        }),
                                    )
                                    .child(format!("⎇ Switch: {bname}")),
                            );
                        }
                        if show_diff_chip {
                            let diff_on = self.show_horizon_diff_3d;
                            ev_row = ev_row.child(
                                div()
                                    .id(("chat-ev-diff", mi))
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(5.))
                                    .bg(if diff_on { rgba(0x0ea5e955) } else { rgba(0x0ea5e922) })
                                    .border_1()
                                    .border_color(rgba(0x38bdf888))
                                    .hover(|s| s.bg(rgba(0x0ea5e944)))
                                    .cursor_pointer()
                                    .text_size(px(9.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(0xbae6fd))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.show_horizon_diff_3d = !this.show_horizon_diff_3d;
                                            this.dirty_interp = true;
                                            this.mark_frame_dirty();
                                            cx.notify();
                                        }),
                                    )
                                    .child(if diff_on { "ΔZ Diff: ON" } else { "ΔZ Inspect Diff" }),
                            );
                        }
                        card = card.child(ev_row);
                    }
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
                                        "All Tools"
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
        controls = controls
            .child(
                div()
                    .id("chat-missions-toggle")
                    .px(px(5.5))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if self.agent_chat.missions_strip_open {
                        c(0x3b1f6b)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if self.agent_chat.missions_strip_open {
                        c(0xa78bfa)
                    } else {
                        rgba(0x00000000)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(9.))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if self.agent_chat.missions_strip_open {
                        c(0xe9d5ff)
                    } else {
                        c(0xc4b5fd)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.missions_strip_open =
                                !this.agent_chat.missions_strip_open;
                            cx.notify();
                        }),
                    )
                    .child("✦ Missions"),
            )
            .child(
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
        controls = controls
            .child(
                div()
                    .id("chat-mention-toggle")
                    .px(px(5.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if self.agent_chat.mention_menu_open {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(if self.agent_chat.mention_menu_open {
                        rgb(0xffffff)
                    } else {
                        c(0xa78bfa)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.mention_menu_open = !this.agent_chat.mention_menu_open;
                            cx.notify();
                        }),
                    )
                    .child("@"),
            )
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
                    .id("chat-autovision-toggle")
                    .px(px(5.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(if self.agent_chat.auto_vision {
                        c(0x0f3b2e)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if self.agent_chat.auto_vision {
                        c(0x34d399)
                    } else {
                        rgba(0x00000000)
                    })
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .text_size(px(8.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(if self.agent_chat.auto_vision {
                        c(0x34d399)
                    } else {
                        c(TEXT_MUTED)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.agent_chat.auto_vision = !this.agent_chat.auto_vision;
                            cx.notify();
                        }),
                    )
                    .child(if self.agent_chat.auto_vision {
                        "👁 Auto"
                    } else {
                        "👁"
                    }),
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

        // Compact `@` Object Quick-Mention Strip (click to insert object/viewport reference into prompt)
        if self.agent_chat.mention_menu_open {
            let mut mrow = div()
                .p(px(5.))
                .rounded(px(6.))
                .bg(c(0x0d121b))
                .border_1()
                .border_color(c(BORDER_STRONG))
                .flex()
                .flex_wrap()
                .gap(px(4.));
            let mut mentions: Vec<(String, String, u32)> = vec![(
                "@viewport".into(),
                "@viewport".into(),
                ACCENT_ZSLICE,
            )];
            let vol_name = self.volumes.active().meta.name.clone();
            mentions.push((
                format!("@vol:{vol_name}"),
                format!("@volume:\"{vol_name}\""),
                ACCENT_BLUE,
            ));
            for st in self.structures.iter().take(5) {
                mentions.push((
                    format!("★ {}", st.name),
                    format!("@structure:\"{}\" ({})", st.name, st.kind),
                    st.color_hex(),
                ));
            }
            for h in self.horizons.iter().take(3) {
                mentions.push((
                    format!("Hor: {}", h.name),
                    format!("@horizon:\"{}\"", h.name),
                    ACCENT_HORIZON,
                ));
            }
            for p in self.polygons.iter().filter(|p| p.vertices.len() >= 3).take(3) {
                mentions.push((
                    format!("Poly: {}", p.name),
                    format!("@polygon:\"{}\"", p.name),
                    0x38bdf8,
                ));
            }
            for (mi, (lbl, insert_val, accent)) in mentions.into_iter().enumerate() {
                let is_vp = insert_val == "@viewport";
                mrow = mrow.child(
                    div()
                        .id(("chat-mention-chip", mi))
                        .px(px(6.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(rgba((accent << 8) | 0x66))
                        .cursor_pointer()
                        .text_size(px(8.5))
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.agent_chat.mention_menu_open = false;
                                if is_vp {
                                    this.attach_live_viewport_to_chat();
                                    this.insert_text_into_chat_composer("@viewport ", window, cx);
                                } else {
                                    this.insert_text_into_chat_composer(
                                        &format!("{insert_val} "),
                                        window,
                                        cx,
                                    );
                                }
                            }),
                        )
                        .child(lbl),
                );
            }
            composer = composer.child(mrow);
        }

        // Always-available collapsible Agent-First 1-Click AI Missions Strip
        if self.agent_chat.missions_strip_open {
            use crate::state::AutoInterpretPreset;
            let presets: [(&'static str, &'static str, u32, AutoInterpretPreset); 7] = [
                ("cm-all", "✦ AI Whole Vol", 0xa78bfa, AutoInterpretPreset::WholeVolumeAll),
                ("cm-surf", "◫ AI Surfaces", ACCENT_HORIZON, AutoInterpretPreset::SurfacesOnly),
                ("cm-flt", "⚡ AI Faults", ACCENT_FAULT, AutoInterpretPreset::FaultsOnly),
                ("cm-chan", "〰 AI Channels", 0x22d3ee, AutoInterpretPreset::ChannelsOnly),
                ("cm-attr", "◈ AI Attrs", ACCENT_BLUE, AutoInterpretPreset::AttributesSuiteOnly),
                ("cm-trap", "◎ AI Traps/DHI", 0xf59e0b, AutoInterpretPreset::TrapsAndDhiOnly),
                ("cm-rgt", "▤ AI RGT", 0x34d399, AutoInterpretPreset::RgtWheelerOnly),
            ];
            let mut mstrip = div()
                .p(px(5.))
                .rounded(px(6.))
                .bg(c(0x120f24))
                .border_1()
                .border_color(c(0x5b21b6))
                .flex()
                .flex_wrap()
                .gap(px(4.));
            for (id, lbl, accent, preset) in presets {
                mstrip = mstrip.child(
                    div()
                        .id(id)
                        .px(px(6.))
                        .py(px(2.5))
                        .rounded(px(4.))
                        .bg(rgba((accent << 8) | 0x22))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(rgba((accent << 8) | 0x77))
                        .cursor_pointer()
                        .text_size(px(8.8))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.agent_chat.missions_strip_open = false;
                                this.launch_agent_interpret_mission(preset, window, cx);
                                cx.notify();
                            }),
                        )
                        .child(lbl),
                );
            }
            composer = composer.child(mstrip);
        }

        // Dynamic Context-Aware Quick-Action Chips adapting to live canvas state
        if !streaming {
            let mut chip_row = div().flex().flex_wrap().gap(px(4.));
            let first_gridded_hor = self
                .horizons
                .iter()
                .position(|h| h.is_gridded_surface());
            let has_channels = self
                .structures
                .iter()
                .any(|s| s.kind.eq_ignore_ascii_case("Channel"));

            if let Some(poly) = self.polygons.get(self.active_polygon)
                && poly.vertices.len() >= 3
            {
                let p_name = poly.name.clone();
                let p_idx = self.active_polygon;
                let prompt_ext = format!(
                    "Use polygon \"{p_name}\" (index={p_idx}) as ROI mask: run seismic_structure_scan to extract its 3D body, register it as a geological structure, and spotlight it on the canvas."
                );
                let prompt_hor = format!(
                    "Interpret the primary horizon inside polygon \"{p_name}\" (index={p_idx}) using grid interpolation and verify continuity."
                );
                chip_row = chip_row
                    .child(
                        div()
                            .id("chat-ctx-chip-0")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x131b29))
                            .hover(|s| s.bg(c(ACCENT_BLUE)))
                            .border_1()
                            .border_color(c(0x26354d))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0x93c5fd))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.submit_agent_chat_prompt(prompt_ext.clone(), window, cx);
                                }),
                            )
                            .child(format!("✦ Extend '{p_name}'")),
                    )
                    .child(
                        div()
                            .id("chat-ctx-chip-1")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x131b29))
                            .hover(|s| s.bg(c(ACCENT_BLUE)))
                            .border_1()
                            .border_color(c(0x26354d))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0x93c5fd))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.submit_agent_chat_prompt(prompt_hor.clone(), window, cx);
                                }),
                            )
                            .child(format!("✦ Horizon in '{p_name}'")),
                    );
            } else if !self.structures.is_empty() {
                chip_row = chip_row.child(
                    div()
                        .id("chat-ctx-chip-critique")
                        .px(px(6.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(c(0x1b1530))
                        .hover(|s| s.bg(c(0x7c3aed)))
                        .border_1()
                        .border_color(c(0x5b21b6))
                        .cursor_pointer()
                        .text_size(px(8.5))
                        .text_color(c(0xddd6fe))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                this.submit_agent_chat_prompt(
                                    "Run `seistect_verify_framework` and render visual probes (`seistect_render_visual_probe`) across our interpreted structures. Critique faults, horizons, channels, and DHIs, confirm verified ones, and update the 5-chapter GeologicalStory.".into(),
                                    window,
                                    cx,
                                );
                            }),
                        )
                        .child("✦ AI Critique & Story"),
                );
                if let Some(h_idx) = first_gridded_hor {
                    chip_row = chip_row.child(
                        div()
                            .id("chat-ctx-chip-2dmap")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x0f2537))
                            .hover(|s| s.bg(c(0x0284c7)))
                            .border_1()
                            .border_color(c(0x38bdf8))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0xbae6fd))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.add_surface_map_tab(Some(h_idx));
                                    cx.notify();
                                }),
                            )
                            .child("◫ Open 2D Surface Map"),
                    );
                }
                if has_channels {
                    chip_row = chip_row.child(
                        div()
                            .id("chat-ctx-chip-chan-spot")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x0d2b30))
                            .hover(|s| s.bg(c(0x0891b2)))
                            .border_1()
                            .border_color(c(0x22d3ee))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0xa5f3fc))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.spotlight_category(Some("Channel".to_string()));
                                    cx.notify();
                                }),
                            )
                            .child("〰 Spotlight Channels"),
                    );
                } else {
                    chip_row = chip_row.child(
                        div()
                            .id("chat-ctx-chip-run-chan")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x0d2b30))
                            .hover(|s| s.bg(c(0x0891b2)))
                            .border_1()
                            .border_color(c(0x22d3ee))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0xa5f3fc))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    this.launch_agent_interpret_mission(
                                        crate::state::AutoInterpretPreset::ChannelsOnly,
                                        window,
                                        cx,
                                    );
                                    cx.notify();
                                }),
                            )
                            .child("〰 AI 3D Channels"),
                    );
                }
            } else {
                chip_row = chip_row
                    .child(
                        div()
                            .id("chat-ctx-chip-whole")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x1f163b))
                            .hover(|s| s.bg(c(0x7c3aed)))
                            .border_1()
                            .border_color(c(0x8b5cf6))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(0xe9d5ff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    this.launch_agent_interpret_mission(
                                        crate::state::AutoInterpretPreset::WholeVolumeAll,
                                        window,
                                        cx,
                                    );
                                    cx.notify();
                                }),
                            )
                            .child("✦ 1-Click AI Whole Volume"),
                    )
                    .child(
                        div()
                            .id("chat-ctx-chip-chan")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x0d2b30))
                            .hover(|s| s.bg(c(0x0891b2)))
                            .border_1()
                            .border_color(c(0x22d3ee))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0xa5f3fc))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    this.launch_agent_interpret_mission(
                                        crate::state::AutoInterpretPreset::ChannelsOnly,
                                        window,
                                        cx,
                                    );
                                    cx.notify();
                                }),
                            )
                            .child("〰 AI 3D Channels"),
                    )
                    .child(
                        div()
                            .id("chat-ctx-chip-rgb")
                            .px(px(6.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(c(0x131b29))
                            .hover(|s| s.bg(c(ACCENT_BLUE)))
                            .border_1()
                            .border_color(c(0x26354d))
                            .cursor_pointer()
                            .text_size(px(8.5))
                            .text_color(c(0x93c5fd))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, window, cx| {
                                    this.submit_agent_chat_prompt(
                                        "Run spectrum QC on the active seismic volume and configure a balanced GSD RGB blend.".into(),
                                        window,
                                        cx,
                                    );
                                }),
                            )
                            .child("✦ Spectrum QC & RGB"),
                    );
            }
            composer = composer.child(chip_row);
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

fn builtin_geoscience_slash_commands() -> Vec<SlashCommandInfo> {
    vec![
        SlashCommandInfo {
            name: "interpret".into(),
            description: "Agent-first autonomous AI interpretation (all|surfaces|faults|channels|attrs|traps|rgt)".into(),
            input_hint: Some("[all|surfaces|faults|channels|attrs|traps|rgt]".into()),
        },
        SlashCommandInfo {
            name: "channels".into(),
            description: "AI 3D channel & geomorphology mission (spectrum, Sweetness, k_neg, RGB, thalwegs)".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "surfaces".into(),
            description: "AI stratigraphic surfaces, unconformities, well ties & 2D Surface Map".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "faults".into(),
            description: "AI 3D fault framework, adaptive fault attributes & heave cutoffs".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "attributes".into(),
            description: "AI adaptive attribute strategy, QC gating & non-harmonic spectral RGB".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "rgt".into(),
            description: "AI 3D flattening, Multi-Horizon RGT & Wheeler chronostratigraphy".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "verify".into(),
            description: "AI visual probe & Framework Oracle critique across interpreted structures".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "story".into(),
            description: "Author or refine the 5-chapter interactive Geological Story Tour".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "memory".into(),
            description: "List or save a durable project geological memory fact".into(),
            input_hint: Some("<fact>".into()),
        },
        SlashCommandInfo {
            name: "fast".into(),
            description: "Offline deterministic Rust/Mojo pipeline without LLM (all|surfaces|faults|channels|attrs)".into(),
            input_hint: Some("[all|surfaces|faults|channels|attrs]".into()),
        },
        SlashCommandInfo {
            name: "report".into(),
            description: "Export HTML + Markdown Geological Report with screenshots".into(),
            input_hint: None,
        },
        SlashCommandInfo {
            name: "clear".into(),
            description: "Start a fresh Agent Chat conversation".into(),
            input_hint: None,
        },
    ]
}

fn truncate_ui_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

/// Convert raw MCP/ACP tool names (`mcp__seistect__seistect_render_visual_probe`, `seistect_run_operator`)
/// into crisp, human-readable geoscience action labels enriched with key argument context.
fn pretty_tool_title(raw_name: &str, args_json: &str) -> String {
    let trimmed = raw_name.trim();
    // Strip common MCP / SeisTect namespaces
    let stripped = trimmed
        .rsplit("__")
        .next()
        .unwrap_or(trimmed)
        .strip_prefix("seistect_")
        .or_else(|| trimmed.strip_prefix("seistect."))
        .unwrap_or_else(|| trimmed.rsplit("__").next().unwrap_or(trimmed));

    let base = if stripped.contains(' ') {
        stripped.to_string()
    } else {
        stripped
            .split(['_', '-', '.'])
            .filter(|t| !t.is_empty())
            .map(|tok| {
                let lc = tok.to_ascii_lowercase();
                match lc.as_str() {
                    "qc" => "QC".to_string(),
                    "rgt" => "RGT".to_string(),
                    "rgb" => "RGB".to_string(),
                    "gsd" => "GSD".to_string(),
                    "dhi" => "DHI".to_string(),
                    "roi" => "ROI".to_string(),
                    "ui" => "UI".to_string(),
                    "2d" => "2D".to_string(),
                    "3d" => "3D".to_string(),
                    _ => {
                        let mut chars = lc.chars();
                        match chars.next() {
                            Some(first) => {
                                let mut s = first.to_uppercase().to_string();
                                s.push_str(chars.as_str());
                                s
                            }
                            None => String::new(),
                        }
                    }
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    };

    // Enrich with key context from arguments (operator ID, probe slice, window kind, horizon name)
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(args_json) {
        if let Some(op) = map.get("operator_id").and_then(|v| v.as_str()) {
            return format!("{base} · {op}");
        }
        if let Some(kind) = map.get("kind").and_then(|v| v.as_str()) {
            if let Some(idx) = map.get("index").and_then(|v| v.as_u64()) {
                return format!("{base} · {kind} {idx}");
            }
            if let Some(h) = map.get("horizon_name").and_then(|v| v.as_str()) {
                return format!("{base} · {h}");
            }
            return format!("{base} · {kind}");
        }
        if let Some(attr) = map
            .get("attribute")
            .or_else(|| map.get("category"))
            .or_else(|| map.get("action"))
            .and_then(|v| v.as_str())
        {
            return format!("{base} · {attr}");
        }
        if let Some(h) = map.get("horizon_name").and_then(|v| v.as_str()) {
            return format!("{base} · {h}");
        }
    }

    if base.is_empty() {
        "Tool Call".to_string()
    } else {
        base
    }
}

/// Ensure the 1-line summary shown on a tool call card is ALWAYS human-readable, even for older
/// saved ACP transcripts whose `summary` or `output_pretty` contains raw JSON blobs.
fn clean_tool_summary(
    tool_name: &str,
    ok: Option<bool>,
    summary: &str,
    output_pretty: &str,
) -> String {
    let s = summary.trim();
    let looks_like_json = s.starts_with('{') || s.starts_with('[') || s.contains("\":");
    if !s.is_empty() && !looks_like_json {
        return truncate_ui_str(s, 140);
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(output_pretty.trim()) {
        return seis_agent::chat::tools::summarize_tool_result(
            tool_name,
            ok.unwrap_or(true),
            &parsed,
        );
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(s) {
        return seis_agent::chat::tools::summarize_tool_result(
            tool_name,
            ok.unwrap_or(true),
            &parsed,
        );
    }
    truncate_ui_str(s, 120)
}

fn pretty_field_label(key: &str) -> String {
    key.split('_')
        .filter(|t| !t.is_empty())
        .map(|tok| {
            let lc = tok.to_ascii_lowercase();
            match lc.as_str() {
                "hz" => "Hz".to_string(),
                "ms" => "ms".to_string(),
                "px" => "px".to_string(),
                "id" => "ID".to_string(),
                "il" => "IL".to_string(),
                "xl" => "XL".to_string(),
                "z" => "Z".to_string(),
                "rgt" => "RGT".to_string(),
                "rgb" => "RGB".to_string(),
                "gsd" => "GSD".to_string(),
                "dhi" => "DHI".to_string(),
                "snr" => "SNR".to_string(),
                "grv" => "GRV".to_string(),
                "roi" => "ROI".to_string(),
                _ => {
                    let mut chars = lc.chars();
                    match chars.next() {
                        Some(c0) => {
                            let mut out = c0.to_uppercase().to_string();
                            out.push_str(chars.as_str());
                            out
                        }
                        None => String::new(),
                    }
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn format_human_scalar(key: &str, v: &Value) -> Option<(String, u32)> {
    match v {
        Value::Null => None,
        Value::Bool(b) => Some(if *b {
            ("✓ Yes".to_string(), 0x34d399)
        } else {
            ("✕ No".to_string(), 0x94a3b8)
        }),
        Value::Number(n) => {
            let txt = if let Some(i) = n.as_i64() {
                if key.ends_with("_ms") {
                    format!("{i} ms")
                } else if key.ends_with("_hz") {
                    format!("{i} Hz")
                } else {
                    i.to_string()
                }
            } else if let Some(f) = n.as_f64() {
                if key.ends_with("_ms") {
                    if f >= 1000.0 {
                        format!("{:.2} s", f / 1000.0)
                    } else {
                        format!("{f:.0} ms")
                    }
                } else if key.ends_with("_hz") {
                    format!("{f:.1} Hz")
                } else if key.contains("score") && (0.0..=1.0).contains(&f) {
                    format!("{:.0}%", f * 100.0)
                } else if (f - f.round()).abs() < 1e-4 {
                    format!("{:.0}", f)
                } else {
                    format!("{f:.2}")
                }
            } else {
                n.to_string()
            };
            Some((txt, 0x7dd3fc))
        }
        Value::String(s) => {
            let clean = s.trim();
            if clean.is_empty() {
                return None;
            }
            let display = if key.contains("path") && clean.contains('/') {
                std::path::Path::new(clean)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| clean.to_string())
            } else {
                clean.to_string()
            };
            Some((truncate_ui_str(&display, 80), TEXT_PRIMARY))
        }
        _ => None,
    }
}

/// Render parsed JSON tool arguments as clean `Key: Value` chips (no raw `{}` braces).
fn render_tool_params_chips(args_json: &str) -> Option<AnyElement> {
    let parsed = serde_json::from_str::<Value>(args_json.trim()).ok()?;
    let map = parsed.as_object()?;
    if map.is_empty() {
        return None;
    }

    let mut chips = div().flex().flex_wrap().gap(px(4.));
    let mut added = 0usize;
    for (k, v) in map {
        let val_str = if let Some((s, _)) = format_human_scalar(k, v) {
            s
        } else if let Some(arr) = v.as_array() {
            let short: Vec<String> = arr
                .iter()
                .take(4)
                .filter_map(|x| format_human_scalar("", x).map(|(s, _)| s))
                .collect();
            if short.len() == arr.len() && !short.is_empty() {
                format!("[{}]", short.join(", "))
            } else {
                format!("{} items", arr.len())
            }
        } else if let Some(obj) = v.as_object() {
            format!("{} fields", obj.len())
        } else {
            continue;
        };
        chips = chips.child(
            div()
                .px(px(5.5))
                .py(px(1.5))
                .rounded(px(4.))
                .bg(c(0x131d2e))
                .border_1()
                .border_color(c(0x233550))
                .flex()
                .items_center()
                .gap(px(3.))
                .text_size(px(8.5))
                .child(
                    div()
                        .text_color(c(TEXT_MUTED))
                        .child(format!("{}:", pretty_field_label(k))),
                )
                .child(
                    div()
                        .font_weight(gpui::FontWeight::MEDIUM)
                        .text_color(c(0x93c5fd))
                        .child(truncate_ui_str(&val_str, 48)),
                ),
        );
        added += 1;
        if added >= 12 {
            break;
        }
    }
    if added == 0 {
        return None;
    }

    Some(
        div()
            .flex()
            .flex_col()
            .gap(px(3.))
            .child(
                div()
                    .text_size(px(7.8))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(c(TEXT_MUTED))
                    .child("PARAMETERS"),
            )
            .child(chips)
            .into_any_element(),
    )
}

/// Summarize a JSON object inside an array (e.g., a volume, horizon, fault, structure, or well tie)
/// as a single clean readable row.
fn format_nested_object_row(obj: &serde_json::Map<String, Value>) -> Option<String> {
    let title = obj
        .get("name")
        .or_else(|| obj.get("title"))
        .or_else(|| obj.get("well"))
        .or_else(|| obj.get("id"))
        .or_else(|| obj.get("operator_id"))
        .and_then(|v| match v {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(format!("#{n}")),
            _ => None,
        });
    let mut extras = Vec::new();
    for k in [
        "kind",
        "role",
        "category",
        "status",
        "marker",
        "horizon",
        "fact",
        "summary",
        "coverage_pct",
        "fault_style",
        "mistie_phys",
        "voxel_count",
        "sticks",
    ] {
        if let Some(v) = obj.get(k)
            && let Some((s, _)) = format_human_scalar(k, v)
        {
            extras.push(truncate_ui_str(&s, 44));
            if extras.len() >= 3 {
                break;
            }
        }
    }
    match (title, extras.is_empty()) {
        (Some(t), false) => Some(format!("{t} — {}", extras.join(" · "))),
        (Some(t), true) => Some(t),
        (None, false) => Some(extras.join(" · ")),
        (None, true) => None,
    }
}

/// Render parsed JSON tool results as clean structured metrics, readable item lists, and banners
/// instead of dumping a raw JSON wall.
fn render_structured_tool_output(output_pretty: &str) -> Option<AnyElement> {
    let trimmed = output_pretty.trim();
    if trimmed.is_empty() {
        return None;
    }

    let parsed = match serde_json::from_str::<Value>(trimmed) {
        Ok(v) => {
            // Unwrap ACP `{"text": "<json>"}` envelopes automatically
            if let Some(inner_str) = v.get("text").and_then(|t| t.as_str())
                && v.as_object().is_some_and(|m| m.len() == 1)
                && let Ok(inner_val) = serde_json::from_str::<Value>(inner_str.trim())
            {
                inner_val
            } else {
                v
            }
        }
        Err(_) => {
            return Some(
                div()
                    .p(px(6.))
                    .rounded(px(4.))
                    .bg(c(0x0b1019))
                    .text_size(px(9.0))
                    .text_color(c(TEXT_SECONDARY))
                    .child(truncate_ui_str(trimmed, 600))
                    .into_any_element(),
            );
        }
    };

    let Some(map) = parsed.as_object() else {
        if let Some(txt) = parsed.as_str() {
            return Some(
                div()
                    .p(px(6.))
                    .rounded(px(4.))
                    .bg(c(0x0b1019))
                    .text_size(px(9.0))
                    .text_color(c(TEXT_SECONDARY))
                    .child(truncate_ui_str(txt, 600))
                    .into_any_element(),
            );
        }
        return None;
    };

    let mut box_el = div().flex().flex_col().gap(px(5.)).child(
        div()
            .text_size(px(7.8))
            .font_weight(gpui::FontWeight::BOLD)
            .text_color(c(TEXT_MUTED))
            .child("RESULT"),
    );

    // 1. Error highlight banner if present
    if let Some(err) = map.get("error").and_then(|v| v.as_str()) {
        box_el = box_el.child(
            div()
                .p(px(6.))
                .rounded(px(4.))
                .bg(rgba(0xf43f5e20))
                .border_1()
                .border_color(rgba(0xf43f5e66))
                .text_size(px(9.0))
                .text_color(c(0xfca5a5))
                .child(truncate_ui_str(err, 300)),
        );
    }

    // 2. Scalar metric pills (flatten 1-level nested objects like `survey`, `framework_oracle`, `scope`)
    let mut metrics = div().flex().flex_wrap().gap(px(4.));
    let mut metric_count = 0usize;
    let mut list_sections: Vec<(String, Vec<String>, usize)> = Vec::new();

    for (k, v) in map {
        if matches!(k.as_str(), "error" | "execution_mode" | "note") {
            continue;
        }
        if let Some((val_txt, val_col)) = format_human_scalar(k, v) {
            metrics = metrics.child(
                div()
                    .px(px(6.))
                    .py(px(2.5))
                    .rounded(px(4.))
                    .bg(c(0x0c1320))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .text_size(px(8.8))
                    .child(
                        div()
                            .text_color(c(TEXT_MUTED))
                            .child(pretty_field_label(k)),
                    )
                    .child(
                        div()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(val_col))
                            .child(val_txt),
                    ),
            );
            metric_count += 1;
        } else if let Some(sub) = v.as_object() {
            for (sk, sv) in sub {
                if let Some((val_txt, val_col)) = format_human_scalar(sk, sv) {
                    metrics = metrics.child(
                        div()
                            .px(px(6.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(c(0x0c1320))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .text_size(px(8.8))
                            .child(
                                div()
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!(
                                        "{} · {}",
                                        pretty_field_label(k),
                                        pretty_field_label(sk)
                                    )),
                            )
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(val_col))
                                    .child(val_txt),
                            ),
                    );
                    metric_count += 1;
                    if metric_count >= 16 {
                        break;
                    }
                }
            }
        } else if let Some(arr) = v.as_array()
            && !arr.is_empty()
        {
            let mut rows = Vec::new();
            for item in arr.iter().take(6) {
                if let Some((s, _)) = format_human_scalar(k, item) {
                    rows.push(s);
                } else if let Some(obj) = item.as_object()
                    && let Some(row_s) = format_nested_object_row(obj)
                {
                    rows.push(row_s);
                }
            }
            if !rows.is_empty() {
                list_sections.push((pretty_field_label(k), rows, arr.len()));
            }
        }
    }

    if metric_count > 0 {
        box_el = box_el.child(metrics);
    }

    // 3. Readable list sections (horizons, faults, volumes, structures, warnings, etc.)
    for (sec_label, rows, total_len) in list_sections.into_iter().take(5) {
        let mut sec = div()
            .p(px(5.5))
            .rounded(px(4.))
            .bg(c(0x0b1019))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(
                div()
                    .text_size(px(8.0))
                    .font_weight(gpui::FontWeight::BOLD)
                    .text_color(c(0x93c5fd))
                    .child(format!("{sec_label} ({total_len})")),
            );
        for r in &rows {
            sec = sec.child(
                div()
                    .text_size(px(8.6))
                    .text_color(c(TEXT_SECONDARY))
                    .child(format!("• {r}")),
            );
        }
        if total_len > rows.len() {
            sec = sec.child(
                div()
                    .text_size(px(8.2))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("+{} more", total_len - rows.len())),
            );
        }
        box_el = box_el.child(sec);
    }

    Some(box_el.into_any_element())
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
    let parse_vec3 = |arr: &[Value]| -> Option<[usize; 3]> {
        if arr.len() < 3 {
            return None;
        }
        Some([
            arr[0].as_f64()?.max(0.0).round() as usize,
            arr[1].as_f64()?.max(0.0).round() as usize,
            arr[2].as_f64()?.max(0.0).round() as usize,
        ])
    };

    for key in ["focus_grid", "centroid_grid"] {
        if let Some(arr) = val.get(key).and_then(|v| v.as_array())
            && let Some(pt) = parse_vec3(arr)
        {
            return Some(pt);
        }
    }
    if let (Some(il), Some(xl), Some(z)) = (
        val.get("il_idx").and_then(|v| v.as_u64()),
        val.get("xl_idx").and_then(|v| v.as_u64()),
        val.get("z_idx").and_then(|v| v.as_u64()),
    ) {
        return Some([il as usize, xl as usize, z as usize]);
    }
    if let (Some(il), Some(xl), Some(z)) = (
        val.get("il").and_then(|v| v.as_f64()),
        val.get("xl").and_then(|v| v.as_f64()),
        val.get("z").and_then(|v| v.as_f64()),
    ) {
        return Some([
            il.max(0.0).round() as usize,
            xl.max(0.0).round() as usize,
            z.max(0.0).round() as usize,
        ]);
    }
    if let (Some(il), Some(xl), Some(z)) = (
        val.get("seed_il").and_then(|v| v.as_u64()),
        val.get("seed_xl").and_then(|v| v.as_u64()),
        val.get("seed_z").and_then(|v| v.as_f64()),
    ) {
        return Some([il as usize, xl as usize, z.max(0.0).round() as usize]);
    }
    if let (Some(ir), Some(xr), Some(zr)) = (
        val.get("il_range").and_then(|v| v.as_array()),
        val.get("xl_range").and_then(|v| v.as_array()),
        val.get("z_range").and_then(|v| v.as_array()),
    ) && ir.len() == 2
        && xr.len() == 2
        && zr.len() == 2
    {
        let mid = |a: &Value, b: &Value| -> Option<usize> {
            Some(((a.as_f64()? + b.as_f64()?) * 0.5).max(0.0).round() as usize)
        };
        if let (Some(il), Some(xl), Some(z)) =
            (mid(&ir[0], &ir[1]), mid(&xr[0], &xr[1]), mid(&zr[0], &zr[1]))
        {
            return Some([il, xl, z]);
        }
    }
    if let Some(st) = val.get("structure")
        && let Some(pt) = extract_focus_grid(st)
    {
        return Some(pt);
    }
    for list_key in ["structures", "geobodies", "hypotheses"] {
        if let Some(first) = val
            .get(list_key)
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            && let Some(pt) = extract_focus_grid(first)
        {
            return Some(pt);
        }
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

    #[test]
    fn extract_focus_grid_recognizes_structure_centroid_and_roi_ranges() {
        assert_eq!(
            extract_focus_grid(&serde_json::json!({ "centroid_grid": [12.4, 24.6, 39.8] })),
            Some([12, 25, 40])
        );
        assert_eq!(
            extract_focus_grid(&serde_json::json!({ "il": 10, "xl": 20, "z": 30 })),
            Some([10, 20, 30])
        );
        assert_eq!(
            extract_focus_grid(&serde_json::json!({
                "il_range": [10, 20],
                "xl_range": [30, 50],
                "z_range": [100, 120]
            })),
            Some([15, 40, 110])
        );
        assert_eq!(
            extract_focus_grid(&serde_json::json!({
                "structures": [{ "name": "Salt Diapir", "focus_grid": [44, 55, 66] }]
            })),
            Some([44, 55, 66])
        );
    }

    #[test]
    fn pretty_tool_title_and_summary_humanize_acp_mcp_names_and_json() {
        assert_eq!(
            pretty_tool_title(
                "mcp__seistect__seistect_render_visual_probe",
                r#"{"kind":"inline","index":120}"#
            ),
            "Render Visual Probe · inline 120"
        );
        assert_eq!(
            pretty_tool_title(
                "seistect_run_operator",
                r#"{"operator_id":"seis.attrib.gsd_rgb_cubes"}"#
            ),
            "Run Operator · seis.attrib.gsd_rgb_cubes"
        );
        let raw_ws = r#"{"survey":{"name":"F3_Demo"},"volumes":[{"name":"Raw"}],"horizons":[{"name":"Top"},{"name":"Base"}],"faults":[],"wells":[]}"#;
        let summary = clean_tool_summary("seistect_list_workspace", Some(true), raw_ws, raw_ws);
        assert!(
            summary.contains("F3_Demo") && summary.contains("1 vols") && summary.contains("2 horizons"),
            "expected humanized workspace summary without raw JSON braces, got: {summary}"
        );
        assert!(!summary.contains('{'));
    }
}
