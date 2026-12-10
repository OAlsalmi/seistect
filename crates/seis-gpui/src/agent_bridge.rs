use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement, Styled,
    Window, div, px, rgb, rgba,
};
use seis_agent::{
    AgentCommand, DomainViewMut, LiveBridgeListener, LiveBridgeRequest, LiveBridgeResponse,
    MutationFlags, ProvenanceEntry, default_socket_path, render_section_probe_png, serve_connection,
};
use seis_core::SliceAxis;
use seis_io::{SharedVolume, VolumeId};
use serde_json::json;

use crate::export_hub::render_image_to_rgba;
use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER,
    BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::{Map2DMode, VizWindowKind};

/// Single live IPC call forwarded from the background Unix-socket server thread to GPUI's UI thread.
pub struct IncomingBridgeCall {
    pub req: LiveBridgeRequest,
    pub reply_tx: mpsc::SyncSender<LiveBridgeResponse>,
}

/// Handle to the live desktop IPC listener thread.
pub struct LiveBridgeHandle {
    pub socket_path: PathBuf,
    pub init_error: Option<String>,
}

impl LiveBridgeHandle {
    /// Bind the per-user live IPC socket and spawn a zero-polling acceptor thread that delivers
    /// incoming agent requests directly into GPUI's async foreground receiver.
    pub fn spawn() -> (Self, async_channel::Receiver<IncomingBridgeCall>) {
        let socket_path = default_socket_path();
        let (tx, rx) = async_channel::bounded::<IncomingBridgeCall>(32);

        match LiveBridgeListener::bind(&socket_path) {
            Ok(listener) => {
                let path_clone = socket_path.clone();
                let _ = thread::Builder::new()
                    .name("seistect-ipc-server".into())
                    .spawn(move || {
                        loop {
                            let Ok(stream) = listener.accept() else {
                                break;
                            };
                            let tx_conn = tx.clone();
                            // Handle each client connection on a lightweight worker so multiple agents
                            // never stall the acceptor loop.
                            let _ = thread::Builder::new()
                                .name("seistect-ipc-conn".into())
                                .spawn(move || {
                                    serve_connection(stream, |req| {
                                        let req_id = req.id;
                                        let (reply_tx, reply_rx) =
                                            mpsc::sync_channel::<LiveBridgeResponse>(1);
                                        if tx_conn
                                            .send_blocking(IncomingBridgeCall { req, reply_tx })
                                            .is_err()
                                        {
                                            return LiveBridgeResponse::err(
                                                req_id,
                                                "SeisTect desktop window is shutting down",
                                            );
                                        }
                                        reply_rx.recv().unwrap_or_else(|_| {
                                            LiveBridgeResponse::err(
                                                req_id,
                                                "SeisTect desktop dropped IPC reply channel",
                                            )
                                        })
                                    });
                                });
                        }
                        let _ = path_clone;
                    });

                (
                    Self {
                        socket_path,
                        init_error: None,
                    },
                    rx,
                )
            }
            Err(err) => (
                Self {
                    socket_path,
                    init_error: Some(err.to_string()),
                },
                rx,
            ),
        }
    }

    pub fn is_listening(&self) -> bool {
        self.init_error.is_none()
    }
}

impl SeisWorkstation {
    /// Handle an incoming real-time MCP agent command on the GPUI UI thread,
    /// mutate live state/GPU/tabs atomically, and reply immediately to the agent.
    pub fn handle_live_ipc_call(
        &mut self,
        call: IncomingBridgeCall,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let req_id = call.req.id;
        let actor = call.req.actor.clone();
        let cmd = call.req.command;
        let cmd_name = cmd.name();
        let t0 = Instant::now();

        if self.agent_read_only && cmd.is_mutating() {
            let msg = format!(
                "Desktop workspace is in Read-Only Lock — cannot execute mutating command '{cmd_name}'. Unlock 'MCP Live' in the SeisTect header to allow live mutations."
            );
            let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, msg));
            return;
        }

        let result: Result<(serde_json::Value, MutationFlags), String> = match cmd {
            AgentCommand::FocusGrid {
                il_idx,
                xl_idx,
                z_idx,
            } => {
                self.focus_grid_point([il_idx, xl_idx, z_idx]);
                let s = self.volume.survey().clone();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "focus_grid",
                    format!(
                        "Focused IL {} · XL {} · Z {:.0} {}",
                        s.inline.value_at(self.il_idx),
                        s.crossline.value_at(self.xl_idx),
                        s.z.value_at(self.z_idx),
                        s.z_domain.unit_label()
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "il_idx": self.il_idx,
                        "xl_idx": self.xl_idx,
                        "z_idx": self.z_idx,
                        "inline_num": s.inline.value_at(self.il_idx),
                        "crossline_num": s.crossline.value_at(self.xl_idx),
                        "z_phys": s.z.value_at(self.z_idx),
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SetCamera {
                yaw_deg,
                pitch_deg,
                distance,
                reset,
            } => {
                if reset {
                    self.camera.reset_isometric();
                }
                if let Some(y) = yaw_deg {
                    self.camera.yaw = y.to_radians();
                }
                if let Some(p) = pitch_deg {
                    self.camera.pitch = p.clamp(-85.0, 85.0).to_radians();
                }
                if let Some(d) = distance {
                    self.camera.distance = d.clamp(0.4, 8.0);
                }
                self.dirty_frame = true;
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "set_camera",
                    format!(
                        "3D camera yaw={:.1}° pitch={:.1}° dist={:.2}",
                        self.camera.yaw.to_degrees(),
                        self.camera.pitch.to_degrees(),
                        self.camera.distance
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "yaw_deg": self.camera.yaw.to_degrees(),
                        "pitch_deg": self.camera.pitch.to_degrees(),
                        "distance": self.camera.distance,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::OpenVizWindow {
                kind,
                tile_2up,
                axis,
                map_mode,
            } => {
                let kind_lc = kind.to_ascii_lowercase();
                let target_kind = match kind_lc.as_str() {
                    "3d" | "scene3d" => VizWindowKind::Scene3D,
                    "2d" | "section2d" => VizWindowKind::Section2D,
                    "map" | "map2d" => VizWindowKind::Map2D,
                    "log" | "logs" | "welllogs" => VizWindowKind::WellLogs,
                    "wheeler" => VizWindowKind::Wheeler,
                    "crossplot" | "xplot" => VizWindowKind::Crossplot,
                    other => {
                        let _ = call.reply_tx.send(LiveBridgeResponse::err(
                            req_id,
                            format!("Unknown window kind '{other}'"),
                        ));
                        return;
                    }
                };

                match target_kind {
                    VizWindowKind::Scene3D => self.add_3d_tab(),
                    VizWindowKind::Section2D => {
                        let ax = match axis.as_deref().unwrap_or("inline") {
                            "crossline" | "xl" => SliceAxis::Crossline,
                            _ => SliceAxis::Inline,
                        };
                        self.add_2d_tab(ax);
                        if axis.as_deref() == Some("well_composite")
                            && let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                        {
                            tab.section_well_composite = true;
                            tab.title = "2D Well Section".into();
                            self.well_section_cache_key = None;
                        }
                    }
                    VizWindowKind::Map2D => {
                        self.add_map_tab();
                        if let Some(mm) = map_mode.as_deref()
                            && let Some(tab) = self.viz_tabs.get_mut(self.active_viz_tab)
                        {
                            tab.map_mode = match mm.to_ascii_lowercase().as_str() {
                                "spectral_rgb" | "rgb" | "gsd_rgb" => Map2DMode::SpectralRgb,
                                "probe_rgb" | "horizon_probe_rgb" | "stratal_rgb" => {
                                    Map2DMode::HorizonProbeRgb
                                }
                                "horizon_rms" => Map2DMode::HorizonRms,
                                "horizon_amp" => Map2DMode::HorizonAmplitude,
                                "isopach" => Map2DMode::Isopach,
                                "stratal" | "stratal_rgt" => Map2DMode::StratalRgt,
                                _ => Map2DMode::ZSlice,
                            };
                            self.map_attr_cache_key = None;
                        }
                    }
                    VizWindowKind::WellLogs => self.add_log_tab(),
                    VizWindowKind::Wheeler => self.add_wheeler_tab(),
                    VizWindowKind::Crossplot => self.add_crossplot_tab(),
                }

                if let Some(tile) = tile_2up {
                    self.tile_split_mode = tile && self.viz_tabs.len() >= 2;
                }
                self.dirty_section_2d = true;
                self.dirty_frame = true;

                let title = self
                    .active_viz_window()
                    .map(|t| t.title.clone())
                    .unwrap_or_default();
                let ms = t0.elapsed().as_secs_f32() * 1000.0;
                self.push_agent_provenance(
                    &actor,
                    "open_viz_window",
                    format!(
                        "Opened '{}' (tiled={})",
                        title, self.tile_split_mode
                    ),
                    ms,
                );
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "applied_to_gui": true,
                        "active_tab_title": title,
                        "tab_count": self.viz_tabs.len(),
                        "tile_split_mode": self.tile_split_mode,
                    }),
                    MutationFlags::default(),
                ))
            }

            AgentCommand::SelectVolume { volume_id } => {
                if self.volumes.get(VolumeId(volume_id)).is_none() {
                    Err(format!("VolumeId({volume_id}) not found"))
                } else {
                    self.select_volume(VolumeId(volume_id));
                    let meta = self.volumes.active().meta.clone();
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    self.push_agent_provenance(
                        &actor,
                        "select_volume",
                        format!("Switched live volume -> {}", meta.name),
                        ms,
                    );
                    Ok((
                        json!({
                            "execution_mode": "live_desktop",
                            "active_volume": meta,
                        }),
                        MutationFlags::default(),
                    ))
                }
            }

            AgentCommand::CaptureLiveViewport { output_path } => {
                let out_p = Path::new(&output_path);
                if let Some(parent) = out_p.parent()
                    && !parent.as_os_str().is_empty()
                {
                    let _ = std::fs::create_dir_all(parent);
                }

                // Prefer capturing the exact live framebuffer of the currently focused tab!
                let active_kind = self.active_viz_kind().unwrap_or(VizWindowKind::Scene3D);
                let live_img = match active_kind {
                    VizWindowKind::Scene3D => self.frame_image.clone(),
                    VizWindowKind::Section2D => {
                        let tab = self.active_viz_window();
                        if tab.is_some_and(|t| t.section_well_composite) {
                            self.well_section_image.clone()
                        } else {
                            let ax = tab.map(|t| t.section_axis).unwrap_or(SliceAxis::Inline);
                            self.section_2d_images[ax as usize].clone()
                        }
                    }
                    VizWindowKind::Map2D => {
                        let tab = self.active_viz_window();
                        if tab.is_some_and(|t| t.map_mode != Map2DMode::ZSlice) {
                            self.map_attr_image.clone()
                        } else {
                            self.section_2d_images[SliceAxis::ZSlice as usize].clone()
                        }
                    }
                    VizWindowKind::Wheeler => self.wheeler_image.clone(),
                    _ => self.frame_image.clone(),
                };

                let res: Result<serde_json::Value, String> = if let Some(ri) = live_img
                    && let Some(rgba) = render_image_to_rgba(&ri)
                {
                    let (w, h) = (rgba.width(), rgba.height());
                    rgba.save(out_p).map_err(|e| e.to_string()).map(|()| {
                        json!({
                            "execution_mode": "live_desktop",
                            "live_gui_capture": true,
                            "window_kind": active_kind.badge(),
                            "path": output_path,
                            "width_px": w,
                            "height_px": h,
                        })
                    })
                } else {
                    // Fallback to deterministic active-slice PNG if GPU framebuffer hasn't painted yet
                    let entry = self.volumes.active().clone();
                    render_section_probe_png(
                        entry.store.as_ref(),
                        SliceAxis::Inline,
                        self.il_idx,
                        &self.horizons,
                        &self.wells,
                        entry.meta.role.default_colormap(),
                        entry.meta.role.is_symmetric(),
                        out_p,
                    )
                    .map(|meta| {
                        json!({
                            "execution_mode": "live_desktop",
                            "live_gui_capture": false,
                            "fallback_probe": meta,
                        })
                    })
                };
                match res {
                    Ok(val) => {
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        self.push_agent_provenance(
                            &actor,
                            "capture_live_viewport",
                            format!(
                                "Captured live {} viewport -> {}",
                                active_kind.badge(),
                                output_path
                            ),
                            ms,
                        );
                        Ok((val, MutationFlags::default()))
                    }
                    Err(e) => Err(e),
                }
            }

            AgentCommand::GetLiveUiState => {
                let s = self.volume.survey().clone();
                Ok((
                    json!({
                        "execution_mode": "live_desktop",
                        "gui_attached": true,
                        "read_only_lock": self.agent_read_only,
                        "socket_path": self.agent_socket_path.to_string_lossy(),
                        "agent_ops_count": self.agent_ops_count,
                        "active_volume_id": self.volumes.active_id().0,
                        "active_volume_name": self.volumes.active().meta.name,
                        "il_idx": self.il_idx,
                        "xl_idx": self.xl_idx,
                        "z_idx": self.z_idx,
                        "inline_num": s.inline.value_at(self.il_idx),
                        "crossline_num": s.crossline.value_at(self.xl_idx),
                        "z_phys": s.z.value_at(self.z_idx),
                        "tile_split_mode": self.tile_split_mode,
                        "active_tab_index": self.active_viz_tab,
                        "tabs": self.viz_tabs.iter().enumerate().map(|(i, t)| json!({
                            "index": i,
                            "title": t.title,
                            "kind": t.kind.badge(),
                            "active": i == self.active_viz_tab,
                        })).collect::<Vec<_>>(),
                        "camera": {
                            "yaw_deg": self.camera.yaw.to_degrees(),
                            "pitch_deg": self.camera.pitch.to_degrees(),
                            "distance": self.camera.distance,
                        }
                    }),
                    MutationFlags::default(),
                ))
            }

            // Delegate all core geophysical / oracle / geobody / hypothesis / probe commands to shared DomainViewMut!
            domain_cmd => {
                let mut view = DomainViewMut {
                    volumes: &mut self.volumes,
                    engine: &mut self.engine,
                    horizons: &mut self.horizons,
                    faults: &mut self.faults,
                    point_sets: &mut self.point_sets,
                    wells: &mut self.wells,
                    geobodies: &mut self.geobodies,
                    hypotheses: &mut self.hypotheses,
                    provenance: &mut self.agent_provenance,
                    next_seq: &mut self.agent_next_seq,
                };
                view.execute(&actor, domain_cmd, "live_desktop")
            }
        };

        match result {
            Ok((data, flags)) => {
                self.agent_ops_count += 1;
                self.sync_after_agent_mutation(flags, cmd_name);
                let _ = call.reply_tx.send(LiveBridgeResponse::ok(req_id, data));
            }
            Err(err) => {
                self.status_msg = format!("[Agent error] {cmd_name}: {err}");
                let _ = call.reply_tx.send(LiveBridgeResponse::err(req_id, err));
            }
        }
        cx.notify();
    }

    fn push_agent_provenance(
        &mut self,
        actor: &str,
        cmd_name: &str,
        summary: String,
        elapsed_ms: f32,
    ) {
        let seq = self.agent_next_seq;
        self.agent_next_seq += 1;
        self.agent_provenance.push(ProvenanceEntry {
            seq,
            actor: actor.to_string(),
            command_name: cmd_name.to_string(),
            summary,
            elapsed_ms,
        });
    }

    fn sync_after_agent_mutation(&mut self, flags: MutationFlags, cmd_name: &str) {
        if flags.volumes_changed {
            let entry = self.volumes.active().clone();
            self.volume = Box::new(SharedVolume(entry.store.clone()));
            self.storage_label = entry.meta.storage_label.clone();
            self.engine.invalidate();
            self.dirty_volume_3d = true;
            self.dirty_luts = true;
            self.refresh_all_slices();
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
            self.dirty_frame = true;
        }
        if flags.interp_changed {
            self.normalize_all_window_vis();
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.dirty_frame = true;
        }
        if flags.geobodies_changed {
            self.normalize_all_window_vis();
            self.tree_open_geobodies = true;
            self.dirty_interp = true;
            self.dirty_frame = true;
        }
        if flags.hypotheses_changed {
            self.tree_open_hypotheses = true;
        }
        if let Some(last) = self.agent_provenance.last() {
            self.status_msg = format!("[{}] {} ({:.0} ms)", last.actor, last.summary, last.elapsed_ms);
        } else {
            self.status_msg = format!("[MCP Live] Executed {cmd_name}");
        }
    }

    /// Floating Agent Co-Presence & Provenance Inspector modal toggled from the top `● MCP Live` badge.
    pub fn render_agent_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let listening = self
            .agent_bridge
            .as_ref()
            .is_some_and(|b| b.is_listening());
        let err_msg = self
            .agent_bridge
            .as_ref()
            .and_then(|b| b.init_error.clone());
        let read_only = self.agent_read_only;

        let status_badge = if !listening {
            ("OFFLINE", 0xf43f5e)
        } else if read_only {
            ("READ-ONLY LOCK", 0xf59e0b)
        } else {
            ("LIVE CO-PRESENCE", 0x34d399)
        };

        let mut prov_rows = div().flex().flex_col().gap(px(4.));
        if self.agent_provenance.is_empty() {
            prov_rows = prov_rows.child(
                div()
                    .p(px(10.))
                    .rounded(px(6.))
                    .bg(c(0x0d121b))
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child("No agent commands received yet. Connect any MCP client to `./target/release/seistect-mcp` — it will automatically attach to this live window."),
            );
        } else {
            for entry in self.agent_provenance.iter().rev().take(18) {
                prov_rows = prov_rows.child(
                    div()
                        .px(px(8.))
                        .py(px(5.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(1.))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(6.))
                                        .child(
                                            div()
                                                .text_size(px(9.5))
                                                .font_weight(gpui::FontWeight::BOLD)
                                                .text_color(c(ACCENT_ZSLICE))
                                                .child(format!("#{} · {}", entry.seq, entry.actor)),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .text_color(c(ACCENT_HORIZON))
                                                .child(entry.command_name.clone()),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(entry.summary.clone()),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(format!("{:.0} ms", entry.elapsed_ms)),
                        ),
                );
            }
        }

        div()
            .id("agent-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05080ecc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.agent_modal_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("agent-modal-card")
                    .w(px(620.))
                    .max_h(px(600.))
                    .p(px(16.))
                    .rounded(px(12.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        // Modal Header
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.))
                                    .child(icon(Icon::Bolt, 16.0, status_badge.1))
                                    .child(
                                        div()
                                            .text_size(px(14.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child("Live Agent ↔ Desktop Co-Presence (MCP Bridge)"),
                                    )
                                    .child(
                                        div()
                                            .px(px(6.))
                                            .py(px(1.5))
                                            .rounded(px(4.))
                                            .bg(c(status_badge.1))
                                            .text_size(px(9.))
                                            .font_weight(gpui::FontWeight::BOLD)
                                            .text_color(rgb(0x0b0e14))
                                            .child(status_badge.0),
                                    ),
                            )
                            .child(
                                div()
                                    .id("agent-modal-close")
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
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_modal_open = false;
                                            cx.notify();
                                        }),
                                    )
                                    .child("✕"),
                            ),
                    )
                    .child(
                        // Connection & Policy Card
                        div()
                            .p(px(10.))
                            .rounded(px(8.))
                            .bg(c(BG_HEADER))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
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
                                            .text_size(px(10.5))
                                            .text_color(c(TEXT_SECONDARY))
                                            .child(format!(
                                                "Socket: {}",
                                                self.agent_socket_path.display()
                                            )),
                                    )
                                    .child(
                                        div()
                                            .id("agent-ro-toggle")
                                            .px(px(8.))
                                            .py(px(3.))
                                            .rounded(px(5.))
                                            .bg(if read_only {
                                                c(0xf59e0b)
                                            } else {
                                                c(ACCENT_BLUE)
                                            })
                                            .cursor_pointer()
                                            .text_size(px(10.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(if read_only {
                                                rgb(0x0b0e14)
                                            } else {
                                                rgb(0xffffff)
                                            })
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(|this, _, _, cx| {
                                                    this.agent_read_only = !this.agent_read_only;
                                                    this.status_msg = if this.agent_read_only {
                                                        "MCP Live Bridge locked to Read-Only".into()
                                                    } else {
                                                        "MCP Live Bridge unlocked (Read + Write)".into()
                                                    };
                                                    cx.notify();
                                                }),
                                            )
                                            .child(if read_only {
                                                "Unlock Live Mutations"
                                            } else {
                                                "Lock Read-Only"
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child(if let Some(err) = err_msg {
                                        format!("Bridge bind warning: {err}")
                                    } else {
                                        "MCP Client Command: ./target/release/seistect-mcp (auto-attaches live; pass --headless to isolate)".into()
                                    }),
                            ),
                    )
                    .child(
                        // Provenance Feed Header
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(format!(
                                        "LIVE PROVENANCE & ACTIVITY LOG ({} ops)",
                                        self.agent_ops_count
                                    )),
                            )
                            .child(
                                div()
                                    .id("agent-clear-log")
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.agent_provenance.clear();
                                            cx.notify();
                                        }),
                                    )
                                    .child("Clear Log"),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .overflow_hidden()
                            .child(prov_rows),
                    ),
            )
            .into_any_element()
    }
}
