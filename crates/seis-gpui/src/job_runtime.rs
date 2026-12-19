use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_agent::{LiveBridgeResponse, MutationFlags, ProvenanceEntry};
use seis_io::{DEFAULT_BRICK_DIM, VolumeBacking, VolumeId};
use seis_ops::{
    ExecContext, JobClass, OpError, OperatorId, OutputStorage, PreviewEvent,
};
use seis_runtime::{
    JobEvent, JobId, JobOrigin, JobStatus, OperatorRequest, WorkspaceDelta, WorkspaceReadView,
};

use crate::icons::Icon;
use crate::state::{SeisWorkstation, ToastLevel};
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HOVER,
    BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{card, icon_action_button, sleek_slider, toggle_switch};

impl SeisWorkstation {
    /// Assemble an immutable, worker-safe snapshot of all workspace volumes & interpretation objects.
    pub fn workspace_read_view(&self) -> WorkspaceReadView {
        WorkspaceReadView::from_registry_and_interp(
            &self.volumes,
            self.horizons.clone(),
            self.faults.clone(),
            self.polygons.clone(),
            self.wells.clone(),
            self.geobodies.clone(),
            self.active_horizon,
            self.active_fault,
        )
    }

    /// Submit any registered Tier-1 or Tier-2 operator through the unified multi-lane [`JobManager`].
    pub fn submit_operator_job(
        &mut self,
        mut req: OperatorRequest,
        origin: JobOrigin,
        reply: Option<(u64, mpsc::SyncSender<LiveBridgeResponse>)>,
        label_override: Option<String>,
        cx: &mut Context<Self>,
    ) -> Result<JobId, OpError> {
        let op = self
            .op_catalog
            .resolve_operator(req.operator_id.as_str(), req.backend_policy)?;
        req.operator_id = op.descriptor().id.clone();
        let ws = self.workspace_read_view();
        let storage = OutputStorage::BrickedDir {
            dir: self.project.volumes_dir(),
            brick_dim: DEFAULT_BRICK_DIM,
        };
        let (job_id, _cancel) =
            self.job_manager
                .submit_operator(op, req, ws, storage, origin, label_override)?;
        if let Some(pair) = reply {
            self.pending_agent_replies.insert(job_id, pair);
        }
        cx.notify();
        Ok(job_id)
    }

    /// Submit a closure returning a [`WorkspaceDelta`] onto the unified multi-lane [`JobManager`].
    #[allow(clippy::too_many_arguments)]
    pub fn submit_closure_job<F>(
        &mut self,
        operator_id: impl Into<OperatorId>,
        label: impl Into<String>,
        job_class: JobClass,
        origin: JobOrigin,
        reply: Option<(u64, mpsc::SyncSender<LiveBridgeResponse>)>,
        work: F,
        cx: &mut Context<Self>,
    ) -> JobId
    where
        F: FnOnce(&ExecContext) -> Result<WorkspaceDelta, OpError> + Send + 'static,
    {
        let storage = OutputStorage::BrickedDir {
            dir: self.project.volumes_dir(),
            brick_dim: DEFAULT_BRICK_DIM,
        };
        let (job_id, _cancel) =
            self.job_manager
                .submit_closure(operator_id, label, job_class, origin, storage, work);
        if let Some(pair) = reply {
            self.pending_agent_replies.insert(job_id, pair);
        }
        cx.notify();
        job_id
    }

    /// Reactive foreground handler for every [`JobEvent`] emitted by [`JobManager`].
    pub fn handle_job_event(
        &mut self,
        event: JobEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            JobEvent::StateChanged { .. } | JobEvent::Progress { .. } => {
                cx.notify();
            }
            JobEvent::Preview { event, .. } => {
                match event {
                    PreviewEvent::CanvasRoi { label, roi } => {
                        self.set_agent_canvas_activity("job", label, None, Some(roi), true);
                    }
                    PreviewEvent::StageMessage(msg) => {
                        self.status_msg = msg;
                    }
                    PreviewEvent::IntermediateGrid2D { target_name, grid } => {
                        if let Some(h) = self
                            .horizons
                            .iter_mut()
                            .find(|h| h.name.eq_ignore_ascii_case(&target_name))
                            && h.n_il == grid.n_il
                            && h.n_xl == grid.n_xl
                        {
                            h.z_grid = grid.values;
                            self.dirty_interp = true;
                            self.dirty_section_2d = true;
                            self.mark_frame_dirty();
                        }
                    }
                    PreviewEvent::IntermediateSlice { .. } | PreviewEvent::LogLine { .. } => {}
                }
                cx.notify();
            }
            JobEvent::Finished { id, origin, result } => {
                match result {
                    Ok(delta) => {
                        self.commit_workspace_delta(delta, origin, id);
                    }
                    Err(OpError::Cancelled) => {
                        if matches!(origin, JobOrigin::Agent { .. }) {
                            self.agent_activity = None;
                            self.dirty_interp = true;
                            self.mark_frame_dirty();
                        }
                        self.push_toast(ToastLevel::Warning, "Background job cancelled");
                        if let Some((req_id, reply_tx)) = self.pending_agent_replies.remove(&id) {
                            let _ = reply_tx
                                .send(LiveBridgeResponse::err(req_id, "Cancelled by desktop user"));
                        }
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        if matches!(origin, JobOrigin::Agent { .. }) {
                            self.agent_activity = None;
                            self.dirty_interp = true;
                            self.mark_frame_dirty();
                        }
                        self.push_toast(ToastLevel::Error, format!("Job failed: {msg}"));
                        if let Some((req_id, reply_tx)) = self.pending_agent_replies.remove(&id) {
                            let _ = reply_tx.send(LiveBridgeResponse::err(req_id, msg));
                        }
                    }
                }
                cx.notify();
            }
        }
    }

    /// Single atomic UI-thread commit point for EVERY operator execution:
    /// - Automatic Undo checkpointing (when `SafetyTier::InterpretationEdit`)
    /// - Upserts derived volumes (`.sbrk` `ProjectBricked` or RAM), horizons, faults, polygons,
    ///   geobodies, and hypotheses
    /// - Automatically derives exact `MutationFlags` & `dirty_*` render flags
    /// - Records telemetry, provenance, toast, canvas HUD summary, and MCP reply!
    pub fn commit_workspace_delta(
        &mut self,
        mut delta: WorkspaceDelta,
        origin: JobOrigin,
        job_id: JobId,
    ) {
        if delta.needs_undo_snapshot() {
            self.push_undo_checkpoint(&delta.operator_label, None);
        }

        let mut flags = MutationFlags::default();
        let mut inserted_vol_ids: Vec<(VolumeId, seis_io::VolumeRole)> = Vec::new();

        for out in delta.upsert_volumes.drain(..) {
            let backing = out
                .sbrk_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|f| VolumeBacking::ProjectBricked {
                    rel_path: format!("volumes/{}", f.to_string_lossy()),
                })
                .unwrap_or(VolumeBacking::Memory);
            let role = out.role;
            let id = self.volumes.upsert_with_backing(
                out.name,
                role,
                out.storage_label,
                out.provenance,
                backing,
                out.store,
            );
            inserted_vol_ids.push((id, role));
            flags.volumes_changed = true;
        }

        for hor in delta.upsert_horizons.drain(..) {
            if let Some(pos) = self
                .horizons
                .iter()
                .position(|h| h.name.eq_ignore_ascii_case(&hor.name))
            {
                self.horizons[pos] = hor;
            } else {
                self.horizons.push(hor);
            }
            flags.interp_changed = true;
        }

        for fault in delta.upsert_faults.drain(..) {
            if let Some(pos) = self
                .faults
                .iter()
                .position(|f| f.name.eq_ignore_ascii_case(&fault.name))
            {
                self.faults[pos] = fault;
            } else {
                self.faults.push(fault);
            }
            flags.interp_changed = true;
        }

        for poly in delta.upsert_polygons.drain(..) {
            if let Some(pos) = self
                .polygons
                .iter()
                .position(|p| p.name.eq_ignore_ascii_case(&poly.name))
            {
                self.polygons[pos] = poly;
            } else {
                self.polygons.push(poly);
            }
            flags.interp_changed = true;
        }

        if let Some(bodies) = delta.replace_geobodies.take() {
            self.geobodies = bodies;
            flags.geobodies_changed = true;
        }
        for gb in delta.upsert_geobodies.drain(..) {
            self.geobodies.push(gb);
            flags.geobodies_changed = true;
        }

        if let Some(hyps) = delta.replace_hypotheses.take() {
            self.hypotheses = hyps;
            flags.hypotheses_changed = true;
        }

        // Apply UI focus / selection hints cleanly.
        if !inserted_vol_ids.is_empty() {
            let chosen = delta
                .ui_hints
                .activate_volume_role
                .and_then(|r| inserted_vol_ids.iter().find(|(_, vr)| *vr == r).map(|(id, _)| *id))
                .or_else(|| {
                    delta
                        .ui_hints
                        .activate_volume_index
                        .and_then(|idx| inserted_vol_ids.get(idx).map(|(id, _)| *id))
                });
            if let Some(pid) = chosen {
                self.select_volume(pid);
            }
        }
        if let Some(ref h_name) = delta.ui_hints.select_horizon_name
            && let Some(pos) = self
                .horizons
                .iter()
                .position(|h| h.name.eq_ignore_ascii_case(h_name))
        {
            self.active_horizon = pos;
        }
        if let Some([il, xl, z]) = delta.ui_hints.focus_grid {
            let s = self.volume.survey();
            self.il_idx = s.inline.clamp_index(il);
            self.xl_idx = s.crossline.clamp_index(xl);
            self.z_idx = s.z.clamp_index(z);
            self.refresh_all_slices_fast();
        }

        // Attach newly assigned volume IDs to report_json for MCP consumers.
        if !inserted_vol_ids.is_empty()
            && let Some(obj) = delta.report_json.as_object_mut()
        {
            let ids: Vec<usize> = inserted_vol_ids.iter().map(|(id, _)| id.0).collect();
            obj.insert("volume_ids".into(), serde_json::json!(ids));
            if let Some((first_id, _)) = inserted_vol_ids.first() {
                obj.entry("volume_id").or_insert_with(|| serde_json::json!(first_id.0));
            }
        }

        // Derive exact render invalidations from MutationFlags so no view can go stale.
        let any_mut = flags.volumes_changed
            || flags.interp_changed
            || flags.geobodies_changed
            || flags.hypotheses_changed;
        if any_mut {
            self.has_unsaved_changes = true;
            self.normalize_all_window_vis();
        }
        if flags.volumes_changed {
            self.refresh_all_slices_fast();
        }
        if flags.interp_changed || flags.geobodies_changed {
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.invalidate_all_tab_2d_caches();
        }
        if any_mut {
            self.mark_frame_dirty();
        }

        self.record_compute_duration(&delta.operator_label, delta.elapsed_ms);

        match &origin {
            JobOrigin::Agent {
                actor, tool_name, ..
            } => {
                self.agent_ops_count += 1;
                let seq = self.agent_next_seq;
                self.agent_next_seq += 1;
                let timestamp_unix_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                self.agent_provenance.push(ProvenanceEntry {
                    seq,
                    timestamp_unix_ms,
                    turn_id: self.agent_chat.active_turn_id,
                    actor: actor.clone(),
                    command_name: tool_name.clone(),
                    command_json: None,
                    affected_objects: Vec::new(),
                    summary: delta.provenance_summary.clone(),
                    elapsed_ms: delta.elapsed_ms,
                });
                let hud = delta
                    .ui_hints
                    .canvas_summary
                    .clone()
                    .unwrap_or_else(|| format!("{actor} · {}", delta.operator_label));
                self.set_agent_canvas_activity(tool_name, hud, None, None, false);
            }
            JobOrigin::UserUi => {
                let msg = delta
                    .ui_hints
                    .toast_message
                    .clone()
                    .unwrap_or_else(|| delta.provenance_summary.clone());
                if !msg.is_empty() {
                    self.push_toast(ToastLevel::Success, msg);
                }
            }
        }

        if let Some((req_id, reply_tx)) = self.pending_agent_replies.remove(&job_id) {
            let _ = reply_tx.send(LiveBridgeResponse::ok(req_id, delta.report_json));
        }
    }

    /// Expandable multi-job popover anchored above the bottom status bar showing all active,
    /// queued, and recently completed jobs with progress bars, lanes, and per-job cancellation.
    pub fn render_jobs_popover(&self, cx: &mut Context<Self>) -> AnyElement {
        let jobs = self.job_manager.snapshot();
        let has_pending = self.job_manager.has_pending_jobs();

        let mut list = div()
            .id("jobs-popover-scroll")
            .max_h(px(300.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(6.));

        if jobs.is_empty() {
            list = list.child(
                div()
                    .py(px(14.))
                    .flex()
                    .justify_center()
                    .text_size(px(11.))
                    .text_color(c(TEXT_MUTED))
                    .child("No background jobs yet."),
            );
        } else {
            for job in jobs {
                let jid = job.id;
                let elapsed = job.elapsed_secs();
                let (status_col, status_badge) = match &job.status {
                    JobStatus::Queued => (0xf59e0b, "QUEUED"),
                    JobStatus::Preparing => (0x38bdf8, "PREP"),
                    JobStatus::Running => (ACCENT_BLUE, "RUN"),
                    JobStatus::Succeeded => (0x34d399, "OK"),
                    JobStatus::Cancelled => (0xfbbf24, "CANCEL"),
                    JobStatus::Failed(_) => (0xf87171, "ERR"),
                };
                let lane_lbl = match job.job_class {
                    JobClass::ComputeHeavy => "Heavy",
                    JobClass::InteractiveFast => "Fast",
                    JobClass::IoStreaming => "I/O",
                };
                let pct_txt = match job.percent_u32() {
                    Some(p) => format!("{p}%"),
                    None if job.status.is_active() => "…".to_string(),
                    None => String::new(),
                };
                let rate_txt = job
                    .rate_label
                    .as_deref()
                    .map(|r| format!(" · {r}"))
                    .unwrap_or_default();
                let subtitle = match &job.status {
                    JobStatus::Failed(err) => err.clone(),
                    _ => format!("{} · {lane_lbl} · {elapsed:.1}s{rate_txt}", job.stage),
                };

                let mut top_row = div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.))
                            .overflow_hidden()
                            .child(
                                div()
                                    .px(px(4.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(c(status_col))
                                    .text_size(px(8.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(rgb(0x0b0e14))
                                    .child(status_badge),
                            )
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .overflow_hidden()
                                    .child(job.label.clone()),
                            ),
                    );

                let mut right_meta = div().flex().items_center().gap(px(6.));
                if !pct_txt.is_empty() {
                    right_meta = right_meta.child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(0x93c5fd))
                            .child(pct_txt),
                    );
                }
                if !job.status.is_terminal() {
                    right_meta = right_meta.child(
                        div()
                            .id(("job-cancel-row", jid.0 as usize))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(3.))
                            .bg(c(0x7f1d1d))
                            .hover(|s| s.bg(c(0x991b1b)))
                            .cursor_pointer()
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(rgb(0xffffff))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.job_manager.cancel(jid);
                                    cx.notify();
                                }),
                            )
                            .child("Cancel"),
                    );
                }
                top_row = top_row.child(right_meta);

                let mut card_el = div()
                    .p(px(8.))
                    .rounded(px(6.))
                    .bg(c(BG_CONTROL))
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(top_row)
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_SECONDARY))
                            .overflow_hidden()
                            .child(subtitle),
                    );

                if !job.status.is_terminal() {
                    let track_w = 340.0f32;
                    let fill_el = if let Some(frac) = job.fraction() {
                        let w = if frac <= 0.0 {
                            0.0
                        } else {
                            (track_w * frac).max(4.0)
                        };
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left_0()
                            .w(px(w))
                            .rounded(px(2.5))
                            .bg(c(0x38bdf8))
                    } else {
                        let pill_w = 60.0f32;
                        let phase = (elapsed * 0.9) % 2.0;
                        let t = if phase <= 1.0 { phase } else { 2.0 - phase };
                        div()
                            .absolute()
                            .top_0()
                            .bottom_0()
                            .left(px(t * (track_w - pill_w)))
                            .w(px(pill_w))
                            .rounded(px(2.5))
                            .bg(c(ACCENT_BLUE))
                    };
                    card_el = card_el.child(
                        div()
                            .relative()
                            .w(px(track_w))
                            .h(px(5.))
                            .rounded(px(2.5))
                            .bg(rgba(0x0f172ab8))
                            .overflow_hidden()
                            .child(fill_el),
                    );
                }

                list = list.child(card_el);
            }
        }

        let mut header = div()
            .flex()
            .items_center()
            .justify_between()
            .pb(px(6.))
            .border_b_1()
            .border_color(c(BORDER_SUBTLE))
            .child(
                div()
                    .text_size(px(11.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_PRIMARY))
                    .child("Background Compute & I/O Jobs"),
            );
        let mut header_btns = div().flex().items_center().gap(px(6.));
        if has_pending {
            header_btns = header_btns.child(
                div()
                    .id("jobs-cancel-all-btn")
                    .px(px(6.))
                    .py(px(2.))
                    .rounded(px(4.))
                    .bg(c(0x7f1d1d))
                    .hover(|s| s.bg(c(0x991b1b)))
                    .cursor_pointer()
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(0xffffff))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.job_manager.cancel_all();
                            cx.notify();
                        }),
                    )
                    .child("Cancel All"),
            );
        }
        header_btns = header_btns.child(
            div()
                .id("jobs-popover-close")
                .px(px(5.))
                .py(px(1.))
                .rounded(px(4.))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(10.5))
                .text_color(c(TEXT_MUTED))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, cx| {
                        cx.stop_propagation();
                        this.jobs_popover_open = false;
                        cx.notify();
                    }),
                )
                .child("✕"),
        );
        header = header.child(header_btns);

        div()
            .id("jobs-popover-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.jobs_popover_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("jobs-popover-card")
                    .absolute()
                    .bottom(px(32.))
                    .left(px(12.))
                    .w(px(380.))
                    .p(px(10.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(header)
                    .child(list)
                    .child(
                        div()
                            .pt(px(4.))
                            .border_t_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .justify_between()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child(format!(
                                "Backend policy: {:?}",
                                self.op_backend_policy
                            ))
                            .child(format!(
                                "Registered ops: {}",
                                self.op_catalog.catalog(None, None).len()
                            )),
                    ),
            )
            .into_any_element()
    }

    /// Data-driven universal Operator Runner card rendered from `self.op_catalog` —
    /// automatically exposes every registered Rust CPU, wgpu GPU, and hot-loaded Mojo ABI v3/v1
    /// operator with auto-generated parameter widgets (`Float`, `Int`, `Bool`, `Enum`) and backend policy!
    pub fn render_operator_runner_card(&self, cx: &mut Context<Self>) -> AnyElement {
        let entries = self.op_catalog.catalog(None, None);
        let selected_id = self
            .active_op_inspector_id
            .clone()
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.is_plugin)
                    .or_else(|| entries.first())
                    .map(|e| e.descriptor.id.clone())
            });

        // Backend Policy selector pills
        let mut policy_row = div().flex().gap(px(3.));
        for (pid, lbl, pol) in [
            ("op-pol-auto", "Auto", seis_ops::BackendPolicy::AutoFastest),
            ("op-pol-mojo", "Mojo", seis_ops::BackendPolicy::PreferMojo),
            ("op-pol-gpu", "GPU", seis_ops::BackendPolicy::PreferGpu),
            (
                "op-pol-rust",
                "Rust",
                seis_ops::BackendPolicy::Force(seis_ops::BackendKind::RustCpu),
            ),
        ] {
            let active = self.op_backend_policy == pol;
            policy_row = policy_row.child(
                div()
                    .id(pid)
                    .flex_1()
                    .py(px(3.))
                    .rounded(px(4.))
                    .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                    .cursor_pointer()
                    .flex()
                    .justify_center()
                    .text_size(px(9.5))
                    .font_weight(if active {
                        gpui::FontWeight::BOLD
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
                            this.op_backend_policy = pol;
                            cx.notify();
                        }),
                    )
                    .child(lbl),
            );
        }

        // Scrollable operator catalog selector
        let mut op_list = div()
            .id("op-catalog-scroll")
            .max_h(px(160.))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(3.));
        for (idx, entry) in entries.iter().enumerate() {
            let is_sel = selected_id.as_ref() == Some(&entry.descriptor.id);
            let op_id = entry.descriptor.id.clone();
            let defaults = seis_ops::ParamMap::defaults_for(&entry.descriptor.params);
            let badges: String = entry
                .available_backends
                .iter()
                .map(|b| match b {
                    seis_ops::BackendKind::MojoGpu => "MOJO-GPU",
                    seis_ops::BackendKind::MojoCpu => "MOJO",
                    seis_ops::BackendKind::WgpuCompute => "WGPU",
                    seis_ops::BackendKind::RustCpu => "RUST",
                    seis_ops::BackendKind::Subprocess => "PROC",
                })
                .collect::<Vec<_>>()
                .join("·");
            op_list = op_list.child(
                div()
                    .id(("op-cat-row", idx))
                    .px(px(6.))
                    .py(px(4.))
                    .rounded(px(4.))
                    .bg(if is_sel {
                        c(BG_ACTIVE_TINT)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(if is_sel {
                        c(ACCENT_BLUE)
                    } else {
                        c(BORDER_SUBTLE)
                    })
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.active_op_inspector_id = Some(op_id.clone());
                            this.active_op_params = defaults.clone();
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .font_weight(if is_sel {
                                gpui::FontWeight::SEMIBOLD
                            } else {
                                gpui::FontWeight::NORMAL
                            })
                            .text_color(c(TEXT_PRIMARY))
                            .overflow_hidden()
                            .child(entry.descriptor.name.clone()),
                    )
                    .child(
                        div()
                            .px(px(4.))
                            .py(px(0.5))
                            .rounded(px(3.))
                            .bg(rgba(0x38bdf822))
                            .text_size(px(8.5))
                            .text_color(c(ACCENT_ZSLICE))
                            .child(badges),
                    ),
            );
        }

        let mut root = card(format!("OPERATOR CATALOG ({})", entries.len()))
            .child(policy_row)
            .child(op_list);

        if let Some(sel_id) = selected_id
            && let Some(entry) = entries.iter().find(|e| e.descriptor.id == sel_id)
        {
            let desc = &entry.descriptor;
            let resolved = self
                .active_op_params
                .resolve_against(&desc.params)
                .unwrap_or_else(|_| seis_ops::ParamMap::defaults_for(&desc.params));

            let mut param_box = div().flex().flex_col().gap(px(5.)).pt(px(2.));
            for (p_idx, p) in desc.params.iter().filter(|p| !p.advanced).enumerate() {
                let key = p.key.clone();
                let label = p.label.clone();
                match &p.kind {
                    seis_ops::ParamKind::Float { min, max, unit, .. } => {
                        let cur = resolved.get_f32(&p.key, *min);
                        let frac = ((cur - *min) / (*max - *min).max(1e-6)).clamp(0.0, 1.0);
                        let (lo, hi) = (*min, *max);
                        let u = unit.as_deref().unwrap_or("");
                        param_box = param_box.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .flex()
                                        .justify_between()
                                        .text_size(px(10.))
                                        .child(div().text_color(c(TEXT_SECONDARY)).child(label))
                                        .child(
                                            div()
                                                .text_color(c(TEXT_PRIMARY))
                                                .child(format!("{cur:.2}{u}")),
                                        ),
                                )
                                .child(sleek_slider(
                                    ("op-pf", p_idx),
                                    frac,
                                    ACCENT_BLUE,
                                    cx.listener(move |this, f: &f32, _, cx| {
                                        let v = lo + f * (hi - lo);
                                        this.active_op_params
                                            .insert(key.clone(), seis_ops::ParamValue::Float(v));
                                        cx.notify();
                                    }),
                                )),
                        );
                    }
                    seis_ops::ParamKind::Int { min, max, unit, .. } => {
                        let cur = resolved.get_i64(&p.key, *min);
                        let span = (*max - *min).max(1) as f32;
                        let frac = ((cur - *min) as f32 / span).clamp(0.0, 1.0);
                        let (lo, hi) = (*min, *max);
                        let u = unit.as_deref().unwrap_or("");
                        param_box = param_box.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .flex()
                                        .justify_between()
                                        .text_size(px(10.))
                                        .child(div().text_color(c(TEXT_SECONDARY)).child(label))
                                        .child(
                                            div()
                                                .text_color(c(TEXT_PRIMARY))
                                                .child(format!("{cur}{u}")),
                                        ),
                                )
                                .child(sleek_slider(
                                    ("op-pi", p_idx),
                                    frac,
                                    ACCENT_ZSLICE,
                                    cx.listener(move |this, f: &f32, _, cx| {
                                        let v = (lo as f32 + f * (hi - lo) as f32).round() as i64;
                                        this.active_op_params
                                            .insert(key.clone(), seis_ops::ParamValue::Int(v));
                                        cx.notify();
                                    }),
                                )),
                        );
                    }
                    seis_ops::ParamKind::Bool { .. } => {
                        let cur = resolved.get_bool(&p.key, false);
                        param_box = param_box.child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .text_color(c(TEXT_SECONDARY))
                                        .child(label),
                                )
                                .child(toggle_switch(
                                    ("op-pb", p_idx),
                                    cur,
                                    ACCENT_HORIZON,
                                    cx.listener(move |this, _, _, cx| {
                                        this.active_op_params
                                            .insert(key.clone(), seis_ops::ParamValue::Bool(!cur));
                                        cx.notify();
                                    }),
                                )),
                        );
                    }
                    seis_ops::ParamKind::Enum { choices, .. } => {
                        let cur = resolved.get_str(&p.key, "").to_string();
                        let mut row = div().flex().flex_wrap().gap(px(3.));
                        for (ci, ch) in choices.iter().enumerate() {
                            let active = cur.eq_ignore_ascii_case(&ch.value);
                            let k2 = key.clone();
                            let val = ch.value.clone();
                            row = row.child(
                                div()
                                    .id(("op-pe", p_idx * 16 + ci))
                                    .px(px(5.))
                                    .py(px(2.))
                                    .rounded(px(3.))
                                    .bg(if active {
                                        c(ACCENT_BLUE)
                                    } else {
                                        c(BG_CONTROL)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(9.))
                                    .text_color(if active {
                                        rgb(0xffffff)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.active_op_params.insert(
                                                k2.clone(),
                                                seis_ops::ParamValue::Enum(val.clone()),
                                            );
                                            cx.notify();
                                        }),
                                    )
                                    .child(ch.label.clone()),
                            );
                        }
                        param_box = param_box.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .text_color(c(TEXT_SECONDARY))
                                        .child(label),
                                )
                                .child(row),
                        );
                    }
                    seis_ops::ParamKind::String { .. } | seis_ops::ParamKind::RangeF32 { .. } => {}
                }
            }

            let run_id = desc.id.clone();
            let run_params = resolved;
            let run_label = format!("Run {} (Job Queue)", desc.name);
            root = root
                .child(param_box)
                .child(icon_action_button(
                    "op-runner-execute",
                    Icon::Play,
                    ACCENT_HORIZON,
                    run_label,
                    false,
                    cx.listener(move |this, _, _, cx| {
                        let req = OperatorRequest::new(run_id.clone())
                            .with_params(run_params.clone())
                            .activate(true)
                            .with_backend_policy(this.op_backend_policy);
                        if let Err(err) =
                            this.submit_operator_job(req, JobOrigin::UserUi, None, None, cx)
                        {
                            this.push_toast(ToastLevel::Error, format!("Operator failed: {err}"));
                        }
                        cx.notify();
                    }),
                ));
        }

        root.into_any_element()
    }
}
