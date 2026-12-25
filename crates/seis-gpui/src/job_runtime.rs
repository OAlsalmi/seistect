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
    /// Any hidden horizon currently paged out on disk is hydrated only in the worker's temporary clone.
    pub fn workspace_read_view(&self) -> WorkspaceReadView {
        let mut horizons = self.horizons.clone();
        for h in &mut horizons {
            let _ = h.ensure_resident();
        }
        WorkspaceReadView::from_registry_and_interp(
            &self.volumes,
            horizons,
            self.faults.clone(),
            self.polygons.clone(),
            self.wells.clone(),
            self.geobodies.clone(),
            self.active_horizon,
            self.active_fault,
        )
        .with_structures(self.structures.clone())
        .with_point_sets(self.point_sets.clone())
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
        let op = match self
            .op_catalog
            .resolve_operator(req.operator_id.as_str(), req.backend_policy)
        {
            Ok(op) => op,
            Err(err) => {
                if let Some((req_id, reply_tx)) = reply {
                    let _ = reply_tx.send(LiveBridgeResponse::err(req_id, err.to_string()));
                }
                return Err(err);
            }
        };
        req.operator_id = op.descriptor().id.clone();
        let ws = self.workspace_read_view();
        let storage = OutputStorage::BrickedDir {
            dir: self.project.volumes_dir(),
            brick_dim: DEFAULT_BRICK_DIM,
        };
        let (job_id, _cancel) = match self.job_manager.submit_operator(
            op,
            req,
            ws,
            storage,
            origin,
            label_override,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                if let Some((req_id, reply_tx)) = reply {
                    let _ = reply_tx.send(LiveBridgeResponse::err(req_id, err.to_string()));
                }
                return Err(err);
            }
        };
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
        window: &mut Window,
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
                            h.z_grid = grid.values.into();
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
                        let report_snapshot = delta.report_json.clone();
                        let summary_snapshot = delta.provenance_summary.clone();
                        self.commit_workspace_delta(delta, origin, id);
                        if let Some(action) = self.pending_post_job_actions.remove(&id) {
                            self.handle_post_job_action(
                                action,
                                &report_snapshot,
                                &summary_snapshot,
                                window,
                                cx,
                            );
                        }
                    }
                    Err(OpError::Cancelled) => {
                        self.pending_post_job_actions.remove(&id);
                        if matches!(origin, JobOrigin::Agent { .. }) || self.agent_activity.is_some() {
                            self.agent_activity = None;
                            self.dirty_interp = true;
                            self.mark_frame_dirty();
                        }
                        self.agent_chat.status_line = "Cancelled".to_string();
                        self.push_toast(ToastLevel::Warning, "Background job cancelled");
                        if let Some((req_id, reply_tx)) = self.pending_agent_replies.remove(&id) {
                            let _ = reply_tx
                                .send(LiveBridgeResponse::err(req_id, "Cancelled by desktop user"));
                        }
                    }
                    Err(err) => {
                        self.pending_post_job_actions.remove(&id);
                        let msg = err.to_string();
                        if matches!(origin, JobOrigin::Agent { .. }) || self.agent_activity.is_some() {
                            self.agent_activity = None;
                            self.dirty_interp = true;
                            self.mark_frame_dirty();
                        }
                        self.agent_chat.status_line = "Job failed".to_string();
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
        let mut inserted_vols: Vec<(
            String,
            VolumeId,
            seis_io::VolumeRole,
            String,
            seis_core::ColormapPreset,
            bool,
        )> = Vec::new();

        for out in delta.upsert_volumes.drain(..) {
            let backing = out
                .sbrk_path
                .as_ref()
                .and_then(|p| p.file_name())
                .map(|f| VolumeBacking::ProjectBricked {
                    rel_path: format!("volumes/{}", f.to_string_lossy()),
                })
                .unwrap_or(VolumeBacking::Memory);
            let port_key = out.port_key;
            let role = out.role;
            let vol_name = out.name.clone();
            let cmap = out.default_colormap;
            let sym = out.symmetric;
            let id = self.volumes.upsert_with_backing(
                out.name,
                role,
                out.storage_label,
                out.provenance,
                backing,
                out.store,
            );
            inserted_vols.push((port_key, id, role, vol_name, cmap, sym));
            flags.volumes_changed = true;
        }

        for mut hor in delta.upsert_horizons.drain(..) {
            if let Some(pos) = self
                .horizons
                .iter()
                .position(|h| h.name.eq_ignore_ascii_case(&hor.name))
            {
                let old = &self.horizons[pos];
                if hor.prev_z_grid.is_none()
                    && old.n_il == hor.n_il
                    && old.n_xl == hor.n_xl
                    && !old.z_grid.is_empty()
                    && old.z_grid.as_slice() != hor.z_grid.as_slice()
                {
                    hor.prev_z_grid = Some(old.z_grid.clone());
                }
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

        for ps in delta.upsert_point_sets.drain(..) {
            if let Some(pos) = self
                .point_sets
                .iter()
                .position(|p| p.name.eq_ignore_ascii_case(&ps.name))
            {
                self.point_sets[pos] = ps;
            } else {
                self.point_sets.push(ps);
            }
            flags.interp_changed = true;
        }

        for well in delta.upsert_wells.drain(..) {
            if let Some(pos) = self
                .wells
                .iter()
                .position(|w| w.name.eq_ignore_ascii_case(&well.name))
            {
                self.wells[pos] = well;
            } else {
                self.wells.push(well);
            }
            self.log_tie_cache.clear();
            self.log_synth_cache.clear();
            self.well_section_cache_key = None;
            flags.interp_changed = true;
        }

        if let Some(bodies) = delta.replace_geobodies.take() {
            self.geobodies = bodies;
            self.tree_open_geobodies = true;
            flags.geobodies_changed = true;
        }
        for gb in delta.upsert_geobodies.drain(..) {
            if let Some(pos) = self
                .geobodies
                .iter()
                .position(|g| g.id == gb.id || g.name.eq_ignore_ascii_case(&gb.name))
            {
                self.geobodies[pos] = gb;
            } else {
                self.geobodies.push(gb);
            }
            self.tree_open_geobodies = true;
            flags.geobodies_changed = true;
        }

        if let Some(hyps) = delta.replace_hypotheses.take() {
            self.hypotheses = hyps;
            self.tree_open_hypotheses = true;
            flags.hypotheses_changed = true;
        }
        for hyp in delta.upsert_hypotheses.drain(..) {
            if let Some(pos) = self
                .hypotheses
                .iter()
                .position(|h| h.id == hyp.id || h.title.eq_ignore_ascii_case(&hyp.title))
            {
                self.hypotheses[pos] = hyp;
            } else {
                self.hypotheses.push(hyp);
            }
            self.tree_open_hypotheses = true;
            flags.hypotheses_changed = true;
        }

        for st in delta.upsert_structures.drain(..) {
            if let Some(pos) = self
                .structures
                .iter()
                .position(|s| s.id == st.id || s.name.eq_ignore_ascii_case(&st.name))
            {
                self.structures[pos] = st;
            } else {
                self.structures.push(st);
            }
            flags.interp_changed = true;
        }

        if let Some(synth) = delta.update_synthesis.take() {
            self.synthesis = synth;
            flags.interp_changed = true;
        }

        if let Some(rep) = delta.horizon_oracle.take() {
            self.last_horizon_oracle = Some(rep);
        }
        if let Some(rep) = delta.well_tie_oracle.take() {
            self.last_well_tie_oracle = Some(rep);
        }
        if let Some(rep) = delta.rgt_oracle.take() {
            self.last_rgt_oracle = Some(rep);
        }

        // Track the newest Flattened + RGT methodology pair and update flattener completion log!
        let mut new_flat_id = None;
        let mut new_rgt_id = None;
        for (_, id, role, _, _, _) in &inserted_vols {
            match *role {
                seis_io::VolumeRole::Flattened => new_flat_id = Some(*id),
                seis_io::VolumeRole::RelativeGeologicTime => new_rgt_id = Some(*id),
                _ => {}
            }
        }
        if let Some(fid) = new_flat_id {
            self.active_flattened_volume_id = Some(fid);
        }
        if let Some(rid) = new_rgt_id {
            self.active_rgt_volume_id = Some(rid);
            self.wheeler_cache_key = None;
            for cache in self.tab_caches.values_mut() {
                cache.wheeler_cache_key = None;
            }
        }
        if matches!(
            delta.operator_id.as_str(),
            "seis.rgt.multi_horizon_rgt"
                | "seis.rgt.build_horizon_rgt"
                | "seis.rgt.unflatten_volume"
        ) {
            self.flattener_log = delta.provenance_summary.clone();
        }

        // Apply UI focus / selection hints cleanly.
        let mut activated_vol = false;
        if !inserted_vols.is_empty() {
            let chosen = delta
                .ui_hints
                .activate_volume_role
                .and_then(|r| {
                    inserted_vols
                        .iter()
                        .find(|(_, _, vr, _, _, _)| *vr == r)
                        .map(|(_, id, _, _, _, _)| *id)
                })
                .or_else(|| {
                    delta
                        .ui_hints
                        .activate_volume_index
                        .and_then(|idx| inserted_vols.get(idx).map(|(_, id, _, _, _, _)| *id))
                });
            if let Some(pid) = chosen {
                self.select_volume(pid);
                activated_vol = true;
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
        if delta.ui_hints.open_wheeler_tab {
            self.add_wheeler_tab();
            self.wheeler_cache_key = None;
        }

        // Attach newly assigned volume IDs & backward-compatible MCP keys to report_json.
        if !inserted_vols.is_empty()
            && let Some(obj) = delta.report_json.as_object_mut()
        {
            let ids: Vec<usize> = inserted_vols.iter().map(|(_, id, _, _, _, _)| id.0).collect();
            let names: Vec<String> = inserted_vols
                .iter()
                .map(|(_, _, _, name, _, _)| name.clone())
                .collect();
            obj.insert("volume_ids".into(), serde_json::json!(ids));
            obj.insert("names".into(), serde_json::json!(names));
            obj.entry("activated")
                .or_insert_with(|| serde_json::json!(activated_vol));
            let op_short = if delta.operator_id.as_str() == "seis.attrib.gst_dip_set" {
                "gst_dip_set"
            } else {
                delta.operator_id.as_str()
            };
            obj.entry("operator")
                .or_insert_with(|| serde_json::json!(op_short));
            for (port_key, id, role, _, _, _) in &inserted_vols {
                obj.entry(format!("{port_key}_id"))
                    .or_insert_with(|| serde_json::json!(id.0));
                if port_key == "flattened" || *role == seis_io::VolumeRole::Flattened {
                    obj.entry("flattened_volume_id")
                        .or_insert_with(|| serde_json::json!(id.0));
                }
                if port_key == "rgt" || *role == seis_io::VolumeRole::RelativeGeologicTime {
                    obj.entry("rgt_volume_id")
                        .or_insert_with(|| serde_json::json!(id.0));
                }
            }
            let primary = inserted_vols
                .iter()
                .find(|(_, _, r, _, _, _)| *r == seis_io::VolumeRole::DipMagnitude)
                .or_else(|| inserted_vols.first());
            if let Some((_, first_id, _, first_name, first_cmap, first_sym)) = primary {
                obj.entry("volume_id")
                    .or_insert_with(|| serde_json::json!(first_id.0));
                obj.entry("name")
                    .or_insert_with(|| serde_json::json!(first_name));
                obj.entry("default_colormap")
                    .or_insert_with(|| serde_json::json!(first_cmap.name()));
                obj.entry("symmetric")
                    .or_insert_with(|| serde_json::json!(*first_sym));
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
            if delta.ui_hints.reveal_new_interp_objects {
                let use_curated_3d = self.horizons.len() > 4
                    || self.polygons.len() > 6
                    || self.geobodies.len() > 6;
                let curated_3d = if use_curated_3d {
                    Some(crate::viz_tabs::compute_curated_3d_visibility(
                        &self.horizons,
                        &self.faults,
                        &self.geobodies,
                        &self.polygons,
                        &self.structures,
                        crate::viz_tabs::Scene3dPreset::Clean,
                    ))
                } else {
                    None
                };
                if let Some(ref cur) = curated_3d {
                    self.scene_3d_preset = crate::viz_tabs::Scene3dPreset::Clean;
                    self.horizon_opacity_3d = cur.horizon_opacity;
                    self.polygon_style_3d = cur.polygon_style;
                }
                for (ti, tab) in self.viz_tabs.iter_mut().enumerate() {
                    if tab.kind == crate::viz_tabs::VizWindowKind::Scene3D {
                        if let Some(ref cur) = curated_3d {
                            tab.vis.horizons = cur.horizons.clone();
                            tab.vis.faults = cur.faults.clone();
                            tab.vis.geobodies = cur.geobodies.clone();
                            tab.vis.polygons = cur.polygons.clone();
                            if ti == self.active_viz_tab {
                                for (h, &v) in self.horizons.iter_mut().zip(cur.horizons.iter()) {
                                    h.visible = v;
                                }
                                for (f, &v) in self.faults.iter_mut().zip(cur.faults.iter()) {
                                    f.visible = v;
                                }
                                for (g, &v) in self.geobodies.iter_mut().zip(cur.geobodies.iter()) {
                                    g.visible = v;
                                }
                                for (p, &v) in self.polygons.iter_mut().zip(cur.polygons.iter()) {
                                    p.visible = v;
                                }
                            }
                        } else {
                            tab.vis.horizons.fill(true);
                            tab.vis.geobodies.fill(true);
                            tab.vis.faults.fill(true);
                            tab.vis.polygons.fill(true);
                        }
                    } else if matches!(
                        tab.kind,
                        crate::viz_tabs::VizWindowKind::Section2D
                            | crate::viz_tabs::VizWindowKind::Map2D
                    ) && !tab.is_surface_viewer()
                    {
                        tab.vis.horizons.fill(true);
                        tab.vis.geobodies.fill(true);
                        tab.vis.faults.fill(true);
                        tab.vis.polygons.fill(true);
                    }
                }
            }
        }
        if flags.volumes_changed {
            self.refresh_all_slices_fast();
        }
        if flags.interp_changed || flags.geobodies_changed {
            self.map_attr_cache_key = None;
            self.dirty_interp = true;
            self.dirty_section_2d = true;
            self.section_2d_dirty_axes = [true, true, true];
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
                if let Some(hud) = delta.ui_hints.canvas_summary.clone()
                    && self.agent_activity.is_some()
                {
                    self.set_agent_canvas_activity(
                        delta.operator_id.as_str(),
                        hud,
                        None,
                        None,
                        false,
                    );
                }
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
        let all_entries = self.op_catalog.catalog(None, None);
        let cat_filter = self.op_catalog_category_filter;
        let entries: Vec<_> = all_entries
            .iter()
            .filter(|e| cat_filter.is_none_or(|c| e.descriptor.category == c))
            .cloned()
            .collect();
        let selected_id = self
            .active_op_inspector_id
            .clone()
            .filter(|id| entries.iter().any(|e| e.descriptor.id == *id))
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.is_plugin)
                    .or_else(|| entries.first())
                    .map(|e| e.descriptor.id.clone())
            });

        // Quick Category Filter Pills (makes Spectral Decomposition & domain algorithms 1 click away!)
        let mut cat_row = div().flex().flex_wrap().gap(px(3.));
        for (cid, lbl, target_cat) in [
            ("op-cat-all", "All", None),
            ("op-cat-freq", "Freq/Spec", Some(seis_ops::OperatorCategory::FrequencyWaveform)),
            ("op-cat-amp", "Amp", Some(seis_ops::OperatorCategory::AmplitudeEnergy)),
            ("op-cat-geom", "Geom", Some(seis_ops::OperatorCategory::GeometryContinuity)),
            ("op-cat-struct", "Struct", Some(seis_ops::OperatorCategory::Structural)),
            ("op-cat-surf", "Surf", Some(seis_ops::OperatorCategory::Surface)),
            ("op-cat-flat", "Flat", Some(seis_ops::OperatorCategory::Flattening)),
            ("op-cat-det", "Detect", Some(seis_ops::OperatorCategory::Detection)),
            ("op-cat-ml", "ML", Some(seis_ops::OperatorCategory::MachineLearning)),
        ] {
            let active = cat_filter == target_cat;
            cat_row = cat_row.child(
                div()
                    .id(cid)
                    .px(px(5.))
                    .py(px(2.))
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
                    .text_size(px(8.5))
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
                            this.op_catalog_category_filter = target_cat;
                            cx.notify();
                        }),
                    )
                    .child(lbl),
            );
        }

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
                            this.refresh_all_slices();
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

        let mut root = card(format!(
            "OPERATOR CATALOG ({}/{})",
            entries.len(),
            all_entries.len()
        ))
        .child(policy_row)
        .child(cat_row)
        .child(op_list);

        if let Some(sel_id) = selected_id
            && let Some(entry) = entries.iter().find(|e| e.descriptor.id == sel_id)
        {
            let desc = &entry.descriptor;
            let resolved = self
                .active_op_params
                .resolve_against(&desc.params)
                .unwrap_or_else(|_| seis_ops::ParamMap::defaults_for(&desc.params));

            let has_doc = desc.effective_doc().is_some();
            let doc_op_id = desc.id.0.clone();
            let mut op_header = div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .pt(px(2.))
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_PRIMARY))
                        .overflow_hidden()
                        .child(desc.name.clone()),
                );
            if has_doc {
                op_header = op_header.child(
                    div()
                        .id("op-runner-learn-more")
                        .px(px(6.))
                        .py(px(1.5))
                        .rounded(px(4.))
                        .bg(rgba(0x38bdf81c))
                        .hover(|s| s.bg(rgba(0x38bdf838)))
                        .border_1()
                        .border_color(rgba(0x38bdf844))
                        .cursor_pointer()
                        .flex_shrink_0()
                        .text_size(px(9.))
                        .text_color(c(ACCENT_ZSLICE))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                this.algo_doc_modal_op_id = Some(doc_op_id.clone());
                                cx.notify();
                            }),
                        )
                        .child("ⓘ Math & Ref"),
                );
            }
            root = root.child(op_header);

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

    /// Non-intrusive, dismissible **"Learn more · Math & References"** popover rendered only when
    /// the user explicitly clicks an `ⓘ` button on an attribute, operator, or command palette item.
    pub fn render_algo_doc_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let Some(ref target_q) = self.algo_doc_modal_op_id else {
            return div().into_any_element();
        };
        let entries = self.op_catalog.catalog(None, None);
        let matched = entries.into_iter().find(|e| {
            e.descriptor.id.as_str().eq_ignore_ascii_case(target_q)
                || e.descriptor
                    .aliases
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(target_q))
        });

        let (title, op_id_str, cat_label, exec_label, doc) = if let Some(entry) = matched {
            let d = &entry.descriptor;
            let exec_str = match d.execution {
                seis_ops::ExecutionHint::Pointwise => "3D Pointwise",
                seis_ops::ExecutionHint::Stencil3D { .. } => "3D Stencil (Halo Tiled)",
                seis_ops::ExecutionHint::TraceColumn { .. } => "1D Full-Z Trace Column",
                seis_ops::ExecutionHint::Surface2D => "2D Horizon Grid",
                seis_ops::ExecutionHint::GlobalVolume => "3D Global Operator",
            };
            let alg_doc = d.effective_doc().unwrap_or_else(|| seis_ops::AlgorithmDoc {
                overview: d.description.clone(),
                formula: String::new(),
                interpretation_guide: String::new(),
                references: Vec::new(),
            });
            (
                d.name.clone(),
                d.id.0.clone(),
                d.category.label().to_string(),
                exec_str.to_string(),
                alg_doc,
            )
        } else if let Some(alg_doc) = seis_ops::builtin_algorithm_doc(target_q) {
            (
                target_q.clone(),
                target_q.clone(),
                "Algorithm Reference".to_string(),
                "Operator".to_string(),
                alg_doc,
            )
        } else {
            (
                target_q.clone(),
                target_q.clone(),
                "Operator".to_string(),
                "Custom".to_string(),
                seis_ops::AlgorithmDoc {
                    overview: "No mathematical documentation registered for this operator.".into(),
                    ..Default::default()
                },
            )
        };

        let mut body = div()
            .id("algo-doc-body-scroll")
            .max_h(px(470.))
            .overflow_y_scroll()
            .p(px(14.))
            .flex()
            .flex_col()
            .gap(px(11.));

        if !doc.overview.is_empty() {
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("OVERVIEW"),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_PRIMARY))
                            .child(doc.overview.clone()),
                    ),
            );
        }

        if !doc.formula.is_empty() {
            let mut math_box = div()
                .p(px(10.))
                .rounded(px(6.))
                .bg(c(0x090d14))
                .border_l_2()
                .border_color(c(ACCENT_BLUE))
                .flex()
                .flex_col()
                .gap(px(4.));
            for line in doc.formula.lines() {
                math_box = math_box.child(
                    div()
                        .text_size(px(11.))
                        .text_color(c(0xbae6fd))
                        .child(line.to_string()),
                );
            }
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("MATHEMATICAL FORMULATION"),
                    )
                    .child(math_box),
            );
        }

        if !doc.interpretation_guide.is_empty() {
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("INTERPRETATION GUIDE"),
                    )
                    .child(
                        div()
                            .p(px(9.))
                            .rounded(px(6.))
                            .bg(rgba(0x34d39912))
                            .border_1()
                            .border_color(rgba(0x34d39933))
                            .text_size(px(11.))
                            .text_color(c(TEXT_SECONDARY))
                            .child(doc.interpretation_guide.clone()),
                    ),
            );
        }

        if !doc.references.is_empty() {
            let mut refs_col = div().flex().flex_col().gap(px(4.));
            for (i, r) in doc.references.iter().enumerate() {
                refs_col = refs_col.child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(format!("[{}] {}", i + 1, r)),
                );
            }
            body = body.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("LITERATURE REFERENCES"),
                    )
                    .child(refs_col),
            );
        }

        let select_id = seis_ops::OperatorId::new(op_id_str.clone());
        div()
            .id("algo-doc-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05080da8))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.algo_doc_modal_op_id = None;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("algo-doc-card")
                    .w(px(560.))
                    .max_w(px(620.))
                    .rounded(px(10.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .px(px(14.))
                            .py(px(10.))
                            .bg(c(BG_CONTROL))
                            .border_b_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.))
                                    .child(
                                        div()
                                            .text_size(px(13.))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(c(TEXT_PRIMARY))
                                            .child(title),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.))
                                            .child(
                                                div()
                                                    .px(px(5.))
                                                    .py(px(1.))
                                                    .rounded(px(3.))
                                                    .bg(rgba(0x38bdf822))
                                                    .text_size(px(9.))
                                                    .text_color(c(ACCENT_ZSLICE))
                                                    .child(cat_label),
                                            )
                                            .child(
                                                div()
                                                    .px(px(5.))
                                                    .py(px(1.))
                                                    .rounded(px(3.))
                                                    .bg(rgba(0x94a3b822))
                                                    .text_size(px(9.))
                                                    .text_color(c(TEXT_SECONDARY))
                                                    .child(exec_label),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(9.5))
                                                    .text_color(c(TEXT_MUTED))
                                                    .child(op_id_str),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .id("algo-doc-close-x")
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(11.5))
                                    .text_color(c(TEXT_MUTED))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.algo_doc_modal_op_id = None;
                                            cx.notify();
                                        }),
                                    )
                                    .child("✕"),
                            ),
                    )
                    .child(body)
                    .child(
                        div()
                            .px(px(14.))
                            .py(px(8.))
                            .bg(c(BG_CONTROL))
                            .border_t_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("Press Esc or click outside to close"),
                            )
                            .child(
                                div()
                                    .id("algo-doc-select-op")
                                    .px(px(9.))
                                    .py(px(3.5))
                                    .rounded(px(5.))
                                    .bg(c(ACCENT_BLUE))
                                    .hover(|s| s.bg(c(0x3b82f6)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            if let Some(e) = this
                                                .op_catalog
                                                .catalog(None, None)
                                                .into_iter()
                                                .find(|x| x.descriptor.id == select_id)
                                            {
                                                this.active_op_inspector_id = Some(select_id.clone());
                                                this.active_op_params =
                                                    seis_ops::ParamMap::defaults_for(
                                                        &e.descriptor.params,
                                                    );
                                            }
                                            this.algo_doc_modal_op_id = None;
                                            this.cmd_palette_open = false;
                                            this.ribbon_tab = crate::state::RibbonTab::Attributes;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Configure in Catalog →"),
                            ),
                    ),
            )
            .into_any_element()
    }
}
