use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use seis_ops::{
    CancelToken, ExecContext, JobClass, LogLevel, OpError, OperatorId, OutputStorage,
    PROGRESS_INDETERMINATE, PROGRESS_MAX_BPS, PreviewEvent, ProgressReporter, ProgressSink,
    ProgressUpdate,
};

use crate::operator::{Operator, OperatorRequest};
use crate::workspace::{WorkspaceDelta, WorkspaceReadView};

const MAX_RECENT_JOBS: usize = 12;
const MAX_LOGS_PER_JOB: usize = 64;

/// Unique handle identifying a background job scheduled through [`JobManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JobId(pub u64);

/// Originator of a job (used for provenance, canvas HUD cues, and MCP reply routing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobOrigin {
    UserUi,
    Agent {
        actor: String,
        req_id: u64,
        tool_name: String,
    },
}

/// Lifecycle state of a job tracked by [`JobManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobStatus {
    Queued,
    Preparing,
    Running,
    Succeeded,
    Cancelled,
    Failed(String),
}

impl JobStatus {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded | Self::Cancelled | Self::Failed(_))
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Preparing | Self::Running)
    }
}

/// Snapshot of a job rendered by GPUI's footer bar and expandable Jobs Popover.
#[derive(Debug, Clone)]
pub struct JobRecord {
    pub id: JobId,
    pub label: String,
    pub operator_id: OperatorId,
    pub job_class: JobClass,
    pub origin: JobOrigin,
    pub status: JobStatus,
    pub stage: String,
    /// Fixed-point basis points `0..=10_000`, or `PROGRESS_INDETERMINATE`.
    pub bps: u32,
    pub rate_label: Option<String>,
    pub queued_at: Instant,
    pub started_at: Option<Instant>,
    pub finished_at: Option<Instant>,
    pub logs: Vec<(LogLevel, String)>,
}

impl JobRecord {
    pub fn elapsed_secs(&self) -> f32 {
        let start = self.started_at.unwrap_or(self.queued_at);
        match self.finished_at {
            Some(end) => end.saturating_duration_since(start).as_secs_f32(),
            None => start.elapsed().as_secs_f32(),
        }
    }

    pub fn percent_u32(&self) -> Option<u32> {
        if self.bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((self.bps.min(PROGRESS_MAX_BPS) + 50) / 100)
        }
    }

    pub fn fraction(&self) -> Option<f32> {
        if self.bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((self.bps.min(PROGRESS_MAX_BPS) as f32) / (PROGRESS_MAX_BPS as f32))
        }
    }
}

/// Reactive event stream pushed from [`JobManager`] to GPUI's foreground async receiver.
pub enum JobEvent {
    StateChanged {
        id: JobId,
        status: JobStatus,
        stage: String,
    },
    Progress {
        id: JobId,
        update: ProgressUpdate,
    },
    Preview {
        id: JobId,
        event: PreviewEvent,
    },
    Finished {
        id: JobId,
        origin: JobOrigin,
        result: Result<WorkspaceDelta, OpError>,
    },
}

type JobWorkFn = Box<dyn FnOnce(&ExecContext) -> Result<WorkspaceDelta, OpError> + Send + 'static>;

struct QueuedTask {
    id: JobId,
    label: String,
    job_class: JobClass,
    origin: JobOrigin,
    cancel: CancelToken,
    storage: OutputStorage,
    work: JobWorkFn,
}

struct LaneState {
    max_concurrent: usize,
    running: usize,
    queue: VecDeque<QueuedTask>,
}

impl LaneState {
    fn new(max_concurrent: usize) -> Self {
        Self {
            max_concurrent: max_concurrent.max(1),
            running: 0,
            queue: VecDeque::new(),
        }
    }
}

struct ManagerState {
    lanes: HashMap<JobClass, LaneState>,
    records: HashMap<JobId, JobRecord>,
    cancels: HashMap<JobId, CancelToken>,
    order: VecDeque<JobId>,
}

struct ChannelProgressSink {
    job_id: JobId,
    state: Arc<Mutex<ManagerState>>,
    tx: async_channel::Sender<JobEvent>,
}

impl ProgressSink for ChannelProgressSink {
    fn on_progress(&self, update: ProgressUpdate) {
        if let Ok(mut st) = self.state.lock()
            && let Some(rec) = st.records.get_mut(&self.job_id)
        {
            rec.bps = update.bps;
            if !update.stage.is_empty() {
                rec.stage = update.stage.clone();
            }
            if update.rate_label.is_some() {
                rec.rate_label = update.rate_label.clone();
            }
        }
        let _ = self.tx.try_send(JobEvent::Progress {
            id: self.job_id,
            update,
        });
    }

    fn on_preview(&self, event: PreviewEvent) {
        if let PreviewEvent::LogLine { level, ref text } = event
            && let Ok(mut st) = self.state.lock()
            && let Some(rec) = st.records.get_mut(&self.job_id)
        {
            if rec.logs.len() >= MAX_LOGS_PER_JOB {
                rec.logs.remove(0);
            }
            rec.logs.push((level, text.clone()));
        }
        let _ = self.tx.try_send(JobEvent::Preview {
            id: self.job_id,
            event,
        });
    }
}

/// Multi-lane panic-safe background job scheduler unifying human UI actions and autonomous MCP
/// agent compute requests with cooperative cancellation, hierarchical progress, and live previews.
#[derive(Clone)]
pub struct JobManager {
    state: Arc<Mutex<ManagerState>>,
    next_id: Arc<AtomicU64>,
    event_tx: async_channel::Sender<JobEvent>,
}

impl JobManager {
    /// Construct a new [`JobManager`] and its paired reactive [`JobEvent`] receiver.
    pub fn new() -> (Self, async_channel::Receiver<JobEvent>) {
        let (event_tx, event_rx) = async_channel::bounded::<JobEvent>(256);
        let mut lanes = HashMap::new();
        lanes.insert(JobClass::ComputeHeavy, LaneState::new(1));
        lanes.insert(JobClass::InteractiveFast, LaneState::new(3));
        lanes.insert(JobClass::IoStreaming, LaneState::new(1));
        let mgr = Self {
            state: Arc::new(Mutex::new(ManagerState {
                lanes,
                records: HashMap::new(),
                cancels: HashMap::new(),
                order: VecDeque::new(),
            })),
            next_id: Arc::new(AtomicU64::new(1)),
            event_tx,
        };
        (mgr, event_rx)
    }

    /// Validate, plan, and submit any Tier-1/Tier-2 [`Operator`] to its scheduled lane.
    pub fn submit_operator(
        &self,
        op: Arc<dyn Operator>,
        req: OperatorRequest,
        ws: WorkspaceReadView,
        storage: OutputStorage,
        origin: JobOrigin,
        label_override: Option<String>,
    ) -> Result<(JobId, CancelToken), OpError> {
        op.validate(&req, &ws)?;
        let plan = op.plan(&req, &ws)?;
        let desc = op.descriptor().clone();
        let label = label_override.unwrap_or_else(|| {
            if !plan.summary.is_empty() {
                desc.name.clone()
            } else {
                desc.name.clone()
            }
        });
        let op_id = desc.id.clone();
        let job_class = desc.job_class;

        let work: JobWorkFn = Box::new(move |ctx| op.execute(&req, &ws, ctx));
        Ok(self.submit_raw(op_id, label, job_class, origin, storage, work))
    }

    /// Submit a custom closure producing a [`WorkspaceDelta`] onto any scheduling lane
    /// (shares identical cancellation, progress bar, popover visibility, and panic safety).
    pub fn submit_closure<F>(
        &self,
        operator_id: impl Into<OperatorId>,
        label: impl Into<String>,
        job_class: JobClass,
        origin: JobOrigin,
        storage: OutputStorage,
        f: F,
    ) -> (JobId, CancelToken)
    where
        F: FnOnce(&ExecContext) -> Result<WorkspaceDelta, OpError> + Send + 'static,
    {
        self.submit_raw(
            operator_id.into(),
            label.into(),
            job_class,
            origin,
            storage,
            Box::new(f),
        )
    }

    fn submit_raw(
        &self,
        operator_id: OperatorId,
        label: String,
        job_class: JobClass,
        origin: JobOrigin,
        storage: OutputStorage,
        work: JobWorkFn,
    ) -> (JobId, CancelToken) {
        let id = JobId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let cancel = CancelToken::new();
        let now = Instant::now();
        let rec = JobRecord {
            id,
            label: label.clone(),
            operator_id,
            job_class,
            origin: origin.clone(),
            status: JobStatus::Queued,
            stage: "Queued".into(),
            bps: PROGRESS_INDETERMINATE,
            rate_label: None,
            queued_at: now,
            started_at: None,
            finished_at: None,
            logs: Vec::new(),
        };
        let task = QueuedTask {
            id,
            label,
            job_class,
            origin,
            cancel: cancel.clone(),
            storage,
            work,
        };

        let to_spawn = {
            let mut st = self.state.lock().expect("JobManager state poisoned");
            st.records.insert(id, rec);
            st.cancels.insert(id, cancel.clone());
            st.order.push_back(id);
            let lane = st
                .lanes
                .entry(job_class)
                .or_insert_with(|| LaneState::new(1));
            lane.queue.push_back(task);
            Self::pop_ready_locked(&mut st, job_class)
        };

        let _ = self.event_tx.try_send(JobEvent::StateChanged {
            id,
            status: JobStatus::Queued,
            stage: "Queued".into(),
        });

        if let Some(ready) = to_spawn {
            self.spawn_task(ready);
        }
        (id, cancel)
    }

    fn pop_ready_locked(st: &mut ManagerState, class: JobClass) -> Option<QueuedTask> {
        let lane = st.lanes.get_mut(&class)?;
        while lane.running < lane.max_concurrent {
            let task = lane.queue.pop_front()?;
            if task.cancel.is_cancelled() {
                if let Some(rec) = st.records.get_mut(&task.id) {
                    rec.status = JobStatus::Cancelled;
                    rec.stage = "Cancelled".into();
                    rec.finished_at = Some(Instant::now());
                }
                continue;
            }
            lane.running += 1;
            if let Some(rec) = st.records.get_mut(&task.id) {
                rec.status = JobStatus::Running;
                rec.stage = task.label.clone();
                rec.started_at = Some(Instant::now());
            }
            return Some(task);
        }
        None
    }

    fn spawn_task(&self, task: QueuedTask) {
        let mgr = self.clone();
        let id = task.id;
        let class = task.job_class;
        let origin = task.origin.clone();
        let stage_init = task.label.clone();

        let _ = self.event_tx.try_send(JobEvent::StateChanged {
            id,
            status: JobStatus::Running,
            stage: stage_init,
        });

        let sink = Arc::new(ChannelProgressSink {
            job_id: id,
            state: Arc::clone(&self.state),
            tx: self.event_tx.clone(),
        });
        let reporter = ProgressReporter::new(Some(sink));
        let ctx = ExecContext::new(task.cancel.clone(), reporter, task.storage);

        let origin_worker = origin.clone();
        let spawn_res = thread::Builder::new()
            .name(format!("seis-job-{}", id.0))
            .spawn(move || {
                let outcome = match catch_unwind(AssertUnwindSafe(|| (task.work)(&ctx))) {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown panic payload".to_string()
                        };
                        Err(OpError::Panic(msg))
                    }
                };
                mgr.complete_task(id, class, origin_worker, outcome);
            });

        if let Err(e) = spawn_res {
            self.complete_task(
                id,
                class,
                origin,
                Err(OpError::Io(format!("Failed spawning job worker: {e}"))),
            );
        }
    }

    fn complete_task(
        &self,
        id: JobId,
        class: JobClass,
        origin: JobOrigin,
        outcome: Result<WorkspaceDelta, OpError>,
    ) {
        let (final_status, final_stage, next_task) = {
            let mut st = self.state.lock().expect("JobManager state poisoned");
            if let Some(lane) = st.lanes.get_mut(&class) {
                lane.running = lane.running.saturating_sub(1);
            }
            st.cancels.remove(&id);
            let (status, stage) = match &outcome {
                Ok(_) => (JobStatus::Succeeded, "Done".to_string()),
                Err(OpError::Cancelled) => (JobStatus::Cancelled, "Cancelled".to_string()),
                Err(e) => (JobStatus::Failed(e.to_string()), "Failed".to_string()),
            };
            if let Some(rec) = st.records.get_mut(&id) {
                rec.status = status.clone();
                rec.stage = stage.clone();
                if matches!(status, JobStatus::Succeeded) {
                    rec.bps = PROGRESS_MAX_BPS;
                }
                rec.finished_at = Some(Instant::now());
            }
            Self::prune_finished_locked(&mut st);
            let next = Self::pop_ready_locked(&mut st, class);
            (status, stage, next)
        };

        let _ = self.event_tx.send_blocking(JobEvent::StateChanged {
            id,
            status: final_status,
            stage: final_stage,
        });
        let _ = self.event_tx.send_blocking(JobEvent::Finished {
            id,
            origin,
            result: outcome,
        });

        if let Some(ready) = next_task {
            self.spawn_task(ready);
        }
    }

    fn prune_finished_locked(st: &mut ManagerState) {
        let finished_ids: Vec<JobId> = st
            .order
            .iter()
            .copied()
            .filter(|id| st.records.get(id).is_some_and(|r| r.status.is_terminal()))
            .collect();
        if finished_ids.len() > MAX_RECENT_JOBS {
            let remove_n = finished_ids.len() - MAX_RECENT_JOBS;
            for old_id in finished_ids.into_iter().take(remove_n) {
                st.records.remove(&old_id);
                st.order.retain(|&x| x != old_id);
            }
        }
    }

    /// Cancel a specific queued or running job.
    pub fn cancel(&self, id: JobId) -> bool {
        let maybe_queued = {
            let mut st = self.state.lock().expect("JobManager state poisoned");
            if let Some(tok) = st.cancels.get(&id) {
                tok.cancel();
            } else {
                return false;
            }
            // If still waiting in a queue, remove it immediately so the UI & MCP unblock right away.
            let mut removed: Option<QueuedTask> = None;
            for lane in st.lanes.values_mut() {
                if let Some(pos) = lane.queue.iter().position(|t| t.id == id) {
                    removed = lane.queue.remove(pos);
                    break;
                }
            }
            if let Some(ref task) = removed {
                st.cancels.remove(&id);
                if let Some(rec) = st.records.get_mut(&task.id) {
                    rec.status = JobStatus::Cancelled;
                    rec.stage = "Cancelled".into();
                    rec.finished_at = Some(Instant::now());
                }
                Self::prune_finished_locked(&mut st);
            }
            removed
        };

        if let Some(task) = maybe_queued {
            let _ = self.event_tx.try_send(JobEvent::StateChanged {
                id: task.id,
                status: JobStatus::Cancelled,
                stage: "Cancelled".into(),
            });
            let _ = self.event_tx.try_send(JobEvent::Finished {
                id: task.id,
                origin: task.origin,
                result: Err(OpError::Cancelled),
            });
        }
        true
    }

    /// Cancel every queued and running job (invoked during graceful desktop shutdown).
    pub fn cancel_all(&self) {
        let ids: Vec<JobId> = {
            let st = self.state.lock().expect("JobManager state poisoned");
            st.cancels.keys().copied().collect()
        };
        for id in ids {
            self.cancel(id);
        }
    }

    /// Snapshot of all active, queued, and recent jobs (newest first).
    pub fn snapshot(&self) -> Vec<JobRecord> {
        let st = self.state.lock().expect("JobManager state poisoned");
        st.order
            .iter()
            .rev()
            .filter_map(|id| st.records.get(id).cloned())
            .collect()
    }

    /// Primary active (or oldest queued) job to feature in the compact footer progress bar,
    /// along with the count of other active/queued jobs (`extra_pending`).
    pub fn footer_summary(&self) -> Option<(JobRecord, usize)> {
        let st = self.state.lock().expect("JobManager state poisoned");
        let mut active: Vec<&JobRecord> = Vec::new();
        let mut queued: Vec<&JobRecord> = Vec::new();
        for id in &st.order {
            if let Some(r) = st.records.get(id) {
                if r.status.is_active() {
                    active.push(r);
                } else if r.status == JobStatus::Queued {
                    queued.push(r);
                }
            }
        }
        let total = active.len() + queued.len();
        let primary = active.first().or_else(|| queued.first()).copied()?;
        Some((primary.clone(), total.saturating_sub(1)))
    }

    pub fn has_pending_jobs(&self) -> bool {
        let st = self.state.lock().expect("JobManager state poisoned");
        st.records
            .values()
            .any(|r| r.status.is_active() || r.status == JobStatus::Queued)
    }

    pub fn active_and_queued_count(&self) -> usize {
        let st = self.state.lock().expect("JobManager state poisoned");
        st.records
            .values()
            .filter(|r| r.status.is_active() || r.status == JobStatus::Queued)
            .count()
    }
}
