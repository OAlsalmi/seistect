use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use seis_core::{Grid2D, SliceAxis, SliceData};
use seis_io::DEFAULT_BRICK_DIM;
use serde::{Deserialize, Serialize};

use crate::error::OpError;

/// Sentinel basis-point value indicating indeterminate progress (total work unknown).
pub const PROGRESS_INDETERMINATE: u32 = u32::MAX;
/// Fixed-point maximum (10_000 bps = 100.00%).
pub const PROGRESS_MAX_BPS: u32 = 10_000;
/// Minimum interval between progress sink notifications (ms) to keep UI smooth (~30 Hz).
const PROGRESS_THROTTLE_MS: u64 = 33;

/// ABI-safe cooperative cancellation token.
///
/// Backed by `Arc<AtomicU32>` (`0 = running`, non-zero = cancelled) so its raw pointer
/// can be passed directly across C-ABI v3 into Mojo/C inner loops with ~1 ns check overhead.
#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicU32>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicU32::new(0)),
        }
    }

    /// Signal cancellation to all workers, nested scopes, and native plugins sharing this token.
    #[inline]
    pub fn cancel(&self) {
        self.flag.store(1, Ordering::Release);
    }

    /// Returns `true` if cancellation has been requested.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire) != 0
    }

    /// Ergonomic early-exit guard for Rust loops (`ctx.cancel.check()?;`).
    #[inline]
    pub fn check(&self) -> Result<(), OpError> {
        if self.is_cancelled() {
            Err(OpError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Raw pointer valid for the lifetime of this `CancelToken` (for C-ABI v3 `CExecContext`).
    #[inline]
    pub fn as_raw_ptr(&self) -> *const u32 {
        Arc::as_ptr(&self.flag) as *const u32
    }

    /// Underlying atomic handle for sharing with external listeners.
    pub fn raw_atomic(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.flag)
    }
}

/// Severity level for structured operator log messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Debug,
    Info,
    Warning,
    Error,
}

/// Optional live visual feedback pushed by long iterative operators while still running
/// (never mutates authoritative workspace state until the final `WorkspaceDelta` commits).
#[derive(Debug, Clone)]
pub enum PreviewEvent {
    StageMessage(String),
    CanvasRoi {
        label: String,
        roi: ([usize; 3], [usize; 3]),
    },
    IntermediateGrid2D {
        target_name: String,
        grid: Grid2D,
    },
    IntermediateSlice {
        axis: SliceAxis,
        index: usize,
        slice: SliceData,
    },
    LogLine {
        level: LogLevel,
        text: String,
    },
}

/// Snapshot of current job progress delivered to UI / job managers at throttled intervals.
#[derive(Debug, Clone)]
pub struct ProgressUpdate {
    /// Fixed-point basis points `0..=10_000`, or `PROGRESS_INDETERMINATE`.
    pub bps: u32,
    pub stage: String,
    pub done_units: u64,
    pub total_units: u64,
    pub rate_label: Option<String>,
    pub elapsed_secs: f32,
}

impl ProgressUpdate {
    pub fn fraction(&self) -> Option<f32> {
        if self.bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((self.bps.min(PROGRESS_MAX_BPS) as f32) / (PROGRESS_MAX_BPS as f32))
        }
    }

    pub fn percent_u32(&self) -> Option<u32> {
        if self.bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((self.bps.min(PROGRESS_MAX_BPS) + 50) / 100)
        }
    }
}

/// Receiver for throttled progress updates and live preview events.
pub trait ProgressSink: Send + Sync {
    fn on_progress(&self, update: ProgressUpdate);
    fn on_preview(&self, _event: PreviewEvent) {}
}

struct ProgressCore {
    bps: Arc<AtomicU32>,
    stage: Mutex<String>,
    rate_label: Mutex<Option<String>>,
    done_units: AtomicU64,
    total_units: AtomicU64,
    started_at: Instant,
    last_emit_ms: AtomicU64,
    sink: Option<Arc<dyn ProgressSink>>,
}

/// Lock-free, hierarchical progress & preview reporter shared between Rust workers,
/// Mojo/C ABI v3 callbacks, and GPUI's footer/popover job views.
#[derive(Clone)]
pub struct ProgressReporter {
    core: Arc<ProgressCore>,
}

impl Default for ProgressReporter {
    fn default() -> Self {
        Self::new(None)
    }
}

impl ProgressReporter {
    pub fn new(sink: Option<Arc<dyn ProgressSink>>) -> Self {
        Self {
            core: Arc::new(ProgressCore {
                bps: Arc::new(AtomicU32::new(PROGRESS_INDETERMINATE)),
                stage: Mutex::new(String::new()),
                rate_label: Mutex::new(None),
                done_units: AtomicU64::new(0),
                total_units: AtomicU64::new(0),
                started_at: Instant::now(),
                last_emit_ms: AtomicU64::new(0),
                sink,
            }),
        }
    }

    pub fn bps_atomic(&self) -> Arc<AtomicU32> {
        Arc::clone(&self.core.bps)
    }

    pub fn bps(&self) -> u32 {
        self.core.bps.load(Ordering::Relaxed)
    }

    pub fn fraction(&self) -> Option<f32> {
        let bps = self.bps();
        if bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((bps.min(PROGRESS_MAX_BPS) as f32) / (PROGRESS_MAX_BPS as f32))
        }
    }

    pub fn percent_u32(&self) -> Option<u32> {
        let bps = self.bps();
        if bps == PROGRESS_INDETERMINATE {
            None
        } else {
            Some((bps.min(PROGRESS_MAX_BPS) + 50) / 100)
        }
    }

    pub fn stage_text(&self) -> String {
        self.core
            .stage
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn snapshot(&self) -> ProgressUpdate {
        ProgressUpdate {
            bps: self.bps(),
            stage: self.stage_text(),
            done_units: self.core.done_units.load(Ordering::Relaxed),
            total_units: self.core.total_units.load(Ordering::Relaxed),
            rate_label: self.core.rate_label.lock().ok().and_then(|g| g.clone()),
            elapsed_secs: self.core.started_at.elapsed().as_secs_f32(),
        }
    }

    pub fn set_indeterminate(&self, stage: impl Into<String>) {
        self.core
            .bps
            .store(PROGRESS_INDETERMINATE, Ordering::Relaxed);
        if let Ok(mut g) = self.core.stage.lock() {
            *g = stage.into();
        }
        self.maybe_emit(true);
    }

    pub fn set_fraction(&self, frac: f32, stage: Option<&str>) {
        let clamped = frac.clamp(0.0, 1.0);
        let bps = (clamped * PROGRESS_MAX_BPS as f32).round() as u32;
        self.core.bps.store(bps, Ordering::Relaxed);
        let stage_changed = if let Some(s) = stage {
            if let Ok(mut g) = self.core.stage.lock() {
                if *g != s {
                    *g = s.to_string();
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        let force = stage_changed || bps == 0 || bps >= PROGRESS_MAX_BPS;
        self.maybe_emit(force);
    }

    pub fn set_units(&self, done: u64, total: u64, stage: Option<&str>, rate: Option<String>) {
        self.core.done_units.store(done, Ordering::Relaxed);
        self.core.total_units.store(total, Ordering::Relaxed);
        if let Some(r) = rate
            && let Ok(mut g) = self.core.rate_label.lock()
        {
            *g = Some(r);
        }
        let frac = if total == 0 {
            1.0
        } else {
            (done as f64 / total as f64).clamp(0.0, 1.0) as f32
        };
        self.set_fraction(frac, stage);
    }

    /// Create a weighted sub-scope mapping local progress `[0.0, 1.0]` into `[start_frac, end_frac]`.
    pub fn sub_scope(&self, start_frac: f32, end_frac: f32, stage: impl Into<String>) -> ProgressScope {
        let start = start_frac.clamp(0.0, 1.0);
        let end = end_frac.clamp(start, 1.0);
        let stage_str = stage.into();
        if !stage_str.is_empty() {
            self.set_fraction(start, Some(&stage_str));
        }
        ProgressScope {
            reporter: self.clone(),
            start_frac: start,
            end_frac: end,
            stage: stage_str,
        }
    }

    pub fn emit_preview(&self, event: PreviewEvent) {
        if let Some(ref sink) = self.core.sink {
            sink.on_preview(event);
        }
    }

    pub fn emit_log(&self, level: LogLevel, text: impl Into<String>) {
        self.emit_preview(PreviewEvent::LogLine {
            level,
            text: text.into(),
        });
    }

    fn maybe_emit(&self, force: bool) {
        let Some(ref sink) = self.core.sink else {
            return;
        };
        let now_ms = self.core.started_at.elapsed().as_millis() as u64;
        let prev = self.core.last_emit_ms.load(Ordering::Relaxed);
        if !force && now_ms.saturating_sub(prev) < PROGRESS_THROTTLE_MS {
            return;
        }
        if force
            || self
                .core
                .last_emit_ms
                .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            if force {
                self.core.last_emit_ms.store(now_ms, Ordering::Relaxed);
            }
            sink.on_progress(self.snapshot());
        }
    }
}

/// Composable weighted child progress window `[start_frac, end_frac]`.
#[derive(Clone)]
pub struct ProgressScope {
    reporter: ProgressReporter,
    start_frac: f32,
    end_frac: f32,
    stage: String,
}

impl ProgressScope {
    pub fn root(reporter: ProgressReporter, stage: impl Into<String>) -> Self {
        Self {
            reporter,
            start_frac: 0.0,
            end_frac: 1.0,
            stage: stage.into(),
        }
    }

    pub fn reporter(&self) -> &ProgressReporter {
        &self.reporter
    }

    pub fn stage(&self) -> &str {
        &self.stage
    }

    #[inline]
    fn map_local(&self, local_frac: f32) -> f32 {
        let t = local_frac.clamp(0.0, 1.0);
        self.start_frac + (self.end_frac - self.start_frac) * t
    }

    pub fn set_fraction(&self, local_frac: f32) {
        let st = if self.stage.is_empty() {
            None
        } else {
            Some(self.stage.as_str())
        };
        self.reporter.set_fraction(self.map_local(local_frac), st);
    }

    pub fn set_fraction_labeled(&self, local_frac: f32, stage: &str) {
        self.reporter
            .set_fraction(self.map_local(local_frac), Some(stage));
    }

    pub fn set_units(&self, done: u64, total: u64) {
        let local = if total == 0 {
            1.0
        } else {
            (done as f64 / total as f64).clamp(0.0, 1.0) as f32
        };
        self.reporter.core.done_units.store(done, Ordering::Relaxed);
        self.reporter
            .core
            .total_units
            .store(total, Ordering::Relaxed);
        self.set_fraction(local);
    }

    pub fn set_units_labeled(&self, done: u64, total: u64, stage: Option<&str>, rate: Option<String>) {
        if let Some(r) = rate
            && let Ok(mut g) = self.reporter.core.rate_label.lock()
        {
            *g = Some(r);
        }
        self.reporter.core.done_units.store(done, Ordering::Relaxed);
        self.reporter
            .core
            .total_units
            .store(total, Ordering::Relaxed);
        let local = if total == 0 {
            1.0
        } else {
            (done as f64 / total as f64).clamp(0.0, 1.0) as f32
        };
        let lbl = stage.or_else(|| {
            if self.stage.is_empty() {
                None
            } else {
                Some(self.stage.as_str())
            }
        });
        self.reporter.set_fraction(self.map_local(local), lbl);
    }

    /// Create a nested child scope inside this scope.
    pub fn sub_scope(&self, sub_start: f32, sub_end: f32, stage: impl Into<String>) -> Self {
        let s = self.map_local(sub_start);
        let e = self.map_local(sub_end.max(sub_start));
        let st = stage.into();
        if !st.is_empty() {
            self.reporter.set_fraction(s, Some(&st));
        }
        Self {
            reporter: self.reporter.clone(),
            start_frac: s,
            end_frac: e,
            stage: st,
        }
    }

    pub fn finish(&self) {
        self.set_fraction(1.0);
    }
}

/// Lightweight read-only execution context passed into every `BrickKernel` or `GridKernel2D` call.
pub struct KernelCtx<'a> {
    pub cancel: &'a CancelToken,
    pub progress: &'a ProgressScope,
    /// Sample spacing `[d_il_m, d_xl_m, dt_ms]`.
    pub spacing: [f32; 3],
}

impl<'a> KernelCtx<'a> {
    #[inline]
    pub fn dt_ms(&self) -> f32 {
        self.spacing[2]
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    #[inline]
    pub fn check_cancelled(&self) -> Result<(), OpError> {
        self.cancel.check()
    }
}

/// Target storage policy for derived 3D volumes emitted by an operator.
#[derive(Debug, Clone)]
pub enum OutputStorage {
    /// Keep outputs in heap RAM (`InMemoryVolume`) — ideal for headless tests & tiny volumes.
    InMemory,
    /// Stream outputs directly to `64³` LZ4 `.sbrk` files inside `dir`.
    BrickedDir { dir: PathBuf, brick_dim: usize },
}

impl Default for OutputStorage {
    fn default() -> Self {
        Self::InMemory
    }
}

impl OutputStorage {
    pub fn bricked(dir: impl Into<PathBuf>) -> Self {
        Self::BrickedDir {
            dir: dir.into(),
            brick_dim: DEFAULT_BRICK_DIM,
        }
    }
}

/// Full execution context supplied to every `Operator::execute(...)` invocation.
#[derive(Clone)]
pub struct ExecContext {
    pub cancel: CancelToken,
    pub progress: ProgressReporter,
    pub storage: OutputStorage,
}

impl Default for ExecContext {
    fn default() -> Self {
        Self {
            cancel: CancelToken::new(),
            progress: ProgressReporter::default(),
            storage: OutputStorage::InMemory,
        }
    }
}

impl ExecContext {
    pub fn new(cancel: CancelToken, progress: ProgressReporter, storage: OutputStorage) -> Self {
        Self {
            cancel,
            progress,
            storage,
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    #[inline]
    pub fn check_cancelled(&self) -> Result<(), OpError> {
        self.cancel.check()
    }

    pub fn scope(&self, start_frac: f32, end_frac: f32, stage: impl Into<String>) -> ProgressScope {
        self.progress.sub_scope(start_frac, end_frac, stage)
    }

    pub fn preview(&self, event: PreviewEvent) {
        self.progress.emit_preview(event);
    }

    pub fn log(&self, level: LogLevel, msg: impl Into<String>) {
        self.progress.emit_log(level, msg);
    }
}
