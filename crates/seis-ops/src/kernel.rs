use std::any::Any;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use seis_core::{
    BrickLayout, ColormapPreset, FaultMask2DView, Grid2DView, Grid2DViewMut, SliceAxis,
    SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick,
};
use seis_io::{BrickedVolume, BrickedVolumeWriter, InMemoryVolume, VolumeRole, VolumeStore};
use serde::{Deserialize, Serialize};

use crate::context::{
    CancelToken, ExecContext, KernelCtx, OutputStorage, ProgressReporter, ProgressScope,
};
use crate::error::OpError;
use crate::schema::{
    BackendKind, ExecutionHint, OperatorDescriptor, ParamMap, PortKind,
};

/// Spatial / vertical tile scheduling pattern declared by a [`BrickKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TilePattern {
    /// Zero halo; arbitrary brick tiling.
    Pointwise,
    /// 3D halo stencil; runtime fetches `(il±il_pad, xl±xl_pad, z±z_pad)` and trims outputs.
    Stencil3D {
        il_pad: usize,
        xl_pad: usize,
        z_pad: usize,
    },
    /// Full vertical trace required (FFT, Hilbert, Bandpass, GSD, RAI);
    /// runtime streams `(brick_dim × brick_dim × n_z)` columns so traces are never split vertically.
    TraceColumn { il_pad: usize, xl_pad: usize },
}

impl TilePattern {
    pub fn from_hint(hint: ExecutionHint) -> Self {
        match hint {
            ExecutionHint::Pointwise => Self::Pointwise,
            ExecutionHint::Stencil3D {
                il_pad,
                xl_pad,
                z_pad,
            } => Self::Stencil3D {
                il_pad,
                xl_pad,
                z_pad,
            },
            ExecutionHint::TraceColumn { il_pad, xl_pad } => Self::TraceColumn { il_pad, xl_pad },
            ExecutionHint::Surface2D | ExecutionHint::GlobalVolume => Self::Pointwise,
        }
    }

    pub fn pads(self) -> (usize, usize, usize) {
        match self {
            Self::Pointwise => (0, 0, 0),
            Self::Stencil3D {
                il_pad,
                xl_pad,
                z_pad,
            } => (il_pad, xl_pad, z_pad),
            Self::TraceColumn { il_pad, xl_pad } => (il_pad, xl_pad, 0),
        }
    }

    pub fn needs_full_z(self) -> bool {
        matches!(self, Self::TraceColumn { .. })
    }
}

/// Hint preventing Rayon + Mojo thread oversubscription during tiled streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelismHint {
    /// Kernel already saturates CPU/GPU internally (Rayon / Mojo `parallelize` / wgpu).
    /// Runtime streams tiles sequentially with 1-tile lookahead I/O prefetch (bounded RAM).
    IntraTileParallel,
    /// Kernel is single-threaded per tile; runtime may parallelize across tile batches.
    TileParallel,
}

/// Zero-copy borrowed read view over a contiguous `[il][xl][z]` `f32` seismic brick.
#[derive(Debug, Clone, Copy)]
pub struct BrickView<'a> {
    pub layout: BrickLayout,
    pub data: &'a [f32],
}

impl<'a> BrickView<'a> {
    pub fn from_brick(brick: &'a VolumeBrick) -> Self {
        Self {
            layout: brick.layout,
            data: &brick.data,
        }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize, z: usize) -> f32 {
        self.data[self.layout.offset(il, xl, z)]
    }

    #[inline]
    pub fn trace(&self, il: usize, xl: usize) -> &'a [f32] {
        let start = self.layout.offset(il, xl, 0);
        &self.data[start..start + self.layout.n_z]
    }

    pub fn to_owned_brick(&self) -> VolumeBrick {
        VolumeBrick {
            layout: self.layout,
            data: self.data.to_vec(),
        }
    }
}

/// Zero-copy borrowed mutable view over a contiguous `[il][xl][z]` `f32` output brick.
#[derive(Debug)]
pub struct BrickViewMut<'a> {
    pub layout: BrickLayout,
    pub data: &'a mut [f32],
}

impl<'a> BrickViewMut<'a> {
    pub fn from_brick(brick: &'a mut VolumeBrick) -> Self {
        Self {
            layout: brick.layout,
            data: &mut brick.data,
        }
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, z: usize, v: f32) {
        let idx = self.layout.offset(il, xl, z);
        self.data[idx] = v;
    }

    #[inline]
    pub fn trace_mut(&mut self, il: usize, xl: usize) -> &mut [f32] {
        let start = self.layout.offset(il, xl, 0);
        &mut self.data[start..start + self.layout.n_z]
    }
}

/// Shared metadata supertrait for all Tier-1 kernels (`BrickKernel` and `GridKernel2D`),
/// preventing method ambiguity between concrete traits and type-erased `dyn` wrappers.
pub trait KernelMeta: Send + Sync {
    fn descriptor(&self) -> &OperatorDescriptor;

    fn backend_kind(&self) -> BackendKind {
        BackendKind::RustCpu
    }

    fn backend_label(&self) -> &str {
        self.backend_kind().label()
    }
}

/// Tier 1A Data-Parallel 3D Volume Compute Primitive.
///
/// Implement this trait once (in Rust, wgpu, or via the Mojo ABI v3 adapter) to automatically
/// support minimal-halo interactive 2D/3D slicing, multi-input / multi-output out-of-core `.sbrk`
/// streaming, cooperative cancellation, scoped progress reporting, DAG fusion, and verification.
pub trait BrickKernel: KernelMeta + 'static {
    /// Immutable prepared state shared across all tiles in a run (e.g. FFT plans, filter weights,
    /// wgpu bind groups, or Mojo opaque prepare handle).
    type Prepared: Send + Sync + 'static;

    fn tile_pattern(&self, _params: &ParamMap) -> TilePattern {
        TilePattern::from_hint(self.descriptor().execution)
    }

    fn parallelism(&self) -> ParallelismHint {
        ParallelismHint::IntraTileParallel
    }

    fn validate(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<(), OpError> {
        let _ = params.resolve_against(&self.descriptor().params)?;
        Ok(())
    }

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError>;

    /// Pure tile evaluation over N input bricks -> M output bricks sharing identical halo layout.
    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError>;
}

/// Type-erased object-safe wrapper for storing any [`BrickKernel`] in [`crate::OperatorRegistry`].
pub trait DynBrickKernel: KernelMeta {
    fn tile_pattern_erased(&self, params: &ParamMap) -> TilePattern;
    fn parallelism_erased(&self) -> ParallelismHint;
    fn validate_erased(&self, params: &ParamMap, survey: &SurvInfo) -> Result<(), OpError>;
    fn prepare_erased(
        &self,
        params: &ParamMap,
        survey: &SurvInfo,
    ) -> Result<Box<dyn Any + Send + Sync>, OpError>;
    fn eval_tile_erased(
        &self,
        prepared: &(dyn Any + Send + Sync),
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError>;
}

impl<K: BrickKernel> DynBrickKernel for K {
    fn tile_pattern_erased(&self, params: &ParamMap) -> TilePattern {
        BrickKernel::tile_pattern(self, params)
    }

    fn parallelism_erased(&self) -> ParallelismHint {
        BrickKernel::parallelism(self)
    }

    fn validate_erased(&self, params: &ParamMap, survey: &SurvInfo) -> Result<(), OpError> {
        BrickKernel::validate(self, params, survey)
    }

    fn prepare_erased(
        &self,
        params: &ParamMap,
        survey: &SurvInfo,
    ) -> Result<Box<dyn Any + Send + Sync>, OpError> {
        let state = BrickKernel::prepare(self, params, survey)?;
        Ok(Box::new(state))
    }

    fn eval_tile_erased(
        &self,
        prepared: &(dyn Any + Send + Sync),
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let state = prepared.downcast_ref::<K::Prepared>().ok_or_else(|| {
            OpError::BackendFault {
                backend: self.backend_label().to_string(),
                code: -1,
                message: "Prepared state type mismatch".into(),
            }
        })?;
        BrickKernel::eval_tile(self, state, inputs, outputs, ctx)
    }
}

/// Tier 1B Data-Parallel 2D Horizon / Surface Map Primitive.
pub trait GridKernel2D: KernelMeta + 'static {
    type Prepared: Send + Sync + 'static;

    fn validate(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<(), OpError> {
        let _ = params.resolve_against(&self.descriptor().params)?;
        Ok(())
    }

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError>;

    fn eval_grid(
        &self,
        prepared: &Self::Prepared,
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError>;
}

/// Type-erased object-safe wrapper for storing any [`GridKernel2D`] in [`crate::OperatorRegistry`].
pub trait DynGridKernel2D: KernelMeta {
    fn validate_erased(&self, params: &ParamMap, survey: &SurvInfo) -> Result<(), OpError>;
    fn prepare_erased(
        &self,
        params: &ParamMap,
        survey: &SurvInfo,
    ) -> Result<Box<dyn Any + Send + Sync>, OpError>;
    fn eval_grid_erased(
        &self,
        prepared: &(dyn Any + Send + Sync),
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError>;
}

impl<K: GridKernel2D> DynGridKernel2D for K {
    fn validate_erased(&self, params: &ParamMap, survey: &SurvInfo) -> Result<(), OpError> {
        GridKernel2D::validate(self, params, survey)
    }

    fn prepare_erased(
        &self,
        params: &ParamMap,
        survey: &SurvInfo,
    ) -> Result<Box<dyn Any + Send + Sync>, OpError> {
        let state = GridKernel2D::prepare(self, params, survey)?;
        Ok(Box::new(state))
    }

    fn eval_grid_erased(
        &self,
        prepared: &(dyn Any + Send + Sync),
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        let state = prepared.downcast_ref::<K::Prepared>().ok_or_else(|| {
            OpError::BackendFault {
                backend: self.backend_label().to_string(),
                code: -1,
                message: "Prepared 2D grid state type mismatch".into(),
            }
        })?;
        GridKernel2D::eval_grid(self, state, inputs, fault_mask, outputs, ctx)
    }
}

/// RAII guard around [`BrickedVolumeWriter`] guaranteeing that partial `.sbrk` temp files
/// are aborted cleanly on cancellation, error, or panic unless explicitly committed via `finish()`.
pub struct SbrkOutputGuard {
    writer: Option<BrickedVolumeWriter>,
    final_path: PathBuf,
}

impl SbrkOutputGuard {
    pub fn create(
        path: impl AsRef<Path>,
        survey: SurvInfo,
        brick_dim: usize,
    ) -> Result<Self, OpError> {
        let final_path = path.as_ref().to_path_buf();
        if let Some(parent) = final_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let writer = BrickedVolumeWriter::create(&final_path, survey, brick_dim)?;
        Ok(Self {
            writer: Some(writer),
            final_path,
        })
    }

    pub fn final_path(&self) -> &Path {
        &self.final_path
    }

    pub fn brick_counts(&self) -> (usize, usize, usize) {
        self.writer
            .as_ref()
            .map(BrickedVolumeWriter::brick_counts)
            .unwrap_or((0, 0, 0))
    }

    pub fn total_bricks(&self) -> usize {
        self.writer
            .as_ref()
            .map(BrickedVolumeWriter::total_bricks)
            .unwrap_or(0)
    }

    pub fn brick_sampling(&self, bi: usize, bx: usize, bz: usize) -> TrcKeyZSampling {
        self.writer
            .as_ref()
            .expect("SbrkOutputGuard active")
            .brick_sampling(bi, bx, bz)
    }

    pub fn write_brick(
        &mut self,
        bi: usize,
        bx: usize,
        bz: usize,
        brick: &VolumeBrick,
    ) -> Result<(), OpError> {
        let w = self
            .writer
            .as_mut()
            .ok_or_else(|| OpError::Io("SbrkOutputGuard already finalized".into()))?;
        w.write_brick(bi, bx, bz, brick)?;
        Ok(())
    }

    /// Build 2x/4x LOD pyramid, finalize `.sbrk` atomically, and return the opened `BrickedVolume`.
    pub fn finish(
        mut self,
        cancel: &CancelToken,
        scope: &ProgressScope,
    ) -> Result<BrickedVolume, OpError> {
        let w = self
            .writer
            .take()
            .ok_or_else(|| OpError::Io("SbrkOutputGuard already finalized".into()))?;
        let vol = w.finish_with_callbacks(
            || cancel.is_cancelled(),
            |done, total| scope.set_units(done, total),
        )?;
        scope.finish();
        Ok(vol)
    }

    pub fn abort(mut self) {
        if let Some(w) = self.writer.take() {
            w.abort();
        }
    }
}

impl Drop for SbrkOutputGuard {
    fn drop(&mut self) {
        if let Some(w) = self.writer.take() {
            w.abort();
        }
    }
}

/// Output volume produced by [`TiledBrickExecutor`].
pub struct StreamedVolumeOutput {
    pub port_key: String,
    pub name: String,
    pub role: VolumeRole,
    pub colormap: ColormapPreset,
    pub symmetric: bool,
    pub storage_label: String,
    pub provenance: String,
    pub store: Arc<dyn VolumeStore>,
    pub sbrk_path: Option<PathBuf>,
}

fn sanitize_filename(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('_');
    if trimmed.is_empty() {
        "op_vol".to_string()
    } else {
        trimmed.to_string()
    }
}

fn trim_sub_brick(
    src: &VolumeBrick,
    il_off: usize,
    xl_off: usize,
    z_off: usize,
    n_il: usize,
    n_xl: usize,
    n_z: usize,
) -> VolumeBrick {
    let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
    for i in 0..n_il {
        for x in 0..n_xl {
            let src_trc = src.trace(il_off + i, xl_off + x);
            let dst_trc = out.trace_mut(i, x);
            dst_trc.copy_from_slice(&src_trc[z_off..z_off + n_z]);
        }
    }
    out
}

/// Universal runtime executor for any [`DynBrickKernel`] (Rust, wgpu, or Mojo).
///
/// Handles:
/// - Minimal-halo live 2D/3D slice evaluation
/// - Multi-input / multi-output out-of-core `.sbrk` streaming with 1-tile I/O prefetch
/// - In-memory fast path for small surveys / headless tests
/// - Scoped progress, MVox/s telemetry, cooperative cancellation, and RAII `.sbrk` cleanup
pub struct TiledBrickExecutor;

impl TiledBrickExecutor {
    /// Evaluate a single 2D slice interactively using only the minimal halo sub-volume.
    pub fn eval_slice(
        kernel: &dyn DynBrickKernel,
        inputs: &[Arc<dyn VolumeStore>],
        params: &ParamMap,
        axis: SliceAxis,
        index: usize,
        cancel: &CancelToken,
    ) -> Result<SliceData, OpError> {
        let primary = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let survey = primary.survey();
        let resolved = params.resolve_against(&kernel.descriptor().params)?;
        kernel.validate_erased(&resolved, survey)?;

        let clamped_idx = match axis {
            SliceAxis::Inline => survey.inline.clamp_index(index),
            SliceAxis::Crossline => survey.crossline.clamp_index(index),
            SliceAxis::ZSlice => survey.z.clamp_index(index),
        };

        let pattern = kernel.tile_pattern_erased(&resolved);
        let (il_pad, xl_pad, z_pad) = pattern.pads();
        let target = match axis {
            SliceAxis::Inline => TrcKeyZSampling {
                il_start: clamped_idx,
                il_end: clamped_idx + 1,
                xl_start: 0,
                xl_end: survey.n_xl(),
                z_start: 0,
                z_end: survey.n_z(),
            },
            SliceAxis::Crossline => TrcKeyZSampling {
                il_start: 0,
                il_end: survey.n_il(),
                xl_start: clamped_idx,
                xl_end: clamped_idx + 1,
                z_start: 0,
                z_end: survey.n_z(),
            },
            SliceAxis::ZSlice => TrcKeyZSampling {
                il_start: 0,
                il_end: survey.n_il(),
                xl_start: 0,
                xl_end: survey.n_xl(),
                z_start: clamped_idx,
                z_end: clamped_idx + 1,
            },
        };
        let mut req = target.expanded(il_pad, xl_pad, z_pad, survey);
        if pattern.needs_full_z() {
            req.z_start = 0;
            req.z_end = survey.n_z();
        }

        cancel.check()?;
        let in_bricks: Vec<VolumeBrick> = inputs.iter().map(|s| s.read_brick(req)).collect();
        let in_views: Vec<BrickView<'_>> = in_bricks.iter().map(BrickView::from_brick).collect();

        let out_count = kernel
            .descriptor()
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .count()
            .max(1);
        let layout = in_bricks[0].layout;
        let mut out_bricks: Vec<VolumeBrick> = (0..out_count)
            .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
            .collect();
        let mut out_views: Vec<BrickViewMut<'_>> = out_bricks
            .iter_mut()
            .map(BrickViewMut::from_brick)
            .collect();

        let prepared = kernel.prepare_erased(&resolved, survey)?;
        let noop_scope = ProgressScope::root(ProgressReporter::default(), "");
        let kctx = KernelCtx {
            cancel,
            progress: &noop_scope,
            spacing: [
                survey.crossline_bin_size,
                survey.inline_bin_size,
                survey.z.step.max(1e-3),
            ],
        };
        kernel.eval_tile_erased(prepared.as_ref(), &in_views, &mut out_views, &kctx)?;
        drop(out_views);

        let computed = &out_bricks[0];
        let slice = match axis {
            SliceAxis::Inline => {
                let local_il = clamped_idx - req.il_start;
                let width = survey.n_xl();
                let height = survey.n_z();
                let mut values = vec![0.0f32; width * height];
                for z in 0..height {
                    let local_z = z - req.z_start;
                    let row_off = z * width;
                    for xl in 0..width {
                        let local_xl = xl - req.xl_start;
                        values[row_off + xl] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, clamped_idx, width, height, values)
            }
            SliceAxis::Crossline => {
                let local_xl = clamped_idx - req.xl_start;
                let width = survey.n_il();
                let height = survey.n_z();
                let mut values = vec![0.0f32; width * height];
                for z in 0..height {
                    let local_z = z - req.z_start;
                    let row_off = z * width;
                    for il in 0..width {
                        let local_il = il - req.il_start;
                        values[row_off + il] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, clamped_idx, width, height, values)
            }
            SliceAxis::ZSlice => {
                let local_z = clamped_idx - req.z_start;
                let width = survey.n_xl();
                let height = survey.n_il();
                let mut values = vec![0.0f32; width * height];
                for il in 0..height {
                    let local_il = il - req.il_start;
                    let row_off = il * width;
                    for xl in 0..width {
                        let local_xl = xl - req.xl_start;
                        values[row_off + xl] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, clamped_idx, width, height, values)
            }
        };
        Ok(slice)
    }

    /// Evaluate a kernel directly over in-memory [`VolumeBrick`]s (used by tests, benchmarks,
    /// and tile-fused DAG execution).
    pub fn eval_bricks(
        kernel: &dyn DynBrickKernel,
        inputs: &[&VolumeBrick],
        params: &ParamMap,
        survey: &SurvInfo,
        cancel: &CancelToken,
    ) -> Result<Vec<VolumeBrick>, OpError> {
        let first = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let layout = first.layout;
        for (i, b) in inputs.iter().enumerate().skip(1) {
            if b.layout != layout {
                return Err(OpError::Validation(format!(
                    "Input brick #{i} layout mismatch"
                )));
            }
        }
        let resolved = params.resolve_against(&kernel.descriptor().params)?;
        kernel.validate_erased(&resolved, survey)?;
        let prepared = kernel.prepare_erased(&resolved, survey)?;

        let out_count = kernel
            .descriptor()
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .count()
            .max(1);
        let in_views: Vec<BrickView<'_>> = inputs.iter().map(|b| BrickView::from_brick(b)).collect();
        let mut out_bricks: Vec<VolumeBrick> = (0..out_count)
            .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
            .collect();
        let mut out_views: Vec<BrickViewMut<'_>> = out_bricks
            .iter_mut()
            .map(BrickViewMut::from_brick)
            .collect();

        let scope = ProgressScope::root(ProgressReporter::default(), "");
        let kctx = KernelCtx {
            cancel,
            progress: &scope,
            spacing: [
                survey.crossline_bin_size,
                survey.inline_bin_size,
                survey.z.step.max(1e-3),
            ],
        };
        kernel.eval_tile_erased(prepared.as_ref(), &in_views, &mut out_views, &kctx)?;
        drop(out_views);
        Ok(out_bricks)
    }

    /// Execute any [`DynBrickKernel`] across an entire 3D volume (streaming out-of-core to `.sbrk`
    /// with 1-tile lookahead prefetch when `ctx.storage` is `BrickedDir`, or computing in RAM
    /// when `OutputStorage::InMemory`).
    pub fn execute_volume(
        kernel: &dyn DynBrickKernel,
        inputs: &[Arc<dyn VolumeStore>],
        input_label: &str,
        output_base_name: &str,
        params: &ParamMap,
        ctx: &ExecContext,
    ) -> Result<Vec<StreamedVolumeOutput>, OpError> {
        let primary = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let survey = primary.survey().clone();
        let desc = kernel.descriptor();
        let resolved = params.resolve_against(&desc.params)?;
        kernel.validate_erased(&resolved, &survey)?;
        ctx.check_cancelled()?;

        let out_ports: Vec<_> = desc
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .cloned()
            .collect();
        let out_count = out_ports.len().max(1);

        let prepared = kernel.prepare_erased(&resolved, &survey)?;
        let pattern = kernel.tile_pattern_erased(&resolved);
        let (il_pad, xl_pad, z_pad) = pattern.pads();
        let spacing = [
            survey.crossline_bin_size,
            survey.inline_bin_size,
            survey.z.step.max(1e-3),
        ];

        let port_meta = |idx: usize| -> (String, String, VolumeRole, ColormapPreset, bool) {
            if let Some(p) = out_ports.get(idx) {
                let name = if out_count == 1 {
                    output_base_name.to_string()
                } else {
                    format!("{output_base_name}_{}", p.label.replace(' ', ""))
                };
                let role = p.default_role.unwrap_or(desc.display.role);
                let cmap = p.default_colormap.unwrap_or(desc.display.colormap);
                let sym = p.symmetric.unwrap_or(desc.display.symmetric);
                (p.key.clone(), name, role, cmap, sym)
            } else {
                (
                    format!("out_{idx}"),
                    output_base_name.to_string(),
                    desc.display.role,
                    desc.display.colormap,
                    desc.display.symmetric,
                )
            }
        };

        let prov = format!(
            "{} [{}] from {input_label}",
            desc.name,
            kernel.backend_label()
        );

        match &ctx.storage {
            OutputStorage::InMemory => {
                let compute_scope = ctx.scope(0.0, 1.0, format!("Computing {}", desc.name));
                compute_scope.set_fraction(0.1);
                ctx.check_cancelled()?;

                let full = TrcKeyZSampling::full(&survey);
                let in_bricks: Vec<VolumeBrick> =
                    inputs.iter().map(|s| s.read_brick(full)).collect();
                ctx.check_cancelled()?;

                let in_views: Vec<BrickView<'_>> =
                    in_bricks.iter().map(BrickView::from_brick).collect();
                let layout = in_bricks[0].layout;
                let mut out_bricks: Vec<VolumeBrick> = (0..out_count)
                    .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
                    .collect();
                let mut out_views: Vec<BrickViewMut<'_>> = out_bricks
                    .iter_mut()
                    .map(BrickViewMut::from_brick)
                    .collect();

                let kctx = KernelCtx {
                    cancel: &ctx.cancel,
                    progress: &compute_scope,
                    spacing,
                };
                kernel.eval_tile_erased(prepared.as_ref(), &in_views, &mut out_views, &kctx)?;
                drop(out_views);
                compute_scope.finish();

                let mut outputs = Vec::with_capacity(out_count);
                for (i, brick) in out_bricks.into_iter().enumerate() {
                    let (port_key, name, role, colormap, symmetric) = port_meta(i);
                    outputs.push(StreamedVolumeOutput {
                        port_key,
                        name,
                        role,
                        colormap,
                        symmetric,
                        storage_label: format!("RAM {}", kernel.backend_kind().label()),
                        provenance: prov.clone(),
                        store: Arc::new(InMemoryVolume::new(survey.clone(), brick)),
                        sbrk_path: None,
                    });
                }
                Ok(outputs)
            }
            OutputStorage::BrickedDir { dir, brick_dim } => {
                let brick_dim = (*brick_dim).max(8);
                let mut guards: Vec<SbrkOutputGuard> = Vec::with_capacity(out_count);
                let mut metas = Vec::with_capacity(out_count);
                for i in 0..out_count {
                    let meta = port_meta(i);
                    let path = dir.join(format!("{}.sbrk", sanitize_filename(&meta.1)));
                    guards.push(SbrkOutputGuard::create(&path, survey.clone(), brick_dim)?);
                    metas.push((meta, path));
                }

                let (bi_n, bx_n, bz_n) = guards[0].brick_counts();
                let total_bricks = guards[0].total_bricks().max(1);
                let compute_end = if out_count > 1 { 0.80 } else { 0.85 };
                let compute_scope = ctx.scope(0.0, compute_end, format!("Streaming {}", desc.name));

                // Build deterministic list of tile jobs (either Z-columns or 3D bricks) so a
                // dedicated 1-item lookahead reader overlaps LZ4 decompression with compute!
                struct TileJob {
                    bi: usize,
                    bx: usize,
                    bz_range: std::ops::Range<usize>,
                    req: TrcKeyZSampling,
                    target: TrcKeyZSampling,
                }
                let mut jobs = Vec::new();
                for bi in 0..bi_n {
                    for bx in 0..bx_n {
                        if pattern.needs_full_z() {
                            let first_samp = guards[0].brick_sampling(bi, bx, 0);
                            let col_target = TrcKeyZSampling {
                                il_start: first_samp.il_start,
                                il_end: first_samp.il_end,
                                xl_start: first_samp.xl_start,
                                xl_end: first_samp.xl_end,
                                z_start: 0,
                                z_end: survey.n_z(),
                            };
                            let mut req = col_target.expanded(il_pad, xl_pad, 0, &survey);
                            req.z_start = 0;
                            req.z_end = survey.n_z();
                            jobs.push(TileJob {
                                bi,
                                bx,
                                bz_range: 0..bz_n,
                                req,
                                target: col_target,
                            });
                        } else {
                            for bz in 0..bz_n {
                                let samp = guards[0].brick_sampling(bi, bx, bz);
                                let req = samp.expanded(il_pad, xl_pad, z_pad, &survey);
                                jobs.push(TileJob {
                                    bi,
                                    bx,
                                    bz_range: bz..(bz + 1),
                                    req,
                                    target: samp,
                                });
                            }
                        }
                    }
                }

                // 1-tile lookahead prefetch channel (bounded capacity 1 keeps peak RAM strictly bounded).
                let (prefetch_tx, prefetch_rx) =
                    std::sync::mpsc::sync_channel::<(TileJob, Vec<VolumeBrick>)>(1);
                let prefetch_inputs: Vec<Arc<dyn VolumeStore>> = inputs.to_vec();
                let prefetch_cancel = ctx.cancel.clone();
                let reader_handle = std::thread::Builder::new()
                    .name("seis-tile-prefetch".into())
                    .spawn(move || {
                        for job in jobs {
                            if prefetch_cancel.is_cancelled() {
                                break;
                            }
                            let bricks: Vec<VolumeBrick> = prefetch_inputs
                                .iter()
                                .map(|s| s.read_brick(job.req))
                                .collect();
                            if prefetch_tx.send((job, bricks)).is_err() {
                                break;
                            }
                        }
                    })
                    .map_err(|e| OpError::Io(format!("Failed spawning tile prefetch thread: {e}")))?;

                let t_start = Instant::now();
                let mut done_bricks = 0usize;
                let mut processed_voxels = 0u64;
                let mut run_err: Option<OpError> = None;

                for (job, in_bricks) in prefetch_rx {
                    if let Err(e) = ctx.check_cancelled() {
                        run_err = Some(e);
                        break;
                    }
                    let layout = in_bricks[0].layout;
                    let in_views: Vec<BrickView<'_>> =
                        in_bricks.iter().map(BrickView::from_brick).collect();
                    let mut out_bricks: Vec<VolumeBrick> = (0..out_count)
                        .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
                        .collect();
                    let mut out_views: Vec<BrickViewMut<'_>> = out_bricks
                        .iter_mut()
                        .map(BrickViewMut::from_brick)
                        .collect();

                    let tile_sub_scope = compute_scope.sub_scope(
                        done_bricks as f32 / total_bricks as f32,
                        (done_bricks + job.bz_range.len()).min(total_bricks) as f32
                            / total_bricks as f32,
                        "",
                    );
                    let kctx = KernelCtx {
                        cancel: &ctx.cancel,
                        progress: &tile_sub_scope,
                        spacing,
                    };
                    if let Err(e) =
                        kernel.eval_tile_erased(prepared.as_ref(), &in_views, &mut out_views, &kctx)
                    {
                        run_err = Some(e);
                        break;
                    }
                    drop(out_views);

                    let il_off = job.target.il_start - job.req.il_start;
                    let xl_off = job.target.xl_start - job.req.xl_start;
                    for bz in job.bz_range {
                        let samp = guards[0].brick_sampling(job.bi, job.bx, bz);
                        let z_off = samp.z_start - job.req.z_start;
                        let (ni, nx, nz) = (samp.n_il(), samp.n_xl(), samp.n_z());
                        for (oi, guard) in guards.iter_mut().enumerate() {
                            let trimmed =
                                trim_sub_brick(&out_bricks[oi], il_off, xl_off, z_off, ni, nx, nz);
                            if let Err(e) = guard.write_brick(job.bi, job.bx, bz, &trimmed) {
                                run_err = Some(e);
                                break;
                            }
                        }
                        if run_err.is_some() {
                            break;
                        }
                        done_bricks += 1;
                        processed_voxels += (ni * nx * nz) as u64;
                        let secs = t_start.elapsed().as_secs_f32().max(0.001);
                        let mvox = (processed_voxels as f32 / 1_000_000.0) / secs;
                        compute_scope.set_units_labeled(
                            done_bricks as u64,
                            total_bricks as u64,
                            None,
                            Some(format!("{mvox:.1} MVox/s")),
                        );
                    }
                    if run_err.is_some() {
                        break;
                    }
                }

                // Signal prefetch thread to stop cleanly if we exited early.
                if run_err.is_some() {
                    ctx.cancel.cancel();
                }
                let _ = reader_handle.join();
                if let Some(err) = run_err {
                    // Dropping `guards` automatically aborts & unlinks every partial .sbrk!
                    return Err(err);
                }

                compute_scope.finish();

                // Finalize each .sbrk LOD pyramid sequentially with equal shares of `[compute_end..1.0]`.
                let rem = 1.0 - compute_end;
                let step = rem / (out_count as f32);
                let mut outputs = Vec::with_capacity(out_count);
                for (i, (guard, (meta, path))) in
                    guards.into_iter().zip(metas.into_iter()).enumerate()
                {
                    let lod_start = compute_end + step * (i as f32);
                    let lod_end = (lod_start + step).min(1.0);
                    let lod_scope = ctx.scope(
                        lod_start,
                        lod_end,
                        format!("Finalizing LOD ({})", meta.1),
                    );
                    let bv = guard.finish(&ctx.cancel, &lod_scope)?;
                    outputs.push(StreamedVolumeOutput {
                        port_key: meta.0,
                        name: meta.1,
                        role: meta.2,
                        colormap: meta.3,
                        symmetric: meta.4,
                        storage_label: format!("MMAP {brick_dim}³ {}", kernel.backend_kind().label()),
                        provenance: prov.clone(),
                        store: Arc::new(bv),
                        sbrk_path: Some(path),
                    });
                }
                Ok(outputs)
            }
        }
    }
}

/// Quantitative safety, throughput, and optional cross-backend parity report for any kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelVerificationReport {
    pub operator_id: String,
    pub backend: String,
    pub voxels_tested: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub min: f32,
    pub max: f32,
    pub rms: f32,
    pub elapsed_ms: f32,
    pub mega_voxels_per_sec: f32,
    pub max_abs_diff_vs_ref: Option<f32>,
    pub passed: bool,
    pub diagnostics: String,
}

/// Run safety (NaN/Inf freedom) & throughput verification on any [`DynBrickKernel`],
/// optionally comparing bit-level parity against a reference backend (e.g. `RustCpu`).
pub fn verify_brick_kernel(
    kernel: &dyn DynBrickKernel,
    reference: Option<&dyn DynBrickKernel>,
    sample_inputs: &[&VolumeBrick],
    params: &ParamMap,
    survey: &SurvInfo,
    parity_tol: f32,
) -> Result<KernelVerificationReport, OpError> {
    let cancel = CancelToken::new();
    let t0 = Instant::now();
    let outputs = TiledBrickExecutor::eval_bricks(kernel, sample_inputs, params, survey, &cancel)?;
    let elapsed_ms = (t0.elapsed().as_secs_f32() * 1000.0).max(0.001);

    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut ss = 0.0f64;
    let mut fin_cnt = 0usize;
    let mut total_voxels = 0usize;

    for b in &outputs {
        total_voxels += b.data.len();
        for &v in &b.data {
            if v.is_nan() {
                nan_count += 1;
            } else if v.is_infinite() {
                inf_count += 1;
            } else {
                min = min.min(v);
                max = max.max(v);
                ss += (v as f64) * (v as f64);
                fin_cnt += 1;
            }
        }
    }
    if fin_cnt == 0 {
        min = 0.0;
        max = 0.0;
    }
    let rms = (ss / fin_cnt.max(1) as f64).sqrt() as f32;
    let mvox = (total_voxels as f32 / 1_000_000.0) / (elapsed_ms * 0.001);

    let max_abs_diff_vs_ref = if let Some(ref_k) = reference {
        let ref_outs =
            TiledBrickExecutor::eval_bricks(ref_k, sample_inputs, params, survey, &cancel)?;
        let mut diff = 0.0f32;
        for (a, b) in outputs.iter().zip(ref_outs.iter()) {
            for (&va, &vb) in a.data.iter().zip(b.data.iter()) {
                diff = diff.max((va - vb).abs());
            }
        }
        Some(diff)
    } else {
        None
    };

    let parity_ok = max_abs_diff_vs_ref.is_none_or(|d| d <= parity_tol);
    let passed = nan_count == 0 && inf_count == 0 && fin_cnt == total_voxels && parity_ok;
    let diagnostics = if passed {
        match max_abs_diff_vs_ref {
            Some(d) => format!(
                "PASS: 0 NaN/Inf across {total_voxels} voxels ({mvox:.1} MVox/s, max_diff={d:.2e})"
            ),
            None => format!("PASS: 0 NaN/Inf across {total_voxels} voxels ({mvox:.1} MVox/s)"),
        }
    } else {
        format!(
            "FAIL: {nan_count} NaN, {inf_count} Inf, max_diff={max_abs_diff_vs_ref:?} (tol={parity_tol})"
        )
    };

    Ok(KernelVerificationReport {
        operator_id: kernel.descriptor().id.0.clone(),
        backend: kernel.backend_label().to_string(),
        voxels_tested: total_voxels,
        nan_count,
        inf_count,
        min,
        max,
        rms,
        elapsed_ms,
        mega_voxels_per_sec: mvox,
        max_abs_diff_vs_ref,
        passed,
        diagnostics,
    })
}
