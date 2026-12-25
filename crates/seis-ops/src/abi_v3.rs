use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use seis_core::{
    BrickLayout, ColormapPreset, FaultMask2DView, Grid2D, Grid2DView, Grid2DViewMut, SurvInfo,
    VolumeBrick,
};
use seis_io::VolumeRole;
use serde::Deserialize;

use crate::context::{CancelToken, ExecContext, KernelCtx, LogLevel, ProgressScope};
use crate::error::OpError;
use crate::kernel::{BrickKernel, BrickView, BrickViewMut, GridKernel2D, KernelMeta, TilePattern};
use crate::schema::{
    BackendKind, DisplayHints, ExecutionHint, OperatorCategory, OperatorDescriptor, OperatorId,
    ParamKind, ParamMap, ParamSpec, PortKind, PortSpec,
};

/// SeisTect Native Plugin ABI v3 (manifest JSON + packed `CParamValue` + multi-tensor + cancel + progress).
pub const SEIS_PLUGIN_ABI_V3: u32 = 3;
/// Legacy ABI v1 / v2 supported transparently via automatic shim.
pub const SEIS_PLUGIN_ABI_V1: u32 = 1;
pub const SEIS_PLUGIN_ABI_V2: u32 = 2;

/// Status codes returned by ABI v3 plugin entry points.
pub const SEIS_OK: i32 = 0;
pub const SEIS_ERR_CANCELLED: i32 = 1;
pub const SEIS_ERR_INVALID: i32 = -1;
pub const SEIS_ERR_RUNTIME: i32 = -2;

/// C-ABI v3 progress callback invoked by Mojo/C plugins; bridged to throttled [`ProgressScope`].
pub type CProgressFn = unsafe extern "C" fn(
    user_data: *mut c_void,
    done: u64,
    total: u64,
    stage_utf8: *const c_char,
);

/// C-ABI v3 structured log callback (`0=Debug, 1=Info, 2=Warning, 3=Error`).
pub type CLogFn =
    unsafe extern "C" fn(user_data: *mut c_void, level: u32, msg_utf8: *const c_char);

/// Execution context passed into every ABI v3 `prepare()` and `execute()` call.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CExecContext {
    pub abi_version: u32,
    /// Pointer to `AtomicU32` (`0 = running`, non-zero = cancelled). Safe to read in inner loops (~1 ns).
    pub cancel_flag: *const u32,
    pub progress_cb: Option<CProgressFn>,
    pub log_cb: Option<CLogFn>,
    pub user_data: *mut c_void,
}

/// Data domain tag for zero-copy C-ABI v3 tensor views.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CTensorKind {
    /// 3D seismic/attribute brick `[il][xl][z]`, `f32`.
    VolumeBrick3D = 0,
    /// 2D horizon/attribute surface `[il][xl]`, `f32` (`NaN` = unpicked).
    Grid2D = 1,
    /// 1D curve/log `[n_samples]`, `f32`.
    Curve1D = 2,
    /// 2D fault barrier bitmap `[il][xl]`, `u8` (`0 = open`, non-zero = blocked).
    Mask2DU8 = 3,
}

/// Zero-copy read-only tensor descriptor passed across ABI v3.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CTensorView {
    pub kind: CTensorKind,
    pub ptr: *const c_void,
    pub shape: [usize; 3],
    pub strides: [usize; 3],
    /// Physical spacing `[d_il_m, d_xl_m, dt_ms]`.
    pub spacing: [f32; 3],
}

/// Zero-copy mutable tensor descriptor passed across ABI v3.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CTensorViewMut {
    pub kind: CTensorKind,
    pub ptr: *mut c_void,
    pub shape: [usize; 3],
    pub strides: [usize; 3],
    /// Physical spacing `[d_il_m, d_xl_m, dt_ms]`.
    pub spacing: [f32; 3],
}

/// Parameter value tag inside [`CParamValue`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CParamTag {
    Float = 0,
    Int = 1,
    Bool = 2,
    EnumIdx = 3,
    RangeF32 = 4,
    Utf8Str = 5,
}

/// Zero-parse typed parameter slot matching the declaration order of `descriptor.params`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CParamValue {
    pub tag: u32,
    pub f0: f32,
    pub f1: f32,
    pub i0: i64,
    pub str_ptr: *const c_char,
    pub str_len: usize,
}

/// Survey geometry summary passed to ABI v3 `seis_op_prepare`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CSurveyInfo {
    pub n_il: usize,
    pub n_xl: usize,
    pub n_z: usize,
    pub d_il_m: f32,
    pub d_xl_m: f32,
    pub dt_ms: f32,
    pub z_start: f32,
}

impl From<&SurvInfo> for CSurveyInfo {
    fn from(s: &SurvInfo) -> Self {
        Self {
            n_il: s.n_il(),
            n_xl: s.n_xl(),
            n_z: s.n_z(),
            d_il_m: s.crossline_bin_size,
            d_xl_m: s.inline_bin_size,
            dt_ms: s.z.step,
            z_start: s.z.start,
        }
    }
}

// --- ABI v3 exported symbol signatures -----------------------------------------------------------

pub type PluginAbiVersionFn = unsafe extern "C" fn() -> u32;
pub type PluginManifestJsonFn = unsafe extern "C" fn(out_len: *mut usize) -> *const u8;
pub type PluginOpPrepareFn = unsafe extern "C" fn(
    op_idx: usize,
    params: *const CParamValue,
    n_params: usize,
    survey: *const CSurveyInfo,
    ctx: *const CExecContext,
    out_handle: *mut *mut c_void,
) -> i32;
pub type PluginOpExecuteFn = unsafe extern "C" fn(
    op_idx: usize,
    handle: *mut c_void,
    inputs: *const CTensorView,
    n_in: usize,
    outputs: *const CTensorViewMut,
    n_out: usize,
    params: *const CParamValue,
    n_params: usize,
    ctx: *const CExecContext,
) -> i32;
pub type PluginOpDestroyFn = unsafe extern "C" fn(op_idx: usize, handle: *mut c_void);
pub type PluginUnfaultSolve3DFn = unsafe extern "C" fn(
    seis_ptr: *const f32,
    fmask_ptr: *const f32,
    pair_a_ptr: *const i32,
    pair_b_ptr: *const i32,
    pair_tz_ptr: *const f32,
    pair_w_ptr: *const f32,
    n_pairs: usize,
    out_unfaulted_ptr: *mut f32,
    out_map_ptr: *mut f32,
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    w_xy: f32,
    w_z: f32,
    cg_iters: usize,
    cg_tol: f32,
    ctx: *const CExecContext,
) -> i32;

// --- Legacy ABI v1/v2 compatibility signatures ---------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LegacyCBrickView {
    ptr: *const f32,
    layout: BrickLayout,
    dt_ms: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LegacyCBrickViewMut {
    ptr: *mut f32,
    layout: BrickLayout,
    dt_ms: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LegacyCKernelMeta {
    name: [u8; 64],
    description: [u8; 160],
    il_stepout: usize,
    xl_stepout: usize,
    z_stepout: usize,
    colormap_id: u32,
    symmetric: u32,
    param_count: u32,
    param_names: [[u8; 32]; 4],
    param_defaults: [f32; 4],
    param_mins: [f32; 4],
    param_maxs: [f32; 4],
}

impl Default for LegacyCKernelMeta {
    fn default() -> Self {
        Self {
            name: [0; 64],
            description: [0; 160],
            il_stepout: 0,
            xl_stepout: 0,
            z_stepout: 0,
            colormap_id: 0,
            symmetric: 1,
            param_count: 0,
            param_names: [[0; 32]; 4],
            param_defaults: [0.0; 4],
            param_mins: [0.0; 4],
            param_maxs: [1.0; 4],
        }
    }
}

type LegacyRmsFn = unsafe extern "C" fn(
    input: *const LegacyCBrickView,
    output: *const LegacyCBrickViewMut,
    half_window: usize,
) -> i32;
type LegacySimFn = unsafe extern "C" fn(
    input: *const LegacyCBrickView,
    output: *const LegacyCBrickViewMut,
    il_stepout: usize,
    xl_stepout: usize,
    z_half_window: usize,
) -> i32;
type LegacyCountFn = unsafe extern "C" fn() -> usize;
type LegacyMetaFn = unsafe extern "C" fn(idx: usize, out_meta: *mut LegacyCKernelMeta) -> i32;
type LegacyRunFn = unsafe extern "C" fn(
    idx: usize,
    input: *const LegacyCBrickView,
    output: *const LegacyCBrickViewMut,
    params: *const f32,
    param_count: usize,
) -> i32;

/// Manifest JSON entry returned by `seis_plugin_manifest_json`.
#[derive(Debug, Clone, Deserialize)]
struct ManifestEntry {
    #[serde(flatten)]
    descriptor: OperatorDescriptor,
    #[serde(default = "default_mojo_backend")]
    backend: BackendKind,
}

fn default_mojo_backend() -> BackendKind {
    BackendKind::MojoCpu
}

/// Owned handle to a dynamically loaded native plugin (`.so`/`.dylib`/`.dll`) or in-process
/// static/test function table.
///
/// Reference-counted via `Arc<LoadedPlugin>` inside every registered kernel and every live
/// `MojoPreparedGuard` so hot-reloading a `.mojo` file NEVER unloads a `.so` while an in-flight
/// background job is still executing inside it!
pub struct LoadedPlugin {
    _library: Option<Arc<Library>>,
    pub source_path: Option<PathBuf>,
    #[cfg(windows)]
    shadow_dll_path: Option<PathBuf>,
    pub abi_version: u32,
    pub label: String,
    // ABI v3 symbols
    prepare_fn: Option<PluginOpPrepareFn>,
    execute_fn: Option<PluginOpExecuteFn>,
    destroy_fn: Option<PluginOpDestroyFn>,
    unfault_solve_3d_fn: Option<PluginUnfaultSolve3DFn>,
    // Legacy ABI v1/v2 symbols
    legacy_rms_fn: Option<LegacyRmsFn>,
    legacy_sim_fn: Option<LegacySimFn>,
    legacy_run_fn: Option<LegacyRunFn>,
}

#[cfg(windows)]
impl Drop for LoadedPlugin {
    fn drop(&mut self) {
        self._library = None;
        if let Some(p) = self.shadow_dll_path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

// SAFETY: Resolved function pointers in an immutable loaded shared library are thread-safe
// as long as the plugin kernels operate on disjoint buffers or guard shared state internally.
unsafe impl Send for LoadedPlugin {}
unsafe impl Sync for LoadedPlugin {}

/// Discovered plugin operators ready to be mounted into [`crate::OperatorRegistry`].
pub struct LoadedPluginBundle {
    pub plugin: Arc<LoadedPlugin>,
    pub brick_kernels: Vec<Arc<dyn crate::kernel::DynBrickKernel>>,
    pub grid_kernels: Vec<Arc<dyn crate::kernel::DynGridKernel2D>>,
    pub global_ops: Vec<Arc<PluginGlobalOp>>,
}

/// RAII handle wrapping the opaque `void*` returned by `seis_op_prepare`, guaranteeing
/// `seis_op_destroy` runs BEFORE `LoadedPlugin` can unload (even on panic or cancellation).
pub struct MojoPreparedGuard {
    plugin: Arc<LoadedPlugin>,
    op_idx: usize,
    handle: *mut c_void,
}

// SAFETY: Opaque prepare handles are contractually immutable across parallel `eval_tile` calls.
unsafe impl Send for MojoPreparedGuard {}
unsafe impl Sync for MojoPreparedGuard {}

impl Drop for MojoPreparedGuard {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && let Some(destroy) = self.plugin.destroy_fn
        {
            // SAFETY: `self.plugin` keeps the shared library loaded until after `destroy` returns.
            unsafe { destroy(self.op_idx, self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Packs a [`ParamMap`] against `descriptor.params` into zero-parse [`CParamValue`] slots,
/// retaining owned `CString` storage for any `String` params for the duration of the FFI call.
struct PackedParams {
    slots: Vec<CParamValue>,
    _owned_strings: Vec<CString>,
}

impl PackedParams {
    fn pack(specs: &[ParamSpec], params: &ParamMap) -> Self {
        let mut slots = Vec::with_capacity(specs.len());
        let mut owned_strings = Vec::new();
        for spec in specs {
            let val = params
                .get(&spec.key)
                .cloned()
                .unwrap_or_else(|| spec.default_value());
            let slot = match (&spec.kind, val) {
                (ParamKind::Float { .. }, v) => CParamValue {
                    tag: CParamTag::Float as u32,
                    f0: v.as_f32().unwrap_or(0.0),
                    f1: 0.0,
                    i0: 0,
                    str_ptr: std::ptr::null(),
                    str_len: 0,
                },
                (ParamKind::Int { .. }, v) => CParamValue {
                    tag: CParamTag::Int as u32,
                    f0: v.as_f32().unwrap_or(0.0),
                    f1: 0.0,
                    i0: v.as_i64().unwrap_or(0),
                    str_ptr: std::ptr::null(),
                    str_len: 0,
                },
                (ParamKind::Bool { .. }, v) => {
                    let b = i64::from(v.as_bool().unwrap_or(false));
                    CParamValue {
                        tag: CParamTag::Bool as u32,
                        f0: b as f32,
                        f1: 0.0,
                        i0: b,
                        str_ptr: std::ptr::null(),
                        str_len: 0,
                    }
                }
                (ParamKind::Enum { choices, .. }, v) => {
                    let s = v.as_str().unwrap_or("");
                    let idx = choices
                        .iter()
                        .position(|c| c.value.eq_ignore_ascii_case(s))
                        .unwrap_or(0) as i64;
                    let cstr = CString::new(s).unwrap_or_default();
                    let ptr = cstr.as_ptr();
                    let len = cstr.as_bytes().len();
                    owned_strings.push(cstr);
                    CParamValue {
                        tag: CParamTag::EnumIdx as u32,
                        f0: idx as f32,
                        f1: 0.0,
                        i0: idx,
                        str_ptr: ptr,
                        str_len: len,
                    }
                }
                (ParamKind::RangeF32 { .. }, v) => {
                    let [a, b] = v.as_range_f32().unwrap_or([0.0, 0.0]);
                    CParamValue {
                        tag: CParamTag::RangeF32 as u32,
                        f0: a,
                        f1: b,
                        i0: 0,
                        str_ptr: std::ptr::null(),
                        str_len: 0,
                    }
                }
                (ParamKind::String { .. }, v) => {
                    let s = v.as_str().unwrap_or("");
                    let cstr = CString::new(s).unwrap_or_default();
                    let ptr = cstr.as_ptr();
                    let len = cstr.as_bytes().len();
                    owned_strings.push(cstr);
                    CParamValue {
                        tag: CParamTag::Utf8Str as u32,
                        f0: 0.0,
                        f1: 0.0,
                        i0: 0,
                        str_ptr: ptr,
                        str_len: len,
                    }
                }
            };
            slots.push(slot);
        }
        Self {
            slots,
            _owned_strings: owned_strings,
        }
    }

    fn as_ptr(&self) -> *const CParamValue {
        if self.slots.is_empty() {
            std::ptr::null()
        } else {
            self.slots.as_ptr()
        }
    }

    fn len(&self) -> usize {
        self.slots.len()
    }
}

struct ProgressTrampolineData<'a> {
    scope: &'a ProgressScope,
}

unsafe extern "C" fn progress_trampoline(
    user_data: *mut c_void,
    done: u64,
    total: u64,
    stage_utf8: *const c_char,
) {
    if user_data.is_null() {
        return;
    }
    let data = unsafe { &*(user_data as *const ProgressTrampolineData<'_>) };
    let stage = if stage_utf8.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(stage_utf8) }.to_str().ok()
    };
    data.scope.set_units_labeled(done, total, stage, None);
}

unsafe extern "C" fn log_trampoline(user_data: *mut c_void, level: u32, msg_utf8: *const c_char) {
    if user_data.is_null() || msg_utf8.is_null() {
        return;
    }
    let data = unsafe { &*(user_data as *const ProgressTrampolineData<'_>) };
    if let Ok(msg) = unsafe { CStr::from_ptr(msg_utf8) }.to_str() {
        let lvl = match level {
            0 => LogLevel::Debug,
            2 => LogLevel::Warning,
            3 => LogLevel::Error,
            _ => LogLevel::Info,
        };
        data.scope.reporter().emit_log(lvl, msg.to_string());
    }
}

fn make_c_exec_ctx(
    cancel: &CancelToken,
    trampoline: &ProgressTrampolineData<'_>,
) -> CExecContext {
    CExecContext {
        abi_version: SEIS_PLUGIN_ABI_V3,
        cancel_flag: cancel.as_raw_ptr(),
        progress_cb: Some(progress_trampoline),
        log_cb: Some(log_trampoline),
        user_data: (trampoline as *const ProgressTrampolineData<'_>) as *mut c_void,
    }
}

fn map_status(rc: i32, backend_label: &str, op_id: &str) -> Result<(), OpError> {
    match rc {
        SEIS_OK => Ok(()),
        SEIS_ERR_CANCELLED => Err(OpError::Cancelled),
        code => Err(OpError::BackendFault {
            backend: backend_label.to_string(),
            code,
            message: format!("Native plugin operator '{op_id}' returned error code {code}"),
        }),
    }
}

/// ABI v3 tiled 3D [`BrickKernel`] backed by a Mojo/C shared library.
pub struct PluginBrickKernel {
    plugin: Arc<LoadedPlugin>,
    op_idx: usize,
    descriptor: OperatorDescriptor,
    backend: BackendKind,
    label: String,
}

pub struct PluginBrickPrepared {
    _guard: Option<MojoPreparedGuard>,
    packed_params: PackedParams,
}

// SAFETY: `PackedParams` stores `CString`s and raw pointers pointing exclusively into its own
// immutable `Vec<CString>` heap allocations; never mutated after creation.
unsafe impl Send for PluginBrickPrepared {}
unsafe impl Sync for PluginBrickPrepared {}

impl KernelMeta for PluginBrickKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        self.backend
    }

    fn backend_label(&self) -> &str {
        &self.label
    }
}

impl BrickKernel for PluginBrickKernel {
    type Prepared = PluginBrickPrepared;

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let resolved = params.resolve_against(&self.descriptor.params)?;
        let packed = PackedParams::pack(&self.descriptor.params, &resolved);
        let guard = if let Some(prep_fn) = self.plugin.prepare_fn {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let c_survey = CSurveyInfo::from(survey);
            let cancel = CancelToken::new();
            let scope = ProgressScope::root(crate::context::ProgressReporter::default(), "");
            let tramp = ProgressTrampolineData { scope: &scope };
            let c_ctx = make_c_exec_ctx(&cancel, &tramp);
            let rc = unsafe {
                prep_fn(
                    self.op_idx,
                    packed.as_ptr(),
                    packed.len(),
                    &c_survey,
                    &c_ctx,
                    &mut handle,
                )
            };
            map_status(rc, &self.label, self.descriptor.id.as_str())?;
            if !handle.is_null() {
                Some(MojoPreparedGuard {
                    plugin: Arc::clone(&self.plugin),
                    op_idx: self.op_idx,
                    handle,
                })
            } else {
                None
            }
        } else {
            None
        };
        Ok(PluginBrickPrepared {
            _guard: guard,
            packed_params: packed,
        })
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let exec_fn = self.plugin.execute_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: SEIS_ERR_RUNTIME,
            message: "Missing seis_op_execute symbol".into(),
        })?;

        let c_inputs: Vec<CTensorView> = inputs
            .iter()
            .map(|b| CTensorView {
                kind: CTensorKind::VolumeBrick3D,
                ptr: b.data.as_ptr() as *const c_void,
                shape: [b.layout.n_il, b.layout.n_xl, b.layout.n_z],
                strides: [b.layout.stride_il, b.layout.stride_xl, 1],
                spacing: ctx.spacing,
            })
            .collect();
        let c_outputs: Vec<CTensorViewMut> = outputs
            .iter_mut()
            .map(|b| CTensorViewMut {
                kind: CTensorKind::VolumeBrick3D,
                ptr: b.data.as_mut_ptr() as *mut c_void,
                shape: [b.layout.n_il, b.layout.n_xl, b.layout.n_z],
                strides: [b.layout.stride_il, b.layout.stride_xl, 1],
                spacing: ctx.spacing,
            })
            .collect();

        let tramp = ProgressTrampolineData {
            scope: ctx.progress,
        };
        let c_ctx = make_c_exec_ctx(ctx.cancel, &tramp);
        let handle = prepared
            ._guard
            .as_ref()
            .map(|g| g.handle)
            .unwrap_or(std::ptr::null_mut());

        // SAFETY: All tensor pointers, param slots, handle, and trampoline data outlive the call.
        let rc = unsafe {
            exec_fn(
                self.op_idx,
                handle,
                c_inputs.as_ptr(),
                c_inputs.len(),
                c_outputs.as_ptr(),
                c_outputs.len(),
                prepared.packed_params.as_ptr(),
                prepared.packed_params.len(),
                &c_ctx,
            )
        };
        map_status(rc, &self.label, self.descriptor.id.as_str())
    }
}

/// ABI v3 2D surface / horizon [`GridKernel2D`] backed by a Mojo/C shared library.
pub struct PluginGridKernel2D {
    plugin: Arc<LoadedPlugin>,
    op_idx: usize,
    descriptor: OperatorDescriptor,
    backend: BackendKind,
    label: String,
}

impl KernelMeta for PluginGridKernel2D {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        self.backend
    }

    fn backend_label(&self) -> &str {
        &self.label
    }
}

impl GridKernel2D for PluginGridKernel2D {
    type Prepared = PluginBrickPrepared;

    fn prepare(&self, params: &ParamMap, survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let resolved = params.resolve_against(&self.descriptor.params)?;
        let packed = PackedParams::pack(&self.descriptor.params, &resolved);
        let guard = if let Some(prep_fn) = self.plugin.prepare_fn {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let c_survey = CSurveyInfo::from(survey);
            let cancel = CancelToken::new();
            let scope = ProgressScope::root(crate::context::ProgressReporter::default(), "");
            let tramp = ProgressTrampolineData { scope: &scope };
            let c_ctx = make_c_exec_ctx(&cancel, &tramp);
            let rc = unsafe {
                prep_fn(
                    self.op_idx,
                    packed.as_ptr(),
                    packed.len(),
                    &c_survey,
                    &c_ctx,
                    &mut handle,
                )
            };
            map_status(rc, &self.label, self.descriptor.id.as_str())?;
            if !handle.is_null() {
                Some(MojoPreparedGuard {
                    plugin: Arc::clone(&self.plugin),
                    op_idx: self.op_idx,
                    handle,
                })
            } else {
                None
            }
        } else {
            None
        };
        Ok(PluginBrickPrepared {
            _guard: guard,
            packed_params: packed,
        })
    }

    fn eval_grid(
        &self,
        prepared: &Self::Prepared,
        inputs: &[Grid2DView<'_>],
        fault_mask: Option<FaultMask2DView<'_>>,
        outputs: &mut [Grid2DViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let exec_fn = self.plugin.execute_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: SEIS_ERR_RUNTIME,
            message: "Missing seis_op_execute symbol".into(),
        })?;

        let mut c_inputs: Vec<CTensorView> = inputs
            .iter()
            .map(|g| CTensorView {
                kind: CTensorKind::Grid2D,
                ptr: g.data.as_ptr() as *const c_void,
                shape: [g.n_il, g.n_xl, 1],
                strides: [g.n_xl, 1, 1],
                spacing: ctx.spacing,
            })
            .collect();
        if let Some(fm) = fault_mask {
            c_inputs.push(CTensorView {
                kind: CTensorKind::Mask2DU8,
                ptr: fm.blocked.as_ptr() as *const c_void,
                shape: [fm.n_il, fm.n_xl, 1],
                strides: [fm.n_xl, 1, 1],
                spacing: ctx.spacing,
            });
        }
        let c_outputs: Vec<CTensorViewMut> = outputs
            .iter_mut()
            .map(|g| CTensorViewMut {
                kind: CTensorKind::Grid2D,
                ptr: g.data.as_mut_ptr() as *mut c_void,
                shape: [g.n_il, g.n_xl, 1],
                strides: [g.n_xl, 1, 1],
                spacing: ctx.spacing,
            })
            .collect();

        let tramp = ProgressTrampolineData {
            scope: ctx.progress,
        };
        let c_ctx = make_c_exec_ctx(ctx.cancel, &tramp);
        let handle = prepared
            ._guard
            .as_ref()
            .map(|g| g.handle)
            .unwrap_or(std::ptr::null_mut());

        let rc = unsafe {
            exec_fn(
                self.op_idx,
                handle,
                c_inputs.as_ptr(),
                c_inputs.len(),
                c_outputs.as_ptr(),
                c_outputs.len(),
                prepared.packed_params.as_ptr(),
                prepared.packed_params.len(),
                &c_ctx,
            )
        };
        map_status(rc, &self.label, self.descriptor.id.as_str())
    }
}

/// ABI v3 global whole-volume operator (e.g. Mojo 3D Flattener / Hale / Wu 2022 RGT solver)
/// supporting multi-volume outputs, optional 2D horizon barriers, live progress, and cancel.
pub struct PluginGlobalOp {
    plugin: Arc<LoadedPlugin>,
    op_idx: usize,
    pub descriptor: OperatorDescriptor,
    pub backend: BackendKind,
    pub label: String,
}

impl PluginGlobalOp {
    /// Reference to the underlying loaded plugin library (e.g. for optional auxiliary C-ABI exports).
    pub fn plugin(&self) -> &Arc<LoadedPlugin> {
        &self.plugin
    }

    /// Execute a global ABI v3 operator on 3D volume bricks + optional 2D grid barriers.
    pub fn execute_global(
        &self,
        input_bricks: &[&VolumeBrick],
        optional_grids: &[Grid2DView<'_>],
        params: &ParamMap,
        survey: &SurvInfo,
        ctx: &ExecContext,
    ) -> Result<Vec<VolumeBrick>, OpError> {
        self.execute_global_with_masks(input_bricks, optional_grids, &[], params, survey, ctx)
    }

    /// Execute a global ABI v3 operator with optional 2D float grids (horizons/barriers) AND
    /// optional 2D `Mask2DU8` fault barrier bitmaps, passing exact brick dimensions to `seis_op_prepare`.
    pub fn execute_global_with_masks(
        &self,
        input_bricks: &[&VolumeBrick],
        optional_grids: &[Grid2DView<'_>],
        optional_masks: &[FaultMask2DView<'_>],
        params: &ParamMap,
        survey: &SurvInfo,
        ctx: &ExecContext,
    ) -> Result<Vec<VolumeBrick>, OpError> {
        let first = input_bricks
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let layout = first.layout;
        let resolved = params.resolve_against(&self.descriptor.params)?;
        let packed = PackedParams::pack(&self.descriptor.params, &resolved);
        let spacing = [
            survey.crossline_bin_size,
            survey.inline_bin_size,
            survey.z.step.max(1e-3),
        ];

        let scope = ctx.scope(0.0, 1.0, format!("Running {}", self.descriptor.name));
        let tramp = ProgressTrampolineData { scope: &scope };
        let c_ctx = make_c_exec_ctx(&ctx.cancel, &tramp);

        let guard = if let Some(prep_fn) = self.plugin.prepare_fn {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let mut c_survey = CSurveyInfo::from(survey);
            // Pass the exact tensor brick dimensions so coarse-grid solvers allocate bounded workspaces!
            c_survey.n_il = layout.n_il;
            c_survey.n_xl = layout.n_xl;
            c_survey.n_z = layout.n_z;
            let rc = unsafe {
                prep_fn(
                    self.op_idx,
                    packed.as_ptr(),
                    packed.len(),
                    &c_survey,
                    &c_ctx,
                    &mut handle,
                )
            };
            map_status(rc, &self.label, self.descriptor.id.as_str())?;
            if !handle.is_null() {
                Some(MojoPreparedGuard {
                    plugin: Arc::clone(&self.plugin),
                    op_idx: self.op_idx,
                    handle,
                })
            } else {
                None
            }
        } else {
            None
        };

        let exec_fn = self.plugin.execute_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: SEIS_ERR_RUNTIME,
            message: "Missing seis_op_execute symbol".into(),
        })?;

        let mut c_inputs: Vec<CTensorView> = input_bricks
            .iter()
            .map(|b| CTensorView {
                kind: CTensorKind::VolumeBrick3D,
                ptr: b.data.as_ptr() as *const c_void,
                shape: [b.layout.n_il, b.layout.n_xl, b.layout.n_z],
                strides: [b.layout.stride_il, b.layout.stride_xl, 1],
                spacing,
            })
            .collect();
        for g in optional_grids {
            c_inputs.push(CTensorView {
                kind: CTensorKind::Grid2D,
                ptr: g.data.as_ptr() as *const c_void,
                shape: [g.n_il, g.n_xl, 1],
                strides: [g.n_xl, 1, 1],
                spacing,
            });
        }
        for m in optional_masks {
            c_inputs.push(CTensorView {
                kind: CTensorKind::Mask2DU8,
                ptr: m.blocked.as_ptr() as *const c_void,
                shape: [m.n_il, m.n_xl, 1],
                strides: [m.n_xl, 1, 1],
                spacing,
            });
        }

        let out_count = self
            .descriptor
            .outputs
            .iter()
            .filter(|p| p.kind == PortKind::Volume3D)
            .count()
            .max(1);
        let mut out_bricks: Vec<VolumeBrick> = (0..out_count)
            .map(|_| VolumeBrick::zeros(layout.n_il, layout.n_xl, layout.n_z))
            .collect();
        let c_outputs: Vec<CTensorViewMut> = out_bricks
            .iter_mut()
            .map(|b| CTensorViewMut {
                kind: CTensorKind::VolumeBrick3D,
                ptr: b.data.as_mut_ptr() as *mut c_void,
                shape: [b.layout.n_il, b.layout.n_xl, b.layout.n_z],
                strides: [b.layout.stride_il, b.layout.stride_xl, 1],
                spacing,
            })
            .collect();

        let handle = guard
            .as_ref()
            .map(|g| g.handle)
            .unwrap_or(std::ptr::null_mut());
        let rc = unsafe {
            exec_fn(
                self.op_idx,
                handle,
                c_inputs.as_ptr(),
                c_inputs.len(),
                c_outputs.as_ptr(),
                c_outputs.len(),
                packed.as_ptr(),
                packed.len(),
                &c_ctx,
            )
        };
        drop(guard);
        map_status(rc, &self.label, self.descriptor.id.as_str())?;
        scope.finish();
        Ok(out_bricks)
    }

    /// Execute a global ABI v3 operator that consumes 3D volume brick(s) + 2D float grid(s)
    /// (e.g. seed control points / initial horizon) + optional 2D fault masks and produces
    /// 2D [`Grid2D`] surface output(s) (e.g. Mojo Wu & Fomel 2018 MHE 3D horizon extraction).
    pub fn execute_global_surface(
        &self,
        input_bricks: &[&VolumeBrick],
        input_grids: &[Grid2DView<'_>],
        optional_masks: &[FaultMask2DView<'_>],
        params: &ParamMap,
        survey: &SurvInfo,
        ctx: &ExecContext,
    ) -> Result<Vec<Grid2D>, OpError> {
        let first = input_bricks
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let layout = first.layout;
        let resolved = params.resolve_against(&self.descriptor.params)?;
        let packed = PackedParams::pack(&self.descriptor.params, &resolved);
        let spacing = [
            survey.crossline_bin_size,
            survey.inline_bin_size,
            survey.z.step.max(1e-3),
        ];

        let scope = ctx.scope(0.0, 1.0, format!("Running {}", self.descriptor.name));
        let tramp = ProgressTrampolineData { scope: &scope };
        let c_ctx = make_c_exec_ctx(&ctx.cancel, &tramp);

        let guard = if let Some(prep_fn) = self.plugin.prepare_fn {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let mut c_survey = CSurveyInfo::from(survey);
            c_survey.n_il = layout.n_il;
            c_survey.n_xl = layout.n_xl;
            c_survey.n_z = layout.n_z;
            let rc = unsafe {
                prep_fn(
                    self.op_idx,
                    packed.as_ptr(),
                    packed.len(),
                    &c_survey,
                    &c_ctx,
                    &mut handle,
                )
            };
            map_status(rc, &self.label, self.descriptor.id.as_str())?;
            if !handle.is_null() {
                Some(MojoPreparedGuard {
                    plugin: Arc::clone(&self.plugin),
                    op_idx: self.op_idx,
                    handle,
                })
            } else {
                None
            }
        } else {
            None
        };

        let exec_fn = self.plugin.execute_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: SEIS_ERR_RUNTIME,
            message: "Missing seis_op_execute symbol".into(),
        })?;

        let mut c_inputs: Vec<CTensorView> = input_bricks
            .iter()
            .map(|b| CTensorView {
                kind: CTensorKind::VolumeBrick3D,
                ptr: b.data.as_ptr() as *const c_void,
                shape: [b.layout.n_il, b.layout.n_xl, b.layout.n_z],
                strides: [b.layout.stride_il, b.layout.stride_xl, 1],
                spacing,
            })
            .collect();
        for g in input_grids {
            c_inputs.push(CTensorView {
                kind: CTensorKind::Grid2D,
                ptr: g.data.as_ptr() as *const c_void,
                shape: [g.n_il, g.n_xl, 1],
                strides: [g.n_xl, 1, 1],
                spacing,
            });
        }
        for m in optional_masks {
            c_inputs.push(CTensorView {
                kind: CTensorKind::Mask2DU8,
                ptr: m.blocked.as_ptr() as *const c_void,
                shape: [m.n_il, m.n_xl, 1],
                strides: [m.n_xl, 1, 1],
                spacing,
            });
        }

        let out_count = self
            .descriptor
            .outputs
            .iter()
            .filter(|p| matches!(p.kind, PortKind::Grid2D | PortKind::Horizon))
            .count()
            .max(1);
        let mut out_grids: Vec<Grid2D> = (0..out_count)
            .map(|_| Grid2D::empty_nan(layout.n_il, layout.n_xl))
            .collect();
        let c_outputs: Vec<CTensorViewMut> = out_grids
            .iter_mut()
            .map(|g| CTensorViewMut {
                kind: CTensorKind::Grid2D,
                ptr: g.values.as_mut_ptr() as *mut c_void,
                shape: [g.n_il, g.n_xl, 1],
                strides: [g.n_xl, 1, 1],
                spacing,
            })
            .collect();

        let handle = guard
            .as_ref()
            .map(|g| g.handle)
            .unwrap_or(std::ptr::null_mut());
        let rc = unsafe {
            exec_fn(
                self.op_idx,
                handle,
                c_inputs.as_ptr(),
                c_inputs.len(),
                c_outputs.as_ptr(),
                c_outputs.len(),
                packed.as_ptr(),
                packed.len(),
                &c_ctx,
            )
        };
        drop(guard);
        map_status(rc, &self.label, self.descriptor.id.as_str())?;
        scope.finish();
        Ok(out_grids)
    }
}

// --- Legacy ABI v1/v2 Automatic Compatibility Shim -----------------------------------------------

struct LegacyCustomBrickKernel {
    plugin: Arc<LoadedPlugin>,
    kernel_idx: usize,
    descriptor: OperatorDescriptor,
    label: String,
}

impl KernelMeta for LegacyCustomBrickKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::MojoCpu
    }

    fn backend_label(&self) -> &str {
        &self.label
    }
}

impl BrickKernel for LegacyCustomBrickKernel {
    type Prepared = [f32; 4];

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        let resolved = params.resolve_against(&self.descriptor.params)?;
        let mut arr = [0.0f32; 4];
        for (i, p) in self.descriptor.params.iter().take(4).enumerate() {
            arr[i] = resolved.get_f32(&p.key, p.default_value().as_f32().unwrap_or(0.0));
        }
        Ok(arr)
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let run_fn = self.plugin.legacy_run_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: -1,
            message: "Missing seis_mojo_run_kernel symbol".into(),
        })?;
        let inp = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let out = outputs
            .first_mut()
            .ok_or_else(|| OpError::Validation("Missing output brick".into()))?;
        let in_v = LegacyCBrickView {
            ptr: inp.data.as_ptr(),
            layout: inp.layout,
            dt_ms: ctx.dt_ms(),
        };
        let out_v = LegacyCBrickViewMut {
            ptr: out.data.as_mut_ptr(),
            layout: out.layout,
            dt_ms: ctx.dt_ms(),
        };
        let pcount = self.descriptor.params.len().min(4);
        let rc = unsafe {
            run_fn(
                self.kernel_idx,
                &in_v,
                &out_v,
                if pcount == 0 {
                    std::ptr::null()
                } else {
                    prepared.as_ptr()
                },
                pcount,
            )
        };
        map_status(rc, &self.label, self.descriptor.id.as_str())
    }
}

struct LegacyRmsBrickKernel {
    plugin: Arc<LoadedPlugin>,
    descriptor: OperatorDescriptor,
    label: String,
}

impl KernelMeta for LegacyRmsBrickKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::MojoCpu
    }

    fn backend_label(&self) -> &str {
        &self.label
    }
}

impl BrickKernel for LegacyRmsBrickKernel {
    type Prepared = usize;

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let hw = params.get_usize("half_window", 6).clamp(1, 64);
        TilePattern::Stencil3D {
            il_pad: 0,
            xl_pad: 0,
            z_pad: hw,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        Ok(params.get_usize("half_window", 6).clamp(1, 64))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let f = self.plugin.legacy_rms_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: -1,
            message: "Missing seis_mojo_rms_energy".into(),
        })?;
        let in_v = LegacyCBrickView {
            ptr: inputs[0].data.as_ptr(),
            layout: inputs[0].layout,
            dt_ms: ctx.dt_ms(),
        };
        let out_v = LegacyCBrickViewMut {
            ptr: outputs[0].data.as_mut_ptr(),
            layout: outputs[0].layout,
            dt_ms: ctx.dt_ms(),
        };
        let rc = unsafe { f(&in_v, &out_v, *prepared) };
        map_status(rc, &self.label, self.descriptor.id.as_str())
    }
}

struct LegacySimBrickKernel {
    plugin: Arc<LoadedPlugin>,
    descriptor: OperatorDescriptor,
    label: String,
}

impl KernelMeta for LegacySimBrickKernel {
    fn descriptor(&self) -> &OperatorDescriptor {
        &self.descriptor
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::MojoCpu
    }

    fn backend_label(&self) -> &str {
        &self.label
    }
}

impl BrickKernel for LegacySimBrickKernel {
    type Prepared = (usize, usize, usize);

    fn tile_pattern(&self, params: &ParamMap) -> TilePattern {
        let il = params.get_usize("il_stepout", 1).clamp(1, 4);
        let xl = params.get_usize("xl_stepout", 1).clamp(1, 4);
        let zw = params.get_usize("half_window", 6).clamp(1, 32);
        TilePattern::Stencil3D {
            il_pad: il,
            xl_pad: xl,
            z_pad: zw,
        }
    }

    fn prepare(&self, params: &ParamMap, _survey: &SurvInfo) -> Result<Self::Prepared, OpError> {
        Ok((
            params.get_usize("il_stepout", 1).clamp(1, 4),
            params.get_usize("xl_stepout", 1).clamp(1, 4),
            params.get_usize("half_window", 6).clamp(1, 32),
        ))
    }

    fn eval_tile(
        &self,
        prepared: &Self::Prepared,
        inputs: &[BrickView<'_>],
        outputs: &mut [BrickViewMut<'_>],
        ctx: &KernelCtx<'_>,
    ) -> Result<(), OpError> {
        ctx.check_cancelled()?;
        let f = self.plugin.legacy_sim_fn.ok_or_else(|| OpError::BackendFault {
            backend: self.label.clone(),
            code: -1,
            message: "Missing seis_mojo_similarity".into(),
        })?;
        let in_v = LegacyCBrickView {
            ptr: inputs[0].data.as_ptr(),
            layout: inputs[0].layout,
            dt_ms: ctx.dt_ms(),
        };
        let out_v = LegacyCBrickViewMut {
            ptr: outputs[0].data.as_mut_ptr(),
            layout: outputs[0].layout,
            dt_ms: ctx.dt_ms(),
        };
        let rc = unsafe { f(&in_v, &out_v, prepared.0, prepared.1, prepared.2) };
        map_status(rc, &self.label, self.descriptor.id.as_str())
    }
}

fn c_bytes_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "custom_kernel".to_string()
    } else {
        trimmed
    }
}

fn legacy_colormap(id: u32) -> ColormapPreset {
    match id {
        0 => ColormapPreset::SeismicRwb,
        1 => ColormapPreset::SeismicBwr,
        2 => ColormapPreset::Grayscale,
        3 => ColormapPreset::Spectrum,
        4 => ColormapPreset::Viridis,
        5 => ColormapPreset::Turbo,
        6 => ColormapPreset::Coherence,
        _ => ColormapPreset::SeismicRwb,
    }
}

impl LoadedPlugin {
    /// Load any SeisTect native plugin shared library (`.so`/`.dylib`/`.dll`), automatically
    /// supporting ABI v3 (`seis_plugin_manifest_json` + `seis_op_execute`) AND shimming legacy
    /// ABI v1/v2 libraries seamlessly!
    pub fn load(path: impl AsRef<Path>) -> Result<LoadedPluginBundle, OpError> {
        let path_buf = path.as_ref().to_path_buf();

        #[cfg(windows)]
        let (load_path, shadow_dll_path) = {
            static SHADOW_SEQ: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(1);
            let seq = SHADOW_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let pid = std::process::id();
            let tmp = std::env::temp_dir().join(format!("seistect_plugin_{pid}_{seq}.dll"));
            if std::fs::copy(&path_buf, &tmp).is_ok() {
                (tmp.clone(), Some(tmp))
            } else {
                (path_buf.clone(), None)
            }
        };
        #[cfg(not(windows))]
        let load_path = path_buf.clone();

        let lib = unsafe { Library::new(&load_path) }
            .map_err(|e| OpError::PluginLoad(format!("Failed loading {}: {e}", path_buf.display())))?;

        // Check ABI v3 first (`seis_plugin_abi_version` == 3 or `seis_plugin_manifest_json` present).
        let v3_abi = unsafe { lib.get::<PluginAbiVersionFn>(b"seis_plugin_abi_version\0") }
            .ok()
            .map(|f| unsafe { (*f)() });
        let manifest_fn = unsafe {
            lib.get::<PluginManifestJsonFn>(b"seis_plugin_manifest_json\0")
                .ok()
                .map(|s| *s)
        };
        let execute_fn = unsafe {
            lib.get::<PluginOpExecuteFn>(b"seis_op_execute\0")
                .ok()
                .map(|s| *s)
        };

        if v3_abi == Some(SEIS_PLUGIN_ABI_V3) || (manifest_fn.is_some() && execute_fn.is_some()) {
            let m_fn = manifest_fn.ok_or_else(|| {
                OpError::PluginLoad("ABI v3 plugin missing seis_plugin_manifest_json".into())
            })?;
            let e_fn = execute_fn.ok_or_else(|| {
                OpError::PluginLoad("ABI v3 plugin missing seis_op_execute".into())
            })?;
            let prep_fn = unsafe {
                lib.get::<PluginOpPrepareFn>(b"seis_op_prepare\0")
                    .ok()
                    .map(|s| *s)
            };
            let destroy_fn = unsafe {
                lib.get::<PluginOpDestroyFn>(b"seis_op_destroy\0")
                    .ok()
                    .map(|s| *s)
            };
            let unfault_solve_3d_fn = unsafe {
                lib.get::<PluginUnfaultSolve3DFn>(b"seis_unfault_solve_3d\0")
                    .ok()
                    .map(|s| *s)
            };

            let mut manifest_len: usize = 0;
            let manifest_ptr = unsafe { m_fn(&mut manifest_len) };
            if manifest_ptr.is_null() || manifest_len == 0 {
                return Err(OpError::PluginLoad("Plugin returned empty manifest JSON".into()));
            }
            let manifest_bytes = unsafe { std::slice::from_raw_parts(manifest_ptr, manifest_len) };
            let manifest_str = std::str::from_utf8(manifest_bytes).map_err(|e| {
                OpError::PluginLoad(format!("Plugin manifest is not valid UTF-8: {e}"))
            })?;

            let fname = path_buf
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("plugin")
                .to_string();
            let plugin = Arc::new(Self {
                _library: Some(Arc::new(lib)),
                source_path: Some(path_buf),
                #[cfg(windows)]
                shadow_dll_path,
                abi_version: SEIS_PLUGIN_ABI_V3,
                label: format!("Plugin ABI v3 ({fname})"),
                prepare_fn: prep_fn,
                execute_fn: Some(e_fn),
                destroy_fn,
                unfault_solve_3d_fn,
                legacy_rms_fn: None,
                legacy_sim_fn: None,
                legacy_run_fn: None,
            });
            return Self::build_v3_bundle(plugin, manifest_str);
        }

        // Fallback: legacy ABI v1 / v2 shim!
        let legacy_ver = unsafe { lib.get::<PluginAbiVersionFn>(b"seis_mojo_abi_version\0") }
            .ok()
            .map(|f| unsafe { (*f)() })
            .unwrap_or(SEIS_PLUGIN_ABI_V1);
        if legacy_ver != SEIS_PLUGIN_ABI_V1 && legacy_ver != SEIS_PLUGIN_ABI_V2 {
            return Err(OpError::PluginLoad(format!(
                "Unsupported plugin ABI version {legacy_ver}"
            )));
        }

        let legacy_rms_fn = unsafe {
            lib.get::<LegacyRmsFn>(b"seis_mojo_rms_energy\0")
                .ok()
                .map(|s| *s)
        };
        let legacy_sim_fn = unsafe {
            lib.get::<LegacySimFn>(b"seis_mojo_similarity\0")
                .ok()
                .map(|s| *s)
        };
        let count_fn = unsafe {
            lib.get::<LegacyCountFn>(b"seis_mojo_kernel_count\0")
                .ok()
                .map(|s| *s)
        };
        let meta_fn = unsafe {
            lib.get::<LegacyMetaFn>(b"seis_mojo_kernel_meta\0")
                .ok()
                .map(|s| *s)
        };
        let legacy_run_fn = unsafe {
            lib.get::<LegacyRunFn>(b"seis_mojo_run_kernel\0")
                .ok()
                .map(|s| *s)
        };

        let mut raw_metas = Vec::new();
        if let (Some(cf), Some(mf), Some(_)) = (count_fn, meta_fn, legacy_run_fn) {
            let n = unsafe { cf() }.min(64);
            for i in 0..n {
                let mut raw = LegacyCKernelMeta::default();
                if unsafe { mf(i, &mut raw) } == 0 {
                    raw_metas.push((i, raw));
                }
            }
        }

        if legacy_rms_fn.is_none() && legacy_sim_fn.is_none() && raw_metas.is_empty() {
            return Err(OpError::PluginLoad(
                "Shared library exported neither ABI v3 nor legacy seis_mojo_* symbols".into(),
            ));
        }

        let fname = path_buf
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("legacy_plugin")
            .to_string();
        let plugin = Arc::new(Self {
            _library: Some(Arc::new(lib)),
            source_path: Some(path_buf),
            #[cfg(windows)]
            shadow_dll_path,
            abi_version: legacy_ver,
            label: format!("Mojo ABI v{legacy_ver} Shim ({fname})"),
            prepare_fn: None,
            execute_fn: None,
            destroy_fn: None,
            unfault_solve_3d_fn: None,
            legacy_rms_fn,
            legacy_sim_fn,
            legacy_run_fn,
        });

        let mut brick_kernels: Vec<Arc<dyn crate::kernel::DynBrickKernel>> = Vec::new();
        if legacy_rms_fn.is_some() {
            brick_kernels.push(Arc::new(LegacyRmsBrickKernel {
                plugin: Arc::clone(&plugin),
                label: format!("Mojo SIMD ({fname})"),
                descriptor: OperatorDescriptor {
                    id: OperatorId::new("seis.attrib.rms_energy"),
                    version: 1,
                    name: "RMS Energy".into(),
                    category: OperatorCategory::AmplitudeEnergy,
                    description: "Sliding-window Root-Mean-Square seismic energy".into(),
                    safety_tier: crate::schema::SafetyTier::InterpretationEdit,
                    job_class: crate::schema::JobClass::ComputeHeavy,
                    inputs: vec![PortSpec::volume("seismic", "Seismic")],
                    outputs: vec![PortSpec::volume_styled(
                        "rms",
                        "RMS Energy",
                        VolumeRole::Attribute,
                        ColormapPreset::Viridis,
                        false,
                    )],
                    params: vec![ParamSpec::int("half_window", "Half Window", 6, 1, 64)],
                    execution: ExecutionHint::Stencil3D {
                        il_pad: 0,
                        xl_pad: 0,
                        z_pad: 6,
                    },
                    display: DisplayHints {
                        colormap: ColormapPreset::Viridis,
                        symmetric: false,
                        role: VolumeRole::Attribute,
                        accent_hex: None,
                    },
                    aliases: vec!["rms".into(), "rms_energy".into()],
                    doc: None,
                },
            }));
        }
        if legacy_sim_fn.is_some() {
            brick_kernels.push(Arc::new(LegacySimBrickKernel {
                plugin: Arc::clone(&plugin),
                label: format!("Mojo SIMD ({fname})"),
                descriptor: OperatorDescriptor {
                    id: OperatorId::new("seis.attrib.similarity"),
                    version: 1,
                    name: "Similarity / Coherence".into(),
                    category: OperatorCategory::GeometryContinuity,
                    description: "Multi-trace waveform similarity / discontinuity coherence".into(),
                    safety_tier: crate::schema::SafetyTier::InterpretationEdit,
                    job_class: crate::schema::JobClass::ComputeHeavy,
                    inputs: vec![PortSpec::volume("seismic", "Seismic")],
                    outputs: vec![PortSpec::volume_styled(
                        "similarity",
                        "Similarity",
                        VolumeRole::StructureCoherence,
                        ColormapPreset::Coherence,
                        false,
                    )],
                    params: vec![
                        ParamSpec::int("il_stepout", "IL Stepout", 1, 1, 4),
                        ParamSpec::int("xl_stepout", "XL Stepout", 1, 1, 4),
                        ParamSpec::int("half_window", "Z Half Window", 6, 1, 32),
                    ],
                    execution: ExecutionHint::Stencil3D {
                        il_pad: 1,
                        xl_pad: 1,
                        z_pad: 6,
                    },
                    display: DisplayHints {
                        colormap: ColormapPreset::Coherence,
                        symmetric: false,
                        role: VolumeRole::StructureCoherence,
                        accent_hex: None,
                    },
                    aliases: vec!["similarity".into(), "coherence".into()],
                    doc: None,
                },
            }));
        }
        for (idx, raw) in raw_metas {
            let name = {
                let s = c_bytes_to_string(&raw.name);
                if s.is_empty() {
                    format!("Custom Kernel #{idx}")
                } else {
                    s
                }
            };
            let desc_text = c_bytes_to_string(&raw.description);
            let cmap = legacy_colormap(raw.colormap_id);
            let sym = raw.symmetric != 0;
            let pcount = (raw.param_count as usize).min(4);
            let mut params = Vec::with_capacity(pcount);
            for pi in 0..pcount {
                let pname = {
                    let s = c_bytes_to_string(&raw.param_names[pi]);
                    if s.is_empty() {
                        format!("Param {}", pi + 1)
                    } else {
                        s
                    }
                };
                let min = if raw.param_mins[pi].is_finite() {
                    raw.param_mins[pi]
                } else {
                    0.0
                };
                let max = if raw.param_maxs[pi].is_finite() && raw.param_maxs[pi] > min {
                    raw.param_maxs[pi]
                } else {
                    min + 1.0
                };
                let def = if raw.param_defaults[pi].is_finite() {
                    raw.param_defaults[pi].clamp(min, max)
                } else {
                    min
                };
                params.push(ParamSpec::float(slugify(&pname), pname, def, min, max));
            }
            let il_pad = raw.il_stepout.min(16);
            let xl_pad = raw.xl_stepout.min(16);
            let z_pad = raw.z_stepout.min(64);
            let exec = if il_pad == 0 && xl_pad == 0 && z_pad == 0 {
                ExecutionHint::Pointwise
            } else {
                ExecutionHint::Stencil3D {
                    il_pad,
                    xl_pad,
                    z_pad,
                }
            };
            let op_id = format!("mojo.custom.{}", slugify(&name));
            brick_kernels.push(Arc::new(LegacyCustomBrickKernel {
                plugin: Arc::clone(&plugin),
                kernel_idx: idx,
                label: format!("Mojo ABI v1 ({fname})"),
                descriptor: OperatorDescriptor {
                    id: OperatorId::new(op_id),
                    version: 1,
                    name,
                    category: OperatorCategory::Custom,
                    description: desc_text,
                    safety_tier: crate::schema::SafetyTier::InterpretationEdit,
                    job_class: crate::schema::JobClass::ComputeHeavy,
                    inputs: vec![PortSpec::volume("seismic", "Seismic")],
                    outputs: vec![PortSpec::volume_styled(
                        "out",
                        "Output",
                        VolumeRole::Custom,
                        cmap,
                        sym,
                    )],
                    params,
                    execution: exec,
                    display: DisplayHints {
                        colormap: cmap,
                        symmetric: sym,
                        role: VolumeRole::Custom,
                        accent_hex: None,
                    },
                    aliases: Vec::new(),
                    doc: None,
                },
            }));
        }

        Ok(LoadedPluginBundle {
            plugin,
            brick_kernels,
            grid_kernels: Vec::new(),
            global_ops: Vec::new(),
        })
    }

    /// Construct an ABI v3 plugin bundle directly from in-process `extern "C"` function pointers
    /// (for static linking and deterministic FFI unit tests).
    pub fn from_v3_fns(
        label: impl Into<String>,
        manifest_json: &str,
        prepare_fn: Option<PluginOpPrepareFn>,
        execute_fn: PluginOpExecuteFn,
        destroy_fn: Option<PluginOpDestroyFn>,
    ) -> Result<LoadedPluginBundle, OpError> {
        let plugin = Arc::new(Self {
            _library: None,
            source_path: None,
            #[cfg(windows)]
            shadow_dll_path: None,
            abi_version: SEIS_PLUGIN_ABI_V3,
            label: label.into(),
            prepare_fn,
            execute_fn: Some(execute_fn),
            destroy_fn,
            unfault_solve_3d_fn: None,
            legacy_rms_fn: None,
            legacy_sim_fn: None,
            legacy_run_fn: None,
        });
        Self::build_v3_bundle(plugin, manifest_json)
    }

    /// Execute optional Pure-Mojo `seis_unfault_solve_3d` C-ABI solver when exported by this plugin.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_unfault_solve_3d(
        &self,
        seismic: &VolumeBrick,
        fault_mask: &[f32],
        pair_a: &[i32],
        pair_b: &[i32],
        pair_tz: &[f32],
        pair_w: &[f32],
        w_xy: f32,
        w_z: f32,
        cg_iters: usize,
        cg_tol: f32,
        ctx: &ExecContext,
    ) -> Option<Result<(VolumeBrick, VolumeBrick), OpError>> {
        let f = self.unfault_solve_3d_fn?;
        let (n_il, n_xl, n_z) = (seismic.layout.n_il, seismic.layout.n_xl, seismic.layout.n_z);
        let n_vox = n_il * n_xl * n_z;
        let n_pairs = pair_a.len().min(pair_b.len()).min(pair_tz.len()).min(pair_w.len());
        if n_vox == 0 || fault_mask.len() != n_vox {
            return Some(Err(OpError::Validation(
                "Invalid volume or fault_mask dimensions for seis_unfault_solve_3d".into(),
            )));
        }
        let mut out_unf = VolumeBrick::zeros(n_il, n_xl, n_z);
        let mut out_map = VolumeBrick::zeros(n_il, n_xl, n_z);
        let scope = ctx.scope(0.0, 1.0, "Mojo 3D Unfaulting");
        let bridge = ProgressTrampolineData { scope: &scope };
        let c_ctx = CExecContext {
            abi_version: SEIS_PLUGIN_ABI_V3,
            cancel_flag: ctx.cancel.as_raw_ptr(),
            progress_cb: Some(progress_trampoline),
            log_cb: Some(log_trampoline),
            user_data: (&bridge as *const ProgressTrampolineData<'_>) as *mut c_void,
        };
        let rc = unsafe {
            f(
                seismic.data.as_ptr(),
                fault_mask.as_ptr(),
                if n_pairs > 0 { pair_a.as_ptr() } else { std::ptr::null() },
                if n_pairs > 0 { pair_b.as_ptr() } else { std::ptr::null() },
                if n_pairs > 0 { pair_tz.as_ptr() } else { std::ptr::null() },
                if n_pairs > 0 { pair_w.as_ptr() } else { std::ptr::null() },
                n_pairs,
                out_unf.data.as_mut_ptr(),
                out_map.data.as_mut_ptr(),
                n_il,
                n_xl,
                n_z,
                w_xy,
                w_z,
                cg_iters,
                cg_tol,
                &c_ctx,
            )
        };
        match map_status(rc, &self.label, "seis_unfault_solve_3d") {
            Ok(()) => Some(Ok((out_unf, out_map))),
            Err(e) => Some(Err(e)),
        }
    }

    fn build_v3_bundle(
        plugin: Arc<LoadedPlugin>,
        manifest_json: &str,
    ) -> Result<LoadedPluginBundle, OpError> {
        let entries: Vec<ManifestEntry> = serde_json::from_str(manifest_json).map_err(|e| {
            OpError::PluginLoad(format!("Invalid ABI v3 manifest JSON: {e}"))
        })?;
        if entries.is_empty() {
            return Err(OpError::PluginLoad(
                "ABI v3 manifest contains 0 operators".into(),
            ));
        }

        let mut brick_kernels: Vec<Arc<dyn crate::kernel::DynBrickKernel>> = Vec::new();
        let mut grid_kernels: Vec<Arc<dyn crate::kernel::DynGridKernel2D>> = Vec::new();
        let mut global_ops: Vec<Arc<PluginGlobalOp>> = Vec::new();

        for (op_idx, entry) in entries.into_iter().enumerate() {
            let lbl = format!("{} ({})", entry.backend.label(), plugin.label);
            match entry.descriptor.execution {
                ExecutionHint::Pointwise
                | ExecutionHint::Stencil3D { .. }
                | ExecutionHint::TraceColumn { .. } => {
                    brick_kernels.push(Arc::new(PluginBrickKernel {
                        plugin: Arc::clone(&plugin),
                        op_idx,
                        descriptor: entry.descriptor,
                        backend: entry.backend,
                        label: lbl,
                    }));
                }
                ExecutionHint::Surface2D => {
                    grid_kernels.push(Arc::new(PluginGridKernel2D {
                        plugin: Arc::clone(&plugin),
                        op_idx,
                        descriptor: entry.descriptor,
                        backend: entry.backend,
                        label: lbl,
                    }));
                }
                ExecutionHint::GlobalVolume => {
                    global_ops.push(Arc::new(PluginGlobalOp {
                        plugin: Arc::clone(&plugin),
                        op_idx,
                        descriptor: entry.descriptor,
                        backend: entry.backend,
                        label: lbl,
                    }));
                }
            }
        }

        Ok(LoadedPluginBundle {
            plugin,
            brick_kernels,
            grid_kernels,
            global_ops,
        })
    }
}
