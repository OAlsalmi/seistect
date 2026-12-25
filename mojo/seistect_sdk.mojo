# =============================================================================
# SeisTect Native Plugin ABI v3 — Mojo 1.1+ SDK (`mojo/seistect_sdk.mojo`)
#
# Shared zero-copy ABI v3 wire types, lifecycle memory helpers, cancellation,
# and progress/log callback trampolines matching `crates/seis-ops/src/abi_v3.rs`
# byte-for-byte on 64-bit targets:
#   - `CExecContext`   (40 bytes): ~1 ns cooperative cancel + progress/log cbs
#   - `CTensorView`    (80 bytes): zero-copy read view (3D / 2D / 1D / Mask2DU8)
#   - `CTensorViewMut` (80 bytes): zero-copy write view
#   - `CParamValue`    (40 bytes): zero-parse typed parameter slot
#   - `CSurveyInfo`    (40 bytes): survey geometry passed to `seis_op_prepare`
#
# Zero Python dependency: compiles directly to a native C-ABI `.so` / `.dylib`.
# =============================================================================

from std.ffi import external_call
from std.memory import Pointer

comptime SEIS_PLUGIN_ABI_V3: UInt32 = 3

comptime SEIS_OK: Int32 = 0
comptime SEIS_ERR_CANCELLED: Int32 = 1
comptime SEIS_ERR_INVALID: Int32 = -1
comptime SEIS_ERR_RUNTIME: Int32 = -2

comptime TENSOR_VOLUME_3D: Int32 = 0
comptime TENSOR_GRID_2D: Int32 = 1
comptime TENSOR_CURVE_1D: Int32 = 2
comptime TENSOR_MASK_2D_U8: Int32 = 3

comptime PARAM_FLOAT: UInt32 = 0
comptime PARAM_INT: UInt32 = 1
comptime PARAM_BOOL: UInt32 = 2
comptime PARAM_ENUM_IDX: UInt32 = 3
comptime PARAM_RANGE_F32: UInt32 = 4
comptime PARAM_UTF8_STR: UInt32 = 5

comptime LOG_DEBUG: UInt32 = 0
comptime LOG_INFO: UInt32 = 1
comptime LOG_WARN: UInt32 = 2
comptime LOG_ERROR: UInt32 = 3

comptime F32Ptr = Pointer[Float32, MutAnyOrigin]
comptime F32ConstPtr = Pointer[Float32, ImmutAnyOrigin]
comptime F64Ptr = Pointer[Float64, MutAnyOrigin]
comptime U8ConstPtr = Pointer[UInt8, ImmutAnyOrigin]
comptime I32Ptr = Pointer[Int32, MutAnyOrigin]
comptime I32ConstPtr = Pointer[Int32, ImmutAnyOrigin]

comptime CProgressFn = def(Int, UInt64, UInt64, Int) thin abi("C") -> None
comptime CLogFn = def(Int, UInt32, Int) thin abi("C") -> None


@fieldwise_init
struct CExecContext(Copyable, ImplicitlyCopyable, Movable):
    var abi_version: UInt32
    var cancel_flag: Int
    var progress_cb: Int
    var log_cb: Int
    var user_data: Int


@fieldwise_init
struct CTensorView(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int32
    var ptr: Int
    var shape0: Int
    var shape1: Int
    var shape2: Int
    var stride0: Int
    var stride1: Int
    var stride2: Int
    var spacing0: Float32
    var spacing1: Float32
    var spacing2: Float32

    @always_inline
    def is_valid(self) -> Bool:
        return self.ptr != 0

    @always_inline
    def as_f32(self) -> F32ConstPtr:
        return F32ConstPtr(unsafe_from_address=self.ptr)

    @always_inline
    def as_u8(self) -> U8ConstPtr:
        return U8ConstPtr(unsafe_from_address=self.ptr)

    @always_inline
    def offset3d(self, il: Int, xl: Int, z: Int) -> Int:
        return il * self.stride0 + xl * self.stride1 + z

    @always_inline
    def offset2d(self, il: Int, xl: Int) -> Int:
        return il * self.stride0 + xl


@fieldwise_init
struct CTensorViewMut(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int32
    var ptr: Int
    var shape0: Int
    var shape1: Int
    var shape2: Int
    var stride0: Int
    var stride1: Int
    var stride2: Int
    var spacing0: Float32
    var spacing1: Float32
    var spacing2: Float32

    @always_inline
    def is_valid(self) -> Bool:
        return self.ptr != 0

    @always_inline
    def as_f32(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=self.ptr)

    @always_inline
    def offset3d(self, il: Int, xl: Int, z: Int) -> Int:
        return il * self.stride0 + xl * self.stride1 + z

    @always_inline
    def offset2d(self, il: Int, xl: Int) -> Int:
        return il * self.stride0 + xl


@fieldwise_init
struct CParamValue(Copyable, ImplicitlyCopyable, Movable):
    var tag: UInt32
    var f0: Float32
    var f1: Float32
    var i0: Int64
    var str_ptr: Int
    var str_len: Int


@fieldwise_init
struct CSurveyInfo(Copyable, ImplicitlyCopyable, Movable):
    var n_il: Int
    var n_xl: Int
    var n_z: Int
    var d_il_m: Float32
    var d_xl_m: Float32
    var dt_ms: Float32
    var z_start: Float32


# --- Zero-overhead C heap helpers for deterministic prepare/destroy handles ---


@always_inline
def c_calloc_bytes(count: Int, elem_bytes: Int) -> Int:
    """Allocate zero-initialized native memory (returns 0 on OOM/invalid size)."""
    if count <= 0 or elem_bytes <= 0:
        return 0
    return external_call["calloc", Int](count, elem_bytes)


@always_inline
def c_free_addr(addr: Int):
    """Release memory allocated by `c_calloc_bytes` (safe on 0/null)."""
    if addr != 0:
        external_call["free", NoneType](addr)


@always_inline
def c_alloc_f32(count: Int) -> Int:
    return c_calloc_bytes(count, 4)


@always_inline
def c_alloc_f64(count: Int) -> Int:
    return c_calloc_bytes(count, 8)


@always_inline
def c_alloc_i32(count: Int) -> Int:
    return c_calloc_bytes(count, 4)


@always_inline
def c_zero_f32(ptr_addr: Int, count: Int):
    if ptr_addr != 0 and count > 0:
        _ = external_call["memset", Int](ptr_addr, Int32(0), count * 4)


@always_inline
def c_copy_f32(dst_addr: Int, src_addr: Int, count: Int):
    if dst_addr != 0 and src_addr != 0 and count > 0:
        _ = external_call["memcpy", Int](dst_addr, src_addr, count * 4)


@always_inline
def ensure_mojo_runtime():
    """Ensure Mojo's AsyncRT CPU threadpool is initialized when invoked from an external
    Rust/C++ host via C-ABI (without a Mojo `main()` or `PyInit_*` bootstrap)."""
    var cur = external_call["KGEN_CompilerRT_AsyncRT_GetCurrentCPUDevice", Int]()
    if cur == 0:
        _ = external_call["KGEN_CompilerRT_AsyncRT_GetOrCreateCPUDevice", Int]()


# --- Execution context helpers (~1 ns cancel + throttled progress / logs) ---


@always_inline
def is_cancelled(ctx_addr: Int) -> Bool:
    """~1 ns lock-free cancellation poll safe inside hot trace / inline loops."""
    if ctx_addr == 0:
        return False
    var ctx = Pointer[CExecContext, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var flag_addr = ctx[].cancel_flag
    if flag_addr == 0:
        return False
    return Pointer[UInt32, ImmutAnyOrigin](unsafe_from_address=flag_addr)[] != 0


@always_inline
def report_progress(ctx_addr: Int, done: Int, total: Int, stage_cstr: StaticString):
    """Report staged progress back to Rust `ProgressScope` (throttled on Rust side)."""
    if ctx_addr == 0:
        return
    var ctx = Pointer[CExecContext, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var cb_addr = ctx[].progress_cb
    if cb_addr == 0:
        return
    var cb_ptr = Pointer[CProgressFn, ImmutAnyOrigin](
        unsafe_from_address=Int(Pointer(to=cb_addr))
    )
    var d = UInt64(done if done > 0 else 0)
    var t = UInt64(total if total > 0 else 1)
    cb_ptr[](ctx[].user_data, d, t, Int(stage_cstr.unsafe_ptr()))


@always_inline
def log_message(ctx_addr: Int, level: UInt32, msg_cstr: StaticString):
    """Emit a structured log line into SeisTect's job provenance / diagnostic stream."""
    if ctx_addr == 0:
        return
    var ctx = Pointer[CExecContext, ImmutAnyOrigin](unsafe_from_address=ctx_addr)
    var cb_addr = ctx[].log_cb
    if cb_addr == 0:
        return
    var cb_ptr = Pointer[CLogFn, ImmutAnyOrigin](
        unsafe_from_address=Int(Pointer(to=cb_addr))
    )
    cb_ptr[](ctx[].user_data, level, Int(msg_cstr.unsafe_ptr()))


# --- Typed zero-parse parameter slot readers ---


@always_inline
def param_f32(params_addr: Int, n_params: Int, idx: Int, default_val: Float32) -> Float32:
    if params_addr != 0 and idx >= 0 and idx < n_params:
        var p = Pointer[CParamValue, ImmutAnyOrigin](unsafe_from_address=params_addr)
        return p[unsafe_offset=idx].f0
    return default_val


@always_inline
def param_int(params_addr: Int, n_params: Int, idx: Int, default_val: Int) -> Int:
    if params_addr != 0 and idx >= 0 and idx < n_params:
        var p = Pointer[CParamValue, ImmutAnyOrigin](unsafe_from_address=params_addr)
        return Int(p[unsafe_offset=idx].i0)
    return default_val


@always_inline
def param_bool(params_addr: Int, n_params: Int, idx: Int, default_val: Bool) -> Bool:
    if params_addr != 0 and idx >= 0 and idx < n_params:
        var p = Pointer[CParamValue, ImmutAnyOrigin](unsafe_from_address=params_addr)
        return p[unsafe_offset=idx].i0 != 0
    return default_val


@always_inline
def param_enum_idx(params_addr: Int, n_params: Int, idx: Int, default_val: Int) -> Int:
    if params_addr != 0 and idx >= 0 and idx < n_params:
        var p = Pointer[CParamValue, ImmutAnyOrigin](unsafe_from_address=params_addr)
        return Int(p[unsafe_offset=idx].i0)
    return default_val
