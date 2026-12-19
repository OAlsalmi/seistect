# =============================================================================
# SeisTect Native Plugin ABI v3 — Mojo SDK (`mojo/seistect_sdk.mojo`)
#
# Shared zero-copy ABI v3 structs & helpers matching `crates/seis-ops/src/abi_v3.rs`:
#   - `CExecContext`: ~1 ns cooperative cancellation (`is_cancelled`) + throttled
#     progress & log callbacks (`report_progress`, `log_message`)
#   - `CTensorView` / `CTensorViewMut`: 3D `VolumeBrick3D`, 2D `Grid2D`, 1D `Curve1D`,
#     and 2D `Mask2DU8` fault-barrier masks
#   - `CParamValue`: zero-parse typed parameter slots matching manifest order
#   - `CSurveyInfo`: survey geometry passed to `seis_op_prepare`
# =============================================================================

from memory import UnsafePointer

alias SEIS_PLUGIN_ABI_V3: UInt32 = 3

alias SEIS_OK: Int32 = 0
alias SEIS_ERR_CANCELLED: Int32 = 1
alias SEIS_ERR_INVALID: Int32 = -1
alias SEIS_ERR_RUNTIME: Int32 = -2

alias TENSOR_VOLUME_3D: Int32 = 0
alias TENSOR_GRID_2D: Int32 = 1
alias TENSOR_CURVE_1D: Int32 = 2
alias TENSOR_MASK_2D_U8: Int32 = 3

alias PARAM_FLOAT: UInt32 = 0
alias PARAM_INT: UInt32 = 1
alias PARAM_BOOL: UInt32 = 2
alias PARAM_ENUM_IDX: UInt32 = 3
alias PARAM_RANGE_F32: UInt32 = 4
alias PARAM_UTF8_STR: UInt32 = 5

alias CProgressFn = fn (
    UnsafePointer[NoneType], UInt64, UInt64, UnsafePointer[UInt8]
) -> None
alias CLogFn = fn (UnsafePointer[NoneType], UInt32, UnsafePointer[UInt8]) -> None


@fieldwise_init
struct CExecContext(Copyable, Movable):
    var abi_version: UInt32
    var cancel_flag: UnsafePointer[UInt32]
    var progress_cb: UnsafePointer[NoneType]
    var log_cb: UnsafePointer[NoneType]
    var user_data: UnsafePointer[NoneType]


@fieldwise_init
struct CTensorView(Copyable, Movable):
    var kind: Int32
    var ptr: UnsafePointer[NoneType]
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
    fn as_f32(self) -> UnsafePointer[Float32]:
        return self.ptr.bitcast[Float32]()

    @always_inline
    fn as_u8(self) -> UnsafePointer[UInt8]:
        return self.ptr.bitcast[UInt8]()

    @always_inline
    fn offset3d(self, il: Int, xl: Int, z: Int) -> Int:
        return il * self.stride0 + xl * self.stride1 + z

    @always_inline
    fn offset2d(self, il: Int, xl: Int) -> Int:
        return il * self.stride0 + xl


@fieldwise_init
struct CTensorViewMut(Copyable, Movable):
    var kind: Int32
    var ptr: UnsafePointer[NoneType]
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
    fn as_f32(self) -> UnsafePointer[Float32]:
        return self.ptr.bitcast[Float32]()

    @always_inline
    fn offset3d(self, il: Int, xl: Int, z: Int) -> Int:
        return il * self.stride0 + xl * self.stride1 + z

    @always_inline
    fn offset2d(self, il: Int, xl: Int) -> Int:
        return il * self.stride0 + xl


@fieldwise_init
struct CParamValue(Copyable, Movable):
    var tag: UInt32
    var f0: Float32
    var f1: Float32
    var i0: Int64
    var str_ptr: UnsafePointer[UInt8]
    var str_len: Int


@fieldwise_init
struct CSurveyInfo(Copyable, Movable):
    var n_il: Int
    var n_xl: Int
    var n_z: Int
    var d_il_m: Float32
    var d_xl_m: Float32
    var dt_ms: Float32
    var z_start: Float32


@always_inline
fn is_cancelled(ctx: UnsafePointer[CExecContext]) -> Bool:
    """~1 ns lock-free cancellation check safe inside hot trace / inline loops."""
    if not ctx:
        return False
    var flag = ctx[].cancel_flag
    if not flag:
        return False
    return flag[] != 0


@always_inline
fn param_f32(
    params: UnsafePointer[CParamValue], n_params: Int, idx: Int, default_val: Float32
) -> Float32:
    if idx < n_params and params:
        return params[idx].f0
    return default_val


@always_inline
fn param_int(
    params: UnsafePointer[CParamValue], n_params: Int, idx: Int, default_val: Int
) -> Int:
    if idx < n_params and params:
        return Int(params[idx].i0)
    return default_val


@always_inline
fn param_bool(
    params: UnsafePointer[CParamValue], n_params: Int, idx: Int, default_val: Bool
) -> Bool:
    if idx < n_params and params:
        return params[idx].i0 != 0
    return default_val
