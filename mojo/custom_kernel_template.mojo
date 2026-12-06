# =============================================================================
# SeisTect Custom Mojo Kernel Starter Template
#
# Edit the math inside `_run_my_kernel`, save the file, and click
# "Compile & Hot-Reload .mojo" (or enable Auto-Watch) inside SeisTect's
# Mojo Studio to immediately run your custom SIMD code on 3D slices,
# 2D sections, or bake it directly into the 3D seismic volume!
# =============================================================================

from algorithm import parallelize, vectorize
from collections import InlineArray
from math import tanh
from memory import UnsafePointer
from sys import simd_width_of


@fieldwise_init
struct BrickLayout(Copyable, Movable):
    var n_il: Int
    var n_xl: Int
    var n_z: Int
    var stride_il: Int
    var stride_xl: Int

    @always_inline
    fn offset(self, il: Int, xl: Int, z: Int) -> Int:
        return il * self.stride_il + xl * self.stride_xl + z


@fieldwise_init
struct CBrickView(Copyable, Movable):
    var ptr: UnsafePointer[Float32]
    var layout: BrickLayout
    var dt_ms: Float32


@fieldwise_init
struct CBrickViewMut(Copyable, Movable):
    var ptr: UnsafePointer[Float32]
    var layout: BrickLayout
    var dt_ms: Float32


struct CKernelMeta:
    var name: InlineArray[UInt8, 64]
    var description: InlineArray[UInt8, 160]
    var il_stepout: Int
    var xl_stepout: Int
    var z_stepout: Int
    var colormap_id: UInt32
    var symmetric: UInt32
    var param_count: UInt32
    var param_names: InlineArray[UInt8, 128]
    var param_defaults: InlineArray[Float32, 4]
    var param_mins: InlineArray[Float32, 4]
    var param_maxs: InlineArray[Float32, 4]


fn _write_cstr[N: Int](mut dst: InlineArray[UInt8, N], text: String):
    var bytes = text.as_bytes()
    var limit = min(len(bytes), N - 1)
    for i in range(N):
        dst[i] = 0
    for i in range(limit):
        dst[i] = bytes[i]


fn _write_param_name(mut dst: InlineArray[UInt8, 128], slot: Int, text: String):
    var base = slot * 32
    var bytes = text.as_bytes()
    var limit = min(len(bytes), 31)
    for i in range(32):
        dst[base + i] = 0
    for i in range(limit):
        dst[base + i] = bytes[i]


@export("seis_mojo_abi_version", ABI="C")
fn seis_mojo_abi_version() -> UInt32:
    return 1


@export("seis_mojo_kernel_count", ABI="C")
fn seis_mojo_kernel_count() -> Int:
    return 1


@export("seis_mojo_kernel_meta", ABI="C")
fn seis_mojo_kernel_meta(kernel_index: Int, out_meta: UnsafePointer[CKernelMeta]) -> Int32:
    if kernel_index != 0 or not out_meta:
        return -1

    _write_cstr(out_meta[].name, "My Custom Tanh Contrast")
    _write_cstr(out_meta[].description, "SIMD nonlinear contrast enhancer (edit mojo/custom_kernel_template.mojo)")
    out_meta[].il_stepout = 0
    out_meta[].xl_stepout = 0
    out_meta[].z_stepout = 0
    out_meta[].colormap_id = 0  # 0=Rwb, 1=Bwr, 2=Gray, 3=Spectrum, 4=Viridis, 5=Turbo, 6=Coherence
    out_meta[].symmetric = 1
    out_meta[].param_count = 2
    _write_param_name(out_meta[].param_names, 0, "Drive")
    out_meta[].param_defaults[0] = 2.2
    out_meta[].param_mins[0] = 0.2
    out_meta[].param_maxs[0] = 8.0
    _write_param_name(out_meta[].param_names, 1, "Scale")
    out_meta[].param_defaults[1] = 1.0
    out_meta[].param_mins[1] = 0.1
    out_meta[].param_maxs[1] = 3.0
    return 0


@export("seis_mojo_run_kernel", ABI="C")
fn seis_mojo_run_kernel(
    kernel_index: Int,
    in_view_ptr: UnsafePointer[CBrickView],
    out_view_ptr: UnsafePointer[CBrickViewMut],
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    if kernel_index != 0:
        return -1

    var inp = in_view_ptr[]
    var out = out_view_ptr[]
    var drive: Float32 = params[0] if (param_count > 0 and params) else 2.2
    var scale: Float32 = params[1] if (param_count > 1 and params) else 1.0

    var n_traces = inp.layout.n_il * inp.layout.n_xl
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var src = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        @parameter
        fn vec_op[w: Int](z: Int):
            var v = (inp.ptr + src + z).load[width=w]()
            var res = tanh(v * drive) * scale
            (out.ptr + dst + z).store(res)

        vectorize[vec_op, simd_w](n_z)

    parallelize[worker](n_traces)
    return 0
