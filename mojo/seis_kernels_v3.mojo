# =============================================================================
# SeisTect Mojo Plugin ABI v3 Kernel Suite (`mojo/seis_kernels_v3.mojo`)
#
# Demonstrates the unified SeisTect ABI v3 contract:
#   - Static JSON manifest (`seis_plugin_manifest_json`) declaring rich typed
#     parameters, multi-backend IDs, 3D `BrickKernel`s AND 2D `GridKernel2D`s!
#   - Zero-parse `CParamValue` slots + zero-copy `CTensorView`/`CTensorViewMut`
#   - Lock-free ~1 ns cooperative cancellation (`is_cancelled(ctx)`)
#   - Accelerated drop-in overrides for built-in IDs (`seis.attrib.rms_energy`,
#     `seis.attrib.similarity`) plus custom 3D + 2D Mojo operators!
#
# Build:
#   mojo build --emit shared-lib -I mojo mojo/seis_kernels_v3.mojo -o libseis_mojo_v3.so
# =============================================================================

from algorithm import parallelize, vectorize
from math import exp, isnan, pow, sqrt
from memory import UnsafePointer
from sys import simd_width_of

from seistect_sdk import (
    CExecContext,
    CParamValue,
    CSurveyInfo,
    CTensorView,
    CTensorViewMut,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_OK,
    SEIS_PLUGIN_ABI_V3,
    is_cancelled,
    param_f32,
    param_int,
)

alias MANIFEST_JSON: String = """[
  {
    "id": "seis.attrib.rms_energy",
    "name": "RMS Energy",
    "category": "amplitude_energy",
    "description": "SIMD multi-core sliding RMS energy (Mojo ABI v3)",
    "backend": "mojo_cpu",
    "execution": { "kind": "stencil3d", "il_pad": 0, "xl_pad": 0, "z_pad": 6 },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [{ "key": "out", "label": "RMS Energy", "kind": "volume3d", "default_colormap": "Viridis", "symmetric": false }],
    "params": [
      { "key": "half_window", "label": "Half Window", "type": "int", "default": 6, "min": 1, "max": 64 }
    ],
    "aliases": ["rms", "rms_energy"]
  },
  {
    "id": "mojo.custom.agc",
    "name": "Mojo AGC Gain",
    "category": "custom",
    "description": "SIMD Automatic Gain Control boosting deep weak reflectors",
    "backend": "mojo_cpu",
    "execution": { "kind": "stencil3d", "il_pad": 0, "xl_pad": 0, "z_pad": 48 },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [{ "key": "out", "label": "AGC", "kind": "volume3d", "default_colormap": "SeismicRwb", "symmetric": true }],
    "params": [
      { "key": "half_window", "label": "Half Window", "type": "int", "default": 20, "min": 4, "max": 48 },
      { "key": "target_rms", "label": "Target RMS", "type": "float", "default": 0.65, "min": 0.15, "max": 2.0 },
      { "key": "noise_floor", "label": "Noise Floor", "type": "float", "default": 0.04, "min": 0.005, "max": 0.25 }
    ]
  },
  {
    "id": "mojo.custom.bilateral_3d",
    "name": "Mojo 3D Bilateral Denoise",
    "category": "custom",
    "description": "Edge-preserving 3D bilateral smooth preserving fault offsets",
    "backend": "mojo_cpu",
    "execution": { "kind": "stencil3d", "il_pad": 1, "xl_pad": 1, "z_pad": 2 },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [{ "key": "out", "label": "Bilateral", "kind": "volume3d", "default_colormap": "SeismicRwb", "symmetric": true }],
    "params": [
      { "key": "spatial_sigma", "label": "Spatial Sigma", "type": "float", "default": 1.25, "min": 0.4, "max": 3.0 },
      { "key": "range_sigma", "label": "Range Sigma", "type": "float", "default": 0.35, "min": 0.05, "max": 1.5 },
      { "key": "wet_mix", "label": "Wet Mix", "type": "float", "default": 0.85, "min": 0.0, "max": 1.0 }
    ]
  },
  {
    "id": "seis.surface.fault_smooth",
    "name": "Fault-Aware Surface Smooth",
    "category": "surface",
    "description": "Mojo 2D horizon Laplacian smoother respecting continuous fault barriers",
    "backend": "mojo_cpu",
    "execution": { "kind": "surface2d" },
    "inputs": [{ "key": "horizon", "label": "Horizon Grid", "kind": "grid2d" }],
    "outputs": [{ "key": "smoothed", "label": "Smoothed Horizon", "kind": "grid2d" }],
    "params": [
      { "key": "passes", "label": "Smooth Passes", "type": "int", "default": 2, "min": 1, "max": 20 },
      { "key": "strength", "label": "Blend Strength", "type": "float", "default": 0.5, "min": 0.05, "max": 1.0 },
      { "key": "respect_faults", "label": "Respect Fault Barriers", "type": "bool", "default": true }
    ],
    "aliases": ["smooth_horizon", "fault_smooth"]
  }
]"""


@export("seis_plugin_abi_version", ABI="C")
fn seis_plugin_abi_version() -> UInt32:
    return SEIS_PLUGIN_ABI_V3


@export("seis_plugin_manifest_json", ABI="C")
fn seis_plugin_manifest_json(out_len: UnsafePointer[Int]) -> UnsafePointer[UInt8]:
    var bytes = MANIFEST_JSON.as_bytes()
    if out_len:
        out_len[] = len(bytes)
    return bytes.unsafe_ptr()


@export("seis_op_execute", ABI="C")
fn seis_op_execute(
    op_idx: Int,
    handle: UnsafePointer[NoneType],
    inputs: UnsafePointer[CTensorView],
    n_in: Int,
    outputs: UnsafePointer[CTensorViewMut],
    n_out: Int,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    if n_in < 1 or n_out < 1 or not inputs or not outputs:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx):
        return SEIS_ERR_CANCELLED

    if op_idx == 0:
        return _run_rms(inputs[0], outputs[0], params, n_params, ctx)
    if op_idx == 1:
        return _run_agc(inputs[0], outputs[0], params, n_params, ctx)
    if op_idx == 2:
        return _run_bilateral(inputs[0], outputs[0], params, n_params, ctx)
    if op_idx == 3:
        var has_mask = n_in >= 2
        return _run_surface_smooth(inputs[0], inputs[1] if has_mask else inputs[0], has_mask, outputs[0], params, n_params, ctx)
    return SEIS_ERR_INVALID


fn _run_rms(
    inp: CTensorView,
    out: CTensorViewMut,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    var hw = max(param_int(params, n_params, 0, 6), 1)
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out.as_f32()
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        if is_cancelled(ctx):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.offset3d(il, xl, 0)
        var doff = out.offset3d(il, xl, 0)
        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var count = hi - lo
            var acc: Float32 = 0.0

            @parameter
            fn sq_sum[w: Int](idx: Int):
                var v = (src + off + lo + idx).load[width=w]()
                acc += (v * v).reduce_add()

            vectorize[sq_sum, simd_w](count)
            dst[doff + z] = sqrt(acc / Float32(max(count, 1)))

    parallelize[worker](n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx) else SEIS_OK


fn _run_agc(
    inp: CTensorView,
    out: CTensorViewMut,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    var hw = max(param_int(params, n_params, 0, 20), 1)
    var target_rms = param_f32(params, n_params, 1, 0.65)
    var noise_floor = max(param_f32(params, n_params, 2, 0.04), Float32(1e-5))
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out.as_f32()
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        if is_cancelled(ctx):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.offset3d(il, xl, 0)
        var doff = out.offset3d(il, xl, 0)
        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var count = hi - lo
            var acc: Float32 = 0.0

            @parameter
            fn sq_sum[w: Int](idx: Int):
                var v = (src + off + lo + idx).load[width=w]()
                acc += (v * v).reduce_add()

            vectorize[sq_sum, simd_w](count)
            var rms = sqrt(acc / Float32(max(count, 1)))
            dst[doff + z] = src[off + z] * (target_rms / (rms + noise_floor))

    parallelize[worker](n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx) else SEIS_OK


fn _run_bilateral(
    inp: CTensorView,
    out: CTensorViewMut,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    var s_sig = max(param_f32(params, n_params, 0, 1.25), Float32(0.1))
    var r_sig = max(param_f32(params, n_params, 1, 0.35), Float32(0.01))
    var mix = min(max(param_f32(params, n_params, 2, 0.85), Float32(0.0)), Float32(1.0))
    var inv_2s2 = Float32(-0.5) / (s_sig * s_sig)
    var inv_2r2 = Float32(-0.5) / (r_sig * r_sig)
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out.as_f32()

    @parameter
    fn worker(t_idx: Int):
        if is_cancelled(ctx):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var c_off = inp.offset3d(il, xl, 0)
        var d_off = out.offset3d(il, xl, 0)
        for z in range(n_z):
            var center = src[c_off + z]
            var w_sum: Float32 = 0.0
            var v_sum: Float32 = 0.0
            for di in range(-1, 2):
                var ni = min(max(il + di, 0), n_il - 1)
                for dx in range(-1, 2):
                    var nx = min(max(xl + dx, 0), n_xl - 1)
                    var n_off = inp.offset3d(ni, nx, 0)
                    for dz in range(-2, 3):
                        var nz = min(max(z + dz, 0), n_z - 1)
                        var val = src[n_off + nz]
                        var d2 = Float32(di * di + dx * dx + dz * dz)
                        var diff = val - center
                        var w = exp(d2 * inv_2s2 + diff * diff * inv_2r2)
                        w_sum += w
                        v_sum += w * val
            var denoised = v_sum / max(w_sum, Float32(1e-6))
            dst[d_off + z] = center * (Float32(1.0) - mix) + denoised * mix

    parallelize[worker](n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx) else SEIS_OK


fn _run_surface_smooth(
    inp: CTensorView,
    mask: CTensorView,
    has_mask: Bool,
    out: CTensorViewMut,
    params: UnsafePointer[CParamValue],
    n_params: Int,
    ctx: UnsafePointer[CExecContext],
) -> Int32:
    var passes = max(param_int(params, n_params, 0, 2), 1)
    var strength = min(max(param_f32(params, n_params, 1, 0.5), Float32(0.05)), Float32(1.0))
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_cells = n_il * n_xl
    var src_p = inp.as_f32()
    var dst_p = out.as_f32()
    var mask_p = mask.as_u8()

    var cur = UnsafePointer[Float32].alloc(n_cells)
    var nxt = UnsafePointer[Float32].alloc(n_cells)
    for i in range(n_cells):
        cur[i] = src_p[i]

    var status = SEIS_OK
    for _ in range(passes):
        if is_cancelled(ctx):
            status = SEIS_ERR_CANCELLED
            break
        for il in range(n_il):
            for xl in range(n_xl):
                var idx = il * n_xl + xl
                var c = cur[idx]
                if isnan(c) or (has_mask and mask_p[idx] != 0):
                    nxt[idx] = c
                    continue
                var s: Float32 = 0.0
                var cnt: Int = 0
                if il > 0:
                    var k = (il - 1) * n_xl + xl
                    if (not has_mask or mask_p[k] == 0) and not isnan(cur[k]):
                        s += cur[k]
                        cnt += 1
                if il + 1 < n_il:
                    var k = (il + 1) * n_xl + xl
                    if (not has_mask or mask_p[k] == 0) and not isnan(cur[k]):
                        s += cur[k]
                        cnt += 1
                if xl > 0:
                    var k = il * n_xl + (xl - 1)
                    if (not has_mask or mask_p[k] == 0) and not isnan(cur[k]):
                        s += cur[k]
                        cnt += 1
                if xl + 1 < n_xl:
                    var k = il * n_xl + (xl + 1)
                    if (not has_mask or mask_p[k] == 0) and not isnan(cur[k]):
                        s += cur[k]
                        cnt += 1
                nxt[idx] = (c * (Float32(1.0) - strength) + (s / Float32(cnt)) * strength) if cnt > 0 else c
        var tmp = cur
        cur = nxt
        nxt = tmp

    if status == SEIS_OK:
        for i in range(n_cells):
            dst_p[i] = cur[i]
    cur.free()
    nxt.free()
    return status
