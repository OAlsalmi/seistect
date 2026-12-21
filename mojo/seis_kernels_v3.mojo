# =============================================================================
# SeisTect Pure-Mojo 1.1+ Native Plugin ABI v3 Suite (`mojo/seis_kernels_v3.mojo`)
#
# ZERO Python dependency! Compiles directly to `libseis_mojo_v3.so` via:
#   mojo build --emit shared-lib -I mojo mojo/seis_kernels_v3.mojo -o mojo/libseis_mojo_v3.so
#
# Full ABI v3 Lifecycle (`seis_plugin_abi_version`, `seis_plugin_manifest_json`,
# `seis_op_prepare`, `seis_op_execute`, `seis_op_destroy`):
#   - Op 0: `seis.attrib.rms_energy`     (3D BrickKernel, O(N) prefix-sum override)
#   - Op 1: `mojo.custom.agc`            (3D BrickKernel, O(N) AGC gain)
#   - Op 2: `mojo.custom.bilateral_3d`   (3D BrickKernel, edge-preserving denoise)
#   - Op 3: `seis.surface.fault_smooth`  (2D GridKernel2D honoring Mask2DU8 faults)
#   - Op 4: `seis.attrib.gst_dip_set`    (3D BrickKernel, 5-cube tiled GST Dip/Coh/Chaos)
#   - Op 5: `seis.attrib.local_slopes_3d`(3D BrickKernel, 3-cube tiled DipIL/DipXL/Planarity)
#   - Op 6: `mojo.rgt.wu_hale_solve`     (GlobalVolume, lifecycle-managed Wu & Hale PCG solver)
#   - Op 7: `mojo.rgt.resample_column`   (3D TraceColumn, 8-tap Blackman-sinc streaming flatten)
#   - Op 8: `mojo.rgt.native_flatten`    (GlobalVolume, self-contained small/medium 3D flattener)
# =============================================================================

from max.algorithm import parallelize
from std.math import exp, isnan, sqrt
from std.memory import Pointer
from std.sys import size_of

from rgt_math import (
    SincTableHandle,
    WuHaleWorkspace,
    compute_tile_gst_3d,
    resample_column_sinc,
    sinc_table_create,
    sinc_table_destroy,
    solve_wu_hale_pcg_3d,
    wu_hale_workspace_create,
    wu_hale_workspace_destroy,
)
from seistect_sdk import (
    CExecContext,
    CParamValue,
    CSurveyInfo,
    CTensorView,
    CTensorViewMut,
    F32ConstPtr,
    F32Ptr,
    F64Ptr,
    LOG_INFO,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    SEIS_PLUGIN_ABI_V3,
    TENSOR_GRID_2D,
    TENSOR_MASK_2D_U8,
    TENSOR_VOLUME_3D,
    U8ConstPtr,
    c_alloc_f32,
    c_alloc_f64,
    c_calloc_bytes,
    c_free_addr,
    ensure_mojo_runtime,
    is_cancelled,
    log_message,
    param_bool,
    param_f32,
    param_int,
    report_progress,
)

comptime MANIFEST_JSON: StaticString = """[
  {
    "id": "seis.attrib.rms_energy",
    "name": "RMS Energy",
    "category": "amplitude_energy",
    "description": "O(N) prefix-sum multi-core sliding RMS energy (Pure Mojo ABI v3)",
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
    "description": "O(N) Automatic Gain Control boosting deep weak reflectors (Pure Mojo ABI v3)",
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
    "description": "Edge-preserving 3D bilateral smooth preserving fault offsets (Pure Mojo ABI v3)",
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
  },
  {
    "id": "seis.attrib.gst_dip_set",
    "name": "GST Dip, Coherence & Chaos (5 Cubes)",
    "category": "structural",
    "description": "Out-of-core tiled 3D Gradient Structure Tensor DipIL, DipXL, DipMag, Coherence & Chaos in Pure Mojo",
    "backend": "mojo_cpu",
    "execution": { "kind": "stencil3d", "il_pad": 6, "xl_pad": 6, "z_pad": 10 },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [
      { "key": "dip_il", "label": "DipIL", "kind": "volume3d", "default_role": "DipInline", "default_colormap": "SeismicBwr", "symmetric": true },
      { "key": "dip_xl", "label": "DipXL", "kind": "volume3d", "default_role": "DipCrossline", "default_colormap": "SeismicBwr", "symmetric": true },
      { "key": "dip_mag", "label": "DipMag", "kind": "volume3d", "default_role": "DipMagnitude", "default_colormap": "Turbo", "symmetric": false },
      { "key": "coherence", "label": "Coherence", "kind": "volume3d", "default_role": "StructureCoherence", "default_colormap": "Coherence", "symmetric": false },
      { "key": "chaos", "label": "Chaos", "kind": "volume3d", "default_role": "Attribute", "default_colormap": "Turbo", "symmetric": false }
    ],
    "params": [
      { "key": "smooth_xy", "label": "Lateral Smooth", "type": "int", "default": 2, "min": 1, "max": 6 },
      { "key": "smooth_z", "label": "Vertical Smooth", "type": "int", "default": 4, "min": 1, "max": 12 },
      { "key": "max_dip", "label": "Max Dip (samp/trc)", "type": "float", "default": 3.0, "min": 0.5, "max": 8.0 }
    ],
    "aliases": ["gst_dip_set", "gst", "structure_tensor"]
  },
  {
    "id": "seis.attrib.local_slopes_3d",
    "name": "Mojo 3D Local Slopes (DipIL, DipXL, Planarity)",
    "category": "structural",
    "description": "Memory-minimal tiled 3D structure-tensor slope & planarity estimator for streaming flattening",
    "backend": "mojo_cpu",
    "execution": { "kind": "stencil3d", "il_pad": 6, "xl_pad": 6, "z_pad": 10 },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [
      { "key": "dip_il", "label": "DipIL", "kind": "volume3d", "default_role": "DipInline", "default_colormap": "SeismicBwr", "symmetric": true },
      { "key": "dip_xl", "label": "DipXL", "kind": "volume3d", "default_role": "DipCrossline", "default_colormap": "SeismicBwr", "symmetric": true },
      { "key": "planarity", "label": "Planarity", "kind": "volume3d", "default_role": "StructureCoherence", "default_colormap": "Coherence", "symmetric": false }
    ],
    "params": [
      { "key": "smooth_xy", "label": "Lateral Smooth", "type": "int", "default": 2, "min": 1, "max": 6 },
      { "key": "smooth_z", "label": "Vertical Smooth", "type": "int", "default": 4, "min": 1, "max": 12 },
      { "key": "max_dip", "label": "Max Dip (samp/trc)", "type": "float", "default": 3.0, "min": 0.5, "max": 8.0 }
    ],
    "aliases": ["local_slopes_3d"]
  },
  {
    "id": "mojo.rgt.wu_hale_solve",
    "name": "Mojo Wu & Hale 3D RGT PCG Solver",
    "category": "flattening",
    "description": "Pure Mojo SIMD Preconditioned Conjugate Gradient RGT solver (Hale 2010 / Wu & Hale 2015) with horizon pins & fault/unconformity barriers",
    "backend": "mojo_cpu",
    "execution": { "kind": "global_volume" },
    "inputs": [
      { "key": "dip_il", "label": "Dip Inline", "kind": "volume3d" },
      { "key": "dip_xl", "label": "Dip Crossline", "kind": "volume3d" },
      { "key": "planarity", "label": "Slope Weights", "kind": "volume3d" }
    ],
    "outputs": [
      { "key": "rgt", "label": "RGT", "kind": "volume3d", "default_role": "RelativeGeologicTime", "default_colormap": "Spectrum", "symmetric": false }
    ],
    "params": [
      { "key": "sigma1", "label": "Vertical Smooth σ₁", "type": "float", "default": 6.0, "min": 0.5, "max": 24.0 },
      { "key": "sigma2", "label": "Crossline Smooth σ₂", "type": "float", "default": 6.0, "min": 0.5, "max": 24.0 },
      { "key": "sigma3", "label": "Inline Smooth σ₃", "type": "float", "default": 6.0, "min": 0.5, "max": 24.0 },
      { "key": "weight1", "label": "Vertical Grad Weight", "type": "float", "default": 0.01, "min": 0.001, "max": 0.2 },
      { "key": "horizon_weight", "label": "Horizon Pin Weight", "type": "float", "default": 0.85, "min": 0.0, "max": 4.0 },
      { "key": "cg_iters", "label": "Max CG Iterations", "type": "int", "default": 80, "min": 5, "max": 400 },
      { "key": "cg_tol", "label": "CG Tolerance", "type": "float", "default": 0.01, "min": 0.0005, "max": 0.1 },
      { "key": "fix_bottom", "label": "Anchor Bottom Row", "type": "bool", "default": true }
    ]
  },
  {
    "id": "mojo.rgt.resample_column",
    "name": "Mojo RGT 8-Tap Sinc Resampler",
    "category": "flattening",
    "description": "Out-of-core TraceColumn monotonic RGT projection + 8-tap Blackman-sinc seismic flattening",
    "backend": "mojo_cpu",
    "execution": { "kind": "trace_column", "il_pad": 0, "xl_pad": 0 },
    "inputs": [
      { "key": "seismic", "label": "Seismic", "kind": "volume3d" },
      { "key": "rgt", "label": "RGT", "kind": "volume3d" }
    ],
    "outputs": [
      { "key": "flattened", "label": "Flattened", "kind": "volume3d", "default_role": "Flattened", "default_colormap": "PetrelRwb", "symmetric": true },
      { "key": "rgt_out", "label": "Monotonic RGT", "kind": "volume3d", "default_role": "RelativeGeologicTime", "default_colormap": "Spectrum", "symmetric": false }
    ],
    "params": []
  },
  {
    "id": "mojo.rgt.native_flatten",
    "name": "Mojo Wu & Hale Direct 3D Flattener",
    "category": "flattening",
    "description": "End-to-end Pure Mojo Wu & Hale 3D slope + PCG RGT + 8-tap sinc flattener with full lifecycle management",
    "backend": "mojo_cpu",
    "execution": { "kind": "global_volume" },
    "inputs": [{ "key": "seismic", "label": "Seismic", "kind": "volume3d" }],
    "outputs": [
      { "key": "flattened", "label": "Flattened", "kind": "volume3d", "default_role": "Flattened", "default_colormap": "PetrelRwb", "symmetric": true },
      { "key": "rgt", "label": "RGT", "kind": "volume3d", "default_role": "RelativeGeologicTime", "default_colormap": "Spectrum", "symmetric": false }
    ],
    "params": [
      { "key": "sigma", "label": "Preconditioner Smooth σ", "type": "float", "default": 6.0, "min": 1.0, "max": 16.0 },
      { "key": "cg_iters", "label": "Max CG Iterations", "type": "int", "default": 60, "min": 5, "max": 250 },
      { "key": "use_active_horizon_barrier", "label": "Use Active Horizon Barrier", "type": "bool", "default": false }
    ]
  }
]"""


# =============================================================================
# Lifecycle-Managed Opaque Prepare Handles (`seis_op_prepare` / `seis_op_destroy`)
# =============================================================================


@fieldwise_init
struct BilateralPrepared(Copyable, Movable):
    """Precomputed 3×3×5 spatial Gaussian kernel LUT for `mojo.custom.bilateral_3d`."""

    var s_sig: Float32
    var r_sig: Float32
    var inv_2r2: Float32
    var mix: Float32
    var spatial_lut_addr: Int


@fieldwise_init
struct NativeFlattenPrepared(Copyable, Movable):
    """Combined lifecycle handle for Op 8 (`mojo.rgt.native_flatten`): PCG ws + sinc table."""

    var ws_addr: Int
    var sinc_addr: Int


def _bilateral_prepare(params_addr: Int, n_params: Int) -> Int:
    var s_sig = param_f32(params_addr, n_params, 0, Float32(1.25))
    if s_sig < Float32(0.1):
        s_sig = Float32(0.1)
    var r_sig = param_f32(params_addr, n_params, 1, Float32(0.35))
    if r_sig < Float32(0.01):
        r_sig = Float32(0.01)
    var mix = param_f32(params_addr, n_params, 2, Float32(0.85))
    if mix < Float32(0.0):
        mix = Float32(0.0)
    elif mix > Float32(1.0):
        mix = Float32(1.0)

    var h_addr = c_calloc_bytes(1, size_of[BilateralPrepared]())
    if h_addr == 0:
        return 0
    var lut_addr = c_alloc_f32(3 * 3 * 5)
    if lut_addr == 0:
        c_free_addr(h_addr)
        return 0
    var plut = F32Ptr(unsafe_from_address=lut_addr)
    var inv_2s2 = Float32(-0.5) / (s_sig * s_sig)
    var k = 0
    for di in range(-1, 2):
        for dx in range(-1, 2):
            for dz in range(-2, 3):
                var d2 = Float32(di * di + dx * dx + dz * dz)
                plut[unsafe_offset=k] = exp(d2 * inv_2s2)
                k += 1
    var hp = Pointer[BilateralPrepared, MutAnyOrigin](unsafe_from_address=h_addr)
    hp[] = BilateralPrepared(s_sig, r_sig, Float32(-0.5) / (r_sig * r_sig), mix, lut_addr)
    return h_addr


def _bilateral_destroy(h_addr: Int):
    if h_addr == 0:
        return
    var hp = Pointer[BilateralPrepared, MutAnyOrigin](unsafe_from_address=h_addr)
    c_free_addr(hp[].spatial_lut_addr)
    c_free_addr(h_addr)


# =============================================================================
# C-ABI v3 Exported Entry Points (ALL 5 Lifecycle Symbols)
# =============================================================================


@export
def seis_plugin_abi_version() abi("C") -> UInt32:
    return SEIS_PLUGIN_ABI_V3


@export
def seis_plugin_manifest_json(out_len_addr: Int) abi("C") -> Int:
    if out_len_addr != 0:
        Pointer[Int, MutAnyOrigin](unsafe_from_address=out_len_addr)[] = (
            MANIFEST_JSON.byte_length()
        )
    return Int(MANIFEST_JSON.unsafe_ptr())


@export
def seis_op_prepare(
    op_idx: Int,
    params_addr: Int,
    n_params: Int,
    survey_addr: Int,
    ctx_addr: Int,
    out_handle_addr: Int,
) abi("C") -> Int32:
    ensure_mojo_runtime()
    if out_handle_addr == 0 or survey_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var out_h = Pointer[Int, MutAnyOrigin](unsafe_from_address=out_handle_addr)
    out_h[] = 0
    var srv = Pointer[CSurveyInfo, ImmutAnyOrigin](unsafe_from_address=survey_addr)
    if srv[].n_il <= 0 or srv[].n_xl <= 0 or srv[].n_z <= 0:
        return SEIS_ERR_INVALID

    if op_idx == 2:
        var h = _bilateral_prepare(params_addr, n_params)
        if h == 0:
            return SEIS_ERR_RUNTIME
        out_h[] = h
        return SEIS_OK

    if op_idx == 6:
        # Allocate reusable Wu & Hale PCG workspace for the exact solver grid dimensions!
        var ws = wu_hale_workspace_create(srv[].n_il, srv[].n_xl, srv[].n_z)
        if ws == 0:
            return SEIS_ERR_RUNTIME
        out_h[] = ws
        comptime MSG_PREP6: StaticString = "Prepared Mojo Wu & Hale PCG workspace\0"
        log_message(ctx_addr, LOG_INFO, MSG_PREP6)
        return SEIS_OK

    if op_idx == 7:
        # Precompute 513×8 Blackman-windowed sinc table ONCE for all streaming columns!
        var tbl = sinc_table_create()
        if tbl == 0:
            return SEIS_ERR_RUNTIME
        out_h[] = tbl
        return SEIS_OK

    if op_idx == 8:
        var h_addr = c_calloc_bytes(1, size_of[NativeFlattenPrepared]())
        if h_addr == 0:
            return SEIS_ERR_RUNTIME
        var ws = wu_hale_workspace_create(srv[].n_il, srv[].n_xl, srv[].n_z)
        var tbl = sinc_table_create()
        if ws == 0 or tbl == 0:
            wu_hale_workspace_destroy(ws)
            sinc_table_destroy(tbl)
            c_free_addr(h_addr)
            return SEIS_ERR_RUNTIME
        Pointer[NativeFlattenPrepared, MutAnyOrigin](unsafe_from_address=h_addr)[] = (
            NativeFlattenPrepared(ws, tbl)
        )
        out_h[] = h_addr
        return SEIS_OK

    # Ops 0, 1, 3, 4, 5 require no persistent heap handle across parallel tile calls
    return SEIS_OK


@export
def seis_op_destroy(op_idx: Int, handle_addr: Int) abi("C"):
    if handle_addr == 0:
        return
    if op_idx == 2:
        _bilateral_destroy(handle_addr)
    elif op_idx == 6:
        wu_hale_workspace_destroy(handle_addr)
    elif op_idx == 7:
        sinc_table_destroy(handle_addr)
    elif op_idx == 8:
        var hp = Pointer[NativeFlattenPrepared, MutAnyOrigin](unsafe_from_address=handle_addr)
        wu_hale_workspace_destroy(hp[].ws_addr)
        sinc_table_destroy(hp[].sinc_addr)
        c_free_addr(handle_addr)


@export
def seis_op_execute(
    op_idx: Int,
    handle_addr: Int,
    inputs_addr: Int,
    n_in: Int,
    outputs_addr: Int,
    n_out: Int,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) abi("C") -> Int32:
    ensure_mojo_runtime()
    if inputs_addr == 0 or outputs_addr == 0 or n_in < 1 or n_out < 1:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var ins = Pointer[CTensorView, ImmutAnyOrigin](unsafe_from_address=inputs_addr)
    var outs = Pointer[CTensorViewMut, ImmutAnyOrigin](unsafe_from_address=outputs_addr)

    if op_idx == 0:
        return _run_rms(ins[unsafe_offset=0], outs[unsafe_offset=0], params_addr, n_params, ctx_addr)
    if op_idx == 1:
        return _run_agc(ins[unsafe_offset=0], outs[unsafe_offset=0], params_addr, n_params, ctx_addr)
    if op_idx == 2:
        return _run_bilateral(
            handle_addr, ins[unsafe_offset=0], outs[unsafe_offset=0], params_addr, n_params, ctx_addr
        )
    if op_idx == 3:
        var mask_addr = 0
        if n_in >= 2 and ins[unsafe_offset=1].kind == TENSOR_MASK_2D_U8:
            mask_addr = ins[unsafe_offset=1].ptr
        return _run_surface_smooth(
            ins[unsafe_offset=0], mask_addr, outs[unsafe_offset=0], params_addr, n_params, ctx_addr
        )
    if op_idx == 4:
        if n_out < 5:
            return SEIS_ERR_INVALID
        return _run_gst_5cube(ins[unsafe_offset=0], outs, params_addr, n_params, ctx_addr)
    if op_idx == 5:
        if n_out < 3:
            return SEIS_ERR_INVALID
        return _run_local_slopes_3cube(ins[unsafe_offset=0], outs, params_addr, n_params, ctx_addr)
    if op_idx == 6:
        if n_in < 3 or n_out < 1:
            return SEIS_ERR_INVALID
        return _run_wu_hale_solve(
            handle_addr, ins, n_in, outs[unsafe_offset=0], params_addr, n_params, ctx_addr
        )
    if op_idx == 7:
        if n_in < 2 or n_out < 2:
            return SEIS_ERR_INVALID
        var s = ins[unsafe_offset=0]
        var r = ins[unsafe_offset=1]
        var oflat = outs[unsafe_offset=0]
        var orgt = outs[unsafe_offset=1]
        return resample_column_sinc(
            s.ptr, r.ptr, oflat.ptr, orgt.ptr, s.shape0, s.shape1, s.shape2, handle_addr, ctx_addr
        )
    if op_idx == 8:
        if n_out < 2:
            return SEIS_ERR_INVALID
        return _run_native_flatten(
            handle_addr, ins, n_in, outs[unsafe_offset=0], outs[unsafe_offset=1], params_addr, n_params, ctx_addr
        )

    return SEIS_ERR_INVALID


# =============================================================================
# Individual Kernel Implementations
# =============================================================================


def _run_rms(
    inp: CTensorView,
    out_v: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var hw = param_int(params_addr, n_params, 0, 6)
    if hw < 1:
        hw = 1
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out_v.as_f32()

    def worker(t_idx: Int) {var src, var dst, var inp, var out_v, var n_xl, var n_z, var hw, var ctx_addr}:
        if (t_idx & 63) == 0 and is_cancelled(ctx_addr):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.offset3d(il, xl, 0)
        var doff = out_v.offset3d(il, xl, 0)
        var pref = List[Float64](length=n_z + 1, fill=0.0)
        for z in range(n_z):
            var v = Float64(src[unsafe_offset=off + z])
            pref[z + 1] = pref[z] + v * v
        for z in range(n_z):
            var lo = z - hw if z > hw else 0
            var hi = z + hw + 1 if z + hw + 1 < n_z else n_z
            var cnt = Float64(hi - lo if hi > lo else 1)
            var msq = (pref[hi] - pref[lo]) / cnt
            dst[unsafe_offset=doff + z] = Float32(sqrt(msq if msq > 0.0 else 0.0))

    parallelize(worker, n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


def _run_agc(
    inp: CTensorView,
    out_v: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var hw = param_int(params_addr, n_params, 0, 20)
    if hw < 1:
        hw = 1
    var target_rms = param_f32(params_addr, n_params, 1, Float32(0.65))
    var noise_floor = param_f32(params_addr, n_params, 2, Float32(0.04))
    if noise_floor < Float32(1e-5):
        noise_floor = Float32(1e-5)
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out_v.as_f32()

    def worker(t_idx: Int) {
        var src, var dst, var inp, var out_v, var n_xl, var n_z, var hw, var target_rms, var noise_floor, var ctx_addr
    }:
        if (t_idx & 63) == 0 and is_cancelled(ctx_addr):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.offset3d(il, xl, 0)
        var doff = out_v.offset3d(il, xl, 0)
        var pref = List[Float64](length=n_z + 1, fill=0.0)
        for z in range(n_z):
            var v = Float64(src[unsafe_offset=off + z])
            pref[z + 1] = pref[z] + v * v
        for z in range(n_z):
            var lo = z - hw if z > hw else 0
            var hi = z + hw + 1 if z + hw + 1 < n_z else n_z
            var cnt = Float64(hi - lo if hi > lo else 1)
            var msq = (pref[hi] - pref[lo]) / cnt
            var rms = Float32(sqrt(msq if msq > 0.0 else 0.0))
            dst[unsafe_offset=doff + z] = src[unsafe_offset=off + z] * (target_rms / (rms + noise_floor))

    parallelize(worker, n_il * n_xl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


def _run_bilateral(
    handle_addr: Int,
    inp: CTensorView,
    out_v: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var owned_h = 0
    var h = handle_addr
    if h == 0:
        owned_h = _bilateral_prepare(params_addr, n_params)
        h = owned_h
        if h == 0:
            return SEIS_ERR_RUNTIME

    var prep = Pointer[BilateralPrepared, ImmutAnyOrigin](unsafe_from_address=h)
    var inv_2r2 = prep[].inv_2r2
    var mix = prep[].mix
    var plut = F32ConstPtr(unsafe_from_address=prep[].spatial_lut_addr)
    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_z = inp.shape2
    var src = inp.as_f32()
    var dst = out_v.as_f32()

    def worker(t_idx: Int) {
        var src, var dst, var plut, var inp, var out_v, var n_il, var n_xl, var n_z, var inv_2r2, var mix, var ctx_addr
    }:
        if (t_idx & 63) == 0 and is_cancelled(ctx_addr):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var c_off = inp.offset3d(il, xl, 0)
        var d_off = out_v.offset3d(il, xl, 0)
        for z in range(n_z):
            var center = src[unsafe_offset=c_off + z]
            var w_sum = Float32(0.0)
            var v_sum = Float32(0.0)
            var lut_idx = 0
            for di in range(-1, 2):
                var ni = il + di
                if ni < 0:
                    ni = 0
                elif ni >= n_il:
                    ni = n_il - 1
                for dx in range(-1, 2):
                    var nx = xl + dx
                    if nx < 0:
                        nx = 0
                    elif nx >= n_xl:
                        nx = n_xl - 1
                    var n_off = inp.offset3d(ni, nx, 0)
                    for dz in range(-2, 3):
                        var nz = z + dz
                        if nz < 0:
                            nz = 0
                        elif nz >= n_z:
                            nz = n_z - 1
                        var val = src[unsafe_offset=n_off + nz]
                        var diff = val - center
                        var w = plut[unsafe_offset=lut_idx] * exp(diff * diff * inv_2r2)
                        w_sum += w
                        v_sum += w * val
                        lut_idx += 1
            var denoised = v_sum / (w_sum if w_sum > Float32(1e-6) else Float32(1e-6))
            dst[unsafe_offset=d_off + z] = center * (Float32(1.0) - mix) + denoised * mix

    parallelize(worker, n_il * n_xl)
    if owned_h != 0:
        _bilateral_destroy(owned_h)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


def _run_surface_smooth(
    inp: CTensorView,
    mask_addr: Int,
    out_v: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var passes = param_int(params_addr, n_params, 0, 2)
    if passes < 1:
        passes = 1
    var strength = param_f32(params_addr, n_params, 1, Float32(0.5))
    if strength < Float32(0.05):
        strength = Float32(0.05)
    elif strength > Float32(1.0):
        strength = Float32(1.0)
    var respect_faults = param_bool(params_addr, n_params, 2, True)
    var has_mask = respect_faults and mask_addr != 0

    var n_il = inp.shape0
    var n_xl = inp.shape1
    var n_cells = n_il * n_xl
    var src_p = inp.as_f32()
    var dst_p = out_v.as_f32()
    var mask_p = U8ConstPtr(unsafe_from_address=mask_addr if has_mask else inp.ptr)

    var cur_addr = c_alloc_f32(n_cells)
    var nxt_addr = c_alloc_f32(n_cells)
    if cur_addr == 0 or nxt_addr == 0:
        c_free_addr(cur_addr)
        c_free_addr(nxt_addr)
        return SEIS_ERR_RUNTIME

    var cur = F32Ptr(unsafe_from_address=cur_addr)
    var nxt = F32Ptr(unsafe_from_address=nxt_addr)
    for i in range(n_cells):
        cur[unsafe_offset=i] = src_p[unsafe_offset=i]

    comptime STAGE_SM: StaticString = "Mojo Fault-Aware Surface Smooth\0"
    var status = SEIS_OK
    for p in range(passes):
        if is_cancelled(ctx_addr):
            status = SEIS_ERR_CANCELLED
            break
        for il in range(n_il):
            for xl in range(n_xl):
                var idx = il * n_xl + xl
                var c = cur[unsafe_offset=idx]
                if isnan(c) or (has_mask and mask_p[unsafe_offset=idx] != 0):
                    nxt[unsafe_offset=idx] = c
                    continue
                var s = Float32(0.0)
                var cnt = 0
                if il > 0:
                    var k = (il - 1) * n_xl + xl
                    if (not has_mask or mask_p[unsafe_offset=k] == 0) and not isnan(cur[unsafe_offset=k]):
                        s += cur[unsafe_offset=k]
                        cnt += 1
                if il + 1 < n_il:
                    var k = (il + 1) * n_xl + xl
                    if (not has_mask or mask_p[unsafe_offset=k] == 0) and not isnan(cur[unsafe_offset=k]):
                        s += cur[unsafe_offset=k]
                        cnt += 1
                if xl > 0:
                    var k = il * n_xl + (xl - 1)
                    if (not has_mask or mask_p[unsafe_offset=k] == 0) and not isnan(cur[unsafe_offset=k]):
                        s += cur[unsafe_offset=k]
                        cnt += 1
                if xl + 1 < n_xl:
                    var k = il * n_xl + (xl + 1)
                    if (not has_mask or mask_p[unsafe_offset=k] == 0) and not isnan(cur[unsafe_offset=k]):
                        s += cur[unsafe_offset=k]
                        cnt += 1
                if cnt > 0:
                    nxt[unsafe_offset=idx] = c * (Float32(1.0) - strength) + (s / Float32(cnt)) * strength
                else:
                    nxt[unsafe_offset=idx] = c
        var tmp = cur
        cur = nxt
        nxt = tmp
        report_progress(ctx_addr, p + 1, passes, STAGE_SM)

    if status == SEIS_OK:
        for i in range(n_cells):
            dst_p[unsafe_offset=i] = cur[unsafe_offset=i]
    c_free_addr(cur_addr)
    c_free_addr(nxt_addr)
    return status


def _run_gst_5cube(
    inp: CTensorView,
    outs: Pointer[CTensorViewMut, ImmutAnyOrigin],
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var smooth_xy = param_int(params_addr, n_params, 0, 2)
    if smooth_xy < 1:
        smooth_xy = 1
    var smooth_z = param_int(params_addr, n_params, 1, 4)
    if smooth_z < 1:
        smooth_z = 1
    var max_dip = param_f32(params_addr, n_params, 2, Float32(3.0))
    return compute_tile_gst_3d(
        inp.ptr,
        inp.shape0,
        inp.shape1,
        inp.shape2,
        inp.stride0,
        inp.stride1,
        smooth_xy,
        smooth_z,
        max_dip,
        outs[unsafe_offset=0].ptr,
        outs[unsafe_offset=1].ptr,
        outs[unsafe_offset=2].ptr,
        outs[unsafe_offset=3].ptr,
        outs[unsafe_offset=4].ptr,
        ctx_addr,
    )


def _run_local_slopes_3cube(
    inp: CTensorView,
    outs: Pointer[CTensorViewMut, ImmutAnyOrigin],
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var smooth_xy = param_int(params_addr, n_params, 0, 2)
    if smooth_xy < 1:
        smooth_xy = 1
    var smooth_z = param_int(params_addr, n_params, 1, 4)
    if smooth_z < 1:
        smooth_z = 1
    var max_dip = param_f32(params_addr, n_params, 2, Float32(3.0))
    return compute_tile_gst_3d(
        inp.ptr,
        inp.shape0,
        inp.shape1,
        inp.shape2,
        inp.stride0,
        inp.stride1,
        smooth_xy,
        smooth_z,
        max_dip,
        outs[unsafe_offset=0].ptr,
        outs[unsafe_offset=1].ptr,
        0,
        outs[unsafe_offset=2].ptr,
        0,
        ctx_addr,
    )


def _run_wu_hale_solve(
    handle_addr: Int,
    ins: Pointer[CTensorView, ImmutAnyOrigin],
    n_in: Int,
    out_rgt: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    var dip_il = ins[unsafe_offset=0]
    var dip_xl = ins[unsafe_offset=1]
    var wp = ins[unsafe_offset=2]
    var n_il = dip_il.shape0
    var n_xl = dip_il.shape1
    var n_z = dip_il.shape2

    # Inspect optional trailing inputs: Grid2D #0 = horizon pin, Grid2D #1 = unconformity barrier, Mask2DU8 = fault wall
    var opt_hor = 0
    var opt_bar = 0
    var opt_mask = 0
    var grid_idx = 0
    for i in range(3, n_in):
        var tv = ins[unsafe_offset=i]
        if tv.kind == TENSOR_GRID_2D and tv.shape0 == n_il and tv.shape1 == n_xl:
            if grid_idx == 0:
                opt_hor = tv.ptr
            elif grid_idx == 1:
                opt_bar = tv.ptr
            grid_idx += 1
        elif tv.kind == TENSOR_MASK_2D_U8 and tv.shape0 == n_il and tv.shape1 == n_xl:
            opt_mask = tv.ptr

    var sigma1 = param_f32(params_addr, n_params, 0, Float32(6.0))
    var sigma2 = param_f32(params_addr, n_params, 1, Float32(6.0))
    var sigma3 = param_f32(params_addr, n_params, 2, Float32(6.0))
    var weight1 = param_f32(params_addr, n_params, 3, Float32(0.01))
    var hor_w = param_f32(params_addr, n_params, 4, Float32(0.85))
    var cg_iters = param_int(params_addr, n_params, 5, 80)
    var cg_tol = param_f32(params_addr, n_params, 6, Float32(0.01))
    var fix_bottom = param_bool(params_addr, n_params, 7, True)

    var owned_ws = 0
    var ws = handle_addr
    if ws != 0:
        var wsp = Pointer[WuHaleWorkspace, ImmutAnyOrigin](unsafe_from_address=ws)
        if wsp[].n_il != n_il or wsp[].n_xl != n_xl or wsp[].n_z != n_z:
            ws = 0
    if ws == 0:
        owned_ws = wu_hale_workspace_create(n_il, n_xl, n_z)
        ws = owned_ws
        if ws == 0:
            return SEIS_ERR_RUNTIME

    var rc = solve_wu_hale_pcg_3d(
        ws,
        dip_il.ptr,
        dip_xl.ptr,
        wp.ptr,
        out_rgt.ptr,
        opt_hor,
        opt_bar,
        opt_mask,
        sigma1,
        sigma2,
        sigma3,
        weight1,
        hor_w,
        cg_iters,
        cg_tol,
        fix_bottom,
        ctx_addr,
    )
    if owned_ws != 0:
        wu_hale_workspace_destroy(owned_ws)
    return rc


def _run_native_flatten(
    handle_addr: Int,
    ins: Pointer[CTensorView, ImmutAnyOrigin],
    n_in: Int,
    out_flat: CTensorViewMut,
    out_rgt: CTensorViewMut,
    params_addr: Int,
    n_params: Int,
    ctx_addr: Int,
) -> Int32:
    """Self-contained Wu & Hale 3D flattening for direct ABI v3 GlobalVolume invocation."""
    var seis = ins[unsafe_offset=0]
    var n_il = seis.shape0
    var n_xl = seis.shape1
    var n_z = seis.shape2
    var n_vox = n_il * n_xl * n_z

    var sigma = param_f32(params_addr, n_params, 0, Float32(6.0))
    var cg_iters = param_int(params_addr, n_params, 1, 60)
    var use_bar = param_bool(params_addr, n_params, 2, False)

    var opt_bar = 0
    var opt_mask = 0
    for i in range(1, n_in):
        var tv = ins[unsafe_offset=i]
        if tv.kind == TENSOR_GRID_2D and tv.shape0 == n_il and tv.shape1 == n_xl and use_bar:
            opt_bar = tv.ptr
        elif tv.kind == TENSOR_MASK_2D_U8 and tv.shape0 == n_il and tv.shape1 == n_xl:
            opt_mask = tv.ptr

    var dip_il = c_alloc_f32(n_vox)
    var dip_xl = c_alloc_f32(n_vox)
    var wp = c_alloc_f32(n_vox)
    if dip_il == 0 or dip_xl == 0 or wp == 0:
        c_free_addr(dip_il)
        c_free_addr(dip_xl)
        c_free_addr(wp)
        return SEIS_ERR_RUNTIME

    comptime STAGE_S1: StaticString = "Mojo Flattener: Computing 3D Local Slopes\0"
    report_progress(ctx_addr, 0, 100, STAGE_S1)
    var rc = compute_tile_gst_3d(
        seis.ptr,
        n_il,
        n_xl,
        n_z,
        seis.stride0,
        seis.stride1,
        2,
        4,
        Float32(3.0),
        dip_il,
        dip_xl,
        0,
        wp,
        0,
        ctx_addr,
    )
    if rc != SEIS_OK:
        c_free_addr(dip_il)
        c_free_addr(dip_xl)
        c_free_addr(wp)
        return rc

    # Sharpen planarity weights wp = ep^2 (clipped >= 0.05) for robust PCG conditioning
    var pwp = F32Ptr(unsafe_from_address=wp)

    def sharpen_wp(i: Int) {var pwp}:
        var v = pwp[unsafe_offset=i]
        var w2 = v * v
        pwp[unsafe_offset=i] = w2 if w2 > Float32(0.05) else Float32(0.05)

    parallelize(sharpen_wp, n_vox)

    var ws_addr = 0
    var sinc_addr = 0
    var owned_ws = 0
    var owned_sinc = 0
    if handle_addr != 0:
        var hp = Pointer[NativeFlattenPrepared, ImmutAnyOrigin](unsafe_from_address=handle_addr)
        ws_addr = hp[].ws_addr
        sinc_addr = hp[].sinc_addr
    if ws_addr == 0:
        owned_ws = wu_hale_workspace_create(n_il, n_xl, n_z)
        ws_addr = owned_ws
    if sinc_addr == 0:
        owned_sinc = sinc_table_create()
        sinc_addr = owned_sinc

    if ws_addr == 0 or sinc_addr == 0:
        c_free_addr(dip_il)
        c_free_addr(dip_xl)
        c_free_addr(wp)
        wu_hale_workspace_destroy(owned_ws)
        sinc_table_destroy(owned_sinc)
        return SEIS_ERR_RUNTIME

    # Solve Wu & Hale PCG into `out_rgt`
    rc = solve_wu_hale_pcg_3d(
        ws_addr,
        dip_il,
        dip_xl,
        wp,
        out_rgt.ptr,
        0,
        opt_bar,
        opt_mask,
        sigma,
        sigma,
        sigma,
        Float32(0.01),
        Float32(0.0),
        cg_iters,
        Float32(0.01),
        opt_bar == 0,
        ctx_addr,
    )
    c_free_addr(dip_il)
    c_free_addr(dip_xl)
    c_free_addr(wp)

    if rc == SEIS_OK:
        # Copy monotonic RGT into a scratch buffer (or reuse ws.z_addr!) and sinc-resample `seis` -> `out_flat`
        var wsp = Pointer[WuHaleWorkspace, ImmutAnyOrigin](unsafe_from_address=ws_addr)
        var rgt_copy = wsp[].z_addr
        var prgt = F32Ptr(unsafe_from_address=out_rgt.ptr)
        var pcp = F32Ptr(unsafe_from_address=rgt_copy)
        for i in range(n_vox):
            pcp[unsafe_offset=i] = prgt[unsafe_offset=i]
        rc = resample_column_sinc(
            seis.ptr,
            rgt_copy,
            out_flat.ptr,
            out_rgt.ptr,
            n_il,
            n_xl,
            n_z,
            sinc_addr,
            ctx_addr,
        )

    if owned_ws != 0:
        wu_hale_workspace_destroy(owned_ws)
    if owned_sinc != 0:
        sinc_table_destroy(owned_sinc)
    return rc
