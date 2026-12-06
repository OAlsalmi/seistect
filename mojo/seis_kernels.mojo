# =============================================================================
# SeisTect Mojo C-ABI Accelerator & Custom Kernel Suite (mojo/seis_kernels.mojo)
#
# Implements the SeisTect Mojo Plugin ABI v1:
#   - Accelerated built-in operators:
#       * seis_mojo_rms_energy   (SIMD + multi-core sliding RMS energy)
#       * seis_mojo_similarity   (SIMD + multi-core 4-pair fault coherence)
#   - Dynamically discovered Custom Kernels (auto-exposed with live UI sliders
#     and "Bake into 3D Volume" support inside SeisTect):
#       0: Mojo AGC Gain          (Automatic Gain Control)
#       1: Mojo 3D Sobel Fault    (3D Structural Edge / Fault Enhancer)
#       2: Mojo Sweetness (DHI)   (Direct Hydrocarbon Bright-Spot Indicator)
#       3: Mojo Bilateral Denoise (Edge-Preserving 3D Structural Smooth)
#       4: Mojo Spectral Sharpen  (Vertical Laplacian Thin-Bed Enhancer)
#
# Build:
#   mojo build --emit shared-lib mojo/seis_kernels.mojo -o libseis_mojo.so
# Or click "Compile & Hot-Reload .mojo" directly inside SeisTect's Mojo Studio!
# =============================================================================

from algorithm import parallelize, vectorize
from collections import InlineArray
from math import exp, pow, sqrt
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
    """Exact #[repr(C)] layout matching Rust `seis_attrib::CKernelMeta` (ABI v1)."""
    var name: InlineArray[UInt8, 64]
    var description: InlineArray[UInt8, 160]
    var il_stepout: Int
    var xl_stepout: Int
    var z_stepout: Int
    var colormap_id: UInt32
    var symmetric: UInt32
    var param_count: UInt32
    var param_names: InlineArray[UInt8, 128]  # 4 x 32-byte null-terminated slots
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


@always_inline
fn _get_param(params: UnsafePointer[Float32], count: Int, idx: Int, default_val: Float32) -> Float32:
    if idx < count and params:
        return params[idx]
    return default_val


# =============================================================================
# Plugin ABI v1 Discovery Exports
# =============================================================================

@export("seis_mojo_abi_version", ABI="C")
fn seis_mojo_abi_version() -> UInt32:
    return 1


@export("seis_mojo_kernel_count", ABI="C")
fn seis_mojo_kernel_count() -> Int:
    return 5


@export("seis_mojo_kernel_meta", ABI="C")
fn seis_mojo_kernel_meta(kernel_index: Int, out_meta: UnsafePointer[CKernelMeta]) -> Int32:
    if not out_meta:
        return -1

    # Zero-initialize metadata struct
    for i in range(64):
        out_meta[].name[i] = 0
    for i in range(160):
        out_meta[].description[i] = 0
    for i in range(128):
        out_meta[].param_names[i] = 0
    for i in range(4):
        out_meta[].param_defaults[i] = 0.0
        out_meta[].param_mins[i] = 0.0
        out_meta[].param_maxs[i] = 1.0

    if kernel_index == 0:
        _write_cstr(out_meta[].name, "Mojo AGC Gain")
        _write_cstr(out_meta[].description, "SIMD Automatic Gain Control boosting deep weak reflectors")
        out_meta[].il_stepout = 0
        out_meta[].xl_stepout = 0
        out_meta[].z_stepout = 24
        out_meta[].colormap_id = 0  # SeismicRwb
        out_meta[].symmetric = 1
        out_meta[].param_count = 3
        _write_param_name(out_meta[].param_names, 0, "Half Window")
        out_meta[].param_defaults[0] = 20.0
        out_meta[].param_mins[0] = 4.0
        out_meta[].param_maxs[0] = 48.0
        _write_param_name(out_meta[].param_names, 1, "Target RMS")
        out_meta[].param_defaults[1] = 0.65
        out_meta[].param_mins[1] = 0.15
        out_meta[].param_maxs[1] = 2.0
        _write_param_name(out_meta[].param_names, 2, "Noise Floor")
        out_meta[].param_defaults[2] = 0.04
        out_meta[].param_mins[2] = 0.005
        out_meta[].param_maxs[2] = 0.25
        return 0

    if kernel_index == 1:
        _write_cstr(out_meta[].name, "Mojo 3D Sobel Fault")
        _write_cstr(out_meta[].description, "3D SIMD Sobel structural edge & fault likelihood detector")
        out_meta[].il_stepout = 1
        out_meta[].xl_stepout = 1
        out_meta[].z_stepout = 1
        out_meta[].colormap_id = 5  # Turbo
        out_meta[].symmetric = 0
        out_meta[].param_count = 3
        _write_param_name(out_meta[].param_names, 0, "Vertical Weight")
        out_meta[].param_defaults[0] = 0.35
        out_meta[].param_mins[0] = 0.0
        out_meta[].param_maxs[0] = 1.5
        _write_param_name(out_meta[].param_names, 1, "Contrast Power")
        out_meta[].param_defaults[1] = 1.35
        out_meta[].param_mins[1] = 0.5
        out_meta[].param_maxs[1] = 3.0
        _write_param_name(out_meta[].param_names, 2, "Noise Gate")
        out_meta[].param_defaults[2] = 0.04
        out_meta[].param_mins[2] = 0.0
        out_meta[].param_maxs[2] = 0.5
        return 0

    if kernel_index == 2:
        _write_cstr(out_meta[].name, "Mojo Sweetness (DHI)")
        _write_cstr(out_meta[].description, "Direct Hydrocarbon Indicator highlighting bright-spot gas sands")
        out_meta[].il_stepout = 0
        out_meta[].xl_stepout = 0
        out_meta[].z_stepout = 10
        out_meta[].colormap_id = 5  # Turbo
        out_meta[].symmetric = 0
        out_meta[].param_count = 3
        _write_param_name(out_meta[].param_names, 0, "Env Window")
        out_meta[].param_defaults[0] = 8.0
        out_meta[].param_mins[0] = 2.0
        out_meta[].param_maxs[0] = 20.0
        _write_param_name(out_meta[].param_names, 1, "Freq Damping")
        out_meta[].param_defaults[1] = 0.25
        out_meta[].param_mins[1] = 0.05
        out_meta[].param_maxs[1] = 1.5
        _write_param_name(out_meta[].param_names, 2, "Gain Boost")
        out_meta[].param_defaults[2] = 1.4
        out_meta[].param_mins[2] = 0.5
        out_meta[].param_maxs[2] = 3.5
        return 0

    if kernel_index == 3:
        _write_cstr(out_meta[].name, "Mojo Bilateral Denoise")
        _write_cstr(out_meta[].description, "Edge-preserving 3D bilateral smooth (preserves fault offsets)")
        out_meta[].il_stepout = 1
        out_meta[].xl_stepout = 1
        out_meta[].z_stepout = 2
        out_meta[].colormap_id = 0  # SeismicRwb
        out_meta[].symmetric = 1
        out_meta[].param_count = 3
        _write_param_name(out_meta[].param_names, 0, "Spatial Sigma")
        out_meta[].param_defaults[0] = 1.25
        out_meta[].param_mins[0] = 0.4
        out_meta[].param_maxs[0] = 3.0
        _write_param_name(out_meta[].param_names, 1, "Range Sigma")
        out_meta[].param_defaults[1] = 0.35
        out_meta[].param_mins[1] = 0.05
        out_meta[].param_maxs[1] = 1.5
        _write_param_name(out_meta[].param_names, 2, "Wet Mix")
        out_meta[].param_defaults[2] = 0.85
        out_meta[].param_mins[2] = 0.0
        out_meta[].param_maxs[2] = 1.0
        return 0

    if kernel_index == 4:
        _write_cstr(out_meta[].name, "Mojo Spectral Sharpen")
        _write_cstr(out_meta[].description, "Vertical Laplacian sharpening for thin-bed reflector resolution")
        out_meta[].il_stepout = 0
        out_meta[].xl_stepout = 0
        out_meta[].z_stepout = 2
        out_meta[].colormap_id = 0  # SeismicRwb
        out_meta[].symmetric = 1
        out_meta[].param_count = 2
        _write_param_name(out_meta[].param_names, 0, "Sharpen Gain")
        out_meta[].param_defaults[0] = 0.9
        out_meta[].param_mins[0] = 0.0
        out_meta[].param_maxs[0] = 2.5
        _write_param_name(out_meta[].param_names, 1, "Clip Limit")
        out_meta[].param_defaults[1] = 1.6
        out_meta[].param_mins[1] = 0.5
        out_meta[].param_maxs[1] = 3.5
        return 0

    return -1


# =============================================================================
# Custom Kernel Dispatcher
# =============================================================================

@export("seis_mojo_run_kernel", ABI="C")
fn seis_mojo_run_kernel(
    kernel_index: Int,
    in_view_ptr: UnsafePointer[CBrickView],
    out_view_ptr: UnsafePointer[CBrickViewMut],
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    if kernel_index == 0:
        return _run_agc(in_view_ptr[], out_view_ptr[], params, param_count)
    if kernel_index == 1:
        return _run_sobel_3d(in_view_ptr[], out_view_ptr[], params, param_count)
    if kernel_index == 2:
        return _run_sweetness(in_view_ptr[], out_view_ptr[], params, param_count)
    if kernel_index == 3:
        return _run_bilateral_3d(in_view_ptr[], out_view_ptr[], params, param_count)
    if kernel_index == 4:
        return _run_spectral_sharpen(in_view_ptr[], out_view_ptr[], params, param_count)
    return -1


# --- Kernel 0: Mojo AGC Gain -------------------------------------------------

fn _run_agc(
    inp: CBrickView,
    out: CBrickViewMut,
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    var hw = max(Int(_get_param(params, param_count, 0, 20.0)), 1)
    var target_rms = _get_param(params, param_count, 1, 0.65)
    var noise_floor = max(_get_param(params, param_count, 2, 0.04), Float32(1e-5))
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var n_traces = n_il * n_xl
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var count = hi - lo
            var acc: Float32 = 0.0

            @parameter
            fn sq_sum[w: Int](idx: Int):
                var v = (inp.ptr + off + lo + idx).load[width=w]()
                acc += (v * v).reduce_add()

            vectorize[sq_sum, simd_w](count)
            var rms = sqrt(acc / Float32(max(count, 1)))
            var gain = target_rms / (rms + noise_floor)
            out.ptr[dst + z] = inp.ptr[off + z] * gain

    parallelize[worker](n_traces)
    return 0


# --- Kernel 1: Mojo 3D Sobel Fault -------------------------------------------

fn _run_sobel_3d(
    inp: CBrickView,
    out: CBrickViewMut,
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    var w_z = _get_param(params, param_count, 0, 0.35)
    var power = max(_get_param(params, param_count, 1, 1.35), Float32(0.1))
    var gate = max(_get_param(params, param_count, 2, 0.04), Float32(0.0))
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var n_traces = n_il * n_xl

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var il_m = max(0, il - 1)
        var il_p = min(n_il - 1, il + 1)
        var xl_m = max(0, xl - 1)
        var xl_p = min(n_xl - 1, xl + 1)

        var o_c = inp.layout.offset(il, xl, 0)
        var o_im = inp.layout.offset(il_m, xl, 0)
        var o_ip = inp.layout.offset(il_p, xl, 0)
        var o_xm = inp.layout.offset(il, xl_m, 0)
        var o_xp = inp.layout.offset(il, xl_p, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var zm = max(0, z - 1)
            var zp = min(n_z - 1, z + 1)
            var gx = Float32(0.5) * (inp.ptr[o_ip + z] - inp.ptr[o_im + z])
            var gy = Float32(0.5) * (inp.ptr[o_xp + z] - inp.ptr[o_xm + z])
            var gz = Float32(0.5) * (inp.ptr[o_c + zp] - inp.ptr[o_c + zm]) * w_z
            var mag = sqrt(gx * gx + gy * gy + gz * gz)
            var gated = max(mag - gate, Float32(0.0))
            out.ptr[dst + z] = pow(gated, power)

    parallelize[worker](n_traces)
    return 0


# --- Kernel 2: Mojo Sweetness (DHI) ------------------------------------------

fn _run_sweetness(
    inp: CBrickView,
    out: CBrickViewMut,
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    var hw = max(Int(_get_param(params, param_count, 0, 8.0)), 1)
    var damping = max(_get_param(params, param_count, 1, 0.25), Float32(0.01))
    var boost = _get_param(params, param_count, 2, 1.4)
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var n_traces = n_il * n_xl

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var sq_sum: Float32 = 0.0
            var dv_sum: Float32 = 0.0
            for k in range(lo, hi):
                var v = inp.ptr[off + k]
                sq_sum += v * v
                var kp = min(n_z - 1, k + 1)
                var d = inp.ptr[off + kp] - v
                dv_sum += d * d
            var inv_n = Float32(1.0) / Float32(max(hi - lo, 1))
            var env = sqrt(sq_sum * inv_n)
            # Instantaneous frequency proxy: rms(dx/dt) / (rms(x) + eps)
            var freq_proxy = sqrt(dv_sum * inv_n) / (env + Float32(0.05))
            out.ptr[dst + z] = boost * env / sqrt(freq_proxy + damping)

    parallelize[worker](n_traces)
    return 0


# --- Kernel 3: Mojo Bilateral Denoise ----------------------------------------

fn _run_bilateral_3d(
    inp: CBrickView,
    out: CBrickViewMut,
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    var s_sig = max(_get_param(params, param_count, 0, 1.25), Float32(0.1))
    var r_sig = max(_get_param(params, param_count, 1, 0.35), Float32(0.01))
    var mix = min(max(_get_param(params, param_count, 2, 0.85), Float32(0.0)), Float32(1.0))
    var inv_2s2 = Float32(-0.5) / (s_sig * s_sig)
    var inv_2r2 = Float32(-0.5) / (r_sig * r_sig)
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var n_traces = n_il * n_xl

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var c_off = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var center = inp.ptr[c_off + z]
            var w_sum: Float32 = 0.0
            var v_sum: Float32 = 0.0

            for di in range(-1, 2):
                var ni = min(max(il + di, 0), n_il - 1)
                for dx in range(-1, 2):
                    var nx = min(max(xl + dx, 0), n_xl - 1)
                    var n_off = inp.layout.offset(ni, nx, 0)
                    for dz in range(-2, 3):
                        var nz = min(max(z + dz, 0), n_z - 1)
                        var val = inp.ptr[n_off + nz]
                        var d2 = Float32(di * di + dx * dx + dz * dz)
                        var diff = val - center
                        var w = exp(d2 * inv_2s2 + diff * diff * inv_2r2)
                        w_sum += w
                        v_sum += w * val

            var denoised = v_sum / max(w_sum, Float32(1e-6))
            out.ptr[dst + z] = center * (Float32(1.0) - mix) + denoised * mix

    parallelize[worker](n_traces)
    return 0


# --- Kernel 4: Mojo Spectral Sharpen -----------------------------------------

fn _run_spectral_sharpen(
    inp: CBrickView,
    out: CBrickViewMut,
    params: UnsafePointer[Float32],
    param_count: Int,
) -> Int32:
    var gain = _get_param(params, param_count, 0, 0.9)
    var clip = max(_get_param(params, param_count, 1, 1.6), Float32(0.1))
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var n_traces = n_il * n_xl

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var zm1 = max(0, z - 1)
            var zp1 = min(n_z - 1, z + 1)
            var c = inp.ptr[off + z]
            var lap = Float32(2.0) * c - inp.ptr[off + zm1] - inp.ptr[off + zp1]
            var sharp = c + gain * lap
            out.ptr[dst + z] = min(max(sharp, -clip), clip)

    parallelize[worker](n_traces)
    return 0


# =============================================================================
# Accelerated Built-In Operator Exports
# =============================================================================

@export("seis_mojo_rms_energy", ABI="C")
fn seis_mojo_rms_energy(
    in_view_ptr: UnsafePointer[CBrickView],
    out_view_ptr: UnsafePointer[CBrickViewMut],
    half_window: Int,
) -> Int32:
    var inp = in_view_ptr[]
    var out = out_view_ptr[]
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var hw = max(half_window, 1)
    var n_traces = n_il * n_xl
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var off = inp.layout.offset(il, xl, 0)
        var dst = out.layout.offset(il, xl, 0)

        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var count = hi - lo
            var acc: Float32 = 0.0

            @parameter
            fn sq_sum[w: Int](idx: Int):
                var v = (inp.ptr + off + lo + idx).load[width=w]()
                acc += (v * v).reduce_add()

            vectorize[sq_sum, simd_w](count)
            out.ptr[dst + z] = sqrt(acc / Float32(max(count, 1)))

    parallelize[worker](n_traces)
    return 0


@export("seis_mojo_similarity", ABI="C")
fn seis_mojo_similarity(
    in_view_ptr: UnsafePointer[CBrickView],
    out_view_ptr: UnsafePointer[CBrickViewMut],
    il_stepout: Int,
    xl_stepout: Int,
    z_half_window: Int,
) -> Int32:
    var inp = in_view_ptr[]
    var out = out_view_ptr[]
    var n_il = inp.layout.n_il
    var n_xl = inp.layout.n_xl
    var n_z = inp.layout.n_z
    var hw = max(z_half_window, 1)
    var dil = max(il_stepout, 1)
    var dxl = max(xl_stepout, 1)
    var n_traces = n_il * n_xl
    alias simd_w = simd_width_of[DType.float32]()

    @parameter
    fn worker(t_idx: Int):
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var dst_off = out.layout.offset(il, xl, 0)

        var i_m = max(0, il - dil)
        var i_p = min(n_il - 1, il + dil)
        var x_m = max(0, xl - dxl)
        var x_p = min(n_xl - 1, xl + dxl)

        var p0a = inp.layout.offset(i_m, xl, 0)
        var p0b = inp.layout.offset(i_p, xl, 0)
        var p1a = inp.layout.offset(il, x_m, 0)
        var p1b = inp.layout.offset(il, x_p, 0)
        var p2a = inp.layout.offset(i_m, x_m, 0)
        var p2b = inp.layout.offset(i_p, x_p, 0)
        var p3a = inp.layout.offset(i_m, x_p, 0)
        var p3b = inp.layout.offset(i_p, x_m, 0)

        for z in range(n_z):
            var lo = max(0, z - hw)
            var hi = min(n_z, z + hw + 1)
            var count = hi - lo

            var min_sim: Float32 = 1.0
            for pair in range(4):
                var off_a = p0a
                var off_b = p0b
                if pair == 1:
                    off_a = p1a
                    off_b = p1b
                elif pair == 2:
                    off_a = p2a
                    off_b = p2b
                elif pair == 3:
                    off_a = p3a
                    off_b = p3b
                if off_a == off_b:
                    continue

                var diff_sq: Float32 = 0.0
                var a_sq: Float32 = 0.0
                var b_sq: Float32 = 0.0

                @parameter
                fn simd_accum[w: Int](idx: Int):
                    var va = (inp.ptr + off_a + lo + idx).load[width=w]()
                    var vb = (inp.ptr + off_b + lo + idx).load[width=w]()
                    var d = va - vb
                    diff_sq += (d * d).reduce_add()
                    a_sq += (va * va).reduce_add()
                    b_sq += (vb * vb).reduce_add()

                vectorize[simd_accum, simd_w](count)
                var denom = sqrt(a_sq) + sqrt(b_sq)
                var sim: Float32 = 1.0
                if denom > 1e-6:
                    sim = min(max(1.0 - sqrt(diff_sq) / denom, Float32(0.0)), Float32(1.0))
                if sim < min_sim:
                    min_sim = sim

            out.ptr[dst_off + z] = min_sim

    parallelize[worker](n_traces)
    return 0
