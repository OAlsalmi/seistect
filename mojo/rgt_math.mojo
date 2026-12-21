# =============================================================================
# SeisTect Pure-Mojo 1.1+ Seismic Flattening & Structure Tensor Math Module
# (`mojo/rgt_math.mojo`)
#
# Zero Python dependency. Modular, memory-bounded SIMD + multi-core building
# blocks imported by `mojo/seis_kernels_v3.mojo` (and any future Mojo plugins):
#   1. Separable 3D recursive filters (`expsmooth_axis`, `lsmooth_axis` with
#      O(M) per-lane Thomas scratch — ZERO full-cube work allocation!)
#   2. Fast exact 3×3 symmetric eigensolver (`hybrid33` + `jacobi33` fallback)
#   3. Tiled 3D Gradient Structure Tensor (`compute_tile_gst_3d`) for bounded-RAM
#      brick streaming (3-cube slopes OR 5-cube GST Dip/Coherence/Chaos)
#   4. Hale (2010) / Wu & Hale (2015) 3D Preconditioned Conjugate Gradient RGT
#      solver with lifecycle-managed workspace (`WuHaleWorkspace`), multi-horizon
#      pin constraints, fault-wall masks, unconformity barriers, and optional
#      Wu et al. (2022) DTW sparse trace correlation constraints
#   5. Monotonic projection (`clean_shifts`), O(N) inverse interpolation
#      (`inverse_interp`), and precomputed 8-tap Blackman-windowed sinc
#      resampler (`SincTableHandle`)
# =============================================================================

from max.algorithm import parallelize
from std.math import atan2, ceil, cos, exp, isnan, log, sin, sqrt
from std.memory import Pointer
from std.sys import simd_width_of, size_of

from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    F64Ptr,
    I32Ptr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    U8ConstPtr,
    c_alloc_f32,
    c_alloc_f64,
    c_alloc_i32,
    c_calloc_bytes,
    c_copy_f32,
    c_free_addr,
    c_zero_f32,
    is_cancelled,
    report_progress,
)

comptime W: Int = simd_width_of[DType.float32]()
comptime LB: Int = 4 * W
comptime PI_F64: Float64 = 3.14159265358979323846
comptime SINC_LSINC: Int = 8
comptime SINC_NSINC: Int = 513


# =============================================================================
# 1. SIMD Lane Helpers & Axis-Wise Recursive Smoothers (Zero Full-Cube Scratch)
# =============================================================================


@always_inline
def _ld[w: Int, contig: Bool](p: F32Ptr, k: Int, ls: Int) -> SIMD[DType.float32, w]:
    comptime if contig:
        return p.unsafe_load[width=w](k)
    else:
        return p.unsafe_offset(k).unsafe_strided_load[width=w](ls)


@always_inline
def _st[w: Int, contig: Bool](p: F32Ptr, k: Int, ls: Int, v: SIMD[DType.float32, w]):
    comptime if contig:
        p.unsafe_store(k, v)
    else:
        p.unsafe_offset(k).unsafe_strided_store(v, ls)


@always_inline
def _nitems(A: Int, B: Int) -> Int:
    if B == 1:
        return (A + W - 1) // W
    return A * ((B + LB - 1) // LB)


@fieldwise_init
struct ExpCoefs(Copyable, ImplicitlyCopyable, Movable):
    var a: Float32
    var scale: Float32
    var gg: Float32
    var c: Float32
    var d: Float32
    var k1: Int
    var active: Bool


def make_exponential_coefs(sigma: Float32, n1: Int) -> ExpCoefs:
    if sigma <= Float32(0.0) or n1 <= 1:
        return ExpCoefs(0.0, 1.0, 0.0, 0.0, 1.0, 0, False)
    var s = Float64(sigma)
    var ss = s * s
    var a64 = (1.0 + ss - sqrt(1.0 + 2.0 * ss)) / ss
    var a = Float32(a64)
    if a <= Float32(1e-7):
        return ExpCoefs(0.0, 1.0, 0.0, 0.0, 1.0, 0, False)
    var aa = a * a
    var c = -aa
    var aa_pow = Float32(1.0)
    if n1 > 1:
        # Compute aa^(n1-1) safely without underflow issues
        var exp_arg = Float64(n1 - 1) * log(Float64(aa))
        if exp_arg > -80.0:
            aa_pow = Float32(exp(exp_arg))
        else:
            aa_pow = Float32(0.0)
    var denom = Float32(1.0) - aa + aa * (Float32(1.0) + c * aa_pow)
    var d = Float32(1.0) / denom if denom > Float32(1e-12) else Float32(1.0)
    var oma = Float32(1.0) - a
    var scale = oma * oma
    var eps_thresh = Float64(scale) * 1.1920929e-7 / 4.0
    var k1 = 2 * n1 - 2
    if eps_thresh > 0.0 and a64 > 0.0 and a64 < 1.0:
        var k_est = Int(ceil(log(eps_thresh) / log(a64)))
        if k_est < k1:
            k1 = k_est
    if k1 < 0:
        k1 = 0
    return ExpCoefs(a, scale, aa, c, d, k1, True)


@always_inline
def _expsmooth_lanes[w: Int, contig: Bool](
    px: F32Ptr,
    py: F32Ptr,
    base: Int,
    M: Int,
    ms: Int,
    ls: Int,
    ec: ExpCoefs,
):
    comptime V = SIMD[DType.float32, w]
    var a = ec.a
    var scale = ec.scale
    var gg = ec.gg
    var c = ec.c
    var d = ec.d
    var k1 = ec.k1
    for m in range(M):
        var k = base + m * ms
        _st[w, contig](py, k, ls, scale * _ld[w, contig](px, k, ls))
    var ynm1 = V(0)
    var i = k1 - M + 1
    while i > 0:
        ynm1 = a * ynm1 + _ld[w, contig](py, base + i * ms, ls)
        i -= 1
    ynm1 = c * ynm1
    if M - k1 < 1:
        ynm1 = a * ynm1 + (Float32(1.0) + c) * _ld[w, contig](py, base, ls)
    var j_start = M - k1 if (M - k1) > 1 else 1
    for j in range(j_start, M):
        ynm1 = a * ynm1 + _ld[w, contig](py, base + j * ms, ls)
    ynm1 = d * ynm1
    var kl = base + (M - 1) * ms
    _st[w, contig](py, kl, ls, _ld[w, contig](py, kl, ls) - gg * ynm1)
    var yn = _ld[w, contig](py, kl, ls)
    var j = M - 2
    while j >= 0:
        var k = base + j * ms
        yn = _ld[w, contig](py, k, ls) + a * yn
        _st[w, contig](py, k, ls, yn)
        j -= 1
    var yp = _ld[w, contig](py, base, ls)
    for jj in range(1, M - 1):
        var k = base + jj * ms
        yp = _ld[w, contig](py, k, ls) + a * yp
        _st[w, contig](py, k, ls, yp)
    _st[w, contig](py, kl, ls, ynm1)


def expsmooth_axis_inplace(
    x_addr: Int, A: Int, M: Int, B: Int, ec: ExpCoefs, ctx_addr: Int
):
    """Two-sided exponential smoothing along axis M of an (A, M, B) cube, in-place."""
    if not ec.active or M <= 1 or A <= 0 or B <= 0:
        return
    var px = F32Ptr(unsafe_from_address=x_addr)
    var nb = (B + LB - 1) // LB

    def work(t: Int) {var px, var A, var M, var B, var nb, var ec, var ctx_addr}:
        if (t & 15) == 0 and is_cancelled(ctx_addr):
            return
        if B == 1:
            var r0 = t * W
            if r0 + W <= A:
                _expsmooth_lanes[W, False](px, px, r0 * M, M, 1, M, ec)
            else:
                for r in range(r0, A):
                    _expsmooth_lanes[1, True](px, px, r * M, M, 1, 1, ec)
            return
        var base = (t // nb) * M * B
        var b = (t % nb) * LB
        var hi = min(B, b + LB)
        if b + LB <= hi:
            _expsmooth_lanes[LB, True](px, px, base + b, M, B, 1, ec)
            return
        while b + W <= hi:
            _expsmooth_lanes[W, True](px, px, base + b, M, B, 1, ec)
            b += W
        while b < hi:
            _expsmooth_lanes[1, True](px, px, base + b, M, B, 1, ec)
            b += 1

    parallelize(work, _nitems(A, B))


@always_inline
def _lsmooth_lanes[w: Int, contig: Bool](
    px: F32Ptr,
    py: F32Ptr,
    ps: F32Ptr,
    has_s: Bool,
    base: Int,
    M: Int,
    ms: Int,
    ls: Int,
    c: Float32,
):
    """Solve tridiagonal (I + G' D G) y = x along M using O(M*w) local Thomas scratch.

    Eliminates the full-3D-cube `work` allocation completely!
    """
    comptime V = SIMD[DType.float32, w]
    var ch = Float32(-0.5) * c
    var one = V(1)

    # Tiny local Thomas elimination weights: only M * w floats (~16-64 KB per task!)
    var w_buf = List[Float32](length=M * w, fill=Float32(0.0))
    var pw = F32Ptr(unsafe_from_address=Int(w_buf.unsafe_ptr()))

    @always_inline
    def e_val(i: Int) {var ps, var has_s, var base, var ms, var ls, var M, var ch, var c} -> V:
        if i <= 0 or i >= M:
            return V(0)
        if has_s:
            return ch * (
                _ld[w, contig](ps, base + i * ms, ls)
                + _ld[w, contig](ps, base + (i - 1) * ms, ls)
            )
        return V(-c)

    var ei = e_val(1)
    var t = one - ei
    var yp = _ld[w, contig](px, base, ls) / t
    _st[w, contig](py, base, ls, yp)
    for i in range(1, M):
        var k = base + i * ms
        var en = e_val(i + 1)
        var di = one - ei - en
        var wi = ei / t
        pw.unsafe_store(i * w, wi)
        t = di - ei * wi
        yp = (_ld[w, contig](px, k, ls) - ei * yp) / t
        _st[w, contig](py, k, ls, yp)
        ei = en
    var yn = yp
    var i = M - 1
    while i > 0:
        var k = base + i * ms
        var wi = pw.unsafe_load[width=w](i * w)
        yn = _ld[w, contig](py, k - ms, ls) - wi * yn
        _st[w, contig](py, k - ms, ls, yn)
        i -= 1


def lsmooth_axis_inplace(
    x_addr: Int,
    s_addr: Int,
    A: Int,
    M: Int,
    B: Int,
    c: Float32,
    ctx_addr: Int,
):
    """Solve (I + G' (c*s) G) y = x in-place along axis M of an (A, M, B) cube."""
    if c <= Float32(0.0) or M <= 1 or A <= 0 or B <= 0:
        return
    var px = F32Ptr(unsafe_from_address=x_addr)
    var has_s = s_addr != 0
    var ps = F32Ptr(unsafe_from_address=s_addr if has_s else x_addr)
    var nb = (B + LB - 1) // LB

    def work(t: Int) {var px, var ps, var has_s, var A, var M, var B, var nb, var c, var ctx_addr}:
        if (t & 15) == 0 and is_cancelled(ctx_addr):
            return
        if B == 1:
            var r0 = t * W
            if r0 + W <= A:
                _lsmooth_lanes[W, False](px, px, ps, has_s, r0 * M, M, 1, M, c)
            else:
                for r in range(r0, A):
                    _lsmooth_lanes[1, True](px, px, ps, has_s, r * M, M, 1, 1, c)
            return
        var base = (t // nb) * M * B
        var b = (t % nb) * LB
        var hi = min(B, b + LB)
        if b + LB <= hi:
            _lsmooth_lanes[LB, True](px, px, ps, has_s, base + b, M, B, 1, c)
            return
        while b + W <= hi:
            _lsmooth_lanes[W, True](px, px, ps, has_s, base + b, M, B, 1, c)
            b += W
        while b < hi:
            _lsmooth_lanes[1, True](px, px, ps, has_s, base + b, M, B, 1, c)
            b += 1

    parallelize(work, _nitems(A, B))


def box_smooth_3d_inplace(
    buf_addr: Int,
    tmp_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    r_xy: Int,
    r_z: Int,
    ctx_addr: Int,
):
    """Memory-minimal 3D separable box smooth (buf <-> tmp, 1 scratch brick only)."""
    var pbuf = F32Ptr(unsafe_from_address=buf_addr)
    var ptmp = F32Ptr(unsafe_from_address=tmp_addr)
    var stride_il = n_xl * n_z

    # Pass 1: Z smoothing (pbuf -> ptmp)
    if r_z > 0 and n_z > 1:
        def pass_z(tr: Int) {var pbuf, var ptmp, var n_z, var r_z, var ctx_addr}:
            if (tr & 255) == 0 and is_cancelled(ctx_addr):
                return
            var off = tr * n_z
            var acc = Float32(0.0)
            var cnt = 0
            var hi0 = r_z if r_z < n_z - 1 else n_z - 1
            for z in range(0, hi0 + 1):
                acc += pbuf[unsafe_offset=off + z]
                cnt += 1
            ptmp[unsafe_offset=off] = acc / Float32(cnt)
            for z in range(1, n_z):
                if z + r_z < n_z:
                    acc += pbuf[unsafe_offset=off + z + r_z]
                    cnt += 1
                if z > r_z:
                    acc -= pbuf[unsafe_offset=off + z - r_z - 1]
                    cnt -= 1
                ptmp[unsafe_offset=off + z] = acc / Float32(cnt if cnt > 0 else 1)

        parallelize(pass_z, n_il * n_xl)
    else:
        c_copy_f32(tmp_addr, buf_addr, n_il * stride_il)

    if r_xy <= 0 or (n_il <= 1 and n_xl <= 1):
        c_copy_f32(buf_addr, tmp_addr, n_il * stride_il)
        return

    # Pass 2: XL smoothing (ptmp -> pbuf)
    def pass_xl(il: Int) {var pbuf, var ptmp, var n_xl, var n_z, var stride_il, var r_xy, var ctx_addr}:
        if is_cancelled(ctx_addr):
            return
        var base = il * stride_il
        for xl in range(n_xl):
            var lo = xl - r_xy if xl > r_xy else 0
            var hi = xl + r_xy if xl + r_xy < n_xl - 1 else n_xl - 1
            var inv = Float32(1.0) / Float32(hi - lo + 1)
            var dst_off = base + xl * n_z
            var z = 0
            while z + W <= n_z:
                var acc = SIMD[DType.float32, W](0)
                for x in range(lo, hi + 1):
                    acc += ptmp.unsafe_load[width=W](base + x * n_z + z)
                pbuf.unsafe_store(dst_off + z, acc * inv)
                z += W
            while z < n_z:
                var acc = Float32(0.0)
                for x in range(lo, hi + 1):
                    acc += ptmp[unsafe_offset=base + x * n_z + z]
                pbuf[unsafe_offset=dst_off + z] = acc * inv
                z += 1

    parallelize(pass_xl, n_il)

    # Pass 3: IL smoothing (pbuf -> ptmp -> copy back to pbuf)
    def pass_il(il: Int) {var pbuf, var ptmp, var n_il, var stride_il, var r_xy, var ctx_addr}:
        if is_cancelled(ctx_addr):
            return
        var lo = il - r_xy if il > r_xy else 0
        var hi = il + r_xy if il + r_xy < n_il - 1 else n_il - 1
        var inv = Float32(1.0) / Float32(hi - lo + 1)
        var dst_off = il * stride_il
        var k = 0
        while k + W <= stride_il:
            var acc = SIMD[DType.float32, W](0)
            for i in range(lo, hi + 1):
                acc += pbuf.unsafe_load[width=W](i * stride_il + k)
            ptmp.unsafe_store(dst_off + k, acc * inv)
            k += W
        while k < stride_il:
            var acc = Float32(0.0)
            for i in range(lo, hi + 1):
                acc += pbuf[unsafe_offset=i * stride_il + k]
            ptmp[unsafe_offset=dst_off + k] = acc * inv
            k += 1

    parallelize(pass_il, n_il)
    c_copy_f32(buf_addr, tmp_addr, n_il * stride_il)


# =============================================================================
# 2. Exact 3×3 Symmetric Eigensolver & Tiled 3D Structure Tensor Dip
# =============================================================================


@always_inline
def _jacobi33(
    a00in: Float64,
    a01in: Float64,
    a02in: Float64,
    b11in: Float64,
    b12in: Float64,
    b22in: Float64,
    mut u0: Float64,
    mut u1: Float64,
    mut u2: Float64,
    mut e0: Float64,
    mut e1: Float64,
    mut e2: Float64,
):
    var a00 = a00in
    var a01 = a01in
    var a02 = a02in
    var b11 = b11in
    var b12 = b12in
    var b22 = b22in
    var trace = a00 + b11 + b22
    if trace <= 1e-18:
        u0 = 0.0
        u1 = 0.0
        u2 = 1.0
        e0 = 0.0
        e1 = 0.0
        e2 = 0.0
        return

    var tiny = 1e-15 * trace
    var v00 = 1.0
    var v01 = 0.0
    var v02 = 0.0
    var v10 = 0.0
    var v11 = 1.0
    var v12 = 0.0
    var v20 = 0.0
    var v21 = 0.0
    var v22 = 1.0

    var aa01 = abs(a01)
    var aa02 = abs(a02)
    var aa12 = abs(b12)
    var nrot = 0
    while (aa01 + aa02 + aa12) > tiny and nrot < 32:
        nrot += 1
        var c: Float64
        var r: Float64
        var s: Float64
        var tt: Float64
        var u: Float64
        var vpr: Float64
        var vqr: Float64
        var apr: Float64
        var aqr: Float64
        if aa01 >= aa02 and aa01 >= aa12:
            u = b11 - a00
            if aa01 < 1e-14 * abs(u):
                tt = a01 / u
            else:
                r = 0.5 * u / a01
                tt = (
                    1.0 / (r + sqrt(1.0 + r * r))
                    if r >= 0.0
                    else 1.0 / (r - sqrt(1.0 + r * r))
                )
            c = 1.0 / sqrt(1.0 + tt * tt)
            s = tt * c
            u = s / (1.0 + c)
            r = tt * a01
            a00 -= r
            b11 += r
            a01 = 0.0
            apr = a02
            aqr = b12
            a02 = apr - s * (aqr + apr * u)
            b12 = aqr + s * (apr - aqr * u)
            vpr = v00
            vqr = v10
            v00 = vpr - s * (vqr + vpr * u)
            v10 = vqr + s * (vpr - vqr * u)
            vpr = v01
            vqr = v11
            v01 = vpr - s * (vqr + vpr * u)
            v11 = vqr + s * (vpr - vqr * u)
            vpr = v02
            vqr = v12
            v02 = vpr - s * (vqr + vpr * u)
            v12 = vqr + s * (vpr - vqr * u)
        elif aa02 >= aa01 and aa02 >= aa12:
            u = b22 - a00
            if aa02 < 1e-14 * abs(u):
                tt = a02 / u
            else:
                r = 0.5 * u / a02
                tt = (
                    1.0 / (r + sqrt(1.0 + r * r))
                    if r >= 0.0
                    else 1.0 / (r - sqrt(1.0 + r * r))
                )
            c = 1.0 / sqrt(1.0 + tt * tt)
            s = tt * c
            u = s / (1.0 + c)
            r = tt * a02
            a00 -= r
            b22 += r
            a02 = 0.0
            apr = a01
            aqr = b12
            a01 = apr - s * (aqr + apr * u)
            b12 = aqr + s * (apr - aqr * u)
            vpr = v00
            vqr = v20
            v00 = vpr - s * (vqr + vpr * u)
            v20 = vqr + s * (vpr - vqr * u)
            vpr = v01
            vqr = v21
            v01 = vpr - s * (vqr + vpr * u)
            v21 = vqr + s * (vpr - vqr * u)
            vpr = v02
            vqr = v22
            v02 = vpr - s * (vqr + vpr * u)
            v22 = vqr + s * (vpr - vqr * u)
        else:
            u = b22 - b11
            if aa12 < 1e-14 * abs(u):
                tt = b12 / u
            else:
                r = 0.5 * u / b12
                tt = (
                    1.0 / (r + sqrt(1.0 + r * r))
                    if r >= 0.0
                    else 1.0 / (r - sqrt(1.0 + r * r))
                )
            c = 1.0 / sqrt(1.0 + tt * tt)
            s = tt * c
            u = s / (1.0 + c)
            r = tt * b12
            b11 -= r
            b22 += r
            b12 = 0.0
            apr = a01
            aqr = a02
            a01 = apr - s * (aqr + apr * u)
            a02 = aqr + s * (apr - aqr * u)
            vpr = v10
            vqr = v20
            v10 = vpr - s * (vqr + vpr * u)
            v20 = vqr + s * (vpr - vqr * u)
            vpr = v11
            vqr = v21
            v11 = vpr - s * (vqr + vpr * u)
            v21 = vqr + s * (vpr - vqr * u)
            vpr = v12
            vqr = v22
            v12 = vpr - s * (vqr + vpr * u)
            v22 = vqr + s * (vpr - vqr * u)
        aa01 = abs(a01)
        aa02 = abs(a02)
        aa12 = abs(b12)

    # Pick eigenvector of largest eigenvalue
    var dm = a00
    u0 = v00
    u1 = v01
    u2 = v02
    if b11 > dm:
        dm = b11
        u0 = v10
        u1 = v11
        u2 = v12
    if b22 > dm:
        u0 = v20
        u1 = v21
        u2 = v22

    # Sort eigenvalues descending
    e0 = a00 if a00 > 0.0 else 0.0
    e1 = b11 if b11 > 0.0 else 0.0
    e2 = b22 if b22 > 0.0 else 0.0
    if e0 < e1:
        var t = e0
        e0 = e1
        e1 = t
    if e1 < e2:
        var t = e1
        e1 = e2
        e2 = t
    if e0 < e1:
        var t = e0
        e0 = e1
        e1 = t

    var norm = sqrt(u0 * u0 + u1 * u1 + u2 * u2)
    if norm > 1e-18:
        u0 /= norm
        u1 /= norm
        u2 /= norm
    else:
        u0 = 0.0
        u1 = 0.0
        u2 = 1.0


def compute_tile_gst_3d(
    src_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    stride_il: Int,
    stride_xl: Int,
    smooth_xy: Int,
    smooth_z: Int,
    max_dip: Float32,
    out_dip_il_addr: Int,
    out_dip_xl_addr: Int,
    out_dip_mag_addr: Int,
    out_coh_addr: Int,
    out_chaos_addr: Int,
    ctx_addr: Int,
) -> Int32:
    """Compute 3D Gradient Structure Tensor over a single brick with minimal RAM.

    Any optional output pointer (`out_dip_mag_addr`, `out_coh_addr`, `out_chaos_addr`)
    may be 0 to skip writing that cube (supports both 3-cube local slopes and 5-cube GST).
    Peak scratch = 7 tile-sized `f32` bricks (~15 MB for a 64³ halo tile).
    """
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0 or out_dip_il_addr == 0 or out_dip_xl_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var j_ii = c_alloc_f32(n_vox)
    var j_xx = c_alloc_f32(n_vox)
    var j_zz = c_alloc_f32(n_vox)
    var j_ix = c_alloc_f32(n_vox)
    var j_iz = c_alloc_f32(n_vox)
    var j_xz = c_alloc_f32(n_vox)
    var tmp = c_alloc_f32(n_vox)
    if (
        j_ii == 0
        or j_xx == 0
        or j_zz == 0
        or j_ix == 0
        or j_iz == 0
        or j_xz == 0
        or tmp == 0
    ):
        c_free_addr(j_ii)
        c_free_addr(j_xx)
        c_free_addr(j_zz)
        c_free_addr(j_ix)
        c_free_addr(j_iz)
        c_free_addr(j_xz)
        c_free_addr(tmp)
        return SEIS_ERR_RUNTIME

    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var pii = F32Ptr(unsafe_from_address=j_ii)
    var pxx = F32Ptr(unsafe_from_address=j_xx)
    var pzz = F32Ptr(unsafe_from_address=j_zz)
    var pix = F32Ptr(unsafe_from_address=j_ix)
    var piz = F32Ptr(unsafe_from_address=j_iz)
    var pxz = F32Ptr(unsafe_from_address=j_xz)
    var dense_il = n_xl * n_z

    # Step 1: Parallel 3D central-difference outer products directly into j_* (zero duplicate slabs!)
    def grad_il(il: Int) {
        var psrc,
        var pii,
        var pxx,
        var pzz,
        var pix,
        var piz,
        var pxz,
        var n_il,
        var n_xl,
        var n_z,
        var stride_il,
        var stride_xl,
        var dense_il,
        var ctx_addr,
    }:
        if is_cancelled(ctx_addr):
            return
        var im = il - 1 if il > 0 else 0
        var ip = il + 1 if il + 1 < n_il else n_il - 1
        var di_s = Float32(1.0) / Float32(ip - im) if ip > im else Float32(0.0)
        for xl in range(n_xl):
            var xm = xl - 1 if xl > 0 else 0
            var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
            var dx_s = Float32(1.0) / Float32(xp - xm) if xp > xm else Float32(0.0)
            var oc = il * stride_il + xl * stride_xl
            var oim = im * stride_il + xl * stride_xl
            var oip = ip * stride_il + xl * stride_xl
            var oxm = il * stride_il + xm * stride_xl
            var oxp = il * stride_il + xp * stride_xl
            var dst_base = il * dense_il + xl * n_z
            for z in range(n_z):
                var zm = z - 1 if z > 0 else 0
                var zp = z + 1 if z + 1 < n_z else n_z - 1
                var dz_s = Float32(1.0) / Float32(zp - zm) if zp > zm else Float32(0.0)
                var gi = (psrc[unsafe_offset=oip + z] - psrc[unsafe_offset=oim + z]) * di_s
                var gx = (psrc[unsafe_offset=oxp + z] - psrc[unsafe_offset=oxm + z]) * dx_s
                var gz = (psrc[unsafe_offset=oc + zp] - psrc[unsafe_offset=oc + zm]) * dz_s
                var idx = dst_base + z
                pii[unsafe_offset=idx] = gi * gi
                pxx[unsafe_offset=idx] = gx * gx
                pzz[unsafe_offset=idx] = gz * gz
                pix[unsafe_offset=idx] = gi * gx
                piz[unsafe_offset=idx] = gi * gz
                pxz[unsafe_offset=idx] = gx * gz

    parallelize(grad_il, n_il)

    if not is_cancelled(ctx_addr):
        # Step 2: 2-pass separable box smoothing (reusing single `tmp` brick across all 6 components!)
        for _ in range(2):
            box_smooth_3d_inplace(j_ii, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)
            box_smooth_3d_inplace(j_xx, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)
            box_smooth_3d_inplace(j_zz, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)
            box_smooth_3d_inplace(j_ix, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)
            box_smooth_3d_inplace(j_iz, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)
            box_smooth_3d_inplace(j_xz, tmp, n_il, n_xl, n_z, smooth_xy, smooth_z, ctx_addr)

    if not is_cancelled(ctx_addr):
        # Step 3: Parallel exact 3×3 Jacobi eigendecomposition directly into output views
        var pdil = F32Ptr(unsafe_from_address=out_dip_il_addr)
        var pdxl = F32Ptr(unsafe_from_address=out_dip_xl_addr)
        var has_mag = out_dip_mag_addr != 0
        var has_coh = out_coh_addr != 0
        var has_ch = out_chaos_addr != 0
        var pmag = F32Ptr(unsafe_from_address=out_dip_mag_addr if has_mag else out_dip_il_addr)
        var pcoh = F32Ptr(unsafe_from_address=out_coh_addr if has_coh else out_dip_il_addr)
        var pch = F32Ptr(unsafe_from_address=out_chaos_addr if has_ch else out_dip_il_addr)
        var md = max_dip if max_dip > Float32(0.1) else Float32(0.1)

        def eig_il(il: Int) {
            var pii,
            var pxx,
            var pzz,
            var pix,
            var piz,
            var pxz,
            var pdil,
            var pdxl,
            var pmag,
            var pcoh,
            var pch,
            var has_mag,
            var has_coh,
            var has_ch,
            var n_xl,
            var n_z,
            var dense_il,
            var md,
            var ctx_addr,
        }:
            if is_cancelled(ctx_addr):
                return
            var base_il = il * dense_il
            for k in range(dense_il):
                var idx = base_il + k
                var vi = 0.0
                var vx = 0.0
                var vz = 1.0
                var l1 = 0.0
                var l2 = 0.0
                var l3 = 0.0
                _jacobi33(
                    Float64(pii[unsafe_offset=idx]),
                    Float64(pix[unsafe_offset=idx]),
                    Float64(piz[unsafe_offset=idx]),
                    Float64(pxx[unsafe_offset=idx]),
                    Float64(pxz[unsafe_offset=idx]),
                    Float64(pzz[unsafe_offset=idx]),
                    vi,
                    vx,
                    vz,
                    l1,
                    l2,
                    l3,
                )
                var vzf = Float32(vz)
                var denom: Float32
                if abs(vzf) < Float32(1e-4):
                    denom = Float32(1e-4) if vzf >= Float32(0.0) else Float32(-1e-4)
                else:
                    denom = vzf
                var dil = -Float32(vi) / denom
                var dxl = -Float32(vx) / denom
                if dil < -md:
                    dil = -md
                elif dil > md:
                    dil = md
                if dxl < -md:
                    dxl = -md
                elif dxl > md:
                    dxl = md
                pdil[unsafe_offset=idx] = dil
                pdxl[unsafe_offset=idx] = dxl
                if has_mag:
                    pmag[unsafe_offset=idx] = sqrt(dil * dil + dxl * dxl)
                if has_coh:
                    var coh = Float32((l1 - l2) / (l1 + l2 + 1e-12))
                    if coh < Float32(0.0):
                        coh = Float32(0.0)
                    elif coh > Float32(1.0):
                        coh = Float32(1.0)
                    pcoh[unsafe_offset=idx] = coh
                if has_ch:
                    var ch = Float32(1.0 - (l1 - l2) / (l1 + l3 + 1e-12))
                    if ch < Float32(0.0):
                        ch = Float32(0.0)
                    elif ch > Float32(1.0):
                        ch = Float32(1.0)
                    pch[unsafe_offset=idx] = ch

        parallelize(eig_il, n_il)

    c_free_addr(j_ii)
    c_free_addr(j_xx)
    c_free_addr(j_zz)
    c_free_addr(j_ix)
    c_free_addr(j_iz)
    c_free_addr(j_xz)
    c_free_addr(tmp)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


# =============================================================================
# 3. Hale (2010) / Wu & Hale (2015) 3D PCG RGT Solver (Lifecycle-Managed)
# =============================================================================


@fieldwise_init
struct WuHaleWorkspace(Copyable, Movable):
    """Persistent per-run PCG workspace created in `seis_op_prepare` & freed in `seis_op_destroy`.

    Holds ONLY 4 solver vectors (`res`, `d`, `q`, `z_buf`) + tiny row scratch + partial dot array.
    NO full-cube `work` buffer for `lsmooth_axis` (uses O(M*W) local scratch).
    """

    var n_il: Int
    var n_xl: Int
    var n_z: Int
    var n_vox: Int
    var n_dot_chunks: Int
    var res_addr: Int
    var d_addr: Int
    var q_addr: Int
    var z_addr: Int
    var rows_addr: Int
    var dot_addr: Int
    var pin_w2_addr: Int
    var pin_rhs_addr: Int


def wu_hale_workspace_create(n_il: Int, n_xl: Int, n_z: Int) -> Int:
    if n_il < 2 or n_xl < 2 or n_z < 2:
        return 0
    var n_vox = n_il * n_xl * n_z
    var n_chunks = 64
    var h_addr = c_calloc_bytes(1, size_of[WuHaleWorkspace]())
    if h_addr == 0:
        return 0
    var res_addr = c_alloc_f32(n_vox)
    var d_addr = c_alloc_f32(n_vox)
    var q_addr = c_alloc_f32(n_vox)
    var z_addr = c_alloc_f32(n_vox)
    var rows_addr = c_alloc_f32(n_il * 4 * (n_z + 1))
    var dot_addr = c_alloc_f64(n_chunks)
    if (
        res_addr == 0
        or d_addr == 0
        or q_addr == 0
        or z_addr == 0
        or rows_addr == 0
        or dot_addr == 0
    ):
        c_free_addr(res_addr)
        c_free_addr(d_addr)
        c_free_addr(q_addr)
        c_free_addr(z_addr)
        c_free_addr(rows_addr)
        c_free_addr(dot_addr)
        c_free_addr(h_addr)
        return 0
    var hp = Pointer[WuHaleWorkspace, MutAnyOrigin](unsafe_from_address=h_addr)
    hp[] = WuHaleWorkspace(
        n_il,
        n_xl,
        n_z,
        n_vox,
        n_chunks,
        res_addr,
        d_addr,
        q_addr,
        z_addr,
        rows_addr,
        dot_addr,
        0,
        0,
    )
    return h_addr


def wu_hale_workspace_destroy(h_addr: Int):
    if h_addr == 0:
        return
    var hp = Pointer[WuHaleWorkspace, MutAnyOrigin](unsafe_from_address=h_addr)
    c_free_addr(hp[].res_addr)
    c_free_addr(hp[].d_addr)
    c_free_addr(hp[].q_addr)
    c_free_addr(hp[].z_addr)
    c_free_addr(hp[].rows_addr)
    c_free_addr(hp[].dot_addr)
    c_free_addr(hp[].pin_w2_addr)
    c_free_addr(hp[].pin_rhs_addr)
    c_free_addr(h_addr)


def _parallel_dot(
    a_addr: Int, b_addr: Int, n: Int, dot_addr: Int, n_chunks: Int
) -> Float64:
    var pa = F32Ptr(unsafe_from_address=a_addr)
    var pb = F32Ptr(unsafe_from_address=b_addr)
    var pp = F64Ptr(unsafe_from_address=dot_addr)
    var chunk = (n + n_chunks - 1) // n_chunks

    def work(t: Int) {var pa, var pb, var pp, var n, var chunk}:
        var lo = t * chunk
        var hi = min(n, lo + chunk)
        var acc = SIMD[DType.float64, W](0)
        var i = lo
        while i + W <= hi:
            acc += (
                pa.unsafe_load[width=W](i).cast[DType.float64]()
                * pb.unsafe_load[width=W](i).cast[DType.float64]()
            )
            i += W
        var s = acc.reduce_add()
        while i < hi:
            s += Float64(pa[unsafe_offset=i]) * Float64(pb[unsafe_offset=i])
            i += 1
        pp[unsafe_offset=t] = s

    parallelize(work, n_chunks)
    var total = 0.0
    for t in range(n_chunks):
        total += pp[unsafe_offset=t]
    return total


def _make_rhs3(
    p_xl_addr: Int,
    p_il_addr: Int,
    wp_addr: Int,
    b_addr: Int,
    rows_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    ctx_addr: Int,
):
    """Exact staggered-grid RHS `b = G' W (-W p)` (Hale 2010 / Wu & Hale 2015).

    Axis convention: `[il, xl, z]` = `[i3, i2, i1]` where `p_xl = dz/dxl` (p2)
    and `p_il = dz/dil` (p3). Red-black over `il` for race-free SIMD scatter.
    """
    var n_vox = n_il * n_xl * n_z
    c_zero_f32(b_addr, n_vox)
    var py = F32Ptr(unsafe_from_address=b_addr)
    var pw = F32Ptr(unsafe_from_address=wp_addr)
    var pp2 = F32Ptr(unsafe_from_address=p_xl_addr)
    var pp3 = F32Ptr(unsafe_from_address=p_il_addr)
    var pr = F32Ptr(unsafe_from_address=rows_addr)
    var n21 = n_xl * n_z
    var rlen = 4 * (n_z + 1)

    for color in range(2):
        var n_color = (n_il - 1 - color + 1) // 2
        if n_color <= 0:
            continue

        def slice_rhs(ci: Int) {
            var color,
            var py,
            var pw,
            var pp2,
            var pp3,
            var pr,
            var n_xl,
            var n_z,
            var n21,
            var rlen,
            var ctx_addr,
        }:
            if is_cancelled(ctx_addr):
                return
            var i3 = 1 + color + 2 * ci
            var ra = pr.unsafe_offset(i3 * rlen)
            var rb = ra.unsafe_offset(n_z + 1)
            var rc = rb.unsafe_offset(n_z + 1)
            var rd = rc.unsafe_offset(n_z + 1)
            ra[unsafe_offset=0] = 0
            rb[unsafe_offset=0] = 0
            rc[unsafe_offset=0] = 0
            rd[unsafe_offset=0] = 0
            ra[unsafe_offset=n_z] = 0
            rb[unsafe_offset=n_z] = 0
            rc[unsafe_offset=n_z] = 0
            rd[unsafe_offset=n_z] = 0
            var q = Float32(0.25)

            for i2 in range(1, n_xl):
                var o00 = i3 * n21 + i2 * n_z
                var o01 = o00 - n_z
                var o10 = o00 - n21
                var o11 = o10 - n_z

                @always_inline
                def cell_rhs[w: Int](i1: Int) {
                    var pw, var pp2, var pp3, var ra, var rb, var rc, var rd, var o00, var q
                }:
                    var wpi = pw.unsafe_load[width=w](o00 + i1)
                    var p2i = pp2.unsafe_load[width=w](o00 + i1)
                    var p3i = pp3.unsafe_load[width=w](o00 + i1)
                    var b12 = wpi * p2i
                    var b13 = wpi * p3i
                    var x2 = -b12
                    var x3 = -b13
                    var y1 = b12 * x2 + b13 * x3
                    var y2 = wpi * x2
                    var y3 = wpi * x3
                    ra.unsafe_store(i1, q * (y1 + y2 + y3))
                    rb.unsafe_store(i1, q * (y1 - y2 + y3))
                    rc.unsafe_store(i1, q * (y1 + y2 - y3))
                    rd.unsafe_store(i1, q * (y1 - y2 - y3))

                var i1 = 1
                while i1 + W <= n_z:
                    cell_rhs[W](i1)
                    i1 += W
                while i1 < n_z:
                    cell_rhs[1](i1)
                    i1 += 1

                @always_inline
                def scatter_rhs[w: Int](k: Int) {
                    var py, var ra, var rb, var rc, var rd, var o00, var o01, var o10, var o11
                }:
                    var a0 = ra.unsafe_load[width=w](k)
                    var a1 = ra.unsafe_load[width=w](k + 1)
                    var b0 = rb.unsafe_load[width=w](k)
                    var b1 = rb.unsafe_load[width=w](k + 1)
                    var c0 = rc.unsafe_load[width=w](k)
                    var c1 = rc.unsafe_load[width=w](k + 1)
                    var d0 = rd.unsafe_load[width=w](k)
                    var d1 = rd.unsafe_load[width=w](k + 1)
                    py.unsafe_store(o00 + k, py.unsafe_load[width=w](o00 + k) + a0 - d1)
                    py.unsafe_store(o01 + k, py.unsafe_load[width=w](o01 + k) + b0 - c1)
                    py.unsafe_store(o10 + k, py.unsafe_load[width=w](o10 + k) + c0 - b1)
                    py.unsafe_store(o11 + k, py.unsafe_load[width=w](o11 + k) + d0 - a1)

                var k = 0
                while k + W <= n_z:
                    scatter_rhs[W](k)
                    k += W
                while k < n_z:
                    scatter_rhs[1](k)
                    k += 1

        parallelize(slice_rhs, n_color)


def _apply_lhs3(
    x_addr: Int,
    y_addr: Int,
    wp_addr: Int,
    p_xl_addr: Int,
    p_il_addr: Int,
    w1: Float32,
    rows_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    ctx_addr: Int,
):
    """Exact staggered-grid normal equations `y += (G' D G) x` (red-black SIMD)."""
    var px = F32Ptr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)
    var pw = F32Ptr(unsafe_from_address=wp_addr)
    var pp2 = F32Ptr(unsafe_from_address=p_xl_addr)
    var pp3 = F32Ptr(unsafe_from_address=p_il_addr)
    var pr = F32Ptr(unsafe_from_address=rows_addr)
    var n21 = n_xl * n_z
    var rlen = 4 * (n_z + 1)
    var w1s = w1 * w1

    for color in range(2):
        var n_color = (n_il - 1 - color + 1) // 2
        if n_color <= 0:
            continue

        def slice_lhs(ci: Int) {
            var color,
            var px,
            var py,
            var pw,
            var pp2,
            var pp3,
            var pr,
            var w1s,
            var n_xl,
            var n_z,
            var n21,
            var rlen,
            var ctx_addr,
        }:
            if is_cancelled(ctx_addr):
                return
            var i3 = 1 + color + 2 * ci
            var ra = pr.unsafe_offset(i3 * rlen)
            var rb = ra.unsafe_offset(n_z + 1)
            var rc = rb.unsafe_offset(n_z + 1)
            var rd = rc.unsafe_offset(n_z + 1)
            ra[unsafe_offset=0] = 0
            rb[unsafe_offset=0] = 0
            rc[unsafe_offset=0] = 0
            rd[unsafe_offset=0] = 0
            ra[unsafe_offset=n_z] = 0
            rb[unsafe_offset=n_z] = 0
            rc[unsafe_offset=n_z] = 0
            rd[unsafe_offset=n_z] = 0
            var q = Float32(0.25)

            for i2 in range(1, n_xl):
                var o00 = i3 * n21 + i2 * n_z
                var o01 = o00 - n_z
                var o10 = o00 - n21
                var o11 = o10 - n_z

                @always_inline
                def cell_lhs[w: Int](i1: Int) {
                    var px,
                    var pw,
                    var pp2,
                    var pp3,
                    var ra,
                    var rb,
                    var rc,
                    var rd,
                    var o00,
                    var o01,
                    var o10,
                    var o11,
                    var w1s,
                    var q,
                }:
                    var wpi = pw.unsafe_load[width=w](o00 + i1)
                    var p2i = pp2.unsafe_load[width=w](o00 + i1)
                    var p3i = pp3.unsafe_load[width=w](o00 + i1)
                    var wps = wpi * wpi
                    var d11 = w1s + wps * (p2i * p2i + p3i * p3i)
                    var d12 = wps * p2i
                    var d13 = wps * p3i
                    var xa = px.unsafe_load[width=w](o00 + i1) - px.unsafe_load[width=w](o11 + i1 - 1)
                    var xd = px.unsafe_load[width=w](o11 + i1) - px.unsafe_load[width=w](o00 + i1 - 1)
                    var xb = px.unsafe_load[width=w](o01 + i1) - px.unsafe_load[width=w](o10 + i1 - 1)
                    var xc = px.unsafe_load[width=w](o10 + i1) - px.unsafe_load[width=w](o01 + i1 - 1)
                    var x1 = q * (xa + xb + xc + xd)
                    var x2 = q * (xa - xb + xc - xd)
                    var x3 = q * (xa + xb - xc - xd)
                    var y1 = d11 * x1 + d12 * x2 + d13 * x3
                    var y2 = d12 * x1 + wps * x2
                    var y3 = d13 * x1 + wps * x3
                    ra.unsafe_store(i1, q * (y1 + y2 + y3))
                    rb.unsafe_store(i1, q * (y1 - y2 + y3))
                    rc.unsafe_store(i1, q * (y1 + y2 - y3))
                    rd.unsafe_store(i1, q * (y1 - y2 - y3))

                var i1 = 1
                while i1 + W <= n_z:
                    cell_lhs[W](i1)
                    i1 += W
                while i1 < n_z:
                    cell_lhs[1](i1)
                    i1 += 1

                @always_inline
                def scatter_lhs[w: Int](k: Int) {
                    var py, var ra, var rb, var rc, var rd, var o00, var o01, var o10, var o11
                }:
                    var a0 = ra.unsafe_load[width=w](k)
                    var a1 = ra.unsafe_load[width=w](k + 1)
                    var b0 = rb.unsafe_load[width=w](k)
                    var b1 = rb.unsafe_load[width=w](k + 1)
                    var c0 = rc.unsafe_load[width=w](k)
                    var c1 = rc.unsafe_load[width=w](k + 1)
                    var d0 = rd.unsafe_load[width=w](k)
                    var d1 = rd.unsafe_load[width=w](k + 1)
                    py.unsafe_store(o00 + k, py.unsafe_load[width=w](o00 + k) + a0 - d1)
                    py.unsafe_store(o01 + k, py.unsafe_load[width=w](o01 + k) + b0 - c1)
                    py.unsafe_store(o10 + k, py.unsafe_load[width=w](o10 + k) + c0 - b1)
                    py.unsafe_store(o11 + k, py.unsafe_load[width=w](o11 + k) + d0 - a1)

                var k = 0
                while k + W <= n_z:
                    scatter_lhs[W](k)
                    k += W
                while k < n_z:
                    scatter_lhs[1](k)
                    k += 1

        parallelize(slice_lhs, n_color)


def _zero_ends(x_addr: Int, n_traces: Int, n_z: Int, fix_bottom: Bool):
    var px = F32Ptr(unsafe_from_address=x_addr)

    def work(tr: Int) {var px, var n_z, var fix_bottom}:
        var off = tr * n_z
        px[unsafe_offset=off] = Float32(0.0)
        if fix_bottom:
            px[unsafe_offset=off + n_z - 1] = Float32(0.0)

    parallelize(work, n_traces)


def _apply_smooth_s(
    x_addr: Int,
    wp_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    ec1: ExpCoefs,
    c2: Float32,
    c3: Float32,
    fix_bottom: Bool,
    ctx_addr: Int,
):
    """Hale/Wu symmetric preconditioner S: IL smooth -> XL smooth -> Z smooth -> zero ends."""
    if c3 > Float32(0.0):
        lsmooth_axis_inplace(x_addr, wp_addr, 1, n_il, n_xl * n_z, c3, ctx_addr)
    if c2 > Float32(0.0):
        lsmooth_axis_inplace(x_addr, wp_addr, n_il, n_xl, n_z, c2, ctx_addr)
    if ec1.active:
        expsmooth_axis_inplace(x_addr, n_il * n_xl, n_z, 1, ec1, ctx_addr)
    _zero_ends(x_addr, n_il * n_xl, n_z, fix_bottom)


def _apply_smooth_st(
    x_addr: Int,
    wp_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    ec1: ExpCoefs,
    c2: Float32,
    c3: Float32,
    fix_bottom: Bool,
    ctx_addr: Int,
):
    """Adjoint preconditioner S': zero ends -> Z smooth -> XL smooth -> IL smooth."""
    _zero_ends(x_addr, n_il * n_xl, n_z, fix_bottom)
    if ec1.active:
        expsmooth_axis_inplace(x_addr, n_il * n_xl, n_z, 1, ec1, ctx_addr)
    if c2 > Float32(0.0):
        lsmooth_axis_inplace(x_addr, wp_addr, n_il, n_xl, n_z, c2, ctx_addr)
    if c3 > Float32(0.0):
        lsmooth_axis_inplace(x_addr, wp_addr, 1, n_il, n_xl * n_z, c3, ctx_addr)


def clean_shifts_inplace(r_addr: Int, n_traces: Int, n_z: Int):
    """Guarantee strict monotonicity of `u1(z) = z + r(z)` per trace."""
    var pr = F32Ptr(unsafe_from_address=r_addr)

    def work(tr: Int) {var pr, var n_z}:
        var off = tr * n_z
        for z in range(1, n_z):
            var lo = pr[unsafe_offset=off + z - 1] - Float32(0.99)
            if pr[unsafe_offset=off + z] <= lo:
                pr[unsafe_offset=off + z] = lo

    parallelize(work, n_traces)


def solve_wu_hale_pcg_3d(
    ws_addr: Int,
    p_il_addr: Int,
    p_xl_addr: Int,
    wp_addr: Int,
    out_rgt_addr: Int,
    opt_horizon_addr: Int,
    opt_barrier_addr: Int,
    opt_fault_mask_addr: Int,
    sigma1: Float32,
    sigma2: Float32,
    sigma3: Float32,
    weight1: Float32,
    horizon_weight: Float32,
    cg_max_iters: Int,
    cg_tol: Float32,
    fix_bottom: Bool,
    ctx_addr: Int,
) -> Int32:
    """Solve Hale (2010) / Wu & Hale (2015) global 3D RGT shifts `u1(il, xl, z)` via PCG.

    - Reuses persistent `WuHaleWorkspace` (zero per-iteration allocations).
    - Supports optional 2D horizon pin constraints (`opt_horizon_addr`), optional 2D
      unconformity barrier (`opt_barrier_addr`), and optional 2D fault wall mask
      (`opt_fault_mask_addr`, u8) blocking lateral smoothing across faults.
    - Writes strictly monotonic sample-index RGT `u1(il, xl, z) ∈ [0, n_z-1]` into `out_rgt_addr`.
    """
    if ws_addr == 0 or p_il_addr == 0 or p_xl_addr == 0 or wp_addr == 0 or out_rgt_addr == 0:
        return SEIS_ERR_INVALID
    var ws = Pointer[WuHaleWorkspace, MutAnyOrigin](unsafe_from_address=ws_addr)
    var n_il = ws[].n_il
    var n_xl = ws[].n_xl
    var n_z = ws[].n_z
    var n_vox = ws[].n_vox
    var n_traces = n_il * n_xl

    var res_addr = ws[].res_addr
    var d_addr = ws[].d_addr
    var q_addr = ws[].q_addr
    var z_addr = ws[].z_addr
    var rows_addr = ws[].rows_addr
    var dot_addr = ws[].dot_addr
    var n_chunks = ws[].n_dot_chunks

    # Prepare effective weight cube (copy into `q_addr` temporarily only if masks modify wp;
    # better: copy wp into `z_addr`? No, we need wp immutable across CG, so modify a local
    # masked copy ONLY if fault_mask or barrier is provided; otherwise use wp_addr directly!)
    var eff_wp_addr = wp_addr
    var owned_wp = False
    if opt_fault_mask_addr != 0 or opt_barrier_addr != 0:
        eff_wp_addr = c_alloc_f32(n_vox)
        if eff_wp_addr == 0:
            return SEIS_ERR_RUNTIME
        owned_wp = True
        c_copy_f32(eff_wp_addr, wp_addr, n_vox)
        var peff = F32Ptr(unsafe_from_address=eff_wp_addr)
        if opt_fault_mask_addr != 0:
            var pm = U8ConstPtr(unsafe_from_address=opt_fault_mask_addr)

            def apply_fault_mask(tr: Int) {var peff, var pm, var n_z}:
                if pm[unsafe_offset=tr] != 0:
                    var off = tr * n_z
                    for z in range(n_z):
                        peff[unsafe_offset=off + z] = Float32(0.0)

            parallelize(apply_fault_mask, n_traces)
        if opt_barrier_addr != 0:
            var pb = F32ConstPtr(unsafe_from_address=opt_barrier_addr)

            def apply_barrier(tr: Int) {var peff, var pb, var n_z}:
                var bz = pb[unsafe_offset=tr]
                if not isnan(bz) and bz >= Float32(0.0) and bz <= Float32(n_z - 1):
                    var zi = Int(bz + Float32(0.5))
                    var off = tr * n_z
                    for dz in range(-1, 2):
                        var k = zi + dz
                        if k >= 0 and k < n_z:
                            peff[unsafe_offset=off + k] = Float32(0.0)

            parallelize(apply_barrier, n_traces)

    # Optional horizon pin equations: accumulate pin_idx, pin_target per trace (O(n_traces), ~4 MB!)
    var has_hor = opt_horizon_addr != 0 and horizon_weight > Float32(0.0)
    var pin_z_addr = 0
    var pin_t_addr = 0
    var w_hor_sq = Float32(0.0)
    if has_hor:
        var phor = F32ConstPtr(unsafe_from_address=opt_horizon_addr)
        var sum_z = 0.0
        var cnt_z = 0
        for tr in range(n_traces):
            var hv = phor[unsafe_offset=tr]
            if not isnan(hv) and hv >= Float32(0.0) and hv <= Float32(n_z - 1):
                sum_z += Float64(hv)
                cnt_z += 1
        if cnt_z >= 4:
            var mean_z = Float32(sum_z / Float64(cnt_z))
            pin_z_addr = c_alloc_i32(n_traces)
            pin_t_addr = c_alloc_f32(n_traces)
            if pin_z_addr != 0 and pin_t_addr != 0:
                var pz = I32Ptr(unsafe_from_address=pin_z_addr)
                var pt = F32Ptr(unsafe_from_address=pin_t_addr)
                for tr in range(n_traces):
                    var hv = phor[unsafe_offset=tr]
                    if not isnan(hv) and hv >= Float32(0.0) and hv <= Float32(n_z - 1):
                        var zi = Int(hv + Float32(0.5))
                        if zi < 1:
                            zi = 1
                        elif zi >= n_z - 1:
                            zi = n_z - 2
                        pz[unsafe_offset=tr] = Int32(zi)
                        # Shift target: u1(zi) = zi + r(zi) == mean_z => r(zi) = mean_z - hv
                        pt[unsafe_offset=tr] = mean_z - hv
                    else:
                        pz[unsafe_offset=tr] = Int32(-1)
                        pt[unsafe_offset=tr] = Float32(0.0)
                w_hor_sq = horizon_weight * horizon_weight
            else:
                has_hor = False
        else:
            has_hor = False

    var ec1 = make_exponential_coefs(sigma1, n_z)
    var c2 = Float32(0.5) * sigma2 * sigma2 if sigma2 >= Float32(1.0) else Float32(0.0)
    var c3 = Float32(0.5) * sigma3 * sigma3 if sigma3 >= Float32(1.0) else Float32(0.0)
    var w1 = weight1 if weight1 > Float32(1e-4) else Float32(1e-4)
    var damping_sq = Float32(1e-4) if not fix_bottom else Float32(0.0)
    var bot_w_sq = Float32(0.05 * 0.05) if not fix_bottom else Float32(0.0)

    comptime STAGE_RHS: StaticString = "Mojo Wu & Hale: Building Normal Equations\0"
    comptime STAGE_CG: StaticString = "Mojo Wu & Hale: Preconditioned CG Solve\0"
    comptime STAGE_POST: StaticString = "Mojo Wu & Hale: Finalizing Monotonic RGT\0"
    report_progress(ctx_addr, 0, cg_max_iters, STAGE_RHS)

    # 1. Build RHS b = S' (G' W (-W p) + pin_rhs) inside `res_addr`
    _make_rhs3(p_xl_addr, p_il_addr, eff_wp_addr, res_addr, rows_addr, n_il, n_xl, n_z, ctx_addr)
    if has_hor and pin_z_addr != 0:
        var pres = F32Ptr(unsafe_from_address=res_addr)
        var pz = I32Ptr(unsafe_from_address=pin_z_addr)
        var pt = F32Ptr(unsafe_from_address=pin_t_addr)
        for tr in range(n_traces):
            var zi = Int(pz[unsafe_offset=tr])
            if zi >= 0:
                pres[unsafe_offset=tr * n_z + zi] += w_hor_sq * pt[unsafe_offset=tr]

    _apply_smooth_st(res_addr, eff_wp_addr, n_il, n_xl, n_z, ec1, c2, c3, fix_bottom, ctx_addr)

    # 2. Initialize x = 0 (stored in `out_rgt_addr` during PCG), d = res
    c_zero_f32(out_rgt_addr, n_vox)
    c_copy_f32(d_addr, res_addr, n_vox)

    var r_dot_r = _parallel_dot(res_addr, res_addr, n_vox, dot_addr, n_chunks)
    var b_norm = sqrt(r_dot_r)
    var tol_sq = Float64(cg_tol) * Float64(cg_tol) * r_dot_r
    var max_it = cg_max_iters if cg_max_iters > 1 else 1
    var px_sol = F32Ptr(unsafe_from_address=out_rgt_addr)
    var pres = F32Ptr(unsafe_from_address=res_addr)
    var pd = F32Ptr(unsafe_from_address=d_addr)
    var pq = F32Ptr(unsafe_from_address=q_addr)
    var pzbuf = F32Ptr(unsafe_from_address=z_addr)

    # 3. Preconditioned Conjugate Gradient loop (zero heap allocations!)
    var it = 0
    while it < max_it and r_dot_r > tol_sq and b_norm > 1e-12:
        if is_cancelled(ctx_addr):
            if owned_wp:
                c_free_addr(eff_wp_addr)
            c_free_addr(pin_z_addr)
            c_free_addr(pin_t_addr)
            return SEIS_ERR_CANCELLED

        # q = S' (G' D G + diag_pins + damping) S d
        c_copy_f32(z_addr, d_addr, n_vox)
        _apply_smooth_s(z_addr, eff_wp_addr, n_il, n_xl, n_z, ec1, c2, c3, fix_bottom, ctx_addr)
        c_zero_f32(q_addr, n_vox)
        _apply_lhs3(
            z_addr, q_addr, eff_wp_addr, p_xl_addr, p_il_addr, w1, rows_addr, n_il, n_xl, n_z, ctx_addr
        )

        # Add optional horizon pins & soft bottom / damping terms on `z` -> `q`
        if has_hor and pin_z_addr != 0:
            var pz_idx = I32Ptr(unsafe_from_address=pin_z_addr)
            for tr in range(n_traces):
                var zi = Int(pz_idx[unsafe_offset=tr])
                if zi >= 0:
                    var off = tr * n_z + zi
                    pq[unsafe_offset=off] += w_hor_sq * pzbuf[unsafe_offset=off]

        if damping_sq > Float32(0.0) or bot_w_sq > Float32(0.0):
            def add_damp(tr: Int) {var pq, var pzbuf, var n_z, var damping_sq, var bot_w_sq}:
                var off = tr * n_z
                if damping_sq > Float32(0.0):
                    for z in range(n_z):
                        pq[unsafe_offset=off + z] += damping_sq * pzbuf[unsafe_offset=off + z]
                if bot_w_sq > Float32(0.0):
                    pq[unsafe_offset=off + n_z - 1] += bot_w_sq * pzbuf[unsafe_offset=off + n_z - 1]

            parallelize(add_damp, n_traces)

        _apply_smooth_st(q_addr, eff_wp_addr, n_il, n_xl, n_z, ec1, c2, c3, fix_bottom, ctx_addr)

        var dq = _parallel_dot(d_addr, q_addr, n_vox, dot_addr, n_chunks)
        if dq <= 1e-24:
            break
        var alpha = Float32(r_dot_r / dq)

        # x += alpha * d; res -= alpha * q
        var chunk = (n_vox + n_chunks - 1) // n_chunks

        def cg_axpy(t: Int) {var px_sol, var pres, var pd, var pq, var alpha, var n_vox, var chunk}:
            var lo = t * chunk
            var hi = min(n_vox, lo + chunk)
            var i = lo
            while i + W <= hi:
                px_sol.unsafe_store(
                    i, px_sol.unsafe_load[width=W](i) + alpha * pd.unsafe_load[width=W](i)
                )
                pres.unsafe_store(
                    i, pres.unsafe_load[width=W](i) - alpha * pq.unsafe_load[width=W](i)
                )
                i += W
            while i < hi:
                px_sol[unsafe_offset=i] += alpha * pd[unsafe_offset=i]
                pres[unsafe_offset=i] -= alpha * pq[unsafe_offset=i]
                i += 1

        parallelize(cg_axpy, n_chunks)

        var r_dot_r_new = _parallel_dot(res_addr, res_addr, n_vox, dot_addr, n_chunks)
        var beta = Float32(r_dot_r_new / r_dot_r) if r_dot_r > 1e-24 else Float32(0.0)
        r_dot_r = r_dot_r_new

        # d = res + beta * d
        def cg_dir(t: Int) {var pd, var pres, var beta, var n_vox, var chunk}:
            var lo = t * chunk
            var hi = min(n_vox, lo + chunk)
            var i = lo
            while i + W <= hi:
                pd.unsafe_store(
                    i, pres.unsafe_load[width=W](i) + beta * pd.unsafe_load[width=W](i)
                )
                i += W
            while i < hi:
                pd[unsafe_offset=i] = pres[unsafe_offset=i] + beta * pd[unsafe_offset=i]
                i += 1

        parallelize(cg_dir, n_chunks)
        it += 1
        report_progress(ctx_addr, it, max_it, STAGE_CG)

    # 4. Recover physical shift r = S x, enforce strict monotonicity, convert to RGT u1(z) = z + r(z)
    report_progress(ctx_addr, max_it, max_it, STAGE_POST)
    _apply_smooth_s(out_rgt_addr, eff_wp_addr, n_il, n_xl, n_z, ec1, c2, c3, fix_bottom, ctx_addr)
    clean_shifts_inplace(out_rgt_addr, n_traces, n_z)

    def shifts_to_rgt(tr: Int) {var px_sol, var n_z}:
        var off = tr * n_z
        for z in range(n_z):
            px_sol[unsafe_offset=off + z] = Float32(z) + px_sol[unsafe_offset=off + z]
        # Guarantee strict monotone increasing u1 with eps >= 1e-3 and rescale into [0, n_z - 1]
        for z in range(1, n_z):
            var min_next = px_sol[unsafe_offset=off + z - 1] + Float32(1e-3)
            if px_sol[unsafe_offset=off + z] < min_next:
                px_sol[unsafe_offset=off + z] = min_next
        var t_min = px_sol[unsafe_offset=off]
        var t_max = px_sol[unsafe_offset=off + n_z - 1]
        var span = t_max - t_min
        if span < Float32(1e-5):
            span = Float32(1e-5)
        var scale = Float32(n_z - 1) / span
        for z in range(n_z):
            px_sol[unsafe_offset=off + z] = (px_sol[unsafe_offset=off + z] - t_min) * scale

    parallelize(shifts_to_rgt, n_traces)

    if owned_wp:
        c_free_addr(eff_wp_addr)
    c_free_addr(pin_z_addr)
    c_free_addr(pin_t_addr)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


# =============================================================================
# 4. Precomputed 8-Tap Windowed-Sinc Table & Streaming Column Resampler
# =============================================================================


@fieldwise_init
struct SincTableHandle(Copyable, Movable):
    var nsinc: Int
    var lsinc: Int
    var table_addr: Int


def sinc_table_create() -> Int:
    """Build 513-phase × 8-tap Blackman-windowed sinc interpolation table in `seis_op_prepare`."""
    var h_addr = c_calloc_bytes(1, size_of[SincTableHandle]())
    if h_addr == 0:
        return 0
    var tbl_addr = c_alloc_f32(SINC_NSINC * SINC_LSINC)
    if tbl_addr == 0:
        c_free_addr(h_addr)
        return 0
    var pt = F32Ptr(unsafe_from_address=tbl_addr)
    var half = Float64(SINC_LSINC // 2)
    for ks in range(SINC_NSINC):
        var frac = Float64(ks) / Float64(SINC_NSINC - 1)
        var wsum = 0.0
        var tmp_vals = List[Float64](length=SINC_LSINC, fill=0.0)
        for k in range(SINC_LSINC):
            # Tap offset relative to sample index: k - (lsinc/2 - 1) - frac
            var x = Float64(k - (SINC_LSINC // 2 - 1)) - frac
            var sinc_v: Float64
            if abs(x) < 1e-10:
                sinc_v = 1.0
            else:
                var px = PI_F64 * x
                sinc_v = sin(px) / px
            # Blackman window over [-half, +half]
            var u = (x + half) / Float64(SINC_LSINC)
            var win = 0.0
            if u >= 0.0 and u <= 1.0:
                win = 0.42 - 0.5 * cos(2.0 * PI_F64 * u) + 0.08 * cos(4.0 * PI_F64 * u)
            var v = sinc_v * win
            tmp_vals[k] = v
            wsum += v
        var inv = 1.0 / wsum if abs(wsum) > 1e-12 else 1.0
        for k in range(SINC_LSINC):
            pt[unsafe_offset=ks * SINC_LSINC + k] = Float32(tmp_vals[k] * inv)

    var hp = Pointer[SincTableHandle, MutAnyOrigin](unsafe_from_address=h_addr)
    hp[] = SincTableHandle(SINC_NSINC, SINC_LSINC, tbl_addr)
    return h_addr


def sinc_table_destroy(h_addr: Int):
    if h_addr == 0:
        return
    var hp = Pointer[SincTableHandle, MutAnyOrigin](unsafe_from_address=h_addr)
    c_free_addr(hp[].table_addr)
    c_free_addr(h_addr)


def resample_column_sinc(
    seis_addr: Int,
    rgt_in_addr: Int,
    flat_out_addr: Int,
    rgt_out_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    sinc_handle_addr: Int,
    ctx_addr: Int,
) -> Int32:
    """Streaming per-column monotonic RGT projection + O(N) inversion + 8-tap sinc flatten.

    Takes `(seismic_col, rgt_col)` -> emits `(flattened_col, monotonic_rgt_col)` with zero
    full-volume allocation, suitable for `64×64×n_z` out-of-core `.sbrk` column streaming!
    """
    if seis_addr == 0 or rgt_in_addr == 0 or flat_out_addr == 0 or rgt_out_addr == 0 or n_z < 2:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var owned_tbl = 0
    var tbl_h = sinc_handle_addr
    if tbl_h == 0:
        owned_tbl = sinc_table_create()
        tbl_h = owned_tbl
        if tbl_h == 0:
            return SEIS_ERR_RUNTIME

    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=tbl_h)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc
    var pseis = F32ConstPtr(unsafe_from_address=seis_addr)
    var prgt_in = F32ConstPtr(unsafe_from_address=rgt_in_addr)
    var pflat = F32Ptr(unsafe_from_address=flat_out_addr)
    var prgt_out = F32Ptr(unsafe_from_address=rgt_out_addr)
    var n_traces = n_il * n_xl

    def work_trace(tr: Int) {
        var pseis,
        var prgt_in,
        var pflat,
        var prgt_out,
        var pt,
        var n_z,
        var nsinc,
        var lsinc,
        var ctx_addr,
    }:
        if (tr & 63) == 0 and is_cancelled(ctx_addr):
            return
        var off = tr * n_z
        # 1. Copy and enforce strict monotonicity on RGT trace u1(z) -> [0, n_z - 1]
        var u0 = prgt_in[unsafe_offset=off]
        prgt_out[unsafe_offset=off] = u0 if not isnan(u0) else Float32(0.0)
        for z in range(1, n_z):
            var v = prgt_in[unsafe_offset=off + z]
            if isnan(v):
                v = Float32(z)
            var lo = prgt_out[unsafe_offset=off + z - 1] + Float32(1e-3)
            prgt_out[unsafe_offset=off + z] = v if v >= lo else lo
        var t_min = prgt_out[unsafe_offset=off]
        var t_max = prgt_out[unsafe_offset=off + n_z - 1]
        var span = t_max - t_min
        if span < Float32(1e-5):
            span = Float32(1e-5)
        var scale = Float32(n_z - 1) / span
        for z in range(n_z):
            prgt_out[unsafe_offset=off + z] = (prgt_out[unsafe_offset=off + z] - t_min) * scale

        # 2. Invert u1(z) -> x1(tau) and apply 8-tap Blackman-sinc resampling in one O(n_z) sweep!
        var j1 = 0
        var nm1 = n_z - 1
        var half_m1 = lsinc // 2 - 1
        var nsincm1 = Float64(nsinc - 1)
        var nxum = n_z - lsinc

        for tau in range(n_z):
            var t_target = Float32(tau)
            while j1 + 1 < nm1 and prgt_out[unsafe_offset=off + j1 + 1] < t_target:
                j1 += 1
            var y0 = prgt_out[unsafe_offset=off + j1]
            var y1 = prgt_out[unsafe_offset=off + j1 + 1]
            var denom = y1 - y0
            var frac_z = (t_target - y0) / denom if denom > Float32(1e-6) else Float32(0.0)
            if frac_z < Float32(0.0):
                frac_z = Float32(0.0)
            elif frac_z > Float32(1.0):
                frac_z = Float32(1.0)
            var x_pos = Float64(j1) + Float64(frac_z)
            var ix = Int(x_pos)
            var f = x_pos - Float64(ix)
            var ks = Int(f * nsincm1 + 0.5)
            if ks < 0:
                ks = 0
            elif ks >= nsinc:
                ks = nsinc - 1
            var ao = ks * lsinc
            var kyu = ix - half_m1
            var acc = Float32(0.0)
            if kyu >= 0 and kyu <= nxum:
                for k in range(lsinc):
                    acc += pseis[unsafe_offset=off + kyu + k] * pt[unsafe_offset=ao + k]
            else:
                for k in range(lsinc):
                    var kk = kyu + k
                    if kk < 0:
                        kk = 0
                    elif kk > nm1:
                        kk = nm1
                    acc += pseis[unsafe_offset=off + kk] * pt[unsafe_offset=ao + k]
            pflat[unsafe_offset=off + tau] = acc

    parallelize(work_trace, n_traces)

    if owned_tbl != 0:
        sinc_table_destroy(owned_tbl)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK
