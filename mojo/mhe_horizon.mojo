# =============================================================================
# SeisTect Pure-Mojo 1.1+ Multi-Grid Least-Squares Horizon Extraction (MHE)
# (`mojo/mhe_horizon.mojo`)
#
# Full Pure-Mojo implementation of Xinming Wu & Sergey Fomel (2018):
#   "Least-squares horizons with local slopes and multigrid correlations"
#   GEOPHYSICS, 83(4), IM29–IM40 (https://github.com/xinwucwp/mhe)
#
# Zero Python dependency! Implements BOTH 3D (`HorizonExtractor3`) and 2D
# (`HorizonExtractor2`) algorithms with SIMD + multi-core `parallelize`:
#   1. Hale (2013) 1D Dynamic Time Warping (`dtw_find_shifts_1d`):
#      squared alignment error + average extrapolation + normalization +
#      symmetric forward/reverse error smoothing (`esmooth`) + integer
#      strain-bounded DP (`strain_max = 0.25` -> `b1 = 4`) + sub-sample
#      linear-path backtracking + exponential shift smoothing (`usmooth`).
#   2. 8-tap Blackman-windowed sinc interpolation (`sinc_sample_1d`) reusing
#      `SincTableHandle` from `rgt_math.mojo`.
#   3. 3D Surface Initialization (`mhe_surface_init_3d`):
#      1 control point -> flat surface; N control points -> median-centered
#      Biharmonic Thin-Plate Spline RBF (`r^2 ln r` + affine plane) with
#      fallback to exact-pin IDW for collinear/large control sets.
#   4. 3D Least-Squares Horizon Extraction (`mhe_extract_horizon_3d`):
#      - Local-slopes-only mode (`use_multigrid = False`)
#      - Local-slopes + multi-grid DTW correlations (`use_multigrid = True`)
#        with growing coarse-grid correlation radius `dm` and control-point
#        anchor radius `dc`, capable of tracking reflectors across large fault
#        throws from as few as 1 single seed point.
#      - Exact 2D staggered-grid SPD normal equations `A2`, optional curvature
#        regularization `w_curv * A_slope^2`, symmetric local-smoothing
#        preconditioner `M2 = C * S_il * S_xl(2σ) * S_il * C`, and Dave Hale's
#        Preconditioned Conjugate Gradient (`CgSolver`) with periodic residual
#        refresh and ~1 ns cooperative cancellation.
#   5. 2D Local Slope/Linearity + Horizon Curve Extraction (`HorizonExtractor2`):
#      - `compute_local_slopes_2d` (2D structure tensor slope + linearity `el`)
#      - `mhe_curve_init_2d` (1-point flat or natural cubic spline)
#      - `mhe_dip_predict_2d` (predictive curve from local slopes)
#      - `mhe_extract_horizon_2d` (2D least-squares with slopes only or slopes
#        + multi-grid DTW correlations, matching `HorizonExtractor2.java`).
# =============================================================================

from max.algorithm import parallelize
from std.math import ceil, exp, isnan, log, sqrt
from std.memory import Pointer
from std.sys import simd_width_of, size_of

from rgt_math import (
    ExpCoefs,
    SincTableHandle,
    _expsmooth_lanes,
    compute_tile_gst_3d,
    expsmooth_axis_inplace,
    lsmooth_axis_inplace,
    make_exponential_coefs,
    sinc_table_create,
    sinc_table_destroy,
)
from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    F64Ptr,
    I32Ptr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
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

comptime W_MHE: Int = simd_width_of[DType.float32]()


# =============================================================================
# 1. Fast 8-Tap Windowed-Sinc 1D Interpolation & Helpers
# =============================================================================


@always_inline
def _clamp_int(v: Int, lo: Int, hi: Int) -> Int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _round_int(v: Float32) -> Int:
    if v >= Float32(0.0):
        return Int(v + Float32(0.5))
    return -Int(-v + Float32(0.5))


@always_inline
def sinc_sample_1d(
    trc: F32ConstPtr,
    base_off: Int,
    n: Int,
    x: Float32,
    pt: F32ConstPtr,
    nsinc: Int,
    lsinc: Int,
) -> Float32:
    """Evaluate 1D sequence `trc[base_off .. base_off + n]` at fractional `x` via 8-tap sinc."""
    if n <= 0:
        return Float32(0.0)
    if n == 1:
        return trc[unsafe_offset=base_off]
    var nm1 = n - 1
    var xc = Float64(_clamp_f32(x, Float32(0.0), Float32(nm1)))
    var ix = Int(xc)
    if ix >= nm1:
        return trc[unsafe_offset=base_off + nm1]
    var f = xc - Float64(ix)
    var ks = Int(f * Float64(nsinc - 1) + 0.5)
    ks = _clamp_int(ks, 0, nsinc - 1)
    var ao = ks * lsinc
    var half_m1 = lsinc // 2 - 1
    var kyu = ix - half_m1
    var acc = Float32(0.0)
    if kyu >= 0 and kyu + lsinc <= n:
        for k in range(lsinc):
            acc += trc[unsafe_offset=base_off + kyu + k] * pt[unsafe_offset=ao + k]
    else:
        for k in range(lsinc):
            var kk = _clamp_int(kyu + k, 0, nm1)
            acc += trc[unsafe_offset=base_off + kk] * pt[unsafe_offset=ao + k]
    return acc


# =============================================================================
# 2. Hale (2013) 1D Dynamic Time Warping (`DynamicWarping(-um, +um)`)
# =============================================================================


def _dtw_normalize_errors(e: F32Ptr, count: Int):
    if count <= 0:
        return
    var emin = e[unsafe_offset=0]
    var emax = emin
    for i in range(1, count):
        var v = e[unsafe_offset=i]
        if v < emin:
            emin = v
        if v > emax:
            emax = v
    var span = emax - emin
    if span > Float32(1e-12):
        var inv = Float32(1.0) / span
        for i in range(count):
            e[unsafe_offset=i] = (e[unsafe_offset=i] - emin) * inv
    else:
        for i in range(count):
            e[unsafe_offset=i] = Float32(0.0)


def _dtw_accumulate_1d(
    dir_step: Int,
    b1: Int,
    n: Int,
    nl: Int,
    e: F32ConstPtr,
    d: F32Ptr,
):
    """Exact Hale (2013) strain-bounded 1D DP accumulation (`dir_step = +1` or `-1`).

    Enforces `|u[i] - u[i - b1]| <= 1`, i.e., `|du/di| <= 1 / b1 = strain_max`.
    Symmetric intermediate path-cost weighting guarantees forward & reverse
    accumulation evaluate the exact same diagonal path costs.
    """
    comptime HUGE: Float32 = Float32(1e30)
    var i_start = 0 if dir_step > 0 else (n - 1)
    var base0 = i_start * nl
    for il in range(nl):
        d[unsafe_offset=base0 + il] = e[unsafe_offset=base0 + il]

    var inv_b1 = Float32(1.0) / Float32(b1)
    for step in range(1, n):
        var i = step if dir_step > 0 else (n - 1 - step)
        var ip = i - dir_step
        var ib = i - dir_step * b1
        var can_diag = step >= b1
        var row_i = i * nl
        var row_ip = ip * nl
        var row_ib = ib * nl
        for il in range(nl):
            var best = d[unsafe_offset=row_ip + il]
            if can_diag:
                if il > 0:
                    var dm = d[unsafe_offset=row_ib + il - 1]
                    for k in range(1, b1):
                        var ik = (i - dir_step * k) * nl
                        var t = Float32(k) * inv_b1
                        dm += (Float32(1.0) - t) * e[unsafe_offset=ik + il] + t * e[
                            unsafe_offset=ik + il - 1
                        ]
                    if dm < best:
                        best = dm
                if il + 1 < nl:
                    var dp = d[unsafe_offset=row_ib + il + 1]
                    for k in range(1, b1):
                        var ik = (i - dir_step * k) * nl
                        var t = Float32(k) * inv_b1
                        dp += (Float32(1.0) - t) * e[unsafe_offset=ik + il] + t * e[
                            unsafe_offset=ik + il + 1
                        ]
                    if dp < best:
                        best = dp
            var ei = e[unsafe_offset=row_i + il]
            if best > HUGE:
                best = HUGE
            d[unsafe_offset=row_i + il] = ei + best


def dtw_find_shifts_1d(
    fp: F32ConstPtr,
    fm: F32ConstPtr,
    n: Int,
    um: Int,
    strain_max: Float32,
    esmooth: Int,
    usmooth: Float32,
    out_u: F32Ptr,
):
    """Compute Hale (2013) Dynamic Warping shifts `u[0..n]` aligning `fp[i] ≈ fm[i + u[i]]`.

    Matches `edu.mines.jtk.dsp.DynamicWarping(-um, +um)` with `ErrorExtrapolation.AVERAGE`,
    `setStrainMax(strain_max)`, `setErrorSmoothing(esmooth)`, and `setShiftSmoothing(usmooth)`.
    Uses only small stack/List buffers (~20-40 KB) so it scales cleanly inside `parallelize`.
    """
    if n <= 0:
        return
    if um <= 0:
        for i in range(n):
            out_u[unsafe_offset=i] = Float32(0.0)
        return

    var lmin = -um
    var nl = 2 * um + 1
    var n_err = n * nl
    var b1 = 1
    if strain_max > Float32(0.0) and strain_max < Float32(1.0):
        b1 = Int(ceil(Float64(1.0) / Float64(strain_max)))
        if b1 < 1:
            b1 = 1

    var e_buf = List[Float32](length=n_err, fill=Float32(0.0))
    var d_fwd = List[Float32](length=n_err, fill=Float32(0.0))
    var d_rev = List[Float32](length=n_err, fill=Float32(0.0))
    var pe = F32Ptr(unsafe_from_address=Int(e_buf.unsafe_ptr()))
    var pfwd = F32Ptr(unsafe_from_address=Int(d_fwd.unsafe_ptr()))
    var prev = F32Ptr(unsafe_from_address=Int(d_rev.unsafe_ptr()))

    # 1. Squared alignment error e[i, lag] = (fp[i] - fm[i + lag])^2 with AVERAGE extrapolation
    for il in range(nl):
        var lag = lmin + il
        var sum_v = Float64(0.0)
        var cnt_v = 0
        for i in range(n):
            var j = i + lag
            if j >= 0 and j < n:
                var diff = fp[unsafe_offset=i] - fm[unsafe_offset=j]
                var ev = diff * diff
                pe[unsafe_offset=i * nl + il] = ev
                sum_v += Float64(ev)
                cnt_v += 1
        var avg_e = Float32(sum_v / Float64(cnt_v)) if cnt_v > 0 else Float32(0.0)
        for i in range(n):
            var j = i + lag
            if j < 0 or j >= n:
                pe[unsafe_offset=i * nl + il] = avg_e

    _dtw_normalize_errors(pe, n_err)

    # 2. Symmetric forward+reverse error smoothing (`esmooth` passes)
    for _ in range(esmooth):
        _dtw_accumulate_1d(1, b1, n, nl, F32ConstPtr(unsafe_from_address=Int(pe)), pfwd)
        _dtw_accumulate_1d(-1, b1, n, nl, F32ConstPtr(unsafe_from_address=Int(pe)), prev)
        for k in range(n_err):
            pe[unsafe_offset=k] = pfwd[unsafe_offset=k] + prev[unsafe_offset=k] - pe[unsafe_offset=k]
        _dtw_normalize_errors(pe, n_err)

    # 3. Forward accumulation
    _dtw_accumulate_1d(1, b1, n, nl, F32ConstPtr(unsafe_from_address=Int(pe)), pfwd)

    # 4. Reverse backtracking with sub-sample linear interpolation along b1 steps
    var best_il = 0
    var row_last = (n - 1) * nl
    var best_d = pfwd[unsafe_offset=row_last]
    for il in range(1, nl):
        var dv = pfwd[unsafe_offset=row_last + il]
        if dv < best_d:
            best_d = dv
            best_il = il

    var i = n - 1
    var cur_il = best_il
    out_u[unsafe_offset=i] = Float32(lmin + cur_il)
    var inv_b1 = Float32(1.0) / Float32(b1)

    while i > 0:
        var ip = i - 1
        var d0 = pfwd[unsafe_offset=ip * nl + cur_il]
        var best_choice = 0  # 0 = stay, -1 = cur_il - 1, +1 = cur_il + 1
        var best_cost = d0
        if i >= b1:
            var ib = i - b1
            var row_ib = ib * nl
            if cur_il > 0:
                var dm = pfwd[unsafe_offset=row_ib + cur_il - 1]
                for k in range(1, b1):
                    var ik = (i - k) * nl
                    var t = Float32(k) * inv_b1
                    dm += (Float32(1.0) - t) * pe[unsafe_offset=ik + cur_il] + t * pe[
                        unsafe_offset=ik + cur_il - 1
                    ]
                if dm < best_cost:
                    best_cost = dm
                    best_choice = -1
            if cur_il + 1 < nl:
                var dp = pfwd[unsafe_offset=row_ib + cur_il + 1]
                for k in range(1, b1):
                    var ik = (i - k) * nl
                    var t = Float32(k) * inv_b1
                    dp += (Float32(1.0) - t) * pe[unsafe_offset=ik + cur_il] + t * pe[
                        unsafe_offset=ik + cur_il + 1
                    ]
                if dp < best_cost:
                    best_cost = dp
                    best_choice = 1

        if best_choice == 0:
            i = ip
            out_u[unsafe_offset=i] = Float32(lmin + cur_il)
        else:
            var prev_il = cur_il + best_choice
            var u_hi = Float32(lmin + cur_il)
            var dl = Float32(best_choice)
            for k in range(1, b1 + 1):
                out_u[unsafe_offset=i - k] = u_hi + dl * Float32(k) * inv_b1
            i -= b1
            cur_il = prev_il

    # 5. Optional two-sided exponential shift smoothing (`setShiftSmoothing(usmooth)`)
    if usmooth >= Float32(1.0) and n > 2:
        var ec = make_exponential_coefs(usmooth, n)
        if ec.active:
            _expsmooth_lanes[1, True](out_u, out_u, 0, n, 1, 1, ec)


# =============================================================================
# 3. 3D Surface Initialization (`HorizonExtractor3.surfaceInitialization`)
# =============================================================================


def _solve_dense_linear_f64(a: F64Ptr, b: F64Ptr, n: Int, out_x: F64Ptr) -> Bool:
    """Solve `A x = b` (`n × n`, `Float64`) via Gaussian elimination with partial pivoting."""
    for col in range(n):
        var piv_row = col
        var piv_abs = abs(a[unsafe_offset=col * n + col])
        for r in range(col + 1, n):
            var av = abs(a[unsafe_offset=r * n + col])
            if av > piv_abs:
                piv_abs = av
                piv_row = r
        if piv_abs < 1e-11:
            return False
        if piv_row != col:
            for c in range(col, n):
                var i1 = col * n + c
                var i2 = piv_row * n + c
                var tmp = a[unsafe_offset=i1]
                a[unsafe_offset=i1] = a[unsafe_offset=i2]
                a[unsafe_offset=i2] = tmp
            var tb = b[unsafe_offset=col]
            b[unsafe_offset=col] = b[unsafe_offset=piv_row]
            b[unsafe_offset=piv_row] = tb
        var inv_piv = 1.0 / a[unsafe_offset=col * n + col]
        for r in range(col + 1, n):
            var fac = a[unsafe_offset=r * n + col] * inv_piv
            if fac == 0.0:
                continue
            a[unsafe_offset=r * n + col] = 0.0
            for c in range(col + 1, n):
                a[unsafe_offset=r * n + c] -= fac * a[unsafe_offset=col * n + c]
            b[unsafe_offset=r] -= fac * b[unsafe_offset=col]

    var r = n - 1
    while r >= 0:
        var s = b[unsafe_offset=r]
        for c in range(r + 1, n):
            s -= a[unsafe_offset=r * n + c] * out_x[unsafe_offset=c]
        out_x[unsafe_offset=r] = s / a[unsafe_offset=r * n + r]
        r -= 1
    return True


def mhe_surface_init_3d(
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    k_il: I32Ptr,
    k_xl: I32Ptr,
    k_z: F32Ptr,
    n_ctrl: Int,
    out_hs: F32Ptr,
):
    """Initialize 2D horizon surface `hs[n_il, n_xl]` passing strictly through control points.

    Matches `HorizonExtractor3.surfaceInitialization`:
      - 1 control point  -> constant horizontal surface `z = k_z[0]`
      - 3..=128 points   -> median-centered Biharmonic Thin-Plate Spline RBF (`r^2 ln r` + affine)
      - 2 points / collinear / >128 -> exact-pin inverse-distance interpolation (`w = 1/d^2`)
    """
    var n_cells = n_il * n_xl
    if n_cells <= 0 or n_ctrl <= 0:
        return
    var z_max = Float32(n_z - 1) if n_z > 1 else Float32(0.0)

    if n_ctrl == 1:
        var z0 = _clamp_f32(k_z[unsafe_offset=0], Float32(0.0), z_max)
        for i in range(n_cells):
            out_hs[unsafe_offset=i] = z0
        return

    # Compute median control depth m1 (matching MedianFinder in HorizonExtractor3.java)
    var sorted_z = List[Float32](length=n_ctrl, fill=Float32(0.0))
    for i in range(n_ctrl):
        sorted_z[i] = k_z[unsafe_offset=i]
    # Simple insertion sort for small n_ctrl (exact median)
    for i in range(1, n_ctrl):
        var key = sorted_z[i]
        var j = i - 1
        while j >= 0 and sorted_z[j] > key:
            sorted_z[j + 1] = sorted_z[j]
            j -= 1
        sorted_z[j + 1] = key
    var m1 = sorted_z[n_ctrl // 2]

    # Exact Biharmonic Thin-Plate Spline RBF (`r^2 ln r` + affine plane) for 3..=128 points
    var tps_ok = False
    if n_ctrl >= 3 and n_ctrl <= 128:
        var m = n_ctrl + 3
        var mat_addr = c_alloc_f64(m * m)
        var rhs_addr = c_alloc_f64(m)
        var sol_addr = c_alloc_f64(m)
        if mat_addr != 0 and rhs_addr != 0 and sol_addr != 0:
            var pm = F64Ptr(unsafe_from_address=mat_addr)
            var pr = F64Ptr(unsafe_from_address=rhs_addr)
            var ps = F64Ptr(unsafe_from_address=sol_addr)
            for i in range(n_ctrl):
                var xi = Float64(k_il[unsafe_offset=i])
                var yi = Float64(k_xl[unsafe_offset=i])
                pr[unsafe_offset=i] = Float64(k_z[unsafe_offset=i] - m1)
                for j in range(n_ctrl):
                    if i == j:
                        pm[unsafe_offset=i * m + j] = 0.0
                    else:
                        var dx = xi - Float64(k_il[unsafe_offset=j])
                        var dy = yi - Float64(k_xl[unsafe_offset=j])
                        var r2 = dx * dx + dy * dy
                        pm[unsafe_offset=i * m + j] = 0.5 * r2 * log(r2) if r2 > 1e-12 else 0.0
                pm[unsafe_offset=i * m + n_ctrl] = 1.0
                pm[unsafe_offset=i * m + n_ctrl + 1] = xi
                pm[unsafe_offset=i * m + n_ctrl + 2] = yi
                pm[unsafe_offset=n_ctrl * m + i] = 1.0
                pm[unsafe_offset=(n_ctrl + 1) * m + i] = xi
                pm[unsafe_offset=(n_ctrl + 2) * m + i] = yi

            if _solve_dense_linear_f64(pm, pr, m, ps):
                var a0 = ps[unsafe_offset=n_ctrl]
                var a1 = ps[unsafe_offset=n_ctrl + 1]
                var a2 = ps[unsafe_offset=n_ctrl + 2]
                var m1_64 = Float64(m1)

                def eval_tps(il: Int) {
                    var out_hs, var k_il, var k_xl, var ps, var n_ctrl, var n_xl, var a0, var a1, var a2, var m1_64, var z_max
                }:
                    var xi = Float64(il)
                    var row = il * n_xl
                    for xl in range(n_xl):
                        var yi = Float64(xl)
                        var val = m1_64 + a0 + a1 * xi + a2 * yi
                        for c in range(n_ctrl):
                            var dx = xi - Float64(k_il[unsafe_offset=c])
                            var dy = yi - Float64(k_xl[unsafe_offset=c])
                            var r2 = dx * dx + dy * dy
                            if r2 > 1e-12:
                                val += ps[unsafe_offset=c] * 0.5 * r2 * log(r2)
                        out_hs[unsafe_offset=row + xl] = _clamp_f32(Float32(val), Float32(0.0), z_max)

                parallelize(eval_tps, n_il)
                tps_ok = True
        c_free_addr(mat_addr)
        c_free_addr(rhs_addr)
        c_free_addr(sol_addr)

    if not tps_ok:
        # Exact-pin Inverse Distance Weighting fallback (always well-conditioned, bounded)
        def eval_idw(il: Int) {
            var out_hs, var k_il, var k_xl, var k_z, var n_ctrl, var n_xl, var m1, var z_max
        }:
            var row = il * n_xl
            for xl in range(n_xl):
                var wsum = Float64(0.0)
                var vzsum = Float64(0.0)
                var exact = False
                var exact_z = m1
                for c in range(n_ctrl):
                    var di = Float64(il - Int(k_il[unsafe_offset=c]))
                    var dx = Float64(xl - Int(k_xl[unsafe_offset=c]))
                    var d2 = di * di + dx * dx
                    if d2 < 1e-9:
                        exact = True
                        exact_z = k_z[unsafe_offset=c]
                        break
                    var w = 1.0 / d2
                    wsum += w
                    vzsum += w * Float64(k_z[unsafe_offset=c])
                var z_est = exact_z if exact else (Float32(vzsum / wsum) if wsum > 0.0 else m1)
                out_hs[unsafe_offset=row + xl] = _clamp_f32(z_est, Float32(0.0), z_max)

        parallelize(eval_idw, n_il)

    # Pin control points exactly
    for c in range(n_ctrl):
        var ci = _clamp_int(Int(k_il[unsafe_offset=c]), 0, n_il - 1)
        var cx = _clamp_int(Int(k_xl[unsafe_offset=c]), 0, n_xl - 1)
        out_hs[unsafe_offset=ci * n_xl + cx] = _clamp_f32(k_z[unsafe_offset=c], Float32(0.0), z_max)


# =============================================================================
# 4. 3D MHE Solver (`HorizonExtractor3`): Lifecycle Workspace, A2, M2, PCG
# =============================================================================


@fieldwise_init
struct MheWorkspace3D(Copyable, Movable):
    """Lifecycle-managed 2D solver workspace (`seis_op_prepare` / `seis_op_destroy`).

    Holds ONLY 2D surface-sized buffers (`n_il × n_xl`): ~12× `f32` grids (~48 MB even
    for a 1000×1000 survey!) plus precomputed 8-tap Blackman-sinc table handle.
    """

    var n_il: Int
    var n_xl: Int
    var sinc_addr: Int
    var p_il_2d: Int
    var p_xl_2d: Int
    var ep_2d: Int
    var b_addr: Int
    var r_addr: Int
    var s_addr: Int
    var d_addr: Int
    var q_addr: Int
    var tmp1_addr: Int
    var tmp2_addr: Int
    var prev_hs_addr: Int
    var dot_addr: Int
    var n_dot_chunks: Int


def mhe_workspace_3d_create(n_il: Int, n_xl: Int) -> Int:
    if n_il < 2 or n_xl < 2:
        return 0
    var n_cells = n_il * n_xl
    var n_chunks = 32 if n_cells >= 4096 else 1
    var h_addr = c_calloc_bytes(1, size_of[MheWorkspace3D]())
    if h_addr == 0:
        return 0

    var sinc_addr = sinc_table_create()
    var p_il_2d = c_alloc_f32(n_cells)
    var p_xl_2d = c_alloc_f32(n_cells)
    var ep_2d = c_alloc_f32(n_cells)
    var b_addr = c_alloc_f32(n_cells)
    var r_addr = c_alloc_f32(n_cells)
    var s_addr = c_alloc_f32(n_cells)
    var d_addr = c_alloc_f32(n_cells)
    var q_addr = c_alloc_f32(n_cells)
    var tmp1_addr = c_alloc_f32(n_cells)
    var tmp2_addr = c_alloc_f32(n_cells)
    var prev_hs_addr = c_alloc_f32(n_cells)
    var dot_addr = c_alloc_f64(n_chunks)

    if (
        sinc_addr == 0
        or p_il_2d == 0
        or p_xl_2d == 0
        or ep_2d == 0
        or b_addr == 0
        or r_addr == 0
        or s_addr == 0
        or d_addr == 0
        or q_addr == 0
        or tmp1_addr == 0
        or tmp2_addr == 0
        or prev_hs_addr == 0
        or dot_addr == 0
    ):
        sinc_table_destroy(sinc_addr)
        c_free_addr(p_il_2d)
        c_free_addr(p_xl_2d)
        c_free_addr(ep_2d)
        c_free_addr(b_addr)
        c_free_addr(r_addr)
        c_free_addr(s_addr)
        c_free_addr(d_addr)
        c_free_addr(q_addr)
        c_free_addr(tmp1_addr)
        c_free_addr(tmp2_addr)
        c_free_addr(prev_hs_addr)
        c_free_addr(dot_addr)
        c_free_addr(h_addr)
        return 0

    Pointer[MheWorkspace3D, MutAnyOrigin](unsafe_from_address=h_addr)[] = MheWorkspace3D(
        n_il,
        n_xl,
        sinc_addr,
        p_il_2d,
        p_xl_2d,
        ep_2d,
        b_addr,
        r_addr,
        s_addr,
        d_addr,
        q_addr,
        tmp1_addr,
        tmp2_addr,
        prev_hs_addr,
        dot_addr,
        n_chunks,
    )
    return h_addr


def mhe_workspace_3d_destroy(h_addr: Int):
    if h_addr == 0:
        return
    var wp = Pointer[MheWorkspace3D, MutAnyOrigin](unsafe_from_address=h_addr)
    sinc_table_destroy(wp[].sinc_addr)
    c_free_addr(wp[].p_il_2d)
    c_free_addr(wp[].p_xl_2d)
    c_free_addr(wp[].ep_2d)
    c_free_addr(wp[].b_addr)
    c_free_addr(wp[].r_addr)
    c_free_addr(wp[].s_addr)
    c_free_addr(wp[].d_addr)
    c_free_addr(wp[].q_addr)
    c_free_addr(wp[].tmp1_addr)
    c_free_addr(wp[].tmp2_addr)
    c_free_addr(wp[].prev_hs_addr)
    c_free_addr(wp[].dot_addr)
    c_free_addr(h_addr)


@fieldwise_init
struct TracePair3D(Copyable, ImplicitlyCopyable, Movable):
    var p_il: Int32
    var p_xl: Int32
    var m_il: Int32
    var m_xl: Int32
    var scale: Float32


def _dot_2d(a_addr: Int, b_addr: Int, n: Int, dot_addr: Int, n_chunks: Int) -> Float64:
    var pa = F32ConstPtr(unsafe_from_address=a_addr)
    var pb = F32ConstPtr(unsafe_from_address=b_addr)
    if n_chunks <= 1 or n < 4096:
        var s = Float64(0.0)
        for i in range(n):
            s += Float64(pa[unsafe_offset=i]) * Float64(pb[unsafe_offset=i])
        return s
    var pd = F64Ptr(unsafe_from_address=dot_addr)
    var chunk = (n + n_chunks - 1) // n_chunks

    def work(t: Int) {var pa, var pb, var pd, var n, var chunk}:
        var lo = t * chunk
        var hi = min(n, lo + chunk)
        var acc = Float64(0.0)
        for i in range(lo, hi):
            acc += Float64(pa[unsafe_offset=i]) * Float64(pb[unsafe_offset=i])
        pd[unsafe_offset=t] = acc

    parallelize(work, n_chunks)
    var total = Float64(0.0)
    for t in range(n_chunks):
        total += pd[unsafe_offset=t]
    return total


def _apply_lhs_slope_2d(
    wp_addr: Int, x_addr: Int, y_addr: Int, n_il: Int, n_xl: Int
):
    """Exact 2D staggered-grid slope normal operator `y += (G' W^2 G) x` (red-black parallel)."""
    var pw = F32ConstPtr(unsafe_from_address=wp_addr)
    var px = F32ConstPtr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)

    for color in range(2):
        var n_color = (n_il - 1 - color + 1) // 2
        if n_color <= 0:
            continue

        def slice_lhs(ci: Int) {var color, var pw, var px, var py, var n_xl}:
            var il = 1 + color + 2 * ci
            var row0 = il * n_xl
            var row1 = (il - 1) * n_xl
            for xl in range(1, n_xl):
                var o00 = row0 + xl
                var o01 = o00 - 1
                var o10 = row1 + xl
                var o11 = o10 - 1
                var wpi = pw[unsafe_offset=o00]
                if wpi < Float32(0.05):
                    wpi = Float32(0.05)
                var ws = wpi * wpi * Float32(0.25)
                var xa = px[unsafe_offset=o00] - px[unsafe_offset=o11]
                var xb = px[unsafe_offset=o10] - px[unsafe_offset=o01]
                var y1 = ws * (xa + xb)
                var y2 = ws * (xa - xb)
                var ya = y1 + y2
                var yb = y1 - y2
                py[unsafe_offset=o00] += ya
                py[unsafe_offset=o01] -= yb
                py[unsafe_offset=o10] += yb
                py[unsafe_offset=o11] -= ya

        parallelize(slice_lhs, n_color)


def _apply_lhs_orth_laplacian_2d(
    wp_addr: Int,
    x_addr: Int,
    y_addr: Int,
    n_il: Int,
    n_xl: Int,
    alpha_orth: Float32,
):
    """Strictly SPD 4-neighbor orthogonal Laplacian stabilization killing the staggered checkerboard nullspace."""
    if alpha_orth <= Float32(0.0) or n_il < 2 or n_xl < 2:
        return
    var pw = F32ConstPtr(unsafe_from_address=wp_addr)
    var px = F32ConstPtr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)

    # Axial crossline edges: (il, xl - 1) <-> (il, xl); inline rows are 100% independent
    def xl_edges(il: Int) {var pw, var px, var py, var n_xl, var alpha_orth}:
        var row = il * n_xl
        for xl in range(1, n_xl):
            var a = row + xl - 1
            var b = row + xl
            var wa = pw[unsafe_offset=a]
            var wb = pw[unsafe_offset=b]
            var w = wa if wa < wb else wb
            if w < Float32(0.05):
                w = Float32(0.05)
            var d = alpha_orth * w * w * (px[unsafe_offset=b] - px[unsafe_offset=a])
            py[unsafe_offset=b] += d
            py[unsafe_offset=a] -= d

    parallelize(xl_edges, n_il)

    # Axial inline edges: (il - 1, xl) <-> (il, xl); red-black parity on `il` is 100% race-free
    for color in range(2):
        var n_color = (n_il - 1 - color + 1) // 2
        if n_color <= 0:
            continue

        def il_edges(ci: Int) {var color, var pw, var px, var py, var n_xl, var alpha_orth}:
            var il = 1 + color + 2 * ci
            var row0 = il * n_xl
            var row1 = (il - 1) * n_xl
            for xl in range(n_xl):
                var a = row1 + xl
                var b = row0 + xl
                var wa = pw[unsafe_offset=a]
                var wb = pw[unsafe_offset=b]
                var w = wa if wa < wb else wb
                if w < Float32(0.05):
                    w = Float32(0.05)
                var d = alpha_orth * w * w * (px[unsafe_offset=b] - px[unsafe_offset=a])
                py[unsafe_offset=b] += d
                py[unsafe_offset=a] -= d

        parallelize(il_edges, n_color)


@always_inline
def _stencil_w1d(d: Int) -> Float32:
    return Float32(0.5) if d == 0 else Float32(0.25)


@always_inline
def _stencil3x3_dot(
    px: F32ConstPtr, c_il: Int, c_xl: Int, n_il: Int, n_xl: Int
) -> Float32:
    """Evaluate normalized 3x3 Gaussian stencil `[0.25, 0.50, 0.25]^2` centered at `(c_il, c_xl)`."""
    var i_lo = c_il - 1 if c_il > 0 else 0
    var i_hi = c_il + 1 if c_il + 1 < n_il else n_il - 1
    var x_lo = c_xl - 1 if c_xl > 0 else 0
    var x_hi = c_xl + 1 if c_xl + 1 < n_xl else n_xl - 1
    var acc = Float32(0.0)
    var wsum = Float32(0.0)
    for ni in range(i_lo, i_hi + 1):
        var wi = _stencil_w1d(ni - c_il)
        var row = ni * n_xl
        for nx in range(x_lo, x_hi + 1):
            var w = wi * _stencil_w1d(nx - c_xl)
            acc += w * px[unsafe_offset=row + nx]
            wsum += w
    return acc / wsum if wsum > Float32(0.0) else Float32(0.0)


@always_inline
def _stencil3x3_add(
    py: F32Ptr, c_il: Int, c_xl: Int, n_il: Int, n_xl: Int, val: Float32
):
    """Exact transpose scatter `S^T val` of normalized 3x3 Gaussian stencil `[0.25, 0.50, 0.25]^2`."""
    var i_lo = c_il - 1 if c_il > 0 else 0
    var i_hi = c_il + 1 if c_il + 1 < n_il else n_il - 1
    var x_lo = c_xl - 1 if c_xl > 0 else 0
    var x_hi = c_xl + 1 if c_xl + 1 < n_xl else n_xl - 1
    var wsum_i = Float32(0.0)
    for ni in range(i_lo, i_hi + 1):
        wsum_i += _stencil_w1d(ni - c_il)
    var wsum_x = Float32(0.0)
    for nx in range(x_lo, x_hi + 1):
        wsum_x += _stencil_w1d(nx - c_xl)
    var wsum = wsum_i * wsum_x
    if wsum <= Float32(0.0):
        return
    var scale = val / wsum
    for ni in range(i_lo, i_hi + 1):
        var wi = _stencil_w1d(ni - c_il)
        var row = ni * n_xl
        for nx in range(x_lo, x_hi + 1):
            var w = wi * _stencil_w1d(nx - c_xl)
            py[unsafe_offset=row + nx] += scale * w


def _apply_screen_lhs_2d(
    pairs_ptr: Pointer[TracePair3D, ImmutAnyOrigin],
    n_pairs: Int,
    wp_addr: Int,
    x_addr: Int,
    y_addr: Int,
    n_il: Int,
    n_xl: Int,
):
    """Accumulate symmetric 3x3-smoothed multi-grid trace-correlation normal equations onto `y`."""
    if n_pairs <= 0:
        return
    var pw = F32ConstPtr(unsafe_from_address=wp_addr)
    var px = F32ConstPtr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)
    for k in range(n_pairs):
        var pr = pairs_ptr[unsafe_offset=k]
        if pr.scale <= Float32(0.0):
            continue
        var p_il = Int(pr.p_il)
        var p_xl = Int(pr.p_xl)
        var m_il = Int(pr.m_il)
        var m_xl = Int(pr.m_xl)
        var pidx = p_il * n_xl + p_xl
        var midx = m_il * n_xl + m_xl
        var wi = Float32(0.5) * (pw[unsafe_offset=pidx] + pw[unsafe_offset=midx])
        var xp = _stencil3x3_dot(px, p_il, p_xl, n_il, n_xl)
        var xm = _stencil3x3_dot(px, m_il, m_xl, n_il, n_xl)
        var dx = (xp - xm) * pr.scale * wi * wi
        _stencil3x3_add(py, p_il, p_xl, n_il, n_xl, dx)
        _stencil3x3_add(py, m_il, m_xl, n_il, n_xl, -dx)


def _apply_a2(
    w_curv: Float32,
    wp_addr: Int,
    pairs_ptr: Pointer[TracePair3D, ImmutAnyOrigin],
    n_pairs: Int,
    x_addr: Int,
    y_addr: Int,
    tmp1_addr: Int,
    tmp2_addr: Int,
    n_il: Int,
    n_xl: Int,
):
    var n_cells = n_il * n_xl
    c_zero_f32(y_addr, n_cells)
    _apply_lhs_slope_2d(wp_addr, x_addr, y_addr, n_il, n_xl)
    var alpha_orth = Float32(0.25) * w_curv
    if alpha_orth < Float32(0.035):
        alpha_orth = Float32(0.035)
    _apply_lhs_orth_laplacian_2d(wp_addr, x_addr, y_addr, n_il, n_xl, alpha_orth)
    if n_pairs > 0:
        _apply_screen_lhs_2d(pairs_ptr, n_pairs, wp_addr, x_addr, y_addr, n_il, n_xl)
    if w_curv > Float32(0.0):
        # Strictly SPD biharmonic curvature term: w_curv * (A_slope^T A_slope) x
        c_zero_f32(tmp1_addr, n_cells)
        c_zero_f32(tmp2_addr, n_cells)
        _apply_lhs_slope_2d(wp_addr, x_addr, tmp1_addr, n_il, n_xl)
        _apply_lhs_slope_2d(wp_addr, tmp1_addr, tmp2_addr, n_il, n_xl)
        var py = F32Ptr(unsafe_from_address=y_addr)
        var pt2 = F32ConstPtr(unsafe_from_address=tmp2_addr)
        for i in range(n_cells):
            py[unsafe_offset=i] += w_curv * pt2[unsafe_offset=i]


def _make_rhs_3d(
    wp_addr: Int,
    p_xl_addr: Int,
    p_il_addr: Int,
    pairs_ptr: Pointer[TracePair3D, ImmutAnyOrigin],
    n_pairs: Int,
    shifts_ptr: F32ConstPtr,
    b_addr: Int,
    n_il: Int,
    n_xl: Int,
):
    """Build RHS `b = G' W^2 p + screen_rhs` matching `HorizonExtractor3.makeRhs`."""
    c_zero_f32(b_addr, n_il * n_xl)
    var pw = F32ConstPtr(unsafe_from_address=wp_addr)
    var pp2 = F32ConstPtr(unsafe_from_address=p_xl_addr)
    var pp3 = F32ConstPtr(unsafe_from_address=p_il_addr)
    var py = F32Ptr(unsafe_from_address=b_addr)

    for il in range(1, n_il):
        var row0 = il * n_xl
        var row1 = (il - 1) * n_xl
        for xl in range(1, n_xl):
            var o00 = row0 + xl
            var o01 = o00 - 1
            var o10 = row1 + xl
            var o11 = o10 - 1
            var wpi = pw[unsafe_offset=o00]
            if wpi < Float32(0.05):
                wpi = Float32(0.05)
            var wps = wpi * wpi * Float32(0.5)
            var y1 = wps * pp2[unsafe_offset=o00]
            var y2 = wps * pp3[unsafe_offset=o00]
            var ya = y1 + y2
            var yb = y1 - y2
            py[unsafe_offset=o00] += ya
            py[unsafe_offset=o01] -= yb
            py[unsafe_offset=o10] += yb
            py[unsafe_offset=o11] -= ya

    for k in range(n_pairs):
        var pr = pairs_ptr[unsafe_offset=k]
        if pr.scale <= Float32(0.0):
            continue
        var p_il = Int(pr.p_il)
        var p_xl = Int(pr.p_xl)
        var m_il = Int(pr.m_il)
        var m_xl = Int(pr.m_xl)
        var pidx = p_il * n_xl + p_xl
        var midx = m_il * n_xl + m_xl
        var wi = Float32(0.5) * (pw[unsafe_offset=pidx] + pw[unsafe_offset=midx])
        var ui = -shifts_ptr[unsafe_offset=k] * pr.scale * wi * wi
        _stencil3x3_add(py, p_il, p_xl, n_il, n_xl, ui)
        _stencil3x3_add(py, m_il, m_xl, n_il, n_xl, -ui)


def _constrain_2d(
    k_il: I32Ptr,
    k_xl: I32Ptr,
    n_ctrl: Int,
    y_addr: Int,
    n_il: Int,
    n_xl: Int,
    zero_mean_shift: Bool,
):
    if n_ctrl <= 0:
        return
    var py = F32Ptr(unsafe_from_address=y_addr)
    if zero_mean_shift:
        # Yong Ma's modified constrainM from HorizonExtractor3.java
        var zshift = Float64(0.0)
        for c in range(n_ctrl):
            var ci = _clamp_int(Int(k_il[unsafe_offset=c]), 0, n_il - 1)
            var cx = _clamp_int(Int(k_xl[unsafe_offset=c]), 0, n_xl - 1)
            zshift -= Float64(py[unsafe_offset=ci * n_xl + cx])
        var zs = Float32(zshift / Float64(n_ctrl))
        var n_cells = n_il * n_xl
        for i in range(n_cells):
            py[unsafe_offset=i] += zs
    for c in range(n_ctrl):
        var ci = _clamp_int(Int(k_il[unsafe_offset=c]), 0, n_il - 1)
        var cx = _clamp_int(Int(k_xl[unsafe_offset=c]), 0, n_xl - 1)
        py[unsafe_offset=ci * n_xl + cx] = Float32(0.0)


def _apply_precond_m2(
    sigma_xl: Float32,
    sigma_il: Float32,
    ep_addr: Int,
    k_il: I32Ptr,
    k_xl: I32Ptr,
    n_ctrl: Int,
    x_addr: Int,
    y_addr: Int,
    n_il: Int,
    n_xl: Int,
    ctx_addr: Int,
):
    """Symmetric preconditioner `M2 = C · S_il(σ_il) · S_xl(2σ_xl) · S_il(σ_il) · C`."""
    c_copy_f32(y_addr, x_addr, n_il * n_xl)
    _constrain_2d(k_il, k_xl, n_ctrl, y_addr, n_il, n_xl, False)
    var c_il = Float32(0.5) * sigma_il * sigma_il if sigma_il >= Float32(1.0) else Float32(0.0)
    var s_xl2 = Float32(2.0) * sigma_xl
    var c_xl = Float32(0.5) * s_xl2 * s_xl2 if s_xl2 >= Float32(1.0) else Float32(0.0)
    if c_il > Float32(0.0):
        lsmooth_axis_inplace(y_addr, ep_addr, 1, n_il, n_xl, c_il, ctx_addr)
    if c_xl > Float32(0.0):
        lsmooth_axis_inplace(y_addr, ep_addr, n_il, n_xl, 1, c_xl, ctx_addr)
    if c_il > Float32(0.0):
        lsmooth_axis_inplace(y_addr, ep_addr, 1, n_il, n_xl, c_il, ctx_addr)
    _constrain_2d(k_il, k_xl, n_ctrl, y_addr, n_il, n_xl, False)


def _build_trace_pairs_3d(
    d_il: Int,
    d_xl: Int,
    dm: Int,
    dc: Int,
    k_il: I32Ptr,
    k_xl: I32Ptr,
    n_ctrl: Int,
    n_il: Int,
    n_xl: Int,
    scale: Float32,
) -> List[TracePair3D]:
    """Build multi-grid coarse trace pair list matching `HorizonExtractor3.getTraceIndexes`.

    Uses analytic Gaussian kernel weights `wm = exp(-0.5*(b_il^2+b_xl^2)/dm^2)` and
    `wc = exp(-0.5*(s_il^2+s_xl^2)/(dc^2+1))` matching the normalized impulse response of
    Mines JTK `RecursiveGaussianFilter(dm)` and `RecursiveGaussianFilter(1)*RecursiveGaussianFilter(dc)`.
    """
    var grid_il = List[Int]()
    var grid_xl = List[Int]()
    var il = 0
    while il < n_il:
        var xl = 0
        while xl < n_xl:
            grid_il.append(il)
            grid_xl.append(xl)
            xl += d_xl
        il += d_il

    var ns = len(grid_il)
    var pairs = List[TracePair3D]()
    var dm_f = Float64(dm if dm > 1 else 1)
    var inv_2dm2 = -0.5 / (dm_f * dm_f)
    var dm_sq = dm * dm

    for i in range(ns):
        var p_il = grid_il[i]
        var p_xl = grid_xl[i]
        for j in range(i + 1, ns):
            var m_il = grid_il[j]
            var m_xl = grid_xl[j]
            var bi = p_il - m_il
            var bx = p_xl - m_xl
            var d2 = bi * bi + bx * bx
            if d2 <= dm_sq and d2 > 0:
                var wm = Float32(exp(Float64(d2) * inv_2dm2))
                pairs.append(
                    TracePair3D(
                        Int32(p_il), Int32(p_xl), Int32(m_il), Int32(m_xl), scale * wm
                    )
                )

    var dc_f = Float64(dc if dc > 1 else 1)
    var inv_2dc2 = -0.5 / (dc_f * dc_f + 1.0)
    # Limit control-point anchoring count when user supplies dense pre-picked horizons
    var ctrl_step = 1 if n_ctrl <= 32 else (n_ctrl // 32)
    var ci_idx = 0
    while ci_idx < n_ctrl:
        var ki = _clamp_int(Int(k_il[unsafe_offset=ci_idx]), 0, n_il - 1)
        var kx = _clamp_int(Int(k_xl[unsafe_offset=ci_idx]), 0, n_xl - 1)
        var i_lo = _clamp_int(ki - dc, 0, n_il - 1)
        var i_hi = _clamp_int(ki + dc, 0, n_il - 1)
        var x_lo = _clamp_int(kx - dc, 0, n_xl - 1)
        var x_hi = _clamp_int(kx + dc, 0, n_xl - 1)
        var gi = i_lo
        while gi <= i_hi:
            var gx = x_lo
            while gx <= x_hi:
                if gi != ki or gx != kx:
                    var si = gi - ki
                    var sx = gx - kx
                    var d2 = si * si + sx * sx
                    var wc = Float32(exp(Float64(d2) * inv_2dc2))
                    pairs.append(
                        TracePair3D(
                            Int32(ki),
                            Int32(kx),
                            Int32(gi),
                            Int32(gx),
                            Float32(5.0) * scale * wc,
                        )
                    )
                gx += d_xl
            gi += d_il
        ci_idx += ctrl_step

    return pairs^


def _update_slopes_weights_3d(
    p_il_3d: Int,
    p_xl_3d: Int,
    ep_3d: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    hs_addr: Int,
    p_il_2d: Int,
    p_xl_2d: Int,
    ep_2d: Int,
    sinc_addr: Int,
    ctx_addr: Int,
):
    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=sinc_addr)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc
    var pp_il = F32ConstPtr(unsafe_from_address=p_il_3d)
    var pp_xl = F32ConstPtr(unsafe_from_address=p_xl_3d)
    var pep = F32ConstPtr(unsafe_from_address=ep_3d)
    var phs = F32ConstPtr(unsafe_from_address=hs_addr)
    var o_il = F32Ptr(unsafe_from_address=p_il_2d)
    var o_xl = F32Ptr(unsafe_from_address=p_xl_2d)
    var o_ep = F32Ptr(unsafe_from_address=ep_2d)
    var n_traces = n_il * n_xl

    def work(tr: Int) {
        var pp_il, var pp_xl, var pep, var phs, var o_il, var o_xl, var o_ep, var pt, var n_z, var nsinc, var lsinc, var ctx_addr
    }:
        if (tr & 127) == 0 and is_cancelled(ctx_addr):
            return
        var z = phs[unsafe_offset=tr]
        var off = tr * n_z
        var wi = sinc_sample_1d(pep, off, n_z, z, pt, nsinc, lsinc)
        o_ep[unsafe_offset=tr] = wi if wi > Float32(0.0005) else Float32(0.0005)
        o_xl[unsafe_offset=tr] = sinc_sample_1d(pp_xl, off, n_z, z, pt, nsinc, lsinc)
        o_il[unsafe_offset=tr] = sinc_sample_1d(pp_il, off, n_z, z, pt, nsinc, lsinc)

    parallelize(work, n_traces)


def _update_correlations_3d(
    um: Int,
    wd: Int,
    seis_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    pairs_ptr: Pointer[TracePair3D, MutAnyOrigin],
    n_pairs: Int,
    hs_addr: Int,
    shifts_ptr: F32Ptr,
    sinc_addr: Int,
    ctx_addr: Int,
):
    """Parallel Hale (2013) DTW shift estimation for all multi-grid coarse trace pairs."""
    if n_pairs <= 0:
        return
    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=sinc_addr)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc
    var pseis = F32ConstPtr(unsafe_from_address=seis_addr)
    var phs = F32ConstPtr(unsafe_from_address=hs_addr)
    var nc = 2 * wd + 1
    var eff_um = um if um < wd else (wd - 1 if wd > 1 else 1)

    def work(k: Int) {
        var pairs_ptr,
        var pseis,
        var phs,
        var shifts_ptr,
        var pt,
        var nsinc,
        var lsinc,
        var n_xl,
        var n_z,
        var wd,
        var nc,
        var eff_um,
        var ctx_addr,
    }:
        if (k & 31) == 0 and is_cancelled(ctx_addr):
            return
        var pr = pairs_ptr[unsafe_offset=k]
        var pidx = Int(pr.p_il) * n_xl + Int(pr.p_xl)
        var midx = Int(pr.m_il) * n_xl + Int(pr.m_xl)
        var hp_z = phs[unsafe_offset=pidx]
        var hm_z = phs[unsafe_offset=midx]
        var cp = _round_int(hp_z)
        var cm = _round_int(hm_z)

        var dm_edge = min(cm, abs(n_z - cm))
        var dp_edge = min(cp, abs(n_z - cp))
        if min(dm_edge, dp_edge) < 2:
            pairs_ptr[unsafe_offset=k].scale = Float32(0.0)
            shifts_ptr[unsafe_offset=k] = Float32(0.0)
            return

        var fp = List[Float32](length=nc, fill=Float32(0.0))
        var fm = List[Float32](length=nc, fill=Float32(0.0))
        var ui = List[Float32](length=nc, fill=Float32(0.0))
        var off_p = pidx * n_z
        var off_m = midx * n_z
        # Deterministic per-pair PRNG for out-of-bounds window fill (prevents boundary lock-in
        # just like `rd.nextInt(n1)` in HorizonExtractor3.java, while remaining 100% reproducible!)
        var rng = UInt64(k * 2654435761 + pidx * 131 + midx * 17 + 1)

        var sum_p2 = Float64(0.0)
        var sum_m2 = Float64(0.0)
        var zero_p = 0
        var zero_m = 0
        for idx_w in range(nc):
            var z1 = cp - wd + idx_w
            var vp: Float32
            if z1 < 0 or z1 >= n_z:
                rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                var rz = Int((rng >> UInt64(33)) % UInt64(n_z))
                vp = pseis[unsafe_offset=off_p + rz]
            else:
                vp = pseis[unsafe_offset=off_p + z1]
            if isnan(vp):
                vp = Float32(0.0)
            if vp == Float32(0.0):
                zero_p += 1
            fp[idx_w] = vp
            sum_p2 += Float64(vp) * Float64(vp)

            var z2 = cm - wd + idx_w
            var vm: Float32
            if z2 < 0 or z2 >= n_z:
                rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                var rz = Int((rng >> UInt64(33)) % UInt64(n_z))
                vm = pseis[unsafe_offset=off_m + rz]
            else:
                vm = pseis[unsafe_offset=off_m + z2]
            if isnan(vm):
                vm = Float32(0.0)
            if vm == Float32(0.0):
                zero_m += 1
            fm[idx_w] = vm
            sum_m2 += Float64(vm) * Float64(vm)

        var rms_p = sqrt(sum_p2 / Float64(nc))
        var rms_m = sqrt(sum_m2 / Float64(nc))
        var max_zeros = nc // 2
        if (
            not (rms_p >= 1e-4)
            or not (rms_m >= 1e-4)
            or zero_p > max_zeros
            or zero_m > max_zeros
        ):
            pairs_ptr[unsafe_offset=k].scale = Float32(0.0)
            shifts_ptr[unsafe_offset=k] = Float32(0.0)
            return
        var inv_p = Float32(1.0 / rms_p)
        var inv_m = Float32(1.0 / rms_m)
        for idx_w in range(nc):
            fp[idx_w] *= inv_p
            fm[idx_w] *= inv_m

        var p_fp = F32ConstPtr(unsafe_from_address=Int(fp.unsafe_ptr()))
        var p_fm = F32ConstPtr(unsafe_from_address=Int(fm.unsafe_ptr()))
        var p_ui = F32Ptr(unsafe_from_address=Int(ui.unsafe_ptr()))
        dtw_find_shifts_1d(p_fp, p_fm, nc, eff_um, Float32(0.25), 2, Float32(4.0), p_ui)

        var eval_pos = hm_z - Float32(cm) + Float32(wd)
        var u_interp = sinc_sample_1d(
            F32ConstPtr(unsafe_from_address=Int(p_ui)), 0, nc, eval_pos, pt, nsinc, lsinc
        )
        shifts_ptr[unsafe_offset=k] = u_interp + Float32(cm - cp)

    parallelize(work, n_pairs)


def _cg_solve_mhe_3d(
    ws: Pointer[MheWorkspace3D, MutAnyOrigin],
    w_curv: Float32,
    sigma_xl: Float32,
    sigma_il: Float32,
    pairs_ptr: Pointer[TracePair3D, ImmutAnyOrigin],
    n_pairs: Int,
    k_il: I32Ptr,
    k_xl: I32Ptr,
    n_ctrl: Int,
    x_addr: Int,
    cg_tol: Float32,
    cg_max_iters: Int,
    ctx_addr: Int,
) -> Int32:
    """Dave Hale Preconditioned Conjugate Gradient solver (`CgSolver.solve(A2, M2, b, x)`)."""
    var n_il = ws[].n_il
    var n_xl = ws[].n_xl
    var n_cells = n_il * n_xl
    var ep_addr = ws[].ep_2d
    var b_addr = ws[].b_addr
    var r_addr = ws[].r_addr
    var s_addr = ws[].s_addr
    var d_addr = ws[].d_addr
    var q_addr = ws[].q_addr
    var tmp1_addr = ws[].tmp1_addr
    var tmp2_addr = ws[].tmp2_addr
    var dot_addr = ws[].dot_addr
    var n_chunks = ws[].n_dot_chunks

    var px = F32Ptr(unsafe_from_address=x_addr)
    var pb = F32ConstPtr(unsafe_from_address=b_addr)
    var pr = F32Ptr(unsafe_from_address=r_addr)
    var ps = F32ConstPtr(unsafe_from_address=s_addr)
    var pd = F32Ptr(unsafe_from_address=d_addr)
    var pq = F32ConstPtr(unsafe_from_address=q_addr)

    # q = A x; r = b - q
    _apply_a2(w_curv, ep_addr, pairs_ptr, n_pairs, x_addr, q_addr, tmp1_addr, tmp2_addr, n_il, n_xl)
    for i in range(n_cells):
        pr[unsafe_offset=i] = pb[unsafe_offset=i] - pq[unsafe_offset=i]

    # s = M r; d = s
    _apply_precond_m2(sigma_xl, sigma_il, ep_addr, k_il, k_xl, n_ctrl, r_addr, s_addr, n_il, n_xl, ctx_addr)
    c_copy_f32(d_addr, s_addr, n_cells)

    var rsnorm = _dot_2d(r_addr, s_addr, n_cells, dot_addr, n_chunks)
    var rsnorm0 = rsnorm
    var bnorm = sqrt(_dot_2d(b_addr, b_addr, n_cells, dot_addr, n_chunks))
    var rnorm = sqrt(_dot_2d(r_addr, r_addr, n_cells, dot_addr, n_chunks))
    var tiny = Float64(cg_tol)
    var rsnorm_tol = tiny * tiny * rsnorm0
    var rnorm_tol = tiny * bnorm
    var max_it = cg_max_iters if cg_max_iters > 1 else 1

    for it in range(max_it):
        if (it & 7) == 0 and is_cancelled(ctx_addr):
            return SEIS_ERR_CANCELLED
        if rsnorm <= 1e-24 or rsnorm <= rsnorm_tol or rnorm <= rnorm_tol:
            break

        # q = A d
        _apply_a2(w_curv, ep_addr, pairs_ptr, n_pairs, d_addr, q_addr, tmp1_addr, tmp2_addr, n_il, n_xl)
        var dq = _dot_2d(d_addr, q_addr, n_cells, dot_addr, n_chunks)
        if dq <= 1e-24:
            break
        var alpha = Float32(rsnorm / dq)

        for i in range(n_cells):
            px[unsafe_offset=i] += alpha * pd[unsafe_offset=i]

        if (it % 50) == 49:
            _apply_a2(w_curv, ep_addr, pairs_ptr, n_pairs, x_addr, q_addr, tmp1_addr, tmp2_addr, n_il, n_xl)
            for i in range(n_cells):
                pr[unsafe_offset=i] = pb[unsafe_offset=i] - pq[unsafe_offset=i]
        else:
            for i in range(n_cells):
                pr[unsafe_offset=i] -= alpha * pq[unsafe_offset=i]

        rnorm = sqrt(_dot_2d(r_addr, r_addr, n_cells, dot_addr, n_chunks))
        _apply_precond_m2(sigma_xl, sigma_il, ep_addr, k_il, k_xl, n_ctrl, r_addr, s_addr, n_il, n_xl, ctx_addr)
        var rsnorm_old = rsnorm
        rsnorm = _dot_2d(r_addr, s_addr, n_cells, dot_addr, n_chunks)
        if rsnorm_old <= 1e-24:
            break
        var beta = Float32(rsnorm / rsnorm_old)
        for i in range(n_cells):
            pd[unsafe_offset=i] = ps[unsafe_offset=i] + beta * pd[unsafe_offset=i]

    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


def mhe_extract_horizon_3d(
    ws_addr: Int,
    seis_addr: Int,
    opt_dip_il_addr: Int,
    opt_dip_xl_addr: Int,
    opt_ep_addr: Int,
    seeds_grid_addr: Int,
    opt_init_surf_addr: Int,
    out_hs_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    use_multigrid: Bool,
    max_shift_um: Int,
    corr_half_win_wd: Int,
    coarse_grid_step: Int,
    corr_scale: Float32,
    ep_power: Float32,
    sigma_smooth: Float32,
    curv_weight: Float32,
    ex_iters: Int,
    cg_iters: Int,
    cg_tol: Float32,
    slope_smooth_xy: Int,
    slope_smooth_z: Int,
    max_dip: Float32,
    ctx_addr: Int,
) -> Int32:
    """Full Wu & Fomel (2018) 3D Least-Squares Horizon Extraction with Local Slopes & Multi-Grid DTW.

    Inputs:
      - `seis_addr`: 3D seismic cube `[n_il, n_xl, n_z]` (required).
      - `opt_dip_il_addr`, `opt_dip_xl_addr`, `opt_ep_addr`: optional precomputed 3D local slopes
        & planarity (`0` -> computed automatically in Mojo via `compute_tile_gst_3d`).
      - `seeds_grid_addr`: 2D `[n_il, n_xl]` `f32` grid where finite values mark control points.
      - `opt_init_surf_addr`: optional initial 2D `[n_il, n_xl]` surface (`0` -> auto-initialized
        via `mhe_surface_init_3d`).
    Output:
      - `out_hs_addr`: extracted 2D horizon elevation surface `z(il, xl) ∈ [0, n_z - 1]`.
    """
    if seis_addr == 0 or seeds_grid_addr == 0 or out_hs_addr == 0 or n_il < 2 or n_xl < 2 or n_z < 4:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var n_cells = n_il * n_xl
    var n_vox = n_cells * n_z

    # 1. Extract finite control points from `seeds_grid_addr`
    var pseeds = F32ConstPtr(unsafe_from_address=seeds_grid_addr)
    var ctrl_il = List[Int32]()
    var ctrl_xl = List[Int32]()
    var ctrl_z = List[Float32]()
    var z_max = Float32(n_z - 1)
    for il in range(n_il):
        var row = il * n_xl
        for xl in range(n_xl):
            var zv = pseeds[unsafe_offset=row + xl]
            if not isnan(zv) and zv >= Float32(0.0) and zv <= z_max:
                ctrl_il.append(Int32(il))
                ctrl_xl.append(Int32(xl))
                ctrl_z.append(zv)
    var n_ctrl = len(ctrl_z)
    if n_ctrl == 0:
        return SEIS_ERR_INVALID

    var k_il_ptr = I32Ptr(unsafe_from_address=Int(ctrl_il.unsafe_ptr()))
    var k_xl_ptr = I32Ptr(unsafe_from_address=Int(ctrl_xl.unsafe_ptr()))
    var k_z_ptr = F32Ptr(unsafe_from_address=Int(ctrl_z.unsafe_ptr()))

    # 2. Acquire or allocate lifecycle workspace
    var owned_ws = 0
    var ws_h = ws_addr
    if ws_h != 0:
        var check_ws = Pointer[MheWorkspace3D, ImmutAnyOrigin](unsafe_from_address=ws_h)
        if check_ws[].n_il != n_il or check_ws[].n_xl != n_xl:
            ws_h = 0
    if ws_h == 0:
        owned_ws = mhe_workspace_3d_create(n_il, n_xl)
        ws_h = owned_ws
        if ws_h == 0:
            return SEIS_ERR_RUNTIME
    var ws = Pointer[MheWorkspace3D, MutAnyOrigin](unsafe_from_address=ws_h)

    # 3. Compute or reuse 3D local slopes (p_il, p_xl) & raised planarity weights wp = ep^ep_power
    var owned_slopes = False
    var p_il_3d = opt_dip_il_addr
    var p_xl_3d = opt_dip_xl_addr
    var ep_3d: Int
    if p_il_3d == 0 or p_xl_3d == 0 or opt_ep_addr == 0:
        owned_slopes = True
        p_il_3d = c_alloc_f32(n_vox)
        p_xl_3d = c_alloc_f32(n_vox)
        ep_3d = c_alloc_f32(n_vox)
        if p_il_3d == 0 or p_xl_3d == 0 or ep_3d == 0:
            c_free_addr(p_il_3d)
            c_free_addr(p_xl_3d)
            c_free_addr(ep_3d)
            if owned_ws != 0:
                mhe_workspace_3d_destroy(owned_ws)
            return SEIS_ERR_RUNTIME

        comptime STAGE_SLOPE: StaticString = "Mojo MHE: Computing 3D Structure-Tensor Slopes\0"
        report_progress(ctx_addr, 0, ex_iters + 1, STAGE_SLOPE)
        var s_xy = slope_smooth_xy if slope_smooth_xy >= 1 else 2
        var s_z = slope_smooth_z if slope_smooth_z >= 1 else 4
        var md = max_dip if max_dip > Float32(0.1) else Float32(5.0)
        var rc_s = compute_tile_gst_3d(
            seis_addr,
            n_il,
            n_xl,
            n_z,
            n_xl * n_z,
            n_z,
            s_xy,
            s_z,
            md,
            p_il_3d,
            p_xl_3d,
            0,
            ep_3d,
            0,
            ctx_addr,
        )
        if rc_s != SEIS_OK:
            c_free_addr(p_il_3d)
            c_free_addr(p_xl_3d)
            c_free_addr(ep_3d)
            if owned_ws != 0:
                mhe_workspace_3d_destroy(owned_ws)
            return rc_s
    else:
        ep_3d = c_alloc_f32(n_vox)
        if ep_3d == 0:
            if owned_ws != 0:
                mhe_workspace_3d_destroy(owned_ws)
            return SEIS_ERR_RUNTIME
        c_copy_f32(ep_3d, opt_ep_addr, n_vox)

    # Apply Wu & Fomel planarity weighting `wp = ep^ep_power` (e.g. ep^4..ep^8 suppresses fault zones!)
    var pow_p = Float64(ep_power if ep_power > Float32(0.1) else Float32(4.0))
    var pep_mut = F32Ptr(unsafe_from_address=ep_3d)

    def raise_ep(i: Int) {var pep_mut, var pow_p}:
        var v = Float64(pep_mut[unsafe_offset=i])
        if v <= 1e-4:
            pep_mut[unsafe_offset=i] = Float32(0.0005)
        else:
            var vc = v if v < 1.0 else 1.0
            pep_mut[unsafe_offset=i] = Float32(exp(pow_p * log(vc)))

    parallelize(raise_ep, n_vox)

    # 4. Initialize horizon surface passing strictly through control points
    var pout = F32Ptr(unsafe_from_address=out_hs_addr)
    if opt_init_surf_addr != 0:
        var pinit = F32ConstPtr(unsafe_from_address=opt_init_surf_addr)
        var all_finite = True
        for i in range(n_cells):
            var v = pinit[unsafe_offset=i]
            if isnan(v):
                all_finite = False
                break
            pout[unsafe_offset=i] = _clamp_f32(v, Float32(0.0), z_max)
        if not all_finite:
            mhe_surface_init_3d(n_il, n_xl, n_z, k_il_ptr, k_xl_ptr, k_z_ptr, n_ctrl, pout)
        else:
            for c in range(n_ctrl):
                var ci = _clamp_int(Int(ctrl_il[c]), 0, n_il - 1)
                var cx = _clamp_int(Int(ctrl_xl[c]), 0, n_xl - 1)
                pout[unsafe_offset=ci * n_xl + cx] = _clamp_f32(ctrl_z[c], Float32(0.0), z_max)
    else:
        mhe_surface_init_3d(n_il, n_xl, n_z, k_il_ptr, k_xl_ptr, k_z_ptr, n_ctrl, pout)

    # 5. Outer fixed-point loop: resample slopes & multi-grid DTW correlations -> PCG update
    var n_outer = ex_iters if ex_iters >= 1 else 10
    var n_cg = cg_iters if cg_iters >= 5 else 100
    var tol = cg_tol if cg_tol > Float32(1e-5) else Float32(0.01)
    var sig = sigma_smooth if sigma_smooth >= Float32(1.0) else Float32(6.0)
    var w_curv = curv_weight if curv_weight >= Float32(0.0) else Float32(0.0)
    var scale = corr_scale if corr_scale > Float32(0.0) else Float32(0.01)

    # Coarse grid step: default 10 (Wu & Fomel 2018), gracefully adapted for small or very large grids
    var d_step = coarse_grid_step if coarse_grid_step >= 2 else 10
    var min_dim = n_il if n_il < n_xl else n_xl
    if d_step > min_dim // 4:
        d_step = min_dim // 4
    if d_step < 2:
        d_step = 2
    # Cap coarse nodes at ~2500 so multi-grid DTW stays interactively fast on huge surveys
    while (n_il // d_step + 1) * (n_xl // d_step + 1) > 2500:
        d_step += 2

    var um = _clamp_int(max_shift_um if max_shift_um >= 1 else 8, 1, max(1, n_z // 4))
    var wd = _clamp_int(corr_half_win_wd if corr_half_win_wd >= 4 else 20, 4, max(4, n_z // 2 - 1))
    var dm = max(d_step, 10)
    var dc = max(d_step, 10)
    var dm_max = min(100, max(n_il, n_xl))

    comptime STAGE_OUTER: StaticString = "Mojo MHE: Least-Squares + Multi-Grid DTW Iterations\0"
    var rc = SEIS_OK
    c_copy_f32(ws[].prev_hs_addr, out_hs_addr, n_cells)

    for iter in range(1, n_outer + 1):
        if is_cancelled(ctx_addr):
            rc = SEIS_ERR_CANCELLED
            break
        report_progress(ctx_addr, iter, n_outer + 1, STAGE_OUTER)

        _update_slopes_weights_3d(
            p_il_3d,
            p_xl_3d,
            ep_3d,
            n_il,
            n_xl,
            n_z,
            out_hs_addr,
            ws[].p_il_2d,
            ws[].p_xl_2d,
            ws[].ep_2d,
            ws[].sinc_addr,
            ctx_addr,
        )
        if is_cancelled(ctx_addr):
            rc = SEIS_ERR_CANCELLED
            break

        var pairs = List[TracePair3D]()
        var shifts = List[Float32]()
        if use_multigrid and iter > 1:
            var dm_cur = min(dm, dm_max)
            pairs = _build_trace_pairs_3d(
                d_step, d_step, dm_cur, dc, k_il_ptr, k_xl_ptr, n_ctrl, n_il, n_xl, scale
            )
            var np = len(pairs)
            if np > 0:
                shifts = List[Float32](length=np, fill=Float32(0.0))
                _update_correlations_3d(
                    um,
                    wd,
                    seis_addr,
                    n_il,
                    n_xl,
                    n_z,
                    Pointer[TracePair3D, MutAnyOrigin](unsafe_from_address=Int(pairs.unsafe_ptr())),
                    np,
                    out_hs_addr,
                    F32Ptr(unsafe_from_address=Int(shifts.unsafe_ptr())),
                    ws[].sinc_addr,
                    ctx_addr,
                )
            dm += 20
            dc += 20

        if is_cancelled(ctx_addr):
            rc = SEIS_ERR_CANCELLED
            break

        var n_pairs = len(pairs)
        var pairs_cptr = Pointer[TracePair3D, ImmutAnyOrigin](
            unsafe_from_address=Int(pairs.unsafe_ptr()) if n_pairs > 0 else out_hs_addr
        )
        var shifts_cptr = F32ConstPtr(
            unsafe_from_address=Int(shifts.unsafe_ptr()) if n_pairs > 0 else out_hs_addr
        )

        _make_rhs_3d(
            ws[].ep_2d,
            ws[].p_xl_2d,
            ws[].p_il_2d,
            pairs_cptr,
            n_pairs,
            shifts_cptr,
            ws[].b_addr,
            n_il,
            n_xl,
        )

        var iter_cg = 100 if (not use_multigrid and iter <= 5 and n_cg < 100) else n_cg
        rc = _cg_solve_mhe_3d(
            ws,
            w_curv,
            sig,
            sig,
            pairs_cptr,
            n_pairs,
            k_il_ptr,
            k_xl_ptr,
            n_ctrl,
            out_hs_addr,
            tol,
            iter_cg,
            ctx_addr,
        )
        if rc != SEIS_OK:
            break

        # Clamp surface to [0, n_z - 1] and guarantee exact control-point honor
        var ad_sum = Float64(0.0)
        var pprev = F32Ptr(unsafe_from_address=ws[].prev_hs_addr)
        for i in range(n_cells):
            var v = _clamp_f32(pout[unsafe_offset=i], Float32(0.0), z_max)
            pout[unsafe_offset=i] = v
            ad_sum += abs(Float64(v - pprev[unsafe_offset=i]))
            pprev[unsafe_offset=i] = v
        for c in range(n_ctrl):
            var ci = _clamp_int(Int(ctrl_il[c]), 0, n_il - 1)
            var cx = _clamp_int(Int(ctrl_xl[c]), 0, n_xl - 1)
            pout[unsafe_offset=ci * n_xl + cx] = _clamp_f32(ctrl_z[c], Float32(0.0), z_max)

        var mean_adj = ad_sum / Float64(n_cells)
        # Early exit after multi-grid radius has ramped up and surface stabilized
        if iter >= 4 and (not use_multigrid or dm >= dm_max) and mean_adj < 0.005:
            break

    if owned_slopes:
        c_free_addr(p_il_3d)
        c_free_addr(p_xl_3d)
    c_free_addr(ep_3d)
    if owned_ws != 0:
        mhe_workspace_3d_destroy(owned_ws)
    return rc


# =============================================================================
# 5. 2D Local Slopes & Horizon Curve Extraction (`HorizonExtractor2`)
# =============================================================================


def compute_local_slopes_2d(
    seis_2d_addr: Int,
    n_trc: Int,
    n_z: Int,
    sigma_z: Float32,
    sigma_x: Float32,
    pmax: Float32,
    out_p2_addr: Int,
    out_el_addr: Int,
    ctx_addr: Int,
) -> Int32:
    """2D structure-tensor local slope `p2 = dz/dx` and linearity `el = (eu-ev)/eu`."""
    if seis_2d_addr == 0 or out_p2_addr == 0 or out_el_addr == 0 or n_trc < 2 or n_z < 3:
        return SEIS_ERR_INVALID
    var n_tot = n_trc * n_z
    var g11 = c_alloc_f32(n_tot)
    var g22 = c_alloc_f32(n_tot)
    var g12 = c_alloc_f32(n_tot)
    if g11 == 0 or g22 == 0 or g12 == 0:
        c_free_addr(g11)
        c_free_addr(g22)
        c_free_addr(g12)
        return SEIS_ERR_RUNTIME

    var ps = F32ConstPtr(unsafe_from_address=seis_2d_addr)
    var p11 = F32Ptr(unsafe_from_address=g11)
    var p22 = F32Ptr(unsafe_from_address=g22)
    var p12 = F32Ptr(unsafe_from_address=g12)

    def grad2d(ix: Int) {var ps, var p11, var p22, var p12, var n_trc, var n_z}:
        var xm = ix - 1 if ix > 0 else 0
        var xp = ix + 1 if ix + 1 < n_trc else n_trc - 1
        var dx_s = Float32(1.0) / Float32(xp - xm) if xp > xm else Float32(0.0)
        var oc = ix * n_z
        var om = xm * n_z
        var op = xp * n_z
        for z in range(n_z):
            var zm = z - 1 if z > 0 else 0
            var zp = z + 1 if z + 1 < n_z else n_z - 1
            var dz_s = Float32(1.0) / Float32(zp - zm) if zp > zm else Float32(0.0)
            var g1 = (ps[unsafe_offset=oc + zp] - ps[unsafe_offset=oc + zm]) * dz_s
            var g2 = (ps[unsafe_offset=op + z] - ps[unsafe_offset=om + z]) * dx_s
            var idx = oc + z
            p11[unsafe_offset=idx] = g1 * g1
            p22[unsafe_offset=idx] = g2 * g2
            p12[unsafe_offset=idx] = g1 * g2

    parallelize(grad2d, n_trc)

    # Smooth structure tensor with two-sided recursive exponential filter (approximates Gaussian)
    var ec_z = make_exponential_coefs(sigma_z, n_z)
    var ec_x = make_exponential_coefs(sigma_x, n_trc)

    for _ in range(2):
        expsmooth_axis_inplace(g11, n_trc, n_z, 1, ec_z, ctx_addr)
        expsmooth_axis_inplace(g11, 1, n_trc, n_z, ec_x, ctx_addr)
        expsmooth_axis_inplace(g22, n_trc, n_z, 1, ec_z, ctx_addr)
        expsmooth_axis_inplace(g22, 1, n_trc, n_z, ec_x, ctx_addr)
        expsmooth_axis_inplace(g12, n_trc, n_z, 1, ec_z, ctx_addr)
        expsmooth_axis_inplace(g12, 1, n_trc, n_z, ec_x, ctx_addr)

    var op2 = F32Ptr(unsafe_from_address=out_p2_addr)
    var oel = F32Ptr(unsafe_from_address=out_el_addr)
    var pm = pmax if pmax > Float32(0.1) else Float32(5.0)

    def eig2d(ix: Int) {var p11, var p22, var p12, var op2, var oel, var n_z, var pm}:
        var base = ix * n_z
        for z in range(n_z):
            var idx = base + z
            var a = Float64(p11[unsafe_offset=idx])
            var b = Float64(p12[unsafe_offset=idx])
            var c = Float64(p22[unsafe_offset=idx])
            var diff = a - c
            var disc = sqrt(diff * diff + 4.0 * b * b)
            var eu = 0.5 * (a + c + disc)
            var ev = 0.5 * (a + c - disc)
            if ev < 0.0:
                ev = 0.0
            if eu < ev:
                eu = ev
            # Eigenvector (u1, u2) for largest eigenvalue eu
            var u1: Float64
            var u2: Float64
            if abs(b) > 1e-12:
                u1 = eu - c
                u2 = b
            elif a >= c:
                u1 = 1.0
                u2 = 0.0
            else:
                u1 = 0.0
                u2 = 1.0
            if u1 < 0.0:
                u1 = -u1
                u2 = -u2
            var norm = sqrt(u1 * u1 + u2 * u2)
            if norm > 1e-15:
                u1 /= norm
                u2 /= norm
            var slope: Float32
            if u1 <= 1e-5:
                slope = pm if u2 < 0.0 else -pm
            else:
                slope = _clamp_f32(Float32(-u2 / u1), -pm, pm)
            op2[unsafe_offset=idx] = slope
            oel[unsafe_offset=idx] = Float32((eu - ev) / eu) if eu > 1e-12 else Float32(0.0)

    parallelize(eig2d, n_trc)
    c_free_addr(g11)
    c_free_addr(g22)
    c_free_addr(g12)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


def mhe_curve_init_2d(
    n_trc: Int, n_z: Int, k_x: I32Ptr, k_z: F32Ptr, n_ctrl: Int, out_cv: F32Ptr
):
    """Initialize 2D horizon curve `cv[0..n_trc]` passing through all control points."""
    if n_trc <= 0 or n_ctrl <= 0:
        return
    var z_max = Float32(n_z - 1) if n_z > 1 else Float32(0.0)
    if n_ctrl == 1:
        var z0 = _clamp_f32(k_z[unsafe_offset=0], Float32(0.0), z_max)
        for i in range(n_trc):
            out_cv[unsafe_offset=i] = z0
        return

    # Sort control points by trace index x
    var sx = List[Int](length=n_ctrl, fill=0)
    var sz = List[Float32](length=n_ctrl, fill=Float32(0.0))
    for i in range(n_ctrl):
        sx[i] = Int(k_x[unsafe_offset=i])
        sz[i] = k_z[unsafe_offset=i]
    for i in range(1, n_ctrl):
        var kx_v = sx[i]
        var kz_v = sz[i]
        var j = i - 1
        while j >= 0 and sx[j] > kx_v:
            sx[j + 1] = sx[j]
            sz[j + 1] = sz[j]
            j -= 1
        sx[j + 1] = kx_v
        sz[j + 1] = kz_v

    for ix in range(n_trc):
        if ix <= sx[0]:
            out_cv[unsafe_offset=ix] = _clamp_f32(sz[0], Float32(0.0), z_max)
        elif ix >= sx[n_ctrl - 1]:
            out_cv[unsafe_offset=ix] = _clamp_f32(sz[n_ctrl - 1], Float32(0.0), z_max)
        else:
            var seg = 0
            while seg + 1 < n_ctrl and sx[seg + 1] < ix:
                seg += 1
            var span = sx[seg + 1] - sx[seg]
            var t = Float32(ix - sx[seg]) / Float32(span) if span > 0 else Float32(0.0)
            out_cv[unsafe_offset=ix] = _clamp_f32(
                sz[seg] * (Float32(1.0) - t) + sz[seg + 1] * t, Float32(0.0), z_max
            )


def mhe_dip_predict_2d(
    k_x: Int,
    k_z: Float32,
    p2_addr: Int,
    n_trc: Int,
    n_z: Int,
    out_cv: F32Ptr,
):
    """Exact match to `HorizonExtractor2.dipPredict1` (predictive horizon from local slopes)."""
    if n_trc <= 0 or n_z <= 0 or p2_addr == 0:
        return
    var sinc_h = sinc_table_create()
    if sinc_h == 0:
        return
    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=sinc_h)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc
    var pp2 = F32ConstPtr(unsafe_from_address=p2_addr)
    var z_max = Float32(n_z - 1)
    var cx = _clamp_int(k_x, 0, n_trc - 1)
    out_cv[unsafe_offset=cx] = _clamp_f32(k_z, Float32(0.0), z_max)
    var i = cx - 1
    while i >= 0:
        var prev_z = out_cv[unsafe_offset=i + 1]
        var sl = sinc_sample_1d(pp2, (i + 1) * n_z, n_z, prev_z, pt, nsinc, lsinc)
        out_cv[unsafe_offset=i] = _clamp_f32(prev_z - sl, Float32(0.0), z_max)
        i -= 1
    for j in range(cx + 1, n_trc):
        var prev_z = out_cv[unsafe_offset=j - 1]
        var sl = sinc_sample_1d(pp2, (j - 1) * n_z, n_z, prev_z, pt, nsinc, lsinc)
        out_cv[unsafe_offset=j] = _clamp_f32(prev_z + sl, Float32(0.0), z_max)
    sinc_table_destroy(sinc_h)


@fieldwise_init
struct TracePair2D(Copyable, ImplicitlyCopyable, Movable):
    var p_x: Int32
    var m_x: Int32
    var scale: Float32


def _apply_lhs_1d(w: F32ConstPtr, x: F32ConstPtr, y: F32Ptr, n: Int):
    for i in range(n):
        y[unsafe_offset=i] = Float32(0.0)
    for i in range(1, n):
        var wi = w[unsafe_offset=i]
        var xa = (x[unsafe_offset=i] - x[unsafe_offset=i - 1]) * wi * wi
        y[unsafe_offset=i - 1] -= xa
        y[unsafe_offset=i] += xa


def _apply_a1(
    w_curv: Float32,
    w: F32ConstPtr,
    pairs: Pointer[TracePair2D, ImmutAnyOrigin],
    n_pairs: Int,
    x: F32ConstPtr,
    y: F32Ptr,
    yt: F32Ptr,
    yy: F32Ptr,
    n: Int,
):
    _apply_lhs_1d(w, x, y, n)
    for k in range(n_pairs):
        var pr = pairs[unsafe_offset=k]
        var p1 = Int(pr.p_x)
        var m1 = Int(pr.m_x)
        var wi = Float32(0.5) * (w[unsafe_offset=p1] + w[unsafe_offset=m1])
        var ws = wi * wi
        ws = ws * ws  # Matches HorizonExtractor2.java line 515 (`ws = wi^4`)
        var dx = (x[unsafe_offset=p1] - x[unsafe_offset=m1]) * pr.scale * ws
        y[unsafe_offset=p1] += dx
        y[unsafe_offset=m1] -= dx
    if w_curv > Float32(0.0):
        _apply_lhs_1d(w, x, yt, n)
        _apply_lhs_1d(w, F32ConstPtr(unsafe_from_address=Int(yt)), yy, n)
        for i in range(n):
            y[unsafe_offset=i] += w_curv * yy[unsafe_offset=i]


def _apply_m1(
    ec: ExpCoefs,
    k_x: I32Ptr,
    n_ctrl: Int,
    x: F32ConstPtr,
    y: F32Ptr,
    n: Int,
):
    for i in range(n):
        y[unsafe_offset=i] = x[unsafe_offset=i]
    for c in range(n_ctrl):
        y[unsafe_offset=Int(k_x[unsafe_offset=c])] = Float32(0.0)
    if ec.active:
        _expsmooth_lanes[1, True](y, y, 0, n, 1, 1, ec)
    for c in range(n_ctrl):
        y[unsafe_offset=Int(k_x[unsafe_offset=c])] = Float32(0.0)


def mhe_extract_horizon_2d(
    seis_2d_addr: Int,
    opt_p2_addr: Int,
    opt_el_addr: Int,
    k_x_ptr: I32Ptr,
    k_z_ptr: F32Ptr,
    n_ctrl: Int,
    out_cv_addr: Int,
    n_trc: Int,
    n_z: Int,
    use_multigrid: Bool,
    max_shift_um: Int,
    corr_half_win_wd: Int,
    max_pair_dist_cm: Int,
    coarse_step: Int,
    corr_scale: Float32,
    el_power: Float32,
    sigma_smooth: Float32,
    curv_weight: Float32,
    ex_iters: Int,
    cg_iters: Int,
    cg_tol: Float32,
    ctx_addr: Int,
) -> Int32:
    """Full Wu & Fomel (2018) 2D Least-Squares Horizon Curve Extraction (`HorizonExtractor2`)."""
    if seis_2d_addr == 0 or out_cv_addr == 0 or n_trc < 4 or n_z < 4 or n_ctrl <= 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var n_tot = n_trc * n_z
    var owned_slopes = False
    var p2_addr = opt_p2_addr
    var el_addr: Int
    if p2_addr == 0 or opt_el_addr == 0:
        owned_slopes = True
        p2_addr = c_alloc_f32(n_tot)
        el_addr = c_alloc_f32(n_tot)
        if p2_addr == 0 or el_addr == 0:
            c_free_addr(p2_addr)
            c_free_addr(el_addr)
            return SEIS_ERR_RUNTIME
        var rc_s = compute_local_slopes_2d(
            seis_2d_addr, n_trc, n_z, Float32(8.0), Float32(2.0), Float32(5.0), p2_addr, el_addr, ctx_addr
        )
        if rc_s != SEIS_OK:
            c_free_addr(p2_addr)
            c_free_addr(el_addr)
            return rc_s
    else:
        el_addr = c_alloc_f32(n_tot)
        if el_addr == 0:
            return SEIS_ERR_RUNTIME
        c_copy_f32(el_addr, opt_el_addr, n_tot)

    var pow_p = Float64(el_power if el_power > Float32(0.1) else Float32(8.0))
    var pel = F32Ptr(unsafe_from_address=el_addr)
    for i in range(n_tot):
        var v = Float64(pel[unsafe_offset=i])
        if v <= 1e-4:
            pel[unsafe_offset=i] = Float32(0.0005)
        else:
            var vc = v if v < 1.0 else 1.0
            pel[unsafe_offset=i] = Float32(exp(pow_p * log(vc)))

    var sinc_h = sinc_table_create()
    if sinc_h == 0:
        if owned_slopes:
            c_free_addr(p2_addr)
        c_free_addr(el_addr)
        return SEIS_ERR_RUNTIME
    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=sinc_h)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc

    var cv = F32Ptr(unsafe_from_address=out_cv_addr)
    mhe_curve_init_2d(n_trc, n_z, k_x_ptr, k_z_ptr, n_ctrl, cv)

    var pi1 = List[Float32](length=n_trc, fill=Float32(0.0))
    var wi1 = List[Float32](length=n_trc, fill=Float32(0.0))
    var b_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var r_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var s_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var d_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var q_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var yt_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var yy_vec = List[Float32](length=n_trc, fill=Float32(0.0))
    var prev_cv = List[Float32](length=n_trc, fill=Float32(0.0))
    for i in range(n_trc):
        prev_cv[i] = cv[unsafe_offset=i]

    var pp2 = F32ConstPtr(unsafe_from_address=p2_addr)
    var pel_c = F32ConstPtr(unsafe_from_address=el_addr)
    var pseis = F32ConstPtr(unsafe_from_address=seis_2d_addr)

    var p_pi1 = F32Ptr(unsafe_from_address=Int(pi1.unsafe_ptr()))
    var p_wi1 = F32Ptr(unsafe_from_address=Int(wi1.unsafe_ptr()))
    var p_b = F32Ptr(unsafe_from_address=Int(b_vec.unsafe_ptr()))
    var p_r = F32Ptr(unsafe_from_address=Int(r_vec.unsafe_ptr()))
    var p_s = F32Ptr(unsafe_from_address=Int(s_vec.unsafe_ptr()))
    var p_d = F32Ptr(unsafe_from_address=Int(d_vec.unsafe_ptr()))
    var p_q = F32Ptr(unsafe_from_address=Int(q_vec.unsafe_ptr()))
    var p_yt = F32Ptr(unsafe_from_address=Int(yt_vec.unsafe_ptr()))
    var p_yy = F32Ptr(unsafe_from_address=Int(yy_vec.unsafe_ptr()))

    var ec_m1 = make_exponential_coefs(sigma_smooth if sigma_smooth >= Float32(1.0) else Float32(6.0), n_trc)
    var n_outer = ex_iters if ex_iters >= 1 else 20
    var n_cg = cg_iters if cg_iters >= 5 else 200
    var tol = Float64(cg_tol if cg_tol > Float32(1e-5) else Float32(0.01))
    var w_curv = curv_weight if curv_weight >= Float32(0.0) else Float32(0.001)
    var d2_step = coarse_step if coarse_step >= 2 else 5
    var cm = max_pair_dist_cm if max_pair_dist_cm >= 10 else 60
    var wd = _clamp_int(corr_half_win_wd if corr_half_win_wd >= 4 else 30, 4, max(4, n_z // 2 - 1))
    var um0 = _clamp_int(max_shift_um if max_shift_um >= 2 else 10, 2, max(2, n_z // 4))
    var du = Float32(um0 - 2) / Float32(n_outer)
    var dm = 10
    var dc = 10

    var min_kx = Int(k_x_ptr[unsafe_offset=0])
    var max_kx = min_kx
    for c in range(1, n_ctrl):
        var kv = Int(k_x_ptr[unsafe_offset=c])
        if kv < min_kx:
            min_kx = kv
        if kv > max_kx:
            max_kx = kv
    var kc = _round_int(Float32(max(max_kx, n_trc - min_kx)) / Float32(n_outer))
    if kc < 5:
        kc = 5

    var z_max = Float32(n_z - 1)
    var rc = SEIS_OK

    for iter in range(1, n_outer + 1):
        if is_cancelled(ctx_addr):
            rc = SEIS_ERR_CANCELLED
            break

        for ix in range(n_trc):
            var z = cv[unsafe_offset=ix]
            var off = ix * n_z
            var wi = sinc_sample_1d(pel_c, off, n_z, z, pt, nsinc, lsinc)
            p_wi1[unsafe_offset=ix] = wi if wi > Float32(0.0005) else Float32(0.0005)
            p_pi1[unsafe_offset=ix] = sinc_sample_1d(pp2, off, n_z, z, pt, nsinc, lsinc)

        var pairs = List[TracePair2D]()
        var shifts = List[Float32]()
        if use_multigrid and iter > 1:
            var dm_cur = min(dm, cm)
            var inv_2dm2 = -0.5 / (Float64(dm_cur) * Float64(dm_cur))
            var inv_2dc2 = -0.5 / (Float64(dc) * Float64(dc))
            var ks = List[Int]()
            var gx = 0
            while gx < n_trc:
                ks.append(gx)
                gx += d2_step
            var nks = len(ks)
            for i in range(nks):
                var px_i = ks[i]
                for j in range(i + 1, nks):
                    var mx_i = ks[j]
                    var b2 = abs(px_i - mx_i)
                    if b2 <= dm_cur and b2 > 0:
                        var wm = Float32(exp(Float64(b2 * b2) * inv_2dm2))
                        pairs.append(TracePair2D(Int32(px_i), Int32(mx_i), corr_scale * wm))
            for c in range(n_ctrl):
                var kx_i = _clamp_int(Int(k_x_ptr[unsafe_offset=c]), 0, n_trc - 1)
                var ix2 = 0
                while ix2 < n_trc:
                    if ix2 != kx_i:
                        var s2 = abs(ix2 - kx_i)
                        var wc = Float32(exp(Float64(s2 * s2) * inv_2dc2))
                        pairs.append(TracePair2D(Int32(kx_i), Int32(ix2), corr_scale * wc))
                    ix2 += d2_step

            var np = len(pairs)
            var ui_lim = _clamp_int(_round_int(Float32(um0) - du * Float32(iter)), 2, wd - 1)
            if np > 0:
                shifts = List[Float32](length=np, fill=Float32(0.0))
                var p_pairs = Pointer[TracePair2D, ImmutAnyOrigin](unsafe_from_address=Int(pairs.unsafe_ptr()))
                var p_shifts = F32Ptr(unsafe_from_address=Int(shifts.unsafe_ptr()))
                var nc = 2 * wd + 1

                def work2d(k: Int) {
                    var p_pairs, var pseis, var cv, var p_shifts, var pt, var nsinc, var lsinc, var n_z, var wd, var nc, var ui_lim, var ctx_addr
                }:
                    if (k & 31) == 0 and is_cancelled(ctx_addr):
                        return
                    var pr = p_pairs[unsafe_offset=k]
                    var p2 = Int(pr.p_x)
                    var m2 = Int(pr.m_x)
                    var cp = _round_int(cv[unsafe_offset=p2])
                    var cm_z = _round_int(cv[unsafe_offset=m2])
                    var fp = List[Float32](length=nc, fill=Float32(0.0))
                    var fm = List[Float32](length=nc, fill=Float32(0.0))
                    var ui = List[Float32](length=nc, fill=Float32(0.0))
                    var off_p = p2 * n_z
                    var off_m = m2 * n_z
                    var rng = UInt64(k * 2654435761 + p2 * 31 + m2 * 7 + 1)
                    for idx_w in range(nc):
                        var z1 = cp - wd + idx_w
                        if z1 < 0 or z1 >= n_z:
                            rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                            fp[idx_w] = pseis[unsafe_offset=off_p + Int((rng >> UInt64(33)) % UInt64(n_z))]
                        else:
                            fp[idx_w] = pseis[unsafe_offset=off_p + z1]
                        var z2 = cm_z - wd + idx_w
                        if z2 < 0 or z2 >= n_z:
                            rng = rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
                            fm[idx_w] = pseis[unsafe_offset=off_m + Int((rng >> UInt64(33)) % UInt64(n_z))]
                        else:
                            fm[idx_w] = pseis[unsafe_offset=off_m + z2]
                    dtw_find_shifts_1d(
                        F32ConstPtr(unsafe_from_address=Int(fp.unsafe_ptr())),
                        F32ConstPtr(unsafe_from_address=Int(fm.unsafe_ptr())),
                        nc,
                        ui_lim,
                        Float32(0.25),
                        0,
                        Float32(0.0),
                        F32Ptr(unsafe_from_address=Int(ui.unsafe_ptr())),
                    )
                    var eval_pos = cv[unsafe_offset=m2] - Float32(cm_z) + Float32(wd)
                    p_shifts[unsafe_offset=k] = (
                        sinc_sample_1d(
                            F32ConstPtr(unsafe_from_address=Int(ui.unsafe_ptr())),
                            0,
                            nc,
                            eval_pos,
                            pt,
                            nsinc,
                            lsinc,
                        )
                        + Float32(cm_z - cp)
                    )

                parallelize(work2d, np)
            dm += 20
            dc += kc

        # Build 1D RHS
        for i in range(n_trc):
            p_b[unsafe_offset=i] = Float32(0.0)
        for i in range(1, n_trc):
            var wi = p_wi1[unsafe_offset=i]
            var pi = wi * wi * p_pi1[unsafe_offset=i]
            p_b[unsafe_offset=i] += pi
            p_b[unsafe_offset=i - 1] -= pi
        var n_pairs = len(pairs)
        for k in range(n_pairs):
            var pr = pairs[k]
            var p1 = Int(pr.p_x)
            var m1 = Int(pr.m_x)
            var wi = Float32(0.5) * (p_wi1[unsafe_offset=p1] + p_wi1[unsafe_offset=m1])
            var ws = wi * wi
            ws = ws * ws
            var ui = -shifts[k] * pr.scale * ws
            p_b[unsafe_offset=p1] += ui
            p_b[unsafe_offset=m1] -= ui

        # 1D Preconditioned CG solve
        var pairs_c = Pointer[TracePair2D, ImmutAnyOrigin](
            unsafe_from_address=Int(pairs.unsafe_ptr()) if n_pairs > 0 else out_cv_addr
        )
        var w_c = F32ConstPtr(unsafe_from_address=Int(p_wi1))
        _apply_a1(w_curv, w_c, pairs_c, n_pairs, F32ConstPtr(unsafe_from_address=out_cv_addr), p_q, p_yt, p_yy, n_trc)
        for i in range(n_trc):
            p_r[unsafe_offset=i] = p_b[unsafe_offset=i] - p_q[unsafe_offset=i]
        _apply_m1(ec_m1, k_x_ptr, n_ctrl, F32ConstPtr(unsafe_from_address=Int(p_r)), p_s, n_trc)
        for i in range(n_trc):
            p_d[unsafe_offset=i] = p_s[unsafe_offset=i]

        var rsnorm = Float64(0.0)
        var bnorm_sq = Float64(0.0)
        var rnorm_sq = Float64(0.0)
        for i in range(n_trc):
            rsnorm += Float64(p_r[unsafe_offset=i]) * Float64(p_s[unsafe_offset=i])
            bnorm_sq += Float64(p_b[unsafe_offset=i]) * Float64(p_b[unsafe_offset=i])
            rnorm_sq += Float64(p_r[unsafe_offset=i]) * Float64(p_r[unsafe_offset=i])
        var rsnorm_tol = tol * tol * rsnorm
        var rnorm_tol = tol * sqrt(bnorm_sq)

        for it in range(n_cg):
            if rsnorm <= 1e-24 or rsnorm <= rsnorm_tol or sqrt(rnorm_sq) <= rnorm_tol:
                break
            _apply_a1(w_curv, w_c, pairs_c, n_pairs, F32ConstPtr(unsafe_from_address=Int(p_d)), p_q, p_yt, p_yy, n_trc)
            var dq = Float64(0.0)
            for i in range(n_trc):
                dq += Float64(p_d[unsafe_offset=i]) * Float64(p_q[unsafe_offset=i])
            if dq <= 1e-24:
                break
            var alpha = Float32(rsnorm / dq)
            for i in range(n_trc):
                cv[unsafe_offset=i] += alpha * p_d[unsafe_offset=i]
            if (it % 50) == 49:
                _apply_a1(w_curv, w_c, pairs_c, n_pairs, F32ConstPtr(unsafe_from_address=out_cv_addr), p_q, p_yt, p_yy, n_trc)
                for i in range(n_trc):
                    p_r[unsafe_offset=i] = p_b[unsafe_offset=i] - p_q[unsafe_offset=i]
            else:
                for i in range(n_trc):
                    p_r[unsafe_offset=i] -= alpha * p_q[unsafe_offset=i]
            _apply_m1(ec_m1, k_x_ptr, n_ctrl, F32ConstPtr(unsafe_from_address=Int(p_r)), p_s, n_trc)
            var rsnorm_old = rsnorm
            rsnorm = Float64(0.0)
            rnorm_sq = Float64(0.0)
            for i in range(n_trc):
                rsnorm += Float64(p_r[unsafe_offset=i]) * Float64(p_s[unsafe_offset=i])
                rnorm_sq += Float64(p_r[unsafe_offset=i]) * Float64(p_r[unsafe_offset=i])
            if rsnorm_old <= 1e-24:
                break
            var beta = Float32(rsnorm / rsnorm_old)
            for i in range(n_trc):
                p_d[unsafe_offset=i] = p_s[unsafe_offset=i] + beta * p_d[unsafe_offset=i]

        var ad_sum = Float64(0.0)
        for i in range(n_trc):
            var v = _clamp_f32(cv[unsafe_offset=i], Float32(0.0), z_max)
            cv[unsafe_offset=i] = v
            ad_sum += abs(Float64(v - prev_cv[i]))
            prev_cv[i] = v
        for c in range(n_ctrl):
            cv[unsafe_offset=_clamp_int(Int(k_x_ptr[unsafe_offset=c]), 0, n_trc - 1)] = _clamp_f32(
                k_z_ptr[unsafe_offset=c], Float32(0.0), z_max
            )
        if ad_sum / Float64(n_trc) < 0.01:
            break

    sinc_table_destroy(sinc_h)
    if owned_slopes:
        c_free_addr(p2_addr)
    c_free_addr(el_addr)
    return rc
