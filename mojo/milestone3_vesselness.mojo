# =============================================================================
# SeisTect Pure-Mojo 1.1+ Milestone 3 Frangi Vesselness (`mojo/milestone3_vesselness.mojo`)
#
# Zero Python dependency. Implements 2D Multi-Scale Frangi Hessian Vesselness
# (Frangi et al. 1998) per stratal Z-slice for flattened-domain channel &
# incised-valley geomorphology:
#   - Smooths each 2D slice at multiple physical channel-width scales σ_k
#   - Computes scale-normalized 2×2 Hessian H_σ = σ² [I_ii, I_ix; I_ix, I_xx]
#   - Extracts exact eigenvalues |λ₁| <= |λ₂|
#   - Evaluates V_σ = exp(-R_B² / 2β²) · (1 - exp(-S² / 2c²)) for dark/bright ridges
#   - Takes multi-scale max V = max_σ V_σ ∈ [0, 1]
#
# Suppresses flat regional sheet reflectors (S = 0 -> V = 0) and circular bright
# domes/blobs (R_B ≈ 1 -> V suppressed ~7×) while sharply illuminating meandering
# channels, oxbows, and tributaries at ANY orientation!
# =============================================================================

from max.algorithm import parallelize
from std.math import atan2, exp, isnan, sqrt

from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_OK,
    is_cancelled,
)


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _finite_or_zero(v: Float32) -> Float32:
    if isnan(v) or v > Float32(1e30) or v < Float32(-1e30):
        return Float32(0.0)
    return v


def _gauss_blur_2d_slice(
    src: List[Float32],
    mut dst: List[Float32],
    mut tmp: List[Float32],
    n_il: Int,
    n_xl: Int,
    sigma: Float32,
):
    """Separable 2D Gaussian blur on a contiguous `[n_il, n_xl]` slice with clamped borders."""
    var rad = Int(sigma * Float32(2.5) + Float32(0.5))
    if rad < 1:
        rad = 1
    elif rad > 12:
        rad = 12
    var klen = 2 * rad + 1
    var kern = List[Float32](length=klen, fill=Float32(0.0))
    var inv_2s2 = Float32(-0.5) / (sigma * sigma)
    var ksum = Float32(0.0)
    for k in range(-rad, rad + 1):
        var w = exp(Float32(k * k) * inv_2s2)
        kern[k + rad] = w
        ksum += w
    var inv_sum = Float32(1.0) / ksum if ksum > Float32(1e-12) else Float32(1.0)
    for k in range(klen):
        kern[k] *= inv_sum

    # Pass 1: along crossline (xl)
    for il in range(n_il):
        var row = il * n_xl
        for xl in range(n_xl):
            var acc = Float32(0.0)
            for k in range(-rad, rad + 1):
                var qx = xl + k
                if qx < 0:
                    qx = 0
                elif qx >= n_xl:
                    qx = n_xl - 1
                acc += src[row + qx] * kern[k + rad]
            tmp[row + xl] = acc

    # Pass 2: along inline (il)
    for il in range(n_il):
        var row = il * n_xl
        for xl in range(n_xl):
            var acc = Float32(0.0)
            for k in range(-rad, rad + 1):
                var qi = il + k
                if qi < 0:
                    qi = 0
                elif qi >= n_il:
                    qi = n_il - 1
                acc += tmp[qi * n_xl + xl] * kern[k + rad]
            dst[row + xl] = acc


def frangi_vesselness_3d(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    out_v_addr: Int,
    v_sil: Int,
    v_sxl: Int,
    out_az_addr: Int,
    az_sil: Int,
    az_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    sigma_min: Float32,
    sigma_max: Float32,
    num_scales: Int,
    beta: Float32,
    detect_bright: Bool,
    ctx_addr: Int,
) -> Int32:
    """2D Multi-Scale Frangi Hessian Vesselness evaluated in parallel across Z-slices."""
    if n_il < 3 or n_xl < 3 or n_z <= 0 or src_addr == 0 or out_v_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var s_lo = _clamp_f32(sigma_min, Float32(0.6), Float32(6.0))
    var s_hi = _clamp_f32(sigma_max, s_lo, Float32(10.0))
    var n_sc = num_scales
    if n_sc < 1:
        n_sc = 1
    elif n_sc > 6:
        n_sc = 6
    var b_val = _clamp_f32(beta, Float32(0.15), Float32(2.0))
    var inv_2b2 = Float32(-0.5) / (b_val * b_val)

    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var pv = F32Ptr(unsafe_from_address=out_v_addr)
    var paz = F32Ptr(unsafe_from_address=out_az_addr)
    var has_az = out_az_addr != 0

    def process_z_slice(z: Int) {
        var psrc, var pv, var paz, var has_az,
        var src_sil, var src_sxl, var v_sil, var v_sxl, var az_sil, var az_sxl,
        var n_il, var n_xl, var s_lo, var s_hi, var n_sc, var inv_2b2, var detect_bright, var ctx_addr
    }:
        if (z & 7) == 0 and is_cancelled(ctx_addr):
            return
        var n_xy = n_il * n_xl
        var raw_sl = List[Float32](length=n_xy, fill=Float32(0.0))
        var blur_sl = List[Float32](length=n_xy, fill=Float32(0.0))
        var tmp_sl = List[Float32](length=n_xy, fill=Float32(0.0))
        var best_v = List[Float32](length=n_xy, fill=Float32(0.0))
        var best_az = List[Float32](length=n_xy, fill=Float32(0.0))
        var h_ii = List[Float32](length=n_xy, fill=Float32(0.0))
        var h_xx = List[Float32](length=n_xy, fill=Float32(0.0))
        var h_ix = List[Float32](length=n_xy, fill=Float32(0.0))

        # Copy 2D slice and check non-zero variance (flat constant slice -> 0 vesselness!)
        var mean_s = Float64(0.0)
        var mean_abs = Float64(0.0)
        for il in range(n_il):
            var row = il * n_xl
            var sbase = il * src_sil
            for xl in range(n_xl):
                var v = _finite_or_zero(psrc[unsafe_offset=sbase + xl * src_sxl + z])
                raw_sl[row + xl] = v
                mean_s += Float64(v)
                mean_abs += Float64(abs(v))
        mean_s /= Float64(n_xy)
        mean_abs /= Float64(n_xy)
        var c_floor = Float32(0.10 * mean_abs)
        if c_floor < Float32(1e-4):
            c_floor = Float32(1e-4)
        var var_s = Float64(0.0)
        for k in range(n_xy):
            var d = Float64(raw_sl[k]) - mean_s
            var_s += d * d
        if var_s < 1e-10 * Float64(n_xy):
            for il in range(n_il):
                for xl in range(n_xl):
                    pv[unsafe_offset=il * v_sil + xl * v_sxl + z] = Float32(0.0)
                    if has_az:
                        paz[unsafe_offset=il * az_sil + xl * az_sxl + z] = Float32(0.0)
            return

        # Multi-scale Frangi loop
        for sc in range(n_sc):
            var frac = Float32(sc) / Float32(n_sc - 1) if n_sc > 1 else Float32(0.0)
            var sigma = s_lo + frac * (s_hi - s_lo)
            _gauss_blur_2d_slice(raw_sl, blur_sl, tmp_sl, n_il, n_xl, sigma)

            var s2 = sigma * sigma
            var s_max = Float32(0.0)
            for il in range(n_il):
                var im = il - 1 if il > 0 else 0
                var ip = il + 1 if il + 1 < n_il else n_il - 1
                var row = il * n_xl
                var rm = im * n_xl
                var rp = ip * n_xl
                for xl in range(n_xl):
                    var xm = xl - 1 if xl > 0 else 0
                    var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
                    var vc = blur_sl[row + xl]
                    var dii = s2 * (blur_sl[rp + xl] - Float32(2.0) * vc + blur_sl[rm + xl])
                    var dxx = s2 * (blur_sl[row + xp] - Float32(2.0) * vc + blur_sl[row + xm])
                    var dix = s2 * Float32(0.25) * (
                        blur_sl[rp + xp] - blur_sl[rp + xm] - blur_sl[rm + xp] + blur_sl[rm + xm]
                    )
                    var idx = row + xl
                    h_ii[idx] = dii
                    h_xx[idx] = dxx
                    h_ix[idx] = dix
                    var frob = sqrt(dii * dii + dxx * dxx + Float32(2.0) * dix * dix)
                    if frob > s_max:
                        s_max = frob

            var c_scale = Float32(0.32) * s_max
            if c_scale < c_floor:
                c_scale = c_floor
            var inv_2c2 = Float32(-0.5) / (c_scale * c_scale)

            for idx in range(n_xy):
                var a = h_ii[idx]
                var b = h_xx[idx]
                var d = h_ix[idx]
                var tr = a + b
                var disc = sqrt((a - b) * (a - b) + Float32(4.0) * d * d)
                var ea = Float32(0.5) * (tr + disc)
                var eb = Float32(0.5) * (tr - disc)
                var lam1: Float32
                var lam2: Float32
                if abs(ea) <= abs(eb):
                    lam1 = ea
                    lam2 = eb
                else:
                    lam1 = eb
                    lam2 = ea

                # Bright ridge requires lam2 < 0; dark valley requires lam2 > 0
                if detect_bright and lam2 >= Float32(-1e-7):
                    continue
                if (not detect_bright) and lam2 <= Float32(1e-7):
                    continue

                var rb = abs(lam1) / (abs(lam2) + Float32(1e-9))
                var s_sq = lam1 * lam1 + lam2 * lam2
                var v_resp = exp(rb * rb * inv_2b2) * (Float32(1.0) - exp(s_sq * inv_2c2))
                if v_resp > best_v[idx]:
                    best_v[idx] = v_resp
                    # Channel tangent orientation = eigenvector of lam1 (degrees in [0, 180))
                    if has_az:
                        var vx = lam1 - b
                        var vy = d
                        if abs(vx) + abs(vy) < Float32(1e-9):
                            vx = Float32(1.0) if abs(a - lam1) <= abs(b - lam1) else Float32(0.0)
                            vy = Float32(1.0) - vx
                        var ang = Float32(57.29577951308232) * Float32(
                            atan2(Float64(vy), Float64(vx))
                        )
                        if ang < Float32(0.0):
                            ang += Float32(180.0)
                        if ang >= Float32(180.0):
                            ang -= Float32(180.0)
                        best_az[idx] = ang

        for il in range(n_il):
            var row = il * n_xl
            for xl in range(n_xl):
                var idx = row + xl
                pv[unsafe_offset=il * v_sil + xl * v_sxl + z] = _clamp_f32(
                    best_v[idx], Float32(0.0), Float32(1.0)
                )
                if has_az:
                    paz[unsafe_offset=il * az_sil + xl * az_sxl + z] = best_az[idx]

    parallelize(process_z_slice, n_z)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK
