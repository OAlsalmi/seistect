# =============================================================================
# SeisTect Pure-Mojo 1.1+ Milestone 4 Geobody & Texture Kernels
# (`mojo/milestone4_geobody_kernels.mojo`)
#
# Zero Python dependency. High-performance 3D geobody & facies attribute kernels
# matching Rust CPU parity in `crates/seis-attrib/src/geobody_kernels.rs`:
#   1. `gas_chimney_3d` (`seis.attrib.gas_chimney`):
#      3D Gas Chimney / Fluid-Escape Pipe Likelihood combining dip-invariant
#      3D gradient structure tensor chaos, dip-tolerant 4-neighbor waveform
#      decorrelation, lateral ring amplitude dimming, and vertical column
#      aggregation (`±z_half`) minus horizontal ring background contrast.
#      Strictly 0.0 inside mute/dead zones (`local_rms < 0.02 * tile_rms`).
#   2. `local_chaos_texture_3d` (`seis.attrib.local_chaos_texture`):
#      3D Local Texture / GLCM-Proxy Chaos & Roughness over `±r_xy × ±r_z`
#      combining rotationally invariant 3D structure-tensor disorder with
#      dip-tolerant lateral Laplacian texture contrast in `[0.0, 1.0]`.
# =============================================================================

from max.algorithm import parallelize
from std.math import isnan, sqrt

from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    F64Ptr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    c_alloc_f32,
    c_alloc_f64,
    c_free_addr,
    is_cancelled,
)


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
def _clamp_f64(v: Float64, lo: Float64, hi: Float64) -> Float64:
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


def _compute_tile_rms(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
) -> Float64:
    """Deterministic parallel root-mean-square amplitude over all finite samples in tile."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0:
        return Float64(0.0)
    var row_sums_addr = c_alloc_f64(n_il)
    if row_sums_addr == 0:
        var psrc = F32ConstPtr(unsafe_from_address=src_addr)
        var tot = Float64(0.0)
        for il in range(n_il):
            var ib = il * src_sil
            for xl in range(n_xl):
                var xb = ib + xl * src_sxl
                for z in range(n_z):
                    var v = Float64(_finite_or_zero(psrc[unsafe_offset=xb + z]))
                    tot += v * v
        return sqrt(tot / Float64(n_vox))

    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var prows = F64Ptr(unsafe_from_address=row_sums_addr)

    def row_energy(il: Int) {var psrc, var prows, var src_sil, var src_sxl, var n_xl, var n_z}:
        var ib = il * src_sil
        var acc = Float64(0.0)
        for xl in range(n_xl):
            var xb = ib + xl * src_sxl
            for z in range(n_z):
                var v = Float64(_finite_or_zero(psrc[unsafe_offset=xb + z]))
                acc += v * v
        prows[unsafe_offset=il] = acc

    parallelize(row_energy, n_il)
    var total = Float64(0.0)
    for il in range(n_il):
        total += prows[unsafe_offset=il]
    c_free_addr(row_sums_addr)
    if total <= Float64(0.0):
        return Float64(0.0)
    return sqrt(total / Float64(n_vox))


def _zero_output_3d(
    out_addr: Int,
    out_sil: Int,
    out_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
):
    var pout = F32Ptr(unsafe_from_address=out_addr)

    def zero_il(il: Int) {var pout, var out_sil, var out_sxl, var n_xl, var n_z}:
        var ib = il * out_sil
        for xl in range(n_xl):
            var xb = ib + xl * out_sxl
            for z in range(n_z):
                pout[unsafe_offset=xb + z] = Float32(0.0)

    parallelize(zero_il, n_il)


def _box_smooth_3d_inplace(
    buf_addr: Int,
    tmp_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    r_xy: Int,
    r_z: Int,
):
    """Exact separable O(1)-sliding-sum 3D box filter on contiguous `[n_il, n_xl, n_z]`."""
    var pbuf = F32Ptr(unsafe_from_address=buf_addr)
    var ptmp = F32Ptr(unsafe_from_address=tmp_addr)
    var sil = n_xl * n_z

    # Pass 1: Z smoothing (buf -> tmp)
    if r_z <= 0 or n_z <= 1:
        def copy_z(t_idx: Int) {var pbuf, var ptmp, var n_z}:
            var base = t_idx * n_z
            for z in range(n_z):
                ptmp[unsafe_offset=base + z] = pbuf[unsafe_offset=base + z]

        parallelize(copy_z, n_il * n_xl)
    else:
        def smooth_z(t_idx: Int) {var pbuf, var ptmp, var n_z, var r_z}:
            var base = t_idx * n_z
            var init_hi = r_z if r_z < n_z - 1 else n_z - 1
            var acc = Float64(0.0)
            var cnt = 0
            for z in range(init_hi + 1):
                acc += Float64(pbuf[unsafe_offset=base + z])
                cnt += 1
            ptmp[unsafe_offset=base] = Float32(acc / Float64(cnt if cnt > 0 else 1))
            for z in range(1, n_z):
                if z + r_z < n_z:
                    acc += Float64(pbuf[unsafe_offset=base + z + r_z])
                    cnt += 1
                if z > r_z:
                    acc -= Float64(pbuf[unsafe_offset=base + z - r_z - 1])
                    cnt -= 1
                ptmp[unsafe_offset=base + z] = Float32(acc / Float64(cnt if cnt > 0 else 1))

        parallelize(smooth_z, n_il * n_xl)

    if r_xy <= 0 or (n_il <= 1 and n_xl <= 1):
        def copy_back(t_idx: Int) {var pbuf, var ptmp, var n_z}:
            var base = t_idx * n_z
            for z in range(n_z):
                pbuf[unsafe_offset=base + z] = ptmp[unsafe_offset=base + z]

        parallelize(copy_back, n_il * n_xl)
        return

    # Pass 2: XL smoothing (tmp -> buf)
    if n_xl <= 1:
        def copy_xl(t_idx: Int) {var pbuf, var ptmp, var n_z}:
            var base = t_idx * n_z
            for z in range(n_z):
                pbuf[unsafe_offset=base + z] = ptmp[unsafe_offset=base + z]

        parallelize(copy_xl, n_il * n_xl)
    else:
        var init_hi_xl = r_xy if r_xy < n_xl - 1 else n_xl - 1

        def smooth_xl(il: Int) {var pbuf, var ptmp, var n_xl, var n_z, var sil, var r_xy, var init_hi_xl}:
            var ib = il * sil
            var acc = List[Float64](length=n_z, fill=Float64(0.0))
            var cnt = 0
            for x in range(init_hi_xl + 1):
                var sb = ib + x * n_z
                for z in range(n_z):
                    acc[z] += Float64(ptmp[unsafe_offset=sb + z])
                cnt += 1
            var inv0 = Float64(1.0) / Float64(cnt if cnt > 0 else 1)
            for z in range(n_z):
                pbuf[unsafe_offset=ib + z] = Float32(acc[z] * inv0)
            for xl in range(1, n_xl):
                if xl + r_xy < n_xl:
                    var sa = ib + (xl + r_xy) * n_z
                    for z in range(n_z):
                        acc[z] += Float64(ptmp[unsafe_offset=sa + z])
                    cnt += 1
                if xl > r_xy:
                    var ss = ib + (xl - r_xy - 1) * n_z
                    for z in range(n_z):
                        acc[z] -= Float64(ptmp[unsafe_offset=ss + z])
                    cnt -= 1
                var inv = Float64(1.0) / Float64(cnt if cnt > 0 else 1)
                var db = ib + xl * n_z
                for z in range(n_z):
                    pbuf[unsafe_offset=db + z] = Float32(acc[z] * inv)

        parallelize(smooth_xl, n_il)

    # Pass 3: IL smoothing (buf -> tmp -> buf)
    if n_il <= 1:
        return

    var init_hi_il = r_xy if r_xy < n_il - 1 else n_il - 1

    def smooth_il(xl: Int) {var pbuf, var ptmp, var n_il, var n_z, var sil, var r_xy, var init_hi_il}:
        var acc = List[Float64](length=n_z, fill=Float64(0.0))
        var cnt = 0
        for i in range(init_hi_il + 1):
            var sb = i * sil + xl * n_z
            for z in range(n_z):
                acc[z] += Float64(pbuf[unsafe_offset=sb + z])
            cnt += 1
        var inv0 = Float64(1.0) / Float64(cnt if cnt > 0 else 1)
        var d0 = xl * n_z
        for z in range(n_z):
            ptmp[unsafe_offset=d0 + z] = Float32(acc[z] * inv0)
        for il in range(1, n_il):
            if il + r_xy < n_il:
                var sa = (il + r_xy) * sil + xl * n_z
                for z in range(n_z):
                    acc[z] += Float64(pbuf[unsafe_offset=sa + z])
                cnt += 1
            if il > r_xy:
                var ss = (il - r_xy - 1) * sil + xl * n_z
                for z in range(n_z):
                    acc[z] -= Float64(pbuf[unsafe_offset=ss + z])
                cnt -= 1
            var inv = Float64(1.0) / Float64(cnt if cnt > 0 else 1)
            var db = il * sil + xl * n_z
            for z in range(n_z):
                ptmp[unsafe_offset=db + z] = Float32(acc[z] * inv)

    parallelize(smooth_il, n_xl)

    def copy_final(t_idx: Int) {var pbuf, var ptmp, var n_z}:
        var base = t_idx * n_z
        for z in range(n_z):
            pbuf[unsafe_offset=base + z] = ptmp[unsafe_offset=base + z]

    parallelize(copy_final, n_il * n_xl)


# =============================================================================
# 1. 3D Gas Chimney / Fluid-Escape Pipe Likelihood (`gas_chimney_3d`)
# =============================================================================


def gas_chimney_3d(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    out_addr: Int,
    out_sil: Int,
    out_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    z_half: Int,
    ring_radius: Int,
    ctx_addr: Int,
) -> Int32:
    """3D Gas Chimney / Fluid-Escape Pipe Likelihood in `[0.0, 1.0]` (strictly 0 in mute)."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0 or out_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var zh = _clamp_int(z_half, 3, 20)
    var r_ring = _clamp_int(ring_radius, 2, 8)
    var d_diag = Int(Float32(r_ring) * Float32(0.70710678) + Float32(0.5))
    if d_diag < 1:
        d_diag = 1

    var tile_rms = _compute_tile_rms(src_addr, src_sil, src_sxl, n_il, n_xl, n_z)
    if tile_rms < 1e-10:
        _zero_output_3d(out_addr, out_sil, out_sxl, n_il, n_xl, n_z)
        return SEIS_OK

    var inv_rms = Float32(1.0 / tile_rms)
    var mute_thresh = Float32(0.02)
    var rms_eps = Float32(1e-6)

    var local_rms_addr = c_alloc_f32(n_vox)
    var disp_addr = c_alloc_f32(n_vox)
    var v_col_addr = c_alloc_f32(n_vox)
    if local_rms_addr == 0 or disp_addr == 0 or v_col_addr == 0:
        c_free_addr(local_rms_addr)
        c_free_addr(disp_addr)
        c_free_addr(v_col_addr)
        return SEIS_ERR_RUNTIME

    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var plrms = F32Ptr(unsafe_from_address=local_rms_addr)
    var pdisp = F32Ptr(unsafe_from_address=disp_addr)
    var pvcol = F32Ptr(unsafe_from_address=v_col_addr)
    var pout = F32Ptr(unsafe_from_address=out_addr)
    var sil = n_xl * n_z

    # Pass 1: per-inline local RMS, 3x3x7 dip-invariant GST chaos, & dip-tolerant 4-nb similarity
    def pass1_il(il: Int) {
        var psrc, var plrms, var pdisp,
        var src_sil, var src_sxl, var n_il, var n_xl, var n_z, var sil, var inv_rms, var ctx_addr
    }:
        if (il & 3) == 0 and is_cancelled(ctx_addr):
            return
        var row_sz = n_xl * n_z
        var gi3 = List[Float32](length=3 * row_sz, fill=Float32(0.0))
        var gx3 = List[Float32](length=3 * row_sz, fill=Float32(0.0))
        var gz3 = List[Float32](length=3 * row_sz, fill=Float32(0.0))

        var il_m = il - 1 if il > 0 else 0
        var il_p = il + 1 if il + 1 < n_il else n_il - 1

        # Compute central-difference gradients for the 3 inline rows [il_m, il, il_p]
        for slot in range(3):
            var ri = il_m if slot == 0 else (il if slot == 1 else il_p)
            var rim = ri - 1 if ri > 0 else 0
            var rip = ri + 1 if ri + 1 < n_il else n_il - 1
            var slot_off = slot * row_sz
            for xl in range(n_xl):
                var xm = xl - 1 if xl > 0 else 0
                var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
                var b_c = ri * src_sil + xl * src_sxl
                var b_im = rim * src_sil + xl * src_sxl
                var b_ip = rip * src_sil + xl * src_sxl
                var b_xm = ri * src_sil + xm * src_sxl
                var b_xp = ri * src_sil + xp * src_sxl
                var goff = slot_off + xl * n_z
                for z in range(n_z):
                    var zm = z - 1 if z > 0 else 0
                    var zp = z + 1 if z + 1 < n_z else n_z - 1
                    var v_im = _finite_or_zero(psrc[unsafe_offset=b_im + z]) * inv_rms
                    var v_ip = _finite_or_zero(psrc[unsafe_offset=b_ip + z]) * inv_rms
                    var v_xm = _finite_or_zero(psrc[unsafe_offset=b_xm + z]) * inv_rms
                    var v_xp = _finite_or_zero(psrc[unsafe_offset=b_xp + z]) * inv_rms
                    var v_zm = _finite_or_zero(psrc[unsafe_offset=b_c + zm]) * inv_rms
                    var v_zp = _finite_or_zero(psrc[unsafe_offset=b_c + zp]) * inv_rms
                    gi3[goff + z] = Float32(0.5) * (v_ip - v_im)
                    gx3[goff + z] = Float32(0.5) * (v_xp - v_xm)
                    gz3[goff + z] = Float32(0.5) * (v_zp - v_zm)

        var pref_e = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_ii = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_xx = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_zz = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_ix = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_iz = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_xz = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_ab = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var p_bb = List[Float64](length=n_z + 1, fill=Float64(0.0))
        var sim_sum = List[Float32](length=n_z, fill=Float32(0.0))
        var best_c = List[Float32](length=n_z, fill=Float32(0.0))
        var trc_a = List[Float32](length=n_z, fill=Float32(0.0))

        var out_il_base = il * sil
        for xl in range(n_xl):
            var xm = xl - 1 if xl > 0 else 0
            var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
            var src_c = il * src_sil + xl * src_sxl
            pref_e[0] = Float64(0.0)
            for z in range(n_z):
                var v = _finite_or_zero(psrc[unsafe_offset=src_c + z]) * inv_rms
                trc_a[z] = v
                pref_e[z + 1] = pref_e[z] + Float64(v) * Float64(v)
                sim_sum[z] = Float32(0.0)

            # 3x3 lateral sum of gradient outer products -> Z prefix sums
            p_ii[0] = Float64(0.0)
            p_xx[0] = Float64(0.0)
            p_zz[0] = Float64(0.0)
            p_ix[0] = Float64(0.0)
            p_iz[0] = Float64(0.0)
            p_xz[0] = Float64(0.0)
            for z in range(n_z):
                var sii = Float64(0.0)
                var sxx = Float64(0.0)
                var szz = Float64(0.0)
                var six = Float64(0.0)
                var siz = Float64(0.0)
                var sxz = Float64(0.0)
                for slot in range(3):
                    var sbase = slot * row_sz
                    for nx_idx in range(3):
                        var nx = xm if nx_idx == 0 else (xl if nx_idx == 1 else xp)
                        var k = sbase + nx * n_z + z
                        var gi = Float64(gi3[k])
                        var gx = Float64(gx3[k])
                        var gz = Float64(gz3[k])
                        sii += gi * gi
                        sxx += gx * gx
                        szz += gz * gz
                        six += gi * gx
                        siz += gi * gz
                        sxz += gx * gz
                p_ii[z + 1] = p_ii[z] + sii
                p_xx[z + 1] = p_xx[z] + sxx
                p_zz[z + 1] = p_zz[z] + szz
                p_ix[z + 1] = p_ix[z] + six
                p_iz[z + 1] = p_iz[z] + siz
                p_xz[z + 1] = p_xz[z] + sxz

            # Dip-tolerant 4-neighbor waveform correlation across lags {-1, 0, +1}
            var nb_cnt = 0
            for nb in range(4):
                var ni = il
                var nx = xl
                var valid = False
                if nb == 0 and il > 0:
                    ni = il - 1
                    valid = True
                elif nb == 1 and il + 1 < n_il:
                    ni = il + 1
                    valid = True
                elif nb == 2 and xl > 0:
                    nx = xl - 1
                    valid = True
                elif nb == 3 and xl + 1 < n_xl:
                    nx = xl + 1
                    valid = True
                if not valid:
                    continue
                nb_cnt += 1
                for z in range(n_z):
                    best_c[z] = Float32(0.0)
                var nb_off = ni * src_sil + nx * src_sxl
                for lag in range(-1, 2):
                    p_ab[0] = Float64(0.0)
                    p_bb[0] = Float64(0.0)
                    for z in range(n_z):
                        var zb = z + lag
                        if zb < 0:
                            zb = 0
                        elif zb >= n_z:
                            zb = n_z - 1
                        var a = Float64(trc_a[z])
                        var b = Float64(_finite_or_zero(psrc[unsafe_offset=nb_off + zb]) * inv_rms)
                        p_ab[z + 1] = p_ab[z] + a * b
                        p_bb[z + 1] = p_bb[z] + b * b
                    for z in range(n_z):
                        var lo = z - 3 if z > 3 else 0
                        var hi = z + 4 if z + 4 < n_z else n_z
                        var ea = pref_e[hi] - pref_e[lo]
                        var eb = p_bb[hi] - p_bb[lo]
                        var ab = p_ab[hi] - p_ab[lo]
                        var prod = ea * eb
                        var denom = sqrt(prod if prod > Float64(0.0) else Float64(0.0)) + Float64(1e-12)
                        var c = Float32(_clamp_f64(ab / denom, Float64(0.0), Float64(1.0)))
                        if c > best_c[z]:
                            best_c[z] = c
                for z in range(n_z):
                    sim_sum[z] += best_c[z]

            var dst_base = out_il_base + xl * n_z
            for z in range(n_z):
                var lo = z - 3 if z > 3 else 0
                var hi = z + 4 if z + 4 < n_z else n_z
                var wlen = Float64(hi - lo if hi > lo else 1)
                var msq = (pref_e[hi] - pref_e[lo]) / wlen
                plrms[unsafe_offset=dst_base + z] = Float32(
                    sqrt(msq if msq > Float64(0.0) else Float64(0.0))
                )

                var jii = p_ii[hi] - p_ii[lo]
                var jxx = p_xx[hi] - p_xx[lo]
                var jzz = p_zz[hi] - p_zz[lo]
                var jix = p_ix[hi] - p_ix[lo]
                var jiz = p_iz[hi] - p_iz[lo]
                var jxz = p_xz[hi] - p_xz[lo]
                var tr = jii + jxx + jzz
                var chaos = Float32(0.0)
                if tr > Float64(1e-18):
                    var frob2 = (
                        jii * jii
                        + jxx * jxx
                        + jzz * jzz
                        + Float64(2.0) * (jix * jix + jiz * jiz + jxz * jxz)
                    )
                    var aniso_sq = _clamp_f64(
                        (Float64(3.0) * frob2 / (tr * tr) - Float64(1.0)) * Float64(0.5),
                        Float64(0.0),
                        Float64(1.0),
                    )
                    chaos = Float32(Float64(1.0) - sqrt(aniso_sq))

                var sim = (
                    sim_sum[z] / Float32(nb_cnt)
                    if nb_cnt > 0
                    else Float32(1.0)
                )
                pdisp[unsafe_offset=dst_base + z] = _clamp_f32(
                    Float32(0.55) * chaos + Float32(0.45) * (Float32(1.0) - sim),
                    Float32(0.0),
                    Float32(1.0),
                )

    parallelize(pass1_il, n_il)
    if is_cancelled(ctx_addr):
        c_free_addr(local_rms_addr)
        c_free_addr(disp_addr)
        c_free_addr(v_col_addr)
        return SEIS_ERR_CANCELLED

    # Pass 2: lateral ring amplitude dimming + vertical column aggregation over ±z_half
    def pass2_trace(t_idx: Int) {
        var plrms, var pdisp, var pvcol,
        var n_il, var n_xl, var n_z, var sil, var zh, var r_ring, var d_diag,
        var mute_thresh, var rms_eps, var ctx_addr
    }:
        if (t_idx & 63) == 0 and is_cancelled(ctx_addr):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var c_base = il * sil + xl * n_z

        var tap_bases = List[Int](length=8, fill=0)
        var n_taps = 0
        for ti in range(8):
            var di = 0
            var dx = 0
            if ti == 0:
                di = -r_ring
            elif ti == 1:
                di = r_ring
            elif ti == 2:
                dx = -r_ring
            elif ti == 3:
                dx = r_ring
            elif ti == 4:
                di = -d_diag
                dx = -d_diag
            elif ti == 5:
                di = -d_diag
                dx = d_diag
            elif ti == 6:
                di = d_diag
                dx = -d_diag
            else:
                di = d_diag
                dx = d_diag
            var ni = _clamp_int(il + di, 0, n_il - 1)
            var nx = _clamp_int(xl + dx, 0, n_xl - 1)
            if ni != il or nx != xl:
                tap_bases[n_taps] = ni * sil + nx * n_z
                n_taps += 1

        var pref_raw = List[Float64](length=n_z + 1, fill=Float64(0.0))
        for z in range(n_z):
            var lrms = plrms[unsafe_offset=c_base + z]
            var raw_ind = Float32(0.0)
            if lrms >= mute_thresh:
                var ring_rms = lrms
                if n_taps > 0:
                    var rsum = Float32(0.0)
                    for k in range(n_taps):
                        rsum += plrms[unsafe_offset=tap_bases[k] + z]
                    ring_rms = rsum / Float32(n_taps)
                var ratio = _clamp_f32(
                    lrms / (ring_rms + rms_eps), Float32(0.0), Float32(1.5)
                )
                var dimming = _clamp_f32(Float32(1.0) - ratio, Float32(0.0), Float32(1.0))
                var disp = pdisp[unsafe_offset=c_base + z]
                raw_ind = _clamp_f32(
                    disp * (Float32(0.65) + Float32(0.45) * dimming),
                    Float32(0.0),
                    Float32(1.0),
                )
            pref_raw[z + 1] = pref_raw[z] + Float64(raw_ind)

        for z in range(n_z):
            var lo = z - zh if z > zh else 0
            var hi = z + zh + 1 if z + zh + 1 < n_z else n_z
            var cnt = Float64(hi - lo if hi > lo else 1)
            pvcol[unsafe_offset=c_base + z] = Float32((pref_raw[hi] - pref_raw[lo]) / cnt)

    parallelize(pass2_trace, n_il * n_xl)
    if is_cancelled(ctx_addr):
        c_free_addr(local_rms_addr)
        c_free_addr(disp_addr)
        c_free_addr(v_col_addr)
        return SEIS_ERR_CANCELLED

    # Pass 3: vertical column minus horizontal ring background contrast (strictly 0 in mute)
    def pass3_trace(t_idx: Int) {
        var plrms, var pvcol, var pout,
        var out_sil, var out_sxl, var n_il, var n_xl, var n_z, var sil,
        var r_ring, var d_diag, var mute_thresh, var ctx_addr
    }:
        if (t_idx & 63) == 0 and is_cancelled(ctx_addr):
            return
        var il = t_idx // n_xl
        var xl = t_idx % n_xl
        var c_base = il * sil + xl * n_z
        var dst_base = il * out_sil + xl * out_sxl

        var tap_bases = List[Int](length=8, fill=0)
        var n_taps = 0
        for ti in range(8):
            var di = 0
            var dx = 0
            if ti == 0:
                di = -r_ring
            elif ti == 1:
                di = r_ring
            elif ti == 2:
                dx = -r_ring
            elif ti == 3:
                dx = r_ring
            elif ti == 4:
                di = -d_diag
                dx = -d_diag
            elif ti == 5:
                di = -d_diag
                dx = d_diag
            elif ti == 6:
                di = d_diag
                dx = -d_diag
            else:
                di = d_diag
                dx = d_diag
            var ni = _clamp_int(il + di, 0, n_il - 1)
            var nx = _clamp_int(xl + dx, 0, n_xl - 1)
            if ni != il or nx != xl:
                tap_bases[n_taps] = ni * sil + nx * n_z
                n_taps += 1

        for z in range(n_z):
            if plrms[unsafe_offset=c_base + z] < mute_thresh:
                pout[unsafe_offset=dst_base + z] = Float32(0.0)
                continue
            var vc = pvcol[unsafe_offset=c_base + z]
            var h_bg = Float32(0.0)
            if n_taps > 0:
                var bsum = Float32(0.0)
                for k in range(n_taps):
                    bsum += pvcol[unsafe_offset=tap_bases[k] + z]
                h_bg = bsum / Float32(n_taps)
            var contrast = vc - Float32(0.85) * h_bg
            if contrast < Float32(0.0):
                contrast = Float32(0.0)
            pout[unsafe_offset=dst_base + z] = _clamp_f32(
                contrast * Float32(1.65), Float32(0.0), Float32(1.0)
            )

    parallelize(pass3_trace, n_il * n_xl)
    c_free_addr(local_rms_addr)
    c_free_addr(disp_addr)
    c_free_addr(v_col_addr)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK


# =============================================================================
# 2. 3D Local Texture / GLCM-Proxy Chaos & Variance (`local_chaos_texture_3d`)
# =============================================================================


def local_chaos_texture_3d(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    out_addr: Int,
    out_sil: Int,
    out_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    r_xy: Int,
    r_z: Int,
    ctx_addr: Int,
) -> Int32:
    """3D Local Texture / GLCM-Proxy Chaos & Variance in `[0.0, 1.0]` over `±r_xy × ±r_z`."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0 or out_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var rxy = _clamp_int(r_xy, 1, 6)
    var rz = _clamp_int(r_z, 1, 10)

    var tile_rms = _compute_tile_rms(src_addr, src_sil, src_sxl, n_il, n_xl, n_z)
    if tile_rms < 1e-10:
        _zero_output_3d(out_addr, out_sil, out_sxl, n_il, n_xl, n_z)
        return SEIS_OK

    var inv_rms = Float32(1.0 / tile_rms)
    var mute_thresh = Float32(0.005)

    var work_addr = c_alloc_f32(n_vox)
    var tmp_addr = c_alloc_f32(n_vox)
    var tr_addr = c_alloc_f32(n_vox)
    var frob2_addr = c_alloc_f32(n_vox)
    var rough_addr = c_alloc_f32(n_vox)
    if (
        work_addr == 0
        or tmp_addr == 0
        or tr_addr == 0
        or frob2_addr == 0
        or rough_addr == 0
    ):
        c_free_addr(work_addr)
        c_free_addr(tmp_addr)
        c_free_addr(tr_addr)
        c_free_addr(frob2_addr)
        c_free_addr(rough_addr)
        return SEIS_ERR_RUNTIME

    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var pwork = F32Ptr(unsafe_from_address=work_addr)
    var ptr = F32Ptr(unsafe_from_address=tr_addr)
    var pfrob = F32Ptr(unsafe_from_address=frob2_addr)
    var prough = F32Ptr(unsafe_from_address=rough_addr)
    var pout = F32Ptr(unsafe_from_address=out_addr)
    var sil = n_xl * n_z

    # Accumulate smoothed 6-component gradient structure tensor into `tr` and `frob2`
    for comp in range(6):
        if is_cancelled(ctx_addr):
            c_free_addr(work_addr)
            c_free_addr(tmp_addr)
            c_free_addr(tr_addr)
            c_free_addr(frob2_addr)
            c_free_addr(rough_addr)
            return SEIS_ERR_CANCELLED

        def fill_gst_comp(il: Int) {
            var psrc, var pwork, var src_sil, var src_sxl, var n_il, var n_xl, var n_z, var sil, var comp, var inv_rms
        }:
            var im = il - 1 if il > 0 else 0
            var ip = il + 1 if il + 1 < n_il else n_il - 1
            var ob = il * sil
            for xl in range(n_xl):
                var xm = xl - 1 if xl > 0 else 0
                var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
                var bc = il * src_sil + xl * src_sxl
                var bim = im * src_sil + xl * src_sxl
                var bip = ip * src_sil + xl * src_sxl
                var bxm = il * src_sil + xm * src_sxl
                var bxp = il * src_sil + xp * src_sxl
                var doff = ob + xl * n_z
                for z in range(n_z):
                    var zm = z - 1 if z > 0 else 0
                    var zp = z + 1 if z + 1 < n_z else n_z - 1
                    var gi = Float32(0.5) * inv_rms * (
                        _finite_or_zero(psrc[unsafe_offset=bip + z])
                        - _finite_or_zero(psrc[unsafe_offset=bim + z])
                    )
                    var gx = Float32(0.5) * inv_rms * (
                        _finite_or_zero(psrc[unsafe_offset=bxp + z])
                        - _finite_or_zero(psrc[unsafe_offset=bxm + z])
                    )
                    var gz = Float32(0.5) * inv_rms * (
                        _finite_or_zero(psrc[unsafe_offset=bc + zp])
                        - _finite_or_zero(psrc[unsafe_offset=bc + zm])
                    )
                    var prod: Float32
                    if comp == 0:
                        prod = gi * gi
                    elif comp == 1:
                        prod = gx * gx
                    elif comp == 2:
                        prod = gz * gz
                    elif comp == 3:
                        prod = gi * gx
                    elif comp == 4:
                        prod = gi * gz
                    else:
                        prod = gx * gz
                    pwork[unsafe_offset=doff + z] = prod

        parallelize(fill_gst_comp, n_il)
        _box_smooth_3d_inplace(work_addr, tmp_addr, n_il, n_xl, n_z, rxy, rz)

        var is_diag = comp < 3
        var frob_w = Float32(1.0) if is_diag else Float32(2.0)

        def accum_gst(k: Int) {var pwork, var ptr, var pfrob, var is_diag, var frob_w}:
            var w = pwork[unsafe_offset=k]
            if is_diag:
                ptr[unsafe_offset=k] += w
            pfrob[unsafe_offset=k] += frob_w * w * w

        parallelize(accum_gst, n_vox)

    if is_cancelled(ctx_addr):
        c_free_addr(work_addr)
        c_free_addr(tmp_addr)
        c_free_addr(tr_addr)
        c_free_addr(frob2_addr)
        c_free_addr(rough_addr)
        return SEIS_ERR_CANCELLED

    # Lateral Laplacian roughness squared -> smoothed into `rough_addr`
    def fill_lap2(il: Int) {
        var psrc, var pwork, var src_sil, var src_sxl, var n_il, var n_xl, var n_z, var sil, var inv_rms
    }:
        var im = il - 1 if il > 0 else 0
        var ip = il + 1 if il + 1 < n_il else n_il - 1
        var ob = il * sil
        for xl in range(n_xl):
            var xm = xl - 1 if xl > 0 else 0
            var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
            var bc = il * src_sil + xl * src_sxl
            var bim = im * src_sil + xl * src_sxl
            var bip = ip * src_sil + xl * src_sxl
            var bxm = il * src_sil + xm * src_sxl
            var bxp = il * src_sil + xp * src_sxl
            var doff = ob + xl * n_z
            for z in range(n_z):
                var vc = _finite_or_zero(psrc[unsafe_offset=bc + z]) * inv_rms
                var avg = Float32(0.25) * inv_rms * (
                    _finite_or_zero(psrc[unsafe_offset=bim + z])
                    + _finite_or_zero(psrc[unsafe_offset=bip + z])
                    + _finite_or_zero(psrc[unsafe_offset=bxm + z])
                    + _finite_or_zero(psrc[unsafe_offset=bxp + z])
                )
                var lap = avg - vc
                pwork[unsafe_offset=doff + z] = lap * lap

    parallelize(fill_lap2, n_il)
    _box_smooth_3d_inplace(work_addr, tmp_addr, n_il, n_xl, n_z, rxy, rz)

    def copy_rough(k: Int) {var pwork, var prough}:
        prough[unsafe_offset=k] = pwork[unsafe_offset=k]

    parallelize(copy_rough, n_vox)

    # Local amplitude energy squared v^2 -> smoothed in `work_addr`
    def fill_v2(il: Int) {
        var psrc, var pwork, var src_sil, var src_sxl, var n_xl, var n_z, var sil, var inv_rms
    }:
        var ob = il * sil
        for xl in range(n_xl):
            var bc = il * src_sil + xl * src_sxl
            var doff = ob + xl * n_z
            for z in range(n_z):
                var vc = _finite_or_zero(psrc[unsafe_offset=bc + z]) * inv_rms
                pwork[unsafe_offset=doff + z] = vc * vc

    parallelize(fill_v2, n_il)
    _box_smooth_3d_inplace(work_addr, tmp_addr, n_il, n_xl, n_z, rxy, rz)

    # Combine GST chaos + normalized lateral Laplacian roughness into output [0.0, 1.0]
    def combine_out(il: Int) {
        var pwork, var ptr, var pfrob, var prough, var pout,
        var out_sil, var out_sxl, var n_xl, var n_z, var sil, var mute_thresh
    }:
        var ob = il * sil
        var dst_il = il * out_sil
        for xl in range(n_xl):
            var ib = ob + xl * n_z
            var dst_b = dst_il + xl * out_sxl
            for z in range(n_z):
                var k = ib + z
                var e2 = pwork[unsafe_offset=k]
                if e2 < Float32(0.0):
                    e2 = Float32(0.0)
                var lrms = sqrt(e2)
                if lrms < mute_thresh:
                    pout[unsafe_offset=dst_b + z] = Float32(0.0)
                    continue
                var tr = Float64(ptr[unsafe_offset=k])
                var frob2 = Float64(pfrob[unsafe_offset=k])
                var gst_chaos = Float32(0.0)
                if tr > Float64(1e-18):
                    var aniso_sq = _clamp_f64(
                        (Float64(3.0) * frob2 / (tr * tr) - Float64(1.0)) * Float64(0.5),
                        Float64(0.0),
                        Float64(1.0),
                    )
                    gst_chaos = Float32(Float64(1.0) - sqrt(aniso_sq))
                var lap2 = prough[unsafe_offset=k]
                if lap2 < Float32(0.0):
                    lap2 = Float32(0.0)
                var roughness = _clamp_f32(
                    sqrt(lap2 / (e2 + Float32(1e-12))), Float32(0.0), Float32(1.0)
                )
                pout[unsafe_offset=dst_b + z] = _clamp_f32(
                    Float32(0.65) * gst_chaos + Float32(0.35) * roughness,
                    Float32(0.0),
                    Float32(1.0),
                )

    parallelize(combine_out, n_il)
    c_free_addr(work_addr)
    c_free_addr(tmp_addr)
    c_free_addr(tr_addr)
    c_free_addr(frob2_addr)
    c_free_addr(rough_addr)
    return SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK
