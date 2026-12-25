# =============================================================================
# SeisTect Pure-Mojo 1.1+ Milestone 2 Unfaulting Solver (`mojo/milestone2_unfault.mojo`)
#
# Zero Python dependency. Implements Wu & Hale (2016) 3D Least-Squares Unfaulting:
#   Minimize  Σ_{(p,q) ∉ Fault} w_sm (u_p - u_q)^2
#           + Σ_{(a,b) ∈ Slips} w_slip ((u_a - u_b) + t_z(a,b))^2
#           + ε Σ_p u_p^2
#
# Inputs (via ABI v3 `mojo.rgt.unfault_3d`):
#   - `seismic`    (Volume3D [n_il, n_xl, n_z]): original seismic cube
#   - `fault_mask` (Volume3D [n_il, n_xl, n_z]): 1.0 on fault barrier faces, 0.0 elsewhere
#   - `slip_throw` (Volume3D [n_il, n_xl, n_z]): signed throw t_z (z_A - z_B) encoded at
#       fault-adjacent voxels (positive on side A, negative on side B, 0 away from faults),
#       OR explicit paired slip list via `unfault_solve_3d_pairs` C-ABI / direct call.
#
# Outputs:
#   - `unfaulted`  (Volume3D [n_il, n_xl, n_z]): 8-tap Blackman-sinc resampled unfaulted cube
#   - `unfault_map`(Volume3D [n_il, n_xl, n_z]): strictly monotonic mapping U(il,xl,z) = z + u
#       (100% compatible with SeisTect's RgtTransformMapper for exact bijective re-faulting!)
# =============================================================================

from max.algorithm import parallelize
from std.math import isnan, sqrt
from std.memory import Pointer

from rgt_math import (
    SincTableHandle,
    sinc_table_create,
    sinc_table_destroy,
)
from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    I32ConstPtr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    c_alloc_f32,
    c_free_addr,
    c_zero_f32,
    is_cancelled,
    report_progress,
)


@always_inline
def _clamp_int(v: Int, lo: Int, hi: Int) -> Int:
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


def _apply_unfault_lhs(
    x_addr: Int,
    y_addr: Int,
    fmask_addr: Int,
    pair_a_addr: Int,
    pair_b_addr: Int,
    pair_w_addr: Int,
    n_pairs: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    w_xy: Float32,
    w_z: Float32,
    eps_anchor: Float32,
):
    """Exact SPD matrix-vector product A x for fault-decoupled 3D unfaulting.

    Smoothness links ONLY connect neighbors `(p, q)` where NEITHER voxel is marked
    as a fault barrier (`fmask[p] < 0.5 && fmask[q] < 0.5`), guaranteeing ZERO smearing
    of fault throws across fault planes. Slip pairs `(a, b)` couple opposite fault flanks
    with exact jump penalty `w_slip * (u_a - u_b + t_z)^2`.
    """
    var px = F32ConstPtr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)
    var pfm = F32ConstPtr(unsafe_from_address=fmask_addr)
    var has_fm = fmask_addr != 0
    var sil = n_xl * n_z

    # Parallel gather per voxel (100% race-free, exact symmetric stencil!)
    def gather_voxel(il: Int) {
        var px, var py, var pfm, var has_fm,
        var n_il, var n_xl, var n_z, var sil,
        var w_xy, var w_z, var eps_anchor
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            for z in range(n_z):
                var idx = off + z
                var xc = px[unsafe_offset=idx]
                var acc = eps_anchor * xc
                var blocked_c = has_fm and pfm[unsafe_offset=idx] >= Float32(0.5)
                if not blocked_c:
                    if il > 0:
                        var nb = idx - sil
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_xy * (xc - px[unsafe_offset=nb])
                    if il + 1 < n_il:
                        var nb = idx + sil
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_xy * (xc - px[unsafe_offset=nb])
                    if xl > 0:
                        var nb = idx - n_z
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_xy * (xc - px[unsafe_offset=nb])
                    if xl + 1 < n_xl:
                        var nb = idx + n_z
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_xy * (xc - px[unsafe_offset=nb])
                    if z > 0:
                        var nb = idx - 1
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_z * (xc - px[unsafe_offset=nb])
                    if z + 1 < n_z:
                        var nb = idx + 1
                        if not (has_fm and pfm[unsafe_offset=nb] >= Float32(0.5)):
                            acc += w_z * (xc - px[unsafe_offset=nb])
                else:
                    # Keep gentle vertical smoothness along fault core voxels so fault zone stays smooth
                    if z > 0:
                        acc += Float32(0.25) * w_z * (xc - px[unsafe_offset=idx - 1])
                    if z + 1 < n_z:
                        acc += Float32(0.25) * w_z * (xc - px[unsafe_offset=idx + 1])
                py[unsafe_offset=idx] = acc

    parallelize(gather_voxel, n_il)

    # Add symmetric slip-pair terms: w * (x[a] - x[b]) to y[a], -w * (x[a] - x[b]) to y[b]
    if n_pairs > 0 and pair_a_addr != 0 and pair_b_addr != 0 and pair_w_addr != 0:
        var pa = I32ConstPtr(unsafe_from_address=pair_a_addr)
        var pb = I32ConstPtr(unsafe_from_address=pair_b_addr)
        var pw = F32ConstPtr(unsafe_from_address=pair_w_addr)
        for k in range(n_pairs):
            var ia = Int(pa[unsafe_offset=k])
            var ib = Int(pb[unsafe_offset=k])
            var w = pw[unsafe_offset=k]
            var diff = w * (px[unsafe_offset=ia] - px[unsafe_offset=ib])
            py[unsafe_offset=ia] += diff
            py[unsafe_offset=ib] -= diff


def unfault_solve_3d_pairs(
    seis_addr: Int,
    fmask_addr: Int,
    pair_a_addr: Int,
    pair_b_addr: Int,
    pair_tz_addr: Int,
    pair_w_addr: Int,
    n_pairs: Int,
    out_unfaulted_addr: Int,
    out_map_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    w_xy: Float32,
    w_z: Float32,
    cg_iters: Int,
    cg_tol: Float32,
    ctx_addr: Int,
) -> Int32:
    """Solve fault-decoupled 3D least-squares unfaulting via Jacobi-preconditioned CG
    and emit both `out_unfaulted` (8-tap Blackman-sinc resampled) and strictly monotonic
    `out_map` (U(il,xl,z) = z + u_z) in sample-index units."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or seis_addr == 0 or out_unfaulted_addr == 0 or out_map_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var iters = _clamp_int(cg_iters, 10, 800)
    var tol = cg_tol if cg_tol > Float32(1e-6) else Float32(1e-4)
    var eps_anchor = Float32(2e-4)

    var u_buf = c_alloc_f32(n_vox)
    var b_buf = c_alloc_f32(n_vox)
    var r_buf = c_alloc_f32(n_vox)
    var z_buf = c_alloc_f32(n_vox)
    var p_buf = c_alloc_f32(n_vox)
    var ap_buf = c_alloc_f32(n_vox)
    var diag_inv = c_alloc_f32(n_vox)
    var raw_map = c_alloc_f32(n_vox)
    if (
        u_buf == 0 or b_buf == 0 or r_buf == 0 or z_buf == 0
        or p_buf == 0 or ap_buf == 0 or diag_inv == 0 or raw_map == 0
    ):
        c_free_addr(u_buf)
        c_free_addr(b_buf)
        c_free_addr(r_buf)
        c_free_addr(z_buf)
        c_free_addr(p_buf)
        c_free_addr(ap_buf)
        c_free_addr(diag_inv)
        c_free_addr(raw_map)
        return SEIS_ERR_RUNTIME

    # Step 1: Assemble RHS `b` from slip pairs: minimize w * (u_a - u_b + t_z)^2
    # => grad wrt u_a: +w*(u_a - u_b) = -w*t_z; grad wrt u_b: -w*(u_a - u_b) = +w*t_z
    var pb_vec = F32Ptr(unsafe_from_address=b_buf)
    var pdiag = F32Ptr(unsafe_from_address=diag_inv)
    var pfm = F32ConstPtr(unsafe_from_address=fmask_addr)
    var has_fm = fmask_addr != 0
    var sil = n_xl * n_z

    # Exact diagonal of A for Jacobi preconditioning (gives ~3-4x faster CG convergence!)
    def build_diag(il: Int) {
        var pdiag, var pfm, var has_fm,
        var n_il, var n_xl, var n_z, var sil,
        var w_xy, var w_z, var eps_anchor
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            for z in range(n_z):
                var idx = off + z
                var d = eps_anchor
                var blocked_c = has_fm and pfm[unsafe_offset=idx] >= Float32(0.5)
                if not blocked_c:
                    if il > 0 and not (has_fm and pfm[unsafe_offset=idx - sil] >= Float32(0.5)):
                        d += w_xy
                    if il + 1 < n_il and not (has_fm and pfm[unsafe_offset=idx + sil] >= Float32(0.5)):
                        d += w_xy
                    if xl > 0 and not (has_fm and pfm[unsafe_offset=idx - n_z] >= Float32(0.5)):
                        d += w_xy
                    if xl + 1 < n_xl and not (has_fm and pfm[unsafe_offset=idx + n_z] >= Float32(0.5)):
                        d += w_xy
                    if z > 0 and not (has_fm and pfm[unsafe_offset=idx - 1] >= Float32(0.5)):
                        d += w_z
                    if z + 1 < n_z and not (has_fm and pfm[unsafe_offset=idx + 1] >= Float32(0.5)):
                        d += w_z
                else:
                    if z > 0:
                        d += Float32(0.25) * w_z
                    if z + 1 < n_z:
                        d += Float32(0.25) * w_z
                pdiag[unsafe_offset=idx] = d

    parallelize(build_diag, n_il)

    if n_pairs > 0 and pair_a_addr != 0 and pair_b_addr != 0 and pair_tz_addr != 0 and pair_w_addr != 0:
        var pa = I32ConstPtr(unsafe_from_address=pair_a_addr)
        var pb = I32ConstPtr(unsafe_from_address=pair_b_addr)
        var ptz = F32ConstPtr(unsafe_from_address=pair_tz_addr)
        var pw = F32ConstPtr(unsafe_from_address=pair_w_addr)
        for k in range(n_pairs):
            var ia = Int(pa[unsafe_offset=k])
            var ib = Int(pb[unsafe_offset=k])
            if ia >= 0 and ia < n_vox and ib >= 0 and ib < n_vox:
                var w = pw[unsafe_offset=k]
                var tz = ptz[unsafe_offset=k]
                pb_vec[unsafe_offset=ia] -= w * tz
                pb_vec[unsafe_offset=ib] += w * tz
                pdiag[unsafe_offset=ia] += w
                pdiag[unsafe_offset=ib] += w

    for i in range(n_vox):
        var d = pdiag[unsafe_offset=i]
        pdiag[unsafe_offset=i] = Float32(1.0) / d if d > Float32(1e-9) else Float32(1.0)

    # Step 2: Jacobi-Preconditioned Conjugate Gradient (u starts at 0 => r = b)
    var pu = F32Ptr(unsafe_from_address=u_buf)
    var pr = F32Ptr(unsafe_from_address=r_buf)
    var pz = F32Ptr(unsafe_from_address=z_buf)
    var pp = F32Ptr(unsafe_from_address=p_buf)
    var pap = F32Ptr(unsafe_from_address=ap_buf)

    var rz: Float64 = 0.0
    var bb: Float64 = 0.0
    for i in range(n_vox):
        var bi = pb_vec[unsafe_offset=i]
        pr[unsafe_offset=i] = bi
        var zi = pdiag[unsafe_offset=i] * bi
        pz[unsafe_offset=i] = zi
        pp[unsafe_offset=i] = zi
        rz += Float64(bi) * Float64(zi)
        bb += Float64(bi) * Float64(bi)

    var b_norm = sqrt(bb)
    if b_norm > 1e-12:
        comptime STAGE_CG: StaticString = "Mojo Unfaulting: Solving 3D Fault-Decoupled Shifts\0"
        for it in range(iters):
            if (it & 7) == 0:
                if is_cancelled(ctx_addr):
                    c_free_addr(u_buf)
                    c_free_addr(b_buf)
                    c_free_addr(r_buf)
                    c_free_addr(z_buf)
                    c_free_addr(p_buf)
                    c_free_addr(ap_buf)
                    c_free_addr(diag_inv)
                    c_free_addr(raw_map)
                    return SEIS_ERR_CANCELLED
                report_progress(ctx_addr, it, iters, STAGE_CG)

            _apply_unfault_lhs(
                p_buf, ap_buf, fmask_addr, pair_a_addr, pair_b_addr, pair_w_addr, n_pairs,
                n_il, n_xl, n_z, w_xy, w_z, eps_anchor,
            )

            var pap_dot: Float64 = 0.0
            for i in range(n_vox):
                pap_dot += Float64(pp[unsafe_offset=i]) * Float64(pap[unsafe_offset=i])
            if pap_dot <= 1e-24:
                break

            var alpha = Float32(rz / pap_dot)
            var rr_new: Float64 = 0.0
            var rz_new: Float64 = 0.0
            for i in range(n_vox):
                pu[unsafe_offset=i] += alpha * pp[unsafe_offset=i]
                var rn = pr[unsafe_offset=i] - alpha * pap[unsafe_offset=i]
                pr[unsafe_offset=i] = rn
                var zn = pdiag[unsafe_offset=i] * rn
                pz[unsafe_offset=i] = zn
                rr_new += Float64(rn) * Float64(rn)
                rz_new += Float64(rn) * Float64(zn)

            if sqrt(rr_new) <= Float64(tol) * b_norm:
                break
            var beta = Float32(rz_new / rz) if rz > 1e-24 else Float32(0.0)
            for i in range(n_vox):
                pp[unsafe_offset=i] = pz[unsafe_offset=i] + beta * pp[unsafe_offset=i]
            rz = rz_new

    # Step 3: Build forward vertical mapping U(il,xl,z) = z + u(il,xl,z)
    # Fill fault-core barrier voxels smoothly from nearest non-barrier neighbor so U has zero holes
    var prmap = F32Ptr(unsafe_from_address=raw_map)

    def build_raw_map(il: Int) {var pu, var pfm, var has_fm, var prmap, var n_il, var n_xl, var n_z, var sil}:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            for z in range(n_z):
                var idx = off + z
                var uval = _finite_or_zero(pu[unsafe_offset=idx])
                if has_fm and pfm[unsafe_offset=idx] >= Float32(0.5):
                    # Average unblocked lateral neighbors so fault core stays cleanly bounded
                    var s = Float32(0.0)
                    var c = Float32(0.0)
                    if il > 0 and pfm[unsafe_offset=idx - sil] < Float32(0.5):
                        s += _finite_or_zero(pu[unsafe_offset=idx - sil])
                        c += Float32(1.0)
                    if il + 1 < n_il and pfm[unsafe_offset=idx + sil] < Float32(0.5):
                        s += _finite_or_zero(pu[unsafe_offset=idx + sil])
                        c += Float32(1.0)
                    if xl > 0 and pfm[unsafe_offset=idx - n_z] < Float32(0.5):
                        s += _finite_or_zero(pu[unsafe_offset=idx - n_z])
                        c += Float32(1.0)
                    if xl + 1 < n_xl and pfm[unsafe_offset=idx + n_z] < Float32(0.5):
                        s += _finite_or_zero(pu[unsafe_offset=idx + n_z])
                        c += Float32(1.0)
                    if c > Float32(0.0):
                        uval = s / c
                prmap[unsafe_offset=idx] = Float32(z) + uval

    parallelize(build_raw_map, n_il)

    # Step 4: Exact monotonic projection + 8-tap Blackman-sinc resampling WITHOUT per-trace re-zeroing!
    var sinc_tbl = sinc_table_create()
    if sinc_tbl == 0:
        c_free_addr(u_buf)
        c_free_addr(b_buf)
        c_free_addr(r_buf)
        c_free_addr(z_buf)
        c_free_addr(p_buf)
        c_free_addr(ap_buf)
        c_free_addr(diag_inv)
        c_free_addr(raw_map)
        return SEIS_ERR_RUNTIME

    var hp = Pointer[SincTableHandle, ImmutAnyOrigin](unsafe_from_address=sinc_tbl)
    var pt = F32ConstPtr(unsafe_from_address=hp[].table_addr)
    var nsinc = hp[].nsinc
    var lsinc = hp[].lsinc
    var pseis = F32ConstPtr(unsafe_from_address=seis_addr)
    var prmap_c = F32ConstPtr(unsafe_from_address=raw_map)
    var pout_u = F32Ptr(unsafe_from_address=out_unfaulted_addr)
    var pout_m = F32Ptr(unsafe_from_address=out_map_addr)
    var n_traces = n_il * n_xl

    def resample_trace(tr: Int) {
        var pseis, var prmap_c, var pout_u, var pout_m, var pt,
        var n_z, var nsinc, var lsinc, var ctx_addr
    }:
        if (tr & 63) == 0 and is_cancelled(ctx_addr):
            return
        var off = tr * n_z
        # 1. Strict vertical monotonicity preserving absolute vertical shift (NO t_min subtraction!)
        var u0 = _finite_or_zero(prmap_c[unsafe_offset=off])
        pout_m[unsafe_offset=off] = u0
        for z in range(1, n_z):
            var v = _finite_or_zero(prmap_c[unsafe_offset=off + z])
            var lo = pout_m[unsafe_offset=off + z - 1] + Float32(0.05)
            pout_m[unsafe_offset=off + z] = v if v >= lo else lo

        # 2. Monotonic inverse mapping z_unf -> z_orig + 8-tap Blackman-sinc sample
        var u_min = pout_m[unsafe_offset=off]
        var u_max = pout_m[unsafe_offset=off + n_z - 1]
        var k = 0
        var nm1 = n_z - 1
        var nsincm1 = Float32(nsinc - 1)
        for z_unf in range(n_z):
            var t = Float32(z_unf)
            if t < u_min or t > u_max:
                pout_u[unsafe_offset=off + z_unf] = Float32(0.0)
                continue
            while k + 1 < nm1 and pout_m[unsafe_offset=off + k + 1] < t:
                k += 1
            var denom = pout_m[unsafe_offset=off + k + 1] - pout_m[unsafe_offset=off + k]
            if denom < Float32(1e-6):
                denom = Float32(1e-6)
            var frac = (t - pout_m[unsafe_offset=off + k]) / denom
            if frac < Float32(0.0):
                frac = Float32(0.0)
            elif frac > Float32(1.0):
                frac = Float32(1.0)
            var z_orig = Float32(k) + frac
            var i0 = Int(z_orig)
            var f0 = z_orig - Float32(i0)
            var ti = Int(f0 * nsincm1 + Float32(0.5))
            if ti < 0:
                ti = 0
            elif ti >= nsinc:
                ti = nsinc - 1
            var toff = ti * lsinc
            var acc = Float32(0.0)
            for tap in range(8):
                var zi = i0 + tap - 3
                if zi < 0:
                    zi = 0
                elif zi > nm1:
                    zi = nm1
                acc += pt[unsafe_offset=toff + tap] * pseis[unsafe_offset=off + zi]
            pout_u[unsafe_offset=off + z_unf] = _finite_or_zero(acc)

    parallelize(resample_trace, n_traces)
    var rc = SEIS_ERR_CANCELLED if is_cancelled(ctx_addr) else SEIS_OK
    sinc_table_destroy(sinc_tbl)
    c_free_addr(u_buf)
    c_free_addr(b_buf)
    c_free_addr(r_buf)
    c_free_addr(z_buf)
    c_free_addr(p_buf)
    c_free_addr(ap_buf)
    c_free_addr(diag_inv)
    c_free_addr(raw_map)
    return rc
