# =============================================================================
# SeisTect Pure-Mojo 1.1+ Milestone 1 Kernels (`mojo/milestone1_kernels.mojo`)
#
# Zero Python dependency. High-performance conditioning & discontinuity kernels:
#   1. `sof_diffusion_3d` — Hale (2009) Structure-Oriented Fault-Preserving
#      Anisotropic Diffusion: solves SPD (I + α ∇ᵀ D ∇) u = f strictly along
#      dipping reflector planes while locking fault edges (W → 0).
#   2. `unconformity_likelihood_3d` — Wu & Hale (2015) Asymmetric One-Sided
#      Structure Tensor Unconformity Likelihood: causal (above) vs anti-causal
#      (below) vertical tensor smoothing for polarity-independent angular
#      unconformity detection + vertical thinning + physical discordance angle.
#   3. `fault_osv_3d` — Wu & Fomel (2018) Optimal Surface Voting (OSV):
#      orientation-modulated local subvolume extraction (360° RHR strike so
#      conjugate X-faults stay separated), 2D optimal surface DP, race-free
#      deterministic voting, and oriented normal thinning.
# =============================================================================

from max.algorithm import parallelize
from std.math import acos, atan2, cos, exp, isnan, pow, sin, sqrt
from std.memory import Pointer

from rgt_math import (
    _jacobi33,
    compute_tile_gst_3d,
    expsmooth_axis_inplace,
    make_exponential_coefs,
)
from seistect_sdk import (
    F32ConstPtr,
    F32Ptr,
    I32Ptr,
    SEIS_ERR_CANCELLED,
    SEIS_ERR_INVALID,
    SEIS_ERR_RUNTIME,
    SEIS_OK,
    c_alloc_f32,
    c_alloc_i32,
    c_free_addr,
    c_zero_f32,
    is_cancelled,
)

comptime DEG2RAD_F32: Float32 = Float32(0.017453292519943295)
comptime RAD2DEG_F32: Float32 = Float32(57.29577951308232)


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
def _finite_or_zero(v: Float32) -> Float32:
    if isnan(v) or v > Float32(1e30) or v < Float32(-1e30):
        return Float32(0.0)
    return v


# =============================================================================
# 1. Hale (2009) Structure-Oriented Fault-Preserving Diffusion (`sof_diffusion_3d`)
# =============================================================================


def _apply_sof_diffusion_lhs(
    x_addr: Int,
    y_addr: Int,
    dip_il_addr: Int,
    dip_xl_addr: Int,
    w_cell_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    alpha: Float32,
):
    """Exact SPD operator y = (I + alpha * G^T D G) x using Hale's 8-corner cell stencil.

    Parallelized via red-black inline parity (even `il`, then odd `il`) for 100%
    race-free deterministic multi-core execution with zero atomic overhead.
    """
    var px = F32ConstPtr(unsafe_from_address=x_addr)
    var py = F32Ptr(unsafe_from_address=y_addr)
    var pdi = F32ConstPtr(unsafe_from_address=dip_il_addr)
    var pdx = F32ConstPtr(unsafe_from_address=dip_xl_addr)
    var pw = F32ConstPtr(unsafe_from_address=w_cell_addr)
    var sil = n_xl * n_z
    var n_vox = n_il * sil

    # Start with identity term y = x
    def init_id(i: Int) {var px, var py}:
        py[unsafe_offset=i] = px[unsafe_offset=i]

    parallelize(init_id, n_vox)

    if alpha <= Float32(0.0) or n_il < 2 or n_xl < 2 or n_z < 2:
        return

    var n_il_cells = n_il - 1
    for parity in range(2):
        var count = (n_il_cells - parity + 1) // 2
        if count <= 0:
            continue

        def work_slab(t: Int) {
            var px, var py, var pdi, var pdx, var pw, var parity, var n_xl, var n_z, var sil, var alpha
        }:
            var il = parity + 2 * t
            var b0 = il * sil
            var b1 = (il + 1) * sil
            for xl in range(n_xl - 1):
                var r00 = b0 + xl * n_z
                var r01 = b0 + (xl + 1) * n_z
                var r10 = b1 + xl * n_z
                var r11 = b1 + (xl + 1) * n_z
                for z in range(n_z - 1):
                    var c = r00 + z
                    var w = pw[unsafe_offset=c]
                    if w <= Float32(1e-6):
                        continue

                    var x000 = px[unsafe_offset=r00 + z]
                    var x001 = px[unsafe_offset=r00 + z + 1]
                    var x010 = px[unsafe_offset=r01 + z]
                    var x011 = px[unsafe_offset=r01 + z + 1]
                    var x100 = px[unsafe_offset=r10 + z]
                    var x101 = px[unsafe_offset=r10 + z + 1]
                    var x110 = px[unsafe_offset=r11 + z]
                    var x111 = px[unsafe_offset=r11 + z + 1]

                    # Cell-centered finite-element gradient (average of 4 parallel edges)
                    var gi = Float32(0.25) * (
                        (x100 + x101 + x110 + x111) - (x000 + x001 + x010 + x011)
                    )
                    var gx = Float32(0.25) * (
                        (x010 + x011 + x110 + x111) - (x000 + x001 + x100 + x101)
                    )
                    var gz = Float32(0.25) * (
                        (x001 + x011 + x101 + x111) - (x000 + x010 + x100 + x110)
                    )

                    # Reflector unit normal u = (-p, -q, 1) / sqrt(p^2 + q^2 + 1)
                    var p_val = pdi[unsafe_offset=c]
                    var q_val = pdx[unsafe_offset=c]
                    var inv_n = Float32(1.0) / sqrt(
                        p_val * p_val + q_val * q_val + Float32(1.0)
                    )
                    var ui = -p_val * inv_n
                    var ux = -q_val * inv_n
                    var uz = inv_n

                    # Tangent projection: g_perp = g - (g . u) u; q = alpha * w * g_perp
                    var g_dot_u = gi * ui + gx * ux + gz * uz
                    var scale = alpha * w
                    var qi = scale * (gi - g_dot_u * ui)
                    var qx = scale * (gx - g_dot_u * ux)
                    var qz = scale * (gz - g_dot_u * uz)

                    var q25_i = Float32(0.25) * qi
                    var q25_x = Float32(0.25) * qx
                    var q25_z = Float32(0.25) * qz

                    # Exact adjoint scatter (+G^T q)
                    py[unsafe_offset=r00 + z] += -q25_i - q25_x - q25_z
                    py[unsafe_offset=r00 + z + 1] += -q25_i - q25_x + q25_z
                    py[unsafe_offset=r01 + z] += -q25_i + q25_x - q25_z
                    py[unsafe_offset=r01 + z + 1] += -q25_i + q25_x + q25_z
                    py[unsafe_offset=r10 + z] += q25_i - q25_x - q25_z
                    py[unsafe_offset=r10 + z + 1] += q25_i - q25_x + q25_z
                    py[unsafe_offset=r11 + z] += q25_i + q25_x - q25_z
                    py[unsafe_offset=r11 + z + 1] += q25_i + q25_x + q25_z

        parallelize(work_slab, count)


def sof_diffusion_3d(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    opt_fl_addr: Int,
    fl_sil: Int,
    fl_sxl: Int,
    out_addr: Int,
    out_sil: Int,
    out_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    sigma: Float32,
    ep_power: Float32,
    cg_iters: Int,
    ctx_addr: Int,
) -> Int32:
    """Hale (2009) Structure-Oriented Fault-Preserving Diffusion on a 3D tile/volume."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0 or out_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var sig = _clamp_f32(sigma, Float32(0.25), Float32(10.0))
    var ep_p = _clamp_f32(ep_power, Float32(0.5), Float32(8.0))
    var iters = _clamp_int(cg_iters, 2, 60)
    var alpha = sig * sig

    # Allocate contiguous working buffers
    var dip_il = c_alloc_f32(n_vox)
    var dip_xl = c_alloc_f32(n_vox)
    var ep_buf = c_alloc_f32(n_vox)
    var w_cell = c_alloc_f32(n_vox)
    var u_buf = c_alloc_f32(n_vox)
    var r_buf = c_alloc_f32(n_vox)
    var p_buf = c_alloc_f32(n_vox)
    var ap_buf = c_alloc_f32(n_vox)
    if (
        dip_il == 0
        or dip_xl == 0
        or ep_buf == 0
        or w_cell == 0
        or u_buf == 0
        or r_buf == 0
        or p_buf == 0
        or ap_buf == 0
    ):
        c_free_addr(dip_il)
        c_free_addr(dip_xl)
        c_free_addr(ep_buf)
        c_free_addr(w_cell)
        c_free_addr(u_buf)
        c_free_addr(r_buf)
        c_free_addr(p_buf)
        c_free_addr(ap_buf)
        return SEIS_ERR_RUNTIME

    # Step 1: Noise-resilient local reflector dip & planarity via tiled GST
    var rc = compute_tile_gst_3d(
        src_addr,
        n_il,
        n_xl,
        n_z,
        src_sil,
        src_sxl,
        3,
        5,
        Float32(3.5),
        dip_il,
        dip_xl,
        0,
        ep_buf,
        0,
        ctx_addr,
    )
    if rc != SEIS_OK:
        c_free_addr(dip_il)
        c_free_addr(dip_xl)
        c_free_addr(ep_buf)
        c_free_addr(w_cell)
        c_free_addr(u_buf)
        c_free_addr(r_buf)
        c_free_addr(p_buf)
        c_free_addr(ap_buf)
        return rc

    # Step 2: Copy clean finite RHS `f` into `u_buf` and estimate global RMS for energy-gated fault lock
    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var pfl = F32ConstPtr(unsafe_from_address=opt_fl_addr)
    var has_fl = opt_fl_addr != 0
    var pep = F32Ptr(unsafe_from_address=ep_buf)
    var pu = F32Ptr(unsafe_from_address=u_buf)
    var sil = n_xl * n_z

    var sq_sum: Float64 = 0.0
    for il in range(n_il):
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            var soff = il * src_sil + xl * src_sxl
            for z in range(n_z):
                var v = _finite_or_zero(psrc[unsafe_offset=soff + z])
                pu[unsafe_offset=off + z] = v
                sq_sum += Float64(v) * Float64(v)
    var rms2 = Float32(sq_sum / Float64(n_vox if n_vox > 0 else 1))
    if rms2 < Float32(1e-12):
        rms2 = Float32(1e-12)

    # Energy-gated fault-proxy weight: full smoothing in quiet noisy zones & continuous reflectors,
    # sharp edge lock (w -> 0) strictly at high-energy incoherent breaks (faults) or explicit FL!
    def prep_voxel(il: Int) {
        var pu, var pfl, var has_fl, var pep,
        var fl_sil, var fl_sxl, var n_xl, var n_z, var sil, var ep_p, var rms2
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            var foff = il * fl_sil + xl * fl_sxl
            for z in range(n_z):
                var z0 = z - 2 if z > 2 else 0
                var z1 = z + 2 if z + 2 < n_z else n_z - 1
                var e_loc = Float32(0.0)
                for zz in range(z0, z1 + 1):
                    var vv = pu[unsafe_offset=off + zz]
                    e_loc += vv * vv
                e_loc /= Float32(z1 - z0 + 1)
                var energy_norm = e_loc / (e_loc + rms2)
                var epv = _clamp_f32(_finite_or_zero(pep[unsafe_offset=off + z]), Float32(0.0), Float32(1.0))
                var fault_proxy = energy_norm * (Float32(1.0) - epv)
                var w = pow(_clamp_f32(Float32(1.0) - fault_proxy, Float32(0.0), Float32(1.0)), ep_p)
                if has_fl:
                    var flv = _clamp_f32(_finite_or_zero(pfl[unsafe_offset=foff + z]), Float32(0.0), Float32(1.0))
                    var omt = Float32(1.0) - flv
                    w *= omt * omt
                pep[unsafe_offset=off + z] = w

    parallelize(prep_voxel, n_il)

    # Cell edge-stopping weight: min when explicit FL is provided, mean otherwise for clean denoising
    var pw = F32Ptr(unsafe_from_address=w_cell)
    var pdi = F32Ptr(unsafe_from_address=dip_il)
    var pdx = F32Ptr(unsafe_from_address=dip_xl)

    def build_cell_weights(il: Int) {var pep, var pw, var pdi, var pdx, var has_fl, var n_xl, var n_z, var sil}:
        var b0 = il * sil
        var b1 = (il + 1) * sil
        for xl in range(n_xl - 1):
            var r00 = b0 + xl * n_z
            var r01 = b0 + (xl + 1) * n_z
            var r10 = b1 + xl * n_z
            var r11 = b1 + (xl + 1) * n_z
            for z in range(n_z - 1):
                var v0 = pep[unsafe_offset=r00 + z]
                var v1 = pep[unsafe_offset=r00 + z + 1]
                var v2 = pep[unsafe_offset=r01 + z]
                var v3 = pep[unsafe_offset=r01 + z + 1]
                var v4 = pep[unsafe_offset=r10 + z]
                var v5 = pep[unsafe_offset=r10 + z + 1]
                var v6 = pep[unsafe_offset=r11 + z]
                var v7 = pep[unsafe_offset=r11 + z + 1]
                var w_out: Float32
                if has_fl:
                    w_out = v0
                    if v1 < w_out:
                        w_out = v1
                    if v2 < w_out:
                        w_out = v2
                    if v3 < w_out:
                        w_out = v3
                    if v4 < w_out:
                        w_out = v4
                    if v5 < w_out:
                        w_out = v5
                    if v6 < w_out:
                        w_out = v6
                    if v7 < w_out:
                        w_out = v7
                else:
                    w_out = Float32(0.125) * (v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7)
                pw[unsafe_offset=r00 + z] = w_out
                # Also average corner dips for symmetric cell orientation
                pdi[unsafe_offset=r00 + z] = Float32(0.25) * (
                    pdi[unsafe_offset=r00 + z]
                    + pdi[unsafe_offset=r10 + z]
                    + pdi[unsafe_offset=r01 + z]
                    + pdi[unsafe_offset=r11 + z]
                )
                pdx[unsafe_offset=r00 + z] = Float32(0.25) * (
                    pdx[unsafe_offset=r00 + z]
                    + pdx[unsafe_offset=r10 + z]
                    + pdx[unsafe_offset=r01 + z]
                    + pdx[unsafe_offset=r11 + z]
                )

    if n_il > 1 and n_xl > 1 and n_z > 1:
        parallelize(build_cell_weights, n_il - 1)

    # Step 3: Solve SPD (I + alpha G^T D G) u = f via Conjugate Gradient
    # Initial guess u = f => r = f - A u = -(alpha G^T D G) f
    _apply_sof_diffusion_lhs(u_buf, ap_buf, dip_il, dip_xl, w_cell, n_il, n_xl, n_z, alpha)

    var pr = F32Ptr(unsafe_from_address=r_buf)
    var pp = F32Ptr(unsafe_from_address=p_buf)
    var pap = F32Ptr(unsafe_from_address=ap_buf)

    var rr: Float64 = 0.0
    var ff: Float64 = 0.0
    for i in range(n_vox):
        var fi = pu[unsafe_offset=i]
        var ri = fi - pap[unsafe_offset=i]
        pr[unsafe_offset=i] = ri
        pp[unsafe_offset=i] = ri
        rr += Float64(ri) * Float64(ri)
        ff += Float64(fi) * Float64(fi)

    var tol2 = ff * 1e-8
    if tol2 < 1e-18:
        tol2 = 1e-18

    for _it in range(iters):
        if is_cancelled(ctx_addr):
            c_free_addr(dip_il)
            c_free_addr(dip_xl)
            c_free_addr(ep_buf)
            c_free_addr(w_cell)
            c_free_addr(u_buf)
            c_free_addr(r_buf)
            c_free_addr(p_buf)
            c_free_addr(ap_buf)
            return SEIS_ERR_CANCELLED
        if rr <= tol2:
            break

        _apply_sof_diffusion_lhs(p_buf, ap_buf, dip_il, dip_xl, w_cell, n_il, n_xl, n_z, alpha)

        var pap_dot: Float64 = 0.0
        for i in range(n_vox):
            pap_dot += Float64(pp[unsafe_offset=i]) * Float64(pap[unsafe_offset=i])
        if pap_dot <= 1e-24:
            break

        var step = Float32(rr / pap_dot)
        var rr_new: Float64 = 0.0
        for i in range(n_vox):
            pu[unsafe_offset=i] += step * pp[unsafe_offset=i]
            var rn = pr[unsafe_offset=i] - step * pap[unsafe_offset=i]
            pr[unsafe_offset=i] = rn
            rr_new += Float64(rn) * Float64(rn)

        if rr_new <= tol2:
            break
        var beta = Float32(rr_new / rr)
        for i in range(n_vox):
            pp[unsafe_offset=i] = pr[unsafe_offset=i] + beta * pp[unsafe_offset=i]
        rr = rr_new

    # Write finite results to strided output view
    var pdst = F32Ptr(unsafe_from_address=out_addr)

    def copy_out(il: Int) {var pu, var pdst, var n_xl, var n_z, var sil, var out_sil, var out_sxl}:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            var doff = il * out_sil + xl * out_sxl
            for z in range(n_z):
                pdst[unsafe_offset=doff + z] = _finite_or_zero(pu[unsafe_offset=off + z])

    parallelize(copy_out, n_il)

    c_free_addr(dip_il)
    c_free_addr(dip_xl)
    c_free_addr(ep_buf)
    c_free_addr(w_cell)
    c_free_addr(u_buf)
    c_free_addr(r_buf)
    c_free_addr(p_buf)
    c_free_addr(ap_buf)
    return SEIS_OK


# =============================================================================
# 2. Wu & Hale (2015) Asymmetric Structure-Tensor Unconformity Likelihood
# =============================================================================


def _causal_vertical_2pass(
    src_addr: Int,
    dst_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    a: Float32,
):
    """Strictly one-sided causal (above: z' < z) 2nd-order exponential smooth along Z."""
    var ps = F32ConstPtr(unsafe_from_address=src_addr)
    var pd = F32Ptr(unsafe_from_address=dst_addr)
    var oma = Float32(1.0) - a
    var n_trc = n_il * n_xl

    def work(t: Int) {var ps, var pd, var n_z, var a, var oma}:
        var off = t * n_z
        # Pass 1: causal recursive filter
        var y = ps[unsafe_offset=off]
        var buf = List[Float32](length=n_z, fill=Float32(0.0))
        buf[0] = y
        for z in range(1, n_z):
            y = oma * ps[unsafe_offset=off + z] + a * y
            buf[z] = y
        # Pass 2: 2nd-order causal filter shifted strictly by 1 sample above (z' <= z - 1)
        var y2 = buf[0]
        pd[unsafe_offset=off] = y2
        for z in range(1, n_z):
            pd[unsafe_offset=off + z] = y2
            y2 = oma * buf[z] + a * y2

    parallelize(work, n_trc)


def _anticausal_vertical_2pass(
    src_addr: Int,
    dst_addr: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    a: Float32,
):
    """Strictly one-sided anti-causal (below: z' > z) 2nd-order exponential smooth along Z."""
    var ps = F32ConstPtr(unsafe_from_address=src_addr)
    var pd = F32Ptr(unsafe_from_address=dst_addr)
    var oma = Float32(1.0) - a
    var n_trc = n_il * n_xl

    def work(t: Int) {var ps, var pd, var n_z, var a, var oma}:
        var off = t * n_z
        var buf = List[Float32](length=n_z, fill=Float32(0.0))
        var y = ps[unsafe_offset=off + n_z - 1]
        buf[n_z - 1] = y
        var z = n_z - 2
        while z >= 0:
            y = oma * ps[unsafe_offset=off + z] + a * y
            buf[z] = y
            z -= 1
        # Pass 2: 2nd-order anti-causal filter shifted strictly by 1 sample below (z' >= z + 1)
        var y2 = buf[n_z - 1]
        pd[unsafe_offset=off + n_z - 1] = y2
        z = n_z - 2
        while z >= 0:
            pd[unsafe_offset=off + z] = y2
            y2 = oma * buf[z] + a * y2
            z -= 1

    parallelize(work, n_trc)


def unconformity_likelihood_3d(
    src_addr: Int,
    src_sil: Int,
    src_sxl: Int,
    d_il_m: Float32,
    d_xl_m: Float32,
    dz_m: Float32,
    out_ul_addr: Int,
    ul_sil: Int,
    ul_sxl: Int,
    out_thin_addr: Int,
    thin_sil: Int,
    thin_sxl: Int,
    out_ang_addr: Int,
    ang_sil: Int,
    ang_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    sigma_xy: Float32,
    sigma_z: Float32,
    sat_angle_deg: Float32,
    power: Float32,
    ctx_addr: Int,
) -> Int32:
    """Wu & Hale (2015) Asymmetric One-Sided Structure Tensor Unconformity Likelihood."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or src_addr == 0 or out_ul_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var sxy = _clamp_f32(sigma_xy, Float32(0.5), Float32(12.0))
    var sz = _clamp_f32(sigma_z, Float32(1.5), Float32(24.0))
    var sat_deg = _clamp_f32(sat_angle_deg, Float32(4.0), Float32(60.0))
    var pwr = _clamp_f32(power, Float32(0.5), Float32(4.0))

    var phys_dil = Float64(d_il_m) if d_il_m > Float32(0.1) else 25.0
    var phys_dxl = Float64(d_xl_m) if d_xl_m > Float32(0.1) else 25.0
    var phys_dz = Float64(dz_m) if dz_m > Float32(0.05) else 4.0
    var scale_il = phys_dz / phys_dil
    var scale_xl = phys_dz / phys_dxl

    # 6 laterally-smoothed raw gradient outer products
    var s_ii = c_alloc_f32(n_vox)
    var s_xx = c_alloc_f32(n_vox)
    var s_zz = c_alloc_f32(n_vox)
    var s_ix = c_alloc_f32(n_vox)
    var s_iz = c_alloc_f32(n_vox)
    var s_xz = c_alloc_f32(n_vox)
    # 6 one-sided ABOVE + 6 one-sided BELOW tensors (we compute ABOVE, extract normals+planarity, then reuse for BELOW!)
    var a_ii = c_alloc_f32(n_vox)
    var a_xx = c_alloc_f32(n_vox)
    var a_zz = c_alloc_f32(n_vox)
    var a_ix = c_alloc_f32(n_vox)
    var a_iz = c_alloc_f32(n_vox)
    var a_xz = c_alloc_f32(n_vox)
    # Compact above-side summary (normal + planarity = 4 floats/vox) + per-trace live bounds
    var na_i = c_alloc_f32(n_vox)
    var na_x = c_alloc_f32(n_vox)
    var na_z = c_alloc_f32(n_vox)
    var ep_a = c_alloc_f32(n_vox)
    var ul_raw = c_alloc_f32(n_vox)
    var n_trc = n_il * n_xl
    var z_lo_buf = c_alloc_i32(n_trc)
    var z_hi_buf = c_alloc_i32(n_trc)

    if (
        s_ii == 0 or s_xx == 0 or s_zz == 0 or s_ix == 0 or s_iz == 0 or s_xz == 0
        or a_ii == 0 or a_xx == 0 or a_zz == 0 or a_ix == 0 or a_iz == 0 or a_xz == 0
        or na_i == 0 or na_x == 0 or na_z == 0 or ep_a == 0 or ul_raw == 0
        or z_lo_buf == 0 or z_hi_buf == 0
    ):
        c_free_addr(s_ii)
        c_free_addr(s_xx)
        c_free_addr(s_zz)
        c_free_addr(s_ix)
        c_free_addr(s_iz)
        c_free_addr(s_xz)
        c_free_addr(a_ii)
        c_free_addr(a_xx)
        c_free_addr(a_zz)
        c_free_addr(a_ix)
        c_free_addr(a_iz)
        c_free_addr(a_xz)
        c_free_addr(na_i)
        c_free_addr(na_x)
        c_free_addr(na_z)
        c_free_addr(ep_a)
        c_free_addr(ul_raw)
        c_free_addr(z_lo_buf)
        c_free_addr(z_hi_buf)
        return SEIS_ERR_RUNTIME

    # Step 0: Compute global live RMS & per-trace mute-guarded bounds [first_live + guard, last_live - guard]
    var psrc = F32ConstPtr(unsafe_from_address=src_addr)
    var pzlo = I32Ptr(unsafe_from_address=z_lo_buf)
    var pzhi = I32Ptr(unsafe_from_address=z_hi_buf)
    var live_sq_sum: Float64 = 0.0
    var live_cnt: Int = 0
    for il in range(n_il):
        for xl in range(n_xl):
            var o_c = il * src_sil + xl * src_sxl
            for z in range(n_z):
                var v = _finite_or_zero(psrc[unsafe_offset=o_c + z])
                if abs(v) > Float32(1e-12):
                    live_sq_sum += Float64(v) * Float64(v)
                    live_cnt += 1
    var global_live_rms = (
        Float32(sqrt(live_sq_sum / Float64(live_cnt))) if live_cnt > 0 else Float32(0.0)
    )
    var live_thresh = Float32(0.02) * global_live_rms
    var guard = Int(sz * Float32(1.2))
    if guard < 4:
        guard = 4
    var has_live_vol = global_live_rms > Float32(1e-12)

    def find_trace_live_bounds(il: Int) {
        var psrc, var pzlo, var pzhi, var src_sil, var src_sxl,
        var n_xl, var n_z, var live_thresh, var guard, var has_live_vol
    }:
        var row = il * n_xl
        for xl in range(n_xl):
            var o_c = il * src_sil + xl * src_sxl
            var first_live = n_z
            var last_live = -1
            if has_live_vol:
                for z in range(n_z):
                    var v = abs(_finite_or_zero(psrc[unsafe_offset=o_c + z]))
                    if v > live_thresh:
                        if first_live == n_z:
                            first_live = z
                        last_live = z
            if first_live <= last_live:
                var zlo = first_live + guard
                if zlo < 3:
                    zlo = 3
                var zhi = last_live - guard
                if zhi > n_z - 4:
                    zhi = n_z - 4
                pzlo[unsafe_offset=row + xl] = Int32(zlo)
                pzhi[unsafe_offset=row + xl] = Int32(zhi)
            else:
                pzlo[unsafe_offset=row + xl] = Int32(n_z)
                pzhi[unsafe_offset=row + xl] = Int32(-1)

    parallelize(find_trace_live_bounds, n_il)

    # Step 1: Central 3D gradients -> 6 symmetric outer products
    var psii = F32Ptr(unsafe_from_address=s_ii)
    var psxx = F32Ptr(unsafe_from_address=s_xx)
    var pszz = F32Ptr(unsafe_from_address=s_zz)
    var psix = F32Ptr(unsafe_from_address=s_ix)
    var psiz = F32Ptr(unsafe_from_address=s_iz)
    var psxz = F32Ptr(unsafe_from_address=s_xz)
    var sil = n_xl * n_z

    def grad_outer(il: Int) {
        var psrc, var psii, var psxx, var pszz, var psix, var psiz, var psxz,
        var src_sil, var src_sxl, var n_il, var n_xl, var n_z, var sil
    }:
        var im = il - 1 if il > 0 else 0
        var ip = il + 1 if il + 1 < n_il else n_il - 1
        var di_inv = Float32(0.5) if ip > im else Float32(1.0)
        var base = il * sil
        for xl in range(n_xl):
            var xm = xl - 1 if xl > 0 else 0
            var xp = xl + 1 if xl + 1 < n_xl else n_xl - 1
            var dx_inv = Float32(0.5) if xp > xm else Float32(1.0)
            var off = base + xl * n_z
            var o_c = il * src_sil + xl * src_sxl
            var o_im = im * src_sil + xl * src_sxl
            var o_ip = ip * src_sil + xl * src_sxl
            var o_xm = il * src_sil + xm * src_sxl
            var o_xp = il * src_sil + xp * src_sxl
            for z in range(n_z):
                var zm = z - 1 if z > 0 else 0
                var zp = z + 1 if z + 1 < n_z else n_z - 1
                var dz_inv = Float32(0.5) if zp > zm else Float32(1.0)
                var gi = (
                    _finite_or_zero(psrc[unsafe_offset=o_ip + z])
                    - _finite_or_zero(psrc[unsafe_offset=o_im + z])
                ) * di_inv
                var gx = (
                    _finite_or_zero(psrc[unsafe_offset=o_xp + z])
                    - _finite_or_zero(psrc[unsafe_offset=o_xm + z])
                ) * dx_inv
                var gz = (
                    _finite_or_zero(psrc[unsafe_offset=o_c + zp])
                    - _finite_or_zero(psrc[unsafe_offset=o_c + zm])
                ) * dz_inv
                var idx = off + z
                psii[unsafe_offset=idx] = gi * gi
                psxx[unsafe_offset=idx] = gx * gx
                pszz[unsafe_offset=idx] = gz * gz
                psix[unsafe_offset=idx] = gi * gx
                psiz[unsafe_offset=idx] = gi * gz
                psxz[unsafe_offset=idx] = gx * gz

    parallelize(grad_outer, n_il)
    if is_cancelled(ctx_addr):
        c_free_addr(s_ii)
        c_free_addr(s_xx)
        c_free_addr(s_zz)
        c_free_addr(s_ix)
        c_free_addr(s_iz)
        c_free_addr(s_xz)
        c_free_addr(a_ii)
        c_free_addr(a_xx)
        c_free_addr(a_zz)
        c_free_addr(a_ix)
        c_free_addr(a_iz)
        c_free_addr(a_xz)
        c_free_addr(na_i)
        c_free_addr(na_x)
        c_free_addr(na_z)
        c_free_addr(ep_a)
        c_free_addr(ul_raw)
        c_free_addr(z_lo_buf)
        c_free_addr(z_hi_buf)
        return SEIS_ERR_CANCELLED

    # Global mean live gradient energy -> energy floor gating both T^- and T^+
    var grad_e_sum: Float64 = 0.0
    var grad_e_cnt: Int = 0
    for idx in range(n_vox):
        var ge = (
            Float64(psii[unsafe_offset=idx])
            + Float64(psxx[unsafe_offset=idx])
            + Float64(pszz[unsafe_offset=idx])
        )
        if ge > 1e-12:
            grad_e_sum += ge
            grad_e_cnt += 1
    var global_mean_grad_energy = (
        grad_e_sum / Float64(grad_e_cnt) if grad_e_cnt > 0 else 0.0
    )
    var energy_floor = 0.004 * global_mean_grad_energy
    if energy_floor < 1e-12:
        energy_floor = 1e-12

    # Step 2: Symmetric lateral exponential smoothing (il & xl axes) on all 6 tensor components
    var ec_il = make_exponential_coefs(sxy, n_il)
    var ec_xl = make_exponential_coefs(sxy, n_xl)
    expsmooth_axis_inplace(s_ii, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_ii, n_il, n_xl, n_z, ec_xl, ctx_addr)
    expsmooth_axis_inplace(s_xx, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_xx, n_il, n_xl, n_z, ec_xl, ctx_addr)
    expsmooth_axis_inplace(s_zz, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_zz, n_il, n_xl, n_z, ec_xl, ctx_addr)
    expsmooth_axis_inplace(s_ix, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_ix, n_il, n_xl, n_z, ec_xl, ctx_addr)
    expsmooth_axis_inplace(s_iz, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_iz, n_il, n_xl, n_z, ec_xl, ctx_addr)
    expsmooth_axis_inplace(s_xz, 1, n_il, n_xl * n_z, ec_il, ctx_addr)
    expsmooth_axis_inplace(s_xz, n_il, n_xl, n_z, ec_xl, ctx_addr)

    # Step 3A: Strictly ABOVE (causal z' < z) 2-pass vertical smoothing -> T^-
    var a_decay = Float32(exp(-1.0 / (Float64(sz) * 0.6)))
    _causal_vertical_2pass(s_ii, a_ii, n_il, n_xl, n_z, a_decay)
    _causal_vertical_2pass(s_xx, a_xx, n_il, n_xl, n_z, a_decay)
    _causal_vertical_2pass(s_zz, a_zz, n_il, n_xl, n_z, a_decay)
    _causal_vertical_2pass(s_ix, a_ix, n_il, n_xl, n_z, a_decay)
    _causal_vertical_2pass(s_iz, a_iz, n_il, n_xl, n_z, a_decay)
    _causal_vertical_2pass(s_xz, a_xz, n_il, n_xl, n_z, a_decay)

    var paii = F32ConstPtr(unsafe_from_address=a_ii)
    var paxx = F32ConstPtr(unsafe_from_address=a_xx)
    var pazz = F32ConstPtr(unsafe_from_address=a_zz)
    var paix = F32ConstPtr(unsafe_from_address=a_ix)
    var paiz = F32ConstPtr(unsafe_from_address=a_iz)
    var paxz = F32ConstPtr(unsafe_from_address=a_xz)
    var pnai = F32Ptr(unsafe_from_address=na_i)
    var pnax = F32Ptr(unsafe_from_address=na_x)
    var pnaz = F32Ptr(unsafe_from_address=na_z)
    var pepa = F32Ptr(unsafe_from_address=ep_a)

    def eigen_above(idx: Int) {
        var paii, var paxx, var pazz, var paix, var paiz, var paxz,
        var pnai, var pnax, var pnaz, var pepa, var scale_il, var scale_xl, var energy_floor
    }:
        var u0 = 0.0
        var u1 = 0.0
        var u2 = 1.0
        var e0 = 0.0
        var e1 = 0.0
        var e2 = 0.0
        _jacobi33(
            Float64(paii[unsafe_offset=idx]),
            Float64(paix[unsafe_offset=idx]),
            Float64(paiz[unsafe_offset=idx]),
            Float64(paxx[unsafe_offset=idx]),
            Float64(paxz[unsafe_offset=idx]),
            Float64(pazz[unsafe_offset=idx]),
            u0, u1, u2, e0, e1, e2,
        )
        var ep = (e0 - e1) / (e0 + 1e-12) if e0 > 1e-12 else 0.0
        if ep < 0.0:
            ep = 0.0
        elif ep > 1.0:
            ep = 1.0
        # Convert index normal -> physical bedding normal (p_il*dz/d_il, p_xl*dz/d_xl, -1)
        var uz_abs = abs(u2)
        if uz_abs < 0.15 or e0 < energy_floor:
            # Steep non-bedding / vertical-fault normal or quiet/low-energy above zone -> zero out!
            pnai[unsafe_offset=idx] = Float32(0.0)
            pnax[unsafe_offset=idx] = Float32(0.0)
            pnaz[unsafe_offset=idx] = Float32(1.0)
            pepa[unsafe_offset=idx] = Float32(0.0)
        else:
            var p_il = -u0 / u2
            var p_xl = -u1 / u2
            var bx = p_il * scale_il
            var by = p_xl * scale_xl
            var bz = -1.0
            var blen = sqrt(bx * bx + by * by + bz * bz)
            pnai[unsafe_offset=idx] = Float32(bx / blen)
            pnax[unsafe_offset=idx] = Float32(by / blen)
            pnaz[unsafe_offset=idx] = Float32(bz / blen)
            pepa[unsafe_offset=idx] = Float32(ep)

    parallelize(eigen_above, n_vox)

    # Step 3B: Strictly BELOW (anti-causal z' > z) 2-pass vertical smoothing -> T^+ (reusing a_* buffers!)
    _anticausal_vertical_2pass(s_ii, a_ii, n_il, n_xl, n_z, a_decay)
    _anticausal_vertical_2pass(s_xx, a_xx, n_il, n_xl, n_z, a_decay)
    _anticausal_vertical_2pass(s_zz, a_zz, n_il, n_xl, n_z, a_decay)
    _anticausal_vertical_2pass(s_ix, a_ix, n_il, n_xl, n_z, a_decay)
    _anticausal_vertical_2pass(s_iz, a_iz, n_il, n_xl, n_z, a_decay)
    _anticausal_vertical_2pass(s_xz, a_xz, n_il, n_xl, n_z, a_decay)

    var pul = F32Ptr(unsafe_from_address=ul_raw)
    var pang = F32Ptr(unsafe_from_address=out_ang_addr)
    var has_ang = out_ang_addr != 0
    var sin_sat = sin(Float64(sat_deg) * 0.017453292519943295)
    if sin_sat < 0.05:
        sin_sat = 0.05

    def eigen_below_and_score(il: Int) {
        var paii, var paxx, var pazz, var paix, var paiz, var paxz,
        var pnai, var pnax, var pnaz, var pepa, var pzlo, var pzhi, var pul, var pang, var has_ang,
        var n_xl, var n_z, var sil, var ang_sil, var ang_sxl,
        var scale_il, var scale_xl, var sin_sat, var pwr, var energy_floor
    }:
        var base = il * sil
        var tr_row = il * n_xl
        for xl in range(n_xl):
            var off = base + xl * n_z
            var aoff = il * ang_sil + xl * ang_sxl
            var zlo = Int(pzlo[unsafe_offset=tr_row + xl])
            var zhi = Int(pzhi[unsafe_offset=tr_row + xl])
            for z in range(n_z):
                var idx = off + z
                if z < zlo or z > zhi:
                    pul[unsafe_offset=idx] = Float32(0.0)
                    if has_ang:
                        pang[unsafe_offset=aoff + z] = Float32(0.0)
                    continue
                var epa = Float64(pepa[unsafe_offset=idx])
                if epa <= 0.05:
                    pul[unsafe_offset=idx] = Float32(0.0)
                    if has_ang:
                        pang[unsafe_offset=aoff + z] = Float32(0.0)
                    continue
                var u0 = 0.0
                var u1 = 0.0
                var u2 = 1.0
                var e0 = 0.0
                var e1 = 0.0
                var e2 = 0.0
                _jacobi33(
                    Float64(paii[unsafe_offset=idx]),
                    Float64(paix[unsafe_offset=idx]),
                    Float64(paiz[unsafe_offset=idx]),
                    Float64(paxx[unsafe_offset=idx]),
                    Float64(paxz[unsafe_offset=idx]),
                    Float64(pazz[unsafe_offset=idx]),
                    u0, u1, u2, e0, e1, e2,
                )
                var epb = (e0 - e1) / (e0 + 1e-12) if e0 > 1e-12 else 0.0
                if epb < 0.0:
                    epb = 0.0
                elif epb > 1.0:
                    epb = 1.0
                if abs(u2) < 0.15 or epb <= 0.05 or e0 < energy_floor:
                    pul[unsafe_offset=idx] = Float32(0.0)
                    if has_ang:
                        pang[unsafe_offset=aoff + z] = Float32(0.0)
                    continue
                var p_il = -u0 / u2
                var p_xl = -u1 / u2
                var bx = p_il * scale_il
                var by = p_xl * scale_xl
                var bz = -1.0
                var blen = sqrt(bx * bx + by * by + bz * bz)
                var nb_i = bx / blen
                var nb_x = by / blen
                var nb_z = bz / blen

                var dot = abs(
                    Float64(pnai[unsafe_offset=idx]) * nb_i
                    + Float64(pnax[unsafe_offset=idx]) * nb_x
                    + Float64(pnaz[unsafe_offset=idx]) * nb_z
                )
                if dot > 1.0:
                    dot = 1.0
                var theta_rad = acos(dot)
                var theta_deg = theta_rad * 57.29577951308232
                var sin_th = sqrt(1.0 - dot * dot)
                var norm_ang = sin_th / sin_sat
                if norm_ang > 1.0:
                    norm_ang = 1.0
                var ul_val = pow(Float32(norm_ang), pwr) * Float32(sqrt(epa * epb))
                pul[unsafe_offset=idx] = _clamp_f32(ul_val, Float32(0.0), Float32(1.0))
                if has_ang:
                    pang[unsafe_offset=aoff + z] = _clamp_f32(
                        Float32(theta_deg), Float32(0.0), Float32(90.0)
                    )

    parallelize(eigen_below_and_score, n_il)

    # Step 4: Write smooth UL and vertically thinned 1-sample ridge UL_thinned
    var pout_ul = F32Ptr(unsafe_from_address=out_ul_addr)
    var pout_thin = F32Ptr(unsafe_from_address=out_thin_addr)
    var has_thin = out_thin_addr != 0

    def emit_ul_and_thin(il: Int) {
        var pul, var pout_ul, var pout_thin, var has_thin,
        var n_xl, var n_z, var sil, var ul_sil, var ul_sxl, var thin_sil, var thin_sxl
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            var uoff = il * ul_sil + xl * ul_sxl
            var toff = il * thin_sil + xl * thin_sxl
            for z in range(n_z):
                var v = pul[unsafe_offset=off + z]
                pout_ul[unsafe_offset=uoff + z] = v
                if has_thin:
                    if z <= 2 or z >= n_z - 3 or v <= Float32(1e-4):
                        pout_thin[unsafe_offset=toff + z] = Float32(0.0)
                    else:
                        var vm = pul[unsafe_offset=off + z - 1]
                        var vp = pul[unsafe_offset=off + z + 1]
                        var is_peak = v >= vm and v > vp
                        pout_thin[unsafe_offset=toff + z] = v if is_peak else Float32(0.0)

    parallelize(emit_ul_and_thin, n_il)

    c_free_addr(s_ii)
    c_free_addr(s_xx)
    c_free_addr(s_zz)
    c_free_addr(s_ix)
    c_free_addr(s_iz)
    c_free_addr(s_xz)
    c_free_addr(a_ii)
    c_free_addr(a_xx)
    c_free_addr(a_zz)
    c_free_addr(a_ix)
    c_free_addr(a_iz)
    c_free_addr(a_xz)
    c_free_addr(na_i)
    c_free_addr(na_x)
    c_free_addr(na_z)
    c_free_addr(ep_a)
    c_free_addr(ul_raw)
    c_free_addr(z_lo_buf)
    c_free_addr(z_hi_buf)
    return SEIS_OK


# =============================================================================
# 3. Wu & Fomel (2018) Optimal Surface Voting (`fault_osv_3d`)
# =============================================================================


@always_inline
def _sample_trilinear_strided(
    p: F32ConstPtr,
    sil: Int,
    sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    fi: Float32,
    fx: Float32,
    fz: Float32,
) -> Float32:
    if (
        fi < Float32(0.0)
        or fx < Float32(0.0)
        or fz < Float32(0.0)
        or fi > Float32(n_il - 1)
        or fx > Float32(n_xl - 1)
        or fz > Float32(n_z - 1)
    ):
        return Float32(0.0)
    var i0 = Int(fi)
    var x0 = Int(fx)
    var z0 = Int(fz)
    var i1 = i0 + 1 if i0 + 1 < n_il else i0
    var x1 = x0 + 1 if x0 + 1 < n_xl else x0
    var z1 = z0 + 1 if z0 + 1 < n_z else z0
    var di = fi - Float32(i0)
    var dx = fx - Float32(x0)
    var dz = fz - Float32(z0)
    var c00 = p[unsafe_offset=i0 * sil + x0 * sxl + z0] * (Float32(1.0) - dz) + p[unsafe_offset=i0 * sil + x0 * sxl + z1] * dz
    var c01 = p[unsafe_offset=i0 * sil + x1 * sxl + z0] * (Float32(1.0) - dz) + p[unsafe_offset=i0 * sil + x1 * sxl + z1] * dz
    var c10 = p[unsafe_offset=i1 * sil + x0 * sxl + z0] * (Float32(1.0) - dz) + p[unsafe_offset=i1 * sil + x0 * sxl + z1] * dz
    var c11 = p[unsafe_offset=i1 * sil + x1 * sxl + z0] * (Float32(1.0) - dz) + p[unsafe_offset=i1 * sil + x1 * sxl + z1] * dz
    var c0 = c00 * (Float32(1.0) - dx) + c01 * dx
    var c1 = c10 * (Float32(1.0) - dx) + c11 * dx
    return c0 * (Float32(1.0) - di) + c1 * di


@always_inline
def _rhr_strike_diff_deg(a: Float32, b: Float32) -> Float32:
    """Right-hand-rule 360° strike difference (0° = identical, 180° = opposite dip side)."""
    var d = a - b
    while d < Float32(0.0):
        d += Float32(360.0)
    while d >= Float32(360.0):
        d -= Float32(360.0)
    return Float32(360.0) - d if d > Float32(180.0) else d


def fault_osv_3d(
    fl_addr: Int,
    fl_sil: Int,
    fl_sxl: Int,
    st_addr: Int,
    st_sil: Int,
    st_sxl: Int,
    dp_addr: Int,
    dp_sil: Int,
    dp_sxl: Int,
    out_sc_addr: Int,
    sc_sil: Int,
    sc_sxl: Int,
    out_st_addr: Int,
    ost_sil: Int,
    ost_sxl: Int,
    out_dp_addr: Int,
    odp_sil: Int,
    odp_sxl: Int,
    n_il: Int,
    n_xl: Int,
    n_z: Int,
    d_il_m: Float32,
    d_xl_m: Float32,
    dz_m: Float32,
    patch_radius: Int,
    normal_radius: Int,
    seed_min: Float32,
    seed_spacing: Int,
    do_thin: Bool,
    ctx_addr: Int,
) -> Int32:
    """Wu & Fomel (2018) Optimal Surface Voting (OSV) with 360° RHR orientation separation."""
    var n_vox = n_il * n_xl * n_z
    if n_vox <= 0 or fl_addr == 0 or st_addr == 0 or dp_addr == 0 or out_sc_addr == 0:
        return SEIS_ERR_INVALID
    if is_cancelled(ctx_addr):
        return SEIS_ERR_CANCELLED

    var r_sd = _clamp_int(patch_radius, 3, 12)
    var dil_f = _finite_or_zero(d_il_m)
    var dxl_f = _finite_or_zero(d_xl_m)
    var dz_f = _finite_or_zero(dz_m)
    var dz_safe = dz_f if dz_f > Float32(0.5) else Float32(0.5)
    var aniso = _clamp_f32(
        Float32(0.5) * (dil_f + dxl_f) / dz_safe, Float32(1.0), Float32(3.5)
    )
    var r_dip = _clamp_int(Int(Float32(r_sd) * aniso + Float32(0.5)), r_sd, 16)
    var r_n = _clamp_int(normal_radius, 1, 5)
    var s_min = _clamp_f32(seed_min, Float32(0.02), Float32(0.85))
    var s_step = _clamp_int(seed_spacing, 1, 8)
    var ns = 2 * r_sd + 1
    var nd = 2 * r_dip + 1
    var nn = 2 * r_n + 1
    var patch_cells = ns * nd

    var pfl = F32ConstPtr(unsafe_from_address=fl_addr)
    var pst = F32ConstPtr(unsafe_from_address=st_addr)
    var pdp = F32ConstPtr(unsafe_from_address=dp_addr)

    # Step 1: Collect spatially spaced local-max fault seeds (capped at 4096 highest)
    var max_seeds = 4096
    var seed_il = List[Int]()
    var seed_xl = List[Int]()
    var seed_z = List[Int]()
    var seed_fl = List[Float32]()

    # Scan on a strided coarse grid of boxes of side `s_step` and keep the peak in each box
    var bi = 1
    while bi < n_il - 1:
        var bi_end = bi + s_step if bi + s_step < n_il - 1 else n_il - 1
        var bx = 1
        while bx < n_xl - 1:
            var bx_end = bx + s_step if bx + s_step < n_xl - 1 else n_xl - 1
            var bz = 2
            while bz < n_z - 2:
                var bz_end = bz + s_step if bz + s_step < n_z - 2 else n_z - 2
                var best_v = s_min
                var best_i = -1
                var best_x = -1
                var best_z = -1
                for ii in range(bi, bi_end):
                    for xx in range(bx, bx_end):
                        var off = ii * fl_sil + xx * fl_sxl
                        for zz in range(bz, bz_end):
                            var fv = _finite_or_zero(pfl[unsafe_offset=off + zz])
                            if fv > best_v:
                                best_v = fv
                                best_i = ii
                                best_x = xx
                                best_z = zz
                if best_i >= 0:
                    seed_il.append(best_i)
                    seed_xl.append(best_x)
                    seed_z.append(best_z)
                    seed_fl.append(best_v)
                bz += s_step
            bx += s_step
        bi += s_step

    var n_seeds = len(seed_il)
    if n_seeds == 0:
        # Zero outputs cleanly
        var psc = F32Ptr(unsafe_from_address=out_sc_addr)
        var post = F32Ptr(unsafe_from_address=out_st_addr)
        var podp = F32Ptr(unsafe_from_address=out_dp_addr)
        for il in range(n_il):
            for xl in range(n_xl):
                for z in range(n_z):
                    psc[unsafe_offset=il * sc_sil + xl * sc_sxl + z] = Float32(0.0)
                    if out_st_addr != 0:
                        post[unsafe_offset=il * ost_sil + xl * ost_sxl + z] = _finite_or_zero(
                            pst[unsafe_offset=il * st_sil + xl * st_sxl + z]
                        )
                    if out_dp_addr != 0:
                        podp[unsafe_offset=il * odp_sil + xl * odp_sxl + z] = _finite_or_zero(
                            pdp[unsafe_offset=il * dp_sil + xl * dp_sxl + z]
                        )
        return SEIS_OK

    # Keep top `max_seeds` if very dense (simple threshold tightening if exceeded)
    var use_il = List[Int]()
    var use_xl = List[Int]()
    var use_z = List[Int]()
    if n_seeds <= max_seeds:
        for k in range(n_seeds):
            use_il.append(seed_il[k])
            use_xl.append(seed_xl[k])
            use_z.append(seed_z[k])
    else:
        # Compute descending order stride / threshold to cap at max_seeds
        var stride_sel = (n_seeds + max_seeds - 1) // max_seeds
        var k = 0
        while k < n_seeds and len(use_il) < max_seeds:
            use_il.append(seed_il[k])
            use_xl.append(seed_xl[k])
            use_z.append(seed_z[k])
            k += stride_sel
    var m_seeds = len(use_il)

    # Pack seed arrays into flat C buffers for safe capture in `parallelize`
    var s_il_buf = c_alloc_i32(m_seeds)
    var s_xl_buf = c_alloc_i32(m_seeds)
    var s_z_buf = c_alloc_i32(m_seeds)
    # Per-seed voted cell arrays (m_seeds * patch_cells): continuous (fi, fx, fz) + vote weight
    var total_votes = m_seeds * patch_cells
    var v_fi_buf = c_alloc_f32(total_votes)
    var v_fx_buf = c_alloc_f32(total_votes)
    var v_fz_buf = c_alloc_f32(total_votes)
    var v_w_buf = c_alloc_f32(total_votes)
    var v_cphi_buf = c_alloc_f32(m_seeds)
    var v_sphi_buf = c_alloc_f32(m_seeds)
    var v_dip_buf = c_alloc_f32(m_seeds)

    var votes_acc = c_alloc_f32(n_vox)
    var cphi_acc = c_alloc_f32(n_vox)
    var sphi_acc = c_alloc_f32(n_vox)
    var dip_acc = c_alloc_f32(n_vox)

    if (
        s_il_buf == 0 or s_xl_buf == 0 or s_z_buf == 0
        or v_fi_buf == 0 or v_fx_buf == 0 or v_fz_buf == 0 or v_w_buf == 0
        or v_cphi_buf == 0 or v_sphi_buf == 0 or v_dip_buf == 0
        or votes_acc == 0 or cphi_acc == 0 or sphi_acc == 0 or dip_acc == 0
    ):
        c_free_addr(s_il_buf)
        c_free_addr(s_xl_buf)
        c_free_addr(s_z_buf)
        c_free_addr(v_fi_buf)
        c_free_addr(v_fx_buf)
        c_free_addr(v_fz_buf)
        c_free_addr(v_w_buf)
        c_free_addr(v_cphi_buf)
        c_free_addr(v_sphi_buf)
        c_free_addr(v_dip_buf)
        c_free_addr(votes_acc)
        c_free_addr(cphi_acc)
        c_free_addr(sphi_acc)
        c_free_addr(dip_acc)
        return SEIS_ERR_RUNTIME

    var psi = I32Ptr(unsafe_from_address=s_il_buf)
    var psx = I32Ptr(unsafe_from_address=s_xl_buf)
    var psz = I32Ptr(unsafe_from_address=s_z_buf)
    for k in range(m_seeds):
        psi[unsafe_offset=k] = Int32(use_il[k])
        psx[unsafe_offset=k] = Int32(use_xl[k])
        psz[unsafe_offset=k] = Int32(use_z[k])

    var pv_fi = F32Ptr(unsafe_from_address=v_fi_buf)
    var pv_fx = F32Ptr(unsafe_from_address=v_fx_buf)
    var pv_fz = F32Ptr(unsafe_from_address=v_fz_buf)
    var pv_w = F32Ptr(unsafe_from_address=v_w_buf)
    var pv_cp = F32Ptr(unsafe_from_address=v_cphi_buf)
    var pv_sp = F32Ptr(unsafe_from_address=v_sphi_buf)
    var pv_dp = F32Ptr(unsafe_from_address=v_dip_buf)
    var sil = n_xl * n_z

    # Step 2: Parallel Optimal Surface Extraction around every seed (100% race-free!)
    def extract_seed_surface(seed_k: Int) {
        var psi, var psx, var psz, var pfl, var pst, var pdp,
        var pv_fi, var pv_fx, var pv_fz, var pv_w, var pv_cp, var pv_sp, var pv_dp,
        var fl_sil, var fl_sxl, var st_sil, var st_sxl, var dp_sil, var dp_sxl,
        var n_il, var n_xl, var n_z,
        var r_sd, var r_dip, var r_n, var ns, var nd, var nn, var patch_cells, var ctx_addr
    }:
        if (seed_k & 31) == 0 and is_cancelled(ctx_addr):
            return
        var i0 = Int(psi[unsafe_offset=seed_k])
        var x0 = Int(psx[unsafe_offset=seed_k])
        var z0 = Int(psz[unsafe_offset=seed_k])
        var phi_deg = _finite_or_zero(pst[unsafe_offset=i0 * st_sil + x0 * st_sxl + z0])
        var theta_deg = _clamp_f32(
            _finite_or_zero(pdp[unsafe_offset=i0 * dp_sil + x0 * dp_sxl + z0]),
            Float32(15.0),
            Float32(90.0),
        )
        var phi = phi_deg * DEG2RAD_F32
        var theta = theta_deg * DEG2RAD_F32
        var cphi = cos(phi)
        var sphi = sin(phi)
        var cth = cos(theta)
        var sth = sin(theta)

        pv_cp[unsafe_offset=seed_k] = cphi
        pv_sp[unsafe_offset=seed_k] = sphi
        pv_dp[unsafe_offset=seed_k] = theta_deg

        # Right-hand-rule fault frame matching FaultLikelihoodKernel:
        # us = [cos(phi), sin(phi), 0]
        # ud = [-sin(phi)*cos(theta), cos(phi)*cos(theta), sin(theta)]
        # un = [-sin(phi)*sin(theta), cos(phi)*sin(theta), -cos(theta)]
        var us0 = cphi
        var us1 = sphi
        var ud0 = -sphi * cth
        var ud1 = cphi * cth
        var ud2 = sth
        var un0 = -sphi * sth
        var un1 = cphi * sth
        var un2 = -cth

        # Local subvolume L[s, d, n] (ns * nd * nn)
        var n_sub = ns * nd * nn
        var L = List[Float32](length=n_sub, fill=Float32(0.0))
        var E1 = List[Float32](length=n_sub, fill=Float32(0.0))
        var E2 = List[Float32](length=n_sub, fill=Float32(0.0))

        for s_i in range(ns):
            var s = Float32(s_i - r_sd)
            for d_i in range(nd):
                var d = Float32(d_i - r_dip)
                var base_i = Float32(i0) + s * us0 + d * ud0
                var base_x = Float32(x0) + s * us1 + d * ud1
                var base_z = Float32(z0) + d * ud2
                var sd_off = (s_i * nd + d_i) * nn
                for n_i in range(nn):
                    var nv = Float32(n_i - r_n)
                    var fi = base_i + nv * un0
                    var fx = base_x + nv * un1
                    var fz = base_z + nv * un2
                    var fv = _sample_trilinear_strided(
                        pfl, fl_sil, fl_sxl, n_il, n_xl, n_z, fi, fx, fz
                    )
                    if fv > Float32(1e-4):
                        var qi = _clamp_int(Int(fi + Float32(0.5)), 0, n_il - 1)
                        var qx = _clamp_int(Int(fx + Float32(0.5)), 0, n_xl - 1)
                        var qz = _clamp_int(Int(fz + Float32(0.5)), 0, n_z - 1)
                        var q_st = _finite_or_zero(
                            pst[unsafe_offset=qi * st_sil + qx * st_sxl + qz]
                        )
                        var q_dp = _finite_or_zero(
                            pdp[unsafe_offset=qi * dp_sil + qx * dp_sxl + qz]
                        )
                        var d_st = _rhr_strike_diff_deg(q_st, phi_deg)
                        var d_dp = abs(q_dp - theta_deg)
                        if d_st < Float32(60.0) and d_dp < Float32(40.0):
                            var cs = cos(d_st * DEG2RAD_F32 * Float32(1.5))
                            var cd = cos(d_dp * DEG2RAD_F32 * Float32(2.0))
                            if cs < Float32(0.0):
                                cs = Float32(0.0)
                            if cd < Float32(0.0):
                                cd = Float32(0.0)
                            fv *= cs * cs * cd * cd
                        else:
                            fv = Float32(0.0)
                    # Tiny center-plane tie-breaker so bridging empty holes stays planar
                    var tie = Float32(1e-4) * (Float32(1.0) - abs(nv) / Float32(r_n + 1))
                    L[sd_off + n_i] = fv + tie

        # Pass A: 1D forward + backward DP accumulation along dip `d` (|Δn| <= 1)
        var fwd = List[Float32](length=nd * nn, fill=Float32(0.0))
        var bwd = List[Float32](length=nd * nn, fill=Float32(0.0))
        for s_i in range(ns):
            var s_off = s_i * nd * nn
            for n_i in range(nn):
                fwd[n_i] = L[s_off + n_i]
            for d_i in range(1, nd):
                var d_off = d_i * nn
                var dp_off = (d_i - 1) * nn
                for n_i in range(nn):
                    var best = fwd[dp_off + n_i]
                    if n_i > 0 and fwd[dp_off + n_i - 1] > best:
                        best = fwd[dp_off + n_i - 1]
                    if n_i + 1 < nn and fwd[dp_off + n_i + 1] > best:
                        best = fwd[dp_off + n_i + 1]
                    fwd[d_off + n_i] = L[s_off + d_off + n_i] + best
            var last_d = (nd - 1) * nn
            for n_i in range(nn):
                bwd[last_d + n_i] = L[s_off + last_d + n_i]
            var d_i = nd - 2
            while d_i >= 0:
                var d_off = d_i * nn
                var dn_off = (d_i + 1) * nn
                for n_i in range(nn):
                    var best = bwd[dn_off + n_i]
                    if n_i > 0 and bwd[dn_off + n_i - 1] > best:
                        best = bwd[dn_off + n_i - 1]
                    if n_i + 1 < nn and bwd[dn_off + n_i + 1] > best:
                        best = bwd[dn_off + n_i + 1]
                    bwd[d_off + n_i] = L[s_off + d_off + n_i] + best
                d_i -= 1
            for d_i2 in range(nd):
                var d_off = d_i2 * nn
                for n_i in range(nn):
                    E1[s_off + d_off + n_i] = (
                        fwd[d_off + n_i] + bwd[d_off + n_i] - L[s_off + d_off + n_i]
                    )

        # Pass B: 1D forward + backward DP accumulation along strike `s` (|Δn| <= 1)
        var sfwd = List[Float32](length=ns * nn, fill=Float32(0.0))
        var sbwd = List[Float32](length=ns * nn, fill=Float32(0.0))
        for d_i in range(nd):
            for n_i in range(nn):
                sfwd[n_i] = E1[d_i * nn + n_i]
            for s_i in range(1, ns):
                var s_off = s_i * nn
                var sp_off = (s_i - 1) * nn
                for n_i in range(nn):
                    var best = sfwd[sp_off + n_i]
                    if n_i > 0 and sfwd[sp_off + n_i - 1] > best:
                        best = sfwd[sp_off + n_i - 1]
                    if n_i + 1 < nn and sfwd[sp_off + n_i + 1] > best:
                        best = sfwd[sp_off + n_i + 1]
                    sfwd[s_off + n_i] = E1[(s_i * nd + d_i) * nn + n_i] + best
            var last_s = (ns - 1) * nn
            for n_i in range(nn):
                sbwd[last_s + n_i] = E1[((ns - 1) * nd + d_i) * nn + n_i]
            var s_i = ns - 2
            while s_i >= 0:
                var s_off = s_i * nn
                var sn_off = (s_i + 1) * nn
                for n_i in range(nn):
                    var best = sbwd[sn_off + n_i]
                    if n_i > 0 and sbwd[sn_off + n_i - 1] > best:
                        best = sbwd[sn_off + n_i - 1]
                    if n_i + 1 < nn and sbwd[sn_off + n_i + 1] > best:
                        best = sbwd[sn_off + n_i + 1]
                    sbwd[s_off + n_i] = E1[(s_i * nd + d_i) * nn + n_i] + best
                s_i -= 1
            for s_i2 in range(ns):
                var s_off = s_i2 * nn
                var e_off = (s_i2 * nd + d_i) * nn
                for n_i in range(nn):
                    E2[e_off + n_i] = sfwd[s_off + n_i] + sbwd[s_off + n_i] - E1[e_off + n_i]

        # Extract optimal surface n*(s, d) anchored at center (r_sd, r_dip) -> r_n
        var n_star = List[Int](length=patch_cells, fill=r_n)
        # Center dip line (s = r_sd) outward from d = r_dip in +d and -d
        var cur_n = r_n
        for d_i in range(r_dip + 1, nd):
            var e_off = (r_sd * nd + d_i) * nn
            var bn = cur_n
            var bv = E2[e_off + cur_n]
            if cur_n > 0 and E2[e_off + cur_n - 1] > bv:
                bv = E2[e_off + cur_n - 1]
                bn = cur_n - 1
            if cur_n + 1 < nn and E2[e_off + cur_n + 1] > bv:
                bn = cur_n + 1
            n_star[r_sd * nd + d_i] = bn
            cur_n = bn
        cur_n = r_n
        var d_back = r_dip - 1
        while d_back >= 0:
            var e_off = (r_sd * nd + d_back) * nn
            var bn = cur_n
            var bv = E2[e_off + cur_n]
            if cur_n > 0 and E2[e_off + cur_n - 1] > bv:
                bv = E2[e_off + cur_n - 1]
                bn = cur_n - 1
            if cur_n + 1 < nn and E2[e_off + cur_n + 1] > bv:
                bn = cur_n + 1
            n_star[r_sd * nd + d_back] = bn
            cur_n = bn
            d_back -= 1

        # Outward along +s and -s for every d row
        for d_i in range(nd):
            cur_n = n_star[r_sd * nd + d_i]
            for s_i in range(r_sd + 1, ns):
                var e_off = (s_i * nd + d_i) * nn
                var bn = cur_n
                var bv = E2[e_off + cur_n]
                if cur_n > 0 and E2[e_off + cur_n - 1] > bv:
                    bv = E2[e_off + cur_n - 1]
                    bn = cur_n - 1
                if cur_n + 1 < nn and E2[e_off + cur_n + 1] > bv:
                    bn = cur_n + 1
                n_star[s_i * nd + d_i] = bn
                cur_n = bn
            cur_n = n_star[r_sd * nd + d_i]
            var s_back = r_sd - 1
            while s_back >= 0:
                var e_off = (s_back * nd + d_i) * nn
                var bn = cur_n
                var bv = E2[e_off + cur_n]
                if cur_n > 0 and E2[e_off + cur_n - 1] > bv:
                    bv = E2[e_off + cur_n - 1]
                    bn = cur_n - 1
                if cur_n + 1 < nn and E2[e_off + cur_n + 1] > bv:
                    bn = cur_n + 1
                n_star[s_back * nd + d_i] = bn
                cur_n = bn
                s_back -= 1

        # Compute mean surface likelihood along n*(s, d) (suppresses isolated noise seeds!)
        var q_sum = Float32(0.0)
        for c in range(patch_cells):
            var lval = L[c * nn + n_star[c]] - Float32(1e-4)
            if lval > Float32(0.0):
                q_sum += lval
        var q_surf = q_sum / Float32(patch_cells)

        var out_base = seed_k * patch_cells
        if q_surf < Float32(0.03):
            for c in range(patch_cells):
                pv_w[unsafe_offset=out_base + c] = Float32(0.0)
            return

        # Record continuous radial-tapered surface votes for anti-aliased trilinear splatting
        var inv_2r_s2 = Float32(-0.5) / Float32(r_sd * r_sd)
        var inv_2r_d2 = Float32(-0.5) / Float32(r_dip * r_dip)
        for s_i in range(ns):
            var s = Float32(s_i - r_sd)
            for d_i in range(nd):
                var d = Float32(d_i - r_dip)
                var c = s_i * nd + d_i
                var nv = Float32(n_star[c] - r_n)
                var fi = Float32(i0) + s * us0 + d * ud0 + nv * un0
                var fx = Float32(x0) + s * us1 + d * ud1 + nv * un1
                var fz = Float32(z0) + d * ud2 + nv * un2
                if (
                    fi >= Float32(0.0)
                    and fi <= Float32(n_il - 1)
                    and fx >= Float32(0.0)
                    and fx <= Float32(n_xl - 1)
                    and fz >= Float32(0.0)
                    and fz <= Float32(n_z - 1)
                ):
                    var taper = exp(s * s * inv_2r_s2 + d * d * inv_2r_d2)
                    pv_fi[unsafe_offset=out_base + c] = fi
                    pv_fx[unsafe_offset=out_base + c] = fx
                    pv_fz[unsafe_offset=out_base + c] = fz
                    pv_w[unsafe_offset=out_base + c] = q_surf * taper
                else:
                    pv_w[unsafe_offset=out_base + c] = Float32(0.0)

    parallelize(extract_seed_surface, m_seeds)
    if is_cancelled(ctx_addr):
        c_free_addr(s_il_buf)
        c_free_addr(s_xl_buf)
        c_free_addr(s_z_buf)
        c_free_addr(v_fi_buf)
        c_free_addr(v_fx_buf)
        c_free_addr(v_fz_buf)
        c_free_addr(v_w_buf)
        c_free_addr(v_cphi_buf)
        c_free_addr(v_sphi_buf)
        c_free_addr(v_dip_buf)
        c_free_addr(votes_acc)
        c_free_addr(cphi_acc)
        c_free_addr(sphi_acc)
        c_free_addr(dip_acc)
        return SEIS_ERR_CANCELLED

    # Step 3: Anti-aliased trilinear deterministic scatter into global vote + orientation accumulators
    var pva = F32Ptr(unsafe_from_address=votes_acc)
    var pca = F32Ptr(unsafe_from_address=cphi_acc)
    var psa = F32Ptr(unsafe_from_address=sphi_acc)
    var pda = F32Ptr(unsafe_from_address=dip_acc)

    for seed_k in range(m_seeds):
        var cp = pv_cp[unsafe_offset=seed_k]
        var sp = pv_sp[unsafe_offset=seed_k]
        var dp = pv_dp[unsafe_offset=seed_k]
        var base = seed_k * patch_cells
        for c in range(patch_cells):
            var w = pv_w[unsafe_offset=base + c]
            if w <= Float32(0.0):
                continue
            var fi = pv_fi[unsafe_offset=base + c]
            var fx = pv_fx[unsafe_offset=base + c]
            var fz = pv_fz[unsafe_offset=base + c]
            var i0 = Int(fi)
            var x0 = Int(fx)
            var z0 = Int(fz)
            var i1 = i0 + 1 if i0 + 1 < n_il else i0
            var x1 = x0 + 1 if x0 + 1 < n_xl else x0
            var z1 = z0 + 1 if z0 + 1 < n_z else z0
            var di = fi - Float32(i0)
            var dx = fx - Float32(x0)
            var dz = fz - Float32(z0)
            var omi = Float32(1.0) - di
            var omx = Float32(1.0) - dx
            var omz = Float32(1.0) - dz
            var w000 = w * omi * omx * omz
            var w001 = w * omi * omx * dz
            var w010 = w * omi * dx * omz
            var w011 = w * omi * dx * dz
            var w100 = w * di * omx * omz
            var w101 = w * di * omx * dz
            var w110 = w * di * dx * omz
            var w111 = w * di * dx * dz
            var v000 = i0 * sil + x0 * n_z + z0
            var v001 = i0 * sil + x0 * n_z + z1
            var v010 = i0 * sil + x1 * n_z + z0
            var v011 = i0 * sil + x1 * n_z + z1
            var v100 = i1 * sil + x0 * n_z + z0
            var v101 = i1 * sil + x0 * n_z + z1
            var v110 = i1 * sil + x1 * n_z + z0
            var v111 = i1 * sil + x1 * n_z + z1
            pva[unsafe_offset=v000] += w000
            pca[unsafe_offset=v000] += w000 * cp
            psa[unsafe_offset=v000] += w000 * sp
            pda[unsafe_offset=v000] += w000 * dp
            pva[unsafe_offset=v001] += w001
            pca[unsafe_offset=v001] += w001 * cp
            psa[unsafe_offset=v001] += w001 * sp
            pda[unsafe_offset=v001] += w001 * dp
            pva[unsafe_offset=v010] += w010
            pca[unsafe_offset=v010] += w010 * cp
            psa[unsafe_offset=v010] += w010 * sp
            pda[unsafe_offset=v010] += w010 * dp
            pva[unsafe_offset=v011] += w011
            pca[unsafe_offset=v011] += w011 * cp
            psa[unsafe_offset=v011] += w011 * sp
            pda[unsafe_offset=v011] += w011 * dp
            pva[unsafe_offset=v100] += w100
            pca[unsafe_offset=v100] += w100 * cp
            psa[unsafe_offset=v100] += w100 * sp
            pda[unsafe_offset=v100] += w100 * dp
            pva[unsafe_offset=v101] += w101
            pca[unsafe_offset=v101] += w101 * cp
            psa[unsafe_offset=v101] += w101 * sp
            pda[unsafe_offset=v101] += w101 * dp
            pva[unsafe_offset=v110] += w110
            pca[unsafe_offset=v110] += w110 * cp
            psa[unsafe_offset=v110] += w110 * sp
            pda[unsafe_offset=v110] += w110 * dp
            pva[unsafe_offset=v111] += w111
            pca[unsafe_offset=v111] += w111 * cp
            psa[unsafe_offset=v111] += w111 * sp
            pda[unsafe_offset=v111] += w111 * dp

    # Normalize votes to [0, 1] and extract circular-mean refined strike [0, 360) & dip
    var max_v = Float32(0.0)
    for i in range(n_vox):
        if pva[unsafe_offset=i] > max_v:
            max_v = pva[unsafe_offset=i]
    var inv_max = Float32(1.0) / max_v if max_v > Float32(1e-6) else Float32(0.0)

    var psc = F32Ptr(unsafe_from_address=out_sc_addr)
    var post = F32Ptr(unsafe_from_address=out_st_addr)
    var podp = F32Ptr(unsafe_from_address=out_dp_addr)
    var has_ost = out_st_addr != 0
    var has_odp = out_dp_addr != 0

    def norm_and_orient(il: Int) {
        var pva, var pca, var psa, var pda, var pst, var pdp,
        var post, var podp, var has_ost, var has_odp,
        var n_xl, var n_z, var sil, var st_sil, var st_sxl, var dp_sil, var dp_sxl,
        var ost_sil, var ost_sxl, var odp_sil, var odp_sxl, var inv_max
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            for z in range(n_z):
                var idx = off + z
                var v = pva[unsafe_offset=idx]
                pva[unsafe_offset=idx] = _clamp_f32(v * inv_max, Float32(0.0), Float32(1.0))
                if v > Float32(1e-6):
                    var ang = atan2(Float64(psa[unsafe_offset=idx]), Float64(pca[unsafe_offset=idx])) * 57.29577951308232
                    if ang < 0.0:
                        ang += 360.0
                    var st_out = Float32(ang)
                    var dp_out = _clamp_f32(pda[unsafe_offset=idx] / v, Float32(15.0), Float32(90.0))
                    if has_ost:
                        post[unsafe_offset=il * ost_sil + xl * ost_sxl + z] = st_out
                    if has_odp:
                        podp[unsafe_offset=il * odp_sil + xl * odp_sxl + z] = dp_out
                else:
                    if has_ost:
                        post[unsafe_offset=il * ost_sil + xl * ost_sxl + z] = _finite_or_zero(
                            pst[unsafe_offset=il * st_sil + xl * st_sxl + z]
                        )
                    if has_odp:
                        podp[unsafe_offset=il * odp_sil + xl * odp_sxl + z] = _finite_or_zero(
                            pdp[unsafe_offset=il * dp_sil + xl * dp_sxl + z]
                        )

    parallelize(norm_and_orient, n_il)

    # Step 4: Optional 3D oriented normal non-maximum thinning -> `out_sc_addr`
    var pva_const = F32ConstPtr(unsafe_from_address=votes_acc)
    var post_const = F32ConstPtr(unsafe_from_address=out_st_addr)
    var podp_const = F32ConstPtr(unsafe_from_address=out_dp_addr)

    def write_or_thin(il: Int) {
        var pva_const, var psc, var post_const, var podp_const, var pst, var pdp,
        var has_ost, var has_odp, var do_thin,
        var n_il, var n_xl, var n_z, var sil,
        var sc_sil, var sc_sxl, var ost_sil, var ost_sxl, var odp_sil, var odp_sxl,
        var st_sil, var st_sxl, var dp_sil, var dp_sxl
    }:
        var base = il * sil
        for xl in range(n_xl):
            var off = base + xl * n_z
            for z in range(n_z):
                var v = pva_const[unsafe_offset=off + z]
                if not do_thin or v <= Float32(1e-4):
                    psc[unsafe_offset=il * sc_sil + xl * sc_sxl + z] = v
                else:
                    var phi_d = post_const[unsafe_offset=il * ost_sil + xl * ost_sxl + z] if has_ost else pst[unsafe_offset=il * st_sil + xl * st_sxl + z]
                    var dip_d = podp_const[unsafe_offset=il * odp_sil + xl * odp_sxl + z] if has_odp else pdp[unsafe_offset=il * dp_sil + xl * dp_sxl + z]
                    var phi = phi_d * DEG2RAD_F32
                    var theta = dip_d * DEG2RAD_F32
                    var un0 = -sin(phi) * sin(theta)
                    var un1 = cos(phi) * sin(theta)
                    var un2 = -cos(theta)
                    var vp = _sample_trilinear_strided(
                        pva_const, sil, n_z, n_il, n_xl, n_z,
                        Float32(il) + un0, Float32(xl) + un1, Float32(z) + un2,
                    )
                    var vm = _sample_trilinear_strided(
                        pva_const, sil, n_z, n_il, n_xl, n_z,
                        Float32(il) - un0, Float32(xl) - un1, Float32(z) - un2,
                    )
                    psc[unsafe_offset=il * sc_sil + xl * sc_sxl + z] = (
                        v if (v >= vp and v >= vm) else Float32(0.0)
                    )

    parallelize(write_or_thin, n_il)

    c_free_addr(s_il_buf)
    c_free_addr(s_xl_buf)
    c_free_addr(s_z_buf)
    c_free_addr(v_fi_buf)
    c_free_addr(v_fx_buf)
    c_free_addr(v_fz_buf)
    c_free_addr(v_w_buf)
    c_free_addr(v_cphi_buf)
    c_free_addr(v_sphi_buf)
    c_free_addr(v_dip_buf)
    c_free_addr(votes_acc)
    c_free_addr(cphi_acc)
    c_free_addr(sphi_acc)
    c_free_addr(dip_acc)
    return SEIS_OK
