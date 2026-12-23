// Cross-platform WGSL Compute Shaders for 3D Seismic Attributes (Vulkan / DX12 / Metal)
// Operates directly on contiguous [il][xl][z] f32 storage buffers with zero per-voxel
// transcendental recomputation (compile-time Hilbert FIR + CPU-precomputed Gabor wavelet table).

struct ComputeParams {
    n_il: u32,
    n_xl: u32,
    n_z: u32,
    param_u0: u32,     // half_window (RMS / Similarity) or wavelet half_len (GSD)
    param_u1: u32,     // packed (il_stepout | (xl_stepout << 16)) for Similarity
    param_f0: f32,     // dt_ms (Sweetness / GSD)
    param_f1: f32,     // reserved / freq_hz
    param_f2: f32,     // reserved / cycles
};

@group(0) @binding(0) var<uniform> u_p: ComputeParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
// Precomputed (w_cos, w_sin) complex wavelet table uploaded once per GSD dispatch.
@group(0) @binding(3) var<storage, read> wavelet: array<vec2<f32>>;

const PI: f32 = 3.141592653589793;

// Compile-time exact 31-tap Blackman-windowed Hilbert FIR odd coefficients for k = 1, 3, ..., 15:
// h[k] = (2 / (pi * k)) * (0.42 - 0.50 * cos(2*pi*(k+15)/30) + 0.08 * cos(4*pi*(k+15)/30))
const HILBERT_COEFFS: array<f32, 8> = array<f32, 8>(
    0.62903285,
    0.18151520,
    0.08023751,
    0.03693910,
    0.01564112,
    0.00537230,
    0.00110567,
    0.00000000,
);

fn total_voxels() -> u32 {
    return u_p.n_il * u_p.n_xl * u_p.n_z;
}

fn flat_tid(gid: vec3<u32>, num_wg: vec3<u32>) -> u32 {
    return gid.y * (num_wg.x * 64u) + gid.x;
}

fn idx3(il: u32, xl: u32, z: u32) -> u32 {
    return (il * u_p.n_xl + xl) * u_p.n_z + z;
}

fn hilbert_imag_at(trace_base: u32, z: i32, nz_i: i32) -> f32 {
    var imag = 0.0;
    for (var j = 0u; j < 7u; j = j + 1u) {
        let k = i32(j * 2u + 1u);
        let zm = clamp(z - k, 0, nz_i - 1);
        let zp = clamp(z + k, 0, nz_i - 1);
        imag = imag + HILBERT_COEFFS[j] * (src[trace_base + u32(zm)] - src[trace_base + u32(zp)]);
    }
    return imag;
}

fn wrap_pi(angle: f32) -> f32 {
    var a = angle;
    if (a > PI) {
        a = a - 2.0 * PI;
    } else if (a < -PI) {
        a = a + 2.0 * PI;
    }
    return a;
}

// ============================================================================
// 1. Sliding-Window RMS Energy
// ============================================================================
@compute @workgroup_size(64)
fn cs_rms(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let trace_base = (tid / nz) * nz;
    let z = tid - trace_base;
    let hw = i32(max(u_p.param_u0, 1u));
    let z_lo = max(i32(z) - hw, 0);
    let z_hi = min(i32(z) + hw, i32(nz) - 1);
    var sum_sq = 0.0;
    var cnt = 0.0;
    for (var k = z_lo; k <= z_hi; k = k + 1) {
        let v = src[trace_base + u32(k)];
        sum_sq = sum_sq + v * v;
        cnt = cnt + 1.0;
    }
    dst[tid] = sqrt(sum_sq / max(cnt, 1.0));
}

// ============================================================================
// 2. Analytic Hilbert Envelope (Compile-time 31-tap Blackman FIR Hilbert)
// ============================================================================
@compute @workgroup_size(64)
fn cs_envelope(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let trace_base = (tid / nz) * nz;
    let z = i32(tid - trace_base);
    let x0 = src[tid];
    let imag = hilbert_imag_at(trace_base, z, i32(nz));
    dst[tid] = sqrt(x0 * x0 + imag * imag);
}

// ============================================================================
// 3. 3D Multi-Trace Waveform Similarity (Exact Min Symmetric-Pair Metric)
// ============================================================================
fn pair_similarity(
    il0: i32,
    xl0: i32,
    il1: i32,
    xl1: i32,
    z_lo: i32,
    z_hi: i32,
) -> f32 {
    if (il0 == il1 && xl0 == xl1) {
        return 1.0;
    }
    let base_a = idx3(u32(il0), u32(xl0), 0u);
    let base_b = idx3(u32(il1), u32(xl1), 0u);
    var diff_sq = 0.0;
    var a_sq = 0.0;
    var b_sq = 0.0;
    for (var k = z_lo; k <= z_hi; k = k + 1) {
        let va = src[base_a + u32(k)];
        let vb = src[base_b + u32(k)];
        let d = va - vb;
        diff_sq = diff_sq + d * d;
        a_sq = a_sq + va * va;
        b_sq = b_sq + vb * vb;
    }
    let denom = sqrt(a_sq) + sqrt(b_sq);
    if (denom > 1e-6) {
        return clamp(1.0 - sqrt(diff_sq) / denom, 0.0, 1.0);
    }
    return 1.0;
}

@compute @workgroup_size(64)
fn cs_similarity(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let nxl = u_p.n_xl;
    let n_il_u = u_p.n_il;

    let trc_idx = tid / nz;
    let z = i32(tid - trc_idx * nz);
    let il = i32(trc_idx / nxl);
    let xl = i32(trc_idx - u32(il) * nxl);

    let hw = i32(max(u_p.param_u0, 1u));
    let dil = i32(max(u_p.param_u1 & 0xFFFFu, 1u));
    let dxl = i32(max((u_p.param_u1 >> 16u) & 0xFFFFu, 1u));

    let z_lo = max(z - hw, 0);
    let z_hi = min(z + hw, i32(nz) - 1);
    let max_il = i32(n_il_u) - 1;
    let max_xl = i32(nxl) - 1;

    let i_m = clamp(il - dil, 0, max_il);
    let i_p = clamp(il + dil, 0, max_il);
    let x_m = clamp(xl - dxl, 0, max_xl);
    let x_p = clamp(xl + dxl, 0, max_xl);

    var min_sim = 1.0;
    min_sim = min(min_sim, pair_similarity(i_m, xl, i_p, xl, z_lo, z_hi));
    min_sim = min(min_sim, pair_similarity(il, x_m, il, x_p, z_lo, z_hi));
    min_sim = min(min_sim, pair_similarity(i_m, x_m, i_p, x_p, z_lo, z_hi));
    min_sim = min(min_sim, pair_similarity(i_m, x_p, i_p, x_m, z_lo, z_hi));
    dst[tid] = min_sim;
}

// ============================================================================
// 4. Gabor / Morlet Spectral Decomposition (Precomputed Wavelet Table — Zero Per-Voxel Trig!)
// ============================================================================
@compute @workgroup_size(64)
fn cs_gsd(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let trace_base = (tid / nz) * nz;
    let z = i32(tid - trace_base);
    let nz_i = i32(nz);
    let half_len = i32(u_p.param_u0);
    let w_len = 2 * half_len + 1;

    let k_start = max(half_len - z, 0);
    let k_end = min(w_len, nz_i + half_len - z);

    var re = 0.0;
    var im = 0.0;
    for (var k = k_start; k < k_end; k = k + 1) {
        let s_idx = z + k - half_len;
        let v = src[trace_base + u32(s_idx)];
        let w = wavelet[u32(k)];
        re = re + v * w.x;
        im = im + v * w.y;
    }
    dst[tid] = sqrt(re * re + im * im);
}

// ============================================================================
// 5. Normalized 3D Sobel Edge Filter (Exact Match to CPU `compute_sobel_3d`)
// ============================================================================
@compute @workgroup_size(64)
fn cs_sobel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let nxl = u_p.n_xl;
    let n_il_u = u_p.n_il;

    let trc_idx = tid / nz;
    let z = i32(tid - trc_idx * nz);
    let il = i32(trc_idx / nxl);
    let xl = i32(trc_idx - u32(il) * nxl);

    let max_il = i32(n_il_u) - 1;
    let max_xl = i32(nxl) - 1;
    let max_z = i32(nz) - 1;
    let hw = i32(min(u_p.param_u0, 16u));

    let im = u32(clamp(il - 1, 0, max_il));
    let ic = u32(il);
    let ip = u32(clamp(il + 1, 0, max_il));
    let xm = u32(clamp(xl - 1, 0, max_xl));
    let xc = u32(xl);
    let xp = u32(clamp(xl + 1, 0, max_xl));

    let b_mm = idx3(im, xm, 0u);
    let b_m0 = idx3(im, xc, 0u);
    let b_mp = idx3(im, xp, 0u);
    let b_0m = idx3(ic, xm, 0u);
    let b_00 = idx3(ic, xc, 0u);
    let b_0p = idx3(ic, xp, 0u);
    let b_pm = idx3(ip, xm, 0u);
    let b_p0 = idx3(ip, xc, 0u);
    let b_pp = idx3(ip, xp, 0u);

    let z_lo = max(z - hw, 0);
    let z_hi = min(z + hw, max_z);
    var sum_g = 0.0;
    var sum_e = 0.0;
    for (var k = z_lo; k <= z_hi; k = k + 1) {
        let ku = u32(k);
        let v_mm = src[b_mm + ku];
        let v_m0 = src[b_m0 + ku];
        let v_mp = src[b_mp + ku];
        let v_0m = src[b_0m + ku];
        let v_00 = src[b_00 + ku];
        let v_0p = src[b_0p + ku];
        let v_pm = src[b_pm + ku];
        let v_p0 = src[b_p0 + ku];
        let v_pp = src[b_pp + ku];

        let g_il = (v_pm + 2.0 * v_p0 + v_pp) - (v_mm + 2.0 * v_m0 + v_mp);
        let g_xl = (v_mp + 2.0 * v_0p + v_pp) - (v_mm + 2.0 * v_0m + v_pm);
        sum_g = sum_g + g_il * g_il + g_xl * g_xl;
        sum_e = sum_e + v_mm * v_mm + v_m0 * v_m0 + v_mp * v_mp
                      + v_0m * v_0m + v_00 * v_00 + v_0p * v_0p
                      + v_pm * v_pm + v_p0 * v_p0 + v_pp * v_pp;
    }
    dst[tid] = clamp(sqrt(sum_g / (16.0 * sum_e + 1e-10)), 0.0, 1.0);
}

// ============================================================================
// 6. Single-Pass Fused Sweetness (Envelope / sqrt(max(|InstFreq|, 2.0)))
// ============================================================================
@compute @workgroup_size(64)
fn cs_sweetness(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let tid = flat_tid(gid, num_wg);
    let total = total_voxels();
    if (tid >= total) {
        return;
    }
    let nz = u_p.n_z;
    let trace_base = (tid / nz) * nz;
    let z = i32(tid - trace_base);
    let nz_i = i32(nz);
    let dt_s = max(u_p.param_f0, 0.1) * 0.001;
    let nyq = 0.5 / dt_s;

    let re_c = src[tid];
    let im_c = hilbert_imag_at(trace_base, z, nz_i);
    let env = sqrt(re_c * re_c + im_c * im_c);
    let ph_c = atan2(im_c, re_c);

    let zm = clamp(z - 1, 0, nz_i - 1);
    let zp = clamp(z + 1, 0, nz_i - 1);
    let ph_m = atan2(hilbert_imag_at(trace_base, zm, nz_i), src[trace_base + u32(zm)]);
    let ph_p = atan2(hilbert_imag_at(trace_base, zp, nz_i), src[trace_base + u32(zp)]);

    var dphi = 0.0;
    if (z == 0 && nz_i > 1) {
        dphi = wrap_pi(ph_p - ph_c);
    } else if (z == nz_i - 1 && nz_i > 1) {
        dphi = wrap_pi(ph_c - ph_m);
    } else if (nz_i > 2) {
        dphi = 0.5 * (wrap_pi(ph_p - ph_c) + wrap_pi(ph_c - ph_m));
    }
    let freq = clamp(dphi / (2.0 * PI * dt_s), 0.0, nyq);
    dst[tid] = env / sqrt(max(abs(freq), 2.0));
}
