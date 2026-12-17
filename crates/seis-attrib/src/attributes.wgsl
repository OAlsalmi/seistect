// Cross-platform WGSL Compute Shaders for 3D Seismic Attributes (Vulkan / DX12 / Metal)
// Operates directly on contiguous [il][xl][z] f32 storage buffers.

struct ComputeParams {
    n_il: u32,
    n_xl: u32,
    n_z: u32,
    param_u0: u32,     // half_window (RMS / Similarity) or max_half_len (GSD)
    param_u1: u32,     // packed (il_stepout | (xl_stepout << 16)) for Similarity
    param_f0: f32,     // dt_ms (GSD)
    param_f1: f32,     // freq_hz (GSD)
    param_f2: f32,     // cycles (GSD)
};

@group(0) @binding(0) var<uniform> u_p: ComputeParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

const PI: f32 = 3.141592653589793;

fn total_voxels() -> u32 {
    return u_p.n_il * u_p.n_xl * u_p.n_z;
}

fn flat_tid(gid: vec3<u32>, num_wg: vec3<u32>) -> u32 {
    return gid.y * (num_wg.x * 64u) + gid.x;
}

fn idx3(il: u32, xl: u32, z: u32) -> u32 {
    return (il * u_p.n_xl + xl) * u_p.n_z + z;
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
// 2. Analytic Hilbert Envelope (31-tap Blackman-windowed FIR Hilbert Transform)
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
    let nz_i = i32(nz);

    let x0 = src[tid];
    var imag = 0.0;
    let half_n = 15.0;
    for (var k = 1; k <= 15; k = k + 2) {
        let kf = f32(k);
        let u = (kf + half_n) / (2.0 * half_n);
        let w = 0.42 - 0.50 * cos(2.0 * PI * u) + 0.08 * cos(4.0 * PI * u);
        let h_coeff = (2.0 / (PI * kf)) * w;
        let zm = clamp(z - k, 0, nz_i - 1);
        let zp = clamp(z + k, 0, nz_i - 1);
        imag = imag + h_coeff * (src[trace_base + u32(zm)] - src[trace_base + u32(zp)]);
    }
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
// 4. Gabor / Morlet Spectral Decomposition (GSD Magnitude at f_hz, cycles)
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

    let dt_s = max(u_p.param_f0, 0.1) * 0.001;
    let freq_hz = max(u_p.param_f1, 1.0);
    let cycles = max(u_p.param_f2, 1.0);
    let sigma_s = cycles / (2.0 * PI * freq_hz);
    let half_samps = clamp(i32(ceil(3.0 * sigma_s / dt_s)), 2, i32(max(u_p.param_u0, 4u)));

    var re = 0.0;
    var im = 0.0;
    var w_sum = 0.0;
    for (var k = -half_samps; k <= half_samps; k = k + 1) {
        let zz = clamp(z + k, 0, nz_i - 1);
        let t = f32(k) * dt_s;
        let gauss = exp(-0.5 * (t / sigma_s) * (t / sigma_s));
        let ang = 2.0 * PI * freq_hz * t;
        let s_val = src[trace_base + u32(zz)];
        re = re + s_val * gauss * cos(ang);
        im = im - s_val * gauss * sin(ang);
        w_sum = w_sum + gauss;
    }
    let norm = max(w_sum, 1e-6);
    dst[tid] = 2.0 * sqrt(re * re + im * im) / norm;
}
