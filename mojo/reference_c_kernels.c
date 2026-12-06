/* ============================================================================
 * SeisTect Native C-ABI v1 Companion Kernel Library (mojo/reference_c_kernels.c)
 *
 * Implements the exact same 5 custom kernels + 2 accelerated built-ins and
 * exact same C-ABI v1 symbols as `mojo/seis_kernels.mojo`.
 *
 * Allows testing and running the full dynamic `.so` plugin pipeline immediately
 * with `clang -O3 -march=native -shared` when the `mojo` CLI is not installed,
 * and serves as an ABI parity reference for `mojo/seis_kernels.mojo`.
 * ============================================================================ */
#include "seis_kernels_abi.h"

#include <math.h>
#include <string.h>

static inline size_t brick_off(const BrickLayout* l, size_t il, size_t xl, size_t z) {
    return il * l->stride_il + xl * l->stride_xl + z;
}

static inline size_t clamp_sz(ptrdiff_t v, size_t hi_excl) {
    if (v < 0) return 0;
    if ((size_t)v >= hi_excl) return hi_excl - 1;
    return (size_t)v;
}

static inline float get_param(const float* p, size_t count, size_t idx, float defv) {
    return (p && idx < count) ? p[idx] : defv;
}

static void copy_str(char* dst, size_t cap, const char* src) {
    if (!cap) return;
    strncpy(dst, src, cap - 1);
    dst[cap - 1] = '\0';
}

uint32_t seis_mojo_abi_version(void) {
    return SEIS_MOJO_ABI_VERSION;
}

size_t seis_mojo_kernel_count(void) {
    return 5;
}

int32_t seis_mojo_kernel_meta(size_t idx, CKernelMeta* m) {
    if (!m) return -1;
    memset(m, 0, sizeof(*m));

    switch (idx) {
    case 0:
        copy_str(m->name, sizeof(m->name), "Mojo AGC Gain");
        copy_str(m->description, sizeof(m->description),
                 "SIMD Automatic Gain Control boosting deep weak reflectors");
        m->z_stepout = 24;
        m->colormap_id = 0;
        m->symmetric = 1;
        m->param_count = 3;
        copy_str(m->param_names[0], 32, "Half Window");
        m->param_defaults[0] = 20.0f; m->param_mins[0] = 4.0f;   m->param_maxs[0] = 48.0f;
        copy_str(m->param_names[1], 32, "Target RMS");
        m->param_defaults[1] = 0.65f; m->param_mins[1] = 0.15f;  m->param_maxs[1] = 2.0f;
        copy_str(m->param_names[2], 32, "Noise Floor");
        m->param_defaults[2] = 0.04f; m->param_mins[2] = 0.005f; m->param_maxs[2] = 0.25f;
        return 0;

    case 1:
        copy_str(m->name, sizeof(m->name), "Mojo 3D Sobel Fault");
        copy_str(m->description, sizeof(m->description),
                 "3D SIMD Sobel structural edge & fault likelihood detector");
        m->il_stepout = 1; m->xl_stepout = 1; m->z_stepout = 1;
        m->colormap_id = 5;
        m->symmetric = 0;
        m->param_count = 3;
        copy_str(m->param_names[0], 32, "Vertical Weight");
        m->param_defaults[0] = 0.35f; m->param_mins[0] = 0.0f;  m->param_maxs[0] = 1.5f;
        copy_str(m->param_names[1], 32, "Contrast Power");
        m->param_defaults[1] = 1.35f; m->param_mins[1] = 0.5f;  m->param_maxs[1] = 3.0f;
        copy_str(m->param_names[2], 32, "Noise Gate");
        m->param_defaults[2] = 0.04f; m->param_mins[2] = 0.0f;  m->param_maxs[2] = 0.5f;
        return 0;

    case 2:
        copy_str(m->name, sizeof(m->name), "Mojo Sweetness (DHI)");
        copy_str(m->description, sizeof(m->description),
                 "Direct Hydrocarbon Indicator highlighting bright-spot gas sands");
        m->z_stepout = 10;
        m->colormap_id = 5;
        m->symmetric = 0;
        m->param_count = 3;
        copy_str(m->param_names[0], 32, "Env Window");
        m->param_defaults[0] = 8.0f;  m->param_mins[0] = 2.0f;  m->param_maxs[0] = 20.0f;
        copy_str(m->param_names[1], 32, "Freq Damping");
        m->param_defaults[1] = 0.25f; m->param_mins[1] = 0.05f; m->param_maxs[1] = 1.5f;
        copy_str(m->param_names[2], 32, "Gain Boost");
        m->param_defaults[2] = 1.4f;  m->param_mins[2] = 0.5f;  m->param_maxs[2] = 3.5f;
        return 0;

    case 3:
        copy_str(m->name, sizeof(m->name), "Mojo Bilateral Denoise");
        copy_str(m->description, sizeof(m->description),
                 "Edge-preserving 3D bilateral smooth (preserves fault offsets)");
        m->il_stepout = 1; m->xl_stepout = 1; m->z_stepout = 2;
        m->colormap_id = 0;
        m->symmetric = 1;
        m->param_count = 3;
        copy_str(m->param_names[0], 32, "Spatial Sigma");
        m->param_defaults[0] = 1.25f; m->param_mins[0] = 0.4f;  m->param_maxs[0] = 3.0f;
        copy_str(m->param_names[1], 32, "Range Sigma");
        m->param_defaults[1] = 0.35f; m->param_mins[1] = 0.05f; m->param_maxs[1] = 1.5f;
        copy_str(m->param_names[2], 32, "Wet Mix");
        m->param_defaults[2] = 0.85f; m->param_mins[2] = 0.0f;  m->param_maxs[2] = 1.0f;
        return 0;

    case 4:
        copy_str(m->name, sizeof(m->name), "Mojo Spectral Sharpen");
        copy_str(m->description, sizeof(m->description),
                 "Vertical Laplacian sharpening for thin-bed reflector resolution");
        m->z_stepout = 2;
        m->colormap_id = 0;
        m->symmetric = 1;
        m->param_count = 2;
        copy_str(m->param_names[0], 32, "Sharpen Gain");
        m->param_defaults[0] = 0.9f;  m->param_mins[0] = 0.0f;  m->param_maxs[0] = 2.5f;
        copy_str(m->param_names[1], 32, "Clip Limit");
        m->param_defaults[1] = 1.6f;  m->param_mins[1] = 0.5f;  m->param_maxs[1] = 3.5f;
        return 0;

    default:
        return -1;
    }
}

int32_t seis_mojo_run_kernel(
    size_t idx,
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    const float* params,
    size_t param_count
) {
    if (!in_view || !out_view || !in_view->ptr || !out_view->ptr) return -1;
    const BrickLayout* L = &in_view->layout;
    const BrickLayout* OL = &out_view->layout;
    const size_t n_il = L->n_il, n_xl = L->n_xl, n_z = L->n_z;

    switch (idx) {
    case 0: { /* AGC Gain */
        size_t hw = (size_t)fmaxf(get_param(params, param_count, 0, 20.0f), 1.0f);
        float target = get_param(params, param_count, 1, 0.65f);
        float floor_v = fmaxf(get_param(params, param_count, 2, 0.04f), 1e-5f);
        for (size_t il = 0; il < n_il; ++il) {
            for (size_t xl = 0; xl < n_xl; ++xl) {
                const float* src = in_view->ptr + brick_off(L, il, xl, 0);
                float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
                for (size_t z = 0; z < n_z; ++z) {
                    size_t lo = (z > hw) ? (z - hw) : 0;
                    size_t hi = (z + hw + 1 < n_z) ? (z + hw + 1) : n_z;
                    float acc = 0.0f;
                    for (size_t k = lo; k < hi; ++k) acc += src[k] * src[k];
                    float rms = sqrtf(acc / (float)(hi > lo ? (hi - lo) : 1));
                    dst[z] = src[z] * (target / (rms + floor_v));
                }
            }
        }
        return 0;
    }

    case 1: { /* 3D Sobel Fault */
        float w_z = get_param(params, param_count, 0, 0.35f);
        float power = fmaxf(get_param(params, param_count, 1, 1.35f), 0.1f);
        float gate = fmaxf(get_param(params, param_count, 2, 0.04f), 0.0f);
        for (size_t il = 0; il < n_il; ++il) {
            size_t im = il > 0 ? il - 1 : 0;
            size_t ip = il + 1 < n_il ? il + 1 : n_il - 1;
            for (size_t xl = 0; xl < n_xl; ++xl) {
                size_t xm = xl > 0 ? xl - 1 : 0;
                size_t xp = xl + 1 < n_xl ? xl + 1 : n_xl - 1;
                const float* sc = in_view->ptr + brick_off(L, il, xl, 0);
                const float* sim = in_view->ptr + brick_off(L, im, xl, 0);
                const float* sip = in_view->ptr + brick_off(L, ip, xl, 0);
                const float* sxm = in_view->ptr + brick_off(L, il, xm, 0);
                const float* sxp = in_view->ptr + brick_off(L, il, xp, 0);
                float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
                for (size_t z = 0; z < n_z; ++z) {
                    size_t zm = z > 0 ? z - 1 : 0;
                    size_t zp = z + 1 < n_z ? z + 1 : n_z - 1;
                    float gx = 0.5f * (sip[z] - sim[z]);
                    float gy = 0.5f * (sxp[z] - sxm[z]);
                    float gz = 0.5f * (sc[zp] - sc[zm]) * w_z;
                    float mag = sqrtf(gx * gx + gy * gy + gz * gz);
                    float g = mag > gate ? (mag - gate) : 0.0f;
                    dst[z] = powf(g, power);
                }
            }
        }
        return 0;
    }

    case 2: { /* Sweetness (DHI) */
        size_t hw = (size_t)fmaxf(get_param(params, param_count, 0, 8.0f), 1.0f);
        float damping = fmaxf(get_param(params, param_count, 1, 0.25f), 0.01f);
        float boost = get_param(params, param_count, 2, 1.4f);
        for (size_t il = 0; il < n_il; ++il) {
            for (size_t xl = 0; xl < n_xl; ++xl) {
                const float* src = in_view->ptr + brick_off(L, il, xl, 0);
                float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
                for (size_t z = 0; z < n_z; ++z) {
                    size_t lo = (z > hw) ? (z - hw) : 0;
                    size_t hi = (z + hw + 1 < n_z) ? (z + hw + 1) : n_z;
                    float sq = 0.0f, dv = 0.0f;
                    for (size_t k = lo; k < hi; ++k) {
                        float v = src[k];
                        sq += v * v;
                        size_t kp = (k + 1 < n_z) ? (k + 1) : (n_z - 1);
                        float d = src[kp] - v;
                        dv += d * d;
                    }
                    float inv_n = 1.0f / (float)(hi > lo ? (hi - lo) : 1);
                    float env = sqrtf(sq * inv_n);
                    float fp = sqrtf(dv * inv_n) / (env + 0.05f);
                    dst[z] = boost * env / sqrtf(fp + damping);
                }
            }
        }
        return 0;
    }

    case 3: { /* Bilateral Denoise */
        float s_sig = fmaxf(get_param(params, param_count, 0, 1.25f), 0.1f);
        float r_sig = fmaxf(get_param(params, param_count, 1, 0.35f), 0.01f);
        float mix = fminf(fmaxf(get_param(params, param_count, 2, 0.85f), 0.0f), 1.0f);
        float inv_2s2 = -0.5f / (s_sig * s_sig);
        float inv_2r2 = -0.5f / (r_sig * r_sig);
        for (size_t il = 0; il < n_il; ++il) {
            for (size_t xl = 0; xl < n_xl; ++xl) {
                const float* sc = in_view->ptr + brick_off(L, il, xl, 0);
                float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
                for (size_t z = 0; z < n_z; ++z) {
                    float center = sc[z];
                    float w_sum = 0.0f, v_sum = 0.0f;
                    for (ptrdiff_t di = -1; di <= 1; ++di) {
                        size_t ni = clamp_sz((ptrdiff_t)il + di, n_il);
                        for (ptrdiff_t dx = -1; dx <= 1; ++dx) {
                            size_t nx = clamp_sz((ptrdiff_t)xl + dx, n_xl);
                            const float* sn = in_view->ptr + brick_off(L, ni, nx, 0);
                            for (ptrdiff_t dz = -2; dz <= 2; ++dz) {
                                size_t nz = clamp_sz((ptrdiff_t)z + dz, n_z);
                                float val = sn[nz];
                                float d2 = (float)(di * di + dx * dx + dz * dz);
                                float diff = val - center;
                                float w = expf(d2 * inv_2s2 + diff * diff * inv_2r2);
                                w_sum += w;
                                v_sum += w * val;
                            }
                        }
                    }
                    float den = v_sum / (w_sum > 1e-6f ? w_sum : 1e-6f);
                    dst[z] = center * (1.0f - mix) + den * mix;
                }
            }
        }
        return 0;
    }

    case 4: { /* Spectral Sharpen */
        float gain = get_param(params, param_count, 0, 0.9f);
        float clip = fmaxf(get_param(params, param_count, 1, 1.6f), 0.1f);
        for (size_t il = 0; il < n_il; ++il) {
            for (size_t xl = 0; xl < n_xl; ++xl) {
                const float* src = in_view->ptr + brick_off(L, il, xl, 0);
                float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
                for (size_t z = 0; z < n_z; ++z) {
                    size_t zm = z > 0 ? z - 1 : 0;
                    size_t zp = z + 1 < n_z ? z + 1 : n_z - 1;
                    float c = src[z];
                    float lap = 2.0f * c - src[zm] - src[zp];
                    float v = c + gain * lap;
                    if (v > clip) v = clip;
                    if (v < -clip) v = -clip;
                    dst[z] = v;
                }
            }
        }
        return 0;
    }

    default:
        return -1;
    }
}

int32_t seis_mojo_rms_energy(
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    size_t half_window
) {
    if (!in_view || !out_view) return -1;
    const BrickLayout* L = &in_view->layout;
    const BrickLayout* OL = &out_view->layout;
    size_t hw = half_window > 0 ? half_window : 1;
    for (size_t il = 0; il < L->n_il; ++il) {
        for (size_t xl = 0; xl < L->n_xl; ++xl) {
            const float* src = in_view->ptr + brick_off(L, il, xl, 0);
            float* dst = out_view->ptr + brick_off(OL, il, xl, 0);
            for (size_t z = 0; z < L->n_z; ++z) {
                size_t lo = (z > hw) ? (z - hw) : 0;
                size_t hi = (z + hw + 1 < L->n_z) ? (z + hw + 1) : L->n_z;
                float acc = 0.0f;
                for (size_t k = lo; k < hi; ++k) acc += src[k] * src[k];
                dst[z] = sqrtf(acc / (float)(hi > lo ? (hi - lo) : 1));
            }
        }
    }
    return 0;
}

int32_t seis_mojo_similarity(
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    size_t il_stepout,
    size_t xl_stepout,
    size_t z_half_window
) {
    if (!in_view || !out_view) return -1;
    const BrickLayout* L = &in_view->layout;
    const BrickLayout* OL = &out_view->layout;
    size_t hw = z_half_window > 0 ? z_half_window : 1;
    ptrdiff_t dil = (ptrdiff_t)(il_stepout > 0 ? il_stepout : 1);
    ptrdiff_t dxl = (ptrdiff_t)(xl_stepout > 0 ? xl_stepout : 1);

    for (size_t il = 0; il < L->n_il; ++il) {
        size_t im = clamp_sz((ptrdiff_t)il - dil, L->n_il);
        size_t ip = clamp_sz((ptrdiff_t)il + dil, L->n_il);
        for (size_t xl = 0; xl < L->n_xl; ++xl) {
            size_t xm = clamp_sz((ptrdiff_t)xl - dxl, L->n_xl);
            size_t xp = clamp_sz((ptrdiff_t)xl + dxl, L->n_xl);
            const float* pa[4] = {
                in_view->ptr + brick_off(L, im, xl, 0),
                in_view->ptr + brick_off(L, il, xm, 0),
                in_view->ptr + brick_off(L, im, xm, 0),
                in_view->ptr + brick_off(L, im, xp, 0),
            };
            const float* pb[4] = {
                in_view->ptr + brick_off(L, ip, xl, 0),
                in_view->ptr + brick_off(L, il, xp, 0),
                in_view->ptr + brick_off(L, ip, xp, 0),
                in_view->ptr + brick_off(L, ip, xm, 0),
            };
            float* dst = out_view->ptr + brick_off(OL, il, xl, 0);

            for (size_t z = 0; z < L->n_z; ++z) {
                size_t lo = (z > hw) ? (z - hw) : 0;
                size_t hi = (z + hw + 1 < L->n_z) ? (z + hw + 1) : L->n_z;
                float min_sim = 1.0f;
                for (int p = 0; p < 4; ++p) {
                    if (pa[p] == pb[p]) continue;
                    float diff_sq = 0.0f, a_sq = 0.0f, b_sq = 0.0f;
                    for (size_t k = lo; k < hi; ++k) {
                        float va = pa[p][k], vb = pb[p][k];
                        float d = va - vb;
                        diff_sq += d * d;
                        a_sq += va * va;
                        b_sq += vb * vb;
                    }
                    float denom = sqrtf(a_sq) + sqrtf(b_sq);
                    float sim = 1.0f;
                    if (denom > 1e-6f) {
                        sim = 1.0f - sqrtf(diff_sq) / denom;
                        if (sim < 0.0f) sim = 0.0f;
                        if (sim > 1.0f) sim = 1.0f;
                    }
                    if (sim < min_sim) min_sim = sim;
                }
                dst[z] = min_sim;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * ABI v2 Multi-Volume Kernel: Dip-Steered Structural Coherence
 * Inputs: inputs[0] = Seismic, inputs[1] = Dip_IL, inputs[2] = Dip_XL
 * ============================================================================ */
size_t seis_mojo_v2_kernel_count(void) {
    return 1;
}

int32_t seis_mojo_v2_run_multi(
    size_t kernel_index,
    const CBrickView* inputs,
    size_t input_count,
    const CBrickViewMut* out_view,
    const float* params,
    size_t param_count
) {
    if (kernel_index != 0 || !inputs || input_count < 3 || !out_view) return -1;
    const CBrickView* seis = &inputs[0];
    const CBrickView* dip_il = &inputs[1];
    const CBrickView* dip_xl = &inputs[2];
    const BrickLayout* L = &seis->layout;
    const BrickLayout* OL = &out_view->layout;
    float gain = get_param(params, param_count, 0, 1.0f);

    for (size_t il = 0; il < L->n_il; ++il) {
        size_t im = clamp_sz((ptrdiff_t)il - 1, L->n_il);
        size_t ip = clamp_sz((ptrdiff_t)il + 1, L->n_il);
        for (size_t xl = 0; xl < L->n_xl; ++xl) {
            size_t xm = clamp_sz((ptrdiff_t)xl - 1, L->n_xl);
            size_t xp = clamp_sz((ptrdiff_t)xl + 1, L->n_xl);
            const float* tc = seis->ptr + brick_off(L, il, xl, 0);
            const float* til = dip_il->ptr + brick_off(&dip_il->layout, il, xl, 0);
            const float* txl = dip_xl->ptr + brick_off(&dip_xl->layout, il, xl, 0);
            float* dst = out_view->ptr + brick_off(OL, il, xl, 0);

            for (size_t z = 0; z < L->n_z; ++z) {
                float p_i = til[z];
                float p_x = txl[z];
                size_t z_im = clamp_sz((ptrdiff_t)lroundf((float)z - p_i), L->n_z);
                size_t z_ip = clamp_sz((ptrdiff_t)lroundf((float)z + p_i), L->n_z);
                size_t z_xm = clamp_sz((ptrdiff_t)lroundf((float)z - p_x), L->n_z);
                size_t z_xp = clamp_sz((ptrdiff_t)lroundf((float)z + p_x), L->n_z);

                float v0 = tc[z];
                float v1 = seis->ptr[brick_off(L, im, xl, z_im)];
                float v2 = seis->ptr[brick_off(L, ip, xl, z_ip)];
                float v3 = seis->ptr[brick_off(L, il, xm, z_xm)];
                float v4 = seis->ptr[brick_off(L, il, xp, z_xp)];

                float mean = 0.2f * (v0 + v1 + v2 + v3 + v4);
                float num = 5.0f * mean * mean;
                float den = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + 1e-6f;
                float coh = (num / den) * gain;
                if (coh < 0.0f) coh = 0.0f;
                if (coh > 1.0f) coh = 1.0f;
                dst[z] = coh;
            }
        }
    }
    return 0;
}
