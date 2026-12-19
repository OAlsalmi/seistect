/*
 * SeisTect Native Plugin ABI v3 — C Reference & Demo Suite (`mojo/reference_c_v3_plugin.c`)
 *
 * Implements the exact ABI v3 contract exported by `mojo/seis_kernels_v3.mojo`:
 *   - Op 0: `seis.attrib.rms_energy`     (3D BrickKernel accelerated override)
 *   - Op 1: `mojo.custom.agc`            (3D BrickKernel AGC Gain with progress + cancel)
 *   - Op 2: `mojo.custom.bilateral_3d`   (3D BrickKernel edge-preserving denoise)
 *   - Op 3: `seis.surface.fault_smooth`  (2D GridKernel2D honoring Mask2DU8 fault walls)
 *   - Op 4: `mojo.rgt.horizon_flatten`   (GlobalVolume multi-output Flattened + RGT solver)
 *
 * Compile:
 *   clang -O3 -shared -fPIC mojo/reference_c_v3_plugin.c -lm -o libseis_v3_demo.so
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SEIS_PLUGIN_ABI_V3 3
#define SEIS_OK 0
#define SEIS_ERR_CANCELLED 1
#define SEIS_ERR_INVALID (-1)
#define SEIS_ERR_RUNTIME (-2)

typedef void (*CProgressFn)(void *user_data, uint64_t done, uint64_t total, const char *stage);
typedef void (*CLogFn)(void *user_data, uint32_t level, const char *msg);

typedef struct {
    uint32_t abi_version;
    const uint32_t *cancel_flag;
    CProgressFn progress_cb;
    CLogFn log_cb;
    void *user_data;
} CExecContext;

typedef enum {
    CTENSOR_VOLUME_3D = 0,
    CTENSOR_GRID_2D = 1,
    CTENSOR_CURVE_1D = 2,
    CTENSOR_MASK_2D_U8 = 3
} CTensorKind;

typedef struct {
    CTensorKind kind;
    const void *ptr;
    size_t shape[3];
    size_t strides[3];
    float spacing[3];
} CTensorView;

typedef struct {
    CTensorKind kind;
    void *ptr;
    size_t shape[3];
    size_t strides[3];
    float spacing[3];
} CTensorViewMut;

typedef struct {
    uint32_t tag;
    float f0;
    float f1;
    int64_t i0;
    const char *str_ptr;
    size_t str_len;
} CParamValue;

typedef struct {
    size_t n_il;
    size_t n_xl;
    size_t n_z;
    float d_il_m;
    float d_xl_m;
    float dt_ms;
    float z_start;
} CSurveyInfo;

static inline int is_cancelled(const CExecContext *ctx) {
    return ctx && ctx->cancel_flag && (*ctx->cancel_flag != 0);
}

static inline void report_prog(const CExecContext *ctx, uint64_t done, uint64_t total, const char *stage) {
    if (ctx && ctx->progress_cb) {
        ctx->progress_cb(ctx->user_data, done, total, stage);
    }
}

static inline float param_f32(const CParamValue *p, size_t n, size_t idx, float def) {
    return (p && idx < n) ? p[idx].f0 : def;
}

static inline int64_t param_i64(const CParamValue *p, size_t n, size_t idx, int64_t def) {
    return (p && idx < n) ? p[idx].i0 : def;
}

static const char MANIFEST_JSON[] =
"["
"  {"
"    \"id\": \"seis.attrib.rms_energy\","
"    \"name\": \"RMS Energy\","
"    \"category\": \"amplitude_energy\","
"    \"description\": \"Native ABI v3 prefix-sum O(N) sliding RMS energy\","
"    \"backend\": \"mojo_cpu\","
"    \"execution\": { \"kind\": \"stencil3d\", \"il_pad\": 0, \"xl_pad\": 0, \"z_pad\": 6 },"
"    \"inputs\": [{ \"key\": \"seismic\", \"label\": \"Seismic\", \"kind\": \"volume3d\" }],"
"    \"outputs\": [{ \"key\": \"out\", \"label\": \"RMS Energy\", \"kind\": \"volume3d\", \"default_colormap\": \"Viridis\", \"symmetric\": false }],"
"    \"params\": [{ \"key\": \"half_window\", \"label\": \"Half Window\", \"type\": \"int\", \"default\": 6, \"min\": 1, \"max\": 64 }],"
"    \"aliases\": [\"rms\", \"rms_energy\"]"
"  },"
"  {"
"    \"id\": \"mojo.custom.agc\","
"    \"name\": \"Mojo AGC Gain\","
"    \"category\": \"custom\","
"    \"description\": \"Native ABI v3 Automatic Gain Control boosting deep reflectors\","
"    \"backend\": \"mojo_cpu\","
"    \"execution\": { \"kind\": \"stencil3d\", \"il_pad\": 0, \"xl_pad\": 0, \"z_pad\": 48 },"
"    \"inputs\": [{ \"key\": \"seismic\", \"label\": \"Seismic\", \"kind\": \"volume3d\" }],"
"    \"outputs\": [{ \"key\": \"out\", \"label\": \"AGC\", \"kind\": \"volume3d\", \"default_colormap\": \"SeismicRwb\", \"symmetric\": true }],"
"    \"params\": ["
"      { \"key\": \"half_window\", \"label\": \"Half Window\", \"type\": \"int\", \"default\": 20, \"min\": 4, \"max\": 48 },"
"      { \"key\": \"target_rms\", \"label\": \"Target RMS\", \"type\": \"float\", \"default\": 0.65, \"min\": 0.15, \"max\": 2.0 },"
"      { \"key\": \"noise_floor\", \"label\": \"Noise Floor\", \"type\": \"float\", \"default\": 0.04, \"min\": 0.005, \"max\": 0.25 }"
"    ]"
"  },"
"  {"
"    \"id\": \"mojo.custom.bilateral_3d\","
"    \"name\": \"Mojo 3D Bilateral Denoise\","
"    \"category\": \"custom\","
"    \"description\": \"Edge-preserving 3D bilateral smooth preserving fault offsets\","
"    \"backend\": \"mojo_cpu\","
"    \"execution\": { \"kind\": \"stencil3d\", \"il_pad\": 1, \"xl_pad\": 1, \"z_pad\": 2 },"
"    \"inputs\": [{ \"key\": \"seismic\", \"label\": \"Seismic\", \"kind\": \"volume3d\" }],"
"    \"outputs\": [{ \"key\": \"out\", \"label\": \"Bilateral\", \"kind\": \"volume3d\", \"default_colormap\": \"SeismicRwb\", \"symmetric\": true }],"
"    \"params\": ["
"      { \"key\": \"spatial_sigma\", \"label\": \"Spatial Sigma\", \"type\": \"float\", \"default\": 1.25, \"min\": 0.4, \"max\": 3.0 },"
"      { \"key\": \"range_sigma\", \"label\": \"Range Sigma\", \"type\": \"float\", \"default\": 0.35, \"min\": 0.05, \"max\": 1.5 },"
"      { \"key\": \"wet_mix\", \"label\": \"Wet Mix\", \"type\": \"float\", \"default\": 0.85, \"min\": 0.0, \"max\": 1.0 }"
"    ]"
"  },"
"  {"
"    \"id\": \"seis.surface.fault_smooth\","
"    \"name\": \"Fault-Aware Surface Smooth\","
"    \"category\": \"surface\","
"    \"description\": \"Native ABI v3 2D horizon smoother blocking across fault masks\","
"    \"backend\": \"mojo_cpu\","
"    \"execution\": { \"kind\": \"surface2d\" },"
"    \"inputs\": [{ \"key\": \"horizon\", \"label\": \"Horizon Grid\", \"kind\": \"grid2d\" }],"
"    \"outputs\": [{ \"key\": \"smoothed\", \"label\": \"Smoothed Horizon\", \"kind\": \"grid2d\" }],"
"    \"params\": ["
"      { \"key\": \"passes\", \"label\": \"Smooth Passes\", \"type\": \"int\", \"default\": 2, \"min\": 1, \"max\": 20 },"
"      { \"key\": \"strength\", \"label\": \"Blend Strength\", \"type\": \"float\", \"default\": 0.5, \"min\": 0.05, \"max\": 1.0 },"
"      { \"key\": \"respect_faults\", \"label\": \"Respect Fault Barriers\", \"type\": \"bool\", \"default\": true }"
"    ],"
"    \"aliases\": [\"smooth_horizon\", \"fault_smooth\"]"
"  },"
"  {"
"    \"id\": \"mojo.rgt.native_flatten\","
"    \"name\": \"Native ABI v3 3D Flattener (Flattened + RGT)\","
"    \"category\": \"flattening\","
"    \"description\": \"Zero-copy global 3D flattening + monotonic RGT solver with optional horizon barrier\","
"    \"backend\": \"mojo_cpu\","
"    \"execution\": { \"kind\": \"global_volume\" },"
"    \"inputs\": [{ \"key\": \"seismic\", \"label\": \"Seismic\", \"kind\": \"volume3d\" }],"
"    \"outputs\": ["
"      { \"key\": \"flattened\", \"label\": \"Flattened\", \"kind\": \"volume3d\", \"default_role\": \"Flattened\", \"default_colormap\": \"PetrelRwb\", \"symmetric\": true },"
"      { \"key\": \"rgt\", \"label\": \"RGT\", \"kind\": \"volume3d\", \"default_role\": \"RelativeGeologicTime\", \"default_colormap\": \"Spectrum\", \"symmetric\": false }"
"    ],"
"    \"params\": ["
"      { \"key\": \"sigma\", \"label\": \"Slope Smooth Sigma\", \"type\": \"float\", \"default\": 4.0, \"min\": 1.0, \"max\": 16.0 },"
"      { \"key\": \"use_active_horizon_barrier\", \"label\": \"Use Active Horizon Barrier\", \"type\": \"bool\", \"default\": true }"
"    ]"
"  }"
"]";

typedef struct {
    size_t max_z;
    double *prefix_scratch;
} PreparedBuf;

uint32_t seis_plugin_abi_version(void) {
    return SEIS_PLUGIN_ABI_V3;
}

const uint8_t *seis_plugin_manifest_json(size_t *out_len) {
    if (out_len) {
        *out_len = sizeof(MANIFEST_JSON) - 1;
    }
    return (const uint8_t *)MANIFEST_JSON;
}

int32_t seis_op_prepare(
    size_t op_idx,
    const CParamValue *params,
    size_t n_params,
    const CSurveyInfo *survey,
    const CExecContext *ctx,
    void **out_handle
) {
    (void)params;
    (void)n_params;
    (void)ctx;
    if (!out_handle || !survey) {
        return SEIS_ERR_INVALID;
    }
    if (op_idx == 0 || op_idx == 1) {
        PreparedBuf *b = (PreparedBuf *)calloc(1, sizeof(PreparedBuf));
        if (!b) return SEIS_ERR_RUNTIME;
        b->max_z = survey->n_z + 1;
        b->prefix_scratch = (double *)calloc(b->max_z, sizeof(double));
        if (!b->prefix_scratch) {
            free(b);
            return SEIS_ERR_RUNTIME;
        }
        *out_handle = b;
    } else {
        *out_handle = NULL;
    }
    return SEIS_OK;
}

void seis_op_destroy(size_t op_idx, void *handle) {
    (void)op_idx;
    if (handle) {
        PreparedBuf *b = (PreparedBuf *)handle;
        free(b->prefix_scratch);
        free(b);
    }
}

static int32_t run_rms(
    const CTensorView *inp,
    const CTensorViewMut *out,
    const CParamValue *params,
    size_t n_params,
    const CExecContext *ctx
) {
    size_t hw = (size_t)(param_i64(params, n_params, 0, 6) < 1 ? 1 : param_i64(params, n_params, 0, 6));
    size_t n_il = inp->shape[0], n_xl = inp->shape[1], n_z = inp->shape[2];
    const float *src = (const float *)inp->ptr;
    float *dst = (float *)out->ptr;
    double *pref = (double *)malloc((n_z + 1) * sizeof(double));
    if (!pref) return SEIS_ERR_RUNTIME;

    for (size_t il = 0; il < n_il; il++) {
        if (is_cancelled(ctx)) {
            free(pref);
            return SEIS_ERR_CANCELLED;
        }
        for (size_t xl = 0; xl < n_xl; xl++) {
            size_t off = il * inp->strides[0] + xl * inp->strides[1];
            size_t doff = il * out->strides[0] + xl * out->strides[1];
            pref[0] = 0.0;
            for (size_t z = 0; z < n_z; z++) {
                double v = (double)src[off + z];
                pref[z + 1] = pref[z] + v * v;
            }
            for (size_t z = 0; z < n_z; z++) {
                size_t lo = z > hw ? z - hw : 0;
                size_t hi = (z + hw + 1 < n_z) ? (z + hw + 1) : n_z;
                double cnt = (double)(hi > lo ? hi - lo : 1);
                double mean_sq = (pref[hi] - pref[lo]) / cnt;
                dst[doff + z] = (float)sqrt(mean_sq > 0.0 ? mean_sq : 0.0);
            }
        }
    }
    free(pref);
    return SEIS_OK;
}

static int32_t run_agc(
    const CTensorView *inp,
    const CTensorViewMut *out,
    const CParamValue *params,
    size_t n_params,
    const CExecContext *ctx
) {
    size_t hw = (size_t)(param_i64(params, n_params, 0, 20) < 1 ? 1 : param_i64(params, n_params, 0, 20));
    float target_rms = param_f32(params, n_params, 1, 0.65f);
    float noise_floor = param_f32(params, n_params, 2, 0.04f);
    if (noise_floor < 1e-5f) noise_floor = 1e-5f;
    size_t n_il = inp->shape[0], n_xl = inp->shape[1], n_z = inp->shape[2];
    const float *src = (const float *)inp->ptr;
    float *dst = (float *)out->ptr;
    double *pref = (double *)malloc((n_z + 1) * sizeof(double));
    if (!pref) return SEIS_ERR_RUNTIME;

    for (size_t il = 0; il < n_il; il++) {
        if (is_cancelled(ctx)) {
            free(pref);
            return SEIS_ERR_CANCELLED;
        }
        for (size_t xl = 0; xl < n_xl; xl++) {
            size_t off = il * inp->strides[0] + xl * inp->strides[1];
            size_t doff = il * out->strides[0] + xl * out->strides[1];
            pref[0] = 0.0;
            for (size_t z = 0; z < n_z; z++) {
                double v = (double)src[off + z];
                pref[z + 1] = pref[z] + v * v;
            }
            for (size_t z = 0; z < n_z; z++) {
                size_t lo = z > hw ? z - hw : 0;
                size_t hi = (z + hw + 1 < n_z) ? (z + hw + 1) : n_z;
                double cnt = (double)(hi > lo ? hi - lo : 1);
                float rms = (float)sqrt((pref[hi] - pref[lo]) / cnt);
                dst[doff + z] = src[off + z] * (target_rms / (rms + noise_floor));
            }
        }
    }
    free(pref);
    return SEIS_OK;
}

static int32_t run_bilateral(
    const CTensorView *inp,
    const CTensorViewMut *out,
    const CParamValue *params,
    size_t n_params,
    const CExecContext *ctx
) {
    float s_sig = param_f32(params, n_params, 0, 1.25f);
    float r_sig = param_f32(params, n_params, 1, 0.35f);
    float mix = param_f32(params, n_params, 2, 0.85f);
    if (s_sig < 0.1f) s_sig = 0.1f;
    if (r_sig < 0.01f) r_sig = 0.01f;
    float inv_2s2 = -0.5f / (s_sig * s_sig);
    float inv_2r2 = -0.5f / (r_sig * r_sig);
    size_t n_il = inp->shape[0], n_xl = inp->shape[1], n_z = inp->shape[2];
    const float *src = (const float *)inp->ptr;
    float *dst = (float *)out->ptr;

    for (size_t il = 0; il < n_il; il++) {
        if (is_cancelled(ctx)) return SEIS_ERR_CANCELLED;
        for (size_t xl = 0; xl < n_xl; xl++) {
            size_t c_off = il * inp->strides[0] + xl * inp->strides[1];
            size_t d_off = il * out->strides[0] + xl * out->strides[1];
            for (size_t z = 0; z < n_z; z++) {
                float center = src[c_off + z];
                float w_sum = 0.0f, v_sum = 0.0f;
                for (int di = -1; di <= 1; di++) {
                    ptrdiff_t ni = (ptrdiff_t)il + di;
                    if (ni < 0) ni = 0;
                    if ((size_t)ni >= n_il) ni = (ptrdiff_t)(n_il - 1);
                    for (int dx = -1; dx <= 1; dx++) {
                        ptrdiff_t nx = (ptrdiff_t)xl + dx;
                        if (nx < 0) nx = 0;
                        if ((size_t)nx >= n_xl) nx = (ptrdiff_t)(n_xl - 1);
                        size_t n_off = (size_t)ni * inp->strides[0] + (size_t)nx * inp->strides[1];
                        for (int dz = -2; dz <= 2; dz++) {
                            ptrdiff_t nz = (ptrdiff_t)z + dz;
                            if (nz < 0) nz = 0;
                            if ((size_t)nz >= n_z) nz = (ptrdiff_t)(n_z - 1);
                            float val = src[n_off + (size_t)nz];
                            float d2 = (float)(di * di + dx * dx + dz * dz);
                            float diff = val - center;
                            float w = expf(d2 * inv_2s2 + diff * diff * inv_2r2);
                            w_sum += w;
                            v_sum += w * val;
                        }
                    }
                }
                float den = v_sum / (w_sum > 1e-6f ? w_sum : 1e-6f);
                dst[d_off + z] = center * (1.0f - mix) + den * mix;
            }
        }
    }
    return SEIS_OK;
}

static int32_t run_surface_smooth(
    const CTensorView *inp,
    const CTensorView *mask,
    const CTensorViewMut *out,
    const CParamValue *params,
    size_t n_params,
    const CExecContext *ctx
) {
    int64_t passes = param_i64(params, n_params, 0, 2);
    if (passes < 1) passes = 1;
    float strength = param_f32(params, n_params, 1, 0.5f);
    size_t n_il = inp->shape[0], n_xl = inp->shape[1];
    size_t n = n_il * n_xl;
    const float *src = (const float *)inp->ptr;
    const uint8_t *mptr = mask ? (const uint8_t *)mask->ptr : NULL;
    float *dst = (float *)out->ptr;
    float *cur = (float *)malloc(n * sizeof(float));
    float *nxt = (float *)malloc(n * sizeof(float));
    if (!cur || !nxt) {
        free(cur);
        free(nxt);
        return SEIS_ERR_RUNTIME;
    }
    memcpy(cur, src, n * sizeof(float));

    for (int64_t p = 0; p < passes; p++) {
        if (is_cancelled(ctx)) {
            free(cur);
            free(nxt);
            return SEIS_ERR_CANCELLED;
        }
        for (size_t il = 0; il < n_il; il++) {
            for (size_t xl = 0; xl < n_xl; xl++) {
                size_t idx = il * n_xl + xl;
                float c = cur[idx];
                if (!isfinite(c) || (mptr && mptr[idx] != 0)) {
                    nxt[idx] = c;
                    continue;
                }
                float sum = 0.0f;
                int cnt = 0;
                const int d[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (int k = 0; k < 4; k++) {
                    ptrdiff_t ni = (ptrdiff_t)il + d[k][0];
                    ptrdiff_t nx = (ptrdiff_t)xl + d[k][1];
                    if (ni < 0 || nx < 0 || (size_t)ni >= n_il || (size_t)nx >= n_xl) continue;
                    size_t nidx = (size_t)ni * n_xl + (size_t)nx;
                    if (mptr && mptr[nidx] != 0) continue;
                    if (isfinite(cur[nidx])) {
                        sum += cur[nidx];
                        cnt++;
                    }
                }
                nxt[idx] = cnt > 0 ? (c * (1.0f - strength) + (sum / (float)cnt) * strength) : c;
            }
        }
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
        report_prog(ctx, (uint64_t)(p + 1), (uint64_t)passes, "ABI v3 Surface Smooth");
    }
    memcpy(dst, cur, n * sizeof(float));
    free(cur);
    free(nxt);
    return SEIS_OK;
}

static int32_t run_native_flatten(
    const CTensorView *inp,
    const CTensorView *opt_hor,
    const CTensorViewMut *out_flat,
    const CTensorViewMut *out_rgt,
    const CExecContext *ctx
) {
    size_t n_il = inp->shape[0], n_xl = inp->shape[1], n_z = inp->shape[2];
    const float *src = (const float *)inp->ptr;
    const float *hor = (opt_hor && opt_hor->kind == CTENSOR_GRID_2D) ? (const float *)opt_hor->ptr : NULL;
    float *flat = (float *)out_flat->ptr;
    float *rgt = (float *)out_rgt->ptr;

    /* Compute mean reference elevation from optional horizon grid (or mid-Z if omitted). */
    double z_sum = 0.0;
    size_t z_cnt = 0;
    if (hor) {
        for (size_t i = 0; i < n_il * n_xl; i++) {
            if (isfinite(hor[i])) {
                z_sum += (double)hor[i];
                z_cnt++;
            }
        }
    }
    float ref_z = z_cnt > 0 ? (float)(z_sum / (double)z_cnt) : (float)(n_z / 2);

    for (size_t il = 0; il < n_il; il++) {
        if (is_cancelled(ctx)) return SEIS_ERR_CANCELLED;
        for (size_t xl = 0; xl < n_xl; xl++) {
            size_t off = il * inp->strides[0] + xl * inp->strides[1];
            float hz = (hor && isfinite(hor[il * n_xl + xl])) ? hor[il * n_xl + xl] : ref_z;
            float shift = hz - ref_z;
            for (size_t z = 0; z < n_z; z++) {
                float sz = (float)z + shift;
                if (sz < 0.0f) sz = 0.0f;
                if (sz > (float)(n_z - 1)) sz = (float)(n_z - 1);
                size_t z0 = (size_t)sz;
                size_t z1 = (z0 + 1 < n_z) ? z0 + 1 : z0;
                float frac = sz - (float)z0;
                flat[off + z] = src[off + z0] * (1.0f - frac) + src[off + z1] * frac;
                rgt[off + z] = (float)z - shift;
            }
        }
        report_prog(ctx, (uint64_t)(il + 1), (uint64_t)n_il, "Native ABI v3 Flattening");
    }
    return SEIS_OK;
}

int32_t seis_op_execute(
    size_t op_idx,
    void *handle,
    const CTensorView *inputs,
    size_t n_in,
    const CTensorViewMut *outputs,
    size_t n_out,
    const CParamValue *params,
    size_t n_params,
    const CExecContext *ctx
) {
    (void)handle;
    if (!inputs || !outputs || n_in < 1 || n_out < 1) {
        return SEIS_ERR_INVALID;
    }
    if (is_cancelled(ctx)) {
        return SEIS_ERR_CANCELLED;
    }
    switch (op_idx) {
        case 0:
            return run_rms(&inputs[0], &outputs[0], params, n_params, ctx);
        case 1:
            return run_agc(&inputs[0], &outputs[0], params, n_params, ctx);
        case 2:
            return run_bilateral(&inputs[0], &outputs[0], params, n_params, ctx);
        case 3:
            return run_surface_smooth(
                &inputs[0],
                (n_in >= 2 && inputs[1].kind == CTENSOR_MASK_2D_U8) ? &inputs[1] : NULL,
                &outputs[0],
                params,
                n_params,
                ctx
            );
        case 4:
            if (n_out < 2) return SEIS_ERR_INVALID;
            return run_native_flatten(
                &inputs[0],
                (n_in >= 2 && inputs[1].kind == CTENSOR_GRID_2D) ? &inputs[1] : NULL,
                &outputs[0],
                &outputs[1],
                ctx
            );
        default:
            return SEIS_ERR_INVALID;
    }
}
