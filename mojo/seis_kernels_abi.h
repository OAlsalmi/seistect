/* ============================================================================
 * SeisTect Mojo / Native Kernel Plugin C-ABI v1 (mojo/seis_kernels_abi.h)
 *
 * Matches Rust `seis_core::BrickLayout`, `seis_attrib::CBrickView`,
 * `seis_attrib::CBrickViewMut`, and `seis_attrib::CKernelMeta` byte-for-byte.
 * ============================================================================ */
#ifndef SEISTECT_KERNELS_ABI_H
#define SEISTECT_KERNELS_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SEIS_MOJO_ABI_VERSION 1u
#define SEIS_MOJO_ABI_VERSION_V2 2u

typedef struct {
    size_t n_il;
    size_t n_xl;
    size_t n_z;
    size_t stride_il;
    size_t stride_xl;
} BrickLayout;

typedef struct {
    const float* ptr;
    BrickLayout layout;
    float dt_ms;
} CBrickView;

typedef struct {
    float* ptr;
    BrickLayout layout;
    float dt_ms;
} CBrickViewMut;

/* Colormap IDs: 0=Rwb, 1=Bwr, 2=Grayscale, 3=Spectrum, 4=Viridis, 5=Turbo, 6=Coherence */
typedef struct {
    char     name[64];
    char     description[160];
    size_t   il_stepout;
    size_t   xl_stepout;
    size_t   z_stepout;
    uint32_t colormap_id;
    uint32_t symmetric;
    uint32_t param_count;
    char     param_names[4][32];
    float    param_defaults[4];
    float    param_mins[4];
    float    param_maxs[4];
} CKernelMeta;

uint32_t seis_mojo_abi_version(void);
size_t   seis_mojo_kernel_count(void);
int32_t  seis_mojo_kernel_meta(size_t kernel_index, CKernelMeta* out_meta);
int32_t  seis_mojo_run_kernel(
    size_t kernel_index,
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    const float* params,
    size_t param_count
);

/* Optional accelerated built-in overrides */
int32_t seis_mojo_rms_energy(
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    size_t half_window
);

int32_t seis_mojo_similarity(
    const CBrickView* in_view,
    const CBrickViewMut* out_view,
    size_t il_stepout,
    size_t xl_stepout,
    size_t z_half_window
);

/* Optional ABI v2 Multi-Volume Kernel Entry Points (e.g. Seismic + Dip_IL + Dip_XL + RGT) */
size_t  seis_mojo_v2_kernel_count(void);
int32_t seis_mojo_v2_run_multi(
    size_t kernel_index,
    const CBrickView* inputs,
    size_t input_count,
    const CBrickViewMut* out_view,
    const float* params,
    size_t param_count
);

#ifdef __cplusplus
}
#endif

#endif /* SEISTECT_KERNELS_ABI_H */
