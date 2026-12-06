use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use seis_core::{ColormapPreset, VolumeBrick};
use thiserror::Error;

use crate::backend::{
    CBrickView, CBrickViewMut, ComputeBackend, CustomKernelInfo, CustomKernelParam, RustCpuBackend,
};
use crate::spec::AttributeKind;

/// Current SeisTect Mojo Plugin C-ABI version.
pub const SEIS_MOJO_ABI_VERSION: u32 = 1;

/// C-ABI metadata descriptor returned by `seis_mojo_kernel_meta(index, out_meta)` for each
/// custom user-defined Mojo kernel in a loaded shared library.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CKernelMeta {
    /// Null-terminated UTF-8 display name (e.g. `"Mojo 3D Sobel Fault"`).
    pub name: [u8; 64],
    /// Null-terminated UTF-8 short description shown in the UI.
    pub description: [u8; 160],
    /// Required spatial inline halo around the target slice.
    pub il_stepout: usize,
    /// Required spatial crossline halo around the target slice.
    pub xl_stepout: usize,
    /// Required vertical Z halo around the target slice.
    pub z_stepout: usize,
    /// Default colormap index (`0=Rwb, 1=Bwr, 2=Grayscale, 3=Spectrum, 4=Viridis, 5=Turbo, 6=Coherence`).
    pub colormap_id: u32,
    /// `1` if zero-centered symmetric clipping should be used, `0` for `min..max`.
    pub symmetric: u32,
    /// Number of interactive parameters (`0..=4`) exposed as UI sliders.
    pub param_count: u32,
    /// Null-terminated UTF-8 names for each parameter.
    pub param_names: [[u8; 32]; 4],
    pub param_defaults: [f32; 4],
    pub param_mins: [f32; 4],
    pub param_maxs: [f32; 4],
}

impl Default for CKernelMeta {
    fn default() -> Self {
        Self {
            name: [0; 64],
            description: [0; 160],
            il_stepout: 0,
            xl_stepout: 0,
            z_stepout: 0,
            colormap_id: 0,
            symmetric: 1,
            param_count: 0,
            param_names: [[0; 32]; 4],
            param_defaults: [0.0; 4],
            param_mins: [0.0; 4],
            param_maxs: [1.0; 4],
        }
    }
}

/// Optional C-ABI signature for `seis_mojo_abi_version`.
pub type MojoAbiVersionFn = unsafe extern "C" fn() -> u32;

/// C-ABI signature for `seis_mojo_rms_energy`. Returns `0` on success.
pub type MojoRmsEnergyFn = unsafe extern "C" fn(
    input: *const CBrickView,
    output: *const CBrickViewMut,
    half_window: usize,
) -> i32;

/// C-ABI signature for `seis_mojo_similarity`. Returns `0` on success.
pub type MojoSimilarityFn = unsafe extern "C" fn(
    input: *const CBrickView,
    output: *const CBrickViewMut,
    il_stepout: usize,
    xl_stepout: usize,
    z_half_window: usize,
) -> i32;

/// C-ABI signature for `seis_mojo_kernel_count`. Returns number of custom kernels exported.
pub type MojoKernelCountFn = unsafe extern "C" fn() -> usize;

/// C-ABI signature for `seis_mojo_kernel_meta`. Writes metadata for `kernel_index`; returns `0` on success.
pub type MojoKernelMetaFn = unsafe extern "C" fn(
    kernel_index: usize,
    out_meta: *mut CKernelMeta,
) -> i32;

/// C-ABI signature for `seis_mojo_run_kernel`. Runs custom kernel `kernel_index` over `input -> output`.
pub type MojoRunKernelFn = unsafe extern "C" fn(
    kernel_index: usize,
    input: *const CBrickView,
    output: *const CBrickViewMut,
    params: *const f32,
    param_count: usize,
) -> i32;

#[derive(Debug, Error)]
pub enum MojoLoadError {
    #[error("Failed to load Mojo shared library: {0}")]
    LoadLibrary(#[from] libloading::Error),
    #[error("Unsupported Mojo kernel ABI version {0} (expected {SEIS_MOJO_ABI_VERSION})")]
    UnsupportedAbi(u32),
    #[error("Mojo shared library exported no recognized seis_mojo_* symbols")]
    NoSymbols,
}

fn c_bytes_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

fn colormap_from_id(id: u32) -> ColormapPreset {
    match id {
        0 => ColormapPreset::SeismicRwb,
        1 => ColormapPreset::SeismicBwr,
        2 => ColormapPreset::Grayscale,
        3 => ColormapPreset::Spectrum,
        4 => ColormapPreset::Viridis,
        5 => ColormapPreset::Turbo,
        6 => ColormapPreset::Coherence,
        _ => ColormapPreset::SeismicRwb,
    }
}

fn parse_kernel_meta(index: usize, meta: &CKernelMeta) -> CustomKernelInfo {
    let name = {
        let s = c_bytes_to_string(&meta.name);
        if s.is_empty() {
            format!("Custom Kernel #{index}")
        } else {
            s
        }
    };
    let description = c_bytes_to_string(&meta.description);
    let pcount = (meta.param_count as usize).min(4);
    let mut params = Vec::with_capacity(pcount);
    for i in 0..pcount {
        let pname = {
            let s = c_bytes_to_string(&meta.param_names[i]);
            if s.is_empty() {
                format!("Param {}", i + 1)
            } else {
                s
            }
        };
        let min = meta.param_mins[i];
        let max = if meta.param_maxs[i] > min {
            meta.param_maxs[i]
        } else {
            min + 1.0
        };
        let default = meta.param_defaults[i].clamp(min, max);
        params.push(CustomKernelParam {
            name: pname,
            default,
            min,
            max,
        });
    }

    CustomKernelInfo {
        index,
        name,
        description,
        il_stepout: meta.il_stepout.min(16),
        xl_stepout: meta.xl_stepout.min(16),
        z_stepout: meta.z_stepout.min(64),
        colormap: colormap_from_id(meta.colormap_id),
        symmetric: meta.symmetric != 0,
        params,
    }
}

/// Dynamic C-ABI accelerator & custom-kernel plugin backend.
///
/// Dispatches accelerated built-in operators (`seis_mojo_rms_energy`, `seis_mojo_similarity`)
/// AND dynamically discovered custom user-defined kernels (`seis_mojo_kernel_count`,
/// `seis_mojo_kernel_meta`, `seis_mojo_run_kernel`) to a compiled Mojo shared library
/// (`libseis_mojo.so`), with zero-copy `CBrickView` pointers and automatic fallback to
/// `RustCpuBackend` for any unexported built-in operator.
pub struct MojoBackend {
    _library: Option<Arc<Library>>,
    library_path: Option<PathBuf>,
    label: String,
    rms_energy_fn: Option<MojoRmsEnergyFn>,
    similarity_fn: Option<MojoSimilarityFn>,
    run_kernel_fn: Option<MojoRunKernelFn>,
    custom_kernels: Vec<CustomKernelInfo>,
    fallback: RustCpuBackend,
}

// SAFETY: Resolved C function pointers inside an immutable loaded shared library are thread-safe
// as long as the Mojo kernels are pure functions over disjoint input/output brick buffers.
unsafe impl Send for MojoBackend {}
unsafe impl Sync for MojoBackend {}

impl MojoBackend {
    /// Load `libseis_mojo.so` (or `.dylib`/`.dll`) built from `mojo/seis_kernels.mojo`
    /// or any user-written Mojo kernel file implementing the SeisTect Mojo Plugin ABI v1.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, MojoLoadError> {
        let path_buf = path.as_ref().to_path_buf();
        // SAFETY: Loading a user-selected native shared library with matching C ABI.
        let lib = unsafe { Library::new(&path_buf)? };

        if let Ok(abi_fn) = unsafe { lib.get::<MojoAbiVersionFn>(b"seis_mojo_abi_version\0") } {
            let ver = unsafe { (*abi_fn)() };
            if ver != SEIS_MOJO_ABI_VERSION {
                return Err(MojoLoadError::UnsupportedAbi(ver));
            }
        }

        let rms_energy_fn = unsafe {
            lib.get::<MojoRmsEnergyFn>(b"seis_mojo_rms_energy\0")
                .ok()
                .map(|sym| *sym)
        };
        let similarity_fn = unsafe {
            lib.get::<MojoSimilarityFn>(b"seis_mojo_similarity\0")
                .ok()
                .map(|sym| *sym)
        };

        let kernel_count_fn = unsafe {
            lib.get::<MojoKernelCountFn>(b"seis_mojo_kernel_count\0")
                .ok()
                .map(|sym| *sym)
        };
        let kernel_meta_fn = unsafe {
            lib.get::<MojoKernelMetaFn>(b"seis_mojo_kernel_meta\0")
                .ok()
                .map(|sym| *sym)
        };
        let run_kernel_fn = unsafe {
            lib.get::<MojoRunKernelFn>(b"seis_mojo_run_kernel\0")
                .ok()
                .map(|sym| *sym)
        };

        let mut custom_kernels = Vec::new();
        if let (Some(count_fn), Some(meta_fn), Some(_)) =
            (kernel_count_fn, kernel_meta_fn, run_kernel_fn)
        {
            let count = unsafe { count_fn() }.min(64);
            for i in 0..count {
                let mut raw = CKernelMeta::default();
                let rc = unsafe { meta_fn(i, &mut raw) };
                if rc == 0 {
                    custom_kernels.push(parse_kernel_meta(i, &raw));
                }
            }
        }

        if rms_energy_fn.is_none() && similarity_fn.is_none() && custom_kernels.is_empty() {
            return Err(MojoLoadError::NoSymbols);
        }

        let accel_count = usize::from(rms_energy_fn.is_some()) + usize::from(similarity_fn.is_some());
        let label = if !custom_kernels.is_empty() && accel_count > 0 {
            format!("Mojo C-ABI ({} custom + {} accel)", custom_kernels.len(), accel_count)
        } else if !custom_kernels.is_empty() {
            format!("Mojo C-ABI ({} custom)", custom_kernels.len())
        } else {
            format!("Mojo C-ABI ({accel_count} accel)")
        };

        Ok(Self {
            _library: Some(Arc::new(lib)),
            library_path: Some(path_buf),
            label,
            rms_energy_fn,
            similarity_fn,
            run_kernel_fn,
            custom_kernels,
            fallback: RustCpuBackend,
        })
    }

    /// Construct directly from `extern "C"` function pointers (for static linking or FFI tests).
    pub fn from_fn_ptrs(
        rms_energy_fn: Option<MojoRmsEnergyFn>,
        similarity_fn: Option<MojoSimilarityFn>,
    ) -> Self {
        Self::from_full_fn_ptrs(rms_energy_fn, similarity_fn, None, None, None)
    }

    /// Construct directly from full Plugin ABI v1 `extern "C"` function pointers (for tests / static linking).
    pub fn from_full_fn_ptrs(
        rms_energy_fn: Option<MojoRmsEnergyFn>,
        similarity_fn: Option<MojoSimilarityFn>,
        kernel_count_fn: Option<MojoKernelCountFn>,
        kernel_meta_fn: Option<MojoKernelMetaFn>,
        run_kernel_fn: Option<MojoRunKernelFn>,
    ) -> Self {
        let mut custom_kernels = Vec::new();
        if let (Some(count_fn), Some(meta_fn), Some(_)) =
            (kernel_count_fn, kernel_meta_fn, run_kernel_fn)
        {
            let count = unsafe { count_fn() }.min(64);
            for i in 0..count {
                let mut raw = CKernelMeta::default();
                if unsafe { meta_fn(i, &mut raw) } == 0 {
                    custom_kernels.push(parse_kernel_meta(i, &raw));
                }
            }
        }
        Self {
            _library: None,
            library_path: None,
            label: format!("Mojo C-ABI ({} custom)", custom_kernels.len()),
            rms_energy_fn,
            similarity_fn,
            run_kernel_fn,
            custom_kernels,
            fallback: RustCpuBackend,
        }
    }
}

impl ComputeBackend for MojoBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn custom_kernels(&self) -> &[CustomKernelInfo] {
        &self.custom_kernels
    }

    fn has_accelerated_rms(&self) -> bool {
        self.rms_energy_fn.is_some()
    }

    fn has_accelerated_similarity(&self) -> bool {
        self.similarity_fn.is_some()
    }

    fn library_path(&self) -> Option<&Path> {
        self.library_path.as_deref()
    }

    fn compute_brick(&self, input: &VolumeBrick, kind: &AttributeKind, dt_ms: f32) -> VolumeBrick {
        match kind {
            AttributeKind::RmsEnergy { half_window } => {
                if let Some(f) = self.rms_energy_fn {
                    let mut out = VolumeBrick::zeros(
                        input.layout.n_il,
                        input.layout.n_xl,
                        input.layout.n_z,
                    );
                    let in_view = CBrickView {
                        ptr: input.data.as_ptr(),
                        layout: input.layout,
                        dt_ms,
                    };
                    let out_view = CBrickViewMut {
                        ptr: out.data.as_mut_ptr(),
                        layout: out.layout,
                        dt_ms,
                    };
                    // SAFETY: Both `in_view` and `out_view` point to valid owned contiguous buffers
                    // matching `layout.len()` for the duration of the synchronous FFI call.
                    let rc = unsafe { f(&in_view, &out_view, *half_window) };
                    if rc == 0 {
                        return out;
                    }
                }
                self.fallback.compute_brick(input, kind, dt_ms)
            }
            AttributeKind::Similarity {
                il_stepout,
                xl_stepout,
                z_half_window,
            } => {
                if let Some(f) = self.similarity_fn {
                    let mut out = VolumeBrick::zeros(
                        input.layout.n_il,
                        input.layout.n_xl,
                        input.layout.n_z,
                    );
                    let in_view = CBrickView {
                        ptr: input.data.as_ptr(),
                        layout: input.layout,
                        dt_ms,
                    };
                    let out_view = CBrickViewMut {
                        ptr: out.data.as_mut_ptr(),
                        layout: out.layout,
                        dt_ms,
                    };
                    // SAFETY: Valid contiguous buffers with matching layout for duration of call.
                    let rc =
                        unsafe { f(&in_view, &out_view, *il_stepout, *xl_stepout, *z_half_window) };
                    if rc == 0 {
                        return out;
                    }
                }
                self.fallback.compute_brick(input, kind, dt_ms)
            }
            AttributeKind::Custom {
                kernel_index,
                params,
                param_count,
                ..
            } => {
                if let Some(f) = self.run_kernel_fn {
                    let mut out = VolumeBrick::zeros(
                        input.layout.n_il,
                        input.layout.n_xl,
                        input.layout.n_z,
                    );
                    let in_view = CBrickView {
                        ptr: input.data.as_ptr(),
                        layout: input.layout,
                        dt_ms,
                    };
                    let out_view = CBrickViewMut {
                        ptr: out.data.as_mut_ptr(),
                        layout: out.layout,
                        dt_ms,
                    };
                    let pcount = (*param_count).min(4);
                    // SAFETY: `in_view`, `out_view`, and `params` remain valid for the FFI call.
                    let rc = unsafe {
                        f(
                            *kernel_index,
                            &in_view,
                            &out_view,
                            params.as_ptr(),
                            pcount,
                        )
                    };
                    if rc == 0 {
                        return out;
                    }
                }
                input.clone()
            }
            _ => self.fallback.compute_brick(input, kind, dt_ms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy_str(dst: &mut [u8], s: &str) {
        let bytes = s.as_bytes();
        let n = bytes.len().min(dst.len().saturating_sub(1));
        dst[..n].copy_from_slice(&bytes[..n]);
        dst[n] = 0;
    }

    unsafe extern "C" fn mock_mojo_rms(
        input: *const CBrickView,
        output: *const CBrickViewMut,
        half_window: usize,
    ) -> i32 {
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        let n_il = inp.layout.n_il;
        let n_xl = inp.layout.n_xl;
        let n_z = inp.layout.n_z;
        let in_slice = unsafe { std::slice::from_raw_parts(inp.ptr, inp.layout.len()) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out.ptr, out.layout.len()) };
        let hw = half_window.max(1);

        for il in 0..n_il {
            for xl in 0..n_xl {
                let off = inp.layout.offset(il, xl, 0);
                for z in 0..n_z {
                    let lo = z.saturating_sub(hw);
                    let hi = (z + hw + 1).min(n_z);
                    let mut acc = 0.0f32;
                    for k in lo..hi {
                        let v = in_slice[off + k];
                        acc += v * v;
                    }
                    out_slice[off + z] = (acc / (hi - lo) as f32).sqrt();
                }
            }
        }
        0
    }

    unsafe extern "C" fn mock_kernel_count() -> usize {
        1
    }

    unsafe extern "C" fn mock_kernel_meta(idx: usize, out_meta: *mut CKernelMeta) -> i32 {
        if idx != 0 || out_meta.is_null() {
            return -1;
        }
        let m = unsafe { &mut *out_meta };
        *m = CKernelMeta::default();
        copy_str(&mut m.name, "Mojo Gain Boost");
        copy_str(&mut m.description, "Multiplies amplitude by Gain parameter");
        m.colormap_id = 0;
        m.symmetric = 1;
        m.param_count = 1;
        copy_str(&mut m.param_names[0], "Gain");
        m.param_defaults[0] = 2.5;
        m.param_mins[0] = 0.5;
        m.param_maxs[0] = 5.0;
        0
    }

    unsafe extern "C" fn mock_run_kernel(
        idx: usize,
        input: *const CBrickView,
        output: *const CBrickViewMut,
        params: *const f32,
        param_count: usize,
    ) -> i32 {
        if idx != 0 {
            return -1;
        }
        let inp = unsafe { &*input };
        let out = unsafe { &*output };
        let gain = if param_count > 0 && !params.is_null() {
            unsafe { *params }
        } else {
            1.0
        };
        let in_slice = unsafe { std::slice::from_raw_parts(inp.ptr, inp.layout.len()) };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out.ptr, out.layout.len()) };
        for (d, &s) in out_slice.iter_mut().zip(in_slice.iter()) {
            *d = s * gain;
        }
        0
    }

    #[test]
    fn mojo_c_abi_rms_matches_rust_cpu_backend() {
        let mut brick = VolumeBrick::zeros(4, 4, 32);
        for il in 0..4 {
            for xl in 0..4 {
                for z in 0..32 {
                    brick.set(il, xl, z, ((il + xl + z) as f32 * 0.35).sin());
                }
            }
        }
        let kind = AttributeKind::RmsEnergy { half_window: 3 };
        let rust_out = RustCpuBackend.compute_brick(&brick, &kind, 4.0);
        let mojo_backend = MojoBackend::from_fn_ptrs(Some(mock_mojo_rms), None);
        let mojo_out = mojo_backend.compute_brick(&brick, &kind, 4.0);

        assert_eq!(rust_out.data.len(), mojo_out.data.len());
        for (a, b) in rust_out.data.iter().zip(mojo_out.data.iter()) {
            assert!((a - b).abs() < 1e-5, "a={a} b={b}");
        }
    }

    #[test]
    fn mojo_custom_kernel_discovery_and_execution() {
        let backend = MojoBackend::from_full_fn_ptrs(
            None,
            None,
            Some(mock_kernel_count),
            Some(mock_kernel_meta),
            Some(mock_run_kernel),
        );
        assert_eq!(backend.custom_kernels().len(), 1);
        let info = &backend.custom_kernels()[0];
        assert_eq!(info.name, "Mojo Gain Boost");
        assert_eq!(info.params.len(), 1);
        assert_eq!(info.params[0].name, "Gain");

        let mut brick = VolumeBrick::zeros(2, 2, 8);
        brick.set(1, 1, 4, 0.5);

        let kind = info.to_attribute_kind(Some([3.0, 0.0, 0.0, 0.0]));
        let out = backend.compute_brick(&brick, &kind, 4.0);
        assert!((out.get(1, 1, 4) - 1.5).abs() < 1e-6);
    }
}
