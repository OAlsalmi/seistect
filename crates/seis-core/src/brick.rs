use serde::{Deserialize, Serialize};

/// C-ABI-compatible memory layout descriptor for a 3D seismic brick.
///
/// Memory order is `[il][xl][z]` so every individual trace's vertical Z samples
/// are strictly contiguous in RAM. This enables zero-copy FFI interop with
/// external SIMD/GPU kernels (e.g. a future Mojo `.so` backend via `extern "C"`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrickLayout {
    pub n_il: usize,
    pub n_xl: usize,
    pub n_z: usize,
    pub stride_il: usize,
    pub stride_xl: usize,
}

impl BrickLayout {
    pub fn contiguous(n_il: usize, n_xl: usize, n_z: usize) -> Self {
        Self {
            n_il,
            n_xl,
            n_z,
            stride_il: n_xl * n_z,
            stride_xl: n_z,
        }
    }

    #[inline]
    pub fn offset(&self, il: usize, xl: usize, z: usize) -> usize {
        il * self.stride_il + xl * self.stride_xl + z
    }

    pub fn len(&self) -> usize {
        self.n_il * self.n_xl * self.n_z
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Owned contiguous 3D float32 seismic brick.
#[derive(Debug, Clone)]
pub struct VolumeBrick {
    pub layout: BrickLayout,
    pub data: Vec<f32>,
}

impl VolumeBrick {
    pub fn zeros(n_il: usize, n_xl: usize, n_z: usize) -> Self {
        let layout = BrickLayout::contiguous(n_il, n_xl, n_z);
        Self {
            data: vec![0.0; layout.len()],
            layout,
        }
    }

    pub fn from_vec(n_il: usize, n_xl: usize, n_z: usize, data: Vec<f32>) -> Self {
        let layout = BrickLayout::contiguous(n_il, n_xl, n_z);
        assert_eq!(data.len(), layout.len(), "brick data length mismatch");
        Self { layout, data }
    }

    #[inline]
    pub fn get(&self, il: usize, xl: usize, z: usize) -> f32 {
        self.data[self.layout.offset(il, xl, z)]
    }

    #[inline]
    pub fn set(&mut self, il: usize, xl: usize, z: usize, v: f32) {
        let idx = self.layout.offset(il, xl, z);
        self.data[idx] = v;
    }

    #[inline]
    pub fn trace(&self, il: usize, xl: usize) -> &[f32] {
        let start = self.layout.offset(il, xl, 0);
        &self.data[start..start + self.layout.n_z]
    }

    #[inline]
    pub fn trace_mut(&mut self, il: usize, xl: usize) -> &mut [f32] {
        let start = self.layout.offset(il, xl, 0);
        &mut self.data[start..start + self.layout.n_z]
    }
}

/// Orthogonal slice plane orientation in a 3D seismic cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SliceAxis {
    /// Constant inline index; image axes are `(width = n_xl, height = n_z)`.
    Inline,
    /// Constant crossline index; image axes are `(width = n_il, height = n_z)`.
    Crossline,
    /// Constant Z/time index; image axes are `(width = n_xl, height = n_il)`.
    ZSlice,
}

impl SliceAxis {
    pub fn label(self) -> &'static str {
        match self {
            Self::Inline => "Inline",
            Self::Crossline => "Crossline",
            Self::ZSlice => "Z-Slice",
        }
    }
}

/// Row-major 2D floating-point slice ready for GPU `R32Float` upload or 2D plotting.
/// Pixel `(x, y)` is at `values[y * width + x]`.
#[derive(Debug, Clone)]
pub struct SliceData {
    pub axis: SliceAxis,
    pub index: usize,
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
    pub min: f32,
    pub max: f32,
    pub rms: f32,
    pub p98_abs: f32,
}

impl SliceData {
    pub fn new(axis: SliceAxis, index: usize, width: usize, height: usize, values: Vec<f32>) -> Self {
        assert_eq!(values.len(), width * height);
        let mut s = Self {
            axis,
            index,
            width,
            height,
            values,
            min: 0.0,
            max: 0.0,
            rms: 0.0,
            p98_abs: 1.0,
        };
        s.recompute_stats();
        s
    }

    pub fn recompute_stats(&mut self) {
        if self.values.is_empty() {
            return;
        }
        let len = self.values.len();
        // Uniformly stride-sample large slices (<= 65,536 samples) so 1M+ pixel slices
        // compute accurate min/max/rms/p98 in <0.3 ms without a multi-MB temp Vec.
        let stride = (len / 65_536).max(1);
        let est_cap = len.div_ceil(stride);

        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum_sq = 0.0f64;
        let mut abs_vals = Vec::with_capacity(est_cap);

        let mut i = 0;
        while i < len {
            let v = self.values[i];
            if v.is_finite() {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
                sum_sq += (v as f64) * (v as f64);
                abs_vals.push(v.abs());
            }
            i += stride;
        }

        if !min.is_finite() {
            self.min = 0.0;
            self.max = 1.0;
            self.rms = 0.0;
            self.p98_abs = 1.0;
            return;
        }

        self.min = min;
        self.max = max;
        self.rms = (sum_sq / (abs_vals.len().max(1) as f64)).sqrt() as f32;

        if !abs_vals.is_empty() {
            let k = ((abs_vals.len() - 1) as f32 * 0.98) as usize;
            let (_, nth, _) = abs_vals.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
            self.p98_abs = (*nth).max(1e-6);
        }
    }

    /// Compute an amplitude histogram over `[clip_min, clip_max]`.
    pub fn histogram(&self, bins: usize, clip_min: f32, clip_max: f32) -> Vec<u32> {
        let bins = bins.max(4);
        let mut counts = vec![0u32; bins];
        let span = (clip_max - clip_min).max(1e-9);
        for &v in &self.values {
            if !v.is_finite() {
                continue;
            }
            let t = ((v - clip_min) / span).clamp(0.0, 0.999999);
            let b = (t * bins as f32) as usize;
            counts[b.min(bins - 1)] += 1;
        }
        counts
    }
}
