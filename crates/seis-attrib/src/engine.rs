use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use seis_core::{SliceAxis, SliceData, TrcKeyZSampling, VolumeBrick};
use seis_io::VolumeStore;
use seis_ops::{
    BackendPolicy, CancelToken, OpError, OperatorRegistry, ParamMap, TiledBrickExecutor,
};

use crate::backend::{ComputeBackend, CustomKernelInfo, RustCpuBackend};
use crate::spec::{AttributeKind, AttributeSpec};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    volume_gen: u64,
    spec: AttributeSpec,
    axis: SliceAxis,
    index: usize,
}

/// Live timing comparison between the active backend (e.g. Mojo C-ABI) and pure Rust CPU.
#[derive(Debug, Clone)]
pub struct BackendBenchmark {
    pub attribute_name: String,
    pub voxels: usize,
    pub active_backend: String,
    pub active_ms: f32,
    pub rust_ms: f32,
    pub speedup: f32,
    pub mega_voxels_per_sec: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct OpSliceCacheKey {
    volume_gen: u64,
    registry_ver: u64,
    backend: seis_ops::BackendKind,
    op_id: String,
    params_hash: u64,
    axis: SliceAxis,
    index: usize,
}

/// Demand-driven seismic attribute evaluation manager.
pub struct AttributeEngine {
    backend: Arc<dyn ComputeBackend>,
    cache: HashMap<CacheKey, SliceData>,
    lru: VecDeque<CacheKey>,
    op_cache: HashMap<OpSliceCacheKey, SliceData>,
    op_lru: VecDeque<OpSliceCacheKey>,
    max_entries: usize,
    volume_gen: u64,
    last_compute_ms: f32,
}

impl Default for AttributeEngine {
    fn default() -> Self {
        Self::new(Box::new(RustCpuBackend), 96)
    }
}

impl AttributeEngine {
    pub fn new(backend: Box<dyn ComputeBackend>, max_entries: usize) -> Self {
        Self {
            backend: Arc::from(backend),
            cache: HashMap::new(),
            lru: VecDeque::new(),
            op_cache: HashMap::new(),
            op_lru: VecDeque::new(),
            max_entries: max_entries.max(8),
            volume_gen: 1,
            last_compute_ms: 0.0,
        }
    }

    pub fn backend_arc(&self) -> Arc<dyn ComputeBackend> {
        self.backend.clone()
    }

    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    pub fn custom_kernels(&self) -> &[CustomKernelInfo] {
        self.backend.custom_kernels()
    }

    pub fn backend_accel_flags(&self) -> (bool, bool) {
        (
            self.backend.has_accelerated_rms(),
            self.backend.has_accelerated_similarity(),
        )
    }

    pub fn backend_library_path(&self) -> Option<&Path> {
        self.backend.library_path()
    }

    pub fn last_compute_ms(&self) -> f32 {
        self.last_compute_ms
    }

    pub fn set_backend(&mut self, backend: Box<dyn ComputeBackend>) {
        self.backend = Arc::from(backend);
        self.invalidate();
    }

    pub fn set_backend_arc(&mut self, backend: Arc<dyn ComputeBackend>) {
        self.backend = backend;
        self.invalidate();
    }

    /// Call whenever the active seismic volume is replaced.
    pub fn invalidate(&mut self) {
        self.volume_gen = self.volume_gen.wrapping_add(1);
        self.cache.clear();
        self.lru.clear();
        self.op_cache.clear();
        self.op_lru.clear();
    }

    /// Evaluate and LRU-cache a single 2D slice for ANY registered [`seis_ops::BrickKernel`]
    /// (Rust CPU, wgpu GPU, or hot-loaded Mojo ABI v3 plugin) using minimal halo reads.
    #[allow(clippy::too_many_arguments)]
    pub fn get_slice_for_operator(
        &mut self,
        registry: &OperatorRegistry,
        op_id: &str,
        params: &ParamMap,
        policy: BackendPolicy,
        inputs: &[Arc<dyn VolumeStore>],
        axis: SliceAxis,
        index: usize,
    ) -> Result<SliceData, OpError> {
        let primary = inputs
            .first()
            .ok_or_else(|| OpError::MissingInput("seismic".into()))?;
        let survey = primary.survey();
        let clamped_idx = match axis {
            SliceAxis::Inline => survey.inline.clamp_index(index),
            SliceAxis::Crossline => survey.crossline.clamp_index(index),
            SliceAxis::ZSlice => survey.z.clamp_index(index),
        };
        let kernel = registry.resolve_brick_kernel(op_id, policy)?;
        let resolved = params.resolve_against(&kernel.descriptor().params)?;
        let key = OpSliceCacheKey {
            volume_gen: self.volume_gen,
            registry_ver: registry.version(),
            backend: kernel.backend_kind(),
            op_id: kernel.descriptor().id.0.clone(),
            params_hash: resolved.canonical_hash(),
            axis,
            index: clamped_idx,
        };
        if let Some(cached) = self.op_cache.get(&key) {
            return Ok(cached.clone());
        }
        let t0 = Instant::now();
        let slice = TiledBrickExecutor::eval_slice(
            kernel.as_ref(),
            inputs,
            &resolved,
            axis,
            clamped_idx,
            &CancelToken::new(),
        )?;
        self.last_compute_ms = t0.elapsed().as_secs_f32() * 1000.0;
        if self.op_cache.len() >= self.max_entries
            && let Some(oldest) = self.op_lru.pop_front()
        {
            self.op_cache.remove(&oldest);
        }
        self.op_lru.push_back(key.clone());
        self.op_cache.insert(key, slice.clone());
        Ok(slice)
    }

    /// Run any built-in attribute or custom Mojo kernel across an entire 3D `VolumeBrick`
    /// (used for baking a custom kernel directly into the active 3D seismic volume).
    pub fn compute_full_brick(
        &mut self,
        input: &VolumeBrick,
        kind: &AttributeKind,
        dt_ms: f32,
    ) -> (VolumeBrick, f32) {
        let t0 = Instant::now();
        let out = self.backend.compute_brick(input, kind, dt_ms);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.last_compute_ms = ms;
        (out, ms)
    }

    /// Benchmark the active backend against `RustCpuBackend` on a real brick.
    pub fn benchmark_brick(
        &self,
        sample_brick: &VolumeBrick,
        kind: &AttributeKind,
        dt_ms: f32,
    ) -> BackendBenchmark {
        let voxels = sample_brick.layout.len();
        let t0 = Instant::now();
        let _ = self.backend.compute_brick(sample_brick, kind, dt_ms);
        let active_ms = (t0.elapsed().as_secs_f32() * 1000.0).max(0.001);

        let rust_ms = if matches!(kind, AttributeKind::Custom { .. }) {
            // For custom Mojo-only kernels, measure Rust Similarity as a reference baseline.
            let ref_kind = AttributeKind::Similarity {
                il_stepout: 1,
                xl_stepout: 1,
                z_half_window: 4,
            };
            let tr = Instant::now();
            let _ = RustCpuBackend.compute_brick(sample_brick, &ref_kind, dt_ms);
            (tr.elapsed().as_secs_f32() * 1000.0).max(0.001)
        } else {
            let tr = Instant::now();
            let _ = RustCpuBackend.compute_brick(sample_brick, kind, dt_ms);
            (tr.elapsed().as_secs_f32() * 1000.0).max(0.001)
        };

        let mvox = (voxels as f32 / 1_000_000.0) / (active_ms * 0.001);
        BackendBenchmark {
            attribute_name: kind.display_name().to_string(),
            voxels,
            active_backend: self.backend.name().to_string(),
            active_ms,
            rust_ms,
            speedup: rust_ms / active_ms,
            mega_voxels_per_sec: mvox,
        }
    }

    /// Fetch or compute an attribute slice on demand using only the minimal required
    /// sub-volume + spatial stepout halo.
    pub fn get_slice(
        &mut self,
        volume: &dyn VolumeStore,
        kind: &AttributeKind,
        axis: SliceAxis,
        index: usize,
    ) -> SliceData {
        let survey = volume.survey();
        let clamped_idx = match axis {
            SliceAxis::Inline => survey.inline.clamp_index(index),
            SliceAxis::Crossline => survey.crossline.clamp_index(index),
            SliceAxis::ZSlice => survey.z.clamp_index(index),
        };

        let key = CacheKey {
            volume_gen: self.volume_gen,
            spec: AttributeSpec::from_kind(kind),
            axis,
            index: clamped_idx,
        };

        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }

        let t0 = Instant::now();
        let slice = if matches!(kind, AttributeKind::RawAmplitude) {
            volume.read_slice(axis, clamped_idx)
        } else {
            self.compute_slice_uncached(volume, kind, axis, clamped_idx)
        };
        self.last_compute_ms = t0.elapsed().as_secs_f32() * 1000.0;

        self.insert_cache(key, slice.clone());
        slice
    }

    fn compute_slice_uncached(
        &self,
        volume: &dyn VolumeStore,
        kind: &AttributeKind,
        axis: SliceAxis,
        index: usize,
    ) -> SliceData {
        let survey = volume.survey();
        let (il_pad, xl_pad, z_pad) = kind.stepout();

        // Target minimal sub-volume for the requested slice.
        let target = match axis {
            SliceAxis::Inline => TrcKeyZSampling {
                il_start: index,
                il_end: index + 1,
                xl_start: 0,
                xl_end: survey.n_xl(),
                z_start: 0,
                z_end: survey.n_z(),
            },
            SliceAxis::Crossline => TrcKeyZSampling {
                il_start: 0,
                il_end: survey.n_il(),
                xl_start: index,
                xl_end: index + 1,
                z_start: 0,
                z_end: survey.n_z(),
            },
            SliceAxis::ZSlice => TrcKeyZSampling {
                il_start: 0,
                il_end: survey.n_il(),
                xl_start: 0,
                xl_end: survey.n_xl(),
                z_start: index,
                z_end: index + 1,
            },
        };

        let mut req = target.expanded(il_pad, xl_pad, z_pad, survey);
        if kind.needs_full_z() {
            req.z_start = 0;
            req.z_end = survey.n_z();
        }

        let input_brick = volume.read_brick(req);
        let computed = self.backend.compute_brick(&input_brick, kind, survey.z.step);

        // Extract the exact 2D slice out of the halo-padded computed brick.
        match axis {
            SliceAxis::Inline => {
                let local_il = index - req.il_start;
                let width = survey.n_xl();
                let height = survey.n_z();
                let mut values = vec![0.0f32; width * height];
                for z in 0..height {
                    let local_z = z - req.z_start;
                    let row_off = z * width;
                    for xl in 0..width {
                        let local_xl = xl - req.xl_start;
                        values[row_off + xl] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::Crossline => {
                let local_xl = index - req.xl_start;
                let width = survey.n_il();
                let height = survey.n_z();
                let mut values = vec![0.0f32; width * height];
                for z in 0..height {
                    let local_z = z - req.z_start;
                    let row_off = z * width;
                    for il in 0..width {
                        let local_il = il - req.il_start;
                        values[row_off + il] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::ZSlice => {
                let local_z = index - req.z_start;
                let width = survey.n_xl();
                let height = survey.n_il();
                let mut values = vec![0.0f32; width * height];
                for il in 0..height {
                    let local_il = il - req.il_start;
                    let row_off = il * width;
                    for xl in 0..width {
                        let local_xl = xl - req.xl_start;
                        values[row_off + xl] = computed.get(local_il, local_xl, local_z);
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
        }
    }

    fn insert_cache(&mut self, key: CacheKey, val: SliceData) {
        if self.cache.len() >= self.max_entries
            && let Some(oldest) = self.lru.pop_front()
        {
            self.cache.remove(&oldest);
        }
        self.lru.push_back(key.clone());
        self.cache.insert(key, val);
    }
}
