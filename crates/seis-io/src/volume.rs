use rayon::prelude::*;
use seis_core::{SliceAxis, SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VolumeStats {
    pub min: f32,
    pub max: f32,
    pub rms: f32,
    pub p98_abs: f32,
}

impl Default for VolumeStats {
    fn default() -> Self {
        Self {
            min: -1.0,
            max: 1.0,
            rms: 0.25,
            p98_abs: 1.0,
        }
    }
}

/// Abstract seismic volume store (implemented by in-memory cubes and out-of-core bricked stores).
pub trait VolumeStore: Send + Sync {
    fn survey(&self) -> &SurvInfo;
    fn stats(&self) -> VolumeStats;
    fn read_brick(&self, sampling: TrcKeyZSampling) -> VolumeBrick;
    fn read_slice(&self, axis: SliceAxis, index: usize) -> SliceData;
    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32>;

    /// Number of stored 3D LOD mipmap levels (`1` = full-res only; `2` or `3` for `SEISBRK2`).
    fn lod_count(&self) -> usize {
        1
    }

    /// Read a 2D slice at precomputed LOD level `lod_level` (`0` = full-res, `1` = 2x, `2` = 4x)
    /// when backed by a `SEISBRK2` bricked store; falls back to full-res `read_slice`.
    fn read_slice_lod(&self, axis: SliceAxis, index: usize, lod_level: usize) -> SliceData {
        let _ = lod_level;
        self.read_slice(axis, index)
    }

    /// Warm the internal brick cache for `(axis, index)` without allocating a full 2D slice buffer.
    /// Intended for background predictive prefetching during interactive slice scrubbing.
    fn prefetch_slice(&self, _axis: SliceAxis, _index: usize) {}

    /// Read a whole-survey brick bounded to at most `max_voxels` for GPU 3D volume raymarching,
    /// using precomputed `SEISBRK2` 2x/4x LOD mipmaps when available.
    fn read_brick_for_gpu_cloud(&self, max_voxels: usize) -> VolumeBrick {
        let s = self.survey();
        let full_voxels = s.n_il().saturating_mul(s.n_xl()).saturating_mul(s.n_z());
        let full = self.read_brick(s.full_sampling());
        if full_voxels <= max_voxels.max(1) {
            return full;
        }
        let mut stride = 2usize;
        while s.n_il().div_ceil(stride)
            * s.n_xl().div_ceil(stride)
            * s.n_z().div_ceil(stride)
            > max_voxels.max(1)
            && stride < 8
        {
            stride *= 2;
        }
        downsample_brick_box(&full, stride)
    }
}

/// Box-filter downsample a `VolumeBrick` by an integer factor `stride` along all 3 axes.
pub fn downsample_brick_box(src: &VolumeBrick, stride: usize) -> VolumeBrick {
    let s = stride.max(1);
    if s == 1 {
        return src.clone();
    }
    let ni = src.layout.n_il.div_ceil(s).max(1);
    let nx = src.layout.n_xl.div_ceil(s).max(1);
    let nz = src.layout.n_z.div_ceil(s).max(1);
    let mut out = VolumeBrick::zeros(ni, nx, nz);
    for i in 0..ni {
        let i0 = i * s;
        let i1 = (i0 + s).min(src.layout.n_il);
        for x in 0..nx {
            let x0 = x * s;
            let x1 = (x0 + s).min(src.layout.n_xl);
            let dst = out.trace_mut(i, x);
            for z in 0..nz {
                let z0 = z * s;
                let z1 = (z0 + s).min(src.layout.n_z);
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for ii in i0..i1 {
                    for xx in x0..x1 {
                        let trc = src.trace(ii, xx);
                        for &v in &trc[z0..z1] {
                            if v.is_finite() {
                                sum += v;
                                cnt += 1;
                            }
                        }
                    }
                }
                dst[z] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
            }
        }
    }
    out
}

/// Contiguous in-memory 3D seismic cube backed by `VolumeBrick`.
#[derive(Debug, Clone)]
pub struct InMemoryVolume {
    survey: SurvInfo,
    brick: VolumeBrick,
    stats: VolumeStats,
}

impl InMemoryVolume {
    pub fn new(survey: SurvInfo, brick: VolumeBrick) -> Self {
        assert_eq!(brick.layout.n_il, survey.n_il());
        assert_eq!(brick.layout.n_xl, survey.n_xl());
        assert_eq!(brick.layout.n_z, survey.n_z());
        let stats = compute_volume_stats(&brick.data);
        Self {
            survey,
            brick,
            stats,
        }
    }

    pub fn brick(&self) -> &VolumeBrick {
        &self.brick
    }
}

impl VolumeStore for InMemoryVolume {
    fn survey(&self) -> &SurvInfo {
        &self.survey
    }

    fn stats(&self) -> VolumeStats {
        self.stats
    }

    fn read_brick(&self, sampling: TrcKeyZSampling) -> VolumeBrick {
        let n_il = sampling.n_il();
        let n_xl = sampling.n_xl();
        let n_z = sampling.n_z();
        let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);

        for il in 0..n_il {
            let src_il = sampling.il_start + il;
            for xl in 0..n_xl {
                let src_xl = sampling.xl_start + xl;
                let src_trc = self.brick.trace(src_il, src_xl);
                let dst_trc = out.trace_mut(il, xl);
                dst_trc.copy_from_slice(&src_trc[sampling.z_start..sampling.z_end]);
            }
        }
        out
    }

    fn read_slice(&self, axis: SliceAxis, index: usize) -> SliceData {
        match axis {
            SliceAxis::Inline => {
                let il = self.survey.inline.clamp_index(index);
                let width = self.survey.n_xl();
                let height = self.survey.n_z();
                let mut values = vec![0.0f32; width * height];
                values
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(z, row)| {
                        for (xl, dst) in row.iter_mut().enumerate() {
                            *dst = self.brick.get(il, xl, z);
                        }
                    });
                SliceData::new(axis, il, width, height, values)
            }
            SliceAxis::Crossline => {
                let xl = self.survey.crossline.clamp_index(index);
                let width = self.survey.n_il();
                let height = self.survey.n_z();
                let mut values = vec![0.0f32; width * height];
                values
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(z, row)| {
                        for (il, dst) in row.iter_mut().enumerate() {
                            *dst = self.brick.get(il, xl, z);
                        }
                    });
                SliceData::new(axis, xl, width, height, values)
            }
            SliceAxis::ZSlice => {
                let z = self.survey.z.clamp_index(index);
                let width = self.survey.n_xl();
                let height = self.survey.n_il();
                let mut values = vec![0.0f32; width * height];
                values
                    .par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(il, row)| {
                        for (xl, dst) in row.iter_mut().enumerate() {
                            *dst = self.brick.get(il, xl, z);
                        }
                    });
                SliceData::new(axis, z, width, height, values)
            }
        }
    }

    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32> {
        let il = self.survey.inline.clamp_index(il);
        let xl = self.survey.crossline.clamp_index(xl);
        self.brick.trace(il, xl).to_vec()
    }
}

fn compute_volume_stats(data: &[f32]) -> VolumeStats {
    if data.is_empty() {
        return VolumeStats::default();
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;

    // Subsample evenly up to ~200k values for fast percentile estimation.
    let stride = (data.len() / 200_000).max(1);
    let mut abs_sample = Vec::with_capacity((data.len() / stride) + 1);

    for (i, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum_sq += (v as f64) * (v as f64);
        count += 1;
        if i % stride == 0 {
            abs_sample.push(v.abs());
        }
    }

    if count == 0 {
        return VolumeStats::default();
    }

    let rms = (sum_sq / count as f64).sqrt() as f32;
    let p98_abs = if abs_sample.is_empty() {
        max.abs().max(min.abs()).max(1e-6)
    } else {
        let k = ((abs_sample.len() - 1) as f32 * 0.985) as usize;
        let (_, nth, _) = abs_sample.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        (*nth).max(1e-6)
    };

    VolumeStats {
        min,
        max,
        rms,
        p98_abs,
    }
}
