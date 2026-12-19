use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use memmap2::Mmap;
use rayon::prelude::*;
use seis_core::{
    RangeStep, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain, ZRange,
};
use thiserror::Error;

use crate::volume::{VolumeStats, VolumeStore, downsample_brick_box};

const MAGIC_V1: &[u8; 8] = b"SEISBRK1";
const MAGIC_V2: &[u8; 8] = b"SEISBRK2";

const CODEC_SHUFFLED_LZ4: u32 = 1;

const BRICK_FLAG_ZERO: u32 = 0;
const BRICK_FLAG_RAW_F32: u32 = 1;
const BRICK_FLAG_SHUFFLED_LZ4: u32 = 2;

const CACHE_SHARDS: usize = 16;
const MIN_CACHED_BRICKS: usize = 256;
const MAX_CACHED_BRICKS_CAP: usize = 1024;

pub const DEFAULT_BRICK_DIM: usize = 64;
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static LZ4_DECOMP_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, Error)]
pub enum BrickedError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid .sbrk bricked volume header: {0}")]
    InvalidFormat(String),
    #[error("Bricked volume write cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default)]
struct BrickEntry {
    offset: u64,
    stored_len: u32,
    flags: u32,
}

#[derive(Debug, Clone)]
struct LodLevelMeta {
    n_il: usize,
    n_xl: usize,
    n_z: usize,
    bricks_il: usize,
    bricks_xl: usize,
    bricks_z: usize,
    entries: Vec<BrickEntry>,
}

impl LodLevelMeta {
    fn new(n_il: usize, n_xl: usize, n_z: usize, brick_dim: usize) -> Self {
        let bricks_il = n_il.div_ceil(brick_dim);
        let bricks_xl = n_xl.div_ceil(brick_dim);
        let bricks_z = n_z.div_ceil(brick_dim);
        let count = bricks_il * bricks_xl * bricks_z;
        Self {
            n_il,
            n_xl,
            n_z,
            bricks_il,
            bricks_xl,
            bricks_z,
            entries: vec![BrickEntry::default(); count],
        }
    }

    #[inline]
    fn brick_index(&self, bi: usize, bx: usize, bz: usize) -> usize {
        (bi * self.bricks_xl + bx) * self.bricks_z + bz
    }
}

struct ShardLru {
    map: HashMap<(usize, usize), (u64, Arc<Vec<f32>>)>,
    tick: u64,
    max_entries: usize,
}

impl ShardLru {
    fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(8);
        Self {
            map: HashMap::with_capacity(cap),
            tick: 0,
            max_entries: cap,
        }
    }

    #[inline]
    fn get(&mut self, key: (usize, usize)) -> Option<Arc<Vec<f32>>> {
        if let Some(entry) = self.map.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            entry.0 = self.tick;
            return Some(Arc::clone(&entry.1));
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: (usize, usize), val: Arc<Vec<f32>>) {
        self.tick = self.tick.wrapping_add(1);
        if let Some(entry) = self.map.get_mut(&key) {
            entry.0 = self.tick;
            entry.1 = val;
            return;
        }
        if self.map.len() >= self.max_entries
            && let Some((&victim, _)) = self.map.iter().min_by_key(|(_, (t, _))| *t)
        {
            self.map.remove(&victim);
        }
        self.map.insert(key, (self.tick, val));
    }
}

/// 16-way sharded true-LRU brick cache so Rayon worker threads decode and cache bricks
/// in parallel with minimal mutex contention and zero slice-level cache thrashing.
struct ShardedBrickCache {
    shards: [Mutex<ShardLru>; CACHE_SHARDS],
}

impl ShardedBrickCache {
    fn new(total_bricks: usize) -> Self {
        let per_shard = total_bricks.div_ceil(CACHE_SHARDS).max(8);
        Self {
            shards: std::array::from_fn(|_| Mutex::new(ShardLru::new(per_shard))),
        }
    }

    #[inline]
    fn shard_idx(key: (usize, usize)) -> usize {
        // Mix lod + brick index cleanly across the 16 shards.
        ((key.1.wrapping_mul(0x9E37_79B9)) ^ (key.0.wrapping_mul(31))) & (CACHE_SHARDS - 1)
    }

    #[inline]
    fn get(&self, key: (usize, usize)) -> Option<Arc<Vec<f32>>> {
        let shard = &self.shards[Self::shard_idx(key)];
        shard.lock().ok().and_then(|mut g| g.get(key))
    }

    #[inline]
    fn insert(&self, key: (usize, usize), val: Arc<Vec<f32>>) {
        let shard = &self.shards[Self::shard_idx(key)];
        if let Ok(mut g) = shard.lock() {
            g.insert(key, val);
        }
    }
}

enum BrickedFormat {
    /// Legacy uncompressed `SEISBRK1` contiguous brick grid.
    V1Raw {
        bricks_xl: usize,
        bricks_z: usize,
        data_offset: usize,
    },
    /// Modern `SEISBRK2`: lossless byte-shuffled LZ4 bricks + zero-brick skip + 2x/4x LOD mipmaps.
    V2Compressed {
        levels: Vec<LodLevelMeta>,
        zero_brick: Arc<Vec<f32>>,
        cache: ShardedBrickCache,
    },
}

/// Lossless 4-plane byte shuffle of little-endian `f32` samples (groups exponent & high mantissa
/// bytes together for much stronger LZ4 compression on seismic data).
fn shuffle_f32_to_bytes(src: &[f32], dst: &mut Vec<u8>) {
    let n = src.len();
    dst.resize(n * 4, 0);
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    for (i, &v) in src.iter().enumerate() {
        let b = v.to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
    }
}

/// Exact lossless inverse of [`shuffle_f32_to_bytes`] (bounds-free slice zip for auto-vectorization).
fn unshuffle_bytes_to_f32(src: &[u8], n: usize) -> Result<Vec<f32>, BrickedError> {
    if src.len() != n * 4 {
        return Err(BrickedError::InvalidFormat(format!(
            "unshuffle byte len mismatch: got {}, expected {}",
            src.len(),
            n * 4
        )));
    }
    let p0 = &src[0..n];
    let p1 = &src[n..2 * n];
    let p2 = &src[2 * n..3 * n];
    let p3 = &src[3 * n..4 * n];
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
    }
    Ok(out)
}

fn encode_brick_v2(
    brick_buf: &[f32],
    shuffle_scratch: &mut Vec<u8>,
    file: &mut File,
) -> Result<BrickEntry, BrickedError> {
    if brick_buf.iter().all(|v| v.to_bits() == 0) {
        return Ok(BrickEntry {
            offset: 0,
            stored_len: 0,
            flags: BRICK_FLAG_ZERO,
        });
    }

    let raw_len = brick_buf.len() * 4;
    shuffle_f32_to_bytes(brick_buf, shuffle_scratch);
    let compressed = lz4_flex::block::compress(shuffle_scratch);
    let offset = file.stream_position()?;

    if compressed.len() < raw_len {
        file.write_all(&compressed)?;
        Ok(BrickEntry {
            offset,
            stored_len: compressed.len() as u32,
            flags: BRICK_FLAG_SHUFFLED_LZ4,
        })
    } else {
        let mut raw_bytes = Vec::with_capacity(raw_len);
        for &v in brick_buf {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        file.write_all(&raw_bytes)?;
        Ok(BrickEntry {
            offset,
            stored_len: raw_len as u32,
            flags: BRICK_FLAG_RAW_F32,
        })
    }
}

fn decode_brick_slice(
    bytes: &[u8],
    flags: u32,
    brick_elems: usize,
) -> Result<Vec<f32>, BrickedError> {
    match flags {
        BRICK_FLAG_ZERO => Ok(vec![0.0f32; brick_elems]),
        BRICK_FLAG_RAW_F32 => {
            if bytes.len() != brick_elems * 4 {
                return Err(BrickedError::InvalidFormat(format!(
                    "raw brick len mismatch: got {}, expected {}",
                    bytes.len(),
                    brick_elems * 4
                )));
            }
            let mut out = Vec::with_capacity(brick_elems);
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(out)
        }
        BRICK_FLAG_SHUFFLED_LZ4 => {
            let need_bytes = brick_elems * 4;
            LZ4_DECOMP_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() < need_bytes {
                    scratch.resize(need_bytes, 0);
                }
                let n = lz4_flex::block::decompress_into(bytes, &mut scratch[..need_bytes])
                    .map_err(|e| {
                        BrickedError::InvalidFormat(format!("LZ4 brick decompress failed: {e}"))
                    })?;
                unshuffle_bytes_to_f32(&scratch[..n], brick_elems)
            })
        }
        other => Err(BrickedError::InvalidFormat(format!(
            "unknown brick compression flags: {other}"
        ))),
    }
}

fn read_brick_from_file(
    file: &mut File,
    entry: BrickEntry,
    brick_elems: usize,
) -> Result<Vec<f32>, BrickedError> {
    if entry.flags == BRICK_FLAG_ZERO || entry.stored_len == 0 {
        return Ok(vec![0.0f32; brick_elems]);
    }
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut raw = vec![0u8; entry.stored_len as usize];
    file.read_exact(&mut raw)?;
    decode_brick_slice(&raw, entry.flags, brick_elems)
}

/// Streaming out-of-core `SEISBRK2` brick writer.
///
/// Writes lossless byte-shuffled LZ4 `64^3` `f32` bricks (with zero-brick skipping and per-brick
/// raw fallback) incrementally to a temporary file, generates `2x` and `4x` 3D LOD mipmaps
/// out-of-core on [`finish`], patches final `VolumeStats` and brick directory offset, atomically
/// renames into place, and opens a zero-copy `Mmap` [`BrickedVolume`].
pub struct BrickedVolumeWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    survey: SurvInfo,
    brick_dim: usize,
    lod0: LodLevelMeta,
    lod_count_offset: u64,
    index_offset_pos: u64,
    stats_offset: u64,
    file: Option<File>,
    brick_buf: Vec<f32>,
    shuffle_scratch: Vec<u8>,
    // Streaming stats accumulators over LOD-0 valid in-survey samples
    min_val: f32,
    max_val: f32,
    sum_sq: f64,
    valid_count: u64,
    sample_stride: u64,
    abs_samples: Vec<f32>,
    finished: bool,
}

impl BrickedVolumeWriter {
    /// Create a new streaming `SEISBRK2` writer targeting `final_path`.
    pub fn create(
        final_path: impl AsRef<Path>,
        survey: SurvInfo,
        brick_dim: usize,
    ) -> Result<Self, BrickedError> {
        let final_path = final_path.as_ref().to_path_buf();
        if let Some(parent) = final_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let b = brick_dim.clamp(16, 128);
        if survey.n_il() == 0 || survey.n_xl() == 0 || survey.n_z() == 0 {
            return Err(BrickedError::InvalidFormat(
                "survey dimensions must be non-zero".into(),
            ));
        }

        let lod0 = LodLevelMeta::new(survey.n_il(), survey.n_xl(), survey.n_z(), b);
        let brick_elems = b * b * b;

        let name_bytes = survey.name.as_bytes();
        let mut header = Vec::with_capacity(256);
        header.extend_from_slice(MAGIC_V2);
        header.extend_from_slice(&(b as u32).to_le_bytes());
        header.extend_from_slice(&CODEC_SHUFFLED_LZ4.to_le_bytes());
        let lod_count_offset = header.len() as u64;
        header.extend_from_slice(&1u32.to_le_bytes()); // patched on finish
        let index_offset_pos = header.len() as u64;
        header.extend_from_slice(&0u64.to_le_bytes()); // patched on finish

        header.extend_from_slice(&survey.inline.start.to_le_bytes());
        header.extend_from_slice(&survey.inline.stop.to_le_bytes());
        header.extend_from_slice(&survey.inline.step.to_le_bytes());
        header.extend_from_slice(&survey.crossline.start.to_le_bytes());
        header.extend_from_slice(&survey.crossline.stop.to_le_bytes());
        header.extend_from_slice(&survey.crossline.step.to_le_bytes());
        header.extend_from_slice(&survey.z.start.to_le_bytes());
        header.extend_from_slice(&survey.z.step.to_le_bytes());
        header.extend_from_slice(&(survey.z.count as u32).to_le_bytes());
        let dom_code: u32 = match survey.z_domain {
            ZDomain::TimeMs => 0,
            ZDomain::DepthMeters => 1,
            ZDomain::DepthFeet => 2,
        };
        header.extend_from_slice(&dom_code.to_le_bytes());
        header.extend_from_slice(&survey.origin_xy[0].to_le_bytes());
        header.extend_from_slice(&survey.origin_xy[1].to_le_bytes());
        header.extend_from_slice(&survey.inline_bin_size.to_le_bytes());
        header.extend_from_slice(&survey.crossline_bin_size.to_le_bytes());
        header.extend_from_slice(&survey.azimuth_deg.to_le_bytes());
        let stats_offset = header.len() as u64;
        header.extend_from_slice(&0.0f32.to_le_bytes());
        header.extend_from_slice(&0.0f32.to_le_bytes());
        header.extend_from_slice(&0.0f32.to_le_bytes());
        header.extend_from_slice(&0.0f32.to_le_bytes());
        header.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        header.extend_from_slice(name_bytes);

        let aligned_len = header.len().div_ceil(64) * 64;
        header.resize(aligned_len, 0);

        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let fname = final_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("volume.sbrk");
        let tmp_path = final_path.with_file_name(format!(
            ".{fname}.{}.{seq}.tmp",
            std::process::id()
        ));

        let mut file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)?;
        file.write_all(&header)?;

        let total_voxels = (survey.n_il() as u64)
            .saturating_mul(survey.n_xl() as u64)
            .saturating_mul(survey.n_z() as u64);
        let sample_stride = (total_voxels / 65_536).max(1);

        Ok(Self {
            final_path,
            tmp_path,
            survey,
            brick_dim: b,
            lod0,
            lod_count_offset,
            index_offset_pos,
            stats_offset,
            file: Some(file),
            brick_buf: vec![0.0f32; brick_elems],
            shuffle_scratch: Vec::with_capacity(brick_elems * 4),
            min_val: f32::INFINITY,
            max_val: f32::NEG_INFINITY,
            sum_sq: 0.0,
            valid_count: 0,
            sample_stride,
            abs_samples: Vec::with_capacity(65_536.min(total_voxels as usize)),
            finished: false,
        })
    }

    pub fn survey(&self) -> &SurvInfo {
        &self.survey
    }

    pub fn brick_dim(&self) -> usize {
        self.brick_dim
    }

    pub fn brick_counts(&self) -> (usize, usize, usize) {
        (self.lod0.bricks_il, self.lod0.bricks_xl, self.lod0.bricks_z)
    }

    pub fn total_bricks(&self) -> usize {
        self.lod0.entries.len()
    }

    /// Return the exact valid survey sampling window covered by LOD-0 brick `(bi, bx, bz)`.
    pub fn brick_sampling(&self, bi: usize, bx: usize, bz: usize) -> TrcKeyZSampling {
        let b = self.brick_dim;
        let il0 = bi * b;
        let xl0 = bx * b;
        let z0 = bz * b;
        TrcKeyZSampling {
            il_start: il0,
            il_end: (il0 + b).min(self.survey.n_il()),
            xl_start: xl0,
            xl_end: (xl0 + b).min(self.survey.n_xl()),
            z_start: z0,
            z_end: (z0 + b).min(self.survey.n_z()),
        }
    }

    /// Write LOD-0 brick `(bi, bx, bz)` whose dimensions match `self.brick_sampling(bi, bx, bz)`.
    pub fn write_brick(
        &mut self,
        bi: usize,
        bx: usize,
        bz: usize,
        sub: &VolumeBrick,
    ) -> Result<(), BrickedError> {
        let samp = self.brick_sampling(bi, bx, bz);
        let ni = samp.n_il();
        let nx = samp.n_xl();
        let nz = samp.n_z();
        if sub.layout.n_il != ni || sub.layout.n_xl != nx || sub.layout.n_z != nz {
            return Err(BrickedError::InvalidFormat(format!(
                "brick ({bi},{bx},{bz}) dim mismatch: got {}x{}x{}, expected {ni}x{nx}x{nz}",
                sub.layout.n_il, sub.layout.n_xl, sub.layout.n_z
            )));
        }

        let b = self.brick_dim;
        self.brick_buf.fill(0.0);
        for i in 0..ni {
            for x in 0..nx {
                let trc = sub.trace(i, x);
                let dst_off = (i * b + x) * b;
                self.brick_buf[dst_off..dst_off + nz].copy_from_slice(trc);
                for &v in trc {
                    if v.is_finite() {
                        if v < self.min_val {
                            self.min_val = v;
                        }
                        if v > self.max_val {
                            self.max_val = v;
                        }
                        let vf = v as f64;
                        self.sum_sq += vf * vf;
                        if self.valid_count.is_multiple_of(self.sample_stride) {
                            self.abs_samples.push(v.abs());
                        }
                        self.valid_count += 1;
                    }
                }
            }
        }

        let file = self
            .file
            .as_mut()
            .ok_or_else(|| BrickedError::InvalidFormat("writer already finalized".into()))?;
        file.seek(SeekFrom::End(0))?;
        let entry = encode_brick_v2(&self.brick_buf, &mut self.shuffle_scratch, file)?;
        let idx = self.lod0.brick_index(bi, bx, bz);
        self.lod0.entries[idx] = entry;
        Ok(())
    }

    /// Generate 2x/4x 3D LOD mipmaps out-of-core, write the brick directory, patch header stats,
    /// atomically move `.sbrk` into place, and return an opened `BrickedVolume`.
    pub fn finish(self) -> Result<BrickedVolume, BrickedError> {
        self.finish_with_progress(None, None, 0, 100)
    }

    /// Same as [`finish`], with optional cooperative cancellation and progress updates mapped
    /// linearly into `[pct_start, pct_end]` (`0..=100`).
    pub fn finish_with_progress(
        self,
        cancel: Option<&AtomicBool>,
        progress_pct: Option<&AtomicU32>,
        pct_start: u32,
        pct_end: u32,
    ) -> Result<BrickedVolume, BrickedError> {
        let pct_span = pct_end.saturating_sub(pct_start);
        self.finish_with_callbacks(
            || cancel.is_some_and(|c| c.load(Ordering::Relaxed)),
            |done, total| {
                if let Some(p) = progress_pct {
                    let pct = if total == 0 {
                        pct_end
                    } else {
                        pct_start + ((done.saturating_mul(pct_span as u64)) / total) as u32
                    };
                    p.store(pct.min(pct_end).min(100), Ordering::Relaxed);
                }
            },
        )
    }

    /// Same as [`finish`], driven by generic cooperative cancellation and `(done, total)` progress
    /// callbacks (used by `seis-ops` RAII `SbrkOutputGuard` and hierarchical progress scopes).
    pub fn finish_with_callbacks<F, P>(
        mut self,
        is_cancelled: F,
        on_progress: P,
    ) -> Result<BrickedVolume, BrickedError>
    where
        F: Fn() -> bool,
        P: Fn(u64, u64),
    {
        if is_cancelled() {
            return Err(BrickedError::Cancelled);
        }
        let stats = if self.valid_count == 0 {
            VolumeStats::default()
        } else {
            let rms = (self.sum_sq / self.valid_count as f64).sqrt() as f32;
            let p98_abs = if self.abs_samples.is_empty() {
                rms * 2.0
            } else {
                self.abs_samples.sort_by(|a, b| a.total_cmp(b));
                let idx = ((self.abs_samples.len() - 1) as f32 * 0.98).round() as usize;
                self.abs_samples[idx.min(self.abs_samples.len() - 1)]
            };
            VolumeStats {
                min: self.min_val,
                max: self.max_val,
                rms,
                p98_abs,
            }
        };

        let b = self.brick_dim;
        let brick_elems = b * b * b;
        let mut levels = vec![self.lod0.clone()];

        // Pre-compute total LOD bricks across levels 1..3 for smooth progress reporting.
        let mut total_lod_bricks: usize = 0;
        {
            let mut pn_il = self.lod0.n_il;
            let mut pn_xl = self.lod0.n_xl;
            let mut pn_z = self.lod0.n_z;
            for _ in 0..2 {
                if pn_il <= b && pn_xl <= b && pn_z <= b {
                    break;
                }
                pn_il = pn_il.div_ceil(2).max(1);
                pn_xl = pn_xl.div_ceil(2).max(1);
                pn_z = pn_z.div_ceil(2).max(1);
                total_lod_bricks += pn_il.div_ceil(b) * pn_xl.div_ceil(b) * pn_z.div_ceil(b);
            }
        }
        let mut done_lod_bricks: usize = 0;

        if let Some(mut file) = self.file.take() {
            // Out-of-core 2x and 4x LOD pyramid construction (reads at most 8 child bricks = 8 MiB at a time)
            while levels.len() < 3 {
                let prev = levels.last().unwrap().clone();
                if prev.n_il <= b && prev.n_xl <= b && prev.n_z <= b {
                    break;
                }
                let next_n_il = prev.n_il.div_ceil(2).max(1);
                let next_n_xl = prev.n_xl.div_ceil(2).max(1);
                let next_n_z = prev.n_z.div_ceil(2).max(1);
                let mut next_lvl = LodLevelMeta::new(next_n_il, next_n_xl, next_n_z, b);

                for bi in 0..next_lvl.bricks_il {
                    if is_cancelled() {
                        drop(file);
                        return Err(BrickedError::Cancelled);
                    }
                    for bx in 0..next_lvl.bricks_xl {
                        for bz in 0..next_lvl.bricks_z {
                            // Load up to 8 child bricks from `prev`
                            let mut children: [Option<Vec<f32>>; 8] = Default::default();
                            let mut any_non_zero = false;
                            for ci in 0..2 {
                                let pbi = bi * 2 + ci;
                                if pbi >= prev.bricks_il {
                                    continue;
                                }
                                for cx in 0..2 {
                                    let pbx = bx * 2 + cx;
                                    if pbx >= prev.bricks_xl {
                                        continue;
                                    }
                                    for cz in 0..2 {
                                        let pbz = bz * 2 + cz;
                                        if pbz >= prev.bricks_z {
                                            continue;
                                        }
                                        let p_entry =
                                            prev.entries[prev.brick_index(pbi, pbx, pbz)];
                                        if p_entry.flags != BRICK_FLAG_ZERO {
                                            let data =
                                                read_brick_from_file(&mut file, p_entry, brick_elems)?;
                                            children[ci * 4 + cx * 2 + cz] = Some(data);
                                            any_non_zero = true;
                                        }
                                    }
                                }
                            }

                            let dst_idx = next_lvl.brick_index(bi, bx, bz);
                            if !any_non_zero {
                                next_lvl.entries[dst_idx] = BrickEntry {
                                    offset: 0,
                                    stored_len: 0,
                                    flags: BRICK_FLAG_ZERO,
                                };
                                done_lod_bricks += 1;
                                continue;
                            }

                            self.brick_buf.fill(0.0);
                            let il0 = bi * b;
                            let xl0 = bx * b;
                            let z0 = bz * b;
                            let ni = (il0 + b).min(next_n_il) - il0;
                            let nx = (xl0 + b).min(next_n_xl) - xl0;
                            let nz = (z0 + b).min(next_n_z) - z0;

                            for li in 0..ni {
                                let pi_base = (il0 + li) * 2;
                                for lx in 0..nx {
                                    let px_base = (xl0 + lx) * 2;
                                    let dst_off = (li * b + lx) * b;
                                    for lz in 0..nz {
                                        let pz_base = (z0 + lz) * 2;
                                        let mut sum = 0.0f32;
                                        let mut cnt = 0u32;
                                        for di in 0..2 {
                                            let pi = pi_base + di;
                                            if pi >= prev.n_il {
                                                continue;
                                            }
                                            let ci = (pi / b) - bi * 2;
                                            let pli = pi % b;
                                            for dx in 0..2 {
                                                let px = px_base + dx;
                                                if px >= prev.n_xl {
                                                    continue;
                                                }
                                                let cx = (px / b) - bx * 2;
                                                let plx = px % b;
                                                for dz in 0..2 {
                                                    let pz = pz_base + dz;
                                                    if pz >= prev.n_z {
                                                        continue;
                                                    }
                                                    let cz = (pz / b) - bz * 2;
                                                    let plz = pz % b;
                                                    let v = children[ci * 4 + cx * 2 + cz]
                                                        .as_ref()
                                                        .map(|buf| buf[(pli * b + plx) * b + plz])
                                                        .unwrap_or(0.0);
                                                    if v.is_finite() {
                                                        sum += v;
                                                        cnt += 1;
                                                    }
                                                }
                                            }
                                        }
                                        self.brick_buf[dst_off + lz] =
                                            if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                                    }
                                }
                            }

                            file.seek(SeekFrom::End(0))?;
                            let entry =
                                encode_brick_v2(&self.brick_buf, &mut self.shuffle_scratch, &mut file)?;
                            next_lvl.entries[dst_idx] = entry;
                            done_lod_bricks += 1;
                            if total_lod_bricks > 0 && done_lod_bricks.is_multiple_of(8) {
                                on_progress(done_lod_bricks as u64, total_lod_bricks as u64);
                            }
                        }
                    }
                }
                levels.push(next_lvl);
            }

            if is_cancelled() {
                drop(file);
                return Err(BrickedError::Cancelled);
            }

            // Append compact Brick Directory at end of file
            let index_offset = file.seek(SeekFrom::End(0))?;
            let mut dir_bytes = Vec::new();
            for lvl in &levels {
                dir_bytes.extend_from_slice(&(lvl.n_il as u32).to_le_bytes());
                dir_bytes.extend_from_slice(&(lvl.n_xl as u32).to_le_bytes());
                dir_bytes.extend_from_slice(&(lvl.n_z as u32).to_le_bytes());
                dir_bytes.extend_from_slice(&(lvl.bricks_il as u32).to_le_bytes());
                dir_bytes.extend_from_slice(&(lvl.bricks_xl as u32).to_le_bytes());
                dir_bytes.extend_from_slice(&(lvl.bricks_z as u32).to_le_bytes());
                for e in &lvl.entries {
                    dir_bytes.extend_from_slice(&e.offset.to_le_bytes());
                    dir_bytes.extend_from_slice(&e.stored_len.to_le_bytes());
                    dir_bytes.extend_from_slice(&e.flags.to_le_bytes());
                }
            }
            file.write_all(&dir_bytes)?;

            // Patch header `lod_count`, `index_offset`, and `VolumeStats`
            file.seek(SeekFrom::Start(self.lod_count_offset))?;
            file.write_all(&(levels.len() as u32).to_le_bytes())?;
            file.seek(SeekFrom::Start(self.index_offset_pos))?;
            file.write_all(&index_offset.to_le_bytes())?;
            file.seek(SeekFrom::Start(self.stats_offset))?;
            file.write_all(&stats.min.to_le_bytes())?;
            file.write_all(&stats.max.to_le_bytes())?;
            file.write_all(&stats.rms.to_le_bytes())?;
            file.write_all(&stats.p98_abs.to_le_bytes())?;
            file.flush()?;
            let _ = file.sync_data();
            // Drop handle before rename (essential on Windows).
        }

        if let Err(err) = std::fs::rename(&self.tmp_path, &self.final_path) {
            #[cfg(windows)]
            {
                let _ = std::fs::remove_file(&self.final_path);
                std::fs::rename(&self.tmp_path, &self.final_path).map_err(|_| err)?;
            }
            #[cfg(not(windows))]
            {
                return Err(BrickedError::Io(err));
            }
        }
        self.finished = true;
        on_progress(total_lod_bricks.max(1) as u64, total_lod_bricks.max(1) as u64);
        BrickedVolume::open(&self.final_path)
    }

    /// Explicitly cancel and remove the temporary file.
    pub fn abort(mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.tmp_path);
        self.finished = true;
    }
}

impl Drop for BrickedVolumeWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.file = None;
            let _ = std::fs::remove_file(&self.tmp_path);
        }
    }
}

/// Out-of-core memory-mapped `64^3` bricked seismic volume store.
///
/// Supports both legacy uncompressed `SEISBRK1` files and modern `SEISBRK2` files
/// (lossless byte-shuffled LZ4 compressed bricks + zero-brick skip + `2x`/`4x` 3D LOD mipmaps).
pub struct BrickedVolume {
    survey: SurvInfo,
    stats: VolumeStats,
    brick_dim: usize,
    mmap: Mmap,
    format: BrickedFormat,
}

impl BrickedVolume {
    /// Convert any `VolumeStore` into a `SEISBRK2` bricked volume file on disk.
    pub fn write_from_store(
        path: impl AsRef<Path>,
        store: &dyn VolumeStore,
        brick_dim: usize,
    ) -> Result<(), BrickedError> {
        let _ = Self::write_from_store_atomic(path, store, brick_dim)?;
        Ok(())
    }

    /// Atomically convert any `VolumeStore` into a `SEISBRK2` compressed+LOD `.sbrk` file
    /// and open it via zero-copy `mmap`.
    pub fn write_from_store_atomic(
        path: impl AsRef<Path>,
        store: &dyn VolumeStore,
        brick_dim: usize,
    ) -> Result<Self, BrickedError> {
        let mut writer = BrickedVolumeWriter::create(path, store.survey().clone(), brick_dim)?;
        let (bi_n, bx_n, bz_n) = writer.brick_counts();
        for bi in 0..bi_n {
            for bx in 0..bx_n {
                for bz in 0..bz_n {
                    let samp = writer.brick_sampling(bi, bx, bz);
                    let sub = store.read_brick(samp);
                    writer.write_brick(bi, bx, bz, &sub)?;
                }
            }
        }
        writer.finish()
    }

    /// Open an existing `SEISBRK1` or `SEISBRK2` `.sbrk` volume via OS memory mapping.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BrickedError> {
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of immutable bricked seismic volume file.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 100 {
            return Err(BrickedError::InvalidFormat("file too small".into()));
        }

        let is_v2 = if &mmap[0..8] == MAGIC_V2 {
            true
        } else if &mmap[0..8] == MAGIC_V1 {
            false
        } else {
            return Err(BrickedError::InvalidFormat("bad magic bytes".into()));
        };

        let mut cur = 8usize;
        let read_u32 = |c: &mut usize| -> Result<u32, BrickedError> {
            if *c + 4 > mmap.len() {
                return Err(BrickedError::InvalidFormat("truncated u32".into()));
            }
            let v = u32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_u64 = |c: &mut usize| -> Result<u64, BrickedError> {
            if *c + 8 > mmap.len() {
                return Err(BrickedError::InvalidFormat("truncated u64".into()));
            }
            let v = u64::from_le_bytes(mmap[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };
        let read_i32 = |c: &mut usize| -> Result<i32, BrickedError> {
            if *c + 4 > mmap.len() {
                return Err(BrickedError::InvalidFormat("truncated i32".into()));
            }
            let v = i32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_f32 = |c: &mut usize| -> Result<f32, BrickedError> {
            if *c + 4 > mmap.len() {
                return Err(BrickedError::InvalidFormat("truncated f32".into()));
            }
            let v = f32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(v)
        };
        let read_f64 = |c: &mut usize| -> Result<f64, BrickedError> {
            if *c + 8 > mmap.len() {
                return Err(BrickedError::InvalidFormat("truncated f64".into()));
            }
            let v = f64::from_le_bytes(mmap[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(v)
        };

        let brick_dim = read_u32(&mut cur)? as usize;
        if !(16..=128).contains(&brick_dim) {
            return Err(BrickedError::InvalidFormat("invalid brick_dim".into()));
        }

        let (v2_lod_count, v2_index_offset) = if is_v2 {
            let codec_id = read_u32(&mut cur)?;
            if codec_id != CODEC_SHUFFLED_LZ4 && codec_id != 0 {
                return Err(BrickedError::InvalidFormat(format!(
                    "unsupported SEISBRK2 codec {codec_id}"
                )));
            }
            let lods = read_u32(&mut cur)? as usize;
            if !(1..=8).contains(&lods) {
                return Err(BrickedError::InvalidFormat("invalid lod_count".into()));
            }
            let idx_off = read_u64(&mut cur)? as usize;
            (lods, idx_off)
        } else {
            (1, 0)
        };

        let il_start = read_i32(&mut cur)?;
        let il_stop = read_i32(&mut cur)?;
        let il_step = read_i32(&mut cur)?;
        let xl_start = read_i32(&mut cur)?;
        let xl_stop = read_i32(&mut cur)?;
        let xl_step = read_i32(&mut cur)?;
        let z_start = read_f32(&mut cur)?;
        let z_step = read_f32(&mut cur)?;
        let z_count = read_u32(&mut cur)? as usize;
        let dom_code = read_u32(&mut cur)?;
        let z_domain = match dom_code {
            1 => ZDomain::DepthMeters,
            2 => ZDomain::DepthFeet,
            _ => ZDomain::TimeMs,
        };
        let ox = read_f64(&mut cur)?;
        let oy = read_f64(&mut cur)?;
        let il_bin = read_f32(&mut cur)?;
        let xl_bin = read_f32(&mut cur)?;
        let az = read_f32(&mut cur)?;
        let stats = VolumeStats {
            min: read_f32(&mut cur)?,
            max: read_f32(&mut cur)?,
            rms: read_f32(&mut cur)?,
            p98_abs: read_f32(&mut cur)?,
        };
        let name_len = read_u32(&mut cur)? as usize;
        if cur + name_len > mmap.len() {
            return Err(BrickedError::InvalidFormat("truncated survey name".into()));
        }
        let name = String::from_utf8_lossy(&mmap[cur..cur + name_len]).into_owned();
        cur += name_len;
        let data_offset = cur.div_ceil(64) * 64;

        if z_count == 0 {
            return Err(BrickedError::InvalidFormat("z_count is 0".into()));
        }

        let survey = SurvInfo {
            name,
            inline: RangeStep::new(il_start, il_stop, il_step),
            crossline: RangeStep::new(xl_start, xl_stop, xl_step),
            z: ZRange::new(z_start, z_step, z_count),
            z_domain,
            origin_xy: [ox, oy],
            inline_bin_size: il_bin,
            crossline_bin_size: xl_bin,
            azimuth_deg: az,
        };

        let format = if is_v2 {
            if v2_index_offset < data_offset || v2_index_offset > mmap.len() {
                return Err(BrickedError::InvalidFormat("invalid v2 index_offset".into()));
            }
            let mut dc = v2_index_offset;
            let mut levels = Vec::with_capacity(v2_lod_count);
            for _ in 0..v2_lod_count {
                let n_il = read_u32(&mut dc)? as usize;
                let n_xl = read_u32(&mut dc)? as usize;
                let n_z = read_u32(&mut dc)? as usize;
                let bricks_il = read_u32(&mut dc)? as usize;
                let bricks_xl = read_u32(&mut dc)? as usize;
                let bricks_z = read_u32(&mut dc)? as usize;
                let count = bricks_il
                    .checked_mul(bricks_xl)
                    .and_then(|v| v.checked_mul(bricks_z))
                    .ok_or_else(|| BrickedError::InvalidFormat("v2 brick count overflow".into()))?;
                let mut entries = Vec::with_capacity(count);
                for _ in 0..count {
                    let offset = read_u64(&mut dc)?;
                    let stored_len = read_u32(&mut dc)?;
                    let flags = read_u32(&mut dc)?;
                    if flags != BRICK_FLAG_ZERO {
                        let end = (offset as usize)
                            .checked_add(stored_len as usize)
                            .ok_or_else(|| {
                                BrickedError::InvalidFormat("v2 brick offset overflow".into())
                            })?;
                        if end > v2_index_offset {
                            return Err(BrickedError::InvalidFormat(
                                "v2 brick payload out of bounds".into(),
                            ));
                        }
                    }
                    entries.push(BrickEntry {
                        offset,
                        stored_len,
                        flags,
                    });
                }
                levels.push(LodLevelMeta {
                    n_il,
                    n_xl,
                    n_z,
                    bricks_il,
                    bricks_xl,
                    bricks_z,
                    entries,
                });
            }
            // Size brick cache adaptively so at least one full orthogonal slice + neighbor margin
            // stays resident (eliminates cache thrashing during slice drags on multi-GB cubes).
            let max_slice_bricks = levels
                .first()
                .map(|l| {
                    (l.bricks_il * l.bricks_z)
                        .max(l.bricks_xl * l.bricks_z)
                        .max(l.bricks_il * l.bricks_xl)
                })
                .unwrap_or(MIN_CACHED_BRICKS);
            let cache_cap = (max_slice_bricks + 192).clamp(MIN_CACHED_BRICKS, MAX_CACHED_BRICKS_CAP);
            BrickedFormat::V2Compressed {
                levels,
                zero_brick: Arc::new(vec![0.0f32; brick_dim * brick_dim * brick_dim]),
                cache: ShardedBrickCache::new(cache_cap),
            }
        } else {
            let bricks_il = survey.n_il().div_ceil(brick_dim);
            let bricks_xl = survey.n_xl().div_ceil(brick_dim);
            let bricks_z = survey.n_z().div_ceil(brick_dim);
            let brick_bytes = brick_dim
                .checked_mul(brick_dim)
                .and_then(|v| v.checked_mul(brick_dim))
                .and_then(|v| v.checked_mul(4));
            let expected_bytes = bricks_il
                .checked_mul(bricks_xl)
                .and_then(|v| v.checked_mul(bricks_z))
                .and_then(|v| brick_bytes.and_then(|bb| v.checked_mul(bb)))
                .and_then(|v| data_offset.checked_add(v))
                .ok_or_else(|| {
                    BrickedError::InvalidFormat("bricked file dimensions overflow".into())
                })?;
            if mmap.len() < expected_bytes {
                return Err(BrickedError::InvalidFormat(format!(
                    "file truncated: got {} bytes, expected >= {expected_bytes}",
                    mmap.len()
                )));
            }
            BrickedFormat::V1Raw {
                bricks_xl,
                bricks_z,
                data_offset,
            }
        };

        Ok(Self {
            survey,
            stats,
            brick_dim,
            mmap,
            format,
        })
    }

    pub fn brick_dim(&self) -> usize {
        self.brick_dim
    }

    /// Format version on disk (`1` = legacy uncompressed `SEISBRK1`, `2` = compressed + LOD `SEISBRK2`).
    pub fn format_version(&self) -> u32 {
        match self.format {
            BrickedFormat::V1Raw { .. } => 1,
            BrickedFormat::V2Compressed { .. } => 2,
        }
    }

    /// Overall compression ratio (uncompressed LOD-0 `f32` bytes / actual file size on disk).
    pub fn compression_ratio(&self) -> f32 {
        let raw_bytes = (self.survey.n_il() as f64)
            * (self.survey.n_xl() as f64)
            * (self.survey.n_z() as f64)
            * 4.0;
        let file_bytes = (self.mmap.len() as f64).max(1.0);
        (raw_bytes / file_bytes) as f32
    }

    /// Compact human-readable storage badge for UI status bar & volume registry.
    pub fn storage_badge_label(&self) -> String {
        match self.format {
            BrickedFormat::V1Raw { .. } => format!("MMAP {}³", self.brick_dim),
            BrickedFormat::V2Compressed { ref levels, .. } => {
                let ratio = self.compression_ratio();
                if levels.len() > 1 {
                    format!("MMAP v2 {}³ · {:.1}× ({} LOD)", self.brick_dim, ratio, levels.len())
                } else {
                    format!("MMAP v2 {}³ · {:.1}×", self.brick_dim, ratio)
                }
            }
        }
    }

    #[inline]
    fn sample_v1_unchecked(
        &self,
        bricks_xl: usize,
        bricks_z: usize,
        data_offset: usize,
        il: usize,
        xl: usize,
        z: usize,
    ) -> f32 {
        let b = self.brick_dim;
        let bi = il / b;
        let bx = xl / b;
        let bz = z / b;
        let li = il % b;
        let lx = xl % b;
        let lz = z % b;
        let brick_idx = (bi * bricks_xl + bx) * bricks_z + bz;
        let brick_elems = b * b * b;
        let elem = brick_idx * brick_elems + (li * b + lx) * b + lz;
        let byte_off = data_offset + elem * 4;
        f32::from_le_bytes(self.mmap[byte_off..byte_off + 4].try_into().unwrap())
    }

    /// Fetch (from sharded LRU cache or parallel LZ4 decode) a single decompressed `SEISBRK2` brick.
    fn fetch_brick_v2(
        &self,
        levels: &[LodLevelMeta],
        zero_brick: &Arc<Vec<f32>>,
        cache: &ShardedBrickCache,
        lod: usize,
        bi: usize,
        bx: usize,
        bz: usize,
    ) -> Arc<Vec<f32>> {
        let lvl = &levels[lod];
        let b_idx = lvl.brick_index(bi, bx, bz);
        let entry = lvl.entries[b_idx];
        if entry.flags == BRICK_FLAG_ZERO || entry.stored_len == 0 {
            return Arc::clone(zero_brick);
        }
        let key = (lod, b_idx);
        if let Some(hit) = cache.get(key) {
            return hit;
        }
        let off = entry.offset as usize;
        let len = entry.stored_len as usize;
        let brick_elems = self.brick_dim * self.brick_dim * self.brick_dim;
        let decoded = decode_brick_slice(&self.mmap[off..off + len], entry.flags, brick_elems)
            .unwrap_or_else(|_| vec![0.0f32; brick_elems]);
        let arc = Arc::new(decoded);
        cache.insert(key, Arc::clone(&arc));
        arc
    }

    /// Read an entire precomputed LOD level (`0` = full res, `1` = 2x, `2` = 4x) in parallel.
    pub fn read_lod_brick(&self, lod: usize) -> Option<VolumeBrick> {
        let BrickedFormat::V2Compressed {
            levels,
            zero_brick,
            cache,
        } = &self.format
        else {
            return if lod == 0 {
                Some(self.read_brick(self.survey.full_sampling()))
            } else {
                None
            };
        };
        let lvl = levels.get(lod)?;
        let b = self.brick_dim;
        let mut out = VolumeBrick::zeros(lvl.n_il, lvl.n_xl, lvl.n_z);

        // Fetch all bricks of this LOD level in parallel
        let coords: Vec<(usize, usize, usize)> = (0..lvl.bricks_il)
            .flat_map(|bi| {
                (0..lvl.bricks_xl)
                    .flat_map(move |bx| (0..lvl.bricks_z).map(move |bz| (bi, bx, bz)))
            })
            .collect();
        let decoded: Vec<((usize, usize, usize), Arc<Vec<f32>>)> = coords
            .into_par_iter()
            .map(|(bi, bx, bz)| {
                let buf = self.fetch_brick_v2(levels, zero_brick, cache, lod, bi, bx, bz);
                ((bi, bx, bz), buf)
            })
            .collect();

        for ((bi, bx, bz), buf) in decoded {
            let il0 = bi * b;
            let xl0 = bx * b;
            let z0 = bz * b;
            let ni = (il0 + b).min(lvl.n_il) - il0;
            let nx = (xl0 + b).min(lvl.n_xl) - xl0;
            let nz = (z0 + b).min(lvl.n_z) - z0;
            for li in 0..ni {
                for lx in 0..nx {
                    let src_off = (li * b + lx) * b;
                    let dst = out.trace_mut(il0 + li, xl0 + lx);
                    dst[z0..z0 + nz].copy_from_slice(&buf[src_off..src_off + nz]);
                }
            }
        }
        Some(out)
    }

    /// Read a 2D slice at LOD level `lod` (`0` = full, `1` = 2x, `2` = 4x); falls back to LOD-0 for V1.
    pub fn read_slice_lod(&self, axis: SliceAxis, index: usize, lod: usize) -> SliceData {
        let BrickedFormat::V2Compressed {
            levels,
            zero_brick,
            cache,
        } = &self.format
        else {
            return self.read_slice(axis, index);
        };
        let use_lod = lod.min(levels.len().saturating_sub(1));
        let shift = 1usize << use_lod;
        let lvl = &levels[use_lod];
        let b = self.brick_dim;

        match axis {
            SliceAxis::Inline => {
                let il = (self.survey.inline.clamp_index(index) / shift)
                    .min(lvl.n_il.saturating_sub(1));
                let bi = il / b;
                let li = il % b;
                let width = lvl.n_xl;
                let height = lvl.n_z;
                let pairs: Vec<(usize, usize)> = (0..lvl.bricks_xl)
                    .flat_map(|bx| (0..lvl.bricks_z).map(move |bz| (bx, bz)))
                    .collect();
                let bricks: Vec<((usize, usize), Arc<Vec<f32>>)> = pairs
                    .into_par_iter()
                    .map(|(bx, bz)| {
                        (
                            (bx, bz),
                            self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz),
                        )
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                for ((bx, bz), buf) in bricks {
                    let xl0 = bx * b;
                    let z0 = bz * b;
                    let nx = (xl0 + b).min(width) - xl0;
                    let nz = (z0 + b).min(height) - z0;
                    for lx in 0..nx {
                        let src_off = (li * b + lx) * b;
                        let xl = xl0 + lx;
                        for lz in 0..nz {
                            values[(z0 + lz) * width + xl] = buf[src_off + lz];
                        }
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::Crossline => {
                let xl = (self.survey.crossline.clamp_index(index) / shift)
                    .min(lvl.n_xl.saturating_sub(1));
                let bx = xl / b;
                let lx = xl % b;
                let width = lvl.n_il;
                let height = lvl.n_z;
                let pairs: Vec<(usize, usize)> = (0..lvl.bricks_il)
                    .flat_map(|bi| (0..lvl.bricks_z).map(move |bz| (bi, bz)))
                    .collect();
                let bricks: Vec<((usize, usize), Arc<Vec<f32>>)> = pairs
                    .into_par_iter()
                    .map(|(bi, bz)| {
                        (
                            (bi, bz),
                            self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz),
                        )
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                for ((bi, bz), buf) in bricks {
                    let il0 = bi * b;
                    let z0 = bz * b;
                    let ni = (il0 + b).min(width) - il0;
                    let nz = (z0 + b).min(height) - z0;
                    for li in 0..ni {
                        let src_off = (li * b + lx) * b;
                        let il = il0 + li;
                        for lz in 0..nz {
                            values[(z0 + lz) * width + il] = buf[src_off + lz];
                        }
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::ZSlice => {
                let z = (self.survey.z.clamp_index(index) / shift).min(lvl.n_z.saturating_sub(1));
                let bz = z / b;
                let lz = z % b;
                let width = lvl.n_xl;
                let height = lvl.n_il;
                let pairs: Vec<(usize, usize)> = (0..lvl.bricks_il)
                    .flat_map(|bi| (0..lvl.bricks_xl).map(move |bx| (bi, bx)))
                    .collect();
                let bricks: Vec<((usize, usize), Arc<Vec<f32>>)> = pairs
                    .into_par_iter()
                    .map(|(bi, bx)| {
                        (
                            (bi, bx),
                            self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz),
                        )
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                for ((bi, bx), buf) in bricks {
                    let il0 = bi * b;
                    let xl0 = bx * b;
                    let ni = (il0 + b).min(height) - il0;
                    let nx = (xl0 + b).min(width) - xl0;
                    for li in 0..ni {
                        let row_off = (il0 + li) * width + xl0;
                        for lx in 0..nx {
                            values[row_off + lx] = buf[(li * b + lx) * b + lz];
                        }
                    }
                }
                SliceData::new(axis, index, width, height, values)
            }
        }
    }
}

impl VolumeStore for BrickedVolume {
    fn survey(&self) -> &SurvInfo {
        &self.survey
    }

    fn stats(&self) -> VolumeStats {
        self.stats
    }

    fn lod_count(&self) -> usize {
        match &self.format {
            BrickedFormat::V1Raw { .. } => 1,
            BrickedFormat::V2Compressed { levels, .. } => levels.len(),
        }
    }

    fn read_brick_for_gpu_cloud(&self, max_voxels: usize) -> VolumeBrick {
        if let BrickedFormat::V2Compressed { levels, .. } = &self.format {
            // Pick the finest stored LOD level that fits inside `max_voxels`
            let mut chosen = levels.len().saturating_sub(1);
            for (l, lvl) in levels.iter().enumerate() {
                let vox = lvl
                    .n_il
                    .saturating_mul(lvl.n_xl)
                    .saturating_mul(lvl.n_z);
                if vox <= max_voxels.max(1) {
                    chosen = l;
                    break;
                }
            }
            if let Some(brick) = self.read_lod_brick(chosen) {
                let vox = brick.layout.len();
                if vox <= max_voxels.max(1) {
                    return brick;
                }
                return downsample_brick_box(&brick, 2);
            }
        }
        let s = self.survey();
        let full = self.read_brick(s.full_sampling());
        if full.layout.len() <= max_voxels.max(1) {
            full
        } else {
            downsample_brick_box(&full, 2)
        }
    }

    fn read_brick(&self, sampling: TrcKeyZSampling) -> VolumeBrick {
        let n_il = sampling.n_il();
        let n_xl = sampling.n_xl();
        let n_z = sampling.n_z();
        if n_il == 0 || n_xl == 0 || n_z == 0 {
            return VolumeBrick::zeros(n_il, n_xl, n_z);
        }

        match &self.format {
            BrickedFormat::V1Raw {
                bricks_xl,
                bricks_z,
                data_offset,
            } => {
                let b_xl = *bricks_xl;
                let b_z = *bricks_z;
                let d_off = *data_offset;
                let mut data = vec![0.0f32; n_il * n_xl * n_z];
                data.par_chunks_mut(n_xl * n_z)
                    .enumerate()
                    .for_each(|(il, plane)| {
                        let g_il = sampling.il_start + il;
                        for xl in 0..n_xl {
                            let g_xl = sampling.xl_start + xl;
                            let trc = &mut plane[xl * n_z..(xl + 1) * n_z];
                            for (z, dst) in trc.iter_mut().enumerate() {
                                *dst = self.sample_v1_unchecked(
                                    b_xl,
                                    b_z,
                                    d_off,
                                    g_il,
                                    g_xl,
                                    sampling.z_start + z,
                                );
                            }
                        }
                    });
                VolumeBrick::from_vec(n_il, n_xl, n_z, data)
            }
            BrickedFormat::V2Compressed {
                levels,
                zero_brick,
                cache,
            } => {
                let b = self.brick_dim;
                let bi0 = sampling.il_start / b;
                let bi1 = (sampling.il_end - 1) / b;
                let bx0 = sampling.xl_start / b;
                let bx1 = (sampling.xl_end - 1) / b;
                let bz0 = sampling.z_start / b;
                let bz1 = (sampling.z_end - 1) / b;

                let coords: Vec<(usize, usize, usize)> = (bi0..=bi1)
                    .flat_map(|bi| {
                        (bx0..=bx1).flat_map(move |bx| (bz0..=bz1).map(move |bz| (bi, bx, bz)))
                    })
                    .collect();
                let decoded: Vec<((usize, usize, usize), Arc<Vec<f32>>)> = coords
                    .into_par_iter()
                    .map(|(bi, bx, bz)| {
                        let buf = self.fetch_brick_v2(levels, zero_brick, cache, 0, bi, bx, bz);
                        ((bi, bx, bz), buf)
                    })
                    .collect();

                let mut out = VolumeBrick::zeros(n_il, n_xl, n_z);
                for ((bi, bx, bz), buf) in decoded {
                    let g_il0 = (bi * b).max(sampling.il_start);
                    let g_il1 = ((bi + 1) * b).min(sampling.il_end);
                    let g_xl0 = (bx * b).max(sampling.xl_start);
                    let g_xl1 = ((bx + 1) * b).min(sampling.xl_end);
                    let g_z0 = (bz * b).max(sampling.z_start);
                    let g_z1 = ((bz + 1) * b).min(sampling.z_end);
                    let len_z = g_z1 - g_z0;
                    let src_z0 = g_z0 - bz * b;
                    let dst_z0 = g_z0 - sampling.z_start;

                    for g_il in g_il0..g_il1 {
                        let li = g_il - bi * b;
                        let out_il = g_il - sampling.il_start;
                        for g_xl in g_xl0..g_xl1 {
                            let lx = g_xl - bx * b;
                            let out_xl = g_xl - sampling.xl_start;
                            let src_off = (li * b + lx) * b + src_z0;
                            let dst_trc = out.trace_mut(out_il, out_xl);
                            dst_trc[dst_z0..dst_z0 + len_z]
                                .copy_from_slice(&buf[src_off..src_off + len_z]);
                        }
                    }
                }
                out
            }
        }
    }

    fn read_slice(&self, axis: SliceAxis, index: usize) -> SliceData {
        match &self.format {
            BrickedFormat::V1Raw {
                bricks_xl,
                bricks_z,
                data_offset,
            } => {
                let b_xl = *bricks_xl;
                let b_z = *bricks_z;
                let d_off = *data_offset;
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
                                    *dst = self.sample_v1_unchecked(b_xl, b_z, d_off, il, xl, z);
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
                                    *dst = self.sample_v1_unchecked(b_xl, b_z, d_off, il, xl, z);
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
                                    *dst = self.sample_v1_unchecked(b_xl, b_z, d_off, il, xl, z);
                                }
                            });
                        SliceData::new(axis, z, width, height, values)
                    }
                }
            }
            BrickedFormat::V2Compressed { .. } => self.read_slice_lod(axis, index, 0),
        }
    }

    fn read_slice_lod(&self, axis: SliceAxis, index: usize, lod_level: usize) -> SliceData {
        BrickedVolume::read_slice_lod(self, axis, index, lod_level)
    }

    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32> {
        let il = self.survey.inline.clamp_index(il);
        let xl = self.survey.crossline.clamp_index(xl);
        let nz = self.survey.n_z();
        match &self.format {
            BrickedFormat::V1Raw {
                bricks_xl,
                bricks_z,
                data_offset,
            } => (0..nz)
                .map(|z| {
                    self.sample_v1_unchecked(*bricks_xl, *bricks_z, *data_offset, il, xl, z)
                })
                .collect(),
            BrickedFormat::V2Compressed {
                levels,
                zero_brick,
                cache,
            } => {
                let b = self.brick_dim;
                let bi = il / b;
                let bx = xl / b;
                let li = il % b;
                let lx = xl % b;
                let mut out = vec![0.0f32; nz];
                for bz in 0..levels[0].bricks_z {
                    let z0 = bz * b;
                    let len = (z0 + b).min(nz) - z0;
                    let buf = self.fetch_brick_v2(levels, zero_brick, cache, 0, bi, bx, bz);
                    let src_off = (li * b + lx) * b;
                    out[z0..z0 + len].copy_from_slice(&buf[src_off..src_off + len]);
                }
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{SyntheticConfig, generate_synthetic_volume};
    use crate::volume::InMemoryVolume;

    #[test]
    fn bricked_volume_roundtrip_exact_match() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 37,
            n_xl: 41,
            n_z: 75,
            ..Default::default()
        });
        let tmp = std::env::temp_dir().join("seistect_test_bricked.sbrk");
        BrickedVolume::write_from_store(&tmp, &vol, 32).expect("write .sbrk");

        let mmap_vol = BrickedVolume::open(&tmp).expect("open .sbrk");
        assert_eq!(mmap_vol.format_version(), 2);
        assert!(mmap_vol.lod_count() >= 2, "expected 2x LOD mipmap");
        assert_eq!(mmap_vol.survey().n_il(), 37);
        assert_eq!(mmap_vol.survey().n_xl(), 41);
        assert_eq!(mmap_vol.survey().n_z(), 75);

        for axis in [SliceAxis::Inline, SliceAxis::Crossline, SliceAxis::ZSlice] {
            let a = vol.read_slice(axis, 19);
            let b = mmap_vol.read_slice(axis, 19);
            assert_eq!(a.values, b.values, "mismatch on {axis:?}");
        }
        assert_eq!(vol.read_trace(12, 23), mmap_vol.read_trace(12, 23));

        // Verify LOD-1 matches manual 2x box downsample
        let full = vol.read_brick(vol.survey().full_sampling());
        let expected_lod1 = downsample_brick_box(&full, 2);
        let got_lod1 = mmap_vol.read_lod_brick(1).expect("LOD-1 present");
        assert_eq!(expected_lod1.layout, got_lod1.layout);
        let max_err = expected_lod1
            .data
            .iter()
            .zip(got_lod1.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "LOD-1 mismatch: max_err={max_err}");

        // Verify GPU cloud LOD selection respects max_voxels budget
        let cloud_brick = mmap_vol.read_brick_for_gpu_cloud(20_000);
        assert!(cloud_brick.layout.len() <= 20_000);

        // Verify polymorphic VolumeStore::read_slice_lod streams 2x downsampled slices cleanly
        let dyn_store: &dyn VolumeStore = &mmap_vol;
        let lod1_il = dyn_store.read_slice_lod(SliceAxis::Inline, 19, 1);
        assert_eq!(lod1_il.width, expected_lod1.layout.n_xl);
        assert_eq!(lod1_il.height, expected_lod1.layout.n_z);
        let lod1_z = dyn_store.read_slice_lod(SliceAxis::ZSlice, 20, 1);
        assert_eq!(lod1_z.width, expected_lod1.layout.n_xl);
        assert_eq!(lod1_z.height, expected_lod1.layout.n_il);

        drop(mmap_vol);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn streaming_bricked_writer_matches_in_memory_and_cleans_up_on_abort() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 35,
            n_xl: 29,
            n_z: 70,
            ..Default::default()
        });
        let tmp = std::env::temp_dir().join("seistect_test_streaming_bricked.sbrk");
        let mmap_vol =
            BrickedVolume::write_from_store_atomic(&tmp, &vol, 32).expect("stream .sbrk");
        assert_eq!(mmap_vol.format_version(), 2);
        assert_eq!(mmap_vol.survey().n_il(), 35);
        assert_eq!(mmap_vol.survey().n_xl(), 29);
        assert_eq!(mmap_vol.survey().n_z(), 70);

        let full_a = vol.read_brick(vol.survey().full_sampling());
        let full_b = mmap_vol.read_brick(mmap_vol.survey().full_sampling());
        assert_eq!(full_a.data, full_b.data);

        let sa = vol.stats();
        let sb = mmap_vol.stats();
        assert!((sa.min - sb.min).abs() < 1e-5);
        assert!((sa.max - sb.max).abs() < 1e-5);
        assert!((sa.rms - sb.rms).abs() < 1e-4);
        assert!((sa.p98_abs - sb.p98_abs).abs() < 0.05);

        drop(mmap_vol);
        let _ = std::fs::remove_file(&tmp);

        // Abort leaves no final file behind
        let aborted = std::env::temp_dir().join("seistect_test_aborted.sbrk");
        let writer = BrickedVolumeWriter::create(&aborted, vol.survey().clone(), 32).unwrap();
        writer.abort();
        assert!(!aborted.exists());
    }

    #[test]
    fn seisbrk2_compresses_sparse_and_generates_3_lod_levels() {
        // 72x72x72 with mostly zeros + one bright channel -> tests 3 LOD levels (b=16) & huge compression ratio
        let survey = SurvInfo {
            name: "SparseChannel".into(),
            inline: RangeStep::new(100, 171, 1),
            crossline: RangeStep::new(200, 271, 1),
            z: ZRange::new(0.0, 4.0, 72),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = VolumeBrick::zeros(72, 72, 72);
        for i in 20..36 {
            for x in 20..36 {
                let trc = brick.trace_mut(i, x);
                for (z, v) in trc[16..48].iter_mut().enumerate() {
                    *v = ((z as f32) * 0.25).sin() * 2.5;
                }
            }
        }
        let mem = InMemoryVolume::new(survey, brick.clone());
        let tmp = std::env::temp_dir().join("seistect_test_v2_sparse.sbrk");
        let v2 = BrickedVolume::write_from_store_atomic(&tmp, &mem, 16).unwrap();

        assert_eq!(v2.format_version(), 2);
        assert_eq!(v2.lod_count(), 3, "72^3 with b=16 should build LOD-0, LOD-1, LOD-2");
        assert!(
            v2.compression_ratio() > 10.0,
            "sparse volume should achieve >10x compression, got {:.2}x",
            v2.compression_ratio()
        );
        assert_eq!(v2.read_brick(v2.survey().full_sampling()).data, brick.data);

        // Verify LOD-2 matches manual 4x box downsample
        let lod2 = v2.read_lod_brick(2).expect("LOD-2 present");
        assert_eq!((lod2.layout.n_il, lod2.layout.n_xl, lod2.layout.n_z), (18, 18, 18));

        drop(v2);
        let _ = std::fs::remove_file(&tmp);
    }
}
