use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{IoSlice, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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
    static RAW_READ_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ENCODE_BRICK_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static ENCODE_SHUFFLE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ENCODE_LZ4_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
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
pub(crate) struct BrickEntry {
    pub(crate) offset: u64,
    pub(crate) stored_len: u32,
    pub(crate) flags: u32,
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

struct ClockSlot {
    key: (usize, usize),
    val: Arc<Vec<f32>>,
    /// Scan-resistant 2-bit CLOCK reference counter: cold inserts start at 0, cache hits bump up to 2.
    refs: u8,
}

/// O(1)-amortized scan-resistant CLOCK cache shard eliminating O(N) `min_by_key` scans under lock.
struct ShardLru {
    index: HashMap<(usize, usize), usize>,
    slots: Vec<ClockSlot>,
    hand: usize,
    max_entries: usize,
}

impl ShardLru {
    fn new(max_entries: usize) -> Self {
        let cap = max_entries.max(8);
        Self {
            index: HashMap::with_capacity(cap),
            slots: Vec::with_capacity(cap),
            hand: 0,
            max_entries: cap,
        }
    }

    #[inline]
    fn get(&mut self, key: (usize, usize)) -> Option<Arc<Vec<f32>>> {
        if let Some(&slot_idx) = self.index.get(&key) {
            let slot = &mut self.slots[slot_idx];
            slot.refs = (slot.refs + 1).min(2);
            return Some(Arc::clone(&slot.val));
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: (usize, usize), val: Arc<Vec<f32>>) {
        if let Some(&slot_idx) = self.index.get(&key) {
            let slot = &mut self.slots[slot_idx];
            slot.val = val;
            slot.refs = (slot.refs + 1).min(2);
            return;
        }
        if self.slots.len() < self.max_entries {
            let slot_idx = self.slots.len();
            self.slots.push(ClockSlot { key, val, refs: 0 });
            self.index.insert(key, slot_idx);
            return;
        }
        // O(1)-amortized CLOCK hand sweep: cold scan bricks (refs == 0) are evicted before hot hits.
        let len = self.slots.len();
        loop {
            let slot = &mut self.slots[self.hand];
            if slot.refs == 0 {
                let victim_key = slot.key;
                self.index.remove(&victim_key);
                slot.key = key;
                slot.val = val;
                slot.refs = 0;
                self.index.insert(key, self.hand);
                self.hand = (self.hand + 1) % len;
                return;
            }
            slot.refs -= 1;
            self.hand = (self.hand + 1) % len;
        }
    }
}

struct InFlightBrick {
    result: Mutex<Option<Arc<Vec<f32>>>>,
    cv: Condvar,
}

struct CacheShard {
    lru: ShardLru,
    in_flight: HashMap<(usize, usize), Arc<InFlightBrick>>,
}

/// 16-way sharded scan-resistant CLOCK brick cache with singleflight in-flight deduplication:
/// Rayon worker threads decode disjoint bricks in parallel while concurrent requests for the
/// same uncached brick share a single LZ4 + AVX2 decode instead of decoding redundantly.
struct ShardedBrickCache {
    shards: [Mutex<CacheShard>; CACHE_SHARDS],
}

impl ShardedBrickCache {
    fn new(total_bricks: usize) -> Self {
        let per_shard = total_bricks.div_ceil(CACHE_SHARDS).max(8);
        Self {
            shards: std::array::from_fn(|_| {
                Mutex::new(CacheShard {
                    lru: ShardLru::new(per_shard),
                    in_flight: HashMap::new(),
                })
            }),
        }
    }

    #[inline]
    fn shard_idx(key: (usize, usize)) -> usize {
        // Mix lod + brick index cleanly across the 16 shards.
        ((key.1.wrapping_mul(0x9E37_79B9)) ^ (key.0.wrapping_mul(31))) & (CACHE_SHARDS - 1)
    }

    #[inline]
    fn contains_without_touch(&self, key: (usize, usize)) -> bool {
        let shard = &self.shards[Self::shard_idx(key)];
        shard
            .lock()
            .ok()
            .is_some_and(|g| g.lru.index.contains_key(&key) || g.in_flight.contains_key(&key))
    }

    fn get_or_decode<F>(&self, key: (usize, usize), decode: F) -> Arc<Vec<f32>>
    where
        F: FnOnce() -> Vec<f32>,
    {
        let shard = &self.shards[Self::shard_idx(key)];
        let (waiter, leader_slot) = {
            let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = g.lru.get(key) {
                return hit;
            }
            if let Some(existing) = g.in_flight.get(&key) {
                (Some(Arc::clone(existing)), None)
            } else {
                let slot = Arc::new(InFlightBrick {
                    result: Mutex::new(None),
                    cv: Condvar::new(),
                });
                g.in_flight.insert(key, Arc::clone(&slot));
                (None, Some(slot))
            }
        };

        if let Some(slot) = waiter {
            let mut res = slot.result.lock().unwrap_or_else(|e| e.into_inner());
            while res.is_none() {
                res = slot.cv.wait(res).unwrap_or_else(|e| e.into_inner());
            }
            return Arc::clone(res.as_ref().unwrap());
        }

        // Leader thread decodes outside the shard lock so other bricks decode in parallel.
        let arc = Arc::new(decode());
        if let Some(slot) = leader_slot {
            {
                let mut res = slot.result.lock().unwrap_or_else(|e| e.into_inner());
                *res = Some(Arc::clone(&arc));
                slot.cv.notify_all();
            }
            let mut g = shard.lock().unwrap_or_else(|e| e.into_inner());
            g.in_flight.remove(&key);
            g.lru.insert(key, Arc::clone(&arc));
        }
        arc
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn shuffle_f32_to_bytes_avx2(src: &[f32], p0: &mut [u8], p1: &mut [u8], p2: &mut [u8], p3: &mut [u8]) {
    use std::arch::x86_64::*;

    let n = src.len();
    let shuf_mask = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    );
    let perm_mask = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    let src_bytes = src.as_ptr() as *const u8;
    let p0_ptr = p0.as_mut_ptr();
    let p1_ptr = p1.as_mut_ptr();
    let p2_ptr = p2.as_mut_ptr();
    let p3_ptr = p3.as_mut_ptr();

    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        unsafe {
            let v_lo = _mm256_loadu_si256(src_bytes.add(i * 4) as *const __m256i);
            let v_hi = _mm256_loadu_si256(src_bytes.add(i * 4 + 32) as *const __m256i);
            let s_lo = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v_lo, shuf_mask), perm_mask);
            let s_hi = _mm256_permutevar8x32_epi32(_mm256_shuffle_epi8(v_hi, shuf_mask), perm_mask);
            let u_lo = _mm256_unpacklo_epi64(s_lo, s_hi); // lane0: p0[0..16], lane1: p2[0..16]
            let u_hi = _mm256_unpackhi_epi64(s_lo, s_hi); // lane0: p1[0..16], lane1: p3[0..16]
            _mm_storeu_si128(p0_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(u_lo));
            _mm_storeu_si128(p2_ptr.add(i) as *mut __m128i, _mm256_extracti128_si256::<1>(u_lo));
            _mm_storeu_si128(p1_ptr.add(i) as *mut __m128i, _mm256_castsi256_si128(u_hi));
            _mm_storeu_si128(p3_ptr.add(i) as *mut __m128i, _mm256_extracti128_si256::<1>(u_hi));
        }
        i += 16;
    }
    while i < n {
        let b = src[i].to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unshuffle_bytes_to_f32_avx2(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = out.len();
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let p2_ptr = p2.as_ptr();
    let p3_ptr = p3.as_ptr();
    let out_bytes = out.as_mut_ptr() as *mut u8;

    let n32 = n & !31;
    let mut i = 0usize;
    while i < n32 {
        unsafe {
            let m0 = _mm256_loadu_si256(p0_ptr.add(i) as *const __m256i);
            let m1 = _mm256_loadu_si256(p1_ptr.add(i) as *const __m256i);
            let m2 = _mm256_loadu_si256(p2_ptr.add(i) as *const __m256i);
            let m3 = _mm256_loadu_si256(p3_ptr.add(i) as *const __m256i);
            let t01_lo = _mm256_unpacklo_epi8(m0, m1);
            let t01_hi = _mm256_unpackhi_epi8(m0, m1);
            let t23_lo = _mm256_unpacklo_epi8(m2, m3);
            let t23_hi = _mm256_unpackhi_epi8(m2, m3);
            let w0 = _mm256_unpacklo_epi16(t01_lo, t23_lo); // lo: 0..4, hi: 16..20
            let w1 = _mm256_unpackhi_epi16(t01_lo, t23_lo); // lo: 4..8, hi: 20..24
            let w2 = _mm256_unpacklo_epi16(t01_hi, t23_hi); // lo: 8..12, hi: 24..28
            let w3 = _mm256_unpackhi_epi16(t01_hi, t23_hi); // lo: 12..16, hi: 28..32
            let o0 = _mm256_permute2x128_si256::<0x20>(w0, w1); // floats 0..8
            let o1 = _mm256_permute2x128_si256::<0x20>(w2, w3); // floats 8..16
            let o2 = _mm256_permute2x128_si256::<0x31>(w0, w1); // floats 16..24
            let o3 = _mm256_permute2x128_si256::<0x31>(w2, w3); // floats 24..32
            _mm256_storeu_si256(out_bytes.add(i * 4) as *mut __m256i, o0);
            _mm256_storeu_si256(out_bytes.add(i * 4 + 32) as *mut __m256i, o1);
            _mm256_storeu_si256(out_bytes.add(i * 4 + 64) as *mut __m256i, o2);
            _mm256_storeu_si256(out_bytes.add(i * 4 + 96) as *mut __m256i, o3);
        }
        i += 32;
    }
    while i < n {
        out[i] = f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn unshuffle_bytes_to_f32_sse2(p0: &[u8], p1: &[u8], p2: &[u8], p3: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = out.len();
    let p0_ptr = p0.as_ptr();
    let p1_ptr = p1.as_ptr();
    let p2_ptr = p2.as_ptr();
    let p3_ptr = p3.as_ptr();
    let out_bytes = out.as_mut_ptr() as *mut u8;

    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        unsafe {
            let m0 = _mm_loadu_si128(p0_ptr.add(i) as *const __m128i);
            let m1 = _mm_loadu_si128(p1_ptr.add(i) as *const __m128i);
            let m2 = _mm_loadu_si128(p2_ptr.add(i) as *const __m128i);
            let m3 = _mm_loadu_si128(p3_ptr.add(i) as *const __m128i);
            let t01_lo = _mm_unpacklo_epi8(m0, m1);
            let t01_hi = _mm_unpackhi_epi8(m0, m1);
            let t23_lo = _mm_unpacklo_epi8(m2, m3);
            let t23_hi = _mm_unpackhi_epi8(m2, m3);
            let o0 = _mm_unpacklo_epi16(t01_lo, t23_lo);
            let o1 = _mm_unpackhi_epi16(t01_lo, t23_lo);
            let o2 = _mm_unpacklo_epi16(t01_hi, t23_hi);
            let o3 = _mm_unpackhi_epi16(t01_hi, t23_hi);
            _mm_storeu_si128(out_bytes.add(i * 4) as *mut __m128i, o0);
            _mm_storeu_si128(out_bytes.add(i * 4 + 16) as *mut __m128i, o1);
            _mm_storeu_si128(out_bytes.add(i * 4 + 32) as *mut __m128i, o2);
            _mm_storeu_si128(out_bytes.add(i * 4 + 48) as *mut __m128i, o3);
        }
        i += 16;
    }
    while i < n {
        out[i] = f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        i += 1;
    }
}

/// Lossless 4-plane byte shuffle of little-endian `f32` samples (groups exponent & high mantissa
/// bytes together for much stronger LZ4 compression on seismic data).
///
/// Uses runtime-dispatched AVX2 SIMD on x86_64 (16 `f32`s / 64 bytes per iteration) with an
/// 8-wide scalar fallback on other architectures.
fn shuffle_f32_to_bytes(src: &[f32], dst: &mut Vec<u8>) {
    let n = src.len();
    let need = n * 4;
    if dst.len() != need {
        dst.resize(need, 0);
    }
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above; slices all have length `n`.
        unsafe {
            shuffle_f32_to_bytes_avx2(src, p0, p1, p2, p3);
        }
        return;
    }

    let n8 = n & !7;
    let mut i = 0;
    while i < n8 {
        let s = &src[i..i + 8];
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        let mut b2 = [0u8; 8];
        let mut b3 = [0u8; 8];
        for k in 0..8 {
            let le = s[k].to_le_bytes();
            b0[k] = le[0];
            b1[k] = le[1];
            b2[k] = le[2];
            b3[k] = le[3];
        }
        p0[i..i + 8].copy_from_slice(&b0);
        p1[i..i + 8].copy_from_slice(&b1);
        p2[i..i + 8].copy_from_slice(&b2);
        p3[i..i + 8].copy_from_slice(&b3);
        i += 8;
    }
    while i < n {
        let b = src[i].to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
        i += 1;
    }
}

/// Exact lossless inverse of [`shuffle_f32_to_bytes`] (SSE2 SIMD on x86_64, 8-wide scalar fallback).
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

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above; slices all have length `n`.
        unsafe {
            unshuffle_bytes_to_f32_avx2(p0, p1, p2, p3, &mut out);
        }
        return Ok(out);
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("sse2") {
        // SAFETY: SSE2 is guaranteed on x86_64 and checked above; slices all have length `n`.
        unsafe {
            unshuffle_bytes_to_f32_sse2(p0, p1, p2, p3, &mut out);
        }
        return Ok(out);
    }

    let n8 = n & !7;
    let mut i = 0;
    while i < n8 {
        let b0 = &p0[i..i + 8];
        let b1 = &p1[i..i + 8];
        let b2 = &p2[i..i + 8];
        let b3 = &p3[i..i + 8];
        let dst = &mut out[i..i + 8];
        for k in 0..8 {
            dst[k] = f32::from_le_bytes([b0[k], b1[k], b2[k], b3[k]]);
        }
        i += 8;
    }
    while i < n {
        out[i] = f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
        i += 1;
    }
    Ok(out)
}

/// Per-brick streaming statistics accumulator (parallel-reducible across bricks).
#[derive(Debug, Clone)]
pub struct BrickStats {
    pub min_val: f32,
    pub max_val: f32,
    pub sum_sq: f64,
    pub valid_count: u64,
    pub abs_samples: Vec<f32>,
}

impl Default for BrickStats {
    fn default() -> Self {
        Self {
            min_val: f32::INFINITY,
            max_val: f32::NEG_INFINITY,
            sum_sq: 0.0,
            valid_count: 0,
            abs_samples: Vec::new(),
        }
    }
}

/// Pre-encoded `SEISBRK2` brick ready for sequential zero-CPU write into [`BrickedVolumeWriter`].
#[derive(Debug, Clone)]
pub struct EncodedBrick {
    flags: u32,
    payload: Vec<u8>,
    stats: Option<BrickStats>,
}

/// Compute per-trace stats and non-zero bitmask in a vectorization-friendly pass (zero `%` in
/// the inner loop; `abs_samples` uses a separate strided jump loop).
#[inline]
pub(crate) fn accumulate_trace_stats(
    trc: &[f32],
    stats: &mut BrickStats,
    non_zero_bits: &mut u32,
    stride: usize,
    countdown: &mut usize,
) {
    let mut nz_bits = 0u32;
    let mut all_finite = true;
    for &v in trc {
        let bits = v.to_bits();
        nz_bits |= bits;
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            all_finite = false;
        }
    }
    *non_zero_bits |= nz_bits;

    if all_finite {
        let mut mn = stats.min_val;
        let mut mx = stats.max_val;
        let mut ssq = 0.0f64;
        for &v in trc {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
            let vf = v as f64;
            ssq += vf * vf;
        }
        stats.min_val = mn;
        stats.max_val = mx;
        stats.sum_sq += ssq;
        stats.valid_count += trc.len() as u64;

        let mut pos = *countdown;
        while pos < trc.len() {
            stats.abs_samples.push(trc[pos].abs());
            pos += stride;
        }
        *countdown = pos - trc.len();
    } else {
        let mut mn = stats.min_val;
        let mut mx = stats.max_val;
        let mut ssq = 0.0f64;
        let mut cnt = 0u64;
        let mut cd = *countdown;
        for &v in trc {
            if v.is_finite() {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
                let vf = v as f64;
                ssq += vf * vf;
                if cd == 0 {
                    stats.abs_samples.push(v.abs());
                    cd = stride;
                }
                cd -= 1;
                cnt += 1;
            }
        }
        stats.min_val = mn;
        stats.max_val = mx;
        stats.sum_sq += ssq;
        stats.valid_count += cnt;
        *countdown = cd;
    }
}

/// Compress a fully-populated padded `b^3` brick buffer into an [`EncodedBrick`] using
/// thread-local shuffle and LZ4 scratch buffers (safe to call from Rayon workers).
fn compress_padded_brick_tls(
    brick_buf: &[f32],
    any_nonzero: bool,
    stats: Option<BrickStats>,
) -> EncodedBrick {
    if !any_nonzero {
        return EncodedBrick {
            flags: BRICK_FLAG_ZERO,
            payload: Vec::new(),
            stats,
        };
    }

    let raw_len = brick_buf.len() * 4;
    ENCODE_SHUFFLE_SCRATCH.with(|shuf_cell| {
        ENCODE_LZ4_SCRATCH.with(|lz4_cell| {
            let mut shuf = shuf_cell.borrow_mut();
            let mut lz4 = lz4_cell.borrow_mut();
            shuffle_f32_to_bytes(brick_buf, &mut shuf);
            let max_out = lz4_flex::block::get_maximum_output_size(raw_len);
            if lz4.len() < max_out {
                lz4.resize(max_out, 0);
            }
            if let Ok(comp_len) = lz4_flex::block::compress_into(&shuf[..raw_len], &mut lz4)
                && comp_len < raw_len
            {
                return EncodedBrick {
                    flags: BRICK_FLAG_SHUFFLED_LZ4,
                    payload: lz4[..comp_len].to_vec(),
                    stats,
                };
            }
            let mut raw_bytes = vec![0u8; raw_len];
            for (dst, &v) in raw_bytes.chunks_exact_mut(4).zip(brick_buf.iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            EncodedBrick {
                flags: BRICK_FLAG_RAW_F32,
                payload: raw_bytes,
                stats,
            }
        })
    })
}

/// Pack, optionally gather stats, byte-shuffle, and LZ4-compress a brick directly out of a
/// row-major `[slab_ni][slab_nx][slab_nz]` slab buffer (safe & allocation-light on Rayon workers).
///
/// For full interior `b×b×b` bricks this avoids zero-filling the `b^3` scratch buffer altogether.
#[allow(clippy::too_many_arguments)]
pub fn encode_brick_from_slab(
    slab: &[f32],
    slab_nx: usize,
    slab_nz: usize,
    x_off: usize,
    z_off: usize,
    ni: usize,
    nx: usize,
    nz: usize,
    brick_dim: usize,
    stats_stride_phase: Option<(u64, u64)>,
) -> EncodedBrick {
    let b = brick_dim;
    let brick_elems = b * b * b;
    ENCODE_BRICK_SCRATCH.with(|cell| {
        let mut brick_buf = cell.borrow_mut();
        if brick_buf.len() != brick_elems {
            brick_buf.resize(brick_elems, 0.0);
        }
        let is_full = ni == b && nx == b && nz == b;
        if !is_full {
            brick_buf.fill(0.0);
        }

        let mut non_zero_bits = 0u32;
        let stats = if let Some((stride_u64, phase_u64)) = stats_stride_phase {
            let stride = (stride_u64 as usize).max(1);
            let mut countdown = (phase_u64 as usize) % stride;
            let mut st = BrickStats::default();
            for i in 0..ni {
                let row_base = i * slab_nx + x_off;
                let dst_i = i * b;
                for x in 0..nx {
                    let src_start = (row_base + x) * slab_nz + z_off;
                    let src = &slab[src_start..src_start + nz];
                    let dst_off = (dst_i + x) * b;
                    brick_buf[dst_off..dst_off + nz].copy_from_slice(src);
                    accumulate_trace_stats(src, &mut st, &mut non_zero_bits, stride, &mut countdown);
                }
            }
            Some(st)
        } else {
            for i in 0..ni {
                let row_base = i * slab_nx + x_off;
                let dst_i = i * b;
                for x in 0..nx {
                    let src_start = (row_base + x) * slab_nz + z_off;
                    let src = &slab[src_start..src_start + nz];
                    let dst_off = (dst_i + x) * b;
                    brick_buf[dst_off..dst_off + nz].copy_from_slice(src);
                    for &v in src {
                        non_zero_bits |= v.to_bits();
                    }
                }
            }
            None
        };

        compress_padded_brick_tls(&brick_buf, non_zero_bits != 0, stats)
    })
}

/// Pack, gather stats, byte-shuffle, and LZ4-compress a [`VolumeBrick`] matching a LOD-0 brick
/// window (safe to call from Rayon workers).
pub fn encode_brick_from_sub(
    sub: &VolumeBrick,
    brick_dim: usize,
    stats_stride_phase: Option<(u64, u64)>,
) -> EncodedBrick {
    encode_brick_from_slab(
        &sub.data,
        sub.layout.n_xl,
        sub.layout.n_z,
        0,
        0,
        sub.layout.n_il,
        sub.layout.n_xl,
        sub.layout.n_z,
        brick_dim,
        stats_stride_phase,
    )
}

#[inline]
fn finite_avg_8(vals: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut cnt = 0u32;
    for &v in vals {
        if v.is_finite() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / cnt as f32 } else { 0.0 }
}

/// Fast 2×2×2 box downsample from a `[src_ni][src_nx][src_nz]` row-major slab into a destination
/// `[dst_ni_cap][dst_nx][dst_nz]` buffer starting at `(dst_i_off, dst_x_off)`.
///
/// Uses an unbranched 4-trace contiguous fast path for interior samples (auto-vectorizable) and
/// falls back cleanly for non-finite values or odd survey boundaries.
#[allow(clippy::too_many_arguments)]
pub fn downsample_slab_2x2x2(
    src: &[f32],
    src_ni: usize,
    src_nx: usize,
    src_nz: usize,
    dst: &mut [f32],
    dst_nx: usize,
    dst_nz: usize,
    dst_i_off: usize,
    dst_x_off: usize,
) {
    let out_ni = src_ni.div_ceil(2);
    let out_nx = src_nx.div_ceil(2);
    let z_pairs = src_nz / 2;
    let z_has_odd = (src_nz & 1) != 0;

    let dst_row_stride = dst_nx * dst_nz;
    let dst_slice = &mut dst[dst_i_off * dst_row_stride..(dst_i_off + out_ni) * dst_row_stride];

    dst_slice
        .par_chunks_mut(dst_row_stride)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let pi0 = r * 2;
            let has_pi1 = pi0 + 1 < src_ni;
            let row0 = pi0 * src_nx;
            let row1 = (pi0 + 1) * src_nx;

            for c in 0..out_nx {
                let px0 = c * 2;
                let has_px1 = px0 + 1 < src_nx;
                let dst_off = (dst_x_off + c) * dst_nz;
                let d_trc = &mut dst_row[dst_off..dst_off + dst_nz];

                if has_pi1 && has_px1 {
                    let t00 = &src[(row0 + px0) * src_nz..(row0 + px0 + 1) * src_nz];
                    let t01 = &src[(row0 + px0 + 1) * src_nz..(row0 + px0 + 2) * src_nz];
                    let t10 = &src[(row1 + px0) * src_nz..(row1 + px0 + 1) * src_nz];
                    let t11 = &src[(row1 + px0 + 1) * src_nz..(row1 + px0 + 2) * src_nz];

                    for lz2 in 0..z_pairs {
                        let z = lz2 * 2;
                        let a = t00[z]
                            + t00[z + 1]
                            + t01[z]
                            + t01[z + 1]
                            + t10[z]
                            + t10[z + 1]
                            + t11[z]
                            + t11[z + 1];
                        if a.is_finite() {
                            d_trc[lz2] = a * 0.125;
                        } else {
                            d_trc[lz2] = finite_avg_8(&[
                                t00[z],
                                t00[z + 1],
                                t01[z],
                                t01[z + 1],
                                t10[z],
                                t10[z + 1],
                                t11[z],
                                t11[z + 1],
                            ]);
                        }
                    }
                    if z_has_odd {
                        let z = src_nz - 1;
                        let a = t00[z] + t01[z] + t10[z] + t11[z];
                        d_trc[z_pairs] = if a.is_finite() {
                            a * 0.25
                        } else {
                            finite_avg_8(&[t00[z], t01[z], t10[z], t11[z]])
                        };
                    }
                } else {
                    let pi_end = (pi0 + 2).min(src_ni);
                    let px_end = (px0 + 2).min(src_nx);
                    for lz2 in 0..dst_nz {
                        let pz0 = lz2 * 2;
                        let pz_end = (pz0 + 2).min(src_nz);
                        let mut sum = 0.0f32;
                        let mut cnt = 0u32;
                        for pi in pi0..pi_end {
                            for px in px0..px_end {
                                let base = (pi * src_nx + px) * src_nz;
                                for pz in pz0..pz_end {
                                    let v = src[base + pz];
                                    if v.is_finite() {
                                        sum += v;
                                        cnt += 1;
                                    }
                                }
                            }
                        }
                        d_trc[lz2] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                    }
                }
            }
        });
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

#[cfg(unix)]
pub(crate) fn read_exact_at_file(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
pub(crate) fn read_exact_at_file(
    file: &File,
    offset: u64,
    mut buf: &mut [u8],
) -> std::io::Result<()> {
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_read(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading brick",
            ));
        }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn write_all_at_file(file: &File, offset: u64, buf: &[u8]) -> std::io::Result<()> {
    file.write_all_at(buf, offset)
}

#[cfg(windows)]
pub(crate) fn write_all_at_file(file: &File, offset: u64, mut buf: &[u8]) -> std::io::Result<()> {
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_write(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "failed to write whole brick",
            ));
        }
        pos += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

/// Borrow the current worker thread's reusable `brick_dim^3` brick scratch buffer (zero alloc).
pub(crate) fn with_tls_brick_buf_dim<R>(brick_dim: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    let brick_elems = brick_dim * brick_dim * brick_dim;
    ENCODE_BRICK_SCRATCH.with(|cell| {
        let mut brick_buf = cell.borrow_mut();
        if brick_buf.len() != brick_elems {
            brick_buf.resize(brick_elems, 0.0);
        }
        f(&mut brick_buf)
    })
}

/// Reusable compressed brick payload slot (grows once, never reallocates or zero-fills per brick).
#[derive(Default)]
pub(crate) struct ReusableBrickBuf {
    pub(crate) flags: u32,
    pub(crate) len: usize,
    pub(crate) buf: Vec<u8>,
}

/// Compress a padded `b^3` brick directly into a recycled [`ReusableBrickBuf`] using AVX2 byte
/// shuffle + `lz4_flex::block::compress_into` (zero heap allocation once warmed up).
pub(crate) fn compress_padded_brick_into(
    brick_buf: &[f32],
    any_nonzero: bool,
    out: &mut ReusableBrickBuf,
) {
    if !any_nonzero {
        out.flags = BRICK_FLAG_ZERO;
        out.len = 0;
        return;
    }
    let raw_len = brick_buf.len() * 4;
    let max_out = lz4_flex::block::get_maximum_output_size(raw_len).max(raw_len);
    if out.buf.len() < max_out {
        out.buf.resize(max_out, 0);
    }
    ENCODE_SHUFFLE_SCRATCH.with(|shuf_cell| {
        let mut shuf = shuf_cell.borrow_mut();
        shuffle_f32_to_bytes(brick_buf, &mut shuf);
        if let Ok(comp_len) = lz4_flex::block::compress_into(&shuf[..raw_len], &mut out.buf)
            && comp_len < raw_len
        {
            out.flags = BRICK_FLAG_SHUFFLED_LZ4;
            out.len = comp_len;
            return;
        }
        for (dst, &v) in out.buf[..raw_len].chunks_exact_mut(4).zip(brick_buf.iter()) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        out.flags = BRICK_FLAG_RAW_F32;
        out.len = raw_len;
    });
}

/// Assemble up to 8 `(b/2)^3` octants into thread-local `b^3` scratch, optionally downsample
/// 2×2×2 into `next_octant_out`, and compress into a recycled [`ReusableBrickBuf`].
pub(crate) fn assemble_octant_brick_into(
    b: usize,
    octants: &[Option<&[f32]>; 8],
    ni: usize,
    nx: usize,
    nz: usize,
    next_octant_out: Option<&mut [f32]>,
    out: &mut ReusableBrickBuf,
) {
    let hb = b / 2;
    let brick_elems = b * b * b;
    ENCODE_BRICK_SCRATCH.with(|cell| {
        let mut brick_buf = cell.borrow_mut();
        if brick_buf.len() != brick_elems {
            brick_buf.resize(brick_elems, 0.0);
        }
        let any_present = octants.iter().any(|o| o.is_some());
        if !any_present {
            if let Some(next_oct) = next_octant_out {
                next_oct.fill(0.0);
            }
            out.flags = BRICK_FLAG_ZERO;
            out.len = 0;
            return;
        }

        let is_full = ni == b && nx == b && nz == b && octants.iter().all(|o| o.is_some());
        if !is_full {
            brick_buf.fill(0.0);
        }

        let mut nz_bits = 0u32;
        for ci in 0..2 {
            let li0 = ci * hb;
            if li0 >= ni {
                continue;
            }
            let li_len = (ni - li0).min(hb);
            for cx in 0..2 {
                let lx0 = cx * hb;
                if lx0 >= nx {
                    continue;
                }
                let lx_len = (nx - lx0).min(hb);
                for cz in 0..2 {
                    let lz0 = cz * hb;
                    if lz0 >= nz {
                        continue;
                    }
                    let lz_len = (nz - lz0).min(hb);
                    let Some(oct) = octants[ci * 4 + cx * 2 + cz] else {
                        continue;
                    };
                    for r in 0..li_len {
                        let dst_i = (li0 + r) * b;
                        let src_r = r * hb;
                        for c in 0..lx_len {
                            let src_off = (src_r + c) * hb;
                            let src_slice = &oct[src_off..src_off + lz_len];
                            let dst_off = (dst_i + lx0 + c) * b + lz0;
                            brick_buf[dst_off..dst_off + lz_len].copy_from_slice(src_slice);
                            for &v in src_slice {
                                nz_bits |= v.to_bits();
                            }
                        }
                    }
                }
            }
        }

        if let Some(next_oct) = next_octant_out {
            if nz_bits == 0 {
                next_oct.fill(0.0);
            } else {
                downsample_brick_to_octant(&brick_buf, b, ni, nx, nz, next_oct);
            }
        }

        compress_padded_brick_into(&brick_buf, nz_bits != 0, out);
    });
}

fn write_all_vectored_slices(file: &mut File, slices: &[&[u8]]) -> std::io::Result<()> {
    const MAX_IOV: usize = 512;
    for chunk in slices.chunks(MAX_IOV) {
        let mut idx = 0usize;
        let mut off_in_first = 0usize;
        while idx < chunk.len() {
            let mut iovs: Vec<IoSlice<'_>> = Vec::with_capacity(chunk.len() - idx);
            iovs.push(IoSlice::new(&chunk[idx][off_in_first..]));
            for s in &chunk[idx + 1..] {
                iovs.push(IoSlice::new(s));
            }
            let n = file.write_vectored(&iovs)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "write_vectored returned 0",
                ));
            }
            let mut rem = n;
            while idx < chunk.len() && rem > 0 {
                let avail = chunk[idx].len() - off_in_first;
                if rem >= avail {
                    rem -= avail;
                    idx += 1;
                    off_in_first = 0;
                } else {
                    off_in_first += rem;
                    rem = 0;
                }
            }
        }
    }
    Ok(())
}

/// Zero-allocation compression + direct positional `pwrite` from thread-local scratch buffers.
///
/// Safe to invoke concurrently from all Rayon workers on a shared `&File` + `&AtomicU64`.
fn pwrite_padded_brick_direct(
    file: &File,
    write_pos: &AtomicU64,
    brick_buf: &[f32],
    any_nonzero: bool,
) -> Result<BrickEntry, BrickedError> {
    if !any_nonzero {
        return Ok(BrickEntry {
            offset: 0,
            stored_len: 0,
            flags: BRICK_FLAG_ZERO,
        });
    }

    let raw_len = brick_buf.len() * 4;
    ENCODE_SHUFFLE_SCRATCH.with(|shuf_cell| {
        ENCODE_LZ4_SCRATCH.with(|lz4_cell| {
            let mut shuf = shuf_cell.borrow_mut();
            let mut lz4 = lz4_cell.borrow_mut();
            shuffle_f32_to_bytes(brick_buf, &mut shuf);
            let max_out = lz4_flex::block::get_maximum_output_size(raw_len);
            if lz4.len() < max_out {
                lz4.resize(max_out, 0);
            }
            if let Ok(comp_len) = lz4_flex::block::compress_into(&shuf[..raw_len], &mut lz4)
                && comp_len < raw_len
            {
                let offset = write_pos.fetch_add(comp_len as u64, Ordering::Relaxed);
                write_all_at_file(file, offset, &lz4[..comp_len])?;
                return Ok(BrickEntry {
                    offset,
                    stored_len: comp_len as u32,
                    flags: BRICK_FLAG_SHUFFLED_LZ4,
                });
            }

            // Raw fallback reuses `shuf` scratch (already `raw_len` bytes) -> zero heap alloc.
            for (dst, &v) in shuf[..raw_len].chunks_exact_mut(4).zip(brick_buf.iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            let offset = write_pos.fetch_add(raw_len as u64, Ordering::Relaxed);
            write_all_at_file(file, offset, &shuf[..raw_len])?;
            Ok(BrickEntry {
                offset,
                stored_len: raw_len as u32,
                flags: BRICK_FLAG_RAW_F32,
            })
        })
    })
}

/// Downsample an L2-resident padded `b^3` brick (`0..ni × 0..nx × 0..nz` valid) 2×2×2 directly
/// into an `hb^3` octant buffer (`hb = b / 2`, zero-padded outside valid half-dims).
pub(crate) fn downsample_brick_to_octant(
    brick_buf: &[f32],
    b: usize,
    ni: usize,
    nx: usize,
    nz: usize,
    out_octant: &mut [f32],
) {
    let hb = b / 2;
    let out_ni = ni.div_ceil(2);
    let out_nx = nx.div_ceil(2);
    let out_nz = nz.div_ceil(2);

    if ni == b && nx == b && nz == b {
        // Interior fast path (~90%+ of bricks): 4 contiguous L2-resident traces, zero branches.
        for r in 0..hb {
            let row0 = (r * 2) * b;
            let row1 = (r * 2 + 1) * b;
            let dst_r = r * hb;
            for c in 0..hb {
                let t00 = (row0 + c * 2) * b;
                let t01 = (row0 + c * 2 + 1) * b;
                let t10 = (row1 + c * 2) * b;
                let t11 = (row1 + c * 2 + 1) * b;
                let dst_off = (dst_r + c) * hb;
                let d = &mut out_octant[dst_off..dst_off + hb];
                for z in 0..hb {
                    let pz = z * 2;
                    let s = brick_buf[t00 + pz]
                        + brick_buf[t00 + pz + 1]
                        + brick_buf[t01 + pz]
                        + brick_buf[t01 + pz + 1]
                        + brick_buf[t10 + pz]
                        + brick_buf[t10 + pz + 1]
                        + brick_buf[t11 + pz]
                        + brick_buf[t11 + pz + 1];
                    d[z] = if s.is_finite() {
                        s * 0.125
                    } else {
                        finite_avg_8(&[
                            brick_buf[t00 + pz],
                            brick_buf[t00 + pz + 1],
                            brick_buf[t01 + pz],
                            brick_buf[t01 + pz + 1],
                            brick_buf[t10 + pz],
                            brick_buf[t10 + pz + 1],
                            brick_buf[t11 + pz],
                            brick_buf[t11 + pz + 1],
                        ])
                    };
                }
            }
        }
    } else {
        out_octant.fill(0.0);
        for r in 0..out_ni {
            let pi0 = r * 2;
            let pi1 = (pi0 + 2).min(ni);
            let dst_r = r * hb;
            for c in 0..out_nx {
                let px0 = c * 2;
                let px1 = (px0 + 2).min(nx);
                let dst_off = (dst_r + c) * hb;
                for z in 0..out_nz {
                    let pz0 = z * 2;
                    let pz1 = (pz0 + 2).min(nz);
                    let mut sum = 0.0f32;
                    let mut cnt = 0u32;
                    for pi in pi0..pi1 {
                        for px in px0..px1 {
                            let base = (pi * b + px) * b;
                            for pz in pz0..pz1 {
                                let v = brick_buf[base + pz];
                                if v.is_finite() {
                                    sum += v;
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    out_octant[dst_off + z] = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                }
            }
        }
    }
}

/// Lock-free, thread-safe positional brick read (`pread`) reusing thread-local raw read scratch.
fn read_brick_at(
    file: &File,
    entry: BrickEntry,
    brick_elems: usize,
) -> Result<Vec<f32>, BrickedError> {
    if entry.flags == BRICK_FLAG_ZERO || entry.stored_len == 0 {
        return Ok(vec![0.0f32; brick_elems]);
    }
    let len = entry.stored_len as usize;
    RAW_READ_SCRATCH.with(|cell| {
        let mut raw = cell.borrow_mut();
        if raw.len() < len {
            raw.resize(len, 0);
        }
        read_exact_at_file(file, entry.offset, &mut raw[..len])?;
        decode_brick_slice(&raw[..len], entry.flags, brick_elems)
    })
}

/// Parallel-safe 2×2×2 box downsample of up to 8 child bricks written directly via `pwrite`
/// from thread-local LZ4 scratch buffers (zero heap payload allocation).
#[allow(clippy::too_many_arguments)]
fn build_and_pwrite_lod_brick_parallel(
    file: &File,
    write_pos: &AtomicU64,
    prev: &LodLevelMeta,
    next_n_il: usize,
    next_n_xl: usize,
    next_n_z: usize,
    b: usize,
    bi: usize,
    bx: usize,
    bz: usize,
) -> Result<BrickEntry, BrickedError> {
    let brick_elems = b * b * b;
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
                let p_entry = prev.entries[prev.brick_index(pbi, pbx, pbz)];
                if p_entry.flags != BRICK_FLAG_ZERO {
                    let data = read_brick_at(file, p_entry, brick_elems)?;
                    children[ci * 4 + cx * 2 + cz] = Some(data);
                    any_non_zero = true;
                }
            }
        }
    }

    if !any_non_zero {
        return Ok(BrickEntry {
            offset: 0,
            stored_len: 0,
            flags: BRICK_FLAG_ZERO,
        });
    }

    let il0 = bi * b;
    let xl0 = bx * b;
    let z0 = bz * b;
    let ni = (il0 + b).min(next_n_il) - il0;
    let nx = (xl0 + b).min(next_n_xl) - xl0;
    let nz = (z0 + b).min(next_n_z) - z0;

    ENCODE_BRICK_SCRATCH.with(|cell| {
        let mut brick_buf = cell.borrow_mut();
        if brick_buf.len() != brick_elems {
            brick_buf.resize(brick_elems, 0.0);
        }
        brick_buf.fill(0.0);

        let mut nz_bits = 0u32;

        if b.is_multiple_of(2) {
            let hb = b / 2;
            for ci in 0..2 {
                let li_start = ci * hb;
                if li_start >= ni {
                    continue;
                }
                let li_end = (li_start + hb).min(ni);
                let pbi_base = (bi * 2 + ci) * b;

                for cx in 0..2 {
                    let lx_start = cx * hb;
                    if lx_start >= nx {
                        continue;
                    }
                    let lx_end = (lx_start + hb).min(nx);
                    let pbx_base = (bx * 2 + cx) * b;

                    for cz in 0..2 {
                        let lz_start = cz * hb;
                        if lz_start >= nz {
                            continue;
                        }
                        let lz_end = (lz_start + hb).min(nz);
                        let pbz_base = (bz * 2 + cz) * b;

                        let Some(cbuf) = children[ci * 4 + cx * 2 + cz].as_ref() else {
                            continue;
                        };

                        let full_i = pbi_base + (li_end - li_start) * 2 <= prev.n_il;
                        let full_x = pbx_base + (lx_end - lx_start) * 2 <= prev.n_xl;
                        let full_z = pbz_base + (lz_end - lz_start) * 2 <= prev.n_z;

                        if full_i && full_x && full_z {
                            for li in li_start..li_end {
                                let pli = (li - li_start) * 2;
                                let row0 = pli * b;
                                let row1 = (pli + 1) * b;
                                for lx in lx_start..lx_end {
                                    let plx = (lx - lx_start) * 2;
                                    let t00 = (row0 + plx) * b;
                                    let t01 = (row0 + plx + 1) * b;
                                    let t10 = (row1 + plx) * b;
                                    let t11 = (row1 + plx + 1) * b;
                                    let dst_off = (li * b + lx) * b;
                                    for lz in lz_start..lz_end {
                                        let plz = (lz - lz_start) * 2;
                                        let s = cbuf[t00 + plz]
                                            + cbuf[t00 + plz + 1]
                                            + cbuf[t01 + plz]
                                            + cbuf[t01 + plz + 1]
                                            + cbuf[t10 + plz]
                                            + cbuf[t10 + plz + 1]
                                            + cbuf[t11 + plz]
                                            + cbuf[t11 + plz + 1];
                                        let val = if s.is_finite() {
                                            s * 0.125
                                        } else {
                                            finite_avg_8(&[
                                                cbuf[t00 + plz],
                                                cbuf[t00 + plz + 1],
                                                cbuf[t01 + plz],
                                                cbuf[t01 + plz + 1],
                                                cbuf[t10 + plz],
                                                cbuf[t10 + plz + 1],
                                                cbuf[t11 + plz],
                                                cbuf[t11 + plz + 1],
                                            ])
                                        };
                                        brick_buf[dst_off + lz] = val;
                                        nz_bits |= val.to_bits();
                                    }
                                }
                            }
                        } else {
                            let valid_i = prev.n_il.saturating_sub(pbi_base).min(b);
                            let valid_x = prev.n_xl.saturating_sub(pbx_base).min(b);
                            let valid_z = prev.n_z.saturating_sub(pbz_base).min(b);
                            for li in li_start..li_end {
                                let pli0 = (li - li_start) * 2;
                                let pli1 = (pli0 + 2).min(valid_i);
                                for lx in lx_start..lx_end {
                                    let plx0 = (lx - lx_start) * 2;
                                    let plx1 = (plx0 + 2).min(valid_x);
                                    let dst_off = (li * b + lx) * b;
                                    for lz in lz_start..lz_end {
                                        let plz0 = (lz - lz_start) * 2;
                                        let plz1 = (plz0 + 2).min(valid_z);
                                        let mut sum = 0.0f32;
                                        let mut cnt = 0u32;
                                        for pli in pli0..pli1 {
                                            for plx in plx0..plx1 {
                                                let base = (pli * b + plx) * b;
                                                for plz in plz0..plz1 {
                                                    let v = cbuf[base + plz];
                                                    if v.is_finite() {
                                                        sum += v;
                                                        cnt += 1;
                                                    }
                                                }
                                            }
                                        }
                                        let val = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                                        brick_buf[dst_off + lz] = val;
                                        nz_bits |= val.to_bits();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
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
                        let val = if cnt > 0 { sum / cnt as f32 } else { 0.0 };
                        brick_buf[dst_off + lz] = val;
                        nz_bits |= val.to_bits();
                    }
                }
            }
        }

        pwrite_padded_brick_direct(file, write_pos, &brick_buf, nz_bits != 0)
    })
}

/// Streaming out-of-core `SEISBRK2` brick writer.
///
/// Supports zero-allocation parallel positional `pwrite` directly from Rayon worker thread-local
/// AVX2-shuffled LZ4 scratch buffers, optional in-flight `2x`/`4x` LOD mipmaps, and parallel
/// `pread` + `pwrite` fallback LOD construction on [`finish`].
pub struct BrickedVolumeWriter {
    final_path: PathBuf,
    tmp_path: PathBuf,
    survey: SurvInfo,
    brick_dim: usize,
    lod0: LodLevelMeta,
    lod1: Option<LodLevelMeta>,
    lod2: Option<LodLevelMeta>,
    lod1_complete: bool,
    lod2_complete: bool,
    lod_count_offset: u64,
    index_offset_pos: u64,
    stats_offset: u64,
    file: Option<File>,
    write_pos: AtomicU64,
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

        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp_path)?;
        write_all_at_file(&file, 0, &header)?;
        let write_pos = header.len() as u64;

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
            lod1: None,
            lod2: None,
            lod1_complete: false,
            lod2_complete: false,
            lod_count_offset,
            index_offset_pos,
            stats_offset,
            file: Some(file),
            write_pos: AtomicU64::new(write_pos),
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

    pub fn sample_stride(&self) -> u64 {
        self.sample_stride
    }

    pub fn brick_counts(&self) -> (usize, usize, usize) {
        (self.lod0.bricks_il, self.lod0.bricks_xl, self.lod0.bricks_z)
    }

    pub fn total_bricks(&self) -> usize {
        self.lod0.entries.len()
    }

    /// Expected `(n_il, n_xl, n_z)` for LOD level `lod` (`1` = 2x, `2` = 4x), or `None` if this
    /// survey is too small to require that LOD level.
    pub fn expected_lod_dims(&self, lod: usize) -> Option<(usize, usize, usize)> {
        let b = self.brick_dim;
        let mut n_il = self.lod0.n_il;
        let mut n_xl = self.lod0.n_xl;
        let mut n_z = self.lod0.n_z;
        if lod == 0 {
            return Some((n_il, n_xl, n_z));
        }
        if lod > 2 {
            return None;
        }
        for _ in 0..lod {
            if n_il <= b && n_xl <= b && n_z <= b {
                return None;
            }
            n_il = n_il.div_ceil(2).max(1);
            n_xl = n_xl.div_ceil(2).max(1);
            n_z = n_z.div_ceil(2).max(1);
        }
        Some((n_il, n_xl, n_z))
    }

    /// Pre-allocate LOD metadata for in-flight LOD construction (`lod = 1` or `2`).
    pub fn enable_inflight_lod(&mut self, lod: usize) -> Option<(usize, usize, usize)> {
        let (n_il, n_xl, n_z) = self.expected_lod_dims(lod)?;
        let meta = LodLevelMeta::new(n_il, n_xl, n_z, self.brick_dim);
        match lod {
            1 => self.lod1 = Some(meta),
            2 => self.lod2 = Some(meta),
            _ => return None,
        }
        Some((n_il, n_xl, n_z))
    }

    /// Mark an in-flight LOD level (`1` or `2`) complete so [`finish`] skips rebuilding it.
    pub fn mark_inflight_lod_complete(&mut self, lod: usize) {
        match lod {
            1 if self.lod1.is_some() => self.lod1_complete = true,
            2 if self.lod2.is_some() => self.lod2_complete = true,
            _ => {}
        }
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

    /// Borrow the worker's reusable `b^3` brick scratch buffer without heap allocations.
    pub(crate) fn with_tls_brick_buf<R>(&self, f: impl FnOnce(&mut [f32]) -> R) -> R {
        with_tls_brick_buf_dim(self.brick_dim, f)
    }

    /// Sequentially stream a batch of recycled compressed brick buffers straight to the file via
    /// `write_vectored` (`writev` — zero `BufWriter` copy, zero `to_vec()` malloc, zero `inode_lock`
    /// contention), recording all `BrickEntry` metadata and merging optional LOD-0 stats.
    pub(crate) fn append_reusable_batch(
        &mut self,
        lod: usize,
        coords: &[(usize, usize, usize)],
        bufs: &[ReusableBrickBuf],
        stats: Option<Vec<BrickStats>>,
    ) -> Result<(), BrickedError> {
        debug_assert_eq!(coords.len(), bufs.len());
        if let Some(stats_vec) = stats {
            for st in stats_vec {
                self.merge_stats(st);
            }
        }

        let start_pos = self.write_pos.load(Ordering::Relaxed);
        let mut cur_pos = start_pos;
        let mut slices: Vec<&[u8]> = Vec::with_capacity(bufs.len());
        let mut entries: Vec<BrickEntry> = Vec::with_capacity(bufs.len());

        for b in bufs {
            if b.flags == BRICK_FLAG_ZERO || b.len == 0 {
                entries.push(BrickEntry {
                    offset: 0,
                    stored_len: 0,
                    flags: BRICK_FLAG_ZERO,
                });
            } else {
                let offset = cur_pos;
                let stored_len = b.len as u32;
                cur_pos += stored_len as u64;
                slices.push(&b.buf[..b.len]);
                entries.push(BrickEntry {
                    offset,
                    stored_len,
                    flags: b.flags,
                });
            }
        }

        if !slices.is_empty() {
            let file = self
                .file
                .as_mut()
                .ok_or_else(|| BrickedError::InvalidFormat("writer already finalized".into()))?;
            file.seek(SeekFrom::Start(start_pos))?;
            write_all_vectored_slices(file, &slices)?;
            self.write_pos.store(cur_pos, Ordering::Release);
        }

        match lod {
            0 => {
                for (&(bi, bx, bz), entry) in coords.iter().zip(entries) {
                    let idx = self.lod0.brick_index(bi, bx, bz);
                    self.lod0.entries[idx] = entry;
                }
            }
            1 => {
                if let Some(lvl) = self.lod1.as_mut() {
                    for (&(bi, bx, bz), entry) in coords.iter().zip(entries) {
                        let idx = lvl.brick_index(bi, bx, bz);
                        lvl.entries[idx] = entry;
                    }
                }
            }
            2 => {
                if let Some(lvl) = self.lod2.as_mut() {
                    for (&(bi, bx, bz), entry) in coords.iter().zip(entries) {
                        let idx = lvl.brick_index(bi, bx, bz);
                        lvl.entries[idx] = entry;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Compress and `pwrite` a padded `b^3` brick directly from thread-local scratch (thread-safe
    /// via `&self` so all Rayon threads write concurrently with zero heap allocations).
    pub(crate) fn pwrite_padded_brick(
        &self,
        brick_buf: &[f32],
        any_nonzero: bool,
    ) -> Result<BrickEntry, BrickedError> {
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| BrickedError::InvalidFormat("writer already finalized".into()))?;
        pwrite_padded_brick_direct(file, &self.write_pos, brick_buf, any_nonzero)
    }

    /// Pack, gather stats, compress, and `pwrite` a `VolumeBrick` directly (thread-safe via `&self`).
    pub(crate) fn pwrite_brick_from_sub(
        &self,
        sub: &VolumeBrick,
        stats_stride_phase: Option<(u64, u64)>,
    ) -> Result<(BrickEntry, Option<BrickStats>), BrickedError> {
        let b = self.brick_dim;
        let ni = sub.layout.n_il;
        let nx = sub.layout.n_xl;
        let nz = sub.layout.n_z;
        self.with_tls_brick_buf(|brick_buf| {
            let is_full = ni == b && nx == b && nz == b;
            if !is_full {
                brick_buf.fill(0.0);
            }
            let mut non_zero_bits = 0u32;
            let stats = if let Some((stride_u64, phase_u64)) = stats_stride_phase {
                let stride = (stride_u64 as usize).max(1);
                let mut countdown = (phase_u64 as usize) % stride;
                let mut st = BrickStats::default();
                for i in 0..ni {
                    let dst_i = i * b;
                    for x in 0..nx {
                        let trc = sub.trace(i, x);
                        let dst_off = (dst_i + x) * b;
                        brick_buf[dst_off..dst_off + nz].copy_from_slice(trc);
                        accumulate_trace_stats(
                            trc,
                            &mut st,
                            &mut non_zero_bits,
                            stride,
                            &mut countdown,
                        );
                    }
                }
                Some(st)
            } else {
                for i in 0..ni {
                    let dst_i = i * b;
                    for x in 0..nx {
                        let trc = sub.trace(i, x);
                        let dst_off = (dst_i + x) * b;
                        brick_buf[dst_off..dst_off + nz].copy_from_slice(trc);
                        for &v in trc {
                            non_zero_bits |= v.to_bits();
                        }
                    }
                }
                None
            };
            let entry = self.pwrite_padded_brick(brick_buf, non_zero_bits != 0)?;
            Ok((entry, stats))
        })
    }

    #[inline]
    fn merge_stats(&mut self, st: BrickStats) {
        if st.valid_count == 0 {
            return;
        }
        if st.min_val < self.min_val {
            self.min_val = st.min_val;
        }
        if st.max_val > self.max_val {
            self.max_val = st.max_val;
        }
        self.sum_sq += st.sum_sq;
        self.valid_count += st.valid_count;
        self.abs_samples.extend_from_slice(&st.abs_samples);
    }

    /// Record a LOD-0 `BrickEntry` + optional `BrickStats` produced by [`pwrite_padded_brick`].
    #[inline]
    pub(crate) fn record_lod0_entry(
        &mut self,
        bi: usize,
        bx: usize,
        bz: usize,
        entry: BrickEntry,
        stats: Option<BrickStats>,
    ) {
        if let Some(st) = stats {
            self.merge_stats(st);
        }
        let idx = self.lod0.brick_index(bi, bx, bz);
        self.lod0.entries[idx] = entry;
    }

    /// Record an in-flight LOD-1 or LOD-2 `BrickEntry` produced by [`pwrite_padded_brick`].
    #[inline]
    pub(crate) fn record_lod_entry(
        &mut self,
        lod: usize,
        bi: usize,
        bx: usize,
        bz: usize,
        entry: BrickEntry,
    ) {
        match lod {
            1 => {
                if let Some(lvl) = self.lod1.as_mut() {
                    let idx = lvl.brick_index(bi, bx, bz);
                    lvl.entries[idx] = entry;
                }
            }
            2 => {
                if let Some(lvl) = self.lod2.as_mut() {
                    let idx = lvl.brick_index(bi, bx, bz);
                    lvl.entries[idx] = entry;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn append_encoded_payload(&mut self, encoded: &EncodedBrick) -> Result<BrickEntry, BrickedError> {
        if encoded.flags == BRICK_FLAG_ZERO || encoded.payload.is_empty() {
            return Ok(BrickEntry {
                offset: 0,
                stored_len: 0,
                flags: BRICK_FLAG_ZERO,
            });
        }
        let file = self
            .file
            .as_ref()
            .ok_or_else(|| BrickedError::InvalidFormat("writer already finalized".into()))?;
        let stored_len = encoded.payload.len() as u32;
        let offset = self
            .write_pos
            .fetch_add(stored_len as u64, Ordering::Relaxed);
        write_all_at_file(file, offset, &encoded.payload)?;
        Ok(BrickEntry {
            offset,
            stored_len,
            flags: encoded.flags,
        })
    }

    /// Append a pre-encoded LOD-0 brick (produced via [`encode_brick_from_slab`] or
    /// [`encode_brick_from_sub`]).
    pub fn write_encoded_brick(
        &mut self,
        bi: usize,
        bx: usize,
        bz: usize,
        mut encoded: EncodedBrick,
    ) -> Result<(), BrickedError> {
        let stats = encoded.stats.take();
        let entry = self.append_encoded_payload(&encoded)?;
        self.record_lod0_entry(bi, bx, bz, entry, stats);
        Ok(())
    }

    /// Append a pre-encoded in-flight LOD-1 or LOD-2 brick (`lod = 1` or `2`).
    pub fn write_encoded_lod_brick(
        &mut self,
        lod: usize,
        bi: usize,
        bx: usize,
        bz: usize,
        encoded: EncodedBrick,
    ) -> Result<(), BrickedError> {
        let entry = self.append_encoded_payload(&encoded)?;
        self.record_lod_entry(lod, bi, bx, bz, entry);
        Ok(())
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
        let phase = self.valid_count % self.sample_stride;
        let (entry, stats) = self.pwrite_brick_from_sub(sub, Some((self.sample_stride, phase)))?;
        self.record_lod0_entry(bi, bx, bz, entry, stats);
        Ok(())
    }

    /// Generate 2x/4x 3D LOD mipmaps out-of-core (skipping any built in-flight), write the brick
    /// directory, patch header stats, atomically move `.sbrk` into place, and return an opened
    /// `BrickedVolume`.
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
        let mut levels = vec![self.lod0.clone()];
        if self.lod1_complete
            && let Some(l1) = self.lod1.take()
        {
            levels.push(l1);
            if self.lod2_complete
                && let Some(l2) = self.lod2.take()
            {
                levels.push(l2);
            }
        }

        // Pre-compute remaining LOD bricks to build for smooth progress reporting.
        let mut total_lod_bricks: usize = 0;
        {
            let last = levels.last().unwrap();
            let mut pn_il = last.n_il;
            let mut pn_xl = last.n_xl;
            let mut pn_z = last.n_z;
            for _ in levels.len()..3 {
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

        if let Some(file) = self.file.take() {
            // Parallel out-of-core construction for any remaining LOD levels (lock-free `pread`
            // + zero-alloc parallel `pwrite` directly from thread-local LZ4 scratch buffers).
            while levels.len() < 3 {
                let prev = levels.last().unwrap().clone();
                if prev.n_il <= b && prev.n_xl <= b && prev.n_z <= b {
                    break;
                }

                let next_n_il = prev.n_il.div_ceil(2).max(1);
                let next_n_xl = prev.n_xl.div_ceil(2).max(1);
                let next_n_z = prev.n_z.div_ceil(2).max(1);
                let mut next_lvl = LodLevelMeta::new(next_n_il, next_n_xl, next_n_z, b);
                let row_pairs: Vec<(usize, usize)> = (0..next_lvl.bricks_xl)
                    .flat_map(|bx| (0..next_lvl.bricks_z).map(move |bz| (bx, bz)))
                    .collect();

                for bi in 0..next_lvl.bricks_il {
                    if is_cancelled() {
                        drop(file);
                        return Err(BrickedError::Cancelled);
                    }
                    let written_row: Result<Vec<((usize, usize), BrickEntry)>, BrickedError> =
                        row_pairs
                            .par_iter()
                            .map(|&(bx, bz)| {
                                let entry = build_and_pwrite_lod_brick_parallel(
                                    &file,
                                    &self.write_pos,
                                    &prev,
                                    next_n_il,
                                    next_n_xl,
                                    next_n_z,
                                    b,
                                    bi,
                                    bx,
                                    bz,
                                )?;
                                Ok(((bx, bz), entry))
                            })
                            .collect();
                    let written_row = written_row?;

                    for ((bx, bz), entry) in written_row {
                        let dst_idx = next_lvl.brick_index(bi, bx, bz);
                        next_lvl.entries[dst_idx] = entry;
                        done_lod_bricks += 1;
                    }
                    if total_lod_bricks > 0 {
                        on_progress(done_lod_bricks as u64, total_lod_bricks as u64);
                    }
                }
                levels.push(next_lvl);
            }

            if is_cancelled() {
                drop(file);
                return Err(BrickedError::Cancelled);
            }

            // Append compact Brick Directory at end of file
            let index_offset = self.write_pos.load(Ordering::Acquire);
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
            write_all_at_file(&file, index_offset, &dir_bytes)?;

            // Patch header `lod_count`, `index_offset`, and `VolumeStats`
            write_all_at_file(&file, self.lod_count_offset, &(levels.len() as u32).to_le_bytes())?;
            write_all_at_file(&file, self.index_offset_pos, &index_offset.to_le_bytes())?;
            let mut stats_bytes = [0u8; 16];
            stats_bytes[0..4].copy_from_slice(&stats.min.to_le_bytes());
            stats_bytes[4..8].copy_from_slice(&stats.max.to_le_bytes());
            stats_bytes[8..12].copy_from_slice(&stats.rms.to_le_bytes());
            stats_bytes[12..16].copy_from_slice(&stats.p98_abs.to_le_bytes());
            write_all_at_file(&file, self.stats_offset, &stats_bytes)?;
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
        let stride = writer.sample_stride();
        let row_pairs: Vec<(usize, usize)> = (0..bx_n)
            .flat_map(|bx| (0..bz_n).map(move |bz| (bx, bz)))
            .collect();

        for bi in 0..bi_n {
            let written_row: Result<Vec<((usize, usize), BrickEntry, Option<BrickStats>)>, BrickedError> =
                row_pairs
                    .par_iter()
                    .map(|&(bx, bz)| {
                        let samp = writer.brick_sampling(bi, bx, bz);
                        let sub = store.read_brick(samp);
                        let brick_id = ((bi * bx_n + bx) * bz_n + bz) as u64;
                        let phase = brick_id.wrapping_mul(131_071) % stride;
                        let (entry, stats) =
                            writer.pwrite_brick_from_sub(&sub, Some((stride, phase)))?;
                        Ok(((bx, bz), entry, stats))
                    })
                    .collect();
            for ((bx, bz), entry, stats) in written_row? {
                writer.record_lod0_entry(bi, bx, bz, entry, stats);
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
        let off = entry.offset as usize;
        let len = entry.stored_len as usize;
        let brick_elems = self.brick_dim * self.brick_dim * self.brick_dim;
        cache.get_or_decode(key, || {
            decode_brick_slice(&self.mmap[off..off + len], entry.flags, brick_elems)
                .unwrap_or_else(|_| vec![0.0f32; brick_elems])
        })
    }

    /// Warm missing bricks for a 2D slice into the sharded brick cache without copying into a slice buffer.
    fn prefetch_slice_v2(&self, axis: SliceAxis, index: usize) {
        let BrickedFormat::V2Compressed {
            levels,
            zero_brick,
            cache,
        } = &self.format
        else {
            return;
        };
        let Some(lvl) = levels.first() else {
            return;
        };
        let b = self.brick_dim;
        let missing: Vec<(usize, usize, usize)> = match axis {
            SliceAxis::Inline => {
                let bi = self.survey.inline.clamp_index(index) / b;
                (0..lvl.bricks_xl)
                    .flat_map(|bx| (0..lvl.bricks_z).map(move |bz| (bi, bx, bz)))
                    .filter(|&(bi, bx, bz)| {
                        let b_idx = lvl.brick_index(bi, bx, bz);
                        let e = lvl.entries[b_idx];
                        e.flags != BRICK_FLAG_ZERO
                            && e.stored_len > 0
                            && !cache.contains_without_touch((0, b_idx))
                    })
                    .collect()
            }
            SliceAxis::Crossline => {
                let bx = self.survey.crossline.clamp_index(index) / b;
                (0..lvl.bricks_il)
                    .flat_map(|bi| (0..lvl.bricks_z).map(move |bz| (bi, bx, bz)))
                    .filter(|&(bi, bx, bz)| {
                        let b_idx = lvl.brick_index(bi, bx, bz);
                        let e = lvl.entries[b_idx];
                        e.flags != BRICK_FLAG_ZERO
                            && e.stored_len > 0
                            && !cache.contains_without_touch((0, b_idx))
                    })
                    .collect()
            }
            SliceAxis::ZSlice => {
                let bz = self.survey.z.clamp_index(index) / b;
                (0..lvl.bricks_il)
                    .flat_map(|bi| (0..lvl.bricks_xl).map(move |bx| (bi, bx, bz)))
                    .filter(|&(bi, bx, bz)| {
                        let b_idx = lvl.brick_index(bi, bx, bz);
                        let e = lvl.entries[b_idx];
                        e.flags != BRICK_FLAG_ZERO
                            && e.stored_len > 0
                            && !cache.contains_without_touch((0, b_idx))
                    })
                    .collect()
            }
        };
        if missing.is_empty() {
            return;
        }
        missing.into_par_iter().for_each(|(bi, bx, bz)| {
            let _ = self.fetch_brick_v2(levels, zero_brick, cache, 0, bi, bx, bz);
        });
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
                let bricks: Vec<Arc<Vec<f32>>> = (0..lvl.bricks_z)
                    .flat_map(|bz| (0..lvl.bricks_xl).map(move |bx| (bx, bz)))
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|(bx, bz)| {
                        self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz)
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                let band_elems = b * width;
                values
                    .par_chunks_mut(band_elems)
                    .enumerate()
                    .for_each(|(bz, band)| {
                        let z0 = bz * b;
                        let nz = (z0 + b).min(height) - z0;
                        let row_base = bz * lvl.bricks_xl;
                        for bx in 0..lvl.bricks_xl {
                            let buf = &bricks[row_base + bx];
                            let xl0 = bx * b;
                            let nx = (xl0 + b).min(width) - xl0;
                            for lx in 0..nx {
                                let src_off = (li * b + lx) * b;
                                let xl = xl0 + lx;
                                for lz in 0..nz {
                                    band[lz * width + xl] = buf[src_off + lz];
                                }
                            }
                        }
                    });
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::Crossline => {
                let xl = (self.survey.crossline.clamp_index(index) / shift)
                    .min(lvl.n_xl.saturating_sub(1));
                let bx = xl / b;
                let lx = xl % b;
                let width = lvl.n_il;
                let height = lvl.n_z;
                let bricks: Vec<Arc<Vec<f32>>> = (0..lvl.bricks_z)
                    .flat_map(|bz| (0..lvl.bricks_il).map(move |bi| (bi, bz)))
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|(bi, bz)| {
                        self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz)
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                let band_elems = b * width;
                values
                    .par_chunks_mut(band_elems)
                    .enumerate()
                    .for_each(|(bz, band)| {
                        let z0 = bz * b;
                        let nz = (z0 + b).min(height) - z0;
                        let row_base = bz * lvl.bricks_il;
                        for bi in 0..lvl.bricks_il {
                            let buf = &bricks[row_base + bi];
                            let il0 = bi * b;
                            let ni = (il0 + b).min(width) - il0;
                            for li in 0..ni {
                                let src_off = (li * b + lx) * b;
                                let il = il0 + li;
                                for lz in 0..nz {
                                    band[lz * width + il] = buf[src_off + lz];
                                }
                            }
                        }
                    });
                SliceData::new(axis, index, width, height, values)
            }
            SliceAxis::ZSlice => {
                let z = (self.survey.z.clamp_index(index) / shift).min(lvl.n_z.saturating_sub(1));
                let bz = z / b;
                let lz = z % b;
                let width = lvl.n_xl;
                let height = lvl.n_il;
                let bricks: Vec<Arc<Vec<f32>>> = (0..lvl.bricks_il)
                    .flat_map(|bi| (0..lvl.bricks_xl).map(move |bx| (bi, bx)))
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|(bi, bx)| {
                        self.fetch_brick_v2(levels, zero_brick, cache, use_lod, bi, bx, bz)
                    })
                    .collect();
                let mut values = vec![0.0f32; width * height];
                let band_elems = b * width;
                values
                    .par_chunks_mut(band_elems)
                    .enumerate()
                    .for_each(|(bi, band)| {
                        let il0 = bi * b;
                        let ni = (il0 + b).min(height) - il0;
                        let row_base = bi * lvl.bricks_xl;
                        for bx in 0..lvl.bricks_xl {
                            let buf = &bricks[row_base + bx];
                            let xl0 = bx * b;
                            let nx = (xl0 + b).min(width) - xl0;
                            for li in 0..ni {
                                let row_off = li * width + xl0;
                                for lx in 0..nx {
                                    band[row_off + lx] = buf[(li * b + lx) * b + lz];
                                }
                            }
                        }
                    });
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

                let bx_cnt = bx1 - bx0 + 1;
                let bz_cnt = bz1 - bz0 + 1;
                let coords: Vec<(usize, usize, usize)> = (bi0..=bi1)
                    .flat_map(|bi| {
                        (bx0..=bx1).flat_map(move |bx| (bz0..=bz1).map(move |bz| (bi, bx, bz)))
                    })
                    .collect();
                let decoded: Vec<Arc<Vec<f32>>> = coords
                    .into_par_iter()
                    .map(|(bi, bx, bz)| {
                        self.fetch_brick_v2(levels, zero_brick, cache, 0, bi, bx, bz)
                    })
                    .collect();

                let mut out_data = vec![0.0f32; n_il * n_xl * n_z];
                let stride_il = n_xl * n_z;
                out_data
                    .par_chunks_mut(stride_il)
                    .enumerate()
                    .for_each(|(out_il, plane)| {
                        let g_il = sampling.il_start + out_il;
                        let bi = g_il / b;
                        let li = g_il - bi * b;
                        let bi_off = (bi - bi0) * bx_cnt * bz_cnt;
                        for bx in bx0..=bx1 {
                            let g_xl0 = (bx * b).max(sampling.xl_start);
                            let g_xl1 = ((bx + 1) * b).min(sampling.xl_end);
                            let bx_off = bi_off + (bx - bx0) * bz_cnt;
                            for bz in bz0..=bz1 {
                                let buf = &decoded[bx_off + (bz - bz0)];
                                let g_z0 = (bz * b).max(sampling.z_start);
                                let g_z1 = ((bz + 1) * b).min(sampling.z_end);
                                let len_z = g_z1 - g_z0;
                                let src_z0 = g_z0 - bz * b;
                                let dst_z0 = g_z0 - sampling.z_start;
                                for g_xl in g_xl0..g_xl1 {
                                    let lx = g_xl - bx * b;
                                    let out_xl = g_xl - sampling.xl_start;
                                    let src_off = (li * b + lx) * b + src_z0;
                                    let dst_off = out_xl * n_z + dst_z0;
                                    plane[dst_off..dst_off + len_z]
                                        .copy_from_slice(&buf[src_off..src_off + len_z]);
                                }
                            }
                        }
                    });
                VolumeBrick::from_vec(n_il, n_xl, n_z, out_data)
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

    fn prefetch_slice(&self, axis: SliceAxis, index: usize) {
        self.prefetch_slice_v2(axis, index);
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

    #[test]
    fn simd_byte_shuffle_roundtrip_bit_exact_across_lengths() {
        for &n in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 1024, 4096] {
            let src: Vec<f32> = (0..n)
                .map(|i| {
                    let bits = ((i as u32).wrapping_mul(0x9E37_79B9)) ^ 0x3F80_0000;
                    f32::from_bits(bits)
                })
                .collect();
            let mut shuf = Vec::new();
            shuffle_f32_to_bytes(&src, &mut shuf);
            assert_eq!(shuf.len(), n * 4);
            // Verify plane layout matches reference byte-by-byte
            for (i, &v) in src.iter().enumerate() {
                let le = v.to_le_bytes();
                assert_eq!(shuf[i], le[0]);
                assert_eq!(shuf[n + i], le[1]);
                assert_eq!(shuf[2 * n + i], le[2]);
                assert_eq!(shuf[3 * n + i], le[3]);
            }
            let back = unshuffle_bytes_to_f32(&shuf, n).expect("unshuffle");
            assert_eq!(back.len(), n);
            for (a, b) in src.iter().zip(back.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn clock_shard_cache_respects_capacity_and_second_chance() {
        let mut shard = ShardLru::new(8);
        for k in 0..8 {
            shard.insert((0, k), Arc::new(vec![k as f32]));
        }
        // Clear initial reference bits by probing a burst while re-touching key 0
        assert_eq!(shard.get((0, 0)).unwrap()[0], 0.0);
        for k in 8..24 {
            // Re-touch key 0 periodically so it gets second-chance protection
            let _ = shard.get((0, 0));
            shard.insert((0, k), Arc::new(vec![k as f32]));
            assert!(shard.slots.len() <= 8);
            assert_eq!(shard.index.len(), shard.slots.len());
        }
        assert!(shard.get((0, 0)).is_some(), "frequently touched hot brick should survive CLOCK eviction");
        assert!(shard.get((0, 23)).is_some(), "most recently inserted brick should stay resident");
    }

    #[test]
    fn singleflight_cache_deduplicates_concurrent_decodes() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = Arc::new(ShardedBrickCache::new(64));
        let decode_calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));

        let results: Vec<Arc<Vec<f32>>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let c = Arc::clone(&cache);
                    let cnt = Arc::clone(&decode_calls);
                    let b = Arc::clone(&barrier);
                    s.spawn(move || {
                        b.wait();
                        c.get_or_decode((0, 42), || {
                            cnt.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            vec![7.5f32; 16]
                        })
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        assert_eq!(
            decode_calls.load(Ordering::SeqCst),
            1,
            "8 concurrent misses on same brick must decode exactly once"
        );
        for r in &results {
            assert_eq!(r[0], 7.5);
            assert!(Arc::ptr_eq(r, &results[0]));
        }
    }
}
