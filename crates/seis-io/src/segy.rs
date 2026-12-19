use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use memmap2::Mmap;
use rayon::prelude::*;
use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
use thiserror::Error;

use crate::bricked::{BrickedError, BrickedVolume, BrickedVolumeWriter};
use crate::volume::{InMemoryVolume, VolumeStore};

#[derive(Debug, Error)]
pub enum SegyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Bricked volume error: {0}")]
    Bricked(#[from] BrickedError),
    #[error("File is too small to be a valid SEG-Y file (need >= 3600 bytes)")]
    FileTooSmall,
    #[error("Unsupported SEG-Y sample format code: {0}")]
    UnsupportedFormat(i16),
    #[error("Invalid SEG-Y header: {0}")]
    InvalidHeader(String),
    #[error("No traces found in SEG-Y file")]
    NoTraces,
    #[error("SEG-Y import cancelled")]
    Cancelled,
}

/// Configurable byte offsets (1-based, per SEG-Y Rev 1 specification) for trace headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegyHeaderMapping {
    pub inline_byte: usize,
    pub crossline_byte: usize,
    pub x_byte: usize,
    pub y_byte: usize,
}

impl Default for SegyHeaderMapping {
    fn default() -> Self {
        Self {
            inline_byte: 189,
            crossline_byte: 193,
            x_byte: 181,
            y_byte: 185,
        }
    }
}

/// Parsed SEG-Y 400-byte binary reel header summary.
#[derive(Debug, Clone)]
pub struct SegyBinaryHeader {
    pub sample_interval_us: u16,
    pub samples_per_trace: u16,
    pub sample_format: i16,
    pub measurement_system: i16,
}

/// Summary of an imported SEG-Y volume alongside its textual header.
#[derive(Debug, Clone)]
pub struct SegyImportResult {
    pub textual_header: String,
    pub binary_header: SegyBinaryHeader,
    pub trace_count: usize,
    pub volume: InMemoryVolume,
}

/// Summary of an out-of-core streaming SEG-Y import written directly into a `.sbrk` `BrickedVolume`.
pub struct SegyBrickedImportResult {
    pub textual_header: String,
    pub binary_header: SegyBinaryHeader,
    pub trace_count: usize,
    pub effective_mapping: SegyHeaderMapping,
    pub volume: BrickedVolume,
}

/// Legacy / vendor 3D trace-header byte offset candidates tried only when the configured
/// Rev 1 bytes (e.g. IL=189, XL=193) are unpopulated across all traces.
const LEGACY_3D_CANDIDATES: &[SegyHeaderMapping] = &[
    // BOEM / USGS NAMSS / Digicon (Line-Byte-Pos: 221-224, CDP: 21-24, XY: 73/77)
    SegyHeaderMapping {
        inline_byte: 221,
        crossline_byte: 21,
        x_byte: 73,
        y_byte: 77,
    },
    // Landmark / SeisWorks (FieldRecord: 9-12, CDP: 21-24)
    SegyHeaderMapping {
        inline_byte: 9,
        crossline_byte: 21,
        x_byte: 73,
        y_byte: 77,
    },
    // Charisma / Western (EnergySourcePoint: 17-20, CDP: 21-24)
    SegyHeaderMapping {
        inline_byte: 17,
        crossline_byte: 21,
        x_byte: 73,
        y_byte: 77,
    },
];

/// Maximum voxels allowed for streaming out-of-core `.sbrk` import (~128 GiB uncompressed).
const MAX_BRICKED_IMPORT_SAMPLES: u64 = 32_000_000_000;
/// Maximum `(bricks_il * bricks_xl)` columns for streaming `.sbrk` import.
const MAX_BRICK_COLUMNS: usize = 4_000_000;

struct SegyPrologue {
    textual_header: String,
    binary_header: SegyBinaryHeader,
    header_bytes: u64,
    n_z: usize,
    trace_data_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
}

fn bytes_per_sample_for_format(sample_format: i16) -> Result<usize, SegyError> {
    match sample_format {
        1 | 2 | 5 => Ok(4),
        3 => Ok(2),
        8 => Ok(1),
        _ => Err(SegyError::UnsupportedFormat(sample_format)),
    }
}

fn parse_segy_prologue<R: Read + Seek>(reader: &mut R) -> Result<SegyPrologue, SegyError> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    if file_len < 3600 {
        return Err(SegyError::FileTooSmall);
    }
    reader.seek(SeekFrom::Start(0))?;

    let mut text_raw = [0u8; 3200];
    reader.read_exact(&mut text_raw)?;
    let textual_header = decode_textual_header(&text_raw);

    let mut bin_raw = [0u8; 400];
    reader.read_exact(&mut bin_raw)?;

    let sample_interval_us = read_be_u16(&bin_raw, 16);
    let samples_per_trace = read_be_u16(&bin_raw, 20);
    let sample_format = read_be_i16(&bin_raw, 24);
    let measurement_system = read_be_i16(&bin_raw, 54);
    // SEG-Y Rev 1 bytes 3505-3506 (offset 304 in 400-byte binary header): extended textual header count.
    let ext_hdr_count = read_be_i16(&bin_raw, 304);
    let mut header_bytes: u64 = 3600;
    if ext_hdr_count > 0 {
        let skip = (ext_hdr_count as u64).saturating_mul(3200);
        header_bytes = header_bytes.saturating_add(skip);
        if header_bytes > file_len {
            return Err(SegyError::InvalidHeader(format!(
                "SEG-Y declares {ext_hdr_count} extended textual headers exceeding file size"
            )));
        }
        reader.seek(SeekFrom::Start(header_bytes))?;
    } else if ext_hdr_count == -1 {
        // Variable number of 3200-byte extended textual headers terminated by `((SEG: EndText))`.
        let mut ext_buf = [0u8; 3200];
        let mut blocks = 0u64;
        while header_bytes + 3200 <= file_len && blocks < 1024 {
            reader.read_exact(&mut ext_buf)?;
            header_bytes += 3200;
            blocks += 1;
            let decoded = decode_textual_header(&ext_buf);
            if decoded.contains("((SEG: EndText))") {
                break;
            }
        }
    }

    let bytes_per_sample = bytes_per_sample_for_format(sample_format)?;

    if samples_per_trace == 0 {
        return Err(SegyError::InvalidHeader(
            "samples_per_trace in binary header is 0".into(),
        ));
    }

    let binary_header = SegyBinaryHeader {
        sample_interval_us,
        samples_per_trace,
        sample_format,
        measurement_system,
    };

    let n_z = samples_per_trace as usize;
    let trace_data_bytes = n_z * bytes_per_sample;
    let trace_stride = 240 + trace_data_bytes;
    let payload_bytes = file_len.saturating_sub(header_bytes);
    let trace_count = (payload_bytes / trace_stride as u64) as usize;

    if trace_count == 0 {
        return Err(SegyError::NoTraces);
    }

    Ok(SegyPrologue {
        textual_header,
        binary_header,
        header_bytes,
        n_z,
        trace_data_bytes,
        trace_stride,
        trace_count,
    })
}

#[inline]
fn read_header_il_xl(hdr: &[u8], idx: usize, mapping: SegyHeaderMapping) -> (i32, i32) {
    let il_off = mapping.inline_byte.saturating_sub(1);
    let xl_off = mapping.crossline_byte.saturating_sub(1);
    let il = if il_off + 4 <= 240 {
        read_be_i32(hdr, il_off)
    } else {
        1
    };
    let xl = if xl_off + 4 <= 240 {
        read_be_i32(hdr, xl_off)
    } else {
        (idx as i32) + 1
    };
    (il, xl)
}

fn scan_mmap_ranges(
    mmap: &[u8],
    header_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
    mapping: SegyHeaderMapping,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
    pct_start: u32,
    pct_end: u32,
) -> Result<(RangeStep, RangeStep, usize, usize), SegyError> {
    let mut il_set = BTreeSet::new();
    let mut xl_set = BTreeSet::new();
    let pct_span = pct_end.saturating_sub(pct_start);
    for idx in 0..trace_count {
        if idx & 0x3FFF == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(SegyError::Cancelled);
            }
            if let Some(p) = progress_pct
                && trace_count > 0
                && pct_span > 0
            {
                let frac = (idx as u64 * pct_span as u64) / trace_count as u64;
                p.store((pct_start + frac as u32).min(pct_end), Ordering::Relaxed);
            }
        }
        let off = header_bytes + idx * trace_stride;
        let hdr = &mmap[off..off + 240];
        let (il, xl) = read_header_il_xl(hdr, idx, mapping);
        il_set.insert(il);
        xl_set.insert(xl);
    }
    let il_vals: Vec<i32> = il_set.into_iter().collect();
    let xl_vals: Vec<i32> = xl_set.into_iter().collect();
    let il_step = infer_step(&il_vals);
    let xl_step = infer_step(&xl_vals);
    let il_range = RangeStep::new(*il_vals.first().unwrap(), *il_vals.last().unwrap(), il_step);
    let xl_range = RangeStep::new(*xl_vals.first().unwrap(), *xl_vals.last().unwrap(), xl_step);
    Ok((il_range, xl_range, il_vals.len(), xl_vals.len()))
}

fn is_plausible_3d_candidate(
    il_range: RangeStep,
    xl_range: RangeStep,
    uniq_il: usize,
    uniq_xl: usize,
    trace_count: usize,
) -> bool {
    if uniq_il <= 1 || uniq_xl <= 1 {
        return false;
    }
    let Some(grid_traces) = il_range.len().checked_mul(xl_range.len()) else {
        return false;
    };
    let Some(uniq_prod) = uniq_il.checked_mul(uniq_xl) else {
        return false;
    };
    grid_traces >= trace_count / 2
        && grid_traces <= trace_count.saturating_mul(4)
        && uniq_prod >= trace_count / 2
}

/// Stream a SEG-Y file directly into a compressed, memory-mapped `.sbrk` `BrickedVolume`
/// out-of-core (2 passes over `mmap`, parallel trace decode per brick column, ~40-100 MB RAM
/// even for multi-GB 3D surveys).
pub fn import_segy_to_bricked(
    segy_path: impl AsRef<Path>,
    out_sbrk_path: impl AsRef<Path>,
    mapping: SegyHeaderMapping,
    brick_dim: usize,
) -> Result<SegyBrickedImportResult, SegyError> {
    import_segy_to_bricked_with_progress(segy_path, out_sbrk_path, mapping, brick_dim, None, None)
}

/// Same as [`import_segy_to_bricked`], with cooperative cancellation (`cancel`) and live
/// `0..=100` percentage progress updates (`progress_pct`) for background UI workers.
pub fn import_segy_to_bricked_with_progress(
    segy_path: impl AsRef<Path>,
    out_sbrk_path: impl AsRef<Path>,
    mapping: SegyHeaderMapping,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
) -> Result<SegyBrickedImportResult, SegyError> {
    if let Some(p) = progress_pct {
        p.store(0, Ordering::Relaxed);
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(SegyError::Cancelled);
    }

    let segy_path = segy_path.as_ref();
    let name = segy_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("SEG-Y Volume")
        .to_string();

    let mut file = File::open(segy_path)?;
    let prologue = parse_segy_prologue(&mut file)?;
    let header_bytes = usize::try_from(prologue.header_bytes).map_err(|_| {
        SegyError::InvalidHeader("SEG-Y header offset exceeds addressable space".into())
    })?;

    // SAFETY: Read-only mapping of an immutable SEG-Y file during import.
    let mmap = unsafe { Mmap::map(&file)? };
    let required_bytes = header_bytes
        .checked_add(prologue.trace_count.saturating_mul(prologue.trace_stride))
        .unwrap_or(usize::MAX);
    if mmap.len() < required_bytes {
        return Err(SegyError::InvalidHeader(
            "SEG-Y file truncated relative to expected trace payload".into(),
        ));
    }

    let first_delay_ms = read_be_i16(&mmap[header_bytes..header_bytes + 240], 108) as f32;

    // Pass 1 (0..5%): header-only geometry scan (zero sample decoding).
    let (mut il_range, mut xl_range, mut uniq_il, mut uniq_xl) = scan_mmap_ranges(
        &mmap,
        header_bytes,
        prologue.trace_stride,
        prologue.trace_count,
        mapping,
        cancel,
        progress_pct,
        0,
        5,
    )?;
    let mut effective_mapping = mapping;
    let mut fallback_2d = false;

    // If configured bytes (e.g. Rev 1 189/193) are unpopulated across all traces, try common
    // legacy 3D header byte pairs (e.g. BOEM/USGS NAMSS 221/21) before falling back to 2D.
    if uniq_il == 1 && uniq_xl == 1 && prologue.trace_count > 1 {
        let mut matched_legacy = false;
        for &cand in LEGACY_3D_CANDIDATES {
            let (c_il, c_xl, c_uil, c_uxl) = scan_mmap_ranges(
                &mmap,
                header_bytes,
                prologue.trace_stride,
                prologue.trace_count,
                cand,
                cancel,
                None,
                5,
                6,
            )?;
            if is_plausible_3d_candidate(c_il, c_xl, c_uil, c_uxl, prologue.trace_count) {
                il_range = c_il;
                xl_range = c_xl;
                uniq_il = c_uil;
                uniq_xl = c_uxl;
                effective_mapping = cand;
                matched_legacy = true;
                break;
            }
        }
        if !matched_legacy {
            fallback_2d = true;
            il_range = RangeStep::new(1, 1, 1);
            xl_range = RangeStep::new(1, prologue.trace_count as i32, 1);
            uniq_il = 1;
            uniq_xl = prologue.trace_count;
        }
    }
    let _ = (uniq_il, uniq_xl);

    if let Some(p) = progress_pct {
        p.store(6, Ordering::Relaxed);
    }

    let dt_ms = if prologue.binary_header.sample_interval_us > 0 {
        prologue.binary_header.sample_interval_us as f32 / 1000.0
    } else {
        4.0
    };

    let survey = SurvInfo {
        name,
        inline: il_range,
        crossline: xl_range,
        z: ZRange::new(first_delay_ms, dt_ms, prologue.n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: [0.0, 0.0],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 0.0,
    };

    let n_il = survey.n_il();
    let n_xl = survey.n_xl();
    let n_z = survey.n_z();

    let grid_traces = (n_il as u64).checked_mul(n_xl as u64);
    let total_samples = grid_traces.and_then(|t| t.checked_mul(n_z as u64));
    if total_samples.is_none_or(|n| n > MAX_BRICKED_IMPORT_SAMPLES) {
        return Err(SegyError::InvalidHeader(format!(
            "Inferred 3D grid {n_il}x{n_xl}x{n_z} exceeds streaming import limit — check Inline/Crossline byte offsets (IL={}, XL={})",
            effective_mapping.inline_byte,
            effective_mapping.crossline_byte,
        )));
    }

    // Sparsity guard: reject corrupt byte offsets that imply a mostly empty grid.
    let sparse_limit = (prologue.trace_count as u64)
        .saturating_mul(16)
        .max(1_000_000);
    if n_il > 1 && n_xl > 1 && grid_traces.is_none_or(|t| t > sparse_limit) {
        return Err(SegyError::InvalidHeader(format!(
            "Inferred 3D grid {n_il}x{n_xl} is too sparse for {} traces — check Inline/Crossline byte offsets (IL={}, XL={})",
            prologue.trace_count,
            effective_mapping.inline_byte,
            effective_mapping.crossline_byte,
        )));
    }

    let b = brick_dim.clamp(16, 128);
    let bricks_il = n_il.div_ceil(b);
    let bricks_xl = n_xl.div_ceil(b);
    let bricks_z = n_z.div_ceil(b);
    let n_cols = bricks_il.checked_mul(bricks_xl).ok_or_else(|| {
        SegyError::InvalidHeader(format!("Brick column count overflow for {n_il}x{n_xl}"))
    })?;
    if n_cols > MAX_BRICK_COLUMNS {
        return Err(SegyError::InvalidHeader(format!(
            "Inferred brick column count ({n_cols}) exceeds streaming limit — check Inline/Crossline byte offsets (IL={}, XL={})",
            effective_mapping.inline_byte,
            effective_mapping.crossline_byte,
        )));
    }

    if (prologue.trace_count as u64) >= (1u64 << 40) {
        return Err(SegyError::InvalidHeader(
            "SEG-Y trace count exceeds addressable index range".into(),
        ));
    }

    // Build compact per-brick-column trace index (6..10%; 8 bytes/trace).
    let mut col_buckets: Vec<Vec<u64>> = vec![Vec::new(); n_cols];
    for idx in 0..prologue.trace_count {
        if idx & 0x3FFF == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(SegyError::Cancelled);
            }
            if let Some(p) = progress_pct
                && prologue.trace_count > 0
            {
                let frac = (idx as u64 * 4) / prologue.trace_count as u64;
                p.store((6 + frac as u32).min(10), Ordering::Relaxed);
            }
        }
        let (i_idx, x_idx) = if fallback_2d {
            (0usize, idx)
        } else {
            let off = header_bytes + idx * prologue.trace_stride;
            let hdr = &mmap[off..off + 240];
            let (il, xl) = read_header_il_xl(hdr, idx, effective_mapping);
            let (Some(ii), Some(xi)) = (il_range.index_of(il), xl_range.index_of(xl)) else {
                continue;
            };
            (ii, xi)
        };
        let bi = i_idx / b;
        let bx = x_idx / b;
        let li = (i_idx % b) as u64;
        let lx = (x_idx % b) as u64;
        let packed = (idx as u64) | (li << 40) | (lx << 48);
        col_buckets[bi * bricks_xl + bx].push(packed);
    }

    if let Some(p) = progress_pct {
        p.store(10, Ordering::Relaxed);
    }

    // Pass 2 (10..85%): stream brick column by brick column straight into compressed `.sbrk` on disk.
    let mut writer = BrickedVolumeWriter::create(out_sbrk_path, survey, b)?;
    let sample_format = prologue.binary_header.sample_format;
    let trace_stride = prologue.trace_stride;
    let trace_data_bytes = prologue.trace_data_bytes;
    let mmap_slice: &[u8] = &mmap;

    let mut col_buf: Vec<f32> = Vec::new();
    let mut slot_trace: Vec<u64> = Vec::new();
    let mut cols_done: usize = 0;

    for bi in 0..bricks_il {
        let il0 = bi * b;
        let ni = (il0 + b).min(n_il) - il0;
        for bx in 0..bricks_xl {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                writer.abort();
                return Err(SegyError::Cancelled);
            }

            let bucket = &col_buckets[bi * bricks_xl + bx];
            if !bucket.is_empty() {
                let xl0 = bx * b;
                let nx = (xl0 + b).min(n_xl) - xl0;
                let n_slots = ni * nx;

                slot_trace.clear();
                slot_trace.resize(n_slots, u64::MAX);
                for &packed in bucket {
                    let trc_idx = packed & 0x0000_00FF_FFFF_FFFF;
                    let li = ((packed >> 40) & 0xFF) as usize;
                    let lx = ((packed >> 48) & 0xFF) as usize;
                    slot_trace[li * nx + lx] = trc_idx;
                }

                col_buf.resize(n_slots * n_z, 0.0);
                col_buf
                    .par_chunks_mut(n_z)
                    .enumerate()
                    .try_for_each(|(slot, dst)| -> Result<(), SegyError> {
                        let trc_idx = slot_trace[slot];
                        if trc_idx == u64::MAX {
                            dst.fill(0.0);
                            return Ok(());
                        }
                        let data_off = header_bytes + (trc_idx as usize) * trace_stride + 240;
                        let raw = &mmap_slice[data_off..data_off + trace_data_bytes];
                        decode_samples(raw, sample_format, dst)
                    })?;

                for bz in 0..bricks_z {
                    let z0 = bz * b;
                    let nz = (z0 + b).min(n_z) - z0;
                    let mut sub = VolumeBrick::zeros(ni, nx, nz);
                    for slot in 0..n_slots {
                        let src = &col_buf[slot * n_z + z0..slot * n_z + z0 + nz];
                        sub.data[slot * nz..(slot + 1) * nz].copy_from_slice(src);
                    }
                    writer.write_brick(bi, bx, bz, &sub)?;
                }
            }

            cols_done += 1;
            if let Some(p) = progress_pct
                && n_cols > 0
            {
                let frac = (cols_done as u64 * 75) / n_cols as u64;
                p.store((10 + frac as u32).min(85), Ordering::Relaxed);
            }
        }
    }

    // Pass 3 (85..100%): out-of-core 2x/4x LOD pyramid + atomic rename.
    let volume = match writer.finish_with_progress(cancel, progress_pct, 85, 100) {
        Ok(v) => v,
        Err(BrickedError::Cancelled) => return Err(SegyError::Cancelled),
        Err(e) => return Err(SegyError::Bricked(e)),
    };
    Ok(SegyBrickedImportResult {
        textual_header: prologue.textual_header,
        binary_header: prologue.binary_header,
        trace_count: prologue.trace_count,
        effective_mapping,
        volume,
    })
}

/// Load a 3D (or 2D fallback) SEG-Y file from disk into an `InMemoryVolume`.
pub fn load_segy_file(
    path: impl AsRef<Path>,
    mapping: SegyHeaderMapping,
) -> Result<SegyImportResult, SegyError> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("SEG-Y Volume")
        .to_string();
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    load_segy_reader(&mut reader, name, mapping)
}

/// Load SEG-Y from any `Read + Seek` stream (also used for unit tests).
pub fn load_segy_reader<R: Read + Seek>(
    reader: &mut R,
    name: String,
    mapping: SegyHeaderMapping,
) -> Result<SegyImportResult, SegyError> {
    let prologue = parse_segy_prologue(reader)?;
    let n_z = prologue.n_z;
    let trace_count = prologue.trace_count;
    let sample_format = prologue.binary_header.sample_format;

    let mut hdr_buf = [0u8; 240];
    let mut raw_samples = vec![0u8; prologue.trace_data_bytes];

    let mut raw_traces: Vec<(i32, i32, Vec<f32>)> = Vec::with_capacity(trace_count);
    let mut il_set = BTreeSet::new();
    let mut xl_set = BTreeSet::new();
    let mut first_delay_ms: Option<f32> = None;

    for idx in 0..trace_count {
        reader.read_exact(&mut hdr_buf)?;
        reader.read_exact(&mut raw_samples)?;

        if first_delay_ms.is_none() {
            let delay = read_be_i16(&hdr_buf, 108) as f32;
            first_delay_ms = Some(delay);
        }

        let (il, xl) = read_header_il_xl(&hdr_buf, idx, mapping);

        il_set.insert(il);
        xl_set.insert(xl);

        let mut samples = vec![0.0f32; n_z];
        decode_samples(&raw_samples, sample_format, &mut samples)?;
        raw_traces.push((il, xl, samples));
    }

    // Fallback if inline/crossline headers were unpopulated (all identical): treat as 2D line.
    if il_set.len() == 1 && xl_set.len() == 1 && trace_count > 1 {
        il_set.clear();
        xl_set.clear();
        il_set.insert(1);
        for (i, trc) in raw_traces.iter_mut().enumerate() {
            trc.0 = 1;
            trc.1 = (i as i32) + 1;
            xl_set.insert(trc.1);
        }
    }

    let il_vals: Vec<i32> = il_set.into_iter().collect();
    let xl_vals: Vec<i32> = xl_set.into_iter().collect();

    let il_step = infer_step(&il_vals);
    let xl_step = infer_step(&xl_vals);
    let il_range = RangeStep::new(*il_vals.first().unwrap(), *il_vals.last().unwrap(), il_step);
    let xl_range = RangeStep::new(*xl_vals.first().unwrap(), *xl_vals.last().unwrap(), xl_step);

    let dt_ms = if prologue.binary_header.sample_interval_us > 0 {
        prologue.binary_header.sample_interval_us as f32 / 1000.0
    } else {
        4.0
    };

    let survey = SurvInfo {
        name,
        inline: il_range,
        crossline: xl_range,
        z: ZRange::new(first_delay_ms.unwrap_or(0.0), dt_ms, n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: [0.0, 0.0],
        inline_bin_size: 25.0,
        crossline_bin_size: 25.0,
        azimuth_deg: 0.0,
    };

    // Guard against corrupt inline/crossline header byte offsets requesting gigabytes of sparse RAM.
    const MAX_IMPORT_SAMPLES: usize = 512_000_000;
    let total_samples = survey
        .n_il()
        .checked_mul(survey.n_xl())
        .and_then(|v| v.checked_mul(survey.n_z()));
    if total_samples.is_none_or(|n| n > MAX_IMPORT_SAMPLES) {
        return Err(SegyError::InvalidHeader(format!(
            "Inferred 3D grid {}x{}x{} exceeds in-memory RAM import limit ({MAX_IMPORT_SAMPLES} samples) — use streaming import_segy_to_bricked or check Inline/Crossline byte offsets (current IL={}, XL={})",
            survey.n_il(),
            survey.n_xl(),
            survey.n_z(),
            mapping.inline_byte,
            mapping.crossline_byte,
        )));
    }

    let mut brick = VolumeBrick::zeros(survey.n_il(), survey.n_xl(), survey.n_z());
    for (il, xl, samples) in raw_traces {
        if let (Some(i_idx), Some(x_idx)) = (il_range.index_of(il), xl_range.index_of(xl)) {
            brick.trace_mut(i_idx, x_idx).copy_from_slice(&samples);
        }
    }

    let volume = InMemoryVolume::new(survey, brick);
    Ok(SegyImportResult {
        textual_header: prologue.textual_header,
        binary_header: prologue.binary_header,
        trace_count,
        volume,
    })
}

/// Export any `VolumeStore` to standard SEG-Y Rev 1 (IEEE float32 or IBM float32).
pub fn write_segy_file(
    path: impl AsRef<Path>,
    store: &dyn VolumeStore,
    use_ibm_float: bool,
) -> Result<(), SegyError> {
    let s = store.survey();
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    // 3200-byte ASCII textual header
    let mut text = vec![b' '; 3200];
    let banner = format!(
        "C01 SEISTECT EXPORT: {:<58} C02 IL {}-{} XL {}-{} Z {}-{} {} (nZ={})",
        s.name,
        s.inline.start,
        s.inline.stop,
        s.crossline.start,
        s.crossline.stop,
        s.z.start,
        s.z.stop(),
        s.z_domain.unit_label(),
        s.n_z(),
    );
    let b_bytes = banner.as_bytes();
    let copy_len = b_bytes.len().min(3200);
    text[..copy_len].copy_from_slice(&b_bytes[..copy_len]);
    writer.write_all(&text)?;

    // 400-byte big-endian binary header
    let mut bin = [0u8; 400];
    let dt_us = (s.z.step * 1000.0).round().clamp(1.0, u16::MAX as f32) as u16;
    let n_z = s.n_z().min(u16::MAX as usize) as u16;
    let fmt: i16 = if use_ibm_float { 1 } else { 5 };
    bin[16..18].copy_from_slice(&dt_us.to_be_bytes());
    bin[20..22].copy_from_slice(&n_z.to_be_bytes());
    bin[24..26].copy_from_slice(&fmt.to_be_bytes());
    bin[54..56].copy_from_slice(&1i16.to_be_bytes()); // meters
    writer.write_all(&bin)?;

    let mut seq = 0i32;
    let delay_ms = s.z.start.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    for il in 0..s.n_il() {
        let il_val = s.inline.value_at(il);
        for xl in 0..s.n_xl() {
            seq += 1;
            let xl_val = s.crossline.value_at(xl);
            let [wx, wy, _] = s.grid_to_world(il as f32, xl as f32, 0.0);

            let mut th = [0u8; 240];
            th[0..4].copy_from_slice(&seq.to_be_bytes());
            th[4..8].copy_from_slice(&seq.to_be_bytes());
            th[70..72].copy_from_slice(&1i16.to_be_bytes());
            th[72..76].copy_from_slice(&(wx.round() as i32).to_be_bytes());
            th[76..80].copy_from_slice(&(wy.round() as i32).to_be_bytes());
            th[108..110].copy_from_slice(&delay_ms.to_be_bytes());
            th[114..116].copy_from_slice(&n_z.to_be_bytes());
            th[116..118].copy_from_slice(&dt_us.to_be_bytes());
            th[180..184].copy_from_slice(&(wx.round() as i32).to_be_bytes());
            th[184..188].copy_from_slice(&(wy.round() as i32).to_be_bytes());
            th[188..192].copy_from_slice(&il_val.to_be_bytes());
            th[192..196].copy_from_slice(&xl_val.to_be_bytes());
            writer.write_all(&th)?;

            let trc = store.read_trace(il, xl);
            for &v in &trc[..n_z as usize] {
                if use_ibm_float {
                    writer.write_all(&ieee_to_ibm_f32(v).to_be_bytes())?;
                } else {
                    writer.write_all(&v.to_be_bytes())?;
                }
            }
        }
    }
    writer.flush()?;
    Ok(())
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn infer_step(sorted_unique: &[i32]) -> i32 {
    if sorted_unique.len() < 2 {
        return 1;
    }
    let mut g = 0u64;
    for w in sorted_unique.windows(2) {
        let d = ((w[1] as i64) - (w[0] as i64)).unsigned_abs();
        if d > 0 {
            g = if g == 0 { d } else { gcd_u64(g, d) };
            if g == 1 {
                return 1;
            }
        }
    }
    if g == 0 || g > i32::MAX as u64 {
        1
    } else {
        g as i32
    }
}

fn decode_samples(raw: &[u8], format: i16, out: &mut [f32]) -> Result<(), SegyError> {
    match format {
        1 => {
            for (chunk, dst) in raw.chunks_exact(4).zip(out.iter_mut()) {
                let bits = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                *dst = ibm_to_ieee_f32(bits);
            }
        }
        2 => {
            for (chunk, dst) in raw.chunks_exact(4).zip(out.iter_mut()) {
                *dst = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32;
            }
        }
        3 => {
            for (chunk, dst) in raw.chunks_exact(2).zip(out.iter_mut()) {
                *dst = i16::from_be_bytes([chunk[0], chunk[1]]) as f32;
            }
        }
        5 => {
            for (chunk, dst) in raw.chunks_exact(4).zip(out.iter_mut()) {
                *dst = f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        8 => {
            for (&b, dst) in raw.iter().zip(out.iter_mut()) {
                *dst = (b as i8) as f32;
            }
        }
        _ => return Err(SegyError::UnsupportedFormat(format)),
    }
    Ok(())
}

/// Convert a 32-bit IBM System/360 floating-point word (SEG-Y format code 1) into IEEE 754 `f32`.
#[inline]
pub fn ibm_to_ieee_f32(ibm: u32) -> f32 {
    if ibm == 0 {
        return 0.0;
    }
    let sign = if (ibm & 0x8000_0000) != 0 { -1.0f64 } else { 1.0f64 };
    let exp = ((ibm >> 24) & 0x7f) as i32 - 64;
    let frac = (ibm & 0x00ff_ffff) as f64 / (1u64 << 24) as f64;
    if frac == 0.0 {
        return 0.0;
    }
    (sign * frac * 16.0f64.powi(exp)) as f32
}

/// Convert an IEEE 754 `f32` into IBM 32-bit float (useful for SEG-Y export & round-trip tests).
pub fn ieee_to_ibm_f32(val: f32) -> u32 {
    if val == 0.0 || !val.is_finite() {
        return 0;
    }
    let sign = if val < 0.0 { 0x8000_0000u32 } else { 0 };
    let mut mag = (val as f64).abs();
    let mut exp: i32 = 64;
    while mag >= 1.0 {
        mag /= 16.0;
        exp += 1;
    }
    while mag < 1.0 / 16.0 && exp > 0 {
        mag *= 16.0;
        exp -= 1;
    }
    let exp_bits = (exp.clamp(0, 127) as u32) << 24;
    let frac_bits = ((mag * (1u64 << 24) as f64).round() as u32) & 0x00ff_ffff;
    sign | exp_bits | frac_bits
}

fn read_be_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

fn read_be_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_be_bytes([buf[off], buf[off + 1]])
}

fn read_be_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Decodes a 3200-byte SEG-Y textual header (auto-detecting EBCDIC vs ASCII) into 40 lines of 80 chars.
pub fn decode_textual_header(raw: &[u8; 3200]) -> String {
    // Heuristic: EBCDIC spaces are 0x40 and 'C' is 0xC3; ASCII spaces are 0x20.
    let ebcdic_spaces = raw.iter().filter(|&&b| b == 0x40).count();
    let ascii_spaces = raw.iter().filter(|&&b| b == 0x20).count();
    let is_ebcdic = ebcdic_spaces > ascii_spaces;

    let mut out = String::with_capacity(3240);
    for line in raw.chunks_exact(80) {
        for &b in line {
            let ch = if is_ebcdic {
                ebcdic_to_ascii(b)
            } else if (0x20..=0x7e).contains(&b) {
                b as char
            } else {
                ' '
            };
            out.push(ch);
        }
        out.push('\n');
    }
    out
}

fn ebcdic_to_ascii(b: u8) -> char {
    const TABLE: [u8; 256] = [
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        b' ', 32, 32, 32, 32, 32, 32, 32, 32, 32, b'[', b'.', b'<', b'(', b'+', b'!',
        b'&', 32, 32, 32, 32, 32, 32, 32, 32, 32, b']', b'$', b'*', b')', b';', b'^',
        b'-', b'/', 32, 32, 32, 32, 32, 32, 32, 32, b'|', b',', b'%', b'_', b'>', b'?',
        32, 32, 32, 32, 32, 32, 32, 32, 32, b'`', b':', b'#', b'@', b'\'', b'=', b'"',
        32, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h', b'i', 32, 32, 32, 32, 32, 32,
        32, b'j', b'k', b'l', b'm', b'n', b'o', b'p', b'q', b'r', 32, 32, 32, 32, 32, 32,
        32, b'~', b's', b't', b'u', b'v', b'w', b'x', b'y', b'z', 32, 32, 32, 32, 32, 32,
        32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32,
        b'{', b'A', b'B', b'C', b'D', b'E', b'F', b'G', b'H', b'I', 32, 32, 32, 32, 32, 32,
        b'}', b'J', b'K', b'L', b'M', b'N', b'O', b'P', b'Q', b'R', 32, 32, 32, 32, 32, 32,
        b'\\', 32, b'S', b'T', b'U', b'V', b'W', b'X', b'Y', b'Z', 32, 32, 32, 32, 32, 32,
        b'0', b'1', b'2', b'3', b'4', b'5', b'6', b'7', b'8', b'9', 32, 32, 32, 32, 32, 32,
    ];
    TABLE[b as usize] as char
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::volume::VolumeStore;

    #[test]
    fn ibm_float_roundtrip() {
        for &v in &[0.0f32, 1.0, -1.0, 0.25, -123.456, 0.00078125, 1024.5] {
            let ibm = ieee_to_ibm_f32(v);
            let back = ibm_to_ieee_f32(ibm);
            assert!((v - back).abs() <= v.abs() * 1e-5 + 1e-6, "v={v} back={back}");
        }
    }

    #[test]
    fn segy_ibm_3d_roundtrip() {
        let mut buf = Vec::new();
        // 3200-byte ASCII textual header
        let mut text = vec![b' '; 3200];
        text[..18].copy_from_slice(b"C01 SEISTECT TEST ");
        buf.extend_from_slice(&text);

        // 400-byte binary header: dt = 4000 us, n_z = 8, format = 1 (IBM float)
        let mut bin = [0u8; 400];
        bin[16..18].copy_from_slice(&4000u16.to_be_bytes());
        bin[20..22].copy_from_slice(&8u16.to_be_bytes());
        bin[24..26].copy_from_slice(&1i16.to_be_bytes());
        buf.extend_from_slice(&bin);

        // 2x3 grid of traces
        for il in [10i32, 12] {
            for xl in [100i32, 101, 102] {
                let mut th = [0u8; 240];
                th[188..192].copy_from_slice(&il.to_be_bytes());
                th[192..196].copy_from_slice(&xl.to_be_bytes());
                buf.extend_from_slice(&th);
                for z in 0..8 {
                    let val = (il as f32) * 0.1 + (xl as f32) * 0.01 + (z as f32);
                    buf.extend_from_slice(&ieee_to_ibm_f32(val).to_be_bytes());
                }
            }
        }

        let mut cursor = Cursor::new(buf);
        let res = load_segy_reader(&mut cursor, "test.sgy".into(), SegyHeaderMapping::default())
            .expect("valid SEG-Y");
        assert_eq!(res.trace_count, 6);
        assert_eq!(res.volume.survey().n_il(), 2);
        assert_eq!(res.volume.survey().n_xl(), 3);
        assert_eq!(res.volume.survey().n_z(), 8);

        let trc = res.volume.read_trace(1, 2); // il=12, xl=102
        let expected_z3 = 12.0 * 0.1 + 102.0 * 0.01 + 3.0;
        assert!((trc[3] - expected_z3).abs() < 1e-4);
    }

    #[test]
    fn write_and_reload_segy_ieee_roundtrip() {
        let vol = crate::synthetic::generate_synthetic_volume(&crate::synthetic::SyntheticConfig {
            n_il: 8,
            n_xl: 10,
            n_z: 32,
            ..Default::default()
        });
        let tmp = std::env::temp_dir().join("seistect_export_test.sgy");
        write_segy_file(&tmp, &vol, false).expect("write SEG-Y");
        let reloaded = load_segy_file(&tmp, SegyHeaderMapping::default()).expect("reload SEG-Y");
        assert_eq!(reloaded.volume.survey().n_il(), 8);
        assert_eq!(reloaded.volume.survey().n_xl(), 10);
        assert_eq!(reloaded.volume.survey().n_z(), 32);
        assert_eq!(vol.read_trace(3, 5), reloaded.volume.read_trace(3, 5));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn streaming_segy_to_bricked_roundtrip() {
        let vol = crate::synthetic::generate_synthetic_volume(&crate::synthetic::SyntheticConfig {
            n_il: 20,
            n_xl: 24,
            n_z: 40,
            ..Default::default()
        });
        let segy_tmp = std::env::temp_dir().join("seistect_stream_test.sgy");
        let sbrk_tmp = std::env::temp_dir().join("seistect_stream_test.sbrk");
        write_segy_file(&segy_tmp, &vol, false).expect("write SEG-Y");

        let progress = AtomicU32::new(u32::MAX);
        let cancel = AtomicBool::new(false);
        let res = import_segy_to_bricked_with_progress(
            &segy_tmp,
            &sbrk_tmp,
            SegyHeaderMapping::default(),
            16,
            Some(&cancel),
            Some(&progress),
        )
        .expect("streaming SEG-Y -> .sbrk import");
        assert_eq!(progress.load(Ordering::Relaxed), 100);
        assert_eq!(res.trace_count, 20 * 24);
        assert_eq!(res.volume.survey().n_il(), 20);
        assert_eq!(res.volume.survey().n_xl(), 24);
        assert_eq!(res.volume.survey().n_z(), 40);
        assert_eq!(vol.read_trace(0, 0), res.volume.read_trace(0, 0));
        assert_eq!(vol.read_trace(17, 21), res.volume.read_trace(17, 21));
        assert_eq!(vol.read_trace(19, 23), res.volume.read_trace(19, 23));

        // Verify cancellation aborts cleanly and leaves no output file behind.
        let sbrk_cancel = std::env::temp_dir().join("seistect_stream_cancel.sbrk");
        let _ = std::fs::remove_file(&sbrk_cancel);
        cancel.store(true, Ordering::Relaxed);
        let err = import_segy_to_bricked_with_progress(
            &segy_tmp,
            &sbrk_cancel,
            SegyHeaderMapping::default(),
            16,
            Some(&cancel),
            Some(&progress),
        )
        .err()
        .expect("cancelled import should error");
        assert!(matches!(err, SegyError::Cancelled));
        assert!(!sbrk_cancel.exists());

        let _ = std::fs::remove_file(&segy_tmp);
        let _ = std::fs::remove_file(&sbrk_tmp);
    }

    #[test]
    fn streaming_segy_auto_detects_legacy_221_21_headers() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&vec![b' '; 3200]);
        let mut bin = [0u8; 400];
        bin[16..18].copy_from_slice(&4000u16.to_be_bytes());
        bin[20..22].copy_from_slice(&12u16.to_be_bytes());
        bin[24..26].copy_from_slice(&5i16.to_be_bytes()); // IEEE float32
        buf.extend_from_slice(&bin);

        // Leave Rev 1 bytes 189/193 zero, populate BOEM/USGS NAMSS bytes 221 (IL) and 21 (XL).
        for il in [100i32, 102, 104] {
            for xl in [50i32, 51, 52, 53] {
                let mut th = [0u8; 240];
                th[220..224].copy_from_slice(&il.to_be_bytes());
                th[20..24].copy_from_slice(&xl.to_be_bytes());
                buf.extend_from_slice(&th);
                for z in 0..12 {
                    let v = (il as f32) + (xl as f32) * 0.01 + (z as f32) * 0.001;
                    buf.extend_from_slice(&v.to_be_bytes());
                }
            }
        }

        let segy_tmp = std::env::temp_dir().join("seistect_legacy_221_21.sgy");
        let sbrk_tmp = std::env::temp_dir().join("seistect_legacy_221_21.sbrk");
        std::fs::write(&segy_tmp, &buf).expect("write legacy SEG-Y");

        let res = import_segy_to_bricked(&segy_tmp, &sbrk_tmp, SegyHeaderMapping::default(), 16)
            .expect("auto-detect legacy 221/21 SEG-Y");
        assert_eq!(res.effective_mapping.inline_byte, 221);
        assert_eq!(res.effective_mapping.crossline_byte, 21);
        assert_eq!(res.volume.survey().n_il(), 3);
        assert_eq!(res.volume.survey().n_xl(), 4);
        assert_eq!(res.volume.survey().n_z(), 12);
        let trc = res.volume.read_trace(2, 3); // il=104, xl=53
        assert!((trc[5] - 104.535).abs() < 1e-4, "got {}", trc[5]);

        let _ = std::fs::remove_file(&segy_tmp);
        let _ = std::fs::remove_file(&sbrk_tmp);
    }

    #[test]
    #[ignore = "reads multi-GB local segy_data volumes"]
    fn streaming_real_poseidon_and_usgs_namss_smoke() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../segy_data");
        let cases = [
            (
                "poseidon",
                root.join("poseidon_3d/poseidon_full_stack_agc_1024x1024.segy"),
                (1024usize, 1024usize, 1501usize),
                (189usize, 193usize),
            ),
            (
                "usgs_namss_b0095la",
                root.join("usgs_namss/B-00-95-LA/Data/G3D202012-01.sgy"),
                (376usize, 676usize, 834usize),
                (221usize, 21usize),
            ),
        ];

        for (tag, segy_path, (exp_il, exp_xl, exp_z), (exp_il_b, exp_xl_b)) in cases {
            if !segy_path.exists() {
                continue;
            }
            let sbrk_tmp = std::env::temp_dir().join(format!("seistect_smoke_{tag}.sbrk"));
            let t0 = std::time::Instant::now();
            let res = import_segy_to_bricked(
                &segy_path,
                &sbrk_tmp,
                SegyHeaderMapping::default(),
                crate::bricked::DEFAULT_BRICK_DIM,
            )
            .expect("streaming import real SEG-Y");
            let dt = t0.elapsed();
            let s = res.volume.survey();
            let out_bytes = std::fs::metadata(&sbrk_tmp).map(|m| m.len()).unwrap_or(0);
            println!(
                "[OK] {tag}: {}x{}x{} ({} traces, IL_byte={}, XL_byte={}) -> {:.2} GiB .sbrk in {:.2}s | stats={:?}",
                s.n_il(),
                s.n_xl(),
                s.n_z(),
                res.trace_count,
                res.effective_mapping.inline_byte,
                res.effective_mapping.crossline_byte,
                out_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                dt.as_secs_f64(),
                res.volume.stats(),
            );
            assert_eq!((s.n_il(), s.n_xl(), s.n_z()), (exp_il, exp_xl, exp_z));
            assert_eq!(
                (res.effective_mapping.inline_byte, res.effective_mapping.crossline_byte),
                (exp_il_b, exp_xl_b)
            );
            let center = res.volume.read_trace(exp_il / 2, exp_xl / 2);
            assert_eq!(center.len(), exp_z);
            assert!(center.iter().any(|&v| v.abs() > 0.0));

            if tag == "poseidon" {
                let vol = &res.volume;
                let t_lod1 = std::time::Instant::now();
                let _ = vol.read_slice_lod(seis_core::SliceAxis::Inline, exp_il / 2, 1);
                let _ = vol.read_slice_lod(seis_core::SliceAxis::Crossline, exp_xl / 2, 1);
                let _ = vol.read_slice_lod(seis_core::SliceAxis::ZSlice, exp_z / 2, 1);
                let lod1_ms = t_lod1.elapsed().as_secs_f64() * 1000.0;

                let t_cold = std::time::Instant::now();
                let _ = vol.read_slice(seis_core::SliceAxis::Inline, exp_il / 2);
                let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

                let t_warm = std::time::Instant::now();
                let _ = vol.read_slice(seis_core::SliceAxis::Inline, exp_il / 2 + 1);
                let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

                let t_rl = std::time::Instant::now();
                let wps = [
                    [(exp_il - 1) as f32 * 0.12, (exp_xl - 1) as f32 * 0.18],
                    [(exp_il - 1) as f32 * 0.38, (exp_xl - 1) as f32 * 0.45],
                    [(exp_il - 1) as f32 * 0.85, (exp_xl - 1) as f32 * 0.82],
                ];
                let rl = crate::random_line::extract_random_line(vol, &wps);
                let rl_ms = t_rl.elapsed().as_secs_f64() * 1000.0;

                let t_cloud = std::time::Instant::now();
                let cloud = vol.read_brick_for_gpu_cloud(67_108_864);
                let cloud_ms = t_cloud.elapsed().as_secs_f64() * 1000.0;

                println!(
                    "[BENCH] poseidon vis: 3x LOD-1 init={lod1_ms:.1} ms | LOD-0 inline cold={cold_ms:.1} ms | LOD-0 inline warm(+1)={warm_ms:.1} ms | random_line({} traces)={rl_ms:.1} ms | LOD-2 cloud({}x{}x{})={cloud_ms:.1} ms",
                    rl.trace_coords.len(),
                    cloud.layout.n_il,
                    cloud.layout.n_xl,
                    cloud.layout.n_z,
                );
            }
            let _ = std::fs::remove_file(&sbrk_tmp);
        }
    }
}
