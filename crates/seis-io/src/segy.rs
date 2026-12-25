use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use memmap2::Mmap;
use rayon::prelude::*;
use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
use thiserror::Error;

use crate::bricked::{
    BrickEntry, BrickStats, BrickedError, BrickedVolume, BrickedVolumeWriter, ReusableBrickBuf,
    accumulate_trace_stats, assemble_octant_brick_into, compress_padded_brick_into,
    downsample_brick_to_octant, downsample_slab_2x2x2, read_exact_at_file, with_tls_brick_buf_dim,
};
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
/// Maximum trace count for caching `(il, xl)` header pairs in RAM during Pass 1 (~128 MiB cap).
const MAX_CACHED_HEADER_TRACES: usize = 16_000_000;
/// Number of bricks grouped per recycled `writev` batch between Rayon compute and the writer thread.
const RECYCLED_BATCH_BRICKS: usize = 64;
/// Target RAM budget for one sequential inline-slab decode buffer in the general 2-pass fallback.
const MAX_SLAB_BYTES: usize = 416 * 1024 * 1024;
/// Maximum RAM for in-flight LOD-1 row accumulator.
const MAX_INFLIGHT_LOD1_BYTES: usize = 192 * 1024 * 1024;
/// Maximum RAM for in-flight LOD-2 row accumulator.
const MAX_INFLIGHT_LOD2_BYTES: usize = 64 * 1024 * 1024;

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

/// Physical 3D survey origin, bin spacing, and azimuth inferred from SEG-Y trace headers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferredSurveyGeometry {
    /// Real-world `(easting, northing)` at `(il_idx = 0, xl_idx = 0)` in meters.
    pub origin_xy: [f64; 2],
    /// Distance between adjacent crosslines (along the inline direction) in meters.
    pub inline_bin_size: f32,
    /// Distance between adjacent inlines (along the crossline direction) in meters.
    pub crossline_bin_size: f32,
    /// Inline axis azimuth in degrees (`atan2(b_xl, a_xl)`).
    pub azimuth_deg: f32,
}

impl Default for InferredSurveyGeometry {
    fn default() -> Self {
        Self {
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }
}

/// Extract scaled `(x, y)` coordinates from a 240-byte SEG-Y trace header.
///
/// Honors SEG-Y Rev 1 coordinate scalar (`bytes 70..72`, i16: negative `s` divides by `-s`,
/// positive `s` multiplies by `s`, `0` uses `1.0`). Reads CDP-X/Y (`bytes 180..184`, `184..188`,
/// or `mapping.x_byte`/`mapping.y_byte` when non-default) with fallback to Source-X/Y
/// (`bytes 72..76`, `76..80`) when CDP coordinates are zero.
fn read_trace_header_xy(hdr: &[u8], mapping: SegyHeaderMapping) -> Option<(f64, f64)> {
    if hdr.len() < 240 {
        return None;
    }
    // Trace header bytes 89-90 (0-based 88..90): Coordinate Units.
    // 0 = unspecified, 1 = length (meters/feet), 2/3/4 = arc-seconds / decimal degrees / DMS.
    let coord_units = read_be_i16(hdr, 88);
    if matches!(coord_units, 2 | 3 | 4) {
        return None;
    }

    let scalar_raw = read_be_i16(hdr, 70);
    let scale = if scalar_raw < 0 {
        1.0 / (-(scalar_raw as f64))
    } else if scalar_raw > 0 {
        scalar_raw as f64
    } else {
        1.0
    };

    let read_pair_at = |x_byte_1based: usize, y_byte_1based: usize| -> Option<(i32, i32)> {
        let xo = x_byte_1based.checked_sub(1)?;
        let yo = y_byte_1based.checked_sub(1)?;
        if xo + 4 <= 240 && yo + 4 <= 240 {
            Some((read_be_i32(hdr, xo), read_be_i32(hdr, yo)))
        } else {
            None
        }
    };

    let (raw_x, raw_y) = if mapping.x_byte == 181 && mapping.y_byte == 185 {
        let cdp_x = read_be_i32(hdr, 180);
        let cdp_y = read_be_i32(hdr, 184);
        if cdp_x != 0 || cdp_y != 0 {
            (cdp_x, cdp_y)
        } else {
            (read_be_i32(hdr, 72), read_be_i32(hdr, 76))
        }
    } else if let Some((mx, my)) = read_pair_at(mapping.x_byte, mapping.y_byte)
        && (mx != 0 || my != 0)
    {
        (mx, my)
    } else {
        let cdp_x = read_be_i32(hdr, 180);
        let cdp_y = read_be_i32(hdr, 184);
        if cdp_x != 0 || cdp_y != 0 {
            (cdp_x, cdp_y)
        } else {
            (read_be_i32(hdr, 72), read_be_i32(hdr, 76))
        }
    };

    let x = (raw_x as f64) * scale;
    let y = (raw_y as f64) * scale;
    if x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

/// Infer physical survey origin, bin spacing, and inline azimuth from sampled SEG-Y trace headers
/// using centered 2D affine least-squares:
/// `X(il_idx, xl_idx) = ox + a_il * il_idx + a_xl * xl_idx`
/// `Y(il_idx, xl_idx) = oy + b_il * il_idx + b_xl * xl_idx`
///
/// Matches `SurvInfo::grid_to_world` conventions:
/// - `crossline_bin_size = hypot(a_il, b_il)` (distance between adjacent inlines)
/// - `inline_bin_size = hypot(a_xl, b_xl)` (distance between adjacent crosslines)
/// - `azimuth_deg = atan2(b_xl, a_xl).to_degrees()`
/// - `origin_xy = [ox, oy]`
///
/// Gracefully falls back to `[0.0, 0.0], 25.0 m, 25.0 m, 0.0°` whenever coordinates are missing,
/// degenerate, collinear (angle outside `60°..=120°`), out of `[0.5, 5000.0] m`, or exceed the
/// RMS residual guard.
pub fn infer_survey_geometry_from_trace_headers(
    headers: &[&[u8]],
    il_range: RangeStep,
    xl_range: RangeStep,
    mapping: SegyHeaderMapping,
) -> InferredSurveyGeometry {
    if il_range.len() < 2 || xl_range.len() < 2 || headers.len() < 3 {
        return InferredSurveyGeometry::default();
    }

    let mut samples: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(headers.len());
    for (i, hdr) in headers.iter().enumerate() {
        if hdr.len() < 240 {
            continue;
        }
        let (il, xl) = read_header_il_xl(hdr, i, mapping);
        let (Some(il_idx), Some(xl_idx)) = (il_range.index_of(il), xl_range.index_of(xl)) else {
            continue;
        };
        let Some((x, y)) = read_trace_header_xy(hdr, mapping) else {
            continue;
        };
        samples.push((il_idx as f64, xl_idx as f64, x, y));
    }

    // Filter out unpopulated `(0, 0)` dead trace headers on UTM surveys without discarding a
    // legitimate `[0.0, 0.0]` origin on local synthetic grids.
    let mut nonzero_cnt = 0usize;
    let mut min_nonzero_norm = f64::INFINITY;
    for &(_, _, x, y) in &samples {
        if x != 0.0 || y != 0.0 {
            nonzero_cnt += 1;
            let n = x.hypot(y);
            if n < min_nonzero_norm {
                min_nonzero_norm = n;
            }
        }
    }
    if nonzero_cnt >= 3 && nonzero_cnt < samples.len() && min_nonzero_norm > 10_000.0 {
        samples.retain(|&(_, _, x, y)| x != 0.0 || y != 0.0);
    }

    if samples.len() < 3 {
        return InferredSurveyGeometry::default();
    }

    let inv_n = 1.0 / (samples.len() as f64);
    let (mut u_bar, mut v_bar, mut x_bar, mut y_bar) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(u, v, x, y) in &samples {
        u_bar += u;
        v_bar += v;
        x_bar += x;
        y_bar += y;
    }
    u_bar *= inv_n;
    v_bar *= inv_n;
    x_bar *= inv_n;
    y_bar *= inv_n;

    let (mut s_uu, mut s_uv, mut s_vv) = (0.0f64, 0.0f64, 0.0f64);
    let (mut s_ux, mut s_vx, mut s_uy, mut s_vy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &(u, v, x, y) in &samples {
        let du = u - u_bar;
        let dv = v - v_bar;
        let dx = x - x_bar;
        let dy = y - y_bar;
        s_uu += du * du;
        s_uv += du * dv;
        s_vv += dv * dv;
        s_ux += du * dx;
        s_vx += dv * dx;
        s_uy += du * dy;
        s_vy += dv * dy;
    }

    let det = s_uu * s_vv - s_uv * s_uv;
    if !det.is_finite() || det <= 1e-12 * (s_uu * s_vv).max(1.0) {
        return InferredSurveyGeometry::default();
    }

    let a_il = (s_vv * s_ux - s_uv * s_vx) / det;
    let a_xl = (-s_uv * s_ux + s_uu * s_vx) / det;
    let b_il = (s_vv * s_uy - s_uv * s_vy) / det;
    let b_xl = (-s_uv * s_uy + s_uu * s_vy) / det;

    let ox = x_bar - a_il * u_bar - a_xl * v_bar;
    let oy = y_bar - b_il * u_bar - b_xl * v_bar;
    if !ox.is_finite() || !oy.is_finite() {
        return InferredSurveyGeometry::default();
    }

    let bin_il = a_il.hypot(b_il); // crossline_bin_size (between adjacent inlines)
    let bin_xl = a_xl.hypot(b_xl); // inline_bin_size (between adjacent crosslines)
    if !bin_il.is_finite()
        || !bin_xl.is_finite()
        || !(0.5..=5000.0).contains(&bin_il)
        || !(0.5..=5000.0).contains(&bin_xl)
    {
        return InferredSurveyGeometry::default();
    }

    let cos_theta = ((a_il * a_xl + b_il * b_xl) / (bin_il * bin_xl)).clamp(-1.0, 1.0);
    let angle_deg = cos_theta.acos().to_degrees();
    if !(60.0..=120.0).contains(&angle_deg) {
        return InferredSurveyGeometry::default();
    }

    let mut rss = 0.0f64;
    for &(u, v, x, y) in &samples {
        let ex = (ox + a_il * u + a_xl * v) - x;
        let ey = (oy + b_il * u + b_xl * v) - y;
        rss += ex * ex + ey * ey;
    }
    let rms = (rss * inv_n).sqrt();
    let max_rms = 5.0f64.max(0.25 * bin_il.max(bin_xl));
    if !rms.is_finite() || rms >= max_rms {
        return InferredSurveyGeometry::default();
    }

    let mut az_deg = b_xl.atan2(a_xl).to_degrees();
    if !az_deg.is_finite() || az_deg.abs() < 1e-6 {
        az_deg = 0.0;
    }

    InferredSurveyGeometry {
        origin_xy: [ox, oy],
        inline_bin_size: bin_xl as f32,
        crossline_bin_size: bin_il as f32,
        azimuth_deg: az_deg as f32,
    }
}

/// Deterministic set of up to ~64 trace indices spanning corners and interior of a SEG-Y payload.
fn geometry_sample_indices(trace_count: usize, hint_n_xl: usize) -> Vec<usize> {
    if trace_count == 0 {
        return Vec::new();
    }
    if trace_count <= 64 {
        return (0..trace_count).collect();
    }
    let mut idxs = BTreeSet::new();
    let last = trace_count - 1;
    idxs.insert(0);
    idxs.insert(1);
    idxs.insert(last.saturating_sub(1));
    idxs.insert(last);
    if hint_n_xl >= 2 && hint_n_xl < trace_count {
        idxs.insert(hint_n_xl - 1);
        idxs.insert(hint_n_xl);
        idxs.insert(trace_count.saturating_sub(hint_n_xl));
    }
    let target_grid = 56usize;
    for s in 0..target_grid {
        let base = (s * last) / (target_grid - 1);
        let jitter = (s * 7) % 11;
        idxs.insert(base.saturating_add(jitter).min(last));
    }
    idxs.into_iter().collect()
}

fn infer_geometry_from_regular_file(
    file: &File,
    header_bytes: u64,
    trace_stride: usize,
    il_range: RangeStep,
    xl_range: RangeStep,
    mapping: SegyHeaderMapping,
) -> InferredSurveyGeometry {
    let n_il = il_range.len();
    let n_xl = xl_range.len();
    if n_il < 2 || n_xl < 2 {
        return InferredSurveyGeometry::default();
    }
    let steps_il = n_il.min(8);
    let steps_xl = n_xl.min(8);
    let mut raw_headers: Vec<[u8; 240]> = Vec::with_capacity(steps_il * steps_xl);
    for si in 0..steps_il {
        let il_i = (si * (n_il - 1)) / (steps_il - 1);
        for sx in 0..steps_xl {
            let xl_i = (sx * (n_xl - 1)) / (steps_xl - 1);
            let idx = il_i * n_xl + xl_i;
            let Some(off) =
                header_bytes.checked_add((idx as u64).saturating_mul(trace_stride as u64))
            else {
                continue;
            };
            let mut hdr = [0u8; 240];
            if read_exact_at_file(file, off, &mut hdr).is_ok() {
                raw_headers.push(hdr);
            }
        }
    }
    let slices: Vec<&[u8]> = raw_headers.iter().map(|h| h.as_slice()).collect();
    infer_survey_geometry_from_trace_headers(&slices, il_range, xl_range, mapping)
}

fn infer_geometry_from_mmap(
    mmap: &[u8],
    header_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
    il_range: RangeStep,
    xl_range: RangeStep,
    mapping: SegyHeaderMapping,
) -> InferredSurveyGeometry {
    if il_range.len() < 2 || xl_range.len() < 2 || trace_count < 3 {
        return InferredSurveyGeometry::default();
    }
    let idxs = geometry_sample_indices(trace_count, xl_range.len());
    let mut slices: Vec<&[u8]> = Vec::with_capacity(idxs.len());
    for idx in idxs {
        let off = header_bytes.saturating_add(idx.saturating_mul(trace_stride));
        if off + 240 <= mmap.len() {
            slices.push(&mmap[off..off + 240]);
        }
    }
    infer_survey_geometry_from_trace_headers(&slices, il_range, xl_range, mapping)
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

fn finalize_unique_ranges(
    il_set: HashSet<i32>,
    xl_set: HashSet<i32>,
) -> (RangeStep, RangeStep, usize, usize) {
    let mut il_vals: Vec<i32> = il_set.into_iter().collect();
    let mut xl_vals: Vec<i32> = xl_set.into_iter().collect();
    il_vals.sort_unstable();
    xl_vals.sort_unstable();
    let il_step = infer_step(&il_vals);
    let xl_step = infer_step(&xl_vals);
    let il_range = RangeStep::new(*il_vals.first().unwrap(), *il_vals.last().unwrap(), il_step);
    let xl_range = RangeStep::new(*xl_vals.first().unwrap(), *xl_vals.last().unwrap(), xl_step);
    (il_range, xl_range, il_vals.len(), xl_vals.len())
}

/// Quick O(1) probe over up to 256 evenly spaced traces to check whether `mapping` varies
/// before scanning all headers.
fn probe_mapping_varies(
    mmap: &[u8],
    header_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
    mapping: SegyHeaderMapping,
) -> bool {
    if trace_count <= 1 {
        return false;
    }
    let samples = trace_count.min(256);
    let first_off = header_bytes;
    let (il0, xl0) = read_header_il_xl(&mmap[first_off..first_off + 240], 0, mapping);
    for s in 1..samples {
        let idx = (s * (trace_count - 1)) / (samples - 1);
        let off = header_bytes + idx * trace_stride;
        let (il, xl) = read_header_il_xl(&mmap[off..off + 240], idx, mapping);
        if il != il0 || xl != xl0 {
            return true;
        }
    }
    false
}

/// Parallel single-pass header scan over `mmap`, optionally filling a compact `(il, xl)` cache so
/// bucket construction never re-touches the multi-GB SEG-Y file.
#[allow(clippy::too_many_arguments)]
fn scan_mmap_ranges_parallel(
    mmap: &[u8],
    header_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
    mapping: SegyHeaderMapping,
    cache_out: Option<&mut [(i32, i32)]>,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
    pct_start: u32,
    pct_end: u32,
) -> Result<(RangeStep, RangeStep, usize, usize), SegyError> {
    const CHUNK_TRACES: usize = 16_384;
    let pct_span = pct_end.saturating_sub(pct_start);
    let done_traces = AtomicUsize::new(0);

    let chunk_sets: Result<Vec<(HashSet<i32>, HashSet<i32>)>, SegyError> = if let Some(cache) =
        cache_out
    {
        cache
            .par_chunks_mut(CHUNK_TRACES)
            .enumerate()
            .map(|(chunk_idx, dst)| {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(SegyError::Cancelled);
                }
                let start = chunk_idx * CHUNK_TRACES;
                let mut il_set = HashSet::with_capacity(64);
                let mut xl_set = HashSet::with_capacity(1024);
                let mut last_il = i32::MIN;
                let mut has_il = false;
                let mut last_xl = i32::MIN;
                let mut has_xl = false;
                for (local, slot) in dst.iter_mut().enumerate() {
                    let idx = start + local;
                    let off = header_bytes + idx * trace_stride;
                    let hdr = &mmap[off..off + 240];
                    let (il, xl) = read_header_il_xl(hdr, idx, mapping);
                    *slot = (il, xl);
                    if !has_il || il != last_il {
                        il_set.insert(il);
                        last_il = il;
                        has_il = true;
                    }
                    if !has_xl || xl != last_xl {
                        xl_set.insert(xl);
                        last_xl = xl;
                        has_xl = true;
                    }
                }
                if let Some(p) = progress_pct
                    && trace_count > 0
                    && pct_span > 0
                {
                    let done = done_traces.fetch_add(dst.len(), Ordering::Relaxed) + dst.len();
                    let frac = (done as u64 * pct_span as u64) / trace_count as u64;
                    p.store((pct_start + frac as u32).min(pct_end), Ordering::Relaxed);
                }
                Ok((il_set, xl_set))
            })
            .collect()
    } else {
        let n_chunks = trace_count.div_ceil(CHUNK_TRACES);
        (0..n_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(SegyError::Cancelled);
                }
                let start = chunk_idx * CHUNK_TRACES;
                let end = (start + CHUNK_TRACES).min(trace_count);
                let mut il_set = HashSet::with_capacity(64);
                let mut xl_set = HashSet::with_capacity(1024);
                let mut last_il = i32::MIN;
                let mut has_il = false;
                let mut last_xl = i32::MIN;
                let mut has_xl = false;
                for idx in start..end {
                    let off = header_bytes + idx * trace_stride;
                    let hdr = &mmap[off..off + 240];
                    let (il, xl) = read_header_il_xl(hdr, idx, mapping);
                    if !has_il || il != last_il {
                        il_set.insert(il);
                        last_il = il;
                        has_il = true;
                    }
                    if !has_xl || xl != last_xl {
                        xl_set.insert(xl);
                        last_xl = xl;
                        has_xl = true;
                    }
                }
                if let Some(p) = progress_pct
                    && trace_count > 0
                    && pct_span > 0
                {
                    let done = done_traces.fetch_add(end - start, Ordering::Relaxed) + (end - start);
                    let frac = (done as u64 * pct_span as u64) / trace_count as u64;
                    p.store((pct_start + frac as u32).min(pct_end), Ordering::Relaxed);
                }
                Ok((il_set, xl_set))
            })
            .collect()
    };

    let chunk_sets = chunk_sets?;
    let mut merged_il = HashSet::new();
    let mut merged_xl = HashSet::new();
    for (ils, xls) in chunk_sets {
        merged_il.extend(ils);
        merged_xl.extend(xls);
    }
    Ok(finalize_unique_ranges(merged_il, merged_xl))
}

/// Combined single-pass parallel scan used when the configured mapping looks constant on the quick
/// probe: verifies `primary` while simultaneously scanning and caching `legacy` in the exact same
/// memory pass over the 240-byte trace headers.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn scan_primary_and_legacy_parallel(
    mmap: &[u8],
    header_bytes: usize,
    trace_stride: usize,
    trace_count: usize,
    primary: SegyHeaderMapping,
    legacy: SegyHeaderMapping,
    legacy_cache_out: Option<&mut [(i32, i32)]>,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
    pct_start: u32,
    pct_end: u32,
) -> Result<(bool, (RangeStep, RangeStep, usize, usize)), SegyError> {
    const CHUNK_TRACES: usize = 16_384;
    let pct_span = pct_end.saturating_sub(pct_start);
    let done_traces = AtomicUsize::new(0);
    let (p_il0, p_xl0) = read_header_il_xl(&mmap[header_bytes..header_bytes + 240], 0, primary);
    let primary_varied = AtomicBool::new(false);

    let chunk_sets: Result<Vec<(HashSet<i32>, HashSet<i32>)>, SegyError> =
        if let Some(cache) = legacy_cache_out {
            cache
                .par_chunks_mut(CHUNK_TRACES)
                .enumerate()
                .map(|(chunk_idx, dst)| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(SegyError::Cancelled);
                    }
                    let start = chunk_idx * CHUNK_TRACES;
                    let mut il_set = HashSet::with_capacity(64);
                    let mut xl_set = HashSet::with_capacity(1024);
                    let mut last_il = i32::MIN;
                    let mut has_il = false;
                    let mut last_xl = i32::MIN;
                    let mut has_xl = false;
                    let mut local_varied = false;
                    for (local, slot) in dst.iter_mut().enumerate() {
                        let idx = start + local;
                        let off = header_bytes + idx * trace_stride;
                        let hdr = &mmap[off..off + 240];
                        if !local_varied {
                            let (pil, pxl) = read_header_il_xl(hdr, idx, primary);
                            if pil != p_il0 || pxl != p_xl0 {
                                local_varied = true;
                                primary_varied.store(true, Ordering::Relaxed);
                            }
                        }
                        let (il, xl) = read_header_il_xl(hdr, idx, legacy);
                        *slot = (il, xl);
                        if !has_il || il != last_il {
                            il_set.insert(il);
                            last_il = il;
                            has_il = true;
                        }
                        if !has_xl || xl != last_xl {
                            xl_set.insert(xl);
                            last_xl = xl;
                            has_xl = true;
                        }
                    }
                    if let Some(p) = progress_pct
                        && trace_count > 0
                        && pct_span > 0
                    {
                        let done = done_traces.fetch_add(dst.len(), Ordering::Relaxed) + dst.len();
                        let frac = (done as u64 * pct_span as u64) / trace_count as u64;
                        p.store((pct_start + frac as u32).min(pct_end), Ordering::Relaxed);
                    }
                    Ok((il_set, xl_set))
                })
                .collect()
        } else {
            let n_chunks = trace_count.div_ceil(CHUNK_TRACES);
            (0..n_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(SegyError::Cancelled);
                    }
                    let start = chunk_idx * CHUNK_TRACES;
                    let end = (start + CHUNK_TRACES).min(trace_count);
                    let mut il_set = HashSet::with_capacity(64);
                    let mut xl_set = HashSet::with_capacity(1024);
                    let mut last_il = i32::MIN;
                    let mut has_il = false;
                    let mut last_xl = i32::MIN;
                    let mut has_xl = false;
                    let mut local_varied = false;
                    for idx in start..end {
                        let off = header_bytes + idx * trace_stride;
                        let hdr = &mmap[off..off + 240];
                        if !local_varied {
                            let (pil, pxl) = read_header_il_xl(hdr, idx, primary);
                            if pil != p_il0 || pxl != p_xl0 {
                                local_varied = true;
                                primary_varied.store(true, Ordering::Relaxed);
                            }
                        }
                        let (il, xl) = read_header_il_xl(hdr, idx, legacy);
                        if !has_il || il != last_il {
                            il_set.insert(il);
                            last_il = il;
                            has_il = true;
                        }
                        if !has_xl || xl != last_xl {
                            xl_set.insert(xl);
                            last_xl = xl;
                            has_xl = true;
                        }
                    }
                    if let Some(p) = progress_pct
                        && trace_count > 0
                        && pct_span > 0
                    {
                        let done =
                            done_traces.fetch_add(end - start, Ordering::Relaxed) + (end - start);
                        let frac = (done as u64 * pct_span as u64) / trace_count as u64;
                        p.store((pct_start + frac as u32).min(pct_end), Ordering::Relaxed);
                    }
                    Ok((il_set, xl_set))
                })
                .collect()
        };

    let chunk_sets = chunk_sets?;
    let mut merged_il = HashSet::new();
    let mut merged_xl = HashSet::new();
    for (ils, xls) in chunk_sets {
        merged_il.extend(ils);
        merged_xl.extend(xls);
    }
    Ok((
        primary_varied.load(Ordering::Relaxed),
        finalize_unique_ranges(merged_il, merged_xl),
    ))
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

struct SpeculativeRegular3d {
    il_range: RangeStep,
    xl_range: RangeStep,
    effective_mapping: SegyHeaderMapping,
    /// When `effective_mapping` is a legacy candidate, every trace's primary mapping must also
    /// remain constant at `(p_il0, p_xl0)` to preserve exact 2-pass fallback semantics.
    verify_primary_const: Option<(SegyHeaderMapping, i32, i32)>,
}

/// O(1) probe (~20 `pread`s, < 0.05 ms) to detect a regular, full-grid ascending inline-major
/// 3D SEG-Y file so Pass 1 header scanning and `mmap` can be skipped altogether (with 100%
/// per-trace header verification on the fly during the single streaming pass).
fn detect_regular_inline_major_speculative(
    file: &File,
    header_bytes: u64,
    trace_stride: usize,
    trace_count: usize,
    mapping: SegyHeaderMapping,
) -> Option<SpeculativeRegular3d> {
    if trace_count < 4 {
        return None;
    }
    let read_pair = |idx: usize, m: SegyHeaderMapping| -> Option<(i32, i32)> {
        let mut hdr = [0u8; 240];
        let off = header_bytes.checked_add((idx as u64).checked_mul(trace_stride as u64)?)?;
        read_exact_at_file(file, off, &mut hdr).ok()?;
        Some(read_header_il_xl(&hdr, idx, m))
    };

    let check_candidate = |cand: SegyHeaderMapping| -> Option<(RangeStep, RangeStep)> {
        let (il0, xl0) = read_pair(0, cand)?;
        let (il1, xl1) = read_pair(1, cand)?;
        let (il_last, xl_last) = read_pair(trace_count - 1, cand)?;

        if il1 != il0 || xl1 <= xl0 || xl_last <= xl0 {
            return None;
        }
        let xl_step = xl1.checked_sub(xl0)?;
        let xl_span = xl_last.checked_sub(xl0)?;
        if xl_step <= 0 || xl_span % xl_step != 0 {
            return None;
        }
        let n_xl = usize::try_from(xl_span / xl_step + 1).ok()?;
        if n_xl < 2 || !trace_count.is_multiple_of(n_xl) {
            return None;
        }
        let n_il = trace_count / n_xl;
        if n_il < 2 {
            return None;
        }

        // Verify end of inline 0 and start of inline 1.
        let (end0_il, end0_xl) = read_pair(n_xl - 1, cand)?;
        if end0_il != il0 || end0_xl != xl_last {
            return None;
        }
        let (r1_il, r1_xl) = read_pair(n_xl, cand)?;
        if r1_xl != xl0 || r1_il <= il0 {
            return None;
        }
        let il_step = r1_il.checked_sub(il0)?;
        if il_step <= 0 {
            return None;
        }
        let expected_il_last = il0.checked_add(i32::try_from(n_il - 1).ok()?.checked_mul(il_step)?)?;
        if il_last != expected_il_last {
            return None;
        }

        // Spot-check 16 evenly spaced interior traces before committing to the single-pass path.
        for s in 1..=16usize {
            let idx = (s * (trace_count - 1)) / 17;
            let (il, xl) = read_pair(idx, cand)?;
            let exp_il = il0 + ((idx / n_xl) as i32) * il_step;
            let exp_xl = xl0 + ((idx % n_xl) as i32) * xl_step;
            if il != exp_il || xl != exp_xl {
                return None;
            }
        }
        Some((
            RangeStep::new(il0, il_last, il_step),
            RangeStep::new(xl0, xl_last, xl_step),
        ))
    };

    if let Some((il_range, xl_range)) = check_candidate(mapping) {
        return Some(SpeculativeRegular3d {
            il_range,
            xl_range,
            effective_mapping: mapping,
            verify_primary_const: None,
        });
    }

    // If primary mapping appears constant across probed traces, try legacy 3D candidates.
    let (p_il0, p_xl0) = read_pair(0, mapping)?;
    for s in 1..=16usize {
        let idx = (s * (trace_count - 1)) / 16;
        let (pil, pxl) = read_pair(idx, mapping)?;
        if pil != p_il0 || pxl != p_xl0 {
            return None;
        }
    }
    for &cand in LEGACY_3D_CANDIDATES {
        if let Some((il_range, xl_range)) = check_candidate(cand) {
            return Some(SpeculativeRegular3d {
                il_range,
                xl_range,
                effective_mapping: cand,
                verify_primary_const: Some((mapping, p_il0, p_xl0)),
            });
        }
    }
    None
}

/// Zero-copy single-pass overlapped streaming import for regular ascending inline-major 3D SEG-Y:
///
/// - **Zero Pass 1 scan & zero intermediate read/decode buffers:** reads directly from `Mmap`
///   (`Advice::Sequential` + lookahead `Advice::WillNeed` per 64-inline band) across all Rayon
///   cores with 100% on-the-fly trace header verification (aborting cleanly to 2-pass on any
///   deviation).
/// - **Fused L2-hot compute:** decodes each brick directly into thread-local `b^3` scratch,
///   accumulates stats, computes L2 octant LOD-1/LOD-2 downsamples, runs AVX2 byte-shuffle + LZ4
///   directly into recycled `ReusableBrickBuf` slots.
/// - **Overlapped zero-alloc `writev` writer thread:** streams batches sequentially via
///   `write_vectored` and recycles payload buffers back to Rayon (zero `to_vec()`, zero `BufWriter`
///   double-copy, zero cross-thread `munmap` TLB shootdowns).
#[allow(clippy::too_many_arguments)]
fn try_import_regular_single_pass(
    file: &File,
    prologue: &SegyPrologue,
    out_sbrk_path: &Path,
    name: &str,
    first_delay_ms: f32,
    spec: &SpeculativeRegular3d,
    brick_dim: usize,
    cancel: Option<&AtomicBool>,
    progress_pct: Option<&AtomicU32>,
    profile: bool,
    t_total: Instant,
) -> Result<Option<SegyBrickedImportResult>, SegyError> {
    let dt_ms = if prologue.binary_header.sample_interval_us > 0 {
        prologue.binary_header.sample_interval_us as f32 / 1000.0
    } else {
        4.0
    };
    let geom = infer_geometry_from_regular_file(
        file,
        prologue.header_bytes,
        prologue.trace_stride,
        spec.il_range,
        spec.xl_range,
        spec.effective_mapping,
    );
    let survey = SurvInfo {
        name: name.to_string(),
        inline: spec.il_range,
        crossline: spec.xl_range,
        z: ZRange::new(first_delay_ms, dt_ms, prologue.n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: geom.origin_xy,
        inline_bin_size: geom.inline_bin_size,
        crossline_bin_size: geom.crossline_bin_size,
        azimuth_deg: geom.azimuth_deg,
    };

    let n_il = survey.n_il();
    let n_xl = survey.n_xl();
    let n_z = survey.n_z();
    let grid_traces = (n_il as u64).checked_mul(n_xl as u64);
    let total_samples = grid_traces.and_then(|t| t.checked_mul(n_z as u64));
    if total_samples.is_none_or(|n| n > MAX_BRICKED_IMPORT_SAMPLES) {
        return Ok(None);
    }

    let b = brick_dim.clamp(16, 128);
    let bricks_il = n_il.div_ceil(b);
    let bricks_xl = n_xl.div_ceil(b);
    let bricks_z = n_z.div_ceil(b);
    let Some(n_cols) = bricks_il.checked_mul(bricks_xl) else {
        return Ok(None);
    };
    if n_cols > MAX_BRICK_COLUMNS {
        return Ok(None);
    }

    let Ok(header_bytes) = usize::try_from(prologue.header_bytes) else {
        return Ok(None);
    };
    let trace_stride = prologue.trace_stride;
    let inline_bytes = n_xl.saturating_mul(trace_stride);
    let required_bytes = header_bytes
        .checked_add(prologue.trace_count.saturating_mul(trace_stride))
        .unwrap_or(usize::MAX);

    // SAFETY: Read-only mapping of an immutable SEG-Y file during import.
    let mmap = unsafe { Mmap::map(file)? };
    if mmap.len() < required_bytes {
        return Err(SegyError::InvalidHeader(
            "SEG-Y file truncated relative to expected trace payload".into(),
        ));
    }
    #[cfg(unix)]
    {
        let _ = mmap.advise(memmap2::Advice::Sequential);
    }

    let mut writer = BrickedVolumeWriter::create(out_sbrk_path, survey, b)?;
    let sample_stride = writer.sample_stride();
    let sample_format = prologue.binary_header.sample_format;
    let bps = bytes_per_sample_for_format(sample_format)?;
    let hb = b / 2;
    let oct_elems = hb * hb * hb;

    let l1_dims = if b.is_multiple_of(2) {
        writer.expected_lod_dims(1).and_then(|dims| {
            let oct_row_bytes = bricks_xl
                .saturating_mul(bricks_z)
                .saturating_mul(oct_elems)
                .saturating_mul(4)
                .saturating_mul(2);
            if oct_row_bytes <= MAX_INFLIGHT_LOD1_BYTES {
                let _ = writer.enable_inflight_lod(1);
                Some(dims)
            } else {
                None
            }
        })
    } else {
        None
    };
    let l1_bricks_il = l1_dims.map(|(il, _, _)| il.div_ceil(b)).unwrap_or(0);
    let l1_bricks_xl = l1_dims.map(|(_, xl, _)| xl.div_ceil(b)).unwrap_or(0);
    let l1_bricks_z = l1_dims.map(|(_, _, z)| z.div_ceil(b)).unwrap_or(0);

    let l2_dims = if l1_dims.is_some() {
        writer.expected_lod_dims(2).and_then(|dims| {
            let oct_row_bytes = l1_bricks_xl
                .saturating_mul(l1_bricks_z)
                .saturating_mul(oct_elems)
                .saturating_mul(4)
                .saturating_mul(2);
            if oct_row_bytes <= MAX_INFLIGHT_LOD2_BYTES {
                let _ = writer.enable_inflight_lod(2);
                Some(dims)
            } else {
                None
            }
        })
    } else {
        None
    };

    let pass_pct_end: u32 = if l1_dims.is_some()
        && (l2_dims.is_some() || writer.expected_lod_dims(2).is_none())
    {
        98
    } else if l1_dims.is_some() {
        95
    } else {
        85
    };

    struct RecycledWriteBatch {
        lod: usize,
        coords: Vec<(usize, usize, usize)>,
        bufs: Vec<ReusableBrickBuf>,
        stats: Option<Vec<BrickStats>>,
    }

    let mismatch_flag = AtomicBool::new(false);
    let pf_abort = AtomicBool::new(false);
    let mut prof_verify_ms = 0.0f64;
    let mut prof_lod0_ms = 0.0f64;
    let mut prof_lod12_ms = 0.0f64;
    let mut prof_write_wait_ms = 0.0f64;
    let mut prof_writer_busy_ms = 0.0f64;
    let mut prof_drain_ms = 0.0f64;

    let mmap_ref: &Mmap = &mmap;
    let mmap_slice: &[u8] = &mmap;
    let writer_ref = &mut writer;

    let pipe_res: Result<(), SegyError> = std::thread::scope(|scope| {
        // 4 recycled 64-brick writev arenas (~170 MiB max) -> zero malloc/free/BufWriter overhead
        // while keeping sequential disk writes continuously overlapped with 24-core Rayon compute.
        let (wb_free_tx, wb_free_rx) = mpsc::sync_channel::<RecycledWriteBatch>(4);
        let (wb_filled_tx, wb_filled_rx) = mpsc::sync_channel::<RecycledWriteBatch>(4);
        for _ in 0..4 {
            let _ = wb_free_tx.send(RecycledWriteBatch {
                lod: 0,
                coords: Vec::with_capacity(RECYCLED_BATCH_BRICKS),
                bufs: Vec::new(),
                stats: None,
            });
        }

        // Dedicated zero-alloc, zero-copy `write_vectored` writer thread.
        let writer_handle = scope.spawn(move || -> Result<f64, BrickedError> {
            let mut busy_ms = 0.0f64;
            while let Ok(mut batch) = wb_filled_rx.recv() {
                let tw = Instant::now();
                let n = batch.coords.len();
                let res = writer_ref.append_reusable_batch(
                    batch.lod,
                    &batch.coords,
                    &batch.bufs[..n],
                    batch.stats.take(),
                );
                busy_ms += tw.elapsed().as_secs_f64() * 1000.0;
                batch.coords.clear();
                let _ = wb_free_tx.send(batch);
                res?;
            }
            Ok(busy_ms)
        });

        // Dedicated 4-way async page-aligned `MADV_POPULATE_READ` populator (Linux 5.14+):
        // populates 4 disjoint quarters of band `bi + 1` in parallel (~50 ms/band) while Rayon
        // computes `lod0+lod12` on band `bi` (~80 ms/band) and the writer streams `writev`
        // (~105 ms/band) — overlapping all 3 hardware stages cleanly.
        let pf_abort_ref = &pf_abort;
        #[cfg(unix)]
        let (pf_ready_tx, pf_ready_rx) = mpsc::sync_channel::<(usize, bool)>(2);
        #[cfg(unix)]
        let pf_handle = scope.spawn(move || {
            for bi in 0..bricks_il {
                if pf_abort_ref.load(Ordering::Relaxed)
                    || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                {
                    break;
                }
                let il0 = bi * b;
                let ni = (il0 + b).min(n_il) - il0;
                let off = header_bytes + il0 * inline_bytes;
                let len = ni * inline_bytes;
                let aligned_off = off & !4095usize;
                let aligned_end = ((off + len).div_ceil(4096) * 4096).min(mmap_ref.len());
                let aligned_len = aligned_end.saturating_sub(aligned_off);
                #[cfg(target_os = "linux")]
                let populated = if aligned_len > 0 {
                    let total_pages = aligned_len / 4096;
                    let n_parts = 4usize.min(total_pages.max(1));
                    let pages_per = total_pages.div_ceil(n_parts);
                    let all_ok = AtomicBool::new(true);
                    let all_ok_ref = &all_ok;
                    std::thread::scope(|pf_s| {
                        for part in 1..n_parts {
                            let p0 = part * pages_per;
                            let p1 = ((part + 1) * pages_per).min(total_pages);
                            if p0 < p1 {
                                let q_off = aligned_off + p0 * 4096;
                                let q_len = ((p1 - p0) * 4096)
                                    .min(mmap_ref.len().saturating_sub(q_off));
                                pf_s.spawn(move || {
                                    if q_len > 0
                                        && mmap_ref
                                            .advise_range(
                                                memmap2::Advice::PopulateRead,
                                                q_off,
                                                q_len,
                                            )
                                            .is_err()
                                    {
                                        all_ok_ref.store(false, Ordering::Relaxed);
                                    }
                                });
                            }
                        }
                        let p1_0 = pages_per.min(total_pages);
                        let q_len0 = (p1_0 * 4096).min(mmap_ref.len().saturating_sub(aligned_off));
                        if q_len0 > 0
                            && mmap_ref
                                .advise_range(memmap2::Advice::PopulateRead, aligned_off, q_len0)
                                .is_err()
                        {
                            all_ok_ref.store(false, Ordering::Relaxed);
                        }
                    });
                    let ok = all_ok.load(Ordering::Relaxed);
                    if !ok {
                        let _ = mmap_ref.advise_range(
                            memmap2::Advice::WillNeed,
                            aligned_off,
                            aligned_len,
                        );
                    }
                    ok
                } else {
                    false
                };
                #[cfg(not(target_os = "linux"))]
                let populated = {
                    if aligned_len > 0 {
                        let _ = mmap_ref.advise_range(
                            memmap2::Advice::WillNeed,
                            aligned_off,
                            aligned_len,
                        );
                    }
                    false
                };
                if pf_ready_tx.send((bi, populated)).is_err() {
                    break;
                }
            }
        });
        #[cfg(not(unix))]
        let _ = (mmap_ref, pf_abort_ref);

        let compute_res: Result<(), SegyError> = (|| {
            let mut lod1_oct_rows: [Vec<f32>; 2] = if l1_dims.is_some() {
                std::array::from_fn(|_| vec![0.0f32; bricks_xl * bricks_z * oct_elems])
            } else {
                std::array::from_fn(|_| Vec::new())
            };
            let mut lod2_oct_rows: [Vec<f32>; 2] = if l2_dims.is_some() {
                std::array::from_fn(|_| vec![0.0f32; l1_bricks_xl * l1_bricks_z * oct_elems])
            } else {
                std::array::from_fn(|_| Vec::new())
            };

            let all_lod0_coords: Vec<(usize, usize)> = (0..bricks_xl)
                .flat_map(|bx| (0..bricks_z).map(move |bz| (bx, bz)))
                .collect();
            let all_l1_coords: Vec<(usize, usize)> = (0..l1_bricks_xl)
                .flat_map(|l1_bx| (0..l1_bricks_z).map(move |l1_bz| (l1_bx, l1_bz)))
                .collect();
            let (l2_bricks_xl, l2_bricks_z) = l2_dims
                .map(|(_, xl, z)| (xl.div_ceil(b), z.div_ceil(b)))
                .unwrap_or((0, 0));
            let all_l2_coords: Vec<(usize, usize)> = (0..l2_bricks_xl)
                .flat_map(|l2_bx| (0..l2_bricks_z).map(move |l2_bz| (l2_bx, l2_bz)))
                .collect();

            let stride_usize = (sample_stride as usize).max(1);
            let mut cols_done: usize = 0;

            for bi in 0..bricks_il {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(SegyError::Cancelled);
                }

                // Wait for background page-aligned `MADV_POPULATE_READ` for band `bi` (which ran
                // overlapped while Rayon computed band `bi - 1` and writer streamed `bi - 2`).
                let tv = Instant::now();
                #[cfg(unix)]
                let ptes_populated = match pf_ready_rx.recv() {
                    Ok((ready_bi, pop)) => {
                        debug_assert_eq!(ready_bi, bi);
                        pop
                    }
                    Err(_) => false,
                };
                #[cfg(not(unix))]
                let ptes_populated = false;

                let il0 = bi * b;
                let ni = (il0 + b).min(n_il) - il0;
                let band_off = header_bytes + il0 * inline_bytes;
                let band_bytes = ni * inline_bytes;
                let raw_band = &mmap_slice[band_off..band_off + band_bytes];

                let band_mismatch = AtomicBool::new(false);
                raw_band
                    .par_chunks(inline_bytes)
                    .enumerate()
                    .for_each(|(li, row)| {
                        if band_mismatch.load(Ordering::Relaxed) {
                            return;
                        }
                        let g_il = il0 + li;
                        let exp_il = spec.il_range.value_at(g_il);
                        let trc_base = g_il * n_xl;
                        let mut sink = 0u8;
                        for xl in 0..n_xl {
                            let trc_off = xl * trace_stride;
                            let hdr = &row[trc_off..trc_off + 240];
                            if let Some((prim, p_il0, p_xl0)) = spec.verify_primary_const {
                                let (pil, pxl) = read_header_il_xl(hdr, trc_base + xl, prim);
                                if pil != p_il0 || pxl != p_xl0 {
                                    band_mismatch.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                            let (il_v, xl_v) =
                                read_header_il_xl(hdr, trc_base + xl, spec.effective_mapping);
                            if il_v != exp_il || xl_v != spec.xl_range.value_at(xl) {
                                band_mismatch.store(true, Ordering::Relaxed);
                                return;
                            }
                            if !ptes_populated {
                                let mut p = trc_off + 4096;
                                let trc_end = trc_off + trace_stride;
                                while p < trc_end {
                                    sink = sink.wrapping_add(row[p]);
                                    p += 4096;
                                }
                            }
                        }
                        if !ptes_populated {
                            std::hint::black_box(sink);
                        }
                    });
                prof_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

                if band_mismatch.load(Ordering::Relaxed) {
                    mismatch_flag.store(true, Ordering::Relaxed);
                    return Ok(());
                }

                // Process LOD-0 bricks directly from `raw_band` (zero intermediate copy!) in
                // recycled 64-brick batches so the writer thread stays 100% overlapped.
                let row_slot = bi % 2;
                let mut chunk_start = 0usize;
                for coord_chunk in all_lod0_coords.chunks(RECYCLED_BATCH_BRICKS) {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(SegyError::Cancelled);
                    }
                    let k = coord_chunk.len();
                    let tw_w = Instant::now();
                    let Ok(mut batch) = wb_free_rx.recv() else {
                        return Ok(());
                    };
                    prof_write_wait_ms += tw_w.elapsed().as_secs_f64() * 1000.0;

                    if batch.bufs.len() < k {
                        batch.bufs.resize_with(k, ReusableBrickBuf::default);
                    }
                    batch.lod = 0;
                    batch.coords.clear();
                    for &(bx, bz) in coord_chunk {
                        batch.coords.push((bi, bx, bz));
                    }

                    let tc = Instant::now();
                    let stats_res: Result<Vec<BrickStats>, SegyError> = if l1_dims.is_some() {
                        let oct_slice = &mut lod1_oct_rows[row_slot]
                            [chunk_start * oct_elems..(chunk_start + k) * oct_elems];
                        batch.bufs[..k]
                            .par_iter_mut()
                            .zip(oct_slice.par_chunks_mut(oct_elems))
                            .enumerate()
                            .map(|(local, (out_buf, oct_dst))| -> Result<BrickStats, SegyError> {
                                let (bx, bz) = coord_chunk[local];
                                let xl0 = bx * b;
                                let nx = (xl0 + b).min(n_xl) - xl0;
                                let z0 = bz * b;
                                let nz = (z0 + b).min(n_z) - z0;
                                let z_byte_off = 240 + z0 * bps;
                                let z_byte_len = nz * bps;
                                let brick_id = ((bi * bricks_xl + bx) * bricks_z + bz) as u64;
                                let mut countdown =
                                    ((brick_id.wrapping_mul(131_071) % sample_stride) as usize)
                                        % stride_usize;

                                with_tls_brick_buf_dim(b, |brick_buf| {
                                    if !(ni == b && nx == b && nz == b) {
                                        brick_buf.fill(0.0);
                                    }
                                    let mut st = BrickStats::default();
                                    let mut non_zero_bits = 0u32;
                                    for li in 0..ni {
                                        let row_off = li * inline_bytes + xl0 * trace_stride;
                                        let dst_i = li * b;
                                        for lx in 0..nx {
                                            let src_off = row_off + lx * trace_stride + z_byte_off;
                                            let dst_off = (dst_i + lx) * b;
                                            let dst = &mut brick_buf[dst_off..dst_off + nz];
                                            decode_samples(
                                                &raw_band[src_off..src_off + z_byte_len],
                                                sample_format,
                                                dst,
                                            )?;
                                            accumulate_trace_stats(
                                                dst,
                                                &mut st,
                                                &mut non_zero_bits,
                                                stride_usize,
                                                &mut countdown,
                                            );
                                        }
                                    }
                                    if non_zero_bits == 0 {
                                        oct_dst.fill(0.0);
                                    } else {
                                        downsample_brick_to_octant(
                                            brick_buf, b, ni, nx, nz, oct_dst,
                                        );
                                    }
                                    compress_padded_brick_into(
                                        brick_buf,
                                        non_zero_bits != 0,
                                        out_buf,
                                    );
                                    Ok(st)
                                })
                            })
                            .collect()
                    } else {
                        batch.bufs[..k]
                            .par_iter_mut()
                            .enumerate()
                            .map(|(local, out_buf)| -> Result<BrickStats, SegyError> {
                                let (bx, bz) = coord_chunk[local];
                                let xl0 = bx * b;
                                let nx = (xl0 + b).min(n_xl) - xl0;
                                let z0 = bz * b;
                                let nz = (z0 + b).min(n_z) - z0;
                                let z_byte_off = 240 + z0 * bps;
                                let z_byte_len = nz * bps;
                                let brick_id = ((bi * bricks_xl + bx) * bricks_z + bz) as u64;
                                let mut countdown =
                                    ((brick_id.wrapping_mul(131_071) % sample_stride) as usize)
                                        % stride_usize;

                                with_tls_brick_buf_dim(b, |brick_buf| {
                                    if !(ni == b && nx == b && nz == b) {
                                        brick_buf.fill(0.0);
                                    }
                                    let mut st = BrickStats::default();
                                    let mut non_zero_bits = 0u32;
                                    for li in 0..ni {
                                        let row_off = li * inline_bytes + xl0 * trace_stride;
                                        let dst_i = li * b;
                                        for lx in 0..nx {
                                            let src_off = row_off + lx * trace_stride + z_byte_off;
                                            let dst_off = (dst_i + lx) * b;
                                            let dst = &mut brick_buf[dst_off..dst_off + nz];
                                            decode_samples(
                                                &raw_band[src_off..src_off + z_byte_len],
                                                sample_format,
                                                dst,
                                            )?;
                                            accumulate_trace_stats(
                                                dst,
                                                &mut st,
                                                &mut non_zero_bits,
                                                stride_usize,
                                                &mut countdown,
                                            );
                                        }
                                    }
                                    compress_padded_brick_into(
                                        brick_buf,
                                        non_zero_bits != 0,
                                        out_buf,
                                    );
                                    Ok(st)
                                })
                            })
                            .collect()
                    };
                    prof_lod0_ms += tc.elapsed().as_secs_f64() * 1000.0;
                    batch.stats = Some(stats_res?);
                    if wb_filled_tx.send(batch).is_err() {
                        return Ok(());
                    }
                    chunk_start += k;
                }

                // Emit completed LOD-1 row (and feed LOD-2 in-flight) whenever a pair of LOD-0
                // rows completes — all octants are already precomputed from L2 cache!
                if let Some((l1_n_il, l1_n_xl, l1_n_z)) = l1_dims
                    && (bi % 2 == 1 || bi + 1 == bricks_il)
                {
                    let l1_bi = bi / 2;
                    let l1_il0 = l1_bi * b;
                    let l1_ni = (l1_il0 + b).min(l1_n_il) - l1_il0;
                    let has_sub_i1 = l1_bi * 2 + 1 < bricks_il;
                    let l2_row_slot = l1_bi % 2;

                    let mut l1_start = 0usize;
                    for chunk in all_l1_coords.chunks(RECYCLED_BATCH_BRICKS) {
                        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                            return Err(SegyError::Cancelled);
                        }
                        let k = chunk.len();
                        let tw_w = Instant::now();
                        let Ok(mut batch) = wb_free_rx.recv() else {
                            return Ok(());
                        };
                        prof_write_wait_ms += tw_w.elapsed().as_secs_f64() * 1000.0;

                        if batch.bufs.len() < k {
                            batch.bufs.resize_with(k, ReusableBrickBuf::default);
                        }
                        batch.lod = 1;
                        batch.coords.clear();
                        for &(l1_bx, l1_bz) in chunk {
                            batch.coords.push((l1_bi, l1_bx, l1_bz));
                        }
                        batch.stats = None;

                        let tl = Instant::now();
                        if l2_dims.is_some() {
                            let l2_oct_slice = &mut lod2_oct_rows[l2_row_slot]
                                [l1_start * oct_elems..(l1_start + k) * oct_elems];
                            batch.bufs[..k]
                                .par_iter_mut()
                                .zip(l2_oct_slice.par_chunks_mut(oct_elems))
                                .enumerate()
                                .for_each(|(local, (out_buf, l2_oct_dst))| {
                                    let (l1_bx, l1_bz) = chunk[local];
                                    let l1_xl0 = l1_bx * b;
                                    let l1_nx = (l1_xl0 + b).min(l1_n_xl) - l1_xl0;
                                    let l1_z0 = l1_bz * b;
                                    let l1_nz = (l1_z0 + b).min(l1_n_z) - l1_z0;
                                    let has_sub_x1 = l1_bx * 2 + 1 < bricks_xl;
                                    let has_sub_z1 = l1_bz * 2 + 1 < bricks_z;
                                    let mut octs: [Option<&[f32]>; 8] = [None; 8];
                                    for ci in 0..2 {
                                        if ci == 1 && !has_sub_i1 {
                                            continue;
                                        }
                                        let row_oct = &lod1_oct_rows[ci];
                                        for cx in 0..2 {
                                            if cx == 1 && !has_sub_x1 {
                                                continue;
                                            }
                                            let bx = l1_bx * 2 + cx;
                                            for cz in 0..2 {
                                                if cz == 1 && !has_sub_z1 {
                                                    continue;
                                                }
                                                let bz = l1_bz * 2 + cz;
                                                let idx = bx * bricks_z + bz;
                                                octs[ci * 4 + cx * 2 + cz] = Some(
                                                    &row_oct
                                                        [idx * oct_elems..(idx + 1) * oct_elems],
                                                );
                                            }
                                        }
                                    }
                                    assemble_octant_brick_into(
                                        b,
                                        &octs,
                                        l1_ni,
                                        l1_nx,
                                        l1_nz,
                                        Some(l2_oct_dst),
                                        out_buf,
                                    );
                                });
                        } else {
                            batch.bufs[..k]
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(local, out_buf)| {
                                    let (l1_bx, l1_bz) = chunk[local];
                                    let l1_xl0 = l1_bx * b;
                                    let l1_nx = (l1_xl0 + b).min(l1_n_xl) - l1_xl0;
                                    let l1_z0 = l1_bz * b;
                                    let l1_nz = (l1_z0 + b).min(l1_n_z) - l1_z0;
                                    let has_sub_x1 = l1_bx * 2 + 1 < bricks_xl;
                                    let has_sub_z1 = l1_bz * 2 + 1 < bricks_z;
                                    let mut octs: [Option<&[f32]>; 8] = [None; 8];
                                    for ci in 0..2 {
                                        if ci == 1 && !has_sub_i1 {
                                            continue;
                                        }
                                        let row_oct = &lod1_oct_rows[ci];
                                        for cx in 0..2 {
                                            if cx == 1 && !has_sub_x1 {
                                                continue;
                                            }
                                            let bx = l1_bx * 2 + cx;
                                            for cz in 0..2 {
                                                if cz == 1 && !has_sub_z1 {
                                                    continue;
                                                }
                                                let bz = l1_bz * 2 + cz;
                                                let idx = bx * bricks_z + bz;
                                                octs[ci * 4 + cx * 2 + cz] = Some(
                                                    &row_oct
                                                        [idx * oct_elems..(idx + 1) * oct_elems],
                                                );
                                            }
                                        }
                                    }
                                    assemble_octant_brick_into(
                                        b, &octs, l1_ni, l1_nx, l1_nz, None, out_buf,
                                    );
                                });
                        }
                        prof_lod12_ms += tl.elapsed().as_secs_f64() * 1000.0;
                        if wb_filled_tx.send(batch).is_err() {
                            return Ok(());
                        }
                        l1_start += k;
                    }

                    if let Some((l2_n_il, l2_n_xl, l2_n_z)) = l2_dims
                        && (l1_bi % 2 == 1 || l1_bi + 1 == l1_bricks_il)
                    {
                        let l2_bi = l1_bi / 2;
                        let l2_il0 = l2_bi * b;
                        let l2_ni = (l2_il0 + b).min(l2_n_il) - l2_il0;
                        let has_q_i1 = l2_bi * 2 + 1 < l1_bricks_il;

                        for chunk in all_l2_coords.chunks(RECYCLED_BATCH_BRICKS) {
                            let k = chunk.len();
                            let tw_w = Instant::now();
                            let Ok(mut batch) = wb_free_rx.recv() else {
                                return Ok(());
                            };
                            prof_write_wait_ms += tw_w.elapsed().as_secs_f64() * 1000.0;

                            if batch.bufs.len() < k {
                                batch.bufs.resize_with(k, ReusableBrickBuf::default);
                            }
                            batch.lod = 2;
                            batch.coords.clear();
                            for &(l2_bx, l2_bz) in chunk {
                                batch.coords.push((l2_bi, l2_bx, l2_bz));
                            }
                            batch.stats = None;

                            let tl = Instant::now();
                            batch.bufs[..k]
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(local, out_buf)| {
                                    let (l2_bx, l2_bz) = chunk[local];
                                    let l2_xl0 = l2_bx * b;
                                    let l2_nx = (l2_xl0 + b).min(l2_n_xl) - l2_xl0;
                                    let l2_z0 = l2_bz * b;
                                    let l2_nz = (l2_z0 + b).min(l2_n_z) - l2_z0;
                                    let has_q_x1 = l2_bx * 2 + 1 < l1_bricks_xl;
                                    let has_q_z1 = l2_bz * 2 + 1 < l1_bricks_z;
                                    let mut octs: [Option<&[f32]>; 8] = [None; 8];
                                    for ci in 0..2 {
                                        if ci == 1 && !has_q_i1 {
                                            continue;
                                        }
                                        let row_oct = &lod2_oct_rows[ci];
                                        for cx in 0..2 {
                                            if cx == 1 && !has_q_x1 {
                                                continue;
                                            }
                                            let l1_bx = l2_bx * 2 + cx;
                                            for cz in 0..2 {
                                                if cz == 1 && !has_q_z1 {
                                                    continue;
                                                }
                                                let l1_bz = l2_bz * 2 + cz;
                                                let idx = l1_bx * l1_bricks_z + l1_bz;
                                                octs[ci * 4 + cx * 2 + cz] = Some(
                                                    &row_oct
                                                        [idx * oct_elems..(idx + 1) * oct_elems],
                                                );
                                            }
                                        }
                                    }
                                    assemble_octant_brick_into(
                                        b, &octs, l2_ni, l2_nx, l2_nz, None, out_buf,
                                    );
                                });
                            prof_lod12_ms += tl.elapsed().as_secs_f64() * 1000.0;
                            if wb_filled_tx.send(batch).is_err() {
                                return Ok(());
                            }
                        }
                    }
                }

                cols_done += bricks_xl;
                if let Some(p) = progress_pct
                    && n_cols > 0
                {
                    let frac = (cols_done as u64 * pass_pct_end as u64) / n_cols as u64;
                    p.store((frac as u32).min(pass_pct_end), Ordering::Relaxed);
                }
            }
            Ok(())
        })();

        pf_abort.store(true, Ordering::Relaxed);
        #[cfg(unix)]
        {
            drop(pf_ready_rx);
            let _ = pf_handle.join();
        }
        drop(wb_filled_tx);
        drop(wb_free_rx);

        let t_dr = Instant::now();
        let writer_res = writer_handle
            .join()
            .unwrap_or_else(|_| Err(BrickedError::InvalidFormat("writer thread panicked".into())));
        prof_drain_ms = t_dr.elapsed().as_secs_f64() * 1000.0;

        compute_res?;
        if mismatch_flag.load(Ordering::Relaxed) {
            return Ok(());
        }
        prof_writer_busy_ms = writer_res.map_err(SegyError::Bricked)?;
        Ok(())
    });

    drop(mmap);

    if let Err(err) = pipe_res {
        writer.abort();
        return Err(err);
    }
    if mismatch_flag.load(Ordering::Relaxed) {
        writer.abort();
        return Ok(None);
    }

    if l1_dims.is_some() {
        writer.mark_inflight_lod_complete(1);
    }
    if l2_dims.is_some() {
        writer.mark_inflight_lod_complete(2);
    }

    let t_fin = Instant::now();
    let volume = match writer.finish_with_progress(cancel, progress_pct, pass_pct_end, 100) {
        Ok(v) => v,
        Err(BrickedError::Cancelled) => return Err(SegyError::Cancelled),
        Err(e) => return Err(SegyError::Bricked(e)),
    };
    let t_fin_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    if profile {
        eprintln!(
            "[PROFILE segy-mmap1pass] fmt={} total={:.0}ms | verify+pf={:.0} lod0={:.0} lod12={:.0} write_wait={:.0} writer_busy={:.0} drain={:.0} finish={:.0}",
            sample_format,
            t_total.elapsed().as_secs_f64() * 1000.0,
            prof_verify_ms,
            prof_lod0_ms,
            prof_lod12_ms,
            prof_write_wait_ms,
            prof_writer_busy_ms,
            prof_drain_ms,
            t_fin_ms,
        );
    }
    Ok(Some(SegyBrickedImportResult {
        textual_header: prologue.textual_header.clone(),
        binary_header: prologue.binary_header.clone(),
        trace_count: prologue.trace_count,
        effective_mapping: spec.effective_mapping,
        volume,
    }))
}

/// Stream a SEG-Y file directly into a compressed, memory-mapped `.sbrk` `BrickedVolume`
/// out-of-core (speculative single-pass `pread` + `pwrite` for regular 3D surveys with automatic
/// 2-pass fallback for irregular/unsorted SEG-Y files).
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

    let profile = std::env::var_os("SEISTECT_PROFILE_SEGY").is_some();
    let t_total = Instant::now();
    let mut file = File::open(segy_path)?;
    let prologue = parse_segy_prologue(&mut file)?;
    let out_sbrk_path = out_sbrk_path.as_ref();

    // Fast path: speculative single-pass streaming for regular ascending inline-major 3D SEG-Y
    // (skips Pass 1 header scan, skips `mmap`, uses ~44 MiB L3-resident buffers, verifies 100%
    // of trace headers on the fly, and falls back transparently on any deviation).
    if let Some(spec) = detect_regular_inline_major_speculative(
        &file,
        prologue.header_bytes,
        prologue.trace_stride,
        prologue.trace_count,
        mapping,
    ) {
        let mut first_hdr = [0u8; 240];
        read_exact_at_file(&file, prologue.header_bytes, &mut first_hdr)?;
        let first_delay_ms = read_be_i16(&first_hdr, 108) as f32;
        if let Some(res) = try_import_regular_single_pass(
            &file,
            &prologue,
            out_sbrk_path,
            &name,
            first_delay_ms,
            &spec,
            brick_dim,
            cancel,
            progress_pct,
            profile,
            t_total,
        )? {
            return Ok(res);
        }
    }

    let header_bytes = usize::try_from(prologue.header_bytes).map_err(|_| {
        SegyError::InvalidHeader("SEG-Y header offset exceeds addressable space".into())
    })?;

    // SAFETY: Read-only mapping of an immutable SEG-Y file during general 2-pass fallback import.
    let mmap = unsafe { Mmap::map(&file)? };
    #[cfg(unix)]
    {
        let _ = mmap.advise(memmap2::Advice::Sequential);
    }
    let t_open_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let t_p1 = Instant::now();
    let required_bytes = header_bytes
        .checked_add(prologue.trace_count.saturating_mul(prologue.trace_stride))
        .unwrap_or(usize::MAX);
    if mmap.len() < required_bytes {
        return Err(SegyError::InvalidHeader(
            "SEG-Y file truncated relative to expected trace payload".into(),
        ));
    }

    let first_delay_ms = read_be_i16(&mmap[header_bytes..header_bytes + 240], 108) as f32;

    // Pass 1 (0..6%): parallel header-only geometry scan (zero sample decoding) that caches
    // `(il, xl)` pairs in RAM so bucket construction never re-scans the SEG-Y file.
    let mut cached_il_xl: Vec<(i32, i32)> = if prologue.trace_count <= MAX_CACHED_HEADER_TRACES {
        vec![(0, 0); prologue.trace_count]
    } else {
        Vec::new()
    };
    let mut cache_valid = !cached_il_xl.is_empty();

    let mut effective_mapping = mapping;
    let mut fallback_2d = false;

    let primary_probed_varies = probe_mapping_varies(
        &mmap,
        header_bytes,
        prologue.trace_stride,
        prologue.trace_count,
        mapping,
    );
    let probed_legacy = if !primary_probed_varies && prologue.trace_count > 1 {
        LEGACY_3D_CANDIDATES.iter().copied().find(|&cand| {
            probe_mapping_varies(
                &mmap,
                header_bytes,
                prologue.trace_stride,
                prologue.trace_count,
                cand,
            )
        })
    } else {
        None
    };

    let (il_range, xl_range) = if let Some(cand) = probed_legacy {
        let (primary_varied, (c_il, c_xl, c_uil, c_uxl)) = scan_primary_and_legacy_parallel(
            &mmap,
            header_bytes,
            prologue.trace_stride,
            prologue.trace_count,
            mapping,
            cand,
            if cache_valid {
                Some(&mut cached_il_xl)
            } else {
                None
            },
            cancel,
            progress_pct,
            0,
            6,
        )?;
        if primary_varied {
            // Rare case: primary varied outside the 256-trace probe — re-scan primary cleanly.
            let (p_il, p_xl, _, _) = scan_mmap_ranges_parallel(
                &mmap,
                header_bytes,
                prologue.trace_stride,
                prologue.trace_count,
                mapping,
                if cache_valid {
                    Some(&mut cached_il_xl)
                } else {
                    None
                },
                cancel,
                progress_pct,
                0,
                6,
            )?;
            (p_il, p_xl)
        } else if is_plausible_3d_candidate(c_il, c_xl, c_uil, c_uxl, prologue.trace_count) {
            effective_mapping = cand;
            (c_il, c_xl)
        } else {
            let mut matched = None;
            for &other in LEGACY_3D_CANDIDATES {
                if other == cand {
                    continue;
                }
                let (o_il, o_xl, o_uil, o_uxl) = scan_mmap_ranges_parallel(
                    &mmap,
                    header_bytes,
                    prologue.trace_stride,
                    prologue.trace_count,
                    other,
                    if cache_valid {
                        Some(&mut cached_il_xl)
                    } else {
                        None
                    },
                    cancel,
                    None,
                    5,
                    6,
                )?;
                if is_plausible_3d_candidate(o_il, o_xl, o_uil, o_uxl, prologue.trace_count) {
                    effective_mapping = other;
                    matched = Some((o_il, o_xl));
                    break;
                }
            }
            if let Some(pair) = matched {
                pair
            } else {
                fallback_2d = true;
                cache_valid = false;
                (
                    RangeStep::new(1, 1, 1),
                    RangeStep::new(1, prologue.trace_count as i32, 1),
                )
            }
        }
    } else {
        let (mut p_il, mut p_xl, uniq_il, uniq_xl) = scan_mmap_ranges_parallel(
            &mmap,
            header_bytes,
            prologue.trace_stride,
            prologue.trace_count,
            mapping,
            if cache_valid {
                Some(&mut cached_il_xl)
            } else {
                None
            },
            cancel,
            progress_pct,
            0,
            6,
        )?;
        if uniq_il == 1 && uniq_xl == 1 && prologue.trace_count > 1 {
            let mut matched_legacy = false;
            for &cand in LEGACY_3D_CANDIDATES {
                let (c_il, c_xl, c_uil, c_uxl) = scan_mmap_ranges_parallel(
                    &mmap,
                    header_bytes,
                    prologue.trace_stride,
                    prologue.trace_count,
                    cand,
                    if cache_valid {
                        Some(&mut cached_il_xl)
                    } else {
                        None
                    },
                    cancel,
                    None,
                    5,
                    6,
                )?;
                if is_plausible_3d_candidate(c_il, c_xl, c_uil, c_uxl, prologue.trace_count) {
                    p_il = c_il;
                    p_xl = c_xl;
                    effective_mapping = cand;
                    matched_legacy = true;
                    break;
                }
            }
            if !matched_legacy {
                fallback_2d = true;
                cache_valid = false;
                p_il = RangeStep::new(1, 1, 1);
                p_xl = RangeStep::new(1, prologue.trace_count as i32, 1);
            }
        }
        (p_il, p_xl)
    };

    if let Some(p) = progress_pct {
        p.store(6, Ordering::Relaxed);
    }

    let dt_ms = if prologue.binary_header.sample_interval_us > 0 {
        prologue.binary_header.sample_interval_us as f32 / 1000.0
    } else {
        4.0
    };

    let geom = if fallback_2d {
        InferredSurveyGeometry::default()
    } else {
        infer_geometry_from_mmap(
            &mmap,
            header_bytes,
            prologue.trace_stride,
            prologue.trace_count,
            il_range,
            xl_range,
            effective_mapping,
        )
    };

    let survey = SurvInfo {
        name,
        inline: il_range,
        crossline: xl_range,
        z: ZRange::new(first_delay_ms, dt_ms, prologue.n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: geom.origin_xy,
        inline_bin_size: geom.inline_bin_size,
        crossline_bin_size: geom.crossline_bin_size,
        azimuth_deg: geom.azimuth_deg,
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

    let t_p1_ms = t_p1.elapsed().as_secs_f64() * 1000.0;
    let t_bkt = Instant::now();
    // Build compact per-brick-column trace index (6..9%; uses cached `(il, xl)` pairs in RAM so
    // the multi-GB SEG-Y file is not re-touched).
    let mut col_buckets: Vec<Vec<u64>> = vec![Vec::new(); n_cols];
    for idx in 0..prologue.trace_count {
        if idx & 0xFFFF == 0 {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(SegyError::Cancelled);
            }
            if let Some(p) = progress_pct
                && prologue.trace_count > 0
            {
                let frac = (idx as u64 * 3) / prologue.trace_count as u64;
                p.store((6 + frac as u32).min(9), Ordering::Relaxed);
            }
        }
        let (i_idx, x_idx) = if fallback_2d {
            (0usize, idx)
        } else {
            let (il, xl) = if cache_valid {
                cached_il_xl[idx]
            } else {
                let off = header_bytes + idx * prologue.trace_stride;
                let hdr = &mmap[off..off + 240];
                read_header_il_xl(hdr, idx, effective_mapping)
            };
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
    drop(cached_il_xl);
    let t_bkt_ms = t_bkt.elapsed().as_secs_f64() * 1000.0;

    if let Some(p) = progress_pct {
        p.store(10, Ordering::Relaxed);
    }

    // Pass 2 (10..98% with in-flight LOD, or 10..85% with fallback parallel LOD):
    // Stream sequential inline-slabs from `mmap`, decode + pack + byte-shuffle + LZ4-compress
    // across all Rayon threads, build LOD-1/LOD-2 in-flight directly from hot RAM (zero disk
    // re-reads!), and overlap sequential buffered disk writes on a dedicated writer thread.
    let mut writer = BrickedVolumeWriter::create(out_sbrk_path, survey, b)?;
    let sample_stride = writer.sample_stride();

    let (l1_dims, l2_dims) = if b.is_multiple_of(2) {
        let l1 = writer.expected_lod_dims(1).and_then(|(d_il, d_xl, d_z)| {
            let bytes = b
                .min(d_il)
                .saturating_mul(d_xl)
                .saturating_mul(d_z)
                .saturating_mul(4);
            if bytes <= MAX_INFLIGHT_LOD1_BYTES {
                writer.enable_inflight_lod(1)
            } else {
                None
            }
        });
        let l2 = if l1.is_some() {
            writer.expected_lod_dims(2).and_then(|(d_il, d_xl, d_z)| {
                let bytes = b
                    .min(d_il)
                    .saturating_mul(d_xl)
                    .saturating_mul(d_z)
                    .saturating_mul(4);
                if bytes <= MAX_INFLIGHT_LOD2_BYTES {
                    writer.enable_inflight_lod(2)
                } else {
                    None
                }
            })
        } else {
            None
        };
        (l1, l2)
    } else {
        (None, None)
    };

    let pass2_pct_end: u32 = if l1_dims.is_some() && (l2_dims.is_some() || writer.expected_lod_dims(2).is_none()) {
        98
    } else if l1_dims.is_some() {
        95
    } else {
        85
    };

    let ni_max = b.min(n_il).max(1);
    let bytes_per_bx_col = ni_max
        .saturating_mul(b)
        .saturating_mul(n_z)
        .saturating_mul(4)
        .max(1);
    let mut xl_strip_bricks = (MAX_SLAB_BYTES / bytes_per_bx_col).clamp(1, bricks_xl);
    if xl_strip_bricks < bricks_xl && xl_strip_bricks >= 2 {
        xl_strip_bricks &= !1;
    }

    let sample_format = prologue.binary_header.sample_format;
    let trace_stride = prologue.trace_stride;
    let trace_data_bytes = prologue.trace_data_bytes;
    let mmap_slice: &[u8] = &mmap;
    let hb = b / 2;

    let mut prof_decode_ms = 0.0f64;
    let mut prof_encode0_ms = 0.0f64;
    let mut prof_lod_ms = 0.0f64;

    let pass2_res: Result<(), SegyError> = (|| {
        let mut slab_buf: Vec<f32> = Vec::new();
        let mut slot_trace: Vec<u64> = Vec::new();
        let mut lod1_row_buf: Vec<f32> = if let Some((l1_il, l1_xl, l1_z)) = l1_dims {
            vec![0.0f32; b.min(l1_il) * l1_xl * l1_z]
        } else {
            Vec::new()
        };
        let mut lod2_row_buf: Vec<f32> = if let Some((l2_il, l2_xl, l2_z)) = l2_dims {
            vec![0.0f32; b.min(l2_il) * l2_xl * l2_z]
        } else {
            Vec::new()
        };

        let mut cols_done: usize = 0;
        let pct_span = pass2_pct_end.saturating_sub(10);
        let stride_usize = (sample_stride as usize).max(1);

        for bi in 0..bricks_il {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(SegyError::Cancelled);
            }
            let il0 = bi * b;
            let ni = (il0 + b).min(n_il) - il0;

            let mut bx_start = 0usize;
            while bx_start < bricks_xl {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    return Err(SegyError::Cancelled);
                }
                let bx_end = (bx_start + xl_strip_bricks).min(bricks_xl);
                let xl0 = bx_start * b;
                let strip_nx = (bx_end * b).min(n_xl) - xl0;

                let non_empty_bxs: Vec<usize> = (bx_start..bx_end)
                    .filter(|&bx| !col_buckets[bi * bricks_xl + bx].is_empty())
                    .collect();

                if non_empty_bxs.is_empty() {
                    if let Some((_, l1_xl, l1_z)) = l1_dims {
                        let dst_i0 = (bi % 2) * hb;
                        let dst_i1 = dst_i0 + ni.div_ceil(2);
                        let dst_x0 = xl0 / 2;
                        let dst_x1 = dst_x0 + strip_nx.div_ceil(2);
                        for r in dst_i0..dst_i1 {
                            let row_base = r * l1_xl * l1_z;
                            lod1_row_buf[row_base + dst_x0 * l1_z..row_base + dst_x1 * l1_z]
                                .fill(0.0);
                        }
                    }
                    cols_done += bx_end - bx_start;
                    if let Some(p) = progress_pct
                        && n_cols > 0
                    {
                        let frac = (cols_done as u64 * pct_span as u64) / n_cols as u64;
                        p.store((10 + frac as u32).min(pass2_pct_end), Ordering::Relaxed);
                    }
                    bx_start = bx_end;
                    continue;
                }

                let td = Instant::now();
                let n_slots = ni * strip_nx;
                slot_trace.clear();
                slot_trace.resize(n_slots, u64::MAX);
                for &bx in &non_empty_bxs {
                    let x_base = (bx - bx_start) * b;
                    let bucket = std::mem::take(&mut col_buckets[bi * bricks_xl + bx]);
                    for &packed in &bucket {
                        let trc_idx = packed & 0x0000_00FF_FFFF_FFFF;
                        let li = ((packed >> 40) & 0xFF) as usize;
                        let lx = ((packed >> 48) & 0xFF) as usize;
                        slot_trace[li * strip_nx + x_base + lx] = trc_idx;
                    }
                }

                slab_buf.resize(n_slots * n_z, 0.0);
                slab_buf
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
                prof_decode_ms += td.elapsed().as_secs_f64() * 1000.0;

                // Zero-alloc parallel pack + stats + AVX2 shuffle + LZ4 + `pwrite`.
                let te = Instant::now();
                let brick_coords: Vec<(usize, usize)> = non_empty_bxs
                    .iter()
                    .flat_map(|&bx| (0..bricks_z).map(move |bz| (bx, bz)))
                    .collect();
                let writer_ref = &writer;
                let written_strip: Result<Vec<(usize, usize, BrickEntry, BrickStats)>, BrickedError> =
                    brick_coords
                        .par_iter()
                        .map(|&(bx, bz)| {
                            let x_off = (bx - bx_start) * b;
                            let nx = ((bx + 1) * b).min(n_xl) - bx * b;
                            let z_off = bz * b;
                            let nz = (z_off + b).min(n_z) - z_off;
                            let brick_id = ((bi * bricks_xl + bx) * bricks_z + bz) as u64;
                            let mut countdown =
                                ((brick_id.wrapping_mul(131_071) % sample_stride) as usize)
                                    % stride_usize;
                            writer_ref.with_tls_brick_buf(|brick_buf| {
                                if !(ni == b && nx == b && nz == b) {
                                    brick_buf.fill(0.0);
                                }
                                let mut st = BrickStats::default();
                                let mut non_zero_bits = 0u32;
                                for i in 0..ni {
                                    let row_base = i * strip_nx + x_off;
                                    let dst_i = i * b;
                                    for x in 0..nx {
                                        let src_start = (row_base + x) * n_z + z_off;
                                        let src = &slab_buf[src_start..src_start + nz];
                                        let dst_off = (dst_i + x) * b;
                                        brick_buf[dst_off..dst_off + nz].copy_from_slice(src);
                                        accumulate_trace_stats(
                                            src,
                                            &mut st,
                                            &mut non_zero_bits,
                                            stride_usize,
                                            &mut countdown,
                                        );
                                    }
                                }
                                let entry = writer_ref
                                    .pwrite_padded_brick(brick_buf, non_zero_bits != 0)?;
                                Ok((bx, bz, entry, st))
                            })
                        })
                        .collect();
                for (bx, bz, entry, st) in written_strip.map_err(SegyError::Bricked)? {
                    writer.record_lod0_entry(bi, bx, bz, entry, Some(st));
                }
                prof_encode0_ms += te.elapsed().as_secs_f64() * 1000.0;

                if let Some((_, l1_xl, l1_z)) = l1_dims {
                    let tl = Instant::now();
                    downsample_slab_2x2x2(
                        &slab_buf,
                        ni,
                        strip_nx,
                        n_z,
                        &mut lod1_row_buf,
                        l1_xl,
                        l1_z,
                        (bi % 2) * hb,
                        xl0 / 2,
                    );
                    prof_lod_ms += tl.elapsed().as_secs_f64() * 1000.0;
                }

                cols_done += bx_end - bx_start;
                if let Some(p) = progress_pct
                    && n_cols > 0
                {
                    let frac = (cols_done as u64 * pct_span as u64) / n_cols as u64;
                    p.store((10 + frac as u32).min(pass2_pct_end), Ordering::Relaxed);
                }
                bx_start = bx_end;
            }

            if let Some((l1_n_il, l1_n_xl, l1_n_z)) = l1_dims
                && (bi % 2 == 1 || bi + 1 == bricks_il)
            {
                let tl = Instant::now();
                let l1_bi = bi / 2;
                let l1_il0 = l1_bi * b;
                let l1_ni = (l1_il0 + b).min(l1_n_il) - l1_il0;
                let l1_bricks_il = l1_n_il.div_ceil(b);
                let l1_bricks_xl = l1_n_xl.div_ceil(b);
                let l1_bricks_z = l1_n_z.div_ceil(b);
                let l1_coords: Vec<(usize, usize)> = (0..l1_bricks_xl)
                    .flat_map(|l1_bx| (0..l1_bricks_z).map(move |l1_bz| (l1_bx, l1_bz)))
                    .collect();
                let writer_ref = &writer;
                let written_l1: Result<Vec<(usize, usize, BrickEntry)>, BrickedError> = l1_coords
                    .par_iter()
                    .map(|&(l1_bx, l1_bz)| {
                        let x_off = l1_bx * b;
                        let nx = (x_off + b).min(l1_n_xl) - x_off;
                        let z_off = l1_bz * b;
                        let nz = (z_off + b).min(l1_n_z) - z_off;
                        writer_ref.with_tls_brick_buf(|brick_buf| {
                            if !(l1_ni == b && nx == b && nz == b) {
                                brick_buf.fill(0.0);
                            }
                            let mut non_zero_bits = 0u32;
                            for i in 0..l1_ni {
                                let row_base = i * l1_n_xl + x_off;
                                let dst_i = i * b;
                                for x in 0..nx {
                                    let src_start = (row_base + x) * l1_n_z + z_off;
                                    let src = &lod1_row_buf[src_start..src_start + nz];
                                    let dst_off = (dst_i + x) * b;
                                    brick_buf[dst_off..dst_off + nz].copy_from_slice(src);
                                    for &v in src {
                                        non_zero_bits |= v.to_bits();
                                    }
                                }
                            }
                            let entry =
                                writer_ref.pwrite_padded_brick(brick_buf, non_zero_bits != 0)?;
                            Ok((l1_bx, l1_bz, entry))
                        })
                    })
                    .collect();
                for (l1_bx, l1_bz, entry) in written_l1.map_err(SegyError::Bricked)? {
                    writer.record_lod_entry(1, l1_bi, l1_bx, l1_bz, entry);
                }

                if let Some((l2_n_il, l2_n_xl, l2_n_z)) = l2_dims {
                    downsample_slab_2x2x2(
                        &lod1_row_buf,
                        l1_ni,
                        l1_n_xl,
                        l1_n_z,
                        &mut lod2_row_buf,
                        l2_n_xl,
                        l2_n_z,
                        (l1_bi % 2) * hb,
                        0,
                    );
                    if l1_bi % 2 == 1 || l1_bi + 1 == l1_bricks_il {
                        let l2_bi = l1_bi / 2;
                        let l2_il0 = l2_bi * b;
                        let l2_ni = (l2_il0 + b).min(l2_n_il) - l2_il0;
                        let l2_bricks_xl = l2_n_xl.div_ceil(b);
                        let l2_bricks_z = l2_n_z.div_ceil(b);
                        let l2_coords: Vec<(usize, usize)> = (0..l2_bricks_xl)
                            .flat_map(|l2_bx| (0..l2_bricks_z).map(move |l2_bz| (l2_bx, l2_bz)))
                            .collect();
                        let writer_ref = &writer;
                        let written_l2: Result<Vec<(usize, usize, BrickEntry)>, BrickedError> =
                            l2_coords
                                .par_iter()
                                .map(|&(l2_bx, l2_bz)| {
                                    let x_off = l2_bx * b;
                                    let nx = (x_off + b).min(l2_n_xl) - x_off;
                                    let z_off = l2_bz * b;
                                    let nz = (z_off + b).min(l2_n_z) - z_off;
                                    writer_ref.with_tls_brick_buf(|brick_buf| {
                                        if !(l2_ni == b && nx == b && nz == b) {
                                            brick_buf.fill(0.0);
                                        }
                                        let mut non_zero_bits = 0u32;
                                        for i in 0..l2_ni {
                                            let row_base = i * l2_n_xl + x_off;
                                            let dst_i = i * b;
                                            for x in 0..nx {
                                                let src_start = (row_base + x) * l2_n_z + z_off;
                                                let src = &lod2_row_buf[src_start..src_start + nz];
                                                let dst_off = (dst_i + x) * b;
                                                brick_buf[dst_off..dst_off + nz]
                                                    .copy_from_slice(src);
                                                for &v in src {
                                                    non_zero_bits |= v.to_bits();
                                                }
                                            }
                                        }
                                        let entry = writer_ref
                                            .pwrite_padded_brick(brick_buf, non_zero_bits != 0)?;
                                        Ok((l2_bx, l2_bz, entry))
                                    })
                                })
                                .collect();
                        for (l2_bx, l2_bz, entry) in written_l2.map_err(SegyError::Bricked)? {
                            writer.record_lod_entry(2, l2_bi, l2_bx, l2_bz, entry);
                        }
                    }
                }
                prof_lod_ms += tl.elapsed().as_secs_f64() * 1000.0;
            }
        }

        if l1_dims.is_some() {
            writer.mark_inflight_lod_complete(1);
        }
        if l2_dims.is_some() {
            writer.mark_inflight_lod_complete(2);
        }
        Ok(())
    })();

    if let Err(err) = pass2_res {
        writer.abort();
        return Err(err);
    }

    let t_drop = Instant::now();
    drop(mmap);
    let t_drop_ms = t_drop.elapsed().as_secs_f64() * 1000.0;

    // Pass 3: finalize any remaining LOD levels (typically 0 when built in-flight), append brick
    // directory, patch header, and atomically rename into place.
    let t_fin = Instant::now();
    let volume = match writer.finish_with_progress(cancel, progress_pct, pass2_pct_end, 100) {
        Ok(v) => v,
        Err(BrickedError::Cancelled) => return Err(SegyError::Cancelled),
        Err(e) => return Err(SegyError::Bricked(e)),
    };
    let t_fin_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
    if profile {
        eprintln!(
            "[PROFILE segy-2pass] fmt={} total={:.0}ms | open={:.0} pass1={:.0} bkt={:.0} | decode={:.0} enc0+pwrite={:.0} lod12={:.0} drop_mmap={:.0} finish={:.0}",
            prologue.binary_header.sample_format,
            t_total.elapsed().as_secs_f64() * 1000.0,
            t_open_ms,
            t_p1_ms,
            t_bkt_ms,
            prof_decode_ms,
            prof_encode0_ms,
            prof_lod_ms,
            t_drop_ms,
            t_fin_ms,
        );
    }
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
    let sample_indices = geometry_sample_indices(trace_count, 0);
    let mut next_sample_pos = 0usize;
    let mut sampled_headers: Vec<[u8; 240]> = Vec::with_capacity(sample_indices.len());

    for idx in 0..trace_count {
        reader.read_exact(&mut hdr_buf)?;
        reader.read_exact(&mut raw_samples)?;

        if next_sample_pos < sample_indices.len() && idx == sample_indices[next_sample_pos] {
            sampled_headers.push(hdr_buf);
            next_sample_pos += 1;
        }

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
    let mut fallback_2d = false;
    if il_set.len() == 1 && xl_set.len() == 1 && trace_count > 1 {
        fallback_2d = true;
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

    let geom = if fallback_2d {
        InferredSurveyGeometry::default()
    } else {
        let header_slices: Vec<&[u8]> = sampled_headers.iter().map(|h| h.as_slice()).collect();
        infer_survey_geometry_from_trace_headers(&header_slices, il_range, xl_range, mapping)
    };

    let survey = SurvInfo {
        name,
        inline: il_range,
        crossline: xl_range,
        z: ZRange::new(first_delay_ms.unwrap_or(0.0), dt_ms, n_z),
        z_domain: ZDomain::TimeMs,
        origin_xy: geom.origin_xy,
        inline_bin_size: geom.inline_bin_size,
        crossline_bin_size: geom.crossline_bin_size,
        azimuth_deg: geom.azimuth_deg,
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_ibm_be_slice_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = out.len().min(raw.len() / 4);
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    );
    let frac_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
    let exp_mask = _mm256_set1_epi32(0x7F);
    let sign_mask = _mm256_set1_epi32(0x8000_0000u32 as i32);
    let zero_i32 = _mm256_setzero_si256();
    let bias_743 = _mm256_set1_epi64x(743);

    let src_ptr = raw.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        unsafe {
            let v_be = _mm256_loadu_si256(src_ptr.add(i * 4) as *const __m256i);
            let words = _mm256_shuffle_epi8(v_be, bswap);
            let frac8 = _mm256_and_si256(words, frac_mask);
            let exp8 = _mm256_and_si256(_mm256_srli_epi32::<24>(words), exp_mask);

            // Lower 4 lanes -> exact f64 scale = 2^(4*e - 280) = bits((743 + 4*e) << 52)
            let frac_lo = _mm256_castsi256_si128(frac8);
            let exp_lo = _mm256_castsi256_si128(exp8);
            let e_lo64 = _mm256_cvtepu32_epi64(exp_lo);
            let sc_lo = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(
                _mm256_add_epi64(_mm256_slli_epi64::<2>(e_lo64), bias_743),
            ));
            let mag_lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtepi32_pd(frac_lo), sc_lo));

            // Upper 4 lanes
            let frac_hi = _mm256_extracti128_si256::<1>(frac8);
            let exp_hi = _mm256_extracti128_si256::<1>(exp8);
            let e_hi64 = _mm256_cvtepu32_epi64(exp_hi);
            let sc_hi = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(
                _mm256_add_epi64(_mm256_slli_epi64::<2>(e_hi64), bias_743),
            ));
            let mag_hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_cvtepi32_pd(frac_hi), sc_hi));

            let mag8 = _mm256_castps_si256(_mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(mag_lo),
                mag_hi,
            ));
            let nz_mask = _mm256_cmpgt_epi32(frac8, zero_i32);
            let sign8 = _mm256_and_si256(nz_mask, _mm256_and_si256(words, sign_mask));
            let res8 = _mm256_castsi256_ps(_mm256_or_si256(mag8, sign8));
            _mm256_storeu_ps(dst_ptr.add(i), res8);
        }
        i += 8;
    }
    while i < n {
        let off = i * 4;
        let bits = u32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        out[i] = ibm_to_ieee_f32(bits);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_ieee_be_slice_avx2(raw: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;

    let n = out.len().min(raw.len() / 4);
    let bswap = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    );
    let src_ptr = raw.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let n8 = n & !7;
    let mut i = 0usize;
    while i < n8 {
        unsafe {
            let v_be = _mm256_loadu_si256(src_ptr.add(i * 4) as *const __m256i);
            let v_le = _mm256_shuffle_epi8(v_be, bswap);
            _mm256_storeu_ps(dst_ptr.add(i), _mm256_castsi256_ps(v_le));
        }
        i += 8;
    }
    while i < n {
        let off = i * 4;
        out[i] = f32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        i += 1;
    }
}

#[inline]
fn decode_samples(raw: &[u8], format: i16, out: &mut [f32]) -> Result<(), SegyError> {
    match format {
        1 => {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && out.len() >= 8 {
                // SAFETY: AVX2 availability verified above; loop bounds check `out.len().min(raw.len()/4)`.
                unsafe {
                    decode_ibm_be_slice_avx2(raw, out);
                }
                return Ok(());
            }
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
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && out.len() >= 8 {
                // SAFETY: AVX2 availability verified above; loop bounds check `out.len().min(raw.len()/4)`.
                unsafe {
                    decode_ieee_be_slice_avx2(raw, out);
                }
                return Ok(());
            }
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

/// Exact compile-time table of `2^(4*(e - 64) - 24)` for all 128 possible 7-bit IBM exponents.
/// Every entry is an exact normal IEEE-754 `f64` power of 2 (biased exponent `743..=1251`).
const IBM_EXP_SCALE: [f64; 128] = {
    let mut tbl = [0.0f64; 128];
    let mut e = 0usize;
    while e < 128 {
        let biased_exp = (743 + 4 * e) as u64;
        tbl[e] = f64::from_bits(biased_exp << 52);
        e += 1;
    }
    tbl
};

/// Convert a 32-bit IBM System/360 floating-point word (SEG-Y format code 1) into IEEE 754 `f32`.
///
/// Uses a branchless 1 KiB L1-resident exponent scale table (bit-exact with `16^(e-64) / 2^24`).
#[inline(always)]
pub fn ibm_to_ieee_f32(ibm: u32) -> f32 {
    let frac = ibm & 0x00FF_FFFF;
    let exp_idx = ((ibm >> 24) & 0x7F) as usize;
    let mag = ((frac as f64) * IBM_EXP_SCALE[exp_idx]) as f32;
    let sign = if frac != 0 { ibm & 0x8000_0000 } else { 0 };
    f32::from_bits(mag.to_bits() | sign)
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
        // Exhaustively verify fast LUT decoder matches reference `16^exp` formula across exponents.
        assert_eq!(ibm_to_ieee_f32(0).to_bits(), 0.0f32.to_bits());
        assert_eq!(ibm_to_ieee_f32(0x8000_0000).to_bits(), 0.0f32.to_bits());
        for exp_raw in 0u32..128 {
            for &frac in &[0u32, 1, 0x0010_0000, 0x0080_0001, 0x00FF_FFFF] {
                for &sign_bit in &[0u32, 0x8000_0000] {
                    let word = sign_bit | (exp_raw << 24) | frac;
                    let fast = ibm_to_ieee_f32(word);
                    let ref_val = if frac == 0 {
                        0.0f32
                    } else {
                        let s = if sign_bit != 0 { -1.0f64 } else { 1.0f64 };
                        let e = (exp_raw as i32) - 64;
                        let f = (frac as f64) / ((1u64 << 24) as f64);
                        (s * f * 16.0f64.powi(e)) as f32
                    };
                    assert_eq!(
                        fast.to_bits(),
                        ref_val.to_bits(),
                        "word=0x{word:08x} fast={fast} ref={ref_val}"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_segy_inflight_3lod_matches_box_downsample_on_odd_dims() {
        // 73x71x75 with b=16 exercises 3 LOD levels (LOD-0, LOD-1, LOD-2) built in-flight,
        // odd dimensions on all 3 axes, and partial edge bricks.
        let vol = crate::synthetic::generate_synthetic_volume(&crate::synthetic::SyntheticConfig {
            n_il: 73,
            n_xl: 71,
            n_z: 75,
            ..Default::default()
        });
        let segy_tmp = std::env::temp_dir().join("seistect_inflight_3lod.sgy");
        let sbrk_tmp = std::env::temp_dir().join("seistect_inflight_3lod.sbrk");
        write_segy_file(&segy_tmp, &vol, true).expect("write IBM SEG-Y");

        let res = import_segy_to_bricked(&segy_tmp, &sbrk_tmp, SegyHeaderMapping::default(), 16)
            .expect("streaming import with in-flight 3-LOD");
        assert_eq!(res.volume.lod_count(), 3);

        let full_src = res.volume.read_brick(res.volume.survey().full_sampling());
        let expected_lod1 = crate::volume::downsample_brick_box(&full_src, 2);
        let got_lod1 = res.volume.read_lod_brick(1).expect("LOD-1 present");
        assert_eq!(expected_lod1.layout, got_lod1.layout);
        let err1 = expected_lod1
            .data
            .iter()
            .zip(got_lod1.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err1 < 1e-5, "in-flight LOD-1 mismatch: err1={err1}");

        let expected_lod2 = crate::volume::downsample_brick_box(&expected_lod1, 2);
        let got_lod2 = res.volume.read_lod_brick(2).expect("LOD-2 present");
        assert_eq!(expected_lod2.layout, got_lod2.layout);
        let err2 = expected_lod2
            .data
            .iter()
            .zip(got_lod2.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err2 < 1e-5, "in-flight LOD-2 mismatch: err2={err2}");

        let _ = std::fs::remove_file(&segy_tmp);
        let _ = std::fs::remove_file(&sbrk_tmp);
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
    fn speculative_single_pass_detects_midfile_deviation_and_falls_back_cleanly() {
        // Construct a 12x12x20 SEG-Y that looks regular at boundaries and spot checks, except two
        // adjacent interior traces are swapped — speculative single-pass must catch the mismatch,
        // abort its temp file, and fall back to the general 2-pass path with exact trace placement.
        let mut buf = Vec::new();
        buf.extend_from_slice(&vec![b' '; 3200]);
        let mut bin = [0u8; 400];
        bin[16..18].copy_from_slice(&4000u16.to_be_bytes());
        bin[20..22].copy_from_slice(&20u16.to_be_bytes());
        bin[24..26].copy_from_slice(&5i16.to_be_bytes());
        buf.extend_from_slice(&bin);

        let mut coords: Vec<(i32, i32)> = (10..22)
            .flat_map(|il| (100..112).map(move |xl| (il, xl)))
            .collect();
        // Swap two interior traces that don't land on the 16 evenly spaced probes.
        coords.swap(29, 30);

        for (il, xl) in coords {
            let mut th = [0u8; 240];
            th[188..192].copy_from_slice(&il.to_be_bytes());
            th[192..196].copy_from_slice(&xl.to_be_bytes());
            buf.extend_from_slice(&th);
            for z in 0..20 {
                let v = (il as f32) * 10.0 + (xl as f32) * 0.1 + (z as f32) * 0.001;
                buf.extend_from_slice(&v.to_be_bytes());
            }
        }

        let segy_tmp = std::env::temp_dir().join("seistect_spec_fallback.sgy");
        let sbrk_tmp = std::env::temp_dir().join("seistect_spec_fallback.sbrk");
        std::fs::write(&segy_tmp, &buf).expect("write test SEG-Y");

        let res = import_segy_to_bricked(&segy_tmp, &sbrk_tmp, SegyHeaderMapping::default(), 16)
            .expect("fallback import should succeed");
        assert_eq!(res.volume.survey().n_il(), 12);
        assert_eq!(res.volume.survey().n_xl(), 12);
        // Check the swapped traces landed at their true header locations (il=12, xl=105 & 106).
        let t5 = res.volume.read_trace(2, 5);
        let t6 = res.volume.read_trace(2, 6);
        assert!((t5[3] - (120.0 + 10.5 + 0.003)).abs() < 1e-4, "t5={}", t5[3]);
        assert!((t6[3] - (120.0 + 10.6 + 0.003)).abs() < 1e-4, "t6={}", t6[3]);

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

    #[test]
    fn avx2_ibm_and_ieee_decode_samples_bit_exact_across_all_exponents() {
        // Test all 128 IBM exponents × signs × edge mantissas + odd tail lengths!
        let mut words: Vec<u32> = Vec::new();
        words.push(0x0000_0000);
        words.push(0x8000_0000);
        words.push(0x4100_0000); // signed zero with nonzero exp
        words.push(0xC100_0000); // negative zero with nonzero exp
        for exp in 0u32..128 {
            for &frac in &[0x0000_0001u32, 0x0010_0000, 0x0080_0001, 0x00FF_FFFF] {
                words.push((exp << 24) | frac);
                words.push(0x8000_0000 | (exp << 24) | frac);
            }
        }
        // Keep an odd length (not multiple of 8) to exercise both AVX2 loop + scalar tail
        words.push(0x4212_3456);
        let raw_ibm: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
        let mut decoded = vec![0.0f32; words.len()];
        decode_samples(&raw_ibm, 1, &mut decoded).unwrap();
        for (i, (&w, &got)) in words.iter().zip(decoded.iter()).enumerate() {
            let expected = ibm_to_ieee_f32(w);
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "IBM AVX2 mismatch at idx={i} word=0x{w:08X}: got={got} expected={expected}"
            );
        }

        // Format 5 IEEE BE roundtrip across odd length
        let ieee_vals: Vec<f32> = (0..131).map(|i| (i as f32 - 65.5) * 1.375).collect();
        let raw_ieee: Vec<u8> = ieee_vals.iter().flat_map(|v| v.to_be_bytes()).collect();
        let mut decoded_ieee = vec![0.0f32; ieee_vals.len()];
        decode_samples(&raw_ieee, 5, &mut decoded_ieee).unwrap();
        for (a, b) in ieee_vals.iter().zip(decoded_ieee.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn infer_survey_geometry_recovers_poseidon_rotated_utm_bin_sizes_and_origin() {
        // Synthetic rotated UTM grid matching Poseidon 3D's physical bin sizes:
        // crossline_bin_size (IL step) = 18.75 m, inline_bin_size (XL step) = 12.50 m,
        // coordinate scalar = -100 (centimeter precision in SEG-Y trace headers).
        let origin = [461_234.50f64, 8_489_123.75f64];
        let bin_il_expected = 18.75f64; // crossline_bin_size
        let bin_xl_expected = 12.50f64; // inline_bin_size
        let az_expected_deg = 34.25f64;
        let (sin_a, cos_a) = az_expected_deg.to_radians().sin_cos();

        let il_start = 1000i32;
        let il_step = 2i32;
        let n_il = 16usize;
        let xl_start = 2000i32;
        let xl_step = 1i32;
        let n_xl = 20usize;
        let n_z = 12usize;

        let build_segy = |swap_two: bool| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&vec![b' '; 3200]);
            let mut bin = [0u8; 400];
            bin[16..18].copy_from_slice(&4000u16.to_be_bytes());
            bin[20..22].copy_from_slice(&(n_z as u16).to_be_bytes());
            bin[24..26].copy_from_slice(&5i16.to_be_bytes()); // IEEE float32
            bin[54..56].copy_from_slice(&1i16.to_be_bytes()); // meters
            buf.extend_from_slice(&bin);

            let mut pairs: Vec<(usize, usize)> = (0..n_il)
                .flat_map(|ii| (0..n_xl).map(move |xi| (ii, xi)))
                .collect();
            if swap_two {
                pairs.swap(37, 38);
            }

            for (ii, xi) in pairs {
                let il = il_start + (ii as i32) * il_step;
                let xl = xl_start + (xi as i32) * xl_step;
                let d_il = (ii as f64) * bin_il_expected;
                let d_xl = (xi as f64) * bin_xl_expected;
                let wx = origin[0] + d_xl * cos_a - d_il * sin_a;
                let wy = origin[1] + d_xl * sin_a + d_il * cos_a;
                let sx = (wx * 100.0).round() as i32;
                let sy = (wy * 100.0).round() as i32;

                let mut th = [0u8; 240];
                th[70..72].copy_from_slice(&(-100i16).to_be_bytes()); // divide by 100
                th[88..90].copy_from_slice(&1i16.to_be_bytes()); // length units
                th[180..184].copy_from_slice(&sx.to_be_bytes()); // CDP-X
                th[184..188].copy_from_slice(&sy.to_be_bytes()); // CDP-Y
                th[188..192].copy_from_slice(&il.to_be_bytes());
                th[192..196].copy_from_slice(&xl.to_be_bytes());
                buf.extend_from_slice(&th);
                for z in 0..n_z {
                    let v = ((ii + xi + z) as f32) * 0.01;
                    buf.extend_from_slice(&v.to_be_bytes());
                }
            }
            buf
        };

        // 1. In-memory reader path
        let segy_regular = build_segy(false);
        let mut cursor = Cursor::new(segy_regular.clone());
        let mem_res = load_segy_reader(&mut cursor, "poseidon_syn.sgy".into(), SegyHeaderMapping::default())
            .expect("load rotated UTM SEG-Y");
        let s_mem = mem_res.volume.survey();
        assert!(
            (s_mem.crossline_bin_size as f64 - bin_il_expected).abs() < 1e-3,
            "expected crossline_bin_size={bin_il_expected}, got {}",
            s_mem.crossline_bin_size
        );
        assert!(
            (s_mem.inline_bin_size as f64 - bin_xl_expected).abs() < 1e-3,
            "expected inline_bin_size={bin_xl_expected}, got {}",
            s_mem.inline_bin_size
        );
        assert!(
            (s_mem.origin_xy[0] - origin[0]).abs() < 0.05
                && (s_mem.origin_xy[1] - origin[1]).abs() < 0.05,
            "expected origin={origin:?}, got {:?}",
            s_mem.origin_xy
        );
        assert!(
            (s_mem.azimuth_deg as f64 - az_expected_deg).abs() < 1e-2,
            "expected azimuth={az_expected_deg}, got {}",
            s_mem.azimuth_deg
        );

        // Verify corner world coordinate reconstruction via SurvInfo::grid_to_world
        let corner = s_mem.grid_to_world((n_il - 1) as f32, (n_xl - 1) as f32, 0.0);
        let exp_x = origin[0]
            + ((n_xl - 1) as f64 * bin_xl_expected) * cos_a
            - ((n_il - 1) as f64 * bin_il_expected) * sin_a;
        let exp_y = origin[1]
            + ((n_xl - 1) as f64 * bin_xl_expected) * sin_a
            + ((n_il - 1) as f64 * bin_il_expected) * cos_a;
        assert!(
            (corner[0] - exp_x).abs() < 0.05 && (corner[1] - exp_y).abs() < 0.05,
            "corner mismatch: got {corner:?}, exp [{exp_x}, {exp_y}]"
        );

        // 2. Streaming speculative single-pass path
        let segy_tmp = std::env::temp_dir().join("seistect_poseidon_geom_1pass.sgy");
        let sbrk_tmp = std::env::temp_dir().join("seistect_poseidon_geom_1pass.sbrk");
        std::fs::write(&segy_tmp, &segy_regular).expect("write 1-pass UTM SEG-Y");
        let res1 = import_segy_to_bricked(&segy_tmp, &sbrk_tmp, SegyHeaderMapping::default(), 16)
            .expect("1-pass import");
        let s1 = res1.volume.survey();
        assert!((s1.crossline_bin_size - 18.75).abs() < 1e-3);
        assert!((s1.inline_bin_size - 12.50).abs() < 1e-3);
        assert!((s1.origin_xy[0] - origin[0]).abs() < 0.05);
        assert!((s1.origin_xy[1] - origin[1]).abs() < 0.05);
        assert!((s1.azimuth_deg as f64 - az_expected_deg).abs() < 1e-2);
        let _ = std::fs::remove_file(&segy_tmp);
        let _ = std::fs::remove_file(&sbrk_tmp);

        // 3. Streaming 2-pass mmap path (swapped interior traces force fallback to 2-pass)
        let segy_2pass = build_segy(true);
        let segy_tmp2 = std::env::temp_dir().join("seistect_poseidon_geom_2pass.sgy");
        let sbrk_tmp2 = std::env::temp_dir().join("seistect_poseidon_geom_2pass.sbrk");
        std::fs::write(&segy_tmp2, &segy_2pass).expect("write 2-pass UTM SEG-Y");
        let res2 = import_segy_to_bricked(&segy_tmp2, &sbrk_tmp2, SegyHeaderMapping::default(), 16)
            .expect("2-pass import");
        let s2 = res2.volume.survey();
        assert!((s2.crossline_bin_size - 18.75).abs() < 1e-3);
        assert!((s2.inline_bin_size - 12.50).abs() < 1e-3);
        assert!((s2.origin_xy[0] - origin[0]).abs() < 0.05);
        assert!((s2.origin_xy[1] - origin[1]).abs() < 0.05);
        assert!((s2.azimuth_deg as f64 - az_expected_deg).abs() < 1e-2);
        let _ = std::fs::remove_file(&segy_tmp2);
        let _ = std::fs::remove_file(&sbrk_tmp2);
    }

    #[test]
    fn infer_survey_geometry_source_xy_fallback_and_degenerate_guards() {
        let il_range = RangeStep::new(10, 14, 1);
        let xl_range = RangeStep::new(100, 104, 1);
        let mapping = SegyHeaderMapping::default();

        // Source-X/Y fallback (CDP-X/Y left at 0) with positive scalar = 2
        let mut hdrs_src = Vec::new();
        for ii in 0..5usize {
            for xi in 0..5usize {
                let mut h = [0u8; 240];
                h[70..72].copy_from_slice(&2i16.to_be_bytes()); // positive scalar: multiply by 2
                let sx = 500 + (xi as i32) * 10; // *2 => 20 m XL step (inline_bin_size)
                let sy = 1000 + (ii as i32) * 15; // *2 => 30 m IL step (crossline_bin_size)
                h[72..76].copy_from_slice(&sx.to_be_bytes());
                h[76..80].copy_from_slice(&sy.to_be_bytes());
                h[188..192].copy_from_slice(&(10 + ii as i32).to_be_bytes());
                h[192..196].copy_from_slice(&(100 + xi as i32).to_be_bytes());
                hdrs_src.push(h);
            }
        }
        let slices_src: Vec<&[u8]> = hdrs_src.iter().map(|h| h.as_slice()).collect();
        let g = infer_survey_geometry_from_trace_headers(&slices_src, il_range, xl_range, mapping);
        assert!((g.inline_bin_size - 20.0).abs() < 1e-3);
        assert!((g.crossline_bin_size - 30.0).abs() < 1e-3);
        assert!((g.origin_xy[0] - 1000.0).abs() < 1e-3);
        assert!((g.origin_xy[1] - 2000.0).abs() < 1e-3);

        // Collinear / severely skewed coordinates (angle = 20 deg < 60 deg) -> fallback to default
        let mut hdrs_skew = Vec::new();
        let ang = 20.0f64.to_radians();
        for ii in 0..5usize {
            for xi in 0..5usize {
                let mut h = [0u8; 240];
                let x = (xi as f64) * 25.0 + (ii as f64) * 25.0 * ang.cos();
                let y = (ii as f64) * 25.0 * ang.sin();
                h[180..184].copy_from_slice(&(x.round() as i32).to_be_bytes());
                h[184..188].copy_from_slice(&(y.round() as i32).to_be_bytes());
                h[188..192].copy_from_slice(&(10 + ii as i32).to_be_bytes());
                h[192..196].copy_from_slice(&(100 + xi as i32).to_be_bytes());
                hdrs_skew.push(h);
            }
        }
        let slices_skew: Vec<&[u8]> = hdrs_skew.iter().map(|h| h.as_slice()).collect();
        let g_skew =
            infer_survey_geometry_from_trace_headers(&slices_skew, il_range, xl_range, mapping);
        assert_eq!(g_skew, InferredSurveyGeometry::default());

        // Zero/unpopulated coordinates -> fallback to default
        let mut hdrs_zero = Vec::new();
        for ii in 0..5usize {
            for xi in 0..5usize {
                let mut h = [0u8; 240];
                h[188..192].copy_from_slice(&(10 + ii as i32).to_be_bytes());
                h[192..196].copy_from_slice(&(100 + xi as i32).to_be_bytes());
                hdrs_zero.push(h);
            }
        }
        let slices_zero: Vec<&[u8]> = hdrs_zero.iter().map(|h| h.as_slice()).collect();
        let g_zero =
            infer_survey_geometry_from_trace_headers(&slices_zero, il_range, xl_range, mapping);
        assert_eq!(g_zero, InferredSurveyGeometry::default());
    }
}
