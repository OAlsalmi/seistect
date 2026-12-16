use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use seis_core::{RangeStep, SurvInfo, VolumeBrick, ZDomain, ZRange};
use thiserror::Error;

use crate::volume::{InMemoryVolume, VolumeStore};

#[derive(Debug, Error)]
pub enum SegyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("File is too small to be a valid SEG-Y file (need >= 3600 bytes)")]
    FileTooSmall,
    #[error("Unsupported SEG-Y sample format code: {0}")]
    UnsupportedFormat(i16),
    #[error("Invalid SEG-Y header: {0}")]
    InvalidHeader(String),
    #[error("No traces found in SEG-Y file")]
    NoTraces,
}

/// Configurable byte offsets (1-based, per SEG-Y Rev 1 specification) for trace headers.
#[derive(Debug, Clone, Copy)]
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

    let bytes_per_sample = match sample_format {
        1 | 2 | 5 => 4usize,
        3 => 2usize,
        _ => return Err(SegyError::UnsupportedFormat(sample_format)),
    };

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
    let payload_bytes = file_len.saturating_sub(header_bytes) as usize;
    let trace_count = payload_bytes / trace_stride;

    if trace_count == 0 {
        return Err(SegyError::NoTraces);
    }

    let il_off = mapping.inline_byte.saturating_sub(1);
    let xl_off = mapping.crossline_byte.saturating_sub(1);

    let mut hdr_buf = [0u8; 240];
    let mut raw_samples = vec![0u8; trace_data_bytes];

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

        let il = if il_off + 4 <= 240 {
            read_be_i32(&hdr_buf, il_off)
        } else {
            1
        };
        let xl = if xl_off + 4 <= 240 {
            read_be_i32(&hdr_buf, xl_off)
        } else {
            (idx as i32) + 1
        };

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

    let il_map: HashMap<i32, usize> = il_vals
        .iter()
        .filter_map(|&v| il_range.index_of(v).map(|i| (v, i)))
        .collect();
    let xl_map: HashMap<i32, usize> = xl_vals
        .iter()
        .filter_map(|&v| xl_range.index_of(v).map(|i| (v, i)))
        .collect();

    let dt_ms = if sample_interval_us > 0 {
        sample_interval_us as f32 / 1000.0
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
            "Inferred 3D grid {}x{}x{} exceeds safe RAM import limit — check Inline/Crossline byte offsets (current IL={}, XL={})",
            survey.n_il(),
            survey.n_xl(),
            survey.n_z(),
            mapping.inline_byte,
            mapping.crossline_byte,
        )));
    }

    let mut brick = VolumeBrick::zeros(survey.n_il(), survey.n_xl(), survey.n_z());
    for (il, xl, samples) in raw_traces {
        if let (Some(&i_idx), Some(&x_idx)) = (il_map.get(&il), xl_map.get(&xl)) {
            brick.trace_mut(i_idx, x_idx).copy_from_slice(&samples);
        }
    }

    let volume = InMemoryVolume::new(survey, brick);
    Ok(SegyImportResult {
        textual_header,
        binary_header,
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
}
