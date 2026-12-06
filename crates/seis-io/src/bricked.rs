use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;
use seis_core::{RangeStep, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling, VolumeBrick, ZDomain, ZRange};
use thiserror::Error;

use crate::volume::{VolumeStats, VolumeStore};

const MAGIC: &[u8; 8] = b"SEISBRK1";
pub const DEFAULT_BRICK_DIM: usize = 64;

#[derive(Debug, Error)]
pub enum BrickedError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid .sbrk bricked volume header: {0}")]
    InvalidFormat(String),
}

/// Out-of-core memory-mapped 64^3 bricked seismic volume store (modern CBVS replacement).
///
/// Stores the 3D volume as contiguous `(B x B x B)` `f32` bricks on disk so Inline,
/// Crossline, and Z-Slice accesses all achieve O(1) brick lookup with uniform speed.
pub struct BrickedVolume {
    survey: SurvInfo,
    stats: VolumeStats,
    brick_dim: usize,
    bricks_xl: usize,
    bricks_z: usize,
    data_offset: usize,
    mmap: Mmap,
}

impl BrickedVolume {
    /// Convert any `VolumeStore` into a memory-mappable `.sbrk` bricked volume file on disk.
    pub fn write_from_store(
        path: impl AsRef<Path>,
        store: &dyn VolumeStore,
        brick_dim: usize,
    ) -> Result<(), BrickedError> {
        let b = brick_dim.clamp(16, 128);
        let s = store.survey();
        let stats = store.stats();

        let bricks_il = s.n_il().div_ceil(b);
        let bricks_xl = s.n_xl().div_ceil(b);
        let bricks_z = s.n_z().div_ceil(b);

        let name_bytes = s.name.as_bytes();
        let mut header = Vec::with_capacity(256);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&(b as u32).to_le_bytes());
        header.extend_from_slice(&s.inline.start.to_le_bytes());
        header.extend_from_slice(&s.inline.stop.to_le_bytes());
        header.extend_from_slice(&s.inline.step.to_le_bytes());
        header.extend_from_slice(&s.crossline.start.to_le_bytes());
        header.extend_from_slice(&s.crossline.stop.to_le_bytes());
        header.extend_from_slice(&s.crossline.step.to_le_bytes());
        header.extend_from_slice(&s.z.start.to_le_bytes());
        header.extend_from_slice(&s.z.step.to_le_bytes());
        header.extend_from_slice(&(s.z.count as u32).to_le_bytes());
        let dom_code: u32 = match s.z_domain {
            ZDomain::TimeMs => 0,
            ZDomain::DepthMeters => 1,
            ZDomain::DepthFeet => 2,
        };
        header.extend_from_slice(&dom_code.to_le_bytes());
        header.extend_from_slice(&s.origin_xy[0].to_le_bytes());
        header.extend_from_slice(&s.origin_xy[1].to_le_bytes());
        header.extend_from_slice(&s.inline_bin_size.to_le_bytes());
        header.extend_from_slice(&s.crossline_bin_size.to_le_bytes());
        header.extend_from_slice(&s.azimuth_deg.to_le_bytes());
        header.extend_from_slice(&stats.min.to_le_bytes());
        header.extend_from_slice(&stats.max.to_le_bytes());
        header.extend_from_slice(&stats.rms.to_le_bytes());
        header.extend_from_slice(&stats.p98_abs.to_le_bytes());
        header.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        header.extend_from_slice(name_bytes);

        // Pad header to 64-byte alignment so f32 brick slices are cleanly aligned in mmap.
        let aligned_len = header.len().div_ceil(64) * 64;
        header.resize(aligned_len, 0);

        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&header)?;

        let brick_elems = b * b * b;
        let mut brick_buf = vec![0.0f32; brick_elems];

        for bi in 0..bricks_il {
            let il0 = bi * b;
            let il1 = (il0 + b).min(s.n_il());
            for bx in 0..bricks_xl {
                let xl0 = bx * b;
                let xl1 = (xl0 + b).min(s.n_xl());
                for bz in 0..bricks_z {
                    let z0 = bz * b;
                    let z1 = (z0 + b).min(s.n_z());
                    let sub = store.read_brick(TrcKeyZSampling {
                        il_start: il0,
                        il_end: il1,
                        xl_start: xl0,
                        xl_end: xl1,
                        z_start: z0,
                        z_end: z1,
                    });
                    brick_buf.fill(0.0);
                    let ni = il1 - il0;
                    let nx = xl1 - xl0;
                    let nz = z1 - z0;
                    for i in 0..ni {
                        for x in 0..nx {
                            let dst_off = (i * b + x) * b;
                            brick_buf[dst_off..dst_off + nz].copy_from_slice(sub.trace(i, x));
                        }
                    }
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            brick_buf.as_ptr() as *const u8,
                            brick_buf.len() * std::mem::size_of::<f32>(),
                        )
                    };
                    writer.write_all(bytes)?;
                }
            }
        }
        writer.flush()?;
        Ok(())
    }

    /// Open an existing `.sbrk` bricked volume via zero-copy OS memory mapping.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BrickedError> {
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of immutable bricked seismic volume file.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 100 || &mmap[0..8] != MAGIC {
            return Err(BrickedError::InvalidFormat("bad magic bytes".into()));
        }

        let mut cur = 8usize;
        let read_u32 = |c: &mut usize| -> u32 {
            let v = u32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            v
        };
        let read_i32 = |c: &mut usize| -> i32 {
            let v = i32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            v
        };
        let read_f32 = |c: &mut usize| -> f32 {
            let v = f32::from_le_bytes(mmap[*c..*c + 4].try_into().unwrap());
            *c += 4;
            v
        };
        let read_f64 = |c: &mut usize| -> f64 {
            let v = f64::from_le_bytes(mmap[*c..*c + 8].try_into().unwrap());
            *c += 8;
            v
        };

        let brick_dim = read_u32(&mut cur) as usize;
        if !(16..=128).contains(&brick_dim) {
            return Err(BrickedError::InvalidFormat("invalid brick_dim".into()));
        }
        let il_start = read_i32(&mut cur);
        let il_stop = read_i32(&mut cur);
        let il_step = read_i32(&mut cur);
        let xl_start = read_i32(&mut cur);
        let xl_stop = read_i32(&mut cur);
        let xl_step = read_i32(&mut cur);
        let z_start = read_f32(&mut cur);
        let z_step = read_f32(&mut cur);
        let z_count = read_u32(&mut cur) as usize;
        let dom_code = read_u32(&mut cur);
        let z_domain = match dom_code {
            1 => ZDomain::DepthMeters,
            2 => ZDomain::DepthFeet,
            _ => ZDomain::TimeMs,
        };
        let ox = read_f64(&mut cur);
        let oy = read_f64(&mut cur);
        let il_bin = read_f32(&mut cur);
        let xl_bin = read_f32(&mut cur);
        let az = read_f32(&mut cur);
        let stats = VolumeStats {
            min: read_f32(&mut cur),
            max: read_f32(&mut cur),
            rms: read_f32(&mut cur),
            p98_abs: read_f32(&mut cur),
        };
        let name_len = read_u32(&mut cur) as usize;
        if cur + name_len > mmap.len() {
            return Err(BrickedError::InvalidFormat("truncated survey name".into()));
        }
        let name = String::from_utf8_lossy(&mmap[cur..cur + name_len]).into_owned();
        cur += name_len;
        let data_offset = cur.div_ceil(64) * 64;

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

        let bricks_il = survey.n_il().div_ceil(brick_dim);
        let bricks_xl = survey.n_xl().div_ceil(brick_dim);
        let bricks_z = survey.n_z().div_ceil(brick_dim);
        let expected_bytes =
            data_offset + bricks_il * bricks_xl * bricks_z * brick_dim * brick_dim * brick_dim * 4;
        if mmap.len() < expected_bytes {
            return Err(BrickedError::InvalidFormat(format!(
                "file truncated: got {} bytes, expected >= {expected_bytes}",
                mmap.len()
            )));
        }

        Ok(Self {
            survey,
            stats,
            brick_dim,
            bricks_xl,
            bricks_z,
            data_offset,
            mmap,
        })
    }

    pub fn brick_dim(&self) -> usize {
        self.brick_dim
    }

    #[inline]
    fn sample_unchecked(&self, il: usize, xl: usize, z: usize) -> f32 {
        let b = self.brick_dim;
        let bi = il / b;
        let bx = xl / b;
        let bz = z / b;
        let li = il % b;
        let lx = xl % b;
        let lz = z % b;

        let brick_idx = (bi * self.bricks_xl + bx) * self.bricks_z + bz;
        let brick_elems = b * b * b;
        let elem = brick_idx * brick_elems + (li * b + lx) * b + lz;
        let byte_off = self.data_offset + elem * 4;
        f32::from_le_bytes(self.mmap[byte_off..byte_off + 4].try_into().unwrap())
    }
}

impl VolumeStore for BrickedVolume {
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
        let mut data = vec![0.0f32; n_il * n_xl * n_z];

        data.par_chunks_mut(n_xl * n_z)
            .enumerate()
            .for_each(|(il, plane)| {
                let g_il = sampling.il_start + il;
                for xl in 0..n_xl {
                    let g_xl = sampling.xl_start + xl;
                    let trc = &mut plane[xl * n_z..(xl + 1) * n_z];
                    for (z, dst) in trc.iter_mut().enumerate() {
                        *dst = self.sample_unchecked(g_il, g_xl, sampling.z_start + z);
                    }
                }
            });

        VolumeBrick::from_vec(n_il, n_xl, n_z, data)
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
                            *dst = self.sample_unchecked(il, xl, z);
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
                            *dst = self.sample_unchecked(il, xl, z);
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
                            *dst = self.sample_unchecked(il, xl, z);
                        }
                    });
                SliceData::new(axis, z, width, height, values)
            }
        }
    }

    fn read_trace(&self, il: usize, xl: usize) -> Vec<f32> {
        let il = self.survey.inline.clamp_index(il);
        let xl = self.survey.crossline.clamp_index(xl);
        (0..self.survey.n_z())
            .map(|z| self.sample_unchecked(il, xl, z))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{SyntheticConfig, generate_synthetic_volume};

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
        assert_eq!(mmap_vol.survey().n_il(), 37);
        assert_eq!(mmap_vol.survey().n_xl(), 41);
        assert_eq!(mmap_vol.survey().n_z(), 75);

        for axis in [SliceAxis::Inline, SliceAxis::Crossline, SliceAxis::ZSlice] {
            let a = vol.read_slice(axis, 19);
            let b = mmap_vol.read_slice(axis, 19);
            assert_eq!(a.values, b.values, "mismatch on {axis:?}");
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
