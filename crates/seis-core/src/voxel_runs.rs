use std::io;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::CowVec;

/// A single Run-Length Encoded (RLE) vertical Z-span `[il, xl, z_start, z_len]`.
///
/// Represents the `z_len` contiguous voxels `(il, xl, z_start .. z_start + z_len)`.
/// For salt bodies, channels, and gas anomalies (typically 10–100+ vertical samples thick),
/// vertical RLE reduces RAM and binary storage by **10×–60×** compared to `Vec<[u32; 3]>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoxelRun {
    pub il: u32,
    pub xl: u32,
    pub z_start: u32,
    pub z_len: u32,
}

impl VoxelRun {
    #[inline]
    pub const fn new(il: u32, xl: u32, z_start: u32, z_len: u32) -> Self {
        Self {
            il,
            xl,
            z_start,
            z_len,
        }
    }

    #[inline]
    pub const fn z_end(&self) -> u32 {
        self.z_start.saturating_add(self.z_len)
    }
}

/// Magic header for compact little-endian binary geobody RLE files (`interp/geobodies/*.rle`).
const RLE_MAGIC: &[u8; 4] = b"SGB1";

/// Copy-on-Write, Run-Length Encoded 3D voxel set for [`Geobody3D`].
///
/// Internally stores sorted, merged vertical Z-runs in a [`CowVec<VoxelRun>`], combining:
/// - **10×–60× compression** over raw `Vec<[u32; 3]>` in RAM and on disk.
/// - **O(1) Copy-on-Write (`Arc`) cloning** across Undo snapshots and background worker views.
/// - **Zero-allocation iteration** over `[u32; 3]` voxels (`for [il, xl, z] in &gb.voxels`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VoxelRuns {
    runs: CowVec<VoxelRun>,
    total_voxels: usize,
}

impl VoxelRuns {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compress an arbitrary list of `[il, xl, z]` voxels into sorted, deduplicated vertical runs.
    pub fn from_voxels(mut voxels: Vec<[u32; 3]>) -> Self {
        if voxels.is_empty() {
            return Self::new();
        }
        voxels.sort_unstable_by_key(|&[il, xl, z]| (il, xl, z));
        voxels.dedup();
        let mut runs: Vec<VoxelRun> = Vec::with_capacity((voxels.len() / 8).max(16));
        let mut iter = voxels.into_iter();
        let first = iter.next().unwrap();
        let mut cur = VoxelRun::new(first[0], first[1], first[2], 1);
        let mut total = 1usize;
        for [il, xl, z] in iter {
            if il == cur.il && xl == cur.xl && z == cur.z_end() {
                cur.z_len += 1;
            } else {
                runs.push(cur);
                cur = VoxelRun::new(il, xl, z, 1);
            }
            total += 1;
        }
        runs.push(cur);
        Self {
            runs: CowVec::from(runs),
            total_voxels: total,
        }
    }

    /// Construct directly from pre-built runs.
    pub fn from_runs(runs: Vec<VoxelRun>) -> Self {
        let total_voxels = runs.iter().map(|r| r.z_len as usize).sum();
        Self {
            runs: CowVec::from(runs),
            total_voxels,
        }
    }

    /// Total number of discrete voxels represented by all runs (O(1)).
    #[inline]
    pub fn len(&self) -> usize {
        self.total_voxels
    }

    /// Number of compressed vertical runs (typically 10×–60× smaller than `len()`).
    #[inline]
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_voxels == 0
    }

    #[inline]
    pub fn runs(&self) -> &[VoxelRun] {
        self.runs.as_slice()
    }

    /// Append a single voxel, coalescing into the trailing run if vertically contiguous.
    #[inline]
    pub fn push(&mut self, v: [u32; 3]) {
        let [il, xl, z] = v;
        let vec = self.runs.make_mut();
        if let Some(last) = vec.last_mut()
            && last.il == il
            && last.xl == xl
            && z == last.z_end()
        {
            last.z_len += 1;
        } else {
            vec.push(VoxelRun::new(il, xl, z, 1));
        }
        self.total_voxels += 1;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.runs.clear();
        self.total_voxels = 0;
    }

    /// Zero-allocation iterator yielding every discrete `[il, xl, z]` voxel.
    #[inline]
    pub fn iter(&self) -> VoxelRunsIter<'_> {
        VoxelRunsIter {
            runs: self.runs.as_slice(),
            run_idx: 0,
            z_off: 0,
            remaining: self.total_voxels,
        }
    }

    /// Translate every voxel by `(d_il, d_xl, d_z)` in **O(run_count)** without expanding runs.
    pub fn translate(&mut self, d_il: u32, d_xl: u32, d_z: u32) {
        if (d_il | d_xl | d_z) == 0 || self.is_empty() {
            return;
        }
        for r in self.runs.as_mut_slice() {
            r.il = r.il.saturating_add(d_il);
            r.xl = r.xl.saturating_add(d_xl);
            r.z_start = r.z_start.saturating_add(d_z);
        }
    }

    /// Lift coordinates from a strided reconstruction grid back to full survey indices,
    /// preserving run compression (scales `il`, `xl`, and `z` cleanly).
    pub fn lift_strided(&mut self, strides: [usize; 3], max_idx: [u32; 3]) {
        let [si, sx, sz] = [strides[0] as u32, strides[1] as u32, strides[2] as u32];
        if self.is_empty() || (si == 1 && sx == 1 && sz == 1) {
            return;
        }
        if sz == 1 {
            // Vertical continuity is preserved — update runs in-place in O(run_count)!
            for r in self.runs.as_mut_slice() {
                r.il = r.il.saturating_mul(si).min(max_idx[0]);
                r.xl = r.xl.saturating_mul(sx).min(max_idx[1]);
                r.z_start = r.z_start.min(max_idx[2]);
                let max_len = max_idx[2].saturating_sub(r.z_start).saturating_add(1);
                r.z_len = r.z_len.min(max_len);
            }
            self.total_voxels = self.runs.iter().map(|r| r.z_len as usize).sum();
        } else {
            // Vertical striding breaks z-adjacency; map each voxel and re-pack cleanly.
            let mapped: Vec<[u32; 3]> = self
                .iter()
                .map(|[i, x, z]| {
                    [
                        i.saturating_mul(si).min(max_idx[0]),
                        x.saturating_mul(sx).min(max_idx[1]),
                        z.saturating_mul(sz).min(max_idx[2]),
                    ]
                })
                .collect();
            *self = Self::from_voxels(mapped);
        }
    }

    /// Returns `true` if `self` and `other` share the exact same underlying `CowVec` allocation.
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        self.runs.ptr_eq(&other.runs)
    }

    /// Serialize runs into a compact little-endian binary blob (`"SGB1"` + `u32` count + runs).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let runs = self.runs.as_slice();
        let mut out = Vec::with_capacity(8 + runs.len() * 16);
        out.extend_from_slice(RLE_MAGIC);
        out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
        for r in runs {
            out.extend_from_slice(&r.il.to_le_bytes());
            out.extend_from_slice(&r.xl.to_le_bytes());
            out.extend_from_slice(&r.z_start.to_le_bytes());
            out.extend_from_slice(&r.z_len.to_le_bytes());
        }
        out
    }

    /// Deserialize runs from a binary blob produced by [`Self::to_le_bytes`].
    pub fn from_le_bytes(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() < 8 || &bytes[0..4] != RLE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid SGB1 geobody RLE header",
            ));
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let expected_len = 8usize
            .checked_add(count.saturating_mul(16))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "RLE size overflow"))?;
        if bytes.len() < expected_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated SGB1 geobody RLE payload",
            ));
        }
        let mut runs = Vec::with_capacity(count);
        let mut off = 8;
        for _ in 0..count {
            let il = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let xl = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            let z_start = u32::from_le_bytes(bytes[off + 8..off + 12].try_into().unwrap());
            let z_len = u32::from_le_bytes(bytes[off + 12..off + 16].try_into().unwrap());
            if z_len > 0 {
                runs.push(VoxelRun::new(il, xl, z_start, z_len));
            }
            off += 16;
        }
        Ok(Self::from_runs(runs))
    }
}

impl From<Vec<[u32; 3]>> for VoxelRuns {
    #[inline]
    fn from(voxels: Vec<[u32; 3]>) -> Self {
        Self::from_voxels(voxels)
    }
}

impl FromIterator<[u32; 3]> for VoxelRuns {
    fn from_iter<I: IntoIterator<Item = [u32; 3]>>(iter: I) -> Self {
        Self::from_voxels(iter.into_iter().collect())
    }
}

/// Zero-allocation voxel iterator over [`VoxelRuns`].
#[derive(Debug, Clone)]
pub struct VoxelRunsIter<'a> {
    runs: &'a [VoxelRun],
    run_idx: usize,
    z_off: u32,
    remaining: usize,
}

impl<'a> Iterator for VoxelRunsIter<'a> {
    type Item = [u32; 3];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.run_idx < self.runs.len() {
            let r = self.runs[self.run_idx];
            if self.z_off < r.z_len {
                let v = [r.il, r.xl, r.z_start + self.z_off];
                self.z_off += 1;
                self.remaining = self.remaining.saturating_sub(1);
                return Some(v);
            }
            self.run_idx += 1;
            self.z_off = 0;
        }
        None
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for VoxelRunsIter<'a> {}

impl<'a> IntoIterator for &'a VoxelRuns {
    type Item = [u32; 3];
    type IntoIter = VoxelRunsIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Compact serde format: serializes as `{"runs": [[il, xl, z_start, z_len], ...]}` and
/// seamlessly deserializes BOTH the new RLE format and legacy `[[il, xl, z], ...]` arrays.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum VoxelRunsSerde {
    Rle { runs: Vec<[u32; 4]> },
    Legacy(Vec<[u32; 3]>),
}

impl Serialize for VoxelRuns {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let runs: Vec<[u32; 4]> = self
            .runs
            .iter()
            .map(|r| [r.il, r.xl, r.z_start, r.z_len])
            .collect();
        VoxelRunsSerde::Rle { runs }.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for VoxelRuns {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match VoxelRunsSerde::deserialize(deserializer)? {
            VoxelRunsSerde::Rle { runs } => Ok(Self::from_runs(
                runs.into_iter()
                    .filter(|r| r[3] > 0)
                    .map(|r| VoxelRun::new(r[0], r[1], r[2], r[3]))
                    .collect(),
            )),
            VoxelRunsSerde::Legacy(voxels) => Ok(Self::from_voxels(voxels)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_compresses_vertical_columns_and_roundtrips_binary_and_json() {
        let mut raw = Vec::new();
        for il in 10..20u32 {
            for xl in 30..40u32 {
                for z in 50..130u32 {
                    raw.push([il, xl, z]);
                }
            }
        }
        let vr = VoxelRuns::from_voxels(raw.clone());
        assert_eq!(vr.len(), 8_000);
        assert_eq!(vr.run_count(), 100); // 80x fewer entries!

        // Binary roundtrip
        let bytes = vr.to_le_bytes();
        assert_eq!(bytes.len(), 8 + 100 * 16); // 1,608 B vs 96,000 B raw!
        let decoded = VoxelRuns::from_le_bytes(&bytes).unwrap();
        assert_eq!(decoded, vr);
        let expanded: Vec<[u32; 3]> = decoded.iter().collect();
        assert_eq!(expanded, raw);

        // JSON RLE roundtrip
        let json = serde_json::to_string(&vr).unwrap();
        let from_rle: VoxelRuns = serde_json::from_str(&json).unwrap();
        assert_eq!(from_rle, vr);

        // Legacy JSON `[[il, xl, z], ...]` compatibility
        let legacy_json = serde_json::to_string(&vec![[1u32, 2, 10], [1, 2, 11], [1, 2, 12]]).unwrap();
        let from_legacy: VoxelRuns = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(from_legacy.len(), 3);
        assert_eq!(from_legacy.run_count(), 1);
    }

    #[test]
    fn rle_translate_and_cow_sharing() {
        let a = VoxelRuns::from_voxels(vec![[1, 2, 10], [1, 2, 11], [1, 2, 12]]);
        let mut b = a.clone();
        assert!(a.ptr_eq(&b));
        b.translate(5, 10, 20);
        assert!(!a.ptr_eq(&b));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![[1, 2, 10], [1, 2, 11], [1, 2, 12]]);
        assert_eq!(b.iter().collect::<Vec<_>>(), vec![[6, 12, 30], [6, 12, 31], [6, 12, 32]]);
    }
}
