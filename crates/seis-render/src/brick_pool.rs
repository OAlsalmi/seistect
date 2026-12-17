//! Out-of-core GPU `64³` Virtual Brick Pool + 3D Page-Table Indirection Cache.
//!
//! Enables zero-compromise native LOD-0 3D volumetric raymarching for multi-gigabyte seismic
//! surveys (larger than `512³`) within a fixed VRAM budget (e.g. `4×4×4` slots = `~38 MiB`
//! `R16Float`).
//!
//! Each resident slot stores a `68³` padded brick (`64³` logical payload + `2`-voxel overlap
//! apron on all 6 faces). Because a 4-tap Cubic B-Spline kernel at `local ∈ [0, 64)` accesses
//! relative offsets `[-2, +65]`, adding the `+2` apron keeps every single hardware trilinear
//! AND 8-fetch Sigg-Hadwiger tricubic B-spline fetch strictly inside `[0.5, 67.5]` of the
//! resident slot — mathematically guaranteeing **zero cross-slot bleeding** and **zero seams**
//! across brick boundaries.

use std::collections::{HashMap, HashSet};

use half::f16;
use seis_core::{TrcKeyZSampling, VolumeBrick};

/// Logical interior voxels per virtual brick along each axis.
pub const POOL_BRICK_INNER: usize = 64;
/// Overlap apron voxels on every face (`2` guarantees seamless 4-tap Tricubic B-Spline + 1.35-texel gradient).
pub const POOL_APRON: usize = 2;
/// Total padded voxels per GPU pool slot along each axis (`64 + 2*2 = 68`).
pub const POOL_BRICK_PADDED: usize = POOL_BRICK_INNER + 2 * POOL_APRON;
/// Total scalar samples per padded brick (`68³ = 314_432`).
pub const POOL_BRICK_PADDED_LEN: usize =
    POOL_BRICK_PADDED * POOL_BRICK_PADDED * POOL_BRICK_PADDED;

/// Default GPU brick pool slot grid (`4×4×4 = 64` resident bricks, `272³ × 2B ≈ 38.4 MiB` VRAM).
pub const DEFAULT_POOL_SLOT_GRID: [u32; 3] = [4, 4, 4];

/// Single padded `68³` brick upload targeting virtual brick coordinate `[bx, bz, bi]`
/// (`x = crossline`, `y = depth/time z`, `z = inline`).
#[derive(Debug, Clone)]
pub struct PaddedBrickUpload {
    /// Virtual brick grid coordinate `[bx, bz, bi]`.
    pub brick_coord: [u32; 3],
    /// `68 × 68 × 68` row-major floats in GPU texture order `((iz * 68) + iy) * 68 + ix`,
    /// where `ix` = XL, `iy` = Z, `iz` = IL.
    pub padded_f32: Vec<f32>,
}

/// Batch of virtual bricks streamed from CPU / `SEISBRK2` storage to the GPU `VirtualBrickPool`.
#[derive(Debug, Clone)]
pub struct BrickPoolBatch {
    /// Native survey voxel dimensions `[n_xl, n_z, n_il]`.
    pub survey_dims: [usize; 3],
    /// Value scale divisor matching `SeismicRenderer::vol_value_scale` so `clip_min/clip_max`
    /// stay identical between resident virtual bricks and the coarse fallback volume.
    pub value_scale: f32,
    /// Clear existing residency and resize the 3D page table for a new volume/survey.
    pub reset: bool,
    /// Optional custom slot grid (`None` keeps existing or uses `DEFAULT_POOL_SLOT_GRID`).
    pub slot_grid: Option<[u32; 3]>,
    /// Padded `68³` bricks to upload into the pool this frame.
    pub bricks: Vec<PaddedBrickUpload>,
}

#[derive(Debug, Clone, Copy)]
struct ResidentSlot {
    slot_xyz: [u8; 3],
    slot_idx: usize,
    min_val: f32,
    max_val: f32,
}

/// GPU-backed `64³` (padded `68³`) virtual brick pool + `Rgba8Uint` 3D page-table indirection cache.
pub struct VirtualBrickPool {
    slot_grid: [u32; 3],
    pool_tex: wgpu::Texture,
    page_table_tex: wgpu::Texture,
    survey_dims: [usize; 3],
    brick_grid: [u32; 3],
    value_scale: f32,
    resident: HashMap<[u32; 3], ResidentSlot>,
    slot_owner: Vec<Option<[u32; 3]>>,
    slot_last_used: Vec<u64>,
    tick: u64,
}

impl VirtualBrickPool {
    /// Allocate a fixed-VRAM `R16Float` 3D brick pool with `slot_grid` (`[sx, sy, sz]`) slots
    /// and a `Rgba8Uint` 3D page-table texture covering `survey_dims = [n_xl, n_z, n_il]`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_grid: [u32; 3],
        survey_dims: [usize; 3],
        value_scale: f32,
    ) -> Self {
        let sg = [slot_grid[0].max(1), slot_grid[1].max(1), slot_grid[2].max(1)];
        let total_slots = (sg[0] as usize) * (sg[1] as usize) * (sg[2] as usize);
        let pool_w = sg[0] * POOL_BRICK_PADDED as u32;
        let pool_h = sg[1] * POOL_BRICK_PADDED as u32;
        let pool_d = sg[2] * POOL_BRICK_PADDED as u32;

        let pool_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("virtual_brick_pool_r16f"),
            size: wgpu::Extent3d {
                width: pool_w,
                height: pool_h,
                depth_or_array_layers: pool_d,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let sd = [survey_dims[0].max(1), survey_dims[1].max(1), survey_dims[2].max(1)];
        let brick_grid = brick_grid_dims(sd);
        let page_table_tex = create_zeroed_page_table(device, queue, brick_grid);

        Self {
            slot_grid: sg,
            pool_tex,
            page_table_tex,
            survey_dims: sd,
            brick_grid,
            value_scale: if value_scale.is_finite() && value_scale > 0.0 {
                value_scale
            } else {
                1.0
            },
            resident: HashMap::with_capacity(total_slots),
            slot_owner: vec![None; total_slots],
            slot_last_used: vec![0; total_slots],
            tick: 0,
        }
    }

    pub fn pool_texture(&self) -> &wgpu::Texture {
        &self.pool_tex
    }

    pub fn page_table_texture(&self) -> &wgpu::Texture {
        &self.page_table_tex
    }

    pub fn slot_grid(&self) -> [u32; 3] {
        self.slot_grid
    }

    pub fn survey_dims(&self) -> [usize; 3] {
        self.survey_dims
    }

    pub fn brick_grid(&self) -> [u32; 3] {
        self.brick_grid
    }

    pub fn value_scale(&self) -> f32 {
        self.value_scale
    }

    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    pub fn capacity(&self) -> usize {
        self.slot_owner.len()
    }

    pub fn is_resident(&self, brick_coord: [u32; 3]) -> bool {
        self.resident.contains_key(&brick_coord)
    }

    /// Reconfigure residency and page table for a new survey (reuses the fixed `pool_tex` VRAM!).
    /// Returns `true` if `page_table_tex` was recreated (caller must rebuild bind group).
    pub fn reconfigure_survey(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        survey_dims: [usize; 3],
        value_scale: f32,
    ) -> bool {
        let sd = [survey_dims[0].max(1), survey_dims[1].max(1), survey_dims[2].max(1)];
        let new_grid = brick_grid_dims(sd);
        self.survey_dims = sd;
        self.value_scale = if value_scale.is_finite() && value_scale > 0.0 {
            value_scale
        } else {
            1.0
        };
        self.resident.clear();
        self.slot_owner.fill(None);
        self.slot_last_used.fill(0);
        self.tick = 0;

        if new_grid != self.brick_grid {
            self.brick_grid = new_grid;
            self.page_table_tex = create_zeroed_page_table(device, queue, new_grid);
            true
        } else {
            clear_page_table(queue, &self.page_table_tex, self.brick_grid);
            false
        }
    }

    /// Upload a `68³` padded brick into an available or LRU-evicted pool slot and atomically update
    /// the 3D `Rgba8Uint` page table. Returns `(slot_xyz, min_val, max_val)` on success.
    pub fn upload_brick(
        &mut self,
        queue: &wgpu::Queue,
        brick_coord: [u32; 3],
        padded_f32: &[f32],
    ) -> Option<([u8; 3], f32, f32)> {
        if brick_coord[0] >= self.brick_grid[0]
            || brick_coord[1] >= self.brick_grid[1]
            || brick_coord[2] >= self.brick_grid[2]
            || padded_f32.len() != POOL_BRICK_PADDED_LEN
        {
            return None;
        }

        self.tick = self.tick.wrapping_add(1);
        let (slot_idx, slot_xyz) = if let Some(entry) = self.resident.get(&brick_coord) {
            (entry.slot_idx, entry.slot_xyz)
        } else {
            // Prefer an empty slot; otherwise evict least-recently-used slot.
            let chosen = if let Some(free) = self.slot_owner.iter().position(|o| o.is_none()) {
                free
            } else {
                let mut lru_idx = 0usize;
                let mut lru_tick = u64::MAX;
                for (i, &t) in self.slot_last_used.iter().enumerate() {
                    if t < lru_tick {
                        lru_tick = t;
                        lru_idx = i;
                    }
                }
                if let Some(evicted) = self.slot_owner[lru_idx].take() {
                    self.resident.remove(&evicted);
                    write_page_table_entry(queue, &self.page_table_tex, evicted, [0, 0, 0, 0]);
                }
                lru_idx
            };
            let xyz = slot_idx_to_xyz(chosen, self.slot_grid);
            self.slot_owner[chosen] = Some(brick_coord);
            (chosen, xyz)
        };
        self.slot_last_used[slot_idx] = self.tick;

        // Convert padded 68^3 floats to R16Float scaled by 1/value_scale and track inner 64^3 min/max.
        let inv_scale = 1.0 / self.value_scale;
        let mut f16_bits = vec![0u16; POOL_BRICK_PADDED_LEN];
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for iz in 0..POOL_BRICK_PADDED {
            let in_z = iz >= POOL_APRON && iz < POOL_APRON + POOL_BRICK_INNER;
            for iy in 0..POOL_BRICK_PADDED {
                let in_y = iy >= POOL_APRON && iy < POOL_APRON + POOL_BRICK_INNER;
                let row = (iz * POOL_BRICK_PADDED + iy) * POOL_BRICK_PADDED;
                for ix in 0..POOL_BRICK_PADDED {
                    let raw = padded_f32[row + ix];
                    let v = if raw.is_finite() { raw * inv_scale } else { 0.0 };
                    f16_bits[row + ix] = f16::from_f32(v).to_bits();
                    if in_z && in_y && ix >= POOL_APRON && ix < POOL_APRON + POOL_BRICK_INNER {
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                    }
                }
            }
        }
        if !min_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }

        // Write 68^3 f16 block directly into the chosen slot in `pool_tex`.
        let p = POOL_BRICK_PADDED as u32;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.pool_tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: slot_xyz[0] as u32 * p,
                    y: slot_xyz[1] as u32 * p,
                    z: slot_xyz[2] as u32 * p,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_bits),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(p * 2),
                rows_per_image: Some(p),
            },
            wgpu::Extent3d {
                width: p,
                height: p,
                depth_or_array_layers: p,
            },
        );

        // Publish residency in the 3D Rgba8Uint page table (`a = 1` => resident native LOD-0).
        write_page_table_entry(
            queue,
            &self.page_table_tex,
            brick_coord,
            [slot_xyz[0], slot_xyz[1], slot_xyz[2], 1],
        );

        self.resident.insert(
            brick_coord,
            ResidentSlot {
                slot_xyz,
                slot_idx,
                min_val: min_v,
                max_val: max_v,
            },
        );

        Some((slot_xyz, min_v, max_v))
    }

    /// Return stored `(min_val, max_val)` in scaled texture space for a resident brick.
    pub fn brick_range(&self, brick_coord: [u32; 3]) -> Option<(f32, f32)> {
        self.resident.get(&brick_coord).map(|e| (e.min_val, e.max_val))
    }
}

/// Compute 3D virtual brick grid dimensions `[b_xl, b_z, b_il]` for `survey_dims = [n_xl, n_z, n_il]`.
pub fn brick_grid_dims(survey_dims: [usize; 3]) -> [u32; 3] {
    [
        survey_dims[0].max(1).div_ceil(POOL_BRICK_INNER) as u32,
        survey_dims[1].max(1).div_ceil(POOL_BRICK_INNER) as u32,
        survey_dims[2].max(1).div_ceil(POOL_BRICK_INNER) as u32,
    ]
}

fn slot_idx_to_xyz(idx: usize, grid: [u32; 3]) -> [u8; 3] {
    let gx = grid[0].max(1) as usize;
    let gy = grid[1].max(1) as usize;
    let x = idx % gx;
    let y = (idx / gx) % gy;
    let z = idx / (gx * gy);
    [x as u8, y as u8, z as u8]
}

fn create_zeroed_page_table(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    brick_grid: [u32; 3],
) -> wgpu::Texture {
    let w = brick_grid[0].max(1);
    let h = brick_grid[1].max(1);
    let d = brick_grid[2].max(1);
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("virtual_page_table_rgba8u"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: d,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    clear_page_table(queue, &tex, [w, h, d]);
    tex
}

fn clear_page_table(queue: &wgpu::Queue, tex: &wgpu::Texture, brick_grid: [u32; 3]) {
    let w = brick_grid[0].max(1);
    let h = brick_grid[1].max(1);
    let d = brick_grid[2].max(1);
    let zeros = vec![0u8; (w as usize) * (h as usize) * (d as usize) * 4];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &zeros,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: d,
        },
    );
}

fn write_page_table_entry(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    brick_coord: [u32; 3],
    entry: [u8; 4],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d {
                x: brick_coord[0],
                y: brick_coord[1],
                z: brick_coord[2],
            },
            aspect: wgpu::TextureAspect::All,
        },
        &entry,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
}

/// Compute the clamped `TrcKeyZSampling` needed from a `VolumeStore` to populate one `68³`
/// padded virtual brick at `brick_coord = [bx, bz, bi]`, for `survey_dims = [n_xl, n_z, n_il]`.
pub fn padded_brick_sampling(
    survey_dims: [usize; 3],
    brick_coord: [u32; 3],
) -> TrcKeyZSampling {
    let n_xl = survey_dims[0].max(1);
    let n_z = survey_dims[1].max(1);
    let n_il = survey_dims[2].max(1);

    let bx = brick_coord[0] as usize;
    let bz = brick_coord[1] as usize;
    let bi = brick_coord[2] as usize;

    let xl_start = (bx * POOL_BRICK_INNER).saturating_sub(POOL_APRON);
    let xl_end = ((bx + 1) * POOL_BRICK_INNER + POOL_APRON).min(n_xl).max(xl_start + 1);
    let z_start = (bz * POOL_BRICK_INNER).saturating_sub(POOL_APRON);
    let z_end = ((bz + 1) * POOL_BRICK_INNER + POOL_APRON).min(n_z).max(z_start + 1);
    let il_start = (bi * POOL_BRICK_INNER).saturating_sub(POOL_APRON);
    let il_end = ((bi + 1) * POOL_BRICK_INNER + POOL_APRON).min(n_il).max(il_start + 1);

    TrcKeyZSampling {
        il_start,
        il_end,
        xl_start,
        xl_end,
        z_start,
        z_end,
    }
}

/// Pack a sub-brick returned by `VolumeStore::read_brick(sampling)` into an exact `68³` padded
/// float buffer in GPU texture layout (`x = XL`, `y = Z`, `z = IL`), clamping survey boundaries.
pub fn pack_padded_brick_from_roi(
    roi: &VolumeBrick,
    sampling: TrcKeyZSampling,
    brick_coord: [u32; 3],
) -> Vec<f32> {
    let mut out = vec![0.0f32; POOL_BRICK_PADDED_LEN];
    if roi.layout.n_il == 0 || roi.layout.n_xl == 0 || roi.layout.n_z == 0 {
        return out;
    }

    let base_xl = (brick_coord[0] as isize) * (POOL_BRICK_INNER as isize) - (POOL_APRON as isize);
    let base_z = (brick_coord[1] as isize) * (POOL_BRICK_INNER as isize) - (POOL_APRON as isize);
    let base_il = (brick_coord[2] as isize) * (POOL_BRICK_INNER as isize) - (POOL_APRON as isize);

    let max_il = (roi.layout.n_il - 1) as isize;
    let max_xl = (roi.layout.n_xl - 1) as isize;
    let max_z = (roi.layout.n_z - 1) as isize;

    for iz in 0..POOL_BRICK_PADDED {
        let g_il = base_il + iz as isize;
        let loc_il = (g_il - sampling.il_start as isize).clamp(0, max_il) as usize;
        for ix in 0..POOL_BRICK_PADDED {
            let g_xl = base_xl + ix as isize;
            let loc_xl = (g_xl - sampling.xl_start as isize).clamp(0, max_xl) as usize;
            let trace = roi.trace(loc_il, loc_xl);
            for iy in 0..POOL_BRICK_PADDED {
                let g_z = base_z + iy as isize;
                let loc_z = (g_z - sampling.z_start as isize).clamp(0, max_z) as usize;
                let dst = (iz * POOL_BRICK_PADDED + iy) * POOL_BRICK_PADDED + ix;
                out[dst] = trace[loc_z];
            }
        }
    }
    out
}

/// Convenience helper: extract one padded `68³` virtual brick directly from an in-memory `VolumeBrick`.
pub fn extract_padded_brick_from_full(
    full: &VolumeBrick,
    brick_coord: [u32; 3],
) -> Vec<f32> {
    let sampling = TrcKeyZSampling {
        il_start: 0,
        il_end: full.layout.n_il,
        xl_start: 0,
        xl_end: full.layout.n_xl,
        z_start: 0,
        z_end: full.layout.n_z,
    };
    pack_padded_brick_from_roi(full, sampling, brick_coord)
}

/// Select up to `max_count` non-resident virtual bricks intersecting `[crop_min_uvw, crop_max_uvw]`
/// ordered closest-first to `camera_uvw` (all in normalized survey UVW `[xl, z, il]`).
pub fn select_visible_bricks_by_priority(
    survey_dims: [usize; 3],
    crop_min_uvw: [f32; 3],
    crop_max_uvw: [f32; 3],
    camera_uvw: [f32; 3],
    already_resident: &HashSet<[u32; 3]>,
    max_count: usize,
) -> Vec<[u32; 3]> {
    if max_count == 0 {
        return Vec::new();
    }
    let grid = brick_grid_dims(survey_dims);
    let sd = [
        survey_dims[0].max(1) as f32,
        survey_dims[1].max(1) as f32,
        survey_dims[2].max(1) as f32,
    ];

    let bx0 = ((crop_min_uvw[0].clamp(0.0, 1.0) * sd[0]) / POOL_BRICK_INNER as f32).floor() as u32;
    let bx1 = (((crop_max_uvw[0].clamp(0.0, 1.0) * sd[0]) / POOL_BRICK_INNER as f32).ceil() as u32)
        .min(grid[0])
        .max(bx0 + 1);
    let bz0 = ((crop_min_uvw[1].clamp(0.0, 1.0) * sd[1]) / POOL_BRICK_INNER as f32).floor() as u32;
    let bz1 = (((crop_max_uvw[1].clamp(0.0, 1.0) * sd[1]) / POOL_BRICK_INNER as f32).ceil() as u32)
        .min(grid[1])
        .max(bz0 + 1);
    let bi0 = ((crop_min_uvw[2].clamp(0.0, 1.0) * sd[2]) / POOL_BRICK_INNER as f32).floor() as u32;
    let bi1 = (((crop_max_uvw[2].clamp(0.0, 1.0) * sd[2]) / POOL_BRICK_INNER as f32).ceil() as u32)
        .min(grid[2])
        .max(bi0 + 1);

    let mut candidates: Vec<([u32; 3], f32)> = Vec::new();
    for bi in bi0..bi1.min(grid[2]) {
        for bz in bz0..bz1.min(grid[1]) {
            for bx in bx0..bx1.min(grid[0]) {
                let coord = [bx, bz, bi];
                if already_resident.contains(&coord) {
                    continue;
                }
                let cx = ((bx as f32 + 0.5) * POOL_BRICK_INNER as f32 / sd[0]).min(1.0);
                let cy = ((bz as f32 + 0.5) * POOL_BRICK_INNER as f32 / sd[1]).min(1.0);
                let cz = ((bi as f32 + 0.5) * POOL_BRICK_INNER as f32 / sd[2]).min(1.0);
                let dx = cx - camera_uvw[0];
                let dy = cy - camera_uvw[1];
                let dz = cz - camera_uvw[2];
                candidates.push((coord, dx * dx + dy * dy + dz * dz));
            }
        }
    }
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    candidates
        .into_iter()
        .take(max_count)
        .map(|(c, _)| c)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_apron_matches_identically_across_adjacent_brick_seam() {
        // 128 x 64 x 64 volume with smooth linear ramp so every voxel has a unique coordinate value.
        let n_il = 64;
        let n_xl = 128;
        let n_z = 64;
        let mut full = VolumeBrick::zeros(n_il, n_xl, n_z);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let trc = full.trace_mut(il, xl);
                for z in 0..n_z {
                    trc[z] = (xl as f32) * 100.0 + (z as f32) * 1.0 + (il as f32) * 0.01;
                }
            }
        }

        // Extract left brick [0,0,0] and right brick [1,0,0] across the XL=64 seam.
        let b0 = extract_padded_brick_from_full(&full, [0, 0, 0]);
        let b1 = extract_padded_brick_from_full(&full, [1, 0, 0]);

        // Verify all 4 shared overlap layers around XL = 62, 63, 64, 65 match BIT-FOR-BIT!
        for iz in POOL_APRON..(POOL_APRON + 8) {
            for iy in POOL_APRON..(POOL_APRON + 8) {
                for overlap in 0..(2 * POOL_APRON) {
                    // In b0, XL=62..65 sit at padded ix = 64..67
                    let ix0 = POOL_BRICK_INNER + overlap;
                    // In b1, XL=62..65 sit at padded ix = 0..3
                    let ix1 = overlap;
                    let v0 = b0[(iz * POOL_BRICK_PADDED + iy) * POOL_BRICK_PADDED + ix0];
                    let v1 = b1[(iz * POOL_BRICK_PADDED + iy) * POOL_BRICK_PADDED + ix1];
                    assert_eq!(
                        v0, v1,
                        "Seamless 4-voxel tricubic overlap broken at overlap={overlap}"
                    );
                }
            }
        }
    }

    #[test]
    fn priority_selector_orders_closest_visible_bricks_first() {
        let dims = [256, 128, 256]; // 4 x 2 x 4 = 32 bricks
        let mut resident = HashSet::new();
        resident.insert([0, 0, 0]);

        let picked = select_visible_bricks_by_priority(
            dims,
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.05, 0.05, 0.05],
            &resident,
            4,
        );
        assert!(!picked.contains(&[0, 0, 0]), "Already resident brick skipped");
        assert_eq!(picked.len(), 3, "Only 3 remaining bricks inside crop [0..0.5]^3");
        // All selected bricks must be strictly within bx<2, bz<1, bi<2
        for [bx, bz, bi] in &picked {
            assert!(*bx < 2 && *bz < 1 && *bi < 2);
        }
    }
}
