use std::time::Instant;

use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, VolumeBrick};

use crate::brick_pool::BrickPoolBatch;
use crate::renderer::{
    ExtraSliceUpload, LineVertex, MeshVertex, RenderFrameParams, SeismicRenderer,
};

const MAX_CACHED_OUTPUT_TEXTURES: usize = 4;

/// Standalone headless `wgpu` 3D seismic renderer that renders directly to `Bgra8Unorm`
/// (native pixel layout for GPUI's `RenderImage` with zero CPU channel-swapping!).
pub struct HeadlessSeismicRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: SeismicRenderer,
    /// Small LRU pool of output BGRA textures (eliminates texture churn on preview <-> full-res flips).
    output_tex_cache: Vec<(u32, u32, wgpu::Texture, wgpu::TextureView)>,
    staging_buf: Option<wgpu::Buffer>,
    staging_capacity_bytes: u64,
}

impl HeadlessSeismicRenderer {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        })
        .map_err(|e| format!("Failed to find wgpu GPU or software adapter: {e}"))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("seistect_gpui_wgpu_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("Failed to create wgpu device: {e}"))?;

        // Bgra8Unorm matches GPUI RenderImage pixel order directly (zero R/B swap!).
        let renderer = SeismicRenderer::new(&device, &queue, wgpu::TextureFormat::Bgra8Unorm);

        Ok(Self {
            device,
            queue,
            renderer,
            output_tex_cache: Vec::new(),
            staging_buf: None,
            staging_capacity_bytes: 0,
        })
    }

    pub fn update_luts(&mut self, primary: &ColorMapper, overlay: &ColorMapper) {
        self.renderer.update_luts(&self.queue, primary, overlay);
    }

    pub fn upload_slice(
        &mut self,
        axis: SliceAxis,
        primary: &SliceData,
        overlay: Option<&SliceData>,
    ) {
        self.renderer
            .upload_slice(&self.device, &self.queue, axis, primary, overlay);
    }

    pub fn sync_extra_slices(
        &mut self,
        survey: &SurvInfo,
        z_exaggeration: f32,
        uploads: &[ExtraSliceUpload],
    ) {
        self.renderer.sync_extra_slices(
            &self.device,
            &self.queue,
            survey,
            z_exaggeration,
            uploads,
        );
    }

    pub fn upload_volume_3d(&mut self, brick: &VolumeBrick) {
        self.renderer
            .upload_volume_3d(&self.device, &self.queue, brick);
    }

    pub fn upload_volume_3d_subregion(
        &mut self,
        brick: &VolumeBrick,
        tex_min: [f32; 3],
        tex_max: [f32; 3],
    ) {
        self.renderer
            .upload_volume_3d_subregion(&self.device, &self.queue, brick, tex_min, tex_max);
    }

    pub fn upload_brick_pool_batch(&mut self, batch: &BrickPoolBatch) {
        self.renderer
            .upload_brick_pool_batch(&self.device, &self.queue, batch);
    }

    pub fn clear_brick_pool(&mut self) {
        self.renderer.clear_brick_pool(&self.device);
    }

    pub fn brick_pool_resident_count(&self) -> usize {
        self.renderer.brick_pool_resident_count()
    }

    pub fn upload_interp_geometry(
        &mut self,
        mesh_verts: &[MeshVertex],
        mesh_indices: &[u32],
        line_verts: &[LineVertex],
    ) {
        self.renderer.upload_interp_geometry(
            &self.device,
            &self.queue,
            mesh_verts,
            mesh_indices,
            line_verts,
        );
    }

    pub fn upload_slice_interp_geometry(
        &mut self,
        mesh_verts: &[MeshVertex],
        mesh_indices: &[u32],
        line_verts: &[LineVertex],
    ) {
        self.renderer.upload_slice_interp_geometry(
            &self.device,
            &self.queue,
            mesh_verts,
            mesh_indices,
            line_verts,
        );
    }

    pub fn update_geometry(
        &mut self,
        survey: &SurvInfo,
        il_idx: usize,
        xl_idx: usize,
        z_idx: usize,
        z_exaggeration: f32,
    ) {
        self.renderer.update_geometry(
            &self.queue,
            survey,
            il_idx,
            xl_idx,
            z_idx,
            z_exaggeration,
        );
    }

    /// Render the full depth-tested 3D seismic scene + optional raymarched volume and return
    /// tightly-packed `BGRA8` pixels (`w * h * 4` bytes) + render time in ms.
    ///
    /// Renders at exact unpadded `(w, h)` so projection aspect matches the viewport 1:1 with zero
    /// horizontal squashing or raycast drift, while aligning only the staging buffer stride to 256B.
    pub fn render_bgra(
        &mut self,
        width: u32,
        height: u32,
        params: &RenderFrameParams,
    ) -> (u32, u32, Vec<u8>, f32) {
        let t0 = Instant::now();
        let w = width.clamp(64, 3840);
        let h = height.clamp(64, 2160);
        let padded_w = w.div_ceil(64) * 64;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("headless_seismic_encoder"),
            });

        self.renderer
            .render_offscreen(&self.device, &self.queue, &mut encoder, w, h, params);

        // Final HDR Linear (Rgba16Float) -> Display sRGB (Bgra8Unorm) blit pass!
        // Reuse cached output textures across preview <-> full-res flips & split 3D tabs.
        let out_idx = if let Some(pos) = self
            .output_tex_cache
            .iter()
            .position(|(ow, oh, _, _)| *ow == w && *oh == h)
        {
            let entry = self.output_tex_cache.remove(pos);
            self.output_tex_cache.push(entry);
            self.output_tex_cache.len() - 1
        } else {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("headless_bgra_output"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bgra8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            if self.output_tex_cache.len() >= MAX_CACHED_OUTPUT_TEXTURES {
                self.output_tex_cache.remove(0);
            }
            self.output_tex_cache.push((w, h, tex, view));
            self.output_tex_cache.len() - 1
        };
        let (_, _, out_tex, out_view) = &self.output_tex_cache[out_idx];
        {
            let mut blit_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("headless_hdr_to_srgb_blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.renderer.paint_blit(&mut blit_pass);
        }

        let bpr = padded_w * 4;
        debug_assert_eq!(bpr % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
        let needed_bytes = (bpr as u64) * (h as u64);

        // Reuse staging buffer across preview/full-res sizes; only reallocate if too small
        // (or if hugely oversized > 8x and > 16 MB).
        let need_staging = self.staging_buf.is_none()
            || needed_bytes > self.staging_capacity_bytes
            || (self.staging_capacity_bytes > 16 * 1024 * 1024
                && self.staging_capacity_bytes > needed_bytes.saturating_mul(8));
        if need_staging {
            let cap = needed_bytes.max(1024 * 1024);
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("headless_bgra_readback"),
                size: cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.staging_buf = Some(buf);
            self.staging_capacity_bytes = cap;
        }

        let staging = self.staging_buf.as_ref().unwrap();
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..needed_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let poll_ok = self.device.poll(wgpu::PollType::wait_indefinitely()).is_ok();

        let row_bytes = (w * 4) as usize;
        let stride_bytes = bpr as usize;
        let byte_len = row_bytes * (h as usize);
        let mut out = Vec::with_capacity(byte_len);
        if poll_ok
            && rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .ok()
                .and_then(Result::ok)
                .is_some()
        {
            if let Ok(mapped) = slice.get_mapped_range() {
                if stride_bytes == row_bytes {
                    out.extend_from_slice(&mapped[..byte_len]);
                } else {
                    for y in 0..(h as usize) {
                        let src_off = y * stride_bytes;
                        out.extend_from_slice(&mapped[src_off..src_off + row_bytes]);
                    }
                }
            }
            staging.unmap();
        } else {
            // Reset staging buffer if readback failed/timed out so the next frame allocates a
            // fresh unmapped buffer instead of tripping a wgpu mapped-buffer validation error.
            self.staging_buf = None;
            self.staging_capacity_bytes = 0;
        }
        if out.len() < byte_len {
            out.resize(byte_len, 0);
        }

        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        (w, h, out, elapsed_ms)
    }
}
