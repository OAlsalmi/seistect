use std::sync::Arc;

use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, VolumeBrick};
use seis_render::{LineVertex, MeshVertex, RenderFrameParams, SeismicRenderer};

/// Pre-triangulated 3D interpretation geometry ready for GPU upload.
#[derive(Clone, Default)]
pub struct GpuInterpUpload {
    pub mesh_verts: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub line_verts: Vec<LineVertex>,
}

/// GPU upload payload sent into `egui_wgpu::CallbackTrait::prepare` only when slices/LUTs change.
#[derive(Clone)]
pub struct PendingGpuSync {
    pub survey: SurvInfo,
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub z_exaggeration: f32,
    pub upload_luts: Option<(ColorMapper, ColorMapper)>,
    pub upload_inline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub upload_crossline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub upload_zslice: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub upload_volume_3d: Option<Arc<VolumeBrick>>,
    pub upload_interp: Option<Arc<GpuInterpUpload>>,
}

/// Custom `egui-wgpu` paint callback driving our depth-tested 3D seismic renderer
/// with zero CPU pixel readback.
pub struct SeismicViewportCallback {
    pub params: RenderFrameParams,
    pub sync: Option<PendingGpuSync>,
    pub viewport_px: (u32, u32),
}

impl CallbackTrait for SeismicViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(renderer) = callback_resources.get_mut::<SeismicRenderer>() else {
            return Vec::new();
        };

        if let Some(sync) = &self.sync {
            if let Some((prim, ovl)) = &sync.upload_luts {
                renderer.update_luts(queue, prim, ovl);
            }
            if let Some((prim, ovl)) = &sync.upload_inline {
                renderer.upload_slice(device, queue, SliceAxis::Inline, prim, ovl.as_deref());
            }
            if let Some((prim, ovl)) = &sync.upload_crossline {
                renderer.upload_slice(device, queue, SliceAxis::Crossline, prim, ovl.as_deref());
            }
            if let Some((prim, ovl)) = &sync.upload_zslice {
                renderer.upload_slice(device, queue, SliceAxis::ZSlice, prim, ovl.as_deref());
            }
            if let Some(brick) = &sync.upload_volume_3d {
                renderer.upload_volume_3d(device, queue, brick);
            }
            if let Some(interp) = &sync.upload_interp {
                renderer.upload_interp_geometry(
                    device,
                    queue,
                    &interp.mesh_verts,
                    &interp.mesh_indices,
                    &interp.line_verts,
                );
            }
            renderer.update_geometry(
                queue,
                &sync.survey,
                sync.il_idx,
                sync.xl_idx,
                sync.z_idx,
                sync.z_exaggeration,
            );
        }

        renderer.render_offscreen(
            device,
            queue,
            egui_encoder,
            self.viewport_px.0,
            self.viewport_px.1,
            &self.params,
        );

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        if let Some(renderer) = callback_resources.get::<SeismicRenderer>() {
            renderer.paint_blit(render_pass);
        }
    }
}
