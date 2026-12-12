use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, VolumeBrick};
use seis_render::{
    ExtraSliceUpload, HeadlessSeismicRenderer, LineVertex, MeshVertex, RenderFrameParams,
};
use smallvec::SmallVec;

/// Pre-triangulated 3D interpretation meshes & lines for GPU upload on the worker thread.
pub struct InterpUpload {
    pub mesh_verts: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub line_verts: Vec<LineVertex>,
}

/// Geometry update payload (slice quad positions + survey bounding box).
pub struct GeometryUpload {
    pub survey: SurvInfo,
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub z_exaggeration: f32,
}

/// Full snapshot of user-added georeferenced 3D slice objects for GPU synchronization.
pub struct ExtraSlicesUpload {
    pub survey: SurvInfo,
    pub z_exaggeration: f32,
    pub slices: Vec<ExtraSliceUpload>,
}

/// Pending GPU resource uploads. Merged across coalesced frames so no slice/LUT upload is ever lost.
#[derive(Default)]
pub struct GpuSyncDelta {
    pub luts: Option<(ColorMapper, ColorMapper)>,
    pub inline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub crossline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub zslice: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub extra_slices: Option<ExtraSlicesUpload>,
    pub volume_3d: Option<Arc<VolumeBrick>>,
    pub interp: Option<InterpUpload>,
    pub geometry: Option<GeometryUpload>,
}

impl GpuSyncDelta {
    pub fn merge_from(&mut self, newer: GpuSyncDelta) {
        if newer.luts.is_some() {
            self.luts = newer.luts;
        }
        if newer.inline.is_some() {
            self.inline = newer.inline;
        }
        if newer.crossline.is_some() {
            self.crossline = newer.crossline;
        }
        if newer.zslice.is_some() {
            self.zslice = newer.zslice;
        }
        if newer.extra_slices.is_some() {
            self.extra_slices = newer.extra_slices;
        }
        if newer.volume_3d.is_some() {
            self.volume_3d = newer.volume_3d;
        }
        if newer.interp.is_some() {
            self.interp = newer.interp;
        }
        if newer.geometry.is_some() {
            self.geometry = newer.geometry;
        }
    }
}

/// Render job dispatched from the UI thread to the background GPU thread.
pub struct RenderJob {
    pub width: u32,
    pub height: u32,
    pub scale_pct: u8,
    pub is_preview: bool,
    pub resize_gen: u64,
    pub params: RenderFrameParams,
}

/// Completed BGRA frame wrapped into a GPUI `RenderImage` off the UI thread.
pub struct CompletedFrame {
    pub image: Arc<RenderImage>,
    pub width: u32,
    pub height: u32,
    pub scale_pct: u8,
    pub is_preview: bool,
    pub resize_gen: u64,
    pub render_ms: f32,
}

#[derive(Default)]
struct Mailbox {
    sync: GpuSyncDelta,
    job: Option<RenderJob>,
    shutdown: bool,
}

/// Non-blocking dedicated OS thread owning `HeadlessSeismicRenderer`.
///
/// Coalesces rapid UI mouse events into the single latest GPU render job, builds
/// `Arc<RenderImage>` off the UI thread, and delivers only the freshest frame to GPUI.
pub struct RenderWorker {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    latest_frame: Arc<Mutex<Option<CompletedFrame>>>,
    pub init_error: Option<String>,
}

impl RenderWorker {
    pub fn spawn() -> (Self, async_channel::Receiver<()>) {
        let mailbox = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let latest_frame = Arc::new(Mutex::new(None));
        let (wake_tx, wake_rx) = async_channel::bounded::<()>(1);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        let mb_clone = mailbox.clone();
        let lf_clone = latest_frame.clone();
        let _ = thread::Builder::new()
            .name("seistect-gpu-worker".into())
            .spawn(move || {
                let mut renderer = match HeadlessSeismicRenderer::new() {
                    Ok(r) => {
                        let _ = init_tx.send(Ok(()));
                        r
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                loop {
                    let (sync, job) = {
                        let (lock, cvar) = &*mb_clone;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.job.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            return;
                        }
                        let sync = std::mem::take(&mut guard.sync);
                        let Some(job) = guard.job.take() else {
                            continue;
                        };
                        (sync, job)
                    };

                    if let Some((prim, ovl)) = sync.luts {
                        renderer.update_luts(&prim, &ovl);
                    }
                    if let Some((prim, ovl)) = sync.inline {
                        renderer.upload_slice(SliceAxis::Inline, &prim, ovl.as_deref());
                    }
                    if let Some((prim, ovl)) = sync.crossline {
                        renderer.upload_slice(SliceAxis::Crossline, &prim, ovl.as_deref());
                    }
                    if let Some((prim, ovl)) = sync.zslice {
                        renderer.upload_slice(SliceAxis::ZSlice, &prim, ovl.as_deref());
                    }
                    if let Some(es) = sync.extra_slices {
                        renderer.sync_extra_slices(&es.survey, es.z_exaggeration, &es.slices);
                    }
                    if let Some(brick) = sync.volume_3d {
                        renderer.upload_volume_3d(&brick);
                    }
                    if let Some(interp) = sync.interp {
                        renderer.upload_interp_geometry(
                            &interp.mesh_verts,
                            &interp.mesh_indices,
                            &interp.line_verts,
                        );
                    }
                    if let Some(g) = sync.geometry {
                        renderer.update_geometry(
                            &g.survey,
                            g.il_idx,
                            g.xl_idx,
                            g.z_idx,
                            g.z_exaggeration,
                        );
                    }

                    let (rw, rh, bgra, render_ms) =
                        renderer.render_bgra(job.width, job.height, &job.params);

                    if let Some(buf) = RgbaImage::from_raw(rw, rh, bgra) {
                        let image =
                            Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
                        let completed = CompletedFrame {
                            image,
                            width: rw,
                            height: rh,
                            scale_pct: job.scale_pct,
                            is_preview: job.is_preview,
                            resize_gen: job.resize_gen,
                            render_ms,
                        };
                        if let Ok(mut slot) = lf_clone.lock() {
                            *slot = Some(completed);
                        }
                        let _ = wake_tx.try_send(());
                    }
                }
            });

        let init_error = match init_rx.recv() {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some("GPU render worker thread terminated during init".into()),
        };

        (
            Self {
                mailbox,
                latest_frame,
                init_error,
            },
            wake_rx,
        )
    }

    /// Submit GPU uploads and a render request without ever blocking the UI thread.
    pub fn submit(&self, delta: GpuSyncDelta, job: RenderJob) {
        let (lock, cvar) = &*self.mailbox;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.sync.merge_from(delta);
        guard.job = Some(job);
        cvar.notify_one();
    }

    /// Take the latest completed frame produced by the GPU worker thread, if any.
    pub fn take_completed(&self) -> Option<CompletedFrame> {
        self.latest_frame.lock().ok().and_then(|mut s| s.take())
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.mailbox;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            cvar.notify_one();
        }
    }
}
