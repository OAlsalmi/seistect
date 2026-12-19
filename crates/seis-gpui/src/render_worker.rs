use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use rayon::prelude::*;
use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling};
use seis_io::VolumeStore;
use seis_render::{
    BrickPoolBatch, ExtraSliceUpload, HeadlessSeismicRenderer, LineVertex, MeshVertex,
    PaddedBrickUpload, RenderFrameParams, pack_padded_brick_from_roi, padded_brick_sampling,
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

/// Off-UI-thread request to extract and upload the 3D volume cloud (LOD-2 whole survey or
/// native LOD-0 ROI crop) directly on the GPU render worker thread.
pub struct Volume3dRequest {
    pub store: Arc<dyn VolumeStore>,
    pub crop_il: [f32; 2],
    pub crop_xl: [f32; 2],
    pub crop_z: [f32; 2],
}

/// Off-UI-thread request to stream a batch of native LOD-0 `68³` padded bricks directly from
/// `store` into the GPU `VirtualBrickPool` on the render worker thread.
pub struct BrickPoolStreamRequest {
    pub store: Arc<dyn VolumeStore>,
    pub survey_dims: [usize; 3],
    pub reset: bool,
    pub coords: Vec<[u32; 3]>,
}

/// Pending GPU resource uploads. Merged across coalesced frames so no slice/LUT upload is ever lost.
#[derive(Default)]
pub struct GpuSyncDelta {
    pub luts: Option<(ColorMapper, ColorMapper)>,
    pub inline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub crossline: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub zslice: Option<(Arc<SliceData>, Option<Arc<SliceData>>)>,
    pub extra_slices: Option<ExtraSlicesUpload>,
    pub volume_3d: Option<Volume3dRequest>,
    pub brick_pool: Option<BrickPoolStreamRequest>,
    pub clear_brick_pool: bool,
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
        if newer.clear_brick_pool {
            self.clear_brick_pool = true;
            self.brick_pool = None;
        }
        if let Some(new_bp) = newer.brick_pool {
            self.clear_brick_pool = false;
            if new_bp.reset || self.brick_pool.is_none() {
                self.brick_pool = Some(new_bp);
            } else if let Some(ref mut cur) = self.brick_pool {
                cur.store = new_bp.store;
                cur.survey_dims = new_bp.survey_dims;
                cur.coords.extend(new_bp.coords);
            }
        }
        if newer.interp.is_some() {
            self.interp = newer.interp;
        }
        if newer.geometry.is_some() {
            self.geometry = newer.geometry;
        }
    }
}

fn resolve_volume_3d_request(req: &Volume3dRequest) -> (seis_core::VolumeBrick, [f32; 3], [f32; 3]) {
    const MAX_CLOUD_VOXELS: usize = 67_108_864; // ~406^3 (~128 MiB R16Float)
    let s = req.store.survey();
    let n_il = s.n_il().max(1);
    let n_xl = s.n_xl().max(1);
    let n_z = s.n_z().max(1);
    let full_voxels = n_il.saturating_mul(n_xl).saturating_mul(n_z);

    let cil = [req.crop_il[0].clamp(0.0, 0.98), req.crop_il[1].clamp(0.02, 1.0)];
    let cxl = [req.crop_xl[0].clamp(0.0, 0.98), req.crop_xl[1].clamp(0.02, 1.0)];
    let cz = [req.crop_z[0].clamp(0.0, 0.98), req.crop_z[1].clamp(0.02, 1.0)];
    let is_cropped = cil[0] > 0.004
        || cil[1] < 0.996
        || cxl[0] > 0.004
        || cxl[1] < 0.996
        || cz[0] > 0.004
        || cz[1] < 0.996;

    if is_cropped && full_voxels > MAX_CLOUD_VOXELS {
        let pad = 2usize;
        let i0 = ((cil[0] * n_il as f32).floor() as usize).saturating_sub(pad);
        let i1 = (((cil[1] * n_il as f32).ceil() as usize) + pad).clamp(i0 + 1, n_il);
        let x0 = ((cxl[0] * n_xl as f32).floor() as usize).saturating_sub(pad);
        let x1 = (((cxl[1] * n_xl as f32).ceil() as usize) + pad).clamp(x0 + 1, n_xl);
        let z0 = ((cz[0] * n_z as f32).floor() as usize).saturating_sub(pad);
        let z1 = (((cz[1] * n_z as f32).ceil() as usize) + pad).clamp(z0 + 1, n_z);
        let roi_voxels = (i1 - i0)
            .saturating_mul(x1 - x0)
            .saturating_mul(z1 - z0);
        if roi_voxels <= MAX_CLOUD_VOXELS {
            let sampling = TrcKeyZSampling {
                il_start: i0,
                il_end: i1,
                xl_start: x0,
                xl_end: x1,
                z_start: z0,
                z_end: z1,
            };
            let brick = req.store.read_brick(sampling);
            return (
                brick,
                [
                    x0 as f32 / n_xl as f32,
                    z0 as f32 / n_z as f32,
                    i0 as f32 / n_il as f32,
                ],
                [
                    x1 as f32 / n_xl as f32,
                    z1 as f32 / n_z as f32,
                    i1 as f32 / n_il as f32,
                ],
            );
        }
    }

    let brick = req.store.read_brick_for_gpu_cloud(MAX_CLOUD_VOXELS);
    (brick, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
}

fn resolve_brick_pool_request(req: BrickPoolStreamRequest) -> BrickPoolBatch {
    let dims = req.survey_dims;
    let store = req.store;
    let bricks: Vec<PaddedBrickUpload> = req
        .coords
        .into_par_iter()
        .map(|coord| {
            let sampling = padded_brick_sampling(dims, coord);
            let roi = store.read_brick(sampling);
            let padded_f32 = pack_padded_brick_from_roi(&roi, sampling, coord);
            PaddedBrickUpload {
                brick_coord: coord,
                padded_f32,
            }
        })
        .collect();
    BrickPoolBatch {
        survey_dims: dims,
        value_scale: 0.0, // inherit exact `vol_value_scale` from `SeismicRenderer`
        reset: req.reset,
        slot_grid: None,
        bricks,
    }
}

/// Render job dispatched from the UI thread to the background GPU thread.
pub struct RenderJob {
    pub tab_id: u64,
    pub width: u32,
    pub height: u32,
    pub scale_pct: u8,
    pub is_preview: bool,
    pub resize_gen: u64,
    pub params: RenderFrameParams,
}

/// Completed BGRA frame wrapped into a GPUI `RenderImage` off the UI thread.
pub struct CompletedFrame {
    pub tab_id: u64,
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
    jobs: Vec<RenderJob>,
    sync_job: Option<(RenderJob, std::sync::mpsc::SyncSender<Option<RgbaImage>>)>,
    shutdown: bool,
}

/// Non-blocking dedicated OS thread owning `HeadlessSeismicRenderer`.
///
/// Coalesces rapid UI mouse events per `tab_id` into the latest GPU render job for each open 3D
/// pane, builds `Arc<RenderImage>` off the UI thread, and delivers frames keyed by `tab_id`.
pub struct RenderWorker {
    mailbox: Arc<(Mutex<Mailbox>, Condvar)>,
    completed_frames: Arc<Mutex<Vec<CompletedFrame>>>,
    done: Arc<(Mutex<bool>, Condvar)>,
    pub init_error: Option<String>,
}

impl RenderWorker {
    pub fn spawn() -> (Self, async_channel::Receiver<()>) {
        let mailbox = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let completed_frames = Arc::new(Mutex::new(Vec::<CompletedFrame>::new()));
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let (wake_tx, wake_rx) = async_channel::bounded::<()>(1);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        let mb_clone = mailbox.clone();
        let cf_clone = completed_frames.clone();
        let done_clone = done.clone();
        let _ = thread::Builder::new()
            .name("seistect-gpu-worker".into())
            .spawn(move || {
                struct DoneSignal(Arc<(Mutex<bool>, Condvar)>);
                impl Drop for DoneSignal {
                    fn drop(&mut self) {
                        let (lock, cvar) = &*self.0;
                        if let Ok(mut finished) = lock.lock() {
                            *finished = true;
                            cvar.notify_all();
                        }
                    }
                }
                let _done_guard = DoneSignal(done_clone);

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
                    let (sync, job, sync_reply) = {
                        let (lock, cvar) = &*mb_clone;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.jobs.is_empty() && guard.sync_job.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            return;
                        }
                        let sync = std::mem::take(&mut guard.sync);
                        if let Some((sjob, reply_tx)) = guard.sync_job.take() {
                            (sync, sjob, Some(reply_tx))
                        } else {
                            let job = guard.jobs.remove(0);
                            (sync, job, None)
                        }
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
                    if let Some(vol_req) = sync.volume_3d {
                        let (brick, tex_min, tex_max) = resolve_volume_3d_request(&vol_req);
                        renderer.upload_volume_3d_subregion(&brick, tex_min, tex_max);
                    }
                    if sync.clear_brick_pool {
                        renderer.clear_brick_pool();
                    }
                    if let Some(bp_req) = sync.brick_pool {
                        let batch = resolve_brick_pool_request(bp_req);
                        renderer.upload_brick_pool_batch(&batch);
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

                    if let Some(reply_tx) = sync_reply {
                        // Convert BGRA -> RGBA for immediate PNG save / vision inspection
                        let mut rgba = bgra.clone();
                        for px in rgba.chunks_exact_mut(4) {
                            px.swap(0, 2);
                        }
                        let _ = reply_tx.send(RgbaImage::from_raw(rw, rh, rgba));
                    }

                    if let Some(buf) = RgbaImage::from_raw(rw, rh, bgra) {
                        let image =
                            Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)));
                        let completed = CompletedFrame {
                            tab_id: job.tab_id,
                            image,
                            width: rw,
                            height: rh,
                            scale_pct: job.scale_pct,
                            is_preview: job.is_preview,
                            resize_gen: job.resize_gen,
                            render_ms,
                        };
                        if let Ok(mut list) = cf_clone.lock() {
                            if let Some(existing) = list.iter_mut().find(|f| f.tab_id == completed.tab_id) {
                                *existing = completed;
                            } else {
                                list.push(completed);
                            }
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
                completed_frames,
                done,
                init_error,
            },
            wake_rx,
        )
    }

    /// Submit GPU uploads and a per-tab render request without ever blocking the UI thread.
    pub fn submit(&self, delta: GpuSyncDelta, job: RenderJob) {
        let (lock, cvar) = &*self.mailbox;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.sync.merge_from(delta);
        if let Some(existing) = guard.jobs.iter_mut().find(|j| j.tab_id == job.tab_id) {
            *existing = job;
        } else {
            guard.jobs.push(job);
        }
        cvar.notify_one();
    }

    /// Flush pending GPU uploads and render a guaranteed-fresh RGBA frame synchronously
    /// (used by `seistect_capture_live_viewport` so agents never receive stale screenshots).
    pub fn render_rgba_sync(
        &self,
        delta: GpuSyncDelta,
        job: RenderJob,
        timeout: Duration,
    ) -> Option<RgbaImage> {
        if self.init_error.is_some() {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<Option<RgbaImage>>(1);
        {
            let (lock, cvar) = &*self.mailbox;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.shutdown {
                return None;
            }
            guard.sync.merge_from(delta);
            guard.sync_job = Some((job, tx));
            cvar.notify_one();
        }
        rx.recv_timeout(timeout).ok().flatten()
    }

    /// Drain all completed per-tab frames produced by the GPU worker thread.
    pub fn take_completed_all(&self) -> Vec<CompletedFrame> {
        self.completed_frames
            .lock()
            .ok()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default()
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.mailbox;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            guard.jobs.clear();
            cvar.notify_one();
        }
        // Wait briefly for `HeadlessSeismicRenderer` (wgpu device/queues) to drop cleanly on its
        // owning thread before process teardown.
        let (done_lock, done_cvar) = &*self.done;
        if let Ok(guard) = done_lock.lock() {
            let _ = done_cvar.wait_timeout_while(guard, Duration::from_secs(2), |&mut f| !f);
        }
    }
}
