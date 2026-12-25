use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use gpui::RenderImage;
use image::{Frame, RgbaImage};
use rayon::prelude::*;
use seis_core::{ColorMapper, SliceAxis, SliceData, SurvInfo, TrcKeyZSampling};
use seis_interp::{
    FaultSurface, Geobody3D, GeologicalStructure, HighlightState, Horizon3D, InterpGridRegion,
    InterpMeshCache, InterpSceneGeometry, MeshBuildOptions, PointSet3D, Polygon3D, PolygonStyle3D,
    WellBore,
};
use seis_io::VolumeStore;
use seis_render::{
    BrickPoolBatch, ExtraSliceUpload, HeadlessSeismicRenderer, LineVertex, MeshVertex, OrbitCamera,
    PaddedBrickUpload, RenderFrameParams, pack_padded_brick_from_roi, padded_brick_sampling,
};
use smallvec::SmallVec;

/// Off-UI-thread request to build and upload static 3D interpretation meshes & lines
/// (horizons, faults, wells, point sets, geobodies, polygons, structures, ROI) using the
/// worker thread's persistent [`InterpMeshCache`].
pub struct InterpBuildRequest {
    pub survey: SurvInfo,
    pub z_exaggeration: f32,
    pub horizons: Vec<Horizon3D>,
    pub max_fault_tear: f32,
    pub faults: Vec<FaultSurface>,
    pub wells: Vec<WellBore>,
    pub point_sets: Vec<PointSet3D>,
    pub geobodies: Vec<Geobody3D>,
    pub polygons: Vec<Polygon3D>,
    pub interp_grid_box: Option<InterpGridRegion>,
    pub structures: Vec<GeologicalStructure>,
    pub highlight: HighlightState,
    pub show_well_log_ribbons: bool,
    pub agent_scan_roi: Option<([usize; 3], [usize; 3])>,
    pub polygon_style_3d: PolygonStyle3D,
    pub horizon_opacity: f32,
    pub show_horizon_diff: Option<String>,
}

/// Ultra-lightweight (`Copy`, zero-allocation) off-UI-thread request to rebuild ONLY dynamic
/// 3D slice-intersection curves & tubes against the worker's cached interpretation state,
/// without re-triangulating horizons, faults, or geobodies.
#[derive(Debug, Clone, Copy)]
pub struct SliceInterpRequest {
    pub slice_idx: [usize; 3],
    pub slice_vis: [bool; 3],
    pub z_exaggeration: f32,
    pub enabled: bool,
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
    pub interp_build: Option<InterpBuildRequest>,
    pub slice_interp_build: Option<SliceInterpRequest>,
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
                // Deduplicate and bound per-cycle brick streaming so rapid UI updates never
                // stall camera rotation behind a snowballing disk I/O backlog.
                for coord in new_bp.coords {
                    if cur.coords.len() >= 8 {
                        break;
                    }
                    if !cur.coords.contains(&coord) {
                        cur.coords.push(coord);
                    }
                }
            }
        }
        if newer.interp_build.is_some() {
            self.interp_build = newer.interp_build;
        }
        if newer.slice_interp_build.is_some() {
            self.slice_interp_build = newer.slice_interp_build;
        }
        if newer.geometry.is_some() {
            self.geometry = newer.geometry;
        }
    }
}

/// Worker-owned persistent interpretation mesh cache & last-uploaded static interpretation state
/// so dynamic slice-intersection requests never need to clone horizons/faults/geobodies on the UI thread.
#[derive(Default)]
struct WorkerInterpState {
    mesh_cache: InterpMeshCache,
    last_survey_sig: Option<(usize, usize, usize, u32)>,
    survey: Option<SurvInfo>,
    max_fault_tear: f32,
    horizons: Vec<Horizon3D>,
    faults: Vec<FaultSurface>,
    geobodies: Vec<Geobody3D>,
}

fn convert_interp_geometry(
    geom: InterpSceneGeometry,
) -> (Vec<MeshVertex>, Vec<u32>, Vec<LineVertex>) {
    let mesh_verts = geom
        .mesh_vertices
        .into_iter()
        .map(|v| MeshVertex {
            pos: v.pos,
            normal: v.normal,
            color: v.color,
        })
        .collect();
    let line_verts = geom
        .line_vertices
        .into_iter()
        .map(|v| LineVertex {
            pos: v.pos,
            color: v.color,
        })
        .collect();
    (mesh_verts, geom.mesh_indices, line_verts)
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

/// Completed BGRA frame wrapped into a GPUI `RenderImage` off the UI thread,
/// carrying the exact `OrbitCamera` that produced the pixels so 3D HUD/labels lock 1:1 to the cube.
pub struct CompletedFrame {
    pub tab_id: u64,
    pub image: Arc<RenderImage>,
    pub camera: OrbitCamera,
    pub streamed_bricks: bool,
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
    runtime_error: Arc<Mutex<Option<String>>>,
    done: Arc<(Mutex<bool>, Condvar)>,
    pub init_error: Option<String>,
}

impl RenderWorker {
    pub fn spawn() -> (Self, async_channel::Receiver<()>) {
        let mailbox = Arc::new((Mutex::new(Mailbox::default()), Condvar::new()));
        let completed_frames = Arc::new(Mutex::new(Vec::<CompletedFrame>::new()));
        let runtime_error = Arc::new(Mutex::new(None::<String>));
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let (wake_tx, wake_rx) = async_channel::bounded::<()>(1);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);

        let mb_clone = mailbox.clone();
        let cf_clone = completed_frames.clone();
        let err_clone = runtime_error.clone();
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
                let mut interp_state = WorkerInterpState::default();

                loop {
                    let (mut sync, job, sync_reply) = {
                        let (lock, cvar) = &*mb_clone;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.jobs.is_empty() && guard.sync_job.is_none() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            return;
                        }
                        let mut sync = std::mem::take(&mut guard.sync);
                        if let Some((sjob, reply_tx)) = guard.sync_job.take() {
                            (sync, sjob, Some(reply_tx))
                        } else {
                            let job = guard.jobs.remove(0);
                            // During interactive camera motion (`is_preview`), defer heavy
                            // brick-pool disk streaming back into the mailbox so the rotated
                            // 3D cube renders immediately instead of stalling behind disk I/O!
                            if job.is_preview && sync.brick_pool.is_some() {
                                guard.sync.brick_pool = sync.brick_pool.take();
                            }
                            (sync, job, None)
                        }
                    };

                    let streamed_bricks = sync.brick_pool.is_some();
                    let rendered_camera = job.params.camera.clone();

                    let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some((prim, ovl)) = sync.luts.take() {
                            renderer.update_luts(&prim, &ovl);
                        }
                        if let Some((prim, ovl)) = sync.inline.take() {
                            renderer.upload_slice(SliceAxis::Inline, &prim, ovl.as_deref());
                        }
                        if let Some((prim, ovl)) = sync.crossline.take() {
                            renderer.upload_slice(SliceAxis::Crossline, &prim, ovl.as_deref());
                        }
                        if let Some((prim, ovl)) = sync.zslice.take() {
                            renderer.upload_slice(SliceAxis::ZSlice, &prim, ovl.as_deref());
                        }
                        if let Some(es) = sync.extra_slices.take() {
                            renderer.sync_extra_slices(&es.survey, es.z_exaggeration, &es.slices);
                        }
                        if let Some(vol_req) = sync.volume_3d.take() {
                            let (brick, tex_min, tex_max) = resolve_volume_3d_request(&vol_req);
                            renderer.upload_volume_3d_subregion(&brick, tex_min, tex_max);
                        }
                        if sync.clear_brick_pool {
                            renderer.clear_brick_pool();
                        }
                        if let Some(bp_req) = sync.brick_pool.take() {
                            let batch = resolve_brick_pool_request(bp_req);
                            renderer.upload_brick_pool_batch(&batch);
                        }
                        if let Some(req) = sync.interp_build.take() {
                            let sig = (
                                req.survey.n_il(),
                                req.survey.n_xl(),
                                req.survey.n_z(),
                                req.z_exaggeration.to_bits(),
                            );
                            if interp_state.last_survey_sig != Some(sig) {
                                interp_state.mesh_cache.clear();
                                interp_state.last_survey_sig = Some(sig);
                            }
                            let geom = interp_state.mesh_cache.build_studio_geometry(
                                &req.survey,
                                req.z_exaggeration,
                                &req.horizons,
                                req.max_fault_tear,
                                &req.faults,
                                &req.wells,
                                &req.point_sets,
                                &req.geobodies,
                                &req.polygons,
                                req.interp_grid_box,
                                &req.structures,
                                &req.highlight,
                                MeshBuildOptions {
                                    active_slices: None,
                                    show_slice_intersections: false,
                                    show_well_log_ribbons: req.show_well_log_ribbons,
                                    agent_scan_roi: req.agent_scan_roi,
                                    polygon_style_3d: req.polygon_style_3d,
                                    horizon_opacity: req.horizon_opacity,
                                    show_roi_brackets: false,
                                    show_horizon_diff: req.show_horizon_diff,
                                },
                            );
                            let (mesh_verts, mesh_indices, line_verts) =
                                convert_interp_geometry(geom);
                            renderer.upload_interp_geometry(
                                &mesh_verts,
                                &mesh_indices,
                                &line_verts,
                            );
                            interp_state.survey = Some(req.survey);
                            interp_state.max_fault_tear = req.max_fault_tear;
                            interp_state.horizons = req.horizons;
                            interp_state.faults = req.faults;
                            interp_state.geobodies = req.geobodies;
                        }
                        if let Some(sreq) = sync.slice_interp_build.take() {
                            if sreq.enabled {
                                if let Some(ref survey) = interp_state.survey {
                                    let geom = interp_state.mesh_cache.build_slice_intersections(
                                        survey,
                                        sreq.z_exaggeration,
                                        &interp_state.horizons,
                                        &interp_state.faults,
                                        &interp_state.geobodies,
                                        interp_state.max_fault_tear,
                                        sreq.slice_idx,
                                        sreq.slice_vis,
                                    );
                                    let (mesh_verts, mesh_indices, line_verts) =
                                        convert_interp_geometry(geom);
                                    renderer.upload_slice_interp_geometry(
                                        &mesh_verts,
                                        &mesh_indices,
                                        &line_verts,
                                    );
                                }
                            } else {
                                renderer.upload_slice_interp_geometry(&[], &[], &[]);
                            }
                        }
                        if let Some(g) = sync.geometry.take() {
                            renderer.update_geometry(
                                &g.survey,
                                g.il_idx,
                                g.xl_idx,
                                g.z_idx,
                                g.z_exaggeration,
                            );
                        }

                        renderer.render_bgra(job.width, job.height, &job.params)
                    }));

                    let (rw, rh, bgra, render_ms) = match step_res {
                        Ok(res) => res,
                        Err(payload) => {
                            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                                (*s).to_string()
                            } else if let Some(s) = payload.downcast_ref::<String>() {
                                s.clone()
                            } else {
                                "Unexpected panic inside 3D GPU render worker".to_string()
                            };
                            if let Ok(mut e) = err_clone.lock() {
                                *e = Some(msg);
                            }
                            if let Some(reply_tx) = sync_reply {
                                let _ = reply_tx.send(None);
                            }
                            let _ = wake_tx.try_send(());
                            continue;
                        }
                    };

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
                            camera: rendered_camera,
                            streamed_bricks,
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
                runtime_error,
                done,
                init_error,
            },
            wake_rx,
        )
    }

    /// Any runtime GPU panic/error captured on the background worker thread.
    pub fn runtime_error(&self) -> Option<String> {
        self.runtime_error.lock().ok().and_then(|e| e.clone())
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

#[cfg(test)]
mod tests {
    use super::*;
    use seis_io::{SyntheticConfig, generate_synthetic_volume};

    #[test]
    fn gpu_sync_delta_caps_and_deduplicates_brick_pool_coords() {
        let vol: Arc<dyn VolumeStore> = Arc::new(generate_synthetic_volume(&SyntheticConfig {
            n_il: 16,
            n_xl: 16,
            n_z: 16,
            ..Default::default()
        }));
        let mut base = GpuSyncDelta {
            brick_pool: Some(BrickPoolStreamRequest {
                store: vol.clone(),
                survey_dims: [16, 16, 16],
                reset: false,
                coords: vec![[0, 0, 0], [1, 0, 0], [2, 0, 0]],
            }),
            ..Default::default()
        };
        let extra = GpuSyncDelta {
            brick_pool: Some(BrickPoolStreamRequest {
                store: vol,
                survey_dims: [16, 16, 16],
                reset: false,
                coords: vec![
                    [1, 0, 0], // duplicate
                    [3, 0, 0],
                    [4, 0, 0],
                    [5, 0, 0],
                    [6, 0, 0],
                    [7, 0, 0],
                    [8, 0, 0],
                    [9, 0, 0],
                ],
            }),
            ..Default::default()
        };
        base.merge_from(extra);
        let coords = &base.brick_pool.as_ref().unwrap().coords;
        assert_eq!(coords.len(), 8, "brick_pool backlog must stay capped at 8");
        assert!(coords.contains(&[0, 0, 0]) && coords.contains(&[7, 0, 0]));
        assert_eq!(coords.iter().filter(|&&c| c == [1, 0, 0]).count(), 1);
    }
}
