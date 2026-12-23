use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use gpui::{Context, Window};
use seis_attrib::{
    AmplitudeSpectrum, GsdMode, SpectralRgbResult, compute_amplitude_spectrum,
    compute_gsd_rgb_fused_bricks, compute_gsd_rgb_fused_into,
};
use seis_core::{TrcKeyZSampling, VolumeBrick};
use seis_io::{BrickedVolumeWriter, DEFAULT_BRICK_DIM, InMemoryVolume, VolumeId, VolumeRole};
use serde::{Deserialize, Serialize};

use crate::state::{SeisWorkstation, ToastLevel};
use crate::viz_tabs::Map2DMode;

/// Where the 3 RGB channels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbSourceMode {
    OnTheFlyGsd,
    ExistingVolumes,
}

/// Geometry along which the 3 RGB channels are extracted into a 2D plan map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbProbeGeometry {
    ZSlice,
    SingleHorizon,
    ProportionalStratal,
}

/// Color normalization strategy for combining the 3 channels into RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbScalingMode {
    Balanced,
    Independent,
}

/// Configuration for an RGB Spectral Blend or Horizon/Stratal RGB Probe
/// (configured via Agent Chat `seistect_configure_rgb_blend` or auto-spectrum 1-click from `Ctrl+K`).
#[derive(Debug, Clone)]
pub struct RgbBlendDialogState {
    pub open: bool,
    pub configured: bool,
    pub source_mode: RgbSourceMode,
    pub geometry: RgbProbeGeometry,
    pub input_volume_id: VolumeId,
    pub freqs_hz: [f32; 3],
    pub cycles: f32,
    pub phase_deg: f32,
    pub gsd_mode: GsdMode,
    pub max_filter_len: f32,
    pub save_gsd_volumes: bool,
    pub spectrum_vol_id: Option<VolumeId>,
    pub spectrum: Option<AmplitudeSpectrum>,
    pub spectrum_loading: bool,
    pub vol_r_id: VolumeId,
    pub vol_g_id: VolumeId,
    pub vol_b_id: VolumeId,
    pub horizon_idx: usize,
    pub top_horizon_idx: usize,
    pub base_horizon_idx: usize,
    pub stratal_alpha: f32,
    pub probe_half_window: usize,
    pub smooth_horizon: bool,
    pub fill_horizon_gaps: bool,
    pub scaling_mode: RgbScalingMode,
    pub clip_pct: f32,
    pub log_scale: bool,
}

impl Default for RgbBlendDialogState {
    fn default() -> Self {
        Self {
            open: false,
            configured: false,
            source_mode: RgbSourceMode::OnTheFlyGsd,
            geometry: RgbProbeGeometry::ZSlice,
            input_volume_id: VolumeId(0),
            freqs_hz: [8.0, 20.0, 34.0],
            cycles: 3.0,
            phase_deg: 0.0,
            gsd_mode: GsdMode::Convolution,
            max_filter_len: 0.5,
            save_gsd_volumes: false,
            spectrum_vol_id: None,
            spectrum: None,
            spectrum_loading: false,
            vol_r_id: VolumeId(0),
            vol_g_id: VolumeId(0),
            vol_b_id: VolumeId(0),
            horizon_idx: 0,
            top_horizon_idx: 0,
            base_horizon_idx: 1,
            stratal_alpha: 0.5,
            probe_half_window: 3,
            smooth_horizon: true,
            fill_horizon_gaps: true,
            scaling_mode: RgbScalingMode::Balanced,
            clip_pct: 0.97,
            log_scale: false,
        }
    }
}

impl RgbBlendDialogState {
    pub fn gsd_volume_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u32| {
            *h ^= v as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.input_volume_id.0 as u32);
        for f in self.freqs_hz {
            mix(&mut h, f.to_bits());
        }
        mix(&mut h, self.cycles.to_bits());
        mix(&mut h, self.phase_deg.to_bits());
        mix(&mut h, self.max_filter_len.to_bits());
        mix(
            &mut h,
            match self.gsd_mode {
                GsdMode::Convolution => 0,
                GsdMode::Correlation => 1,
            },
        );
        h
    }

    pub fn render_hash(&self) -> u64 {
        let mut h = self.gsd_volume_hash();
        let mix = |h: &mut u64, v: u32| {
            *h ^= v as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.source_mode as u32);
        mix(&mut h, self.geometry as u32);
        mix(&mut h, self.vol_r_id.0 as u32);
        mix(&mut h, self.vol_g_id.0 as u32);
        mix(&mut h, self.vol_b_id.0 as u32);
        mix(&mut h, self.horizon_idx as u32);
        mix(&mut h, self.top_horizon_idx as u32);
        mix(&mut h, self.base_horizon_idx as u32);
        mix(&mut h, self.stratal_alpha.to_bits());
        mix(&mut h, self.probe_half_window as u32);
        mix(&mut h, self.smooth_horizon as u32);
        mix(&mut h, self.fill_horizon_gaps as u32);
        mix(&mut h, self.scaling_mode as u32);
        mix(&mut h, self.clip_pct.to_bits());
        mix(&mut h, self.log_scale as u32);
        h
    }
}

impl SeisWorkstation {
    /// Auto-measure the active volume's amplitude spectrum off-thread, select optimal
    /// non-harmonic RGB frequencies, compute the GSD RGB cubes, and display the 2D Map immediately
    /// (retiring the legacy 1,849-line manual modal dialog).
    pub fn open_rgb_blend_dialog_async(
        &mut self,
        default_geometry: Option<RgbProbeGeometry>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(g) = default_geometry {
            self.rgb_dialog.geometry = g;
        }
        let active_id = self.volumes.active_id();
        self.rgb_dialog.input_volume_id = active_id;
        self.rgb_dialog.horizon_idx = self.active_horizon.min(self.horizons.len().saturating_sub(1));
        self.rgb_dialog.source_mode = RgbSourceMode::OnTheFlyGsd;
        self.rgb_dialog.open = false;

        let entry = self.volumes.active().clone();
        let store = entry.store.clone();
        let s = store.survey().clone();
        let cycles = self.rgb_dialog.cycles;
        let phase_deg = self.rgb_dialog.phase_deg;
        let gsd_mode = self.rgb_dialog.gsd_mode;
        let max_filter_len = self.rgb_dialog.max_filter_len;
        let backend = self.engine.backend_arc();
        let target_mode = match self.rgb_dialog.geometry {
            RgbProbeGeometry::ZSlice => Map2DMode::SpectralRgb,
            RgbProbeGeometry::SingleHorizon | RgbProbeGeometry::ProportionalStratal => {
                Map2DMode::HorizonProbeRgb
            }
        };

        let (job_id, cancel) = self.begin_bg_job(
            "Auto-Spectrum QC & GSD Spectral RGB",
            window,
            cx,
        );
        let (tx, rx) = async_channel::bounded::<(
            AmplitudeSpectrum,
            [f32; 3],
            [usize; 3],
            SpectralRgbResult,
            f32,
        )>(1);
        let cancel_bg = cancel.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let _ = &backend;
            let ctx_bg = seis_ops::ExecContext::default();
            let Ok(recon) = seis_runtime::read_recon_volume_full_z(
                store.as_ref(),
                &s,
                3_000_000,
                &ctx_bg,
            ) else {
                return;
            };
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }
            let dt_ms = recon.survey.z.step.max(1.0);
            let spec = compute_amplitude_spectrum(&recon.brick, dt_ms);
            let freqs = [
                spec.suggested_rgb_spread_hz[0].round().max(3.0),
                spec.suggested_rgb_spread_hz[1].round().max(6.0),
                spec.suggested_rgb_spread_hz[2].round().max(10.0),
            ];
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }
            let [low_band, mid_band, high_band] = compute_gsd_rgb_fused_bricks(
                &recon.brick,
                dt_ms,
                freqs,
                cycles,
                phase_deg,
                gsd_mode,
                max_filter_len,
            );
            let rgb = SpectralRgbResult {
                low_band,
                mid_band,
                high_band,
                bands_hz: [
                    (freqs[0], freqs[0]),
                    (freqs[1], freqs[1]),
                    (freqs[2], freqs[2]),
                ],
            };
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking((spec, freqs, recon.strides, rgb, ms));
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok((spec, freqs, strides, rgb, ms)) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    this.rgb_dialog.spectrum = Some(spec);
                    this.rgb_dialog.spectrum_vol_id = Some(active_id);
                    this.rgb_dialog.freqs_hz = freqs;
                    this.rgb_dialog.configured = true;
                    let phash = this.rgb_dialog.gsd_volume_hash();
                    this.spectral_rgb_cache = Some((active_id.0, phash, strides, rgb));
                    let already_map = this
                        .active_viz_window()
                        .is_some_and(|t| t.kind == crate::viz_tabs::VizWindowKind::Map2D);
                    if !already_map {
                        this.add_map_tab();
                    }
                    if let Some(tab) = this.active_viz_window_mut() {
                        tab.map_mode = target_mode;
                    }
                    this.map_attr_cache_key = None;
                    this.record_compute_duration("GSD RGB", ms);
                    this.push_toast(
                        ToastLevel::Success,
                        format!(
                            "Spectral RGB ({:.0}/{:.0}/{:.0} Hz) ready in {ms:.0} ms — refine via Agent Chat",
                            freqs[0], freqs[1], freqs[2]
                        ),
                    );
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Synchronous RGB blend application used by MCP `seistect_configure_rgb_blend`.
    pub fn apply_rgb_blend_dialog(&mut self) {
        self.rgb_dialog.configured = true;
        self.rgb_dialog.open = false;
        if self.rgb_dialog.source_mode == RgbSourceMode::OnTheFlyGsd
            && self.rgb_dialog.save_gsd_volumes
        {
            let vid = self.rgb_dialog.input_volume_id;
            let entry = self
                .volumes
                .get(vid)
                .cloned()
                .unwrap_or_else(|| self.volumes.active().clone());
            let s = entry.store.survey().clone();
            let freqs = self.rgb_dialog.freqs_hz;
            let pfx = seis_attrib::derive_volume_prefix(&entry.meta.name);
            let m = match self.rgb_dialog.gsd_mode {
                GsdMode::Convolution => "Conv",
                GsdMode::Correlation => "Corr",
            };
            let prov = format!(
                "GSD ({:.0}c, {:+.0}°, {m}) from {}",
                self.rgb_dialog.cycles, self.rgb_dialog.phase_deg, entry.meta.name
            );
            let ctx_dummy = seis_ops::ExecContext::default();
            if let Ok(recon) = seis_runtime::read_recon_volume_full_z(
                entry.store.as_ref(),
                &s,
                3_000_000,
                &ctx_dummy,
            ) {
                let [low_band, mid_band, high_band] = compute_gsd_rgb_fused_bricks(
                    &recon.brick,
                    recon.survey.z.step.max(1.0),
                    freqs,
                    self.rgb_dialog.cycles,
                    self.rgb_dialog.phase_deg,
                    self.rgb_dialog.gsd_mode,
                    self.rgb_dialog.max_filter_len,
                );
                let rgb = SpectralRgbResult {
                    low_band,
                    mid_band,
                    high_band,
                    bands_hz: [
                        (freqs[0], freqs[0]),
                        (freqs[1], freqs[1]),
                        (freqs[2], freqs[2]),
                    ],
                };
                if recon.strides == [1, 1, 1] {
                    let id_r = self.volumes.upsert(
                        format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[0]),
                        VolumeRole::Attribute,
                        "RAM GSD",
                        &prov,
                        Arc::new(InMemoryVolume::new(s.clone(), rgb.low_band.clone())),
                    );
                    let id_g = self.volumes.upsert(
                        format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[1]),
                        VolumeRole::Attribute,
                        "RAM GSD",
                        &prov,
                        Arc::new(InMemoryVolume::new(s.clone(), rgb.mid_band.clone())),
                    );
                    let id_b = self.volumes.upsert(
                        format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[2]),
                        VolumeRole::Attribute,
                        "RAM GSD",
                        &prov,
                        Arc::new(InMemoryVolume::new(s.clone(), rgb.high_band.clone())),
                    );
                    self.rgb_dialog.vol_r_id = id_r;
                    self.rgb_dialog.vol_g_id = id_g;
                    self.rgb_dialog.vol_b_id = id_b;
                } else {
                    // Stream full-resolution GSD R/G/B cubes out-of-core to .sbrk (16 MB peak RAM!)
                    let base_dir = if self.project.is_unassigned() {
                        std::env::temp_dir().join("seistect_gsd")
                    } else {
                        self.project.volumes_dir()
                    };
                    let stamp = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    let p_r = base_dir.join(format!("gsd_r_{:.0}hz_{stamp}.sbrk", freqs[0]));
                    let p_g = base_dir.join(format!("gsd_g_{:.0}hz_{stamp}.sbrk", freqs[1]));
                    let p_b = base_dir.join(format!("gsd_b_{:.0}hz_{stamp}.sbrk", freqs[2]));
                    if let (Ok(mut wr), Ok(mut wg), Ok(mut wb)) = (
                        BrickedVolumeWriter::create(&p_r, s.clone(), DEFAULT_BRICK_DIM),
                        BrickedVolumeWriter::create(&p_g, s.clone(), DEFAULT_BRICK_DIM),
                        BrickedVolumeWriter::create(&p_b, s.clone(), DEFAULT_BRICK_DIM),
                    ) {
                        let b = DEFAULT_BRICK_DIM;
                        let n_il = s.n_il();
                        let n_xl = s.n_xl();
                        let n_z = s.n_z();
                        let dt_ms = s.z.step.max(1.0);
                        let mut ok = true;
                        for (bi, il0) in (0..n_il).step_by(b).enumerate() {
                            let il1 = (il0 + b).min(n_il);
                            for (bx, xl0) in (0..n_xl).step_by(b).enumerate() {
                                let xl1 = (xl0 + b).min(n_xl);
                                let col = entry.store.read_brick(TrcKeyZSampling {
                                    il_start: il0,
                                    il_end: il1,
                                    xl_start: xl0,
                                    xl_end: xl1,
                                    z_start: 0,
                                    z_end: n_z,
                                });
                                let n = col.data.len();
                                let mut dr = vec![0.0f32; n];
                                let mut dg = vec![0.0f32; n];
                                let mut db = vec![0.0f32; n];
                                compute_gsd_rgb_fused_into(
                                    &col.data,
                                    n_z,
                                    dt_ms,
                                    freqs,
                                    self.rgb_dialog.cycles,
                                    self.rgb_dialog.phase_deg,
                                    self.rgb_dialog.gsd_mode,
                                    self.rgb_dialog.max_filter_len,
                                    &mut dr,
                                    &mut dg,
                                    &mut db,
                                );
                                let ni = il1 - il0;
                                let nx = xl1 - xl0;
                                for (bz, z0) in (0..n_z).step_by(b).enumerate() {
                                    let z1 = (z0 + b).min(n_z);
                                    let nz_b = z1 - z0;
                                    let mut sr = VolumeBrick::zeros(ni, nx, nz_b);
                                    let mut sg = VolumeBrick::zeros(ni, nx, nz_b);
                                    let mut sb = VolumeBrick::zeros(ni, nx, nz_b);
                                    for i in 0..ni {
                                        for x in 0..nx {
                                            let off = (i * nx + x) * n_z;
                                            sr.trace_mut(i, x).copy_from_slice(&dr[off + z0..off + z1]);
                                            sg.trace_mut(i, x).copy_from_slice(&dg[off + z0..off + z1]);
                                            sb.trace_mut(i, x).copy_from_slice(&db[off + z0..off + z1]);
                                        }
                                    }
                                    if wr.write_brick(bi, bx, bz, &sr).is_err()
                                        || wg.write_brick(bi, bx, bz, &sg).is_err()
                                        || wb.write_brick(bi, bx, bz, &sb).is_err()
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if ok
                            && let (Ok(vr), Ok(vg), Ok(vb)) = (wr.finish(), wg.finish(), wb.finish())
                        {
                            let id_r = self.volumes.upsert(
                                format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[0]),
                                VolumeRole::Attribute,
                                "Bricked GSD",
                                &prov,
                                Arc::new(vr),
                            );
                            let id_g = self.volumes.upsert(
                                format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[1]),
                                VolumeRole::Attribute,
                                "Bricked GSD",
                                &prov,
                                Arc::new(vg),
                            );
                            let id_b = self.volumes.upsert(
                                format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[2]),
                                VolumeRole::Attribute,
                                "Bricked GSD",
                                &prov,
                                Arc::new(vb),
                            );
                            self.rgb_dialog.vol_r_id = id_r;
                            self.rgb_dialog.vol_g_id = id_g;
                            self.rgb_dialog.vol_b_id = id_b;
                        }
                    }
                }
                let phash = self.rgb_dialog.gsd_volume_hash();
                self.spectral_rgb_cache = Some((vid.0, phash, recon.strides, rgb));
            }
        }

        let target_mode = match self.rgb_dialog.geometry {
            RgbProbeGeometry::ZSlice => Map2DMode::SpectralRgb,
            RgbProbeGeometry::SingleHorizon | RgbProbeGeometry::ProportionalStratal => {
                Map2DMode::HorizonProbeRgb
            }
        };
        let already_map = self
            .active_viz_window()
            .is_some_and(|t| t.kind == crate::viz_tabs::VizWindowKind::Map2D);
        if !already_map {
            self.add_map_tab();
        }
        if let Some(tab) = self.active_viz_window_mut() {
            tab.map_mode = target_mode;
        }
        self.map_attr_cache_key = None;
        self.status_msg = format!(
            "Applied RGB Blend ({:.0}/{:.0}/{:.0} Hz) in {} mode",
            self.rgb_dialog.freqs_hz[0],
            self.rgb_dialog.freqs_hz[1],
            self.rgb_dialog.freqs_hz[2],
            target_mode.label()
        );
    }
}
