use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgb, rgba,
};
use seis_attrib::{
    AmplitudeSpectrum, GsdMode, compute_amplitude_spectrum, compute_gsd_rgb,
    compute_gsd_rgb_with_backend,
};
use seis_core::TrcKeyZSampling;
use seis_io::{InMemoryVolume, VolumeId, VolumeRole};
use serde::{Deserialize, Serialize};

use crate::icons::{Icon, icon};
use crate::state::SeisWorkstation;
use crate::theme::{
    ACCENT_BLUE, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE, BG_ACTIVE_TINT,
    BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::viz_tabs::Map2DMode;

/// Where the 3 RGB channels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbSourceMode {
    /// Compute 3 GSD frequencies on the fly from a chosen unstretched seismic volume.
    OnTheFlyGsd,
    /// Blend any 3 existing 3D volumes already registered in the Input Tree.
    ExistingVolumes,
}

/// Geometry along which the 3 RGB channels are extracted into a 2D plan map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbProbeGeometry {
    /// Horizontal planar Z-slice (scrubs with the active Z-slice index).
    ZSlice,
    /// Single interpreted horizon surface with a narrow vertical extraction window.
    SingleHorizon,
    /// Proportional stratal slice between explicit Top and Base horizons (`alpha` in 0..1).
    ProportionalStratal,
}

/// Color normalization strategy for combining the 3 channels into RGB.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RgbScalingMode {
    /// Uses a shared minimum floor across the 3 channels so a weak noise-only frequency
    /// band cannot be stretched to full brightness.
    Balanced,
    /// Normalizes each R/G/B channel independently to its own upper percentile clip.
    Independent,
}

/// Full explicit configuration for an RGB Spectral Blend or Horizon/Stratal RGB Probe.
#[derive(Debug, Clone)]
pub struct RgbBlendDialogState {
    pub open: bool,
    /// Becomes `true` only once the user explicitly confirms an RGB configuration.
    pub configured: bool,
    pub source_mode: RgbSourceMode,
    pub geometry: RgbProbeGeometry,

    // On-the-fly GSD source settings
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

    // Existing-volumes blend settings (explicit R, G, B volume IDs)
    pub vol_r_id: VolumeId,
    pub vol_g_id: VolumeId,
    pub vol_b_id: VolumeId,

    // Horizon / Stratal extraction settings
    pub horizon_idx: usize,
    pub top_horizon_idx: usize,
    pub base_horizon_idx: usize,
    pub stratal_alpha: f32,
    pub probe_half_window: usize,
    pub smooth_horizon: bool,
    pub fill_horizon_gaps: bool,

    // Display scaling settings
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
    /// Hash of the 3-band GSD volume parameters (for invalidating cached 3D GSD cubes).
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

    /// Full hash of all render-affecting parameters (for 2D map image caching).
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
    /// Ensure amplitude spectrum readout is up-to-date for `rgb_dialog.input_volume_id`.
    #[allow(dead_code)]
    fn refresh_rgb_dialog_spectrum(&mut self, auto_fill_freqs: bool) {
        let vid = self.rgb_dialog.input_volume_id;
        if self.rgb_dialog.spectrum_vol_id != Some(vid) || self.rgb_dialog.spectrum.is_none() {
            let entry = self
                .volumes
                .get(vid)
                .cloned()
                .unwrap_or_else(|| self.volumes.active().clone());
            let s = entry.store.survey().clone();
            let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
            let spec = compute_amplitude_spectrum(&brick, s.z.step.max(1.0));
            if auto_fill_freqs {
                self.rgb_dialog.freqs_hz = [
                    spec.suggested_rgb_spread_hz[0].round().max(3.0),
                    spec.suggested_rgb_spread_hz[1].round().max(6.0),
                    spec.suggested_rgb_spread_hz[2].round().max(10.0),
                ];
            }
            self.rgb_dialog.spectrum = Some(spec);
            self.rgb_dialog.spectrum_vol_id = Some(vid);
        } else if auto_fill_freqs
            && let Some(spec) = &self.rgb_dialog.spectrum
        {
            self.rgb_dialog.freqs_hz = [
                spec.suggested_rgb_spread_hz[0].round().max(3.0),
                spec.suggested_rgb_spread_hz[1].round().max(6.0),
                spec.suggested_rgb_spread_hz[2].round().max(10.0),
            ];
        }
    }

    /// Compute the volume amplitude spectrum asynchronously so switching input volumes in the
    /// RGB Blend modal never stalls the UI thread.
    pub fn refresh_rgb_dialog_spectrum_async(
        &mut self,
        auto_fill_freqs: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let vid = self.rgb_dialog.input_volume_id;
        if self.rgb_dialog.spectrum_vol_id == Some(vid) && self.rgb_dialog.spectrum.is_some() {
            if auto_fill_freqs
                && let Some(spec) = &self.rgb_dialog.spectrum
            {
                self.rgb_dialog.freqs_hz = [
                    spec.suggested_rgb_spread_hz[0].round().max(3.0),
                    spec.suggested_rgb_spread_hz[1].round().max(6.0),
                    spec.suggested_rgb_spread_hz[2].round().max(10.0),
                ];
            }
            return;
        }
        let entry = self
            .volumes
            .get(vid)
            .cloned()
            .unwrap_or_else(|| self.volumes.active().clone());
        let store = entry.store.clone();
        let s = store.survey().clone();
        self.rgb_dialog.spectrum = None;
        self.rgb_dialog.spectrum_vol_id = None;
        self.rgb_dialog.spectrum_loading = true;
        let (tx, rx) = async_channel::bounded::<AmplitudeSpectrum>(1);
        std::thread::spawn(move || {
            let brick = store.read_brick(TrcKeyZSampling::full(&s));
            let spec = compute_amplitude_spectrum(&brick, s.z.step.max(1.0));
            let _ = tx.send_blocking(spec);
        });
        cx.spawn_in(window, async move |this, cx| {
            if let Ok(spec) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    if this.rgb_dialog.input_volume_id == vid {
                        this.rgb_dialog.spectrum_loading = false;
                        if auto_fill_freqs {
                            this.rgb_dialog.freqs_hz = [
                                spec.suggested_rgb_spread_hz[0].round().max(3.0),
                                spec.suggested_rgb_spread_hz[1].round().max(6.0),
                                spec.suggested_rgb_spread_hz[2].round().max(10.0),
                            ];
                        }
                        this.rgb_dialog.spectrum = Some(spec);
                        this.rgb_dialog.spectrum_vol_id = Some(vid);
                        cx.notify();
                    }
                });
            }
        })
        .detach();
    }

    /// Open the intentional RGB Blend & Horizon/Stratal Probe configuration dialog.
    #[allow(dead_code)]
    pub fn open_rgb_blend_dialog(&mut self, default_geometry: Option<RgbProbeGeometry>) {
        self.rgb_dialog.open = true;
        if let Some(g) = default_geometry {
            self.rgb_dialog.geometry = g;
        }
        if !self.rgb_dialog.configured {
            let active_id = self.volumes.active_id();
            self.rgb_dialog.input_volume_id = active_id;
            self.rgb_dialog.vol_r_id = active_id;
            self.rgb_dialog.vol_g_id = active_id;
            self.rgb_dialog.vol_b_id = active_id;
            if self.horizons.len() >= 2 {
                self.rgb_dialog.top_horizon_idx = 0;
                self.rgb_dialog.base_horizon_idx = 1;
            }
            self.rgb_dialog.horizon_idx = self.active_horizon.min(self.horizons.len().saturating_sub(1));
            self.refresh_rgb_dialog_spectrum(true);
        } else {
            self.refresh_rgb_dialog_spectrum(false);
        }
    }

    /// Async-friendly opener that avoids blocking the UI thread on full-brick spectrum measurement.
    pub fn open_rgb_blend_dialog_async(
        &mut self,
        default_geometry: Option<RgbProbeGeometry>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.rgb_dialog.open = true;
        if let Some(g) = default_geometry {
            self.rgb_dialog.geometry = g;
        }
        if !self.rgb_dialog.configured {
            let active_id = self.volumes.active_id();
            self.rgb_dialog.input_volume_id = active_id;
            self.rgb_dialog.vol_r_id = active_id;
            self.rgb_dialog.vol_g_id = active_id;
            self.rgb_dialog.vol_b_id = active_id;
            if self.horizons.len() >= 2 {
                self.rgb_dialog.top_horizon_idx = 0;
                self.rgb_dialog.base_horizon_idx = 1;
            }
            self.rgb_dialog.horizon_idx =
                self.active_horizon.min(self.horizons.len().saturating_sub(1));
            self.refresh_rgb_dialog_spectrum_async(true, window, cx);
        } else {
            self.refresh_rgb_dialog_spectrum_async(false, window, cx);
        }
    }

    /// Handle Escape/Enter while the RGB Blend dialog is open.
    pub fn handle_rgb_blend_dialog_key(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.rgb_dialog.open {
            return false;
        }
        match ev.keystroke.key.as_str() {
            "escape" => {
                self.rgb_dialog.open = false;
                true
            }
            "enter" | "return" => {
                self.apply_rgb_blend_dialog_async(window, cx);
                true
            }
            _ => true,
        }
    }

    /// Apply the user's RGB Blend / Probe configuration asynchronously so 3-band GSD spectral
    /// decomposition runs off the UI thread with full cancellation and toast feedback.
    pub fn apply_rgb_blend_dialog_async(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.rgb_dialog.geometry == RgbProbeGeometry::ProportionalStratal
            && self.horizons.len() < 2
        {
            self.push_toast(
                crate::state::ToastLevel::Warning,
                "Proportional Stratal RGB requires at least 2 horizons",
            );
            return;
        }

        let target_mode = match self.rgb_dialog.geometry {
            RgbProbeGeometry::ZSlice => Map2DMode::SpectralRgb,
            RgbProbeGeometry::SingleHorizon | RgbProbeGeometry::ProportionalStratal => {
                Map2DMode::HorizonProbeRgb
            }
        };

        if self.rgb_dialog.source_mode == RgbSourceMode::ExistingVolumes {
            self.apply_rgb_blend_dialog();
            return;
        }

        let vid = self.rgb_dialog.input_volume_id;
        let phash = self.rgb_dialog.gsd_volume_hash();
        let cache_hit = self
            .spectral_rgb_cache
            .as_ref()
            .is_some_and(|(cv, ch, _)| *cv == vid.0 && *ch == phash);
        if cache_hit && !self.rgb_dialog.save_gsd_volumes {
            self.apply_rgb_blend_dialog();
            return;
        }

        self.rgb_dialog.configured = true;
        self.rgb_dialog.open = false;

        let entry = self
            .volumes
            .get(vid)
            .cloned()
            .unwrap_or_else(|| self.volumes.active().clone());
        let store = entry.store.clone();
        let s = store.survey().clone();
        let entry_name = entry.meta.name.clone();
        let freqs = self.rgb_dialog.freqs_hz;
        let cycles = self.rgb_dialog.cycles;
        let phase_deg = self.rgb_dialog.phase_deg;
        let gsd_mode = self.rgb_dialog.gsd_mode;
        let max_filter_len = self.rgb_dialog.max_filter_len;
        let save_gsd_volumes = self.rgb_dialog.save_gsd_volumes;
        let backend = self.engine.backend_arc();

        let (job_id, cancel) = self.begin_bg_job(
            format!("Computing GSD RGB ({:.0}/{:.0}/{:.0} Hz)", freqs[0], freqs[1], freqs[2]),
            window,
            cx,
        );
        let (tx, rx) = async_channel::bounded::<(seis_attrib::SpectralRgbResult, f32)>(1);
        let cancel_bg = cancel.clone();
        let s_bg = s.clone();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let brick = store.read_brick(TrcKeyZSampling::full(&s_bg));
            if cancel_bg.load(Ordering::Relaxed) {
                return;
            }
            let rgb = compute_gsd_rgb_with_backend(
                &brick,
                s_bg.z.step.max(1.0),
                freqs,
                cycles,
                phase_deg,
                gsd_mode,
                max_filter_len,
                backend.as_ref(),
            );
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking((rgb, ms));
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok((rgb, ms)) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    if save_gsd_volumes {
                        let pfx = if entry_name.contains("F3") {
                            "F3".to_string()
                        } else {
                            entry_name
                                .split('(')
                                .next()
                                .unwrap_or("Seis")
                                .trim()
                                .replace(' ', "_")
                        };
                        let m = match gsd_mode {
                            GsdMode::Convolution => "Conv",
                            GsdMode::Correlation => "Corr",
                        };
                        let prov = format!(
                            "GSD ({cycles:.0}c, {phase_deg:+.0}°, {m}) from {entry_name}"
                        );
                        let id_r = this.volumes.upsert(
                            format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[0]),
                            VolumeRole::Attribute,
                            "RAM GSD",
                            &prov,
                            Arc::new(InMemoryVolume::new(s.clone(), rgb.low_band.clone())),
                        );
                        let id_g = this.volumes.upsert(
                            format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[1]),
                            VolumeRole::Attribute,
                            "RAM GSD",
                            &prov,
                            Arc::new(InMemoryVolume::new(s.clone(), rgb.mid_band.clone())),
                        );
                        let id_b = this.volumes.upsert(
                            format!("{pfx}_GSD_{:.0}Hz_{m}", freqs[2]),
                            VolumeRole::Attribute,
                            "RAM GSD",
                            &prov,
                            Arc::new(InMemoryVolume::new(s, rgb.high_band.clone())),
                        );
                        this.rgb_dialog.vol_r_id = id_r;
                        this.rgb_dialog.vol_g_id = id_g;
                        this.rgb_dialog.vol_b_id = id_b;
                    }
                    this.spectral_rgb_cache = Some((vid.0, phash, rgb));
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
                        crate::state::ToastLevel::Success,
                        format!(
                            "Computed GSD RGB ({:.0}/{:.0}/{:.0} Hz) in {ms:.0} ms",
                            freqs[0], freqs[1], freqs[2]
                        ),
                    );
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// Apply the user's explicit RGB Blend / Probe configuration, optionally materialize
    /// the 3 GSD cubes into the Input Tree, and open/update the 2D Map view.
    pub fn apply_rgb_blend_dialog(&mut self) {
        self.rgb_dialog.configured = true;
        self.rgb_dialog.open = false;

        // If user opted to materialize the 3 GSD frequency cubes as real volumes in the Input Tree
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
            let brick = entry.store.read_brick(TrcKeyZSampling::full(&s));
            let freqs = self.rgb_dialog.freqs_hz;
            let rgb = compute_gsd_rgb(
                &brick,
                s.z.step.max(1.0),
                freqs,
                self.rgb_dialog.cycles,
                self.rgb_dialog.phase_deg,
                self.rgb_dialog.gsd_mode,
                self.rgb_dialog.max_filter_len,
                &mut self.engine,
            );
            let pfx = if entry.meta.name.contains("F3") {
                "F3".to_string()
            } else {
                entry
                    .meta
                    .name
                    .split('(')
                    .next()
                    .unwrap_or("Seis")
                    .trim()
                    .replace(' ', "_")
            };
            let m = match self.rgb_dialog.gsd_mode {
                GsdMode::Convolution => "Conv",
                GsdMode::Correlation => "Corr",
            };
            let prov = format!(
                "GSD ({:.0}c, {:+.0}°, {m}) from {}",
                self.rgb_dialog.cycles, self.rgb_dialog.phase_deg, entry.meta.name
            );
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
                Arc::new(InMemoryVolume::new(s, rgb.high_band.clone())),
            );
            self.rgb_dialog.vol_r_id = id_r;
            self.rgb_dialog.vol_g_id = id_g;
            self.rgb_dialog.vol_b_id = id_b;
            let phash = self.rgb_dialog.gsd_volume_hash();
            self.spectral_rgb_cache = Some((vid.0, phash, rgb));
        }

        let target_mode = match self.rgb_dialog.geometry {
            RgbProbeGeometry::ZSlice => Map2DMode::SpectralRgb,
            RgbProbeGeometry::SingleHorizon | RgbProbeGeometry::ProportionalStratal => {
                Map2DMode::HorizonProbeRgb
            }
        };

        // Reuse active Map2D tab if already focused, otherwise open a new Map2D tab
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
        self.status_msg = match self.rgb_dialog.source_mode {
            RgbSourceMode::OnTheFlyGsd => format!(
                "Applied GSD RGB ({:.0}/{:.0}/{:.0} Hz) in {} mode",
                self.rgb_dialog.freqs_hz[0],
                self.rgb_dialog.freqs_hz[1],
                self.rgb_dialog.freqs_hz[2],
                target_mode.label()
            ),
            RgbSourceMode::ExistingVolumes => {
                format!("Applied 3-Volume RGB Blend in {} mode", target_mode.label())
            }
        };
    }

    /// Render the intentional **RGB Blend & Horizon/Stratal Probe** configuration modal.
    pub fn render_rgb_blend_dialog(&self, cx: &mut Context<Self>) -> AnyElement {
        let d = &self.rgb_dialog;

        let pill = |id: &'static str,
                    lbl: &'static str,
                    active: bool,
                    accent: u32,
                    on_click: Box<dyn Fn(&gpui::MouseDownEvent, &mut gpui::Window, &mut gpui::App)>|
         -> AnyElement {
            div()
                .id(id)
                .flex_1()
                .py(px(5.))
                .px(px(8.))
                .rounded(px(6.))
                .bg(if active { c(accent) } else { c(BG_CONTROL) })
                .hover(move |s| {
                    if active {
                        s.bg(c(accent))
                    } else {
                        s.bg(c(BG_HOVER))
                    }
                })
                .border_1()
                .border_color(if active {
                    c(accent)
                } else {
                    c(BORDER_SUBTLE)
                })
                .cursor_pointer()
                .flex()
                .justify_center()
                .text_size(px(11.))
                .font_weight(if active {
                    gpui::FontWeight::SEMIBOLD
                } else {
                    gpui::FontWeight::NORMAL
                })
                .text_color(if active {
                    if accent == ACCENT_BLUE {
                        rgb(0xffffff)
                    } else {
                        rgb(0x0b0e14)
                    }
                } else {
                    c(TEXT_SECONDARY)
                })
                .on_mouse_down(MouseButton::Left, move |ev, w, cx| on_click(ev, w, cx))
                .child(lbl)
                .into_any_element()
        };

        // 1. Source Mode Selector (On-the-Fly GSD vs. Blend 3 Existing Volumes)
        let source_row = div()
            .flex()
            .gap(px(6.))
            .child(pill(
                "rgb-src-gsd",
                "On-the-Fly GSD Spectral",
                d.source_mode == RgbSourceMode::OnTheFlyGsd,
                ACCENT_BLUE,
                Box::new(cx.listener(|this, _, window, cx| {
                    this.rgb_dialog.source_mode = RgbSourceMode::OnTheFlyGsd;
                    this.refresh_rgb_dialog_spectrum_async(false, window, cx);
                    cx.notify();
                })),
            ))
            .child(pill(
                "rgb-src-vols",
                "Blend 3 Existing Volumes",
                d.source_mode == RgbSourceMode::ExistingVolumes,
                ACCENT_BLUE,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.rgb_dialog.source_mode = RgbSourceMode::ExistingVolumes;
                    cx.notify();
                })),
            ));

        // 2. Source-Specific Configuration Panel
        let mut source_panel = div()
            .p(px(10.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(7.));

        if d.source_mode == RgbSourceMode::OnTheFlyGsd {
            // Input volume selector chips
            let mut in_vols = div().flex().flex_wrap().gap(px(4.));
            for e in self.volumes.entries() {
                let vid = e.meta.id;
                let sel = vid == d.input_volume_id;
                let vname = e.meta.name.clone();
                in_vols = in_vols.child(
                    div()
                        .id(("rgb-in-v", vid.0))
                        .px(px(7.))
                        .py(px(3.5))
                        .rounded(px(5.))
                        .bg(if sel { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                        .border_1()
                        .border_color(if sel { c(ACCENT_INLINE) } else { c(BORDER_SUBTLE) })
                        .cursor_pointer()
                        .text_size(px(10.5))
                        .text_color(if sel { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.rgb_dialog.input_volume_id = vid;
                                this.refresh_rgb_dialog_spectrum_async(true, window, cx);
                                cx.notify();
                            }),
                        )
                        .child(vname),
                );
            }

            let spec_banner = if let Some(sp) = &d.spectrum {
                format!(
                    "Volume Spectrum: Dom {:.1} Hz · Usable BW {:.1}–{:.1} Hz ({:.2} oct) · DC {:.1}%",
                    sp.dominant_freq_hz,
                    sp.bandwidth_low_hz,
                    sp.bandwidth_high_hz,
                    sp.octave_bandwidth,
                    sp.dc_ratio * 100.0
                )
            } else if d.spectrum_loading {
                "Measuring volume amplitude spectrum...".into()
            } else {
                "Spectrum not measured yet".into()
            };

            let freq_row = |ch: usize, lbl: &'static str, col: u32, hz: f32| {
                let step_chip = |id_tag: &'static str, delta: f32, txt: &'static str| {
                    div()
                        .id((id_tag, ch))
                        .px(px(6.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(c(BG_CONTROL))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .text_size(px(10.))
                        .text_color(c(TEXT_PRIMARY))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.rgb_dialog.freqs_hz[ch] =
                                    (this.rgb_dialog.freqs_hz[ch] + delta).clamp(2.0, 120.0);
                                cx.notify();
                            }),
                        )
                        .child(txt)
                };
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(col))
                            .child(format!("{lbl}: {hz:.0} Hz")),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(3.))
                            .child(step_chip("rgb-f-dn5", -5.0, "−5"))
                            .child(step_chip("rgb-f-dn1", -1.0, "−1"))
                            .child(step_chip("rgb-f-up1", 1.0, "+1"))
                            .child(step_chip("rgb-f-up5", 5.0, "+5")),
                    )
            };

            // Live visual Amplitude Spectrum plot with R / G / B frequency markers!
            let spec_plot = if let Some(sp) = &d.spectrum
                && sp.amplitudes.len() >= 4
            {
                let amps = sp.amplitudes.clone();
                let freqs = sp.freqs_hz.clone();
                let f_max = freqs.last().copied().unwrap_or(100.0).max(1.0);
                let a_max = amps.iter().copied().fold(1e-6f32, f32::max);
                let rgb_f = d.freqs_hz;
                Some(
                    div()
                        .w_full()
                        .h(px(62.))
                        .rounded(px(6.))
                        .bg(c(0x0b0f17))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .overflow_hidden()
                        .child(
                            gpui::canvas(
                                |_, _, _| {},
                                move |bounds, _, window, _| {
                                    let ox = f32::from(bounds.origin.x);
                                    let oy = f32::from(bounds.origin.y);
                                    let w = f32::from(bounds.size.width).max(1.0);
                                    let h = f32::from(bounds.size.height).max(1.0);
                                    let mut pb = gpui::PathBuilder::stroke(px(1.5));
                                    for (i, (&f, &a)) in freqs.iter().zip(amps.iter()).enumerate() {
                                        let x = ox + (f / f_max).clamp(0.0, 1.0) * w;
                                        let y = oy + (1.0 - (a / a_max).clamp(0.0, 1.0)) * (h - 6.0) + 3.0;
                                        if i == 0 {
                                            pb.move_to(gpui::point(px(x), px(y)));
                                        } else {
                                            pb.line_to(gpui::point(px(x), px(y)));
                                        }
                                    }
                                    if let Ok(path) = pb.build() {
                                        window.paint_path(path, c(ACCENT_ZSLICE));
                                    }
                                    for (fi, col) in [
                                        (rgb_f[0], rgb(0xf87171)),
                                        (rgb_f[1], rgb(0x4ade80)),
                                        (rgb_f[2], rgb(0x60a5fa)),
                                    ] {
                                        let mx = ox + (fi / f_max).clamp(0.0, 1.0) * w;
                                        window.paint_quad(gpui::fill(
                                            gpui::Bounds::new(
                                                gpui::point(px(mx), px(oy)),
                                                gpui::size(px(1.8), px(h)),
                                            ),
                                            col,
                                        ));
                                    }
                                },
                            )
                            .size_full(),
                        ),
                )
            } else {
                None
            };

            let is_conv = d.gsd_mode == GsdMode::Convolution;
            source_panel = source_panel
                .child(
                    div()
                        .text_size(px(10.))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(TEXT_MUTED))
                        .child("INPUT UNSTRETCHED SEISMIC VOLUME"),
                )
                .child(in_vols);
            if let Some(plot_el) = spec_plot {
                source_panel = source_panel.child(plot_el);
            }
            source_panel = source_panel
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.))
                        .child(
                            div()
                                .text_size(px(10.))
                                .text_color(c(ACCENT_ZSLICE))
                                .child(spec_banner),
                        )
                        .child(
                            div()
                                .id("rgb-snap-spec")
                                .px(px(7.))
                                .py(px(2.5))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .border_1()
                                .border_color(c(ACCENT_ZSLICE))
                                .cursor_pointer()
                                .text_size(px(9.5))
                                .text_color(c(ACCENT_ZSLICE))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, window, cx| {
                                        this.refresh_rgb_dialog_spectrum_async(true, window, cx);
                                        cx.notify();
                                    }),
                                )
                                .child("Snap to Usable BW"),
                        ),
                )
                .child(freq_row(0, "Red (Low Freq)", 0xf87171, d.freqs_hz[0]))
                .child(freq_row(1, "Green (Mid Freq)", 0x4ade80, d.freqs_hz[1]))
                .child(freq_row(2, "Blue (High Freq)", 0x60a5fa, d.freqs_hz[2]))
                .child(
                    div()
                        .flex()
                        .gap(px(5.))
                        .child(pill(
                            "rgb-gsd-conv",
                            "Convolution (Smooth Env)",
                            is_conv,
                            ACCENT_WELL,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.rgb_dialog.gsd_mode = GsdMode::Convolution;
                                cx.notify();
                            })),
                        ))
                        .child(pill(
                            "rgb-gsd-corr",
                            "Correlation (2× Res, Phase)",
                            !is_conv,
                            ACCENT_HORIZON,
                            Box::new(cx.listener(|this, _, _, cx| {
                                this.rgb_dialog.gsd_mode = GsdMode::Correlation;
                                cx.notify();
                            })),
                        )),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .text_color(c(TEXT_MUTED))
                                        .child("Cycles:"),
                                )
                                .children([2.0f32, 3.0, 5.0, 8.0].into_iter().enumerate().map(
                                    |(ci, cyc)| {
                                        let act = (d.cycles - cyc).abs() < 0.25;
                                        div()
                                            .id(("rgb-cyc", ci))
                                            .px(px(6.))
                                            .py(px(2.))
                                            .rounded(px(4.))
                                            .bg(if act {
                                                c(ACCENT_ZSLICE)
                                            } else {
                                                c(BG_CONTROL)
                                            })
                                            .cursor_pointer()
                                            .text_size(px(10.))
                                            .text_color(if act {
                                                rgb(0x0b0e14)
                                            } else {
                                                c(TEXT_SECONDARY)
                                            })
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, _, cx| {
                                                    this.rgb_dialog.cycles = cyc;
                                                    cx.notify();
                                                }),
                                            )
                                            .child(format!("{cyc:.0}c"))
                                    },
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.))
                                .child(
                                    div()
                                        .text_size(px(10.))
                                        .text_color(c(TEXT_MUTED))
                                        .child("Phase:"),
                                )
                                .children(
                                    [(0.0f32, "0°"), (90.0, "+90°"), (-90.0, "-90°")]
                                        .into_iter()
                                        .enumerate()
                                        .map(|(pi, (deg, lbl))| {
                                            let act = (d.phase_deg - deg).abs() < 1.0;
                                            div()
                                                .id(("rgb-ph", pi))
                                                .px(px(6.))
                                                .py(px(2.))
                                                .rounded(px(4.))
                                                .bg(if act {
                                                    c(ACCENT_HORIZON)
                                                } else {
                                                    c(BG_CONTROL)
                                                })
                                                .cursor_pointer()
                                                .text_size(px(10.))
                                                .text_color(if act {
                                                    rgb(0x0b0e14)
                                                } else {
                                                    c(TEXT_SECONDARY)
                                                })
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        this.rgb_dialog.phase_deg = deg;
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(lbl)
                                        }),
                                ),
                        ),
                )
                .child(
                    div()
                        .id("rgb-save-vols")
                        .flex()
                        .items_center()
                        .gap(px(6.))
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.rgb_dialog.save_gsd_volumes =
                                    !this.rgb_dialog.save_gsd_volumes;
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .w(px(13.))
                                .h(px(13.))
                                .rounded(px(3.))
                                .bg(if d.save_gsd_volumes {
                                    c(ACCENT_WELL)
                                } else {
                                    c(BG_CONTROL)
                                })
                                .border_1()
                                .border_color(if d.save_gsd_volumes {
                                    c(ACCENT_WELL)
                                } else {
                                    c(BORDER_STRONG)
                                })
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(9.5))
                                .text_color(rgb(0x0b0e14))
                                .child(if d.save_gsd_volumes { "✓" } else { "" }),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_SECONDARY))
                                .child("Also save these 3 GSD cubes as volumes in Input Tree"),
                        ),
                );
        } else {
            // Existing 3-Volume RGB channel picker
            let vol_picker_row = |ch: usize, lbl: &'static str, col: u32, cur_id: VolumeId| {
                let mut chips = div().flex().flex_wrap().gap(px(4.));
                for e in self.volumes.entries() {
                    let vid = e.meta.id;
                    let sel = vid == cur_id;
                    let vname = e.meta.name.clone();
                    chips = chips.child(
                        div()
                            .id(("rgb-ch-v", ch * 1000 + vid.0))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(4.))
                            .bg(if sel { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                            .border_1()
                            .border_color(if sel { c(col) } else { c(BORDER_SUBTLE) })
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(if sel { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    match ch {
                                        0 => this.rgb_dialog.vol_r_id = vid,
                                        1 => this.rgb_dialog.vol_g_id = vid,
                                        _ => this.rgb_dialog.vol_b_id = vid,
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(vname),
                    );
                }
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .child(
                        div()
                            .text_size(px(10.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(col))
                            .child(lbl),
                    )
                    .child(chips)
            };
            source_panel = source_panel
                .child(vol_picker_row(0, "RED CHANNEL VOLUME", 0xf87171, d.vol_r_id))
                .child(vol_picker_row(1, "GREEN CHANNEL VOLUME", 0x4ade80, d.vol_g_id))
                .child(vol_picker_row(2, "BLUE CHANNEL VOLUME", 0x60a5fa, d.vol_b_id));
        }

        // 3. Extraction Geometry Selector (Explicit Z-Slice / Single Horizon / Proportional Stratal)
        let geom_row = div()
            .flex()
            .gap(px(5.))
            .child(pill(
                "rgb-g-z",
                "Planar Z-Slice",
                d.geometry == RgbProbeGeometry::ZSlice,
                ACCENT_ZSLICE,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.rgb_dialog.geometry = RgbProbeGeometry::ZSlice;
                    cx.notify();
                })),
            ))
            .child(pill(
                "rgb-g-hor",
                "Single Horizon Probe",
                d.geometry == RgbProbeGeometry::SingleHorizon,
                ACCENT_HORIZON,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.rgb_dialog.geometry = RgbProbeGeometry::SingleHorizon;
                    cx.notify();
                })),
            ))
            .child(pill(
                "rgb-g-strat",
                "Top→Base Stratal Probe",
                d.geometry == RgbProbeGeometry::ProportionalStratal,
                ACCENT_WELL,
                Box::new(cx.listener(|this, _, _, cx| {
                    this.rgb_dialog.geometry = RgbProbeGeometry::ProportionalStratal;
                    cx.notify();
                })),
            ));

        let mut geom_panel = div()
            .p(px(10.))
            .rounded(px(8.))
            .bg(c(BG_CARD))
            .border_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .gap(px(6.));

        match d.geometry {
            RgbProbeGeometry::ZSlice => {
                geom_panel = geom_panel.child(
                    div()
                        .text_size(px(10.5))
                        .text_color(c(TEXT_MUTED))
                        .child("Extracts a planar horizontal slice at the active Z index (scrub live using the Z slider)."),
                );
            }
            RgbProbeGeometry::SingleHorizon | RgbProbeGeometry::ProportionalStratal => {
                if self.horizons.is_empty()
                    || (d.geometry == RgbProbeGeometry::ProportionalStratal
                        && self.horizons.len() < 2)
                {
                    geom_panel = geom_panel.child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(ACCENT_HORIZON))
                            .child(if d.geometry == RgbProbeGeometry::ProportionalStratal {
                                "Proportional Stratal requires at least 2 horizons (Top & Base) — pick another horizon or use Single Horizon / Z-Slice."
                            } else {
                                "No interpreted horizons yet — pick a horizon first or use Planar Z-Slice."
                            }),
                    );
                } else {
                    if d.geometry == RgbProbeGeometry::SingleHorizon {
                        let mut h_chips = div().flex().flex_wrap().gap(px(4.));
                        for (hi, h) in self.horizons.iter().enumerate() {
                            let sel = hi == d.horizon_idx;
                            let hname = h.name.clone();
                            h_chips = h_chips.child(
                                div()
                                    .id(("rgb-sh", hi))
                                    .px(px(8.))
                                    .py(px(3.5))
                                    .rounded(px(5.))
                                    .bg(if sel { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                                    .border_1()
                                    .border_color(if sel {
                                        c(ACCENT_HORIZON)
                                    } else {
                                        c(BORDER_SUBTLE)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(10.5))
                                    .text_color(if sel {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.rgb_dialog.horizon_idx = hi;
                                            cx.notify();
                                        }),
                                    )
                                    .child(hname),
                            );
                        }
                        geom_panel = geom_panel
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child("TARGET HORIZON SURFACE"),
                            )
                            .child(h_chips);
                    } else {
                        let mut top_chips = div().flex().flex_wrap().gap(px(4.));
                        let mut base_chips = div().flex().flex_wrap().gap(px(4.));
                        for (hi, h) in self.horizons.iter().enumerate() {
                            let sel_t = hi == d.top_horizon_idx;
                            let sel_b = hi == d.base_horizon_idx;
                            let hname = h.name.clone();
                            let hname2 = h.name.clone();
                            top_chips = top_chips.child(
                                div()
                                    .id(("rgb-th", hi))
                                    .px(px(7.))
                                    .py(px(3.))
                                    .rounded(px(5.))
                                    .bg(if sel_t { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                                    .border_1()
                                    .border_color(if sel_t {
                                        c(ACCENT_HORIZON)
                                    } else {
                                        c(BORDER_SUBTLE)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(if sel_t {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.rgb_dialog.top_horizon_idx = hi;
                                            cx.notify();
                                        }),
                                    )
                                    .child(hname),
                            );
                            base_chips = base_chips.child(
                                div()
                                    .id(("rgb-bh", hi))
                                    .px(px(7.))
                                    .py(px(3.))
                                    .rounded(px(5.))
                                    .bg(if sel_b { c(BG_ACTIVE_TINT) } else { c(BG_CONTROL) })
                                    .border_1()
                                    .border_color(if sel_b {
                                        c(ACCENT_WELL)
                                    } else {
                                        c(BORDER_SUBTLE)
                                    })
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(if sel_b {
                                        c(TEXT_PRIMARY)
                                    } else {
                                        c(TEXT_SECONDARY)
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.rgb_dialog.base_horizon_idx = hi;
                                            cx.notify();
                                        }),
                                    )
                                    .child(hname2),
                            );
                        }
                        geom_panel = geom_panel
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child("TOP HORIZON (0%)"),
                            )
                            .child(top_chips)
                            .child(
                                div()
                                    .text_size(px(10.))
                                    .text_color(c(TEXT_MUTED))
                                    .child("BASE HORIZON (100%)"),
                            )
                            .child(base_chips)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(c(TEXT_SECONDARY))
                                            .child(format!(
                                                "Proportional Stratal Level α: {:.0}%",
                                                d.stratal_alpha * 100.0
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .gap(px(4.))
                                            .child(
                                                div()
                                                    .id("rgb-a-dn")
                                                    .px(px(7.))
                                                    .py(px(2.))
                                                    .rounded(px(4.))
                                                    .bg(c(BG_CONTROL))
                                                    .hover(|s| s.bg(c(BG_HOVER)))
                                                    .cursor_pointer()
                                                    .text_size(px(10.))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            this.rgb_dialog.stratal_alpha =
                                                                (this.rgb_dialog.stratal_alpha - 0.1)
                                                                    .clamp(0.0, 1.0);
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child("−10%"),
                                            )
                                            .child(
                                                div()
                                                    .id("rgb-a-up")
                                                    .px(px(7.))
                                                    .py(px(2.))
                                                    .rounded(px(4.))
                                                    .bg(c(BG_CONTROL))
                                                    .hover(|s| s.bg(c(BG_HOVER)))
                                                    .cursor_pointer()
                                                    .text_size(px(10.))
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(|this, _, _, cx| {
                                                            this.rgb_dialog.stratal_alpha =
                                                                (this.rgb_dialog.stratal_alpha + 0.1)
                                                                    .clamp(0.0, 1.0);
                                                            cx.notify();
                                                        }),
                                                    )
                                                    .child("+10%"),
                                            ),
                                    ),
                            );
                    }

                    // Window half-width + explicit surface conditioning checkboxes
                    geom_panel = geom_panel
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_SECONDARY))
                                        .child(format!(
                                            "Extraction Window: ±{} samples (RMS)",
                                            d.probe_half_window
                                        )),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap(px(4.))
                                        .child(
                                            div()
                                                .id("rgb-hw-dn")
                                                .px(px(7.))
                                                .py(px(2.))
                                                .rounded(px(4.))
                                                .bg(c(BG_CONTROL))
                                                .cursor_pointer()
                                                .text_size(px(10.))
                                                .text_color(c(TEXT_PRIMARY))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.rgb_dialog.probe_half_window = this
                                                            .rgb_dialog
                                                            .probe_half_window
                                                            .saturating_sub(1);
                                                        cx.notify();
                                                    }),
                                                )
                                                .child("−1"),
                                        )
                                        .child(
                                            div()
                                                .id("rgb-hw-up")
                                                .px(px(7.))
                                                .py(px(2.))
                                                .rounded(px(4.))
                                                .bg(c(BG_CONTROL))
                                                .cursor_pointer()
                                                .text_size(px(10.))
                                                .text_color(c(TEXT_PRIMARY))
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(|this, _, _, cx| {
                                                        this.rgb_dialog.probe_half_window =
                                                            (this.rgb_dialog.probe_half_window + 1)
                                                                .min(16);
                                                        cx.notify();
                                                    }),
                                                )
                                                .child("+1"),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(12.))
                                .child(
                                    div()
                                        .id("rgb-chk-smooth")
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                this.rgb_dialog.smooth_horizon =
                                                    !this.rgb_dialog.smooth_horizon;
                                                cx.notify();
                                            }),
                                        )
                                        .child(
                                            div()
                                                .w(px(13.))
                                                .h(px(13.))
                                                .rounded(px(3.))
                                                .bg(if d.smooth_horizon {
                                                    c(ACCENT_WELL)
                                                } else {
                                                    c(BG_CONTROL)
                                                })
                                                .border_1()
                                                .border_color(c(BORDER_STRONG))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .text_size(px(9.5))
                                                .text_color(rgb(0x0b0e14))
                                                .child(if d.smooth_horizon { "✓" } else { "" }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(c(TEXT_SECONDARY))
                                                .child("Smooth horizon surface (suppress MPE jitter)"),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("rgb-chk-fill")
                                        .flex()
                                        .items_center()
                                        .gap(px(5.))
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                this.rgb_dialog.fill_horizon_gaps =
                                                    !this.rgb_dialog.fill_horizon_gaps;
                                                cx.notify();
                                            }),
                                        )
                                        .child(
                                            div()
                                                .w(px(13.))
                                                .h(px(13.))
                                                .rounded(px(3.))
                                                .bg(if d.fill_horizon_gaps {
                                                    c(ACCENT_WELL)
                                                } else {
                                                    c(BG_CONTROL)
                                                })
                                                .border_1()
                                                .border_color(c(BORDER_STRONG))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .text_size(px(9.5))
                                                .text_color(rgb(0x0b0e14))
                                                .child(if d.fill_horizon_gaps { "✓" } else { "" }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(c(TEXT_SECONDARY))
                                                .child("Grid-fill unpicked gaps"),
                                        ),
                                ),
                        );
                }
            }
        }

        // 4. Display & Color Scaling Row
        let scaling_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(pill(
                        "rgb-sc-bal",
                        "Balanced Gain (Noise-Safe)",
                        d.scaling_mode == RgbScalingMode::Balanced,
                        ACCENT_WELL,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.rgb_dialog.scaling_mode = RgbScalingMode::Balanced;
                            cx.notify();
                        })),
                    ))
                    .child(pill(
                        "rgb-sc-ind",
                        "Independent Channels",
                        d.scaling_mode == RgbScalingMode::Independent,
                        ACCENT_HORIZON,
                        Box::new(cx.listener(|this, _, _, cx| {
                            this.rgb_dialog.scaling_mode = RgbScalingMode::Independent;
                            cx.notify();
                        })),
                    )),
            )
            .child(
                div()
                    .id("rgb-log-btn")
                    .px(px(8.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(if d.log_scale {
                        c(ACCENT_BLUE)
                    } else {
                        c(BG_CONTROL)
                    })
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .cursor_pointer()
                    .text_size(px(10.5))
                    .text_color(if d.log_scale {
                        rgb(0xffffff)
                    } else {
                        c(TEXT_SECONDARY)
                    })
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.rgb_dialog.log_scale = !this.rgb_dialog.log_scale;
                            cx.notify();
                        }),
                    )
                    .child(if d.log_scale {
                        "Log Scale: ON"
                    } else {
                        "Log Scale: OFF"
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.))
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .child("Clip Percentile:"),
                    )
                    .children(
                        [(0.95f32, "95%"), (0.98, "98%"), (0.99, "99%"), (0.995, "99.5%")]
                            .into_iter()
                            .enumerate()
                            .map(|(ci, (val, lbl))| {
                                let sel = (d.clip_pct - val).abs() < 0.002;
                                div()
                                    .id(("rgb-clip-pct", ci))
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(if sel { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .cursor_pointer()
                                    .text_size(px(10.))
                                    .text_color(if sel { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            this.rgb_dialog.clip_pct = val;
                                            cx.notify();
                                        }),
                                    )
                                    .child(lbl)
                            }),
                    ),
            );

        let modal = div()
            .id("rgb-blend-modal")
            .w(px(660.))
            .max_h(px(660.))
            .rounded(px(12.))
            .bg(c(BG_HEADER))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .shadow_lg()
            .overflow_hidden()
            .flex()
            .flex_col()
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(
                div()
                    .px(px(16.))
                    .py(px(12.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon(Icon::Map2D, 15.0, ACCENT_HORIZON))
                            .child(
                                div()
                                    .text_size(px(13.5))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Configure RGB Blend & Horizon / Stratal Probe"),
                            ),
                    )
                    .child(
                        div()
                            .id("rgb-close-x")
                            .px(px(7.))
                            .py(px(2.))
                            .rounded(px(5.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(13.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.rgb_dialog.open = false;
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            .child(
                div()
                    .id("rgb-scroll-body")
                    .overflow_y_scroll()
                    .p(px(16.))
                    .flex()
                    .flex_col()
                    .gap(px(11.))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("1. RGB CHANNEL SOURCE"),
                            )
                            .child(source_row)
                            .child(source_panel),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("2. EXTRACTION GEOMETRY (SAMPLES UNSTRETCHED CUBES)"),
                            )
                            .child(geom_row)
                            .child(geom_panel),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_MUTED))
                                    .child("3. COLOR SCALING"),
                            )
                            .child(scaling_row),
                    ),
            )
            .child(
                div()
                    .px(px(16.))
                    .py(px(11.))
                    .border_t_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(c(TEXT_MUTED))
                            .child("Esc cancel · Enter apply"),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8.))
                            .child(
                                div()
                                    .id("rgb-cancel-btn")
                                    .px(px(12.))
                                    .py(px(6.))
                                    .rounded(px(6.))
                                    .bg(c(BG_CONTROL))
                                    .hover(|s| s.bg(c(BG_HOVER)))
                                    .border_1()
                                    .border_color(c(BORDER_SUBTLE))
                                    .cursor_pointer()
                                    .text_size(px(11.5))
                                    .text_color(c(TEXT_SECONDARY))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.rgb_dialog.open = false;
                                            cx.notify();
                                        }),
                                    )
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("rgb-apply-btn")
                                    .px(px(14.))
                                    .py(px(6.))
                                    .rounded(px(6.))
                                    .bg(c(ACCENT_BLUE))
                                    .hover(|s| s.bg(c(0x2563eb)))
                                    .cursor_pointer()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.))
                                    .text_size(px(11.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(rgb(0xffffff))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            this.apply_rgb_blend_dialog_async(window, cx);
                                            cx.notify();
                                        }),
                                    )
                                    .child(icon(Icon::Map2D, 12.0, 0xffffff))
                                    .child("Apply & Open RGB View"),
                            ),
                    ),
            );

        div()
            .id("rgb-dialog-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05070bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.rgb_dialog.open = false;
                    cx.notify();
                }),
            )
            .child(modal)
            .into_any_element()
    }
}
