use std::sync::Arc;

use egui::{Color32, CornerRadius, RichText, Sense, Stroke, Vec2};
use egui_dock::{DockArea, DockState, NodeIndex, Style, TabViewer};
use egui_plot::{Bar, BarChart, Line, Plot, PlotPoints, VLine};
use rustfft::{FftPlanner, num_complex::Complex};
use seis_attrib::{AttributeEngine, AttributeKind, MojoBackend};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SliceData};
use seis_interp::{
    FaultSurface, Horizon3D, HorizonTracker, SeedPoint, TrackerConfig, WellBore,
    build_interp_geometry, generate_synthetic_well, parse_las_2_0,
};
use seis_io::{
    BrickedVolume, DEFAULT_BRICK_DIM, RandomLineSection, SegyHeaderMapping, SyntheticConfig,
    VolumeStore, extract_random_line, generate_synthetic_volume, load_segy_file, write_segy_file,
};
use seis_render::{LineVertex, MeshVertex, OrbitCamera, SeismicRenderer, VolumeRenderParams};

use crate::sidebar::SidebarTab;
use crate::viewport::{GpuInterpUpload, PendingGpuSync};
use crate::viewport_hud::ViewportInteraction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionMode {
    Navigate,
    SlideSlice,
    PickHorizonSeed,
    PickFaultStick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DockTab {
    SceneTree,
    Viewport3D,
    ColTab,
    TraceInspector,
    RandomLine,
    WellLogs,
    HeaderInfo,
}

impl DockTab {
    fn title(self) -> &'static str {
        match self {
            Self::SceneTree => "Control Panel",
            Self::Viewport3D => "3D Seismic Scene",
            Self::ColTab => "Colormap & Histogram",
            Self::TraceInspector => "Trace & Spectrum",
            Self::RandomLine => "Random Line 2D",
            Self::WellLogs => "Well Logs",
            Self::HeaderInfo => "Survey / SEG-Y Info",
        }
    }
}

pub struct SeisTectApp {
    pub(crate) volume: Box<dyn VolumeStore>,
    pub(crate) storage_label: String,
    pub(crate) engine: AttributeEngine,
    pub(crate) header_text: String,
    pub(crate) status_msg: String,

    // Active slice indices
    pub(crate) il_idx: usize,
    pub(crate) xl_idx: usize,
    pub(crate) z_idx: usize,
    pub(crate) z_exaggeration: f32,

    // Visibility & render toggles
    pub(crate) show_inline: bool,
    pub(crate) show_crossline: bool,
    pub(crate) show_zslice: bool,
    pub(crate) show_bbox: bool,
    pub(crate) smooth_interp: bool,
    pub(crate) vol_render: VolumeRenderParams,

    // Attributes & colormaps
    pub(crate) primary_attrib: AttributeKind,
    pub(crate) overlay_attrib: AttributeKind,
    pub(crate) overlay_enabled: bool,
    pub(crate) primary_mapper: ColorMapper,
    pub(crate) overlay_mapper: ColorMapper,

    // Cached active slices
    pub(crate) inline_prim: Arc<SliceData>,
    pub(crate) crossline_prim: Arc<SliceData>,
    pub(crate) zslice_prim: Arc<SliceData>,
    pub(crate) inline_ovl: Option<Arc<SliceData>>,
    pub(crate) crossline_ovl: Option<Arc<SliceData>>,
    pub(crate) zslice_ovl: Option<Arc<SliceData>>,

    // Dirty flags for minimal GPU uploads
    pub(crate) dirty_luts: bool,
    pub(crate) dirty_geom: bool,
    pub(crate) dirty_inline: bool,
    pub(crate) dirty_crossline: bool,
    pub(crate) dirty_zslice: bool,
    pub(crate) dirty_volume_3d: bool,
    pub(crate) dirty_interp: bool,

    // Interpretation state
    pub(crate) interaction_mode: InteractionMode,
    pub(crate) tracker_cfg: TrackerConfig,
    pub(crate) horizons: Vec<Horizon3D>,
    pub(crate) active_horizon: usize,
    pub(crate) faults: Vec<FaultSurface>,
    pub(crate) wells: Vec<WellBore>,
    pub(crate) active_well: usize,

    // Random Line 2D state
    pub(crate) random_waypoints: Vec<[f32; 2]>,
    pub(crate) random_section: RandomLineSection,
    pub(crate) random_tex: Option<egui::TextureHandle>,
    pub(crate) dirty_random_tex: bool,

    // Direct 3D viewport & friendly sidebar state
    pub(crate) vp_interact: ViewportInteraction,
    pub(crate) sidebar_tab: SidebarTab,

    // SEG-Y import settings
    pub(crate) segy_mapping: SegyHeaderMapping,

    // 3D Camera & Dock layout
    pub(crate) camera: OrbitCamera,
    dock_state: DockState<DockTab>,
}

impl SeisTectApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_workstation_theme(&cc.egui_ctx);

        if let Some(render_state) = &cc.wgpu_render_state {
            let renderer = SeismicRenderer::new(
                &render_state.device,
                &render_state.queue,
                render_state.target_format,
            );
            render_state
                .renderer
                .write()
                .callback_resources
                .insert(renderer);
        }

        let volume = generate_synthetic_volume(&SyntheticConfig::default());
        let mut engine = AttributeEngine::default();
        let survey = volume.survey().clone();
        let il_idx = survey.n_il() / 2;
        let xl_idx = survey.n_xl() / 2;
        let z_idx = (survey.n_z() as f32 * 0.53) as usize;

        let primary_attrib = AttributeKind::RawAmplitude;
        let overlay_attrib = AttributeKind::Similarity {
            il_stepout: 1,
            xl_stepout: 1,
            z_half_window: 6,
        };

        let p98 = volume.stats().p98_abs;
        let primary_mapper = ColorMapper {
            preset: ColormapPreset::SeismicRwb,
            clip_min: -p98,
            clip_max: p98,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
        };
        let overlay_mapper = ColorMapper {
            preset: ColormapPreset::Coherence,
            clip_min: 0.25,
            clip_max: 0.98,
            symmetric: false,
            reverse: false,
            opacity: 0.85,
        };

        let inline_prim =
            Arc::new(engine.get_slice(&volume, &primary_attrib, SliceAxis::Inline, il_idx));
        let crossline_prim =
            Arc::new(engine.get_slice(&volume, &primary_attrib, SliceAxis::Crossline, xl_idx));
        let zslice_prim =
            Arc::new(engine.get_slice(&volume, &primary_attrib, SliceAxis::ZSlice, z_idx));

        let dock_state = build_default_dock_layout();

        let tracker_cfg = TrackerConfig::default();
        let mut hor = Horizon3D::new(
            "Reservoir Top (MPE)",
            survey.n_il(),
            survey.n_xl(),
            [1.0, 0.78, 0.22, 0.95],
        );
        let brick_ref = volume.brick();
        let seed_il = (survey.n_il() as f32 * 0.38) as usize;
        let seed_xl = (survey.n_xl() as f32 * 0.45) as usize;
        let approx_z = survey.n_z() as f32 * 0.355;
        let snapped_z = HorizonTracker::snap_seed(brick_ref, seed_il, seed_xl, approx_z, &tracker_cfg);
        hor.seeds.push(SeedPoint {
            il_idx: seed_il,
            xl_idx: seed_xl,
            z_idx: snapped_z,
        });
        let initial_picks = HorizonTracker::track_from_seeds(brick_ref, &mut hor, &tracker_cfg);
        let wells = vec![generate_synthetic_well(&survey)];
        let faults = vec![FaultSurface::new("Fault-1", [0.95, 0.25, 0.75, 0.85])];

        let random_waypoints = default_random_waypoints(&survey);
        let random_section = extract_random_line(&volume, &random_waypoints);

        Self {
            volume: Box::new(volume),
            storage_label: "RAM Cube".into(),
            engine,
            header_text: default_synthetic_notes().to_string(),
            status_msg: format!(
                "Ready | MPE Horizon tracked {initial_picks} traces | Ctrl+Drag slices in 3D • Right-Click for quick actions • Drag colorbar for Gain"
            ),
            il_idx,
            xl_idx,
            z_idx,
            z_exaggeration: 1.0,
            show_inline: true,
            show_crossline: true,
            show_zslice: true,
            show_bbox: true,
            smooth_interp: true,
            vol_render: VolumeRenderParams::default(),
            primary_attrib,
            overlay_attrib,
            overlay_enabled: false,
            primary_mapper,
            overlay_mapper,
            inline_prim,
            crossline_prim,
            zslice_prim,
            inline_ovl: None,
            crossline_ovl: None,
            zslice_ovl: None,
            dirty_luts: true,
            dirty_geom: true,
            dirty_inline: true,
            dirty_crossline: true,
            dirty_zslice: true,
            dirty_volume_3d: true,
            dirty_interp: true,
            interaction_mode: InteractionMode::Navigate,
            tracker_cfg,
            horizons: vec![hor],
            active_horizon: 0,
            faults,
            wells,
            active_well: 0,
            random_waypoints,
            random_section,
            random_tex: None,
            dirty_random_tex: true,
            vp_interact: ViewportInteraction::default(),
            sidebar_tab: SidebarTab::Layers,
            segy_mapping: SegyHeaderMapping::default(),
            camera: OrbitCamera::default(),
            dock_state,
        }
    }

    pub(crate) fn load_volume(
        &mut self,
        volume: Box<dyn VolumeStore>,
        storage_label: impl Into<String>,
        header_text: String,
        status: String,
    ) {
        self.volume = volume;
        self.storage_label = storage_label.into();
        self.engine.invalidate();
        let survey = self.volume.survey().clone();
        self.il_idx = survey.n_il() / 2;
        self.xl_idx = survey.n_xl() / 2;
        self.z_idx = survey.n_z() / 2;
        self.header_text = header_text;
        self.status_msg = status;
        self.horizons = vec![Horizon3D::new(
            "Horizon-1",
            survey.n_il(),
            survey.n_xl(),
            [1.0, 0.78, 0.22, 0.95],
        )];
        self.active_horizon = 0;
        self.faults = vec![FaultSurface::new("Fault-1", [0.95, 0.25, 0.75, 0.85])];
        self.random_waypoints = default_random_waypoints(&survey);
        self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
        self.dirty_random_tex = true;
        self.auto_clip_primary();
        self.refresh_all_slices();
        self.dirty_luts = true;
        self.dirty_geom = true;
        self.dirty_volume_3d = true;
        self.dirty_interp = true;
    }

    pub(crate) fn open_segy_dialog(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("SEG-Y Seismic", &["sgy", "segy", "SGY", "SEGY"])
            .pick_file();
        if let Some(path) = picked {
            match load_segy_file(&path, self.segy_mapping) {
                Ok(res) => {
                    let s = res.volume.survey();
                    let status = format!(
                        "Loaded {} ({}x{}x{}, {} traces, fmt={}, dt={}ms)",
                        s.name,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z(),
                        res.trace_count,
                        res.binary_header.sample_format,
                        s.z.step
                    );
                    self.load_volume(Box::new(res.volume), "SEG-Y RAM", res.textual_header, status);
                }
                Err(err) => self.status_msg = format!("SEG-Y load failed: {err}"),
            }
        }
    }

    pub(crate) fn open_bricked_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SeisTect Bricked Volume", &["sbrk"])
            .pick_file()
        {
            match BrickedVolume::open(&path) {
                Ok(bv) => {
                    let s = bv.survey();
                    let label = format!("MMAP {}^3", bv.brick_dim());
                    let status = format!(
                        "Opened out-of-core mmap {} ({}x{}x{}, {}^3 bricks)",
                        s.name,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z(),
                        bv.brick_dim()
                    );
                    let hdr = format!(
                        "Out-of-core memory-mapped BrickedVolume (.sbrk)\nFile: {}\nBrick size: {}^3 f32",
                        path.display(),
                        bv.brick_dim()
                    );
                    self.load_volume(Box::new(bv), label, hdr, status);
                }
                Err(e) => self.status_msg = format!("Failed to open .sbrk: {e}"),
            }
        }
    }

    pub(crate) fn save_bricked_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("survey_64.sbrk")
            .add_filter("SeisTect Bricked Volume", &["sbrk"])
            .save_file()
        {
            match BrickedVolume::write_from_store(&path, self.volume.as_ref(), DEFAULT_BRICK_DIM) {
                Ok(()) => match BrickedVolume::open(&path) {
                    Ok(bv) => {
                        let status = format!(
                            "Converted & switched to out-of-core 64^3 mmap volume: {}",
                            path.display()
                        );
                        self.volume = Box::new(bv);
                        self.storage_label = format!("MMAP {DEFAULT_BRICK_DIM}^3");
                        self.engine.invalidate();
                        self.status_msg = status;
                    }
                    Err(e) => self.status_msg = format!("Saved .sbrk, but reopen failed: {e}"),
                },
                Err(e) => self.status_msg = format!("Failed to write .sbrk: {e}"),
            }
        }
    }

    pub(crate) fn export_segy_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("seistect_export.sgy")
            .add_filter("SEG-Y Seismic", &["sgy", "segy"])
            .save_file()
        {
            match write_segy_file(&path, self.volume.as_ref(), false) {
                Ok(()) => {
                    self.status_msg = format!("Exported IEEE float32 SEG-Y to {}", path.display());
                }
                Err(e) => self.status_msg = format!("SEG-Y export failed: {e}"),
            }
        }
    }

    pub(crate) fn retrack_active_horizon(&mut self) {
        let Some(hor) = self.horizons.get_mut(self.active_horizon) else {
            return;
        };
        if hor.seeds.is_empty() {
            hor.z_grid.fill(f32::NAN);
            self.dirty_interp = true;
            return;
        }
        let brick = self.volume.read_brick(self.volume.survey().full_sampling());
        let count = HorizonTracker::track_from_seeds(&brick, hor, &self.tracker_cfg);
        self.status_msg = format!(
            "MPE Tracker: '{}' tracked {} traces from {} seed(s) (strictness {:.2})",
            hor.name,
            count,
            hor.seeds.len(),
            self.tracker_cfg.min_correlation
        );
        self.dirty_interp = true;
    }

    pub(crate) fn export_active_horizon_dialog(&mut self) {
        let Some(hor) = self.horizons.get(self.active_horizon) else {
            return;
        };
        let suggested = format!("{}.txt", hor.name.replace(' ', "_"));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("ASCII Horizon", &["txt", "dat", "xyz"])
            .save_file()
        {
            let content = hor.export_ascii(self.volume.survey());
            match std::fs::write(&path, content) {
                Ok(()) => {
                    self.status_msg =
                        format!("Exported horizon '{}' to {}", hor.name, path.display());
                }
                Err(e) => self.status_msg = format!("Horizon export failed: {e}"),
            }
        }
    }

    pub(crate) fn import_las_well_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("LAS 2.0 Well Log", &["las", "LAS"])
            .pick_file()
        {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let fallback = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Imported Well");
                    match parse_las_2_0(
                        &text,
                        fallback,
                        self.il_idx as f32,
                        self.xl_idx as f32,
                        self.volume.survey(),
                    ) {
                        Ok(well) => {
                            self.status_msg = format!(
                                "Imported LAS well '{}' ({} curves) at IL/XL ({}, {})",
                                well.name,
                                well.logs.len(),
                                self.volume.survey().inline.value_at(self.il_idx),
                                self.volume.survey().crossline.value_at(self.xl_idx),
                            );
                            self.wells.push(well);
                            self.active_well = self.wells.len() - 1;
                            self.dirty_interp = true;
                        }
                        Err(e) => self.status_msg = format!("LAS parse error: {e}"),
                    }
                }
                Err(e) => self.status_msg = format!("Failed to read LAS file: {e}"),
            }
        }
    }

    pub(crate) fn load_mojo_backend_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("Mojo Shared Library", &["so", "dylib", "dll"])
            .pick_file()
        {
            match MojoBackend::load(&path) {
                Ok(backend) => {
                    self.engine.set_backend(Box::new(backend));
                    self.refresh_all_slices();
                    self.status_msg =
                        format!("Activated Mojo C-ABI kernel backend from {}", path.display());
                }
                Err(e) => self.status_msg = format!("Failed to load Mojo library: {e}"),
            }
        }
    }

    pub(crate) fn refresh_slice(&mut self, axis: SliceAxis) {
        match axis {
            SliceAxis::Inline => {
                self.inline_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::Inline,
                    self.il_idx,
                ));
                self.inline_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::Inline,
                        self.il_idx,
                    ))
                });
                self.dirty_inline = true;
            }
            SliceAxis::Crossline => {
                self.crossline_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::Crossline,
                    self.xl_idx,
                ));
                self.crossline_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::Crossline,
                        self.xl_idx,
                    ))
                });
                self.dirty_crossline = true;
            }
            SliceAxis::ZSlice => {
                self.zslice_prim = Arc::new(self.engine.get_slice(
                    self.volume.as_ref(),
                    &self.primary_attrib,
                    SliceAxis::ZSlice,
                    self.z_idx,
                ));
                self.zslice_ovl = self.overlay_enabled.then(|| {
                    Arc::new(self.engine.get_slice(
                        self.volume.as_ref(),
                        &self.overlay_attrib,
                        SliceAxis::ZSlice,
                        self.z_idx,
                    ))
                });
                self.dirty_zslice = true;
            }
        }
    }

    pub(crate) fn refresh_all_slices(&mut self) {
        self.refresh_slice(SliceAxis::Inline);
        self.refresh_slice(SliceAxis::Crossline);
        self.refresh_slice(SliceAxis::ZSlice);
    }

    pub(crate) fn auto_clip_primary(&mut self) {
        let s = &self.inline_prim;
        if self.primary_attrib.is_symmetric() {
            let b = s.p98_abs.max(1e-5);
            self.primary_mapper.symmetric = true;
            self.primary_mapper.clip_min = -b;
            self.primary_mapper.clip_max = b;
        } else {
            self.primary_mapper.symmetric = false;
            self.primary_mapper.clip_min = s.min;
            self.primary_mapper.clip_max = s.max.max(s.min + 1e-5);
        }
    }

    pub(crate) fn auto_clip_overlay(&mut self) {
        if let Some(s) = &self.inline_ovl {
            if matches!(self.overlay_attrib, AttributeKind::Similarity { .. }) {
                self.overlay_mapper.symmetric = false;
                self.overlay_mapper.clip_min = 0.25;
                self.overlay_mapper.clip_max = 0.98;
            } else if self.overlay_attrib.is_symmetric() {
                let b = s.p98_abs.max(1e-5);
                self.overlay_mapper.symmetric = true;
                self.overlay_mapper.clip_min = -b;
                self.overlay_mapper.clip_max = b;
            } else {
                self.overlay_mapper.symmetric = false;
                self.overlay_mapper.clip_min = s.min;
                self.overlay_mapper.clip_max = s.max.max(s.min + 1e-5);
            }
        }
    }

    pub(crate) fn take_gpu_sync(&mut self) -> Option<PendingGpuSync> {
        if !(self.dirty_luts
            || self.dirty_geom
            || self.dirty_inline
            || self.dirty_crossline
            || self.dirty_zslice
            || self.dirty_interp
            || (self.dirty_volume_3d && self.vol_render.enabled))
        {
            return None;
        }

        let upload_volume_3d = if self.dirty_volume_3d && self.vol_render.enabled {
            self.dirty_volume_3d = false;
            Some(Arc::new(
                self.volume.read_brick(self.volume.survey().full_sampling()),
            ))
        } else {
            None
        };

        let upload_interp = if self.dirty_interp {
            let geom = build_interp_geometry(
                self.volume.survey(),
                self.z_exaggeration,
                &self.horizons,
                self.tracker_cfg.max_fault_tear_samples,
                &self.faults,
                &self.wells,
                &[],
            );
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
            Some(Arc::new(GpuInterpUpload {
                mesh_verts,
                mesh_indices: geom.mesh_indices,
                line_verts,
            }))
        } else {
            None
        };

        if self.dirty_luts {
            self.dirty_random_tex = true;
        }

        let sync = PendingGpuSync {
            survey: self.volume.survey().clone(),
            il_idx: self.il_idx,
            xl_idx: self.xl_idx,
            z_idx: self.z_idx,
            z_exaggeration: self.z_exaggeration,
            upload_luts: self
                .dirty_luts
                .then(|| (self.primary_mapper.clone(), self.overlay_mapper.clone())),
            upload_inline: self
                .dirty_inline
                .then(|| (self.inline_prim.clone(), self.inline_ovl.clone())),
            upload_crossline: self
                .dirty_crossline
                .then(|| (self.crossline_prim.clone(), self.crossline_ovl.clone())),
            upload_zslice: self
                .dirty_zslice
                .then(|| (self.zslice_prim.clone(), self.zslice_ovl.clone())),
            upload_volume_3d,
            upload_interp,
        };

        self.dirty_luts = false;
        self.dirty_geom = false;
        self.dirty_inline = false;
        self.dirty_crossline = false;
        self.dirty_zslice = false;
        self.dirty_interp = false;
        Some(sync)
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong(
                RichText::new("SeisTect")
                    .size(16.0)
                    .color(Color32::from_rgb(110, 195, 255)),
            );
            ui.separator();

            if ui.button("Open SEG-Y...").clicked() {
                self.open_segy_dialog();
            }
            if ui.button("Open .sbrk...").clicked() {
                self.open_bricked_dialog();
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let s = self.volume.survey();
                ui.label(
                    RichText::new(format!(
                        "[{}] {}x{}x{} | {} {} | {}",
                        self.storage_label,
                        s.n_il(),
                        s.n_xl(),
                        s.n_z(),
                        s.z.step,
                        s.z_domain.unit_label(),
                        self.engine.backend_name()
                    ))
                    .small()
                    .weak(),
                );
            });
        });
    }

    fn draw_coltab_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Primary Color Table");
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.label("Preset:");
                egui::ComboBox::from_id_salt("prim_cmap")
                    .selected_text(self.primary_mapper.preset.name())
                    .show_ui(ui, |ui| {
                        for preset in ColormapPreset::ALL {
                            if ui
                                .selectable_value(
                                    &mut self.primary_mapper.preset,
                                    preset,
                                    preset.name(),
                                )
                                .changed()
                            {
                                self.dirty_luts = true;
                            }
                        }
                    });
            });

            draw_colormap_bar(ui, &self.primary_mapper);
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.checkbox(&mut self.primary_mapper.symmetric, "Symmetric");
                if ui
                    .checkbox(&mut self.primary_mapper.reverse, "Reverse")
                    .changed()
                {
                    self.dirty_luts = true;
                }
                if ui.button("Auto Clip (P98)").clicked() {
                    self.auto_clip_primary();
                    self.dirty_random_tex = true;
                }
            });

            let (eff_min, eff_max) = self.primary_mapper.effective_range();
            let step = ((eff_max - eff_min) * 0.01).max(1e-4);

            if self.primary_mapper.symmetric {
                let mut bound = self.primary_mapper.clip_max.abs().max(1e-5);
                if ui
                    .add(
                        egui::DragValue::new(&mut bound)
                            .speed(step)
                            .range(1e-5..=1e9)
                            .prefix("± Clip: "),
                    )
                    .changed()
                {
                    self.primary_mapper.clip_min = -bound;
                    self.primary_mapper.clip_max = bound;
                    self.dirty_random_tex = true;
                }
            } else {
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::DragValue::new(&mut self.primary_mapper.clip_min)
                                .speed(step)
                                .prefix("Min: "),
                        )
                        .changed()
                    {
                        self.dirty_random_tex = true;
                    }
                    if ui
                        .add(
                            egui::DragValue::new(&mut self.primary_mapper.clip_max)
                                .speed(step)
                                .prefix("Max: "),
                        )
                        .changed()
                    {
                        self.dirty_random_tex = true;
                    }
                });
            }

            ui.add(egui::Slider::new(&mut self.primary_mapper.opacity, 0.1..=1.0).text("Opacity"));

            ui.separator();
            ui.label(
                RichText::new(format!(
                    "Inline Stats — Min: {:.3} | Max: {:.3} | RMS: {:.3} | P98: {:.3}",
                    self.inline_prim.min,
                    self.inline_prim.max,
                    self.inline_prim.rms,
                    self.inline_prim.p98_abs
                ))
                .small(),
            );

            let bins = 48usize;
            let hist_min = self.inline_prim.min.min(eff_min);
            let hist_max = self.inline_prim.max.max(eff_max);
            let counts = self.inline_prim.histogram(bins, hist_min, hist_max);
            let bin_w = ((hist_max - hist_min) / bins as f32).max(1e-6);

            let bars: Vec<Bar> = counts
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let x = hist_min + (i as f32 + 0.5) * bin_w;
                    let t = ((x - eff_min) / (eff_max - eff_min).max(1e-6)).clamp(0.0, 1.0);
                    let mut t_adj = t;
                    if self.primary_mapper.reverse {
                        t_adj = 1.0 - t_adj;
                    }
                    let rgba = self.primary_mapper.preset.sample_rgba(t_adj);
                    Bar::new(x as f64, c as f64)
                        .width((bin_w * 0.92) as f64)
                        .fill(Color32::from_rgb(rgba[0], rgba[1], rgba[2]))
                })
                .collect();

            Plot::new("amp_histogram")
                .height(170.0)
                .allow_drag(false)
                .allow_zoom(false)
                .show(ui, |plot_ui| {
                    plot_ui.bar_chart(BarChart::new("Amplitude Distribution", bars));
                    plot_ui.vline(VLine::new("Clip Min", eff_min as f64).color(Color32::YELLOW));
                    plot_ui.vline(VLine::new("Clip Max", eff_max as f64).color(Color32::YELLOW));
                });
        });
    }

    fn draw_trace_inspector(&mut self, ui: &mut egui::Ui) {
        let survey = self.volume.survey();
        let trc = self.volume.read_trace(self.il_idx, self.xl_idx);
        let z_cur = survey.z.value_at(self.z_idx) as f64;

        ui.label(
            RichText::new(format!(
                "Trace at IL {} / XL {} ({} samples, dt = {} {})",
                survey.inline.value_at(self.il_idx),
                survey.crossline.value_at(self.xl_idx),
                trc.len(),
                survey.z.step,
                survey.z_domain.unit_label()
            ))
            .strong(),
        );

        let pts: PlotPoints = trc
            .iter()
            .enumerate()
            .map(|(i, &v)| [survey.z.value_at(i) as f64, v as f64])
            .collect();

        let h = (ui.available_height() * 0.48).max(110.0);
        Plot::new("trace_waveform")
            .height(h)
            .x_axis_label(survey.z_domain.axis_label())
            .y_axis_label("Amplitude")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new("Seismic Trace", pts)
                        .color(Color32::from_rgb(100, 195, 255))
                        .width(1.6),
                );
                plot_ui.vline(
                    VLine::new("Active Z-Slice", z_cur)
                        .color(Color32::from_rgb(255, 120, 90)),
                );
            });

        ui.add_space(6.0);

        let fft_len = trc.len().next_power_of_two().max(16);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_len);
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); fft_len];
        for (i, &v) in trc.iter().enumerate() {
            buf[i].re = v;
        }
        fft.process(&mut buf);

        let dt_s = (survey.z.step * 0.001).max(1e-6);
        let df = 1.0 / (fft_len as f32 * dt_s);
        let spec_pts: PlotPoints = (0..=(fft_len / 2))
            .map(|k| [(k as f32 * df) as f64, buf[k].norm() as f64])
            .collect();

        Plot::new("trace_spectrum")
            .height((ui.available_height() - 8.0).max(100.0))
            .x_axis_label("Frequency (Hz)")
            .y_axis_label("Magnitude")
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new("FFT Amplitude Spectrum", spec_pts)
                        .color(Color32::from_rgb(120, 235, 165))
                        .width(1.6),
                );
            });
    }

    fn draw_random_line(&mut self, ui: &mut egui::Ui) {
        let survey = self.volume.survey().clone();
        let max_il = survey.n_il().saturating_sub(1) as f32;
        let max_xl = survey.n_xl().saturating_sub(1) as f32;
        let mut recompute = false;

        ui.horizontal(|ui| {
            ui.strong("Arbitrary 2D Traverse");
            if ui.button("Anticline -> Fault").clicked() {
                self.random_waypoints = default_random_waypoints(&survey);
                recompute = true;
            }
            if ui.button("+ Add Point").clicked() {
                self.random_waypoints
                    .push([self.il_idx as f32, self.xl_idx as f32]);
                recompute = true;
            }
            if self.random_waypoints.len() > 2 && ui.button("- Remove").clicked() {
                self.random_waypoints.pop();
                recompute = true;
            }
        });

        ui.horizontal_wrapped(|ui| {
            for (i, wp) in self.random_waypoints.iter_mut().enumerate() {
                ui.label(format!("P{i}:"));
                if ui
                    .add(
                        egui::DragValue::new(&mut wp[0])
                            .range(0.0..=max_il)
                            .speed(1.0)
                            .prefix("IL "),
                    )
                    .changed()
                {
                    recompute = true;
                }
                if ui
                    .add(
                        egui::DragValue::new(&mut wp[1])
                            .range(0.0..=max_xl)
                            .speed(1.0)
                            .prefix("XL "),
                    )
                    .changed()
                {
                    recompute = true;
                }
                ui.separator();
            }
        });

        if recompute {
            self.random_section = extract_random_line(self.volume.as_ref(), &self.random_waypoints);
            self.dirty_random_tex = true;
        }

        if self.dirty_random_tex || self.random_tex.is_none() {
            let s = &self.random_section.slice;
            let lut = self.primary_mapper.build_lut_256();
            let (lo, hi) = self.primary_mapper.effective_range();
            let span = (hi - lo).max(1e-6);
            let mut pixels = Vec::with_capacity(s.width * s.height);
            for &v in &s.values {
                let t = ((v - lo) / span).clamp(0.0, 1.0);
                let idx = (t * 255.0).round() as usize;
                let c = lut[idx.min(255)];
                pixels.push(Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 255));
            }
            let img = egui::ColorImage::new([s.width.max(1), s.height.max(1)], pixels);
            self.random_tex = Some(ui.ctx().load_texture(
                "random_line_2d",
                img,
                egui::TextureOptions::LINEAR,
            ));
            self.dirty_random_tex = false;
        }

        ui.label(
            RichText::new(format!(
                "{} traces along traverse | Z: {:.0}..{:.0} {}",
                self.random_section.trace_coords.len(),
                survey.z.start,
                survey.z.stop(),
                survey.z_domain.unit_label()
            ))
            .small()
            .weak(),
        );

        if let Some(tex) = &self.random_tex {
            let avail = ui.available_size();
            ui.image((tex.id(), Vec2::new(avail.x.max(100.0), avail.y.max(120.0))));
        }
    }

    fn draw_well_logs(&mut self, ui: &mut egui::Ui) {
        let Some(well) = self.wells.get(self.active_well) else {
            ui.label("No wells loaded. Import a LAS 2.0 file from Control Panel -> Interpret.");
            return;
        };

        let survey = self.volume.survey();
        ui.horizontal(|ui| {
            ui.strong(format!("Well: {}", well.name));
            ui.label(
                RichText::new(format!(
                    "({} curves, {} markers)",
                    well.logs.len(),
                    well.markers.len()
                ))
                .small()
                .weak(),
            );
        });
        ui.separator();

        if well.logs.is_empty() {
            ui.label("Well has no log curves.");
            return;
        }

        let curve_colors = [
            Color32::from_rgb(95, 225, 130),
            Color32::from_rgb(100, 195, 255),
            Color32::from_rgb(255, 135, 95),
            Color32::from_rgb(235, 175, 255),
        ];

        let n_show = well.logs.len().min(3);
        let plot_h = ((ui.available_height() - 18.0 * n_show as f32) / n_show as f32).max(110.0);

        for (i, log) in well.logs.iter().take(3).enumerate() {
            let pts: PlotPoints = well
                .z_values
                .iter()
                .zip(log.values.iter())
                .filter(|(_, v)| v.is_finite())
                .map(|(&z, &v)| [z as f64, v as f64])
                .collect();

            let col = curve_colors[i % curve_colors.len()];
            Plot::new(format!("well_log_{i}"))
                .height(plot_h)
                .x_axis_label(survey.z_domain.axis_label())
                .y_axis_label(format!("{} ({})", log.name, log.unit))
                .show(ui, |plot_ui| {
                    plot_ui.line(Line::new(&log.name, pts).color(col).width(1.6));
                    for m in &well.markers {
                        let mc = Color32::from_rgb(
                            (m.color[0] * 255.0) as u8,
                            (m.color[1] * 255.0) as u8,
                            (m.color[2] * 255.0) as u8,
                        );
                        plot_ui.vline(VLine::new(&m.name, m.z_value as f64).color(mc));
                    }
                });
        }
    }

    fn draw_header_info(&mut self, ui: &mut egui::Ui) {
        ui.heading("SEG-Y Trace Header Byte Offsets (1-based)");
        ui.horizontal(|ui| {
            ui.label("Inline byte:");
            ui.add(egui::DragValue::new(&mut self.segy_mapping.inline_byte).range(1..=237));
            ui.label("Crossline byte:");
            ui.add(egui::DragValue::new(&mut self.segy_mapping.crossline_byte).range(1..=237));
            if ui.button("Open SEG-Y...").clicked() {
                self.open_segy_dialog();
            }
        });
        ui.separator();
        ui.heading("Survey / Textual Reel Header");
        egui::ScrollArea::both().show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut self.header_text.as_str())
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY),
            );
        });
    }
}

struct SeisTabViewer<'a> {
    app: &'a mut SeisTectApp,
}

impl TabViewer for SeisTabViewer<'_> {
    type Tab = DockTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(tab.title())
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match *tab {
            DockTab::SceneTree => self.app.draw_scene_tree(ui),
            DockTab::Viewport3D => self.app.draw_viewport_3d(ui),
            DockTab::ColTab => self.app.draw_coltab_panel(ui),
            DockTab::TraceInspector => self.app.draw_trace_inspector(ui),
            DockTab::RandomLine => self.app.draw_random_line(ui),
            DockTab::WellLogs => self.app.draw_well_logs(ui),
            DockTab::HeaderInfo => self.app.draw_header_info(ui),
        }
    }

    fn is_closeable(&self, _tab: &Self::Tab) -> bool {
        false
    }
}

impl eframe::App for SeisTectApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("top_toolbar").show(ui, |ui| {
            self.draw_top_bar(ui);
        });

        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&self.status_msg).small());
            });
        });

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let mut dock_state =
                    std::mem::replace(&mut self.dock_state, DockState::new(vec![]));
                let style = Style::from_egui(ui.style().as_ref());
                DockArea::new(&mut dock_state)
                    .style(style)
                    .show_inside(ui, &mut SeisTabViewer { app: self });
                self.dock_state = dock_state;
            });
    }
}

fn apply_workstation_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(18, 22, 29);
    visuals.window_fill = Color32::from_rgb(22, 26, 35);
    visuals.extreme_bg_color = Color32::from_rgb(13, 16, 22);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(26, 31, 40);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(36, 43, 56);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(50, 62, 82);
    visuals.widgets.active.bg_fill = Color32::from_rgb(44, 110, 195);
    visuals.selection.bg_fill = Color32::from_rgb(44, 110, 195);
    ctx.set_visuals(visuals);
}

fn build_default_dock_layout() -> DockState<DockTab> {
    let mut state = DockState::new(vec![DockTab::Viewport3D]);
    let surface = state.main_surface_mut();
    let [_center, _left] = surface.split_left(NodeIndex::root(), 0.22, vec![DockTab::SceneTree]);
    let [_center2, _right] = surface.split_right(
        _center,
        0.77,
        vec![
            DockTab::ColTab,
            DockTab::TraceInspector,
            DockTab::RandomLine,
            DockTab::WellLogs,
            DockTab::HeaderInfo,
        ],
    );
    state
}

fn default_random_waypoints(survey: &seis_core::SurvInfo) -> Vec<[f32; 2]> {
    let il_max = survey.n_il().saturating_sub(1) as f32;
    let xl_max = survey.n_xl().saturating_sub(1) as f32;
    vec![
        [il_max * 0.12, xl_max * 0.18],
        [il_max * 0.38, xl_max * 0.45],
        [il_max * 0.85, xl_max * 0.82],
    ]
}

fn draw_colormap_bar(ui: &mut egui::Ui, mapper: &ColorMapper) {
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, 20.0), Sense::hover());
    let lut = mapper.build_lut_256();
    let painter = ui.painter();
    let steps = 64usize;
    let step_w = rect.width() / steps as f32;
    for i in 0..steps {
        let idx = (i * 255) / (steps - 1);
        let c = lut[idx];
        let r = egui::Rect::from_min_size(
            egui::pos2(rect.min.x + i as f32 * step_w, rect.min.y),
            Vec2::new(step_w + 0.5, rect.height()),
        );
        painter.rect_filled(r, 0.0, Color32::from_rgb(c[0], c[1], c[2]));
    }
    painter.rect_stroke(
        rect,
        CornerRadius::same(2),
        Stroke::new(1.0, Color32::from_gray(110)),
        egui::StrokeKind::Inside,
    );
}

pub(crate) fn default_synthetic_notes() -> &'static str {
    "C01 SEISTECT SYNTHETIC 3D SEISMIC SURVEY (128 IL x 128 XL x 256 Z, dt = 4 ms)  \n\
     C02                                                                            \n\
     C03 DIRECT 3D VISUAL CONTROLS:                                                 \n\
     C04  - Drag on canvas        : Orbit camera (RMB/MMB drag to Pan, Scroll Zoom) \n\
     C05  - Ctrl + Drag on slice  : Slide Inline / Crossline / Z-Slice directly!    \n\
     C06  - Shift/Alt + Scroll    : Nudge hovered slice 1 step at a time            \n\
     C07  - Shift + Click         : Drop Horizon Seed & MPE Auto-Track              \n\
     C08  - Right-Click on slice  : Context menu (Move Slices, Solo, Seed, Focus)   \n\
     C09  - Double-Click on slice : Center camera orbit on that 3D feature          \n\
     C10  - Drag right Colorbar   : Adjust amplitude gain/clip live (Dbl-Click Auto)\n\
     C11  - Scroll top-left chips : Step IL / XL / Z directly; click to toggle      \n\
     C12  - Keys 1/2/3/4, M, R    : Toggle layers, Slide Slice mode, Reset camera   \n"
}
