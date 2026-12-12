use std::path::Path;

use glam::Vec3;
use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, div, px, rgba,
};
use image::RgbaImage;
use seis_attrib::AttributeKind;
use seis_core::{ColorMapper, SliceAxis, SliceData};
use seis_interp::{FaultSurface, Horizon3D, PointSet3D, WellBore};
use seis_io::{InMemoryVolume, write_segy_file};
use serde::{Deserialize, Serialize};

use crate::icons::{Icon, icon};
use crate::state::{RibbonTab, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CLOUD, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE,
    ACCENT_WELL, ACCENT_ZSLICE, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::icon_action_button;

/// Undoable interpretation pick event (powers `Ctrl+Z` / Undo Pick).
#[derive(Debug, Clone, Copy)]
pub enum PickUndoEntry {
    HorizonSeed(usize),
    FaultPick(usize),
    PointPick(usize),
}

/// Redoable interpretation pick payload (powers `Ctrl+Shift+Z` / `Ctrl+Y`).
#[derive(Debug, Clone)]
pub enum PickRedoEntry {
    HorizonSeed(usize, seis_interp::SeedPoint),
    FaultPick(usize, [f32; 3]),
    PointPick(usize, seis_interp::PickPoint3D),
}

/// Serializable SeisTect interpretation project (`.stproj.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeisProjectFile {
    pub version: u32,
    pub survey_name: String,
    #[serde(default)]
    pub survey_dims: [usize; 3],
    pub il_idx: usize,
    pub xl_idx: usize,
    pub z_idx: usize,
    pub z_exaggeration: f32,
    pub camera_target: [f32; 3],
    pub camera_yaw: f32,
    pub camera_pitch: f32,
    pub camera_distance: f32,
    pub primary_mapper: ColorMapper,
    pub overlay_mapper: ColorMapper,
    #[serde(default)]
    pub overlay_enabled: bool,
    #[serde(default)]
    pub vol_render_enabled: bool,
    #[serde(default)]
    pub vol_render_deadband: f32,
    #[serde(default)]
    pub vol_render_density: f32,
    pub horizons: Vec<Horizon3D>,
    pub faults: Vec<FaultSurface>,
    pub point_sets: Vec<PointSet3D>,
    pub wells: Vec<WellBore>,
    #[serde(default)]
    pub geobodies: Vec<seis_interp::Geobody3D>,
    #[serde(default)]
    pub hypotheses: Vec<seis_interp::GeologicalHypothesis>,
    #[serde(default)]
    pub viz_tabs: Vec<crate::viz_tabs::VizWindow>,
    #[serde(default)]
    pub active_viz_tab: usize,
    #[serde(default)]
    pub tile_split_mode: bool,
    #[serde(default)]
    pub pinned_log_wells: Vec<usize>,
    #[serde(default)]
    pub pinned_log_tracks: Vec<String>,
}

/// Render a 2D `SliceData` with a `ColorMapper` into an RGBA image for PNG export.
fn slice_to_rgba_image(slice: &SliceData, mapper: &ColorMapper) -> Option<RgbaImage> {
    let w = slice.width as u32;
    let h = slice.height as u32;
    if w == 0 || h == 0 {
        return None;
    }
    let lut = mapper.build_lut_256();
    let (lo, hi) = mapper.effective_range();
    let span = (hi - lo).max(1e-6);
    let mut rgba_bytes = Vec::with_capacity((w * h * 4) as usize);
    for &v in &slice.values {
        let t = ((v - lo) / span).clamp(0.0, 1.0);
        let idx = (t * 255.0).round() as usize;
        let px_col = lut[idx.min(255)];
        rgba_bytes.extend_from_slice(&[px_col[0], px_col[1], px_col[2], 255]);
    }
    RgbaImage::from_raw(w, h, rgba_bytes)
}

/// Convert GPUI's BGRA `RenderImage` frame 0 back into an RGBA `RgbaImage` for PNG export.
pub(crate) fn render_image_to_rgba(img: &gpui::RenderImage) -> Option<RgbaImage> {
    let bytes = img.as_bytes(0)?;
    let sz = img.size(0);
    let w = sz.width.0 as u32;
    let h = sz.height.0 as u32;
    if w == 0 || h == 0 || bytes.len() < (w * h * 4) as usize {
        return None;
    }
    let mut rgba_bytes = vec![0u8; (w * h * 4) as usize];
    for (src, dst) in bytes.chunks_exact(4).zip(rgba_bytes.chunks_exact_mut(4)) {
        dst[0] = src[2]; // R
        dst[1] = src[1]; // G
        dst[2] = src[0]; // B
        dst[3] = 255;
    }
    RgbaImage::from_raw(w, h, rgba_bytes)
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

impl SeisWorkstation {
    /// Undo the most recent horizon seed, fault stick point, or 3D/2D target point pick (`Ctrl+Z`).
    pub fn undo_last_pick(&mut self) {
        let Some(entry) = self.pick_undo_stack.pop() else {
            self.status_msg = "Nothing to undo".into();
            return;
        };
        match entry {
            PickUndoEntry::HorizonSeed(h_idx) => {
                let undone = if let Some(hor) = self.horizons.get_mut(h_idx)
                    && let Some(seed) = hor.seeds.pop()
                {
                    Some((hor.name.clone(), seed))
                } else {
                    None
                };
                if let Some((name, seed)) = undone {
                    self.pick_redo_stack
                        .push(PickRedoEntry::HorizonSeed(h_idx, seed));
                    self.active_horizon = h_idx;
                    self.retrack_active_horizon();
                    self.status_msg = format!("Undid last horizon seed on '{name}'");
                }
            }
            PickUndoEntry::FaultPick(f_idx) => {
                let popped_pt = self
                    .faults
                    .get(f_idx)
                    .and_then(|f| f.sticks.last())
                    .and_then(|st| st.points.last().copied());
                if let Some(flt) = self.faults.get_mut(f_idx)
                    && flt.pop_last_pick()
                {
                    if let Some(pt) = popped_pt {
                        self.pick_redo_stack.push(PickRedoEntry::FaultPick(f_idx, pt));
                    }
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.dirty_frame = true;
                    self.status_msg = format!(
                        "Undid last fault pick on '{}' ({} pts left)",
                        flt.name,
                        flt.total_points()
                    );
                }
            }
            PickUndoEntry::PointPick(p_idx) => {
                if let Some(ps) = self.point_sets.get_mut(p_idx)
                    && let Some(removed) = ps.points.pop()
                {
                    let label = removed.label.clone();
                    self.pick_redo_stack
                        .push(PickRedoEntry::PointPick(p_idx, removed));
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.dirty_frame = true;
                    self.status_msg = format!("Undid point '{label}' from '{}'", ps.name);
                }
            }
        }
    }

    /// Redo the most recently undone interpretation pick (`Ctrl+Shift+Z` / `Ctrl+Y`).
    pub fn redo_last_pick(&mut self) {
        let Some(entry) = self.pick_redo_stack.pop() else {
            self.status_msg = "Nothing to redo".into();
            return;
        };
        match entry {
            PickRedoEntry::HorizonSeed(h_idx, seed) => {
                let redone_name = if let Some(hor) = self.horizons.get_mut(h_idx) {
                    hor.visible = true;
                    hor.seeds.push(seed);
                    Some(hor.name.clone())
                } else {
                    None
                };
                if let Some(name) = redone_name {
                    self.pick_undo_stack
                        .push(PickUndoEntry::HorizonSeed(h_idx));
                    self.active_horizon = h_idx;
                    self.retrack_active_horizon();
                    self.status_msg = format!("Redid horizon seed on '{name}'");
                }
            }
            PickRedoEntry::FaultPick(f_idx, pt) => {
                if let Some(flt) = self.faults.get_mut(f_idx) {
                    flt.visible = true;
                    flt.add_pick(pt[0], pt[1], pt[2]);
                    self.pick_undo_stack.push(PickUndoEntry::FaultPick(f_idx));
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.dirty_frame = true;
                    self.status_msg = format!("Redid fault pick on '{}'", flt.name);
                }
            }
            PickRedoEntry::PointPick(p_idx, pt) => {
                if let Some(ps) = self.point_sets.get_mut(p_idx) {
                    let lbl = pt.label.clone();
                    ps.visible = true;
                    ps.points.push(pt);
                    self.pick_undo_stack.push(PickUndoEntry::PointPick(p_idx));
                    self.dirty_interp = true;
                    self.dirty_section_2d = true;
                    self.dirty_frame = true;
                    self.status_msg = format!("Redid point '{lbl}' in '{}'", ps.name);
                }
            }
        }
    }

    /// Save the current 3D GPU viewport render directly to a crisp PNG file.
    pub fn export_3d_png_dialog(&mut self) {
        let Some(img) = self.frame_image.as_ref().and_then(|ri| render_image_to_rgba(ri)) else {
            self.status_msg = "3D viewport frame not ready yet".into();
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("seistect_3d_scene.png")
            .add_filter("PNG Image", &["png"])
            .save_file()
        {
            match img.save(&path) {
                Ok(()) => self.status_msg = format!("Saved 3D snapshot to {}", path.display()),
                Err(e) => self.status_msg = format!("PNG export failed: {e}"),
            }
        }
    }

    /// Export the active 2D section / map / well composite image as PNG (preserving Map/RGB/Composite modes).
    pub fn export_2d_tab_png_dialog(&mut self, tab_idx: usize) {
        let tab = self.viz_tabs.get(tab_idx).cloned();
        let (img_opt, suggested) = if let Some(t) = tab {
            if t.kind == crate::viz_tabs::VizWindowKind::Map2D && t.map_mode != crate::viz_tabs::Map2DMode::ZSlice {
                let rgba = self
                    .map_attr_image
                    .as_ref()
                    .and_then(|ri| render_image_to_rgba(ri));
                (
                    rgba,
                    format!(
                        "seistect_map_{}.png",
                        sanitize_filename(t.map_mode.label())
                    ),
                )
            } else if t.kind == crate::viz_tabs::VizWindowKind::Section2D && t.section_well_composite {
                let rgba = self
                    .well_section_image
                    .as_ref()
                    .and_then(|ri| render_image_to_rgba(ri));
                (rgba, "seistect_well_composite.png".to_string())
            } else {
                let ax = if t.kind == crate::viz_tabs::VizWindowKind::Map2D {
                    SliceAxis::ZSlice
                } else {
                    t.section_axis
                };
                let slice = match ax {
                    SliceAxis::Inline => &self.inline_prim,
                    SliceAxis::Crossline => &self.crossline_prim,
                    SliceAxis::ZSlice => &self.zslice_prim,
                };
                (
                    slice_to_rgba_image(slice, &self.primary_mapper),
                    format!(
                        "seistect_{}_{}.png",
                        ax.label().to_lowercase(),
                        self.slice_index(ax)
                    ),
                )
            }
        } else {
            let slice = match self.section_2d_axis {
                SliceAxis::Inline => &self.inline_prim,
                SliceAxis::Crossline => &self.crossline_prim,
                SliceAxis::ZSlice => &self.zslice_prim,
            };
            (
                slice_to_rgba_image(slice, &self.primary_mapper),
                format!(
                    "seistect_{}_{}.png",
                    self.section_2d_axis.label().to_lowercase(),
                    self.slice_index(self.section_2d_axis)
                ),
            )
        };
        let Some(img) = img_opt else {
            self.status_msg = "2D view image unavailable to export".into();
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("PNG Image", &["png"])
            .save_file()
        {
            match img.save(&path) {
                Ok(()) => self.status_msg = format!("Saved 2D PNG to {}", path.display()),
                Err(e) => self.status_msg = format!("2D PNG export failed: {e}"),
            }
        }
    }

    /// Export the active 2D Inline / Crossline / Z-Slice section as a PNG image.
    pub fn export_2d_png_dialog(&mut self) {
        let active_idx = self.active_viz_tab;
        self.export_2d_tab_png_dialog(active_idx);
    }

    /// Export the 2D Random Line traverse as a PNG image.
    pub fn export_random_line_png_dialog(&mut self) {
        let Some(img) = slice_to_rgba_image(&self.random_section.slice, &self.primary_mapper)
        else {
            self.status_msg = "Random line image unavailable".into();
            return;
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name("seistect_random_line.png")
            .add_filter("PNG Image", &["png"])
            .save_file()
        {
            match img.save(&path) {
                Ok(()) => {
                    self.status_msg = format!("Saved Random Line PNG to {}", path.display())
                }
                Err(e) => self.status_msg = format!("Random Line PNG export failed: {e}"),
            }
        }
    }

    /// Export active Fault Surface sticks to standard seismic ASCII (`.txt`).
    pub fn export_active_fault_dialog(&mut self) {
        let fi = self.active_fault.min(self.faults.len().saturating_sub(1));
        let Some(flt) = self.faults.get(fi) else {
            self.status_msg = "No faults available to export".into();
            return;
        };
        let suggested = format!("{}_sticks.txt", sanitize_filename(&flt.name));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("Seismic Fault ASCII", &["txt", "dat"])
            .save_file()
        {
            let content = flt.export_ascii(self.volume.survey());
            match std::fs::write(&path, content) {
                Ok(()) => self.status_msg = format!("Exported fault sticks to {}", path.display()),
                Err(e) => self.status_msg = format!("Fault export failed: {e}"),
            }
        }
    }

    /// Export the active well's wireline logs to standard CWLS LAS 2.0 (`.las`).
    pub fn export_active_well_las_dialog(&mut self) {
        let Some(well) = self.wells.get(self.active_well) else {
            self.status_msg = "No well selected to export".into();
            return;
        };
        let suggested = format!("{}.las", sanitize_filename(&well.name));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("LAS 2.0 Well Log", &["las"])
            .save_file()
        {
            let content = well.export_las_2_0(self.volume.survey());
            match std::fs::write(&path, content) {
                Ok(()) => self.status_msg = format!("Exported LAS 2.0 well to {}", path.display()),
                Err(e) => self.status_msg = format!("LAS export failed: {e}"),
            }
        }
    }

    /// Compute the currently active attribute (or Custom Mojo Kernel!) across the ENTIRE 3D survey
    /// asynchronously on a background thread and export it directly as a standard IEEE SEG-Y 3D volume.
    pub fn export_active_attribute_segy_dialog(
        &mut self,
        window: &mut gpui::Window,
        cx: &mut Context<Self>,
    ) {
        let attr_name = self.primary_attrib.display_name().to_string();
        let suggested = format!("seistect_{}.sgy", sanitize_filename(&attr_name));
        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("SEG-Y 3D Volume", &["sgy", "segy"])
            .save_file()
        else {
            return;
        };

        let store = self.volumes.active().store.clone();
        let survey = store.survey().clone();
        let kind = self.primary_attrib.clone();
        let backend = self.engine.backend_arc();
        let is_raw = matches!(kind, AttributeKind::RawAmplitude);
        let (job_id, cancel) = self.begin_bg_job(
            format!("Exporting {attr_name} SEG-Y"),
            window,
            cx,
        );
        let (tx, rx) = async_channel::bounded::<Result<(String, f32), String>>(1);
        let cancel_bg = cancel.clone();
        let path_bg = path.clone();
        let attr_name_bg = attr_name.clone();
        std::thread::spawn(move || {
            let t0 = std::time::Instant::now();
            let res = if is_raw {
                write_segy_file(&path_bg, store.as_ref(), false).map_err(|e| e.to_string())
            } else {
                let full_brick = store.read_brick(survey.full_sampling());
                if cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let out_brick = backend.compute_brick(&full_brick, &kind, survey.z.step);
                if cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let attr_vol = InMemoryVolume::new(survey, out_brick);
                write_segy_file(&path_bg, &attr_vol, false).map_err(|e| e.to_string())
            };
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            let _ = tx.send_blocking(res.map(|()| (attr_name_bg, ms)));
        });

        let task = cx.spawn_in(window, async move |this, cx| {
            if let Ok(result) = rx.recv().await {
                let _ = this.update_in(cx, |this, _, cx| {
                    this.finish_bg_job(job_id);
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        cx.notify();
                        return;
                    }
                    match result {
                        Ok((name, ms)) => {
                            this.push_toast(
                                crate::state::ToastLevel::Success,
                                format!(
                                    "Exported '{name}' 3D SEG-Y ({ms:.0} ms) -> {}",
                                    path.display()
                                ),
                            );
                        }
                        Err(e) => {
                            this.push_toast(
                                crate::state::ToastLevel::Error,
                                format!("SEG-Y export failed: {e}"),
                            );
                        }
                    }
                    cx.notify();
                });
            }
        });
        self.set_bg_job_task(job_id, task);
    }

    /// One-click Export All Deliverables to a chosen directory (report + PNGs + horizons + faults + points + wells).
    pub fn export_all_bundle_dialog(&mut self) {
        let Some(dir) = rfd::FileDialog::new().pick_folder() else {
            return;
        };
        match self.write_deliverable_bundle(&dir) {
            Ok(count) => {
                self.status_msg = format!(
                    "Exported {count} deliverable files to {}",
                    dir.display()
                );
            }
            Err(e) => self.status_msg = format!("Bundle export failed: {e}"),
        }
    }

    fn write_deliverable_bundle(&self, dir: &Path) -> Result<usize, String> {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let survey = self.volume.survey();
        let mut count = 0usize;

        // 1. 3D scene PNG
        if let Some(img) = self.frame_image.as_ref().and_then(|ri| render_image_to_rgba(ri)) {
            img.save(dir.join("scene_3d.png"))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 2. Active 2D section PNG
        let slice_2d = match self.section_2d_axis {
            SliceAxis::Inline => &self.inline_prim,
            SliceAxis::Crossline => &self.crossline_prim,
            SliceAxis::ZSlice => &self.zslice_prim,
        };
        if let Some(img) = slice_to_rgba_image(slice_2d, &self.primary_mapper) {
            img.save(dir.join("section_2d.png"))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 3. Random Line PNG
        if let Some(img) = slice_to_rgba_image(&self.random_section.slice, &self.primary_mapper) {
            img.save(dir.join("random_line_2d.png"))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 4. All Horizons ASCII
        for hor in &self.horizons {
            if hor.pick_count() == 0 {
                continue;
            }
            let fname = format!("horizon_{}.txt", sanitize_filename(&hor.name));
            std::fs::write(dir.join(fname), hor.export_ascii(survey))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 5. All Fault Sticks ASCII
        for flt in &self.faults {
            if flt.total_points() == 0 {
                continue;
            }
            let fname = format!("fault_{}.txt", sanitize_filename(&flt.name));
            std::fs::write(dir.join(fname), flt.export_ascii(survey))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 6. All Point Sets ASCII
        for ps in &self.point_sets {
            if ps.points.is_empty() {
                continue;
            }
            let fname = format!("points_{}.txt", sanitize_filename(&ps.name));
            std::fs::write(dir.join(fname), ps.export_ascii(survey))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 7. All Wells LAS 2.0
        for well in &self.wells {
            let fname = format!("well_{}.las", sanitize_filename(&well.name));
            std::fs::write(dir.join(fname), well.export_las_2_0(survey))
                .map_err(|e| e.to_string())?;
            count += 1;
        }

        // 8. Project JSON
        let proj = self.build_project_snapshot();
        if let Ok(json) = serde_json::to_string_pretty(&proj) {
            std::fs::write(dir.join("project.stproj.json"), json).map_err(|e| e.to_string())?;
            count += 1;
        }

        // 9. Summary Markdown Report
        let mut report = String::new();
        report.push_str(&format!("# SeisTect Deliverable Report — {}\n\n", survey.name));
        report.push_str(&format!(
            "- **Dimensions**: {} Inlines ({}..{}) × {} Crosslines ({}..{}) × {} Z samples ({:.0}..{:.0} {})\n",
            survey.n_il(),
            survey.inline.start,
            survey.inline.stop,
            survey.n_xl(),
            survey.crossline.start,
            survey.crossline.stop,
            survey.n_z(),
            survey.z.start,
            survey.z.stop(),
            survey.z_domain.unit_label()
        ));
        report.push_str(&format!(
            "- **Active Attribute**: {} ({})\n",
            self.primary_attrib.display_name(),
            self.engine.backend_name()
        ));
        report.push_str(&format!("- **Horizons**: {}\n", self.horizons.len()));
        for h in &self.horizons {
            report.push_str(&format!("  - `{}`: {} tracked traces ({} seeds)\n", h.name, h.pick_count(), h.seeds.len()));
        }
        report.push_str(&format!("- **Faults**: {}\n", self.faults.len()));
        for f in &self.faults {
            report.push_str(&format!("  - `{}`: {} stick points across {} sticks\n", f.name, f.total_points(), f.sticks.len()));
        }
        report.push_str(&format!("- **Point Sets**: {}\n", self.point_sets.len()));
        for p in &self.point_sets {
            report.push_str(&format!("  - `{}`: {} target points\n", p.name, p.points.len()));
        }
        report.push_str(&format!("- **Wells**: {}\n", self.wells.len()));
        for w in &self.wells {
            let curves: Vec<&str> = w.logs.iter().map(|l| l.name.as_str()).collect();
            report.push_str(&format!("  - `{}`: curves [{}], {} markers\n", w.name, curves.join(", "), w.markers.len()));
        }
        std::fs::write(dir.join("REPORT.md"), report).map_err(|e| e.to_string())?;
        count += 1;

        Ok(count)
    }

    fn build_project_snapshot(&self) -> SeisProjectFile {
        let s = self.volume.survey();
        SeisProjectFile {
            version: 2,
            survey_name: s.name.clone(),
            survey_dims: [s.n_il(), s.n_xl(), s.n_z()],
            il_idx: self.il_idx,
            xl_idx: self.xl_idx,
            z_idx: self.z_idx,
            z_exaggeration: self.z_exaggeration,
            camera_target: self.camera.target.to_array(),
            camera_yaw: self.camera.yaw,
            camera_pitch: self.camera.pitch,
            camera_distance: self.camera.distance,
            primary_mapper: self.primary_mapper.clone(),
            overlay_mapper: self.overlay_mapper.clone(),
            overlay_enabled: self.overlay_enabled,
            vol_render_enabled: self.vol_render.enabled,
            vol_render_deadband: self.vol_render.deadband,
            vol_render_density: self.vol_render.density,
            horizons: self.horizons.clone(),
            faults: self.faults.clone(),
            point_sets: self.point_sets.clone(),
            wells: self.wells.clone(),
            geobodies: self.geobodies.clone(),
            hypotheses: self.hypotheses.clone(),
            viz_tabs: self.viz_tabs.clone(),
            active_viz_tab: self.active_viz_tab,
            tile_split_mode: self.tile_split_mode,
            pinned_log_wells: self.pinned_log_wells.clone(),
            pinned_log_tracks: self.pinned_log_tracks.clone(),
        }
    }

    fn write_project_to_path(&mut self, path: &std::path::Path) {
        self.sync_runtime_into_active_tab();
        let snap = self.build_project_snapshot();
        match serde_json::to_string_pretty(&snap) {
            Ok(json) => match std::fs::write(path, json) {
                Ok(()) => {
                    self.current_project_path = Some(path.to_path_buf());
                    self.has_unsaved_changes = false;
                    self.push_toast(
                        crate::state::ToastLevel::Success,
                        format!("Saved project to {}", path.display()),
                    );
                }
                Err(e) => self.push_toast(
                    crate::state::ToastLevel::Error,
                    format!("Project save failed: {e}"),
                ),
            },
            Err(e) => self.push_toast(
                crate::state::ToastLevel::Error,
                format!("Project serialize error: {e}"),
            ),
        }
    }

    /// Save interpretation workspace: overwrites `current_project_path` if set, otherwise opens Save As.
    pub fn save_project_dialog(&mut self) {
        if let Some(existing) = self.current_project_path.clone() {
            self.write_project_to_path(&existing);
            return;
        }
        self.save_project_as_dialog();
    }

    /// Save interpretation workspace to a chosen `.stproj.json` path.
    pub fn save_project_as_dialog(&mut self) {
        let suggested = format!("{}.stproj.json", sanitize_filename(&self.volume.survey().name));
        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&suggested)
            .add_filter("SeisTect Project", &["json", "stproj.json"])
            .save_file()
        {
            self.write_project_to_path(&path);
        }
    }

    /// Open a previously saved `.stproj.json` interpretation workspace.
    pub fn open_project_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("SeisTect Project", &["json"])
            .pick_file()
        {
            match std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|txt| serde_json::from_str::<SeisProjectFile>(&txt).map_err(|e| e.to_string()))
            {
                Ok(proj) => {
                    let s = self.volume.survey().clone();
                    let dim_mismatch = proj.survey_dims != [0, 0, 0]
                        && proj.survey_dims != [s.n_il(), s.n_xl(), s.n_z()];
                    self.il_idx = proj.il_idx.min(s.n_il().saturating_sub(1));
                    self.xl_idx = proj.xl_idx.min(s.n_xl().saturating_sub(1));
                    self.z_idx = proj.z_idx.min(s.n_z().saturating_sub(1));
                    self.z_exaggeration = proj.z_exaggeration.clamp(0.25, 3.0);
                    self.camera.target = Vec3::from_array(proj.camera_target);
                    self.camera.yaw = proj.camera_yaw;
                    self.camera.pitch = proj.camera_pitch;
                    self.camera.distance = proj.camera_distance;
                    self.primary_mapper = proj.primary_mapper;
                    self.overlay_mapper = proj.overlay_mapper;
                    self.overlay_enabled = proj.overlay_enabled;
                    if proj.version >= 2 {
                        self.vol_render.enabled = proj.vol_render_enabled;
                        if proj.vol_render_deadband > 0.0 {
                            self.vol_render.deadband = proj.vol_render_deadband.clamp(0.0, 0.95);
                        }
                        if proj.vol_render_density > 0.0 {
                            self.vol_render.density = proj.vol_render_density.clamp(0.1, 10.0);
                        }
                        self.geobodies = proj.geobodies;
                        self.hypotheses = proj.hypotheses;
                        self.pinned_log_wells = proj.pinned_log_wells;
                        self.pinned_log_tracks = proj.pinned_log_tracks;
                        if !proj.viz_tabs.is_empty() {
                            self.viz_tabs = proj.viz_tabs;
                            self.active_viz_tab =
                                proj.active_viz_tab.min(self.viz_tabs.len().saturating_sub(1));
                            self.tile_split_mode =
                                proj.tile_split_mode && self.viz_tabs.len() >= 2;
                            self.next_viz_tab_id = self
                                .viz_tabs
                                .iter()
                                .map(|t| t.id)
                                .max()
                                .unwrap_or(0)
                                + 1;
                        }
                    }
                    if !proj.horizons.is_empty() {
                        self.horizons = proj.horizons;
                        self.active_horizon = 0;
                    }
                    if !proj.faults.is_empty() {
                        self.faults = proj.faults;
                        self.active_fault = 0;
                    }
                    if !proj.point_sets.is_empty() {
                        self.point_sets = proj.point_sets;
                        self.active_pointset = 0;
                    }
                    if !proj.wells.is_empty() {
                        self.wells = proj.wells;
                        self.expanded_wells = vec![true; self.wells.len()];
                        self.active_well = 0;
                    }
                    self.pick_undo_stack.clear();
                    self.pick_redo_stack.clear();
                    self.has_unsaved_changes = false;
                    self.current_project_path = Some(path.clone());
                    self.normalize_all_window_vis();
                    self.apply_tab_to_runtime(self.active_viz_tab);
                    self.dirty_geom = true;
                    self.dirty_interp = true;
                    self.dirty_luts = true;
                    self.dirty_section_2d = true;
                    self.section_2d_dirty_axes = [true, true, true];
                    self.dirty_frame = true;
                    self.refresh_all_slices();
                    if dim_mismatch {
                        self.push_toast(
                            crate::state::ToastLevel::Warning,
                            format!(
                                "Loaded '{}' — survey dimensions {:?} differ from active cube {}×{}×{}",
                                path.display(),
                                proj.survey_dims,
                                s.n_il(),
                                s.n_xl(),
                                s.n_z()
                            ),
                        );
                    } else {
                        self.push_toast(
                            crate::state::ToastLevel::Success,
                            format!("Loaded project '{}'", path.display()),
                        );
                    }
                }
                Err(e) => self.push_toast(
                    crate::state::ToastLevel::Error,
                    format!("Project load failed: {e}"),
                ),
            }
        }
    }

    /// Render the floating **Export Center** modal with every figure, volume, and interpretation export.
    pub fn render_export_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let attr_name = self.primary_attrib.display_name().to_string();
        let hor_name = self
            .horizons
            .get(self.active_horizon)
            .map(|h| format!("{} ({} pts)", h.name, h.pick_count()))
            .unwrap_or_else(|| "None".into());
        let fi = self.active_fault.min(self.faults.len().saturating_sub(1));
        let flt_pts = self.faults.get(fi).map(|f| f.total_points()).unwrap_or(0);
        let ps_pts = self
            .point_sets
            .get(self.active_pointset)
            .map(|p| p.points.len())
            .unwrap_or(0);
        let well_name = self
            .wells
            .get(self.active_well)
            .map(|w| w.name.clone())
            .unwrap_or_else(|| "None".into());

        let section_box = |ic: Icon, ic_col: u32, title: &'static str, subtitle: &'static str| {
            div()
                .p(px(12.))
                .rounded(px(10.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.))
                        .child(icon(ic, 15.0, ic_col))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(title),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(subtitle),
                                ),
                        ),
                )
        };

        let modal = div()
            .id("export-modal-box")
            .w(px(640.))
            .max_h(px(640.))
            .overflow_y_scroll()
            .rounded(px(12.))
            .bg(c(0x11151d))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .shadow_lg()
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .flex()
            .flex_col()
            .child(
                // Modal Header
                div()
                    .px(px(16.))
                    .py(px(12.))
                    .bg(c(BG_HEADER))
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
                            .child(icon(Icon::Export, 16.0, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Export Center & Deliverables"),
                            ),
                    )
                    .child(
                        div()
                            .id("exp-modal-close")
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.export_modal_open = false;
                                    cx.notify();
                                }),
                            )
                            .child("✕ Close"),
                    ),
            )
            .child(
                div()
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    // 1. One-Click Complete Bundle + Save Project
                    .child(
                        div()
                            .p(px(12.))
                            .rounded(px(10.))
                            .bg(c(0x162233))
                            .border_1()
                            .border_color(c(ACCENT_BLUE))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(10.))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(9.))
                                    .child(icon(Icon::Bundle, 20.0, ACCENT_ZSLICE))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                                    .text_color(c(TEXT_PRIMARY))
                                                    .child("One-Click Deliverable Package"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(c(TEXT_SECONDARY))
                                                    .child("Exports REPORT.md, 3D/2D/Random PNGs, all Horizons, Faults, Points, LAS wells & .stproj.json"),
                                            ),
                                    ),
                            )
                            .child(icon_action_button(
                                "exp-all-bundle",
                                Icon::Bundle,
                                0xffffff,
                                "Export All...",
                                true,
                                cx.listener(|this, _, _, cx| {
                                    this.export_all_bundle_dialog();
                                    cx.notify();
                                }),
                            )),
                    )
                    // 2. Visual Figures (PNG)
                    .child(
                        section_box(
                            Icon::Camera,
                            ACCENT_ZSLICE,
                            "Figures & Presentation Images (PNG)",
                            "High-resolution snapshots ready for reports and slide decks",
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.))
                                .child(icon_action_button(
                                    "exp-png-3d",
                                    Icon::Cube3D,
                                    ACCENT_ZSLICE,
                                    "3D Viewport (.png)",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_3d_png_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-png-2d",
                                    Icon::Section2D,
                                    ACCENT_INLINE,
                                    "2D Section (.png)",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_2d_png_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-png-rand",
                                    Icon::Wiggles,
                                    ACCENT_CROSSLINE,
                                    "Random Line (.png)",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_random_line_png_dialog();
                                        cx.notify();
                                    }),
                                )),
                        ),
                    )
                    // 3. Geological Interpretation
                    .child(
                        section_box(
                            Icon::Horizon,
                            ACCENT_HORIZON,
                            "Geological Interpretation (ASCII / CWLS Formats)",
                            "Export picked horizons, fault sticks, prospect targets, and wireline logs",
                        )
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap(px(6.))
                                .child(icon_action_button(
                                    "exp-hor-ascii",
                                    Icon::Horizon,
                                    ACCENT_HORIZON,
                                    format!("Horizon: {hor_name}"),
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_active_horizon_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-flt-ascii",
                                    Icon::Fault,
                                    ACCENT_FAULT,
                                    format!("Fault Sticks ({flt_pts} pts)"),
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_active_fault_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-pts-ascii",
                                    Icon::TargetPin,
                                    0x2dd4bf,
                                    format!("Point Set ({ps_pts} pts)"),
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_active_pointset_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-well-las",
                                    Icon::Well,
                                    ACCENT_WELL,
                                    format!("Well LAS: {well_name}"),
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_active_well_las_dialog();
                                        cx.notify();
                                    }),
                                )),
                        ),
                    )
                    // 4. 3D Seismic Volumes & Project Save
                    .child(
                        section_box(
                            Icon::Database,
                            ACCENT_CLOUD,
                            "3D Seismic Volumes & Project File",
                            "Export standard IEEE SEG-Y volumes, fast 64³ mmap cubes, or save your session",
                        )
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap(px(6.))
                                .child(icon_action_button(
                                    "exp-attr-sgy",
                                    Icon::Bolt,
                                    ACCENT_HORIZON,
                                    format!("Attribute SEG-Y ({attr_name})"),
                                    false,
                                    cx.listener(|this, _, window, cx| {
                                        this.export_active_attribute_segy_dialog(window, cx);
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-raw-sgy",
                                    Icon::Database,
                                    ACCENT_ZSLICE,
                                    "Raw Seismic (.sgy)",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.export_segy_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-sbrk",
                                    Icon::Cloud3D,
                                    ACCENT_CLOUD,
                                    "Convert -> 64³ .sbrk",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.save_bricked_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-save-proj",
                                    Icon::Save,
                                    ACCENT_WELL,
                                    "Save Project",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.save_project_dialog();
                                        cx.notify();
                                    }),
                                ))
                                .child(icon_action_button(
                                    "exp-save-proj-as",
                                    Icon::Save,
                                    ACCENT_ZSLICE,
                                    "Save As...",
                                    false,
                                    cx.listener(|this, _, _, cx| {
                                        this.save_project_as_dialog();
                                        cx.notify();
                                    }),
                                )),
                        ),
                    )
                    .child(
                        div()
                            .px(px(10.))
                            .py(px(6.))
                            .rounded(px(6.))
                            .bg(c(0x0b0e14))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(format!("Status: {}", self.status_msg)),
                    ),
            );

        div()
            .id("export-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05070bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.export_modal_open = false;
                    cx.notify();
                }),
            )
            .child(modal)
            .into_any_element()
    }

    /// Render the interactive **Quick-Start Guide & Controls** modal (`? Guide`).
    pub fn render_guide_modal(&self, cx: &mut Context<Self>) -> AnyElement {
        let step_card = |num: &'static str,
                         ic: Icon,
                         col: u32,
                         title: &'static str,
                         desc: &'static str,
                         btn: AnyElement| {
            div()
                .p(px(10.))
                .rounded(px(8.))
                .bg(c(BG_CARD))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(10.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(9.))
                        .child(
                            div()
                                .w(px(26.))
                                .h(px(26.))
                                .rounded(px(7.))
                                .bg(c(0x111722))
                                .border_1()
                                .border_color(c(col))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(icon(ic, 14.0, col)),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .child(
                                    div()
                                        .text_size(px(12.))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(format!("{num}. {title}")),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(desc),
                                ),
                        ),
                )
                .child(btn)
        };

        let modal = div()
            .id("guide-modal-box")
            .w(px(640.))
            .max_h(px(640.))
            .overflow_y_scroll()
            .rounded(px(12.))
            .bg(c(0x11151d))
            .border_1()
            .border_color(c(BORDER_STRONG))
            .shadow_lg()
            .overflow_hidden()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .flex()
            .flex_col()
            .child(
                div()
                    .px(px(16.))
                    .py(px(12.))
                    .bg(c(BG_HEADER))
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
                            .child(icon(Icon::Help, 16.0, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .text_size(px(14.))
                                    .font_weight(gpui::FontWeight::BOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Welcome to SeisTect — Quick-Start Workflow"),
                            ),
                    )
                    .child(
                        div()
                            .id("guide-modal-close")
                            .px(px(8.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(c(BG_CONTROL))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_SECONDARY))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.guide_modal_open = false;
                                    cx.notify();
                                }),
                            )
                            .child("✕ Close"),
                    ),
            )
            .child(
                div()
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(step_card(
                        "1",
                        Icon::Palette,
                        ACCENT_FAULT,
                        "Reveal Faults & Channels",
                        "Co-render Similarity/Coherence over grayscale seismic to expose the normal fault & fluvial channel.",
                        icon_action_button(
                            "gs-faults",
                            Icon::Fault,
                            ACCENT_FAULT,
                            "Try Fault View",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.apply_quick_look(1);
                                this.guide_modal_open = false;
                                cx.notify();
                            }),
                        ),
                    ))
                    .child(step_card(
                        "2",
                        Icon::SplitView,
                        ACCENT_INLINE,
                        "Interpret Side-by-Side (3D + 2D)",
                        "Open synchronized 3D & 2D Inline/Crossline windows with wiggles and direct Shift+Click picking.",
                        icon_action_button(
                            "gs-split",
                            Icon::SplitView,
                            ACCENT_INLINE,
                            "Open 3D + 2D",
                            false,
                            cx.listener(|this, _, _, cx| {
                                if this.viz_tabs.len() < 2 {
                                    this.add_2d_tab(SliceAxis::Inline);
                                }
                                this.tile_split_mode = true;
                                this.dirty_section_2d = true;
                                this.guide_modal_open = false;
                                this.mark_frame_dirty();
                                cx.notify();
                            }),
                        ),
                    ))
                    .child(step_card(
                        "3",
                        Icon::LogTracks,
                        ACCENT_WELL,
                        "Inspect Well Logs & Seismic Tie",
                        "Compare EXP-1 & APP-2 wireline curves (GR/DT/RHOB) against live wellbore seismic amplitudes.",
                        icon_action_button(
                            "gs-logs",
                            Icon::Well,
                            ACCENT_WELL,
                            "Open Log View",
                            false,
                            cx.listener(|this, _, _, cx| {
                                let w = this.active_well;
                                this.open_log_view_for(w, None);
                                this.guide_modal_open = false;
                                cx.notify();
                            }),
                        ),
                    ))
                    .child(step_card(
                        "4",
                        Icon::Bolt,
                        ACCENT_HORIZON,
                        "Run Custom Mojo SIMD Kernels",
                        "Load or hot-reload custom Mojo kernels, tune live parameter sliders, or bake into the 3D cube.",
                        icon_action_button(
                            "gs-mojo",
                            Icon::Bolt,
                            ACCENT_HORIZON,
                            "Open Mojo Studio",
                            false,
                            cx.listener(|this, _, _, cx| {
                                this.ribbon_tab = RibbonTab::MojoKernels;
                                this.inspector_open = true;
                                this.guide_modal_open = false;
                                cx.notify();
                            }),
                        ),
                    ))
                    .child(step_card(
                        "5",
                        Icon::Export,
                        ACCENT_ZSLICE,
                        "Generate Figures & Exports",
                        "Save 3D/2D PNG snapshots, Attribute SEG-Y, ASCII Horizons/Faults, LAS wells, or a full bundle.",
                        icon_action_button(
                            "gs-export",
                            Icon::Export,
                            0xffffff,
                            "Open Export Center",
                            true,
                            cx.listener(|this, _, _, cx| {
                                this.guide_modal_open = false;
                                this.export_modal_open = true;
                                cx.notify();
                            }),
                        ),
                    ))
                    .child(
                        div()
                            .mt(px(4.))
                            .p(px(10.))
                            .rounded(px(8.))
                            .bg(c(0x0b0e14))
                            .border_1()
                            .border_color(c(BORDER_SUBTLE))
                            .text_size(px(10.5))
                            .text_color(c(TEXT_SECONDARY))
                            .child(
                                "CONTROLS:  Left-Drag Slice = Move Slice  ·  Left-Drag Empty / Alt+Drag = Orbit  ·  Right/Mid-Drag = Pan  ·  Wheel = Zoom\n\
                                 PICKING:   Shift+Click = Quick Horizon Seed  ·  Seed/Fault/Point Mode (Alt+Drag still orbits)  ·  Dbl-Click = Focus\n\
                                 SHORTCUTS: [1/2/3] Toggle Slices  ·  [4] 3D Cloud  ·  [M] Orbit Mode  ·  [R] Reset Cam  ·  [Ctrl+Z] Undo Pick",
                            ),
                    ),
            );

        div()
            .id("guide-modal-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05070bcc))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.guide_modal_open = false;
                    cx.notify();
                }),
            )
            .child(modal)
            .into_any_element()
    }
}
