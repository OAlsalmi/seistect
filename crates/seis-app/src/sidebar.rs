use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke};
use seis_attrib::{AttributeKind, RustCpuBackend};
use seis_core::{ColormapPreset, SliceAxis};
use seis_interp::TrackEvent;

use crate::app::{InteractionMode, SeisTectApp};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarTab {
    Layers,
    Attributes,
    Interpret,
    Data,
}

impl SeisTectApp {
    pub(crate) fn draw_scene_tree(&mut self, ui: &mut egui::Ui) {
        // Clean segmented category bar at the top of the side panel — zero endless scrolling!
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            sidebar_tab_btn(ui, &mut self.sidebar_tab, SidebarTab::Layers, "Layers");
            sidebar_tab_btn(ui, &mut self.sidebar_tab, SidebarTab::Attributes, "Attributes");
            sidebar_tab_btn(ui, &mut self.sidebar_tab, SidebarTab::Interpret, "Interpret");
            sidebar_tab_btn(ui, &mut self.sidebar_tab, SidebarTab::Data, "Data");
        });
        ui.add_space(4.0);
        ui.separator();

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(4.0);
                match self.sidebar_tab {
                    SidebarTab::Layers => self.draw_sidebar_layers(ui),
                    SidebarTab::Attributes => self.draw_sidebar_attributes(ui),
                    SidebarTab::Interpret => self.draw_sidebar_interpret(ui),
                    SidebarTab::Data => self.draw_sidebar_data(ui),
                }
            });
    }

    fn draw_sidebar_layers(&mut self, ui: &mut egui::Ui) {
        let survey = self.volume.survey().clone();

        // 1. Orthogonal Slices Card (human-readable survey numbers + nudge buttons!)
        section_card(ui, "Seismic Slices", |ui| {
            // Inline
            let il_num = survey.inline.value_at(self.il_idx);
            let max_il = survey.n_il().saturating_sub(1);
            let il_before = self.il_idx;
            slice_control_row(
                ui,
                &mut self.show_inline,
                Color32::from_rgb(242, 95, 82),
                &format!("Inline  {il_num}"),
                &mut self.il_idx,
                max_il,
            );

            // Crossline
            let xl_num = survey.crossline.value_at(self.xl_idx);
            let max_xl = survey.n_xl().saturating_sub(1);
            let xl_before = self.xl_idx;
            slice_control_row(
                ui,
                &mut self.show_crossline,
                Color32::from_rgb(70, 215, 120),
                &format!("Crossline  {xl_num}"),
                &mut self.xl_idx,
                max_xl,
            );

            // Z-Slice
            let z_val = survey.z.value_at(self.z_idx);
            let max_z = survey.n_z().saturating_sub(1);
            let z_before = self.z_idx;
            slice_control_row(
                ui,
                &mut self.show_zslice,
                Color32::from_rgb(75, 175, 252),
                &format!("Time/Depth  {z_val:.0} {}", survey.z_domain.unit_label()),
                &mut self.z_idx,
                max_z,
            );

            if self.il_idx != il_before {
                self.refresh_slice(SliceAxis::Inline);
                self.dirty_geom = true;
            }
            if self.xl_idx != xl_before {
                self.refresh_slice(SliceAxis::Crossline);
                self.dirty_geom = true;
            }
            if self.z_idx != z_before {
                self.refresh_slice(SliceAxis::ZSlice);
                self.dirty_geom = true;
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.small_button("Show All").clicked() {
                    self.show_inline = true;
                    self.show_crossline = true;
                    self.show_zslice = true;
                }
                if ui.small_button("Center Slices").clicked() {
                    self.set_slice_index(SliceAxis::Inline, survey.n_il() / 2);
                    self.set_slice_index(SliceAxis::Crossline, survey.n_xl() / 2);
                    self.set_slice_index(SliceAxis::ZSlice, survey.n_z() / 2);
                }
                if ui
                    .small_button("Slide in 3D")
                    .on_hover_text("Grab and drag slices directly in the 3D viewport")
                    .clicked()
                {
                    self.interaction_mode = InteractionMode::SlideSlice;
                }
            });
        });

        ui.add_space(8.0);

        // 2. 3D Volume Cloud Card
        section_card(ui, "3D Volume Cloud", |ui| {
            ui.checkbox(&mut self.vol_render.enabled, "Show Translucent 3D Volume")
                .on_hover_text("Raymarches strong seismic reflectors & bright spots in 3D");

            if self.vol_render.enabled {
                ui.add_space(4.0);
                ui.add(
                    egui::Slider::new(&mut self.vol_render.deadband, 0.0..=0.92)
                        .text("Hide Weak Signal"),
                )
                .on_hover_text("Higher values peel away background noise to isolate bright spots & channels");
                ui.add(
                    egui::Slider::new(&mut self.vol_render.density, 0.2..=6.0)
                        .text("Cloud Opacity"),
                );
                ui.add(
                    egui::Slider::new(&mut self.vol_render.steps, 48..=256).text("Render Quality"),
                );

                egui::CollapsingHeader::new("Crop Sub-Volume Box")
                    .default_open(false)
                    .show(ui, |ui| {
                        crop_pair(ui, "Inline", &mut self.vol_render.crop_il);
                        crop_pair(ui, "Crossline", &mut self.vol_render.crop_xl);
                        crop_pair(ui, "Vertical Z", &mut self.vol_render.crop_z);
                        if ui.small_button("Reset Crop").clicked() {
                            self.vol_render.crop_il = [0.0, 1.0];
                            self.vol_render.crop_xl = [0.0, 1.0];
                            self.vol_render.crop_z = [0.0, 1.0];
                        }
                    });
            }
        });

        ui.add_space(8.0);

        // 3. Scene Display Card
        section_card(ui, "Scene Display", |ui| {
            ui.checkbox(&mut self.show_bbox, "Survey Bounding Box & Axes");
            ui.checkbox(&mut self.smooth_interp, "Smooth Interpolation (Bilinear)");
            if ui
                .add(
                    egui::Slider::new(&mut self.z_exaggeration, 0.25..=3.0)
                        .text("Vertical Stretch"),
                )
                .changed()
            {
                self.dirty_geom = true;
                self.dirty_interp = true;
            }
        });
    }

    fn draw_sidebar_attributes(&mut self, ui: &mut egui::Ui) {
        // 1. One-Click Geophysical Look Presets!
        section_card(ui, "Quick Seismic Looks", |ui| {
            ui.label(
                RichText::new("Apply common interpretation views in one click:")
                    .small()
                    .weak(),
            );
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Raw Seismic")
                    .on_hover_text("Classic Red-White-Blue seismic amplitudes")
                    .clicked()
                {
                    self.primary_attrib = AttributeKind::RawAmplitude;
                    self.primary_mapper.preset = ColormapPreset::SeismicRwb;
                    self.overlay_enabled = false;
                    self.refresh_all_slices();
                    self.auto_clip_primary();
                    self.dirty_luts = true;
                }
                if ui
                    .button("Faults & Channels")
                    .on_hover_text("Blends multi-trace Coherence over Raw Amplitude so faults & channels pop out")
                    .clicked()
                {
                    self.primary_attrib = AttributeKind::RawAmplitude;
                    self.primary_mapper.preset = ColormapPreset::Grayscale;
                    self.overlay_attrib = AttributeKind::Similarity {
                        il_stepout: 1,
                        xl_stepout: 1,
                        z_half_window: 6,
                    };
                    self.overlay_mapper.preset = ColormapPreset::Coherence;
                    self.overlay_mapper.opacity = 0.88;
                    self.overlay_enabled = true;
                    self.refresh_all_slices();
                    self.auto_clip_primary();
                    self.auto_clip_overlay();
                    self.dirty_luts = true;
                }
                if ui
                    .button("Bright Spots (Envelope)")
                    .on_hover_text("Hilbert Envelope highlights hydrocarbon bright spots and channel energy")
                    .clicked()
                {
                    self.primary_attrib = AttributeKind::Envelope;
                    self.primary_mapper.preset = ColormapPreset::Viridis;
                    self.overlay_enabled = false;
                    self.refresh_all_slices();
                    self.auto_clip_primary();
                    self.dirty_luts = true;
                }
                if ui
                    .button("Reflector Phase")
                    .on_hover_text("Instantaneous Phase reveals thin beds and subtle faults independent of amplitude")
                    .clicked()
                {
                    self.primary_attrib = AttributeKind::InstantaneousPhase;
                    self.primary_mapper.preset = ColormapPreset::Spectrum;
                    self.overlay_enabled = false;
                    self.refresh_all_slices();
                    self.auto_clip_primary();
                    self.dirty_luts = true;
                }
            });
        });

        ui.add_space(8.0);

        // 2. Base Layer Attribute
        section_card(ui, "Base Attribute", |ui| {
            let changed = attribute_picker_ui(ui, "prim_attr", &mut self.primary_attrib);
            if changed {
                self.primary_mapper.preset = self.primary_attrib.default_colormap();
                self.refresh_all_slices();
                self.auto_clip_primary();
                self.dirty_luts = true;
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Colors:");
                egui::ComboBox::from_id_salt("sidebar_prim_cmap")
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
                if ui.small_button("Auto Clip").clicked() {
                    self.auto_clip_primary();
                    self.dirty_random_tex = true;
                }
            });
        });

        ui.add_space(8.0);

        // 3. Co-Rendered Overlay Attribute
        section_card(ui, "Overlay Blend (Co-Rendering)", |ui| {
            if ui
                .checkbox(&mut self.overlay_enabled, "Blend Second Attribute on Top")
                .changed()
            {
                self.refresh_all_slices();
                if self.overlay_enabled {
                    self.auto_clip_overlay();
                }
            }

            if self.overlay_enabled {
                ui.add_space(4.0);
                let changed = attribute_picker_ui(ui, "ovl_attr", &mut self.overlay_attrib);
                if changed {
                    self.overlay_mapper.preset = self.overlay_attrib.default_colormap();
                    self.refresh_all_slices();
                    self.auto_clip_overlay();
                    self.dirty_luts = true;
                }

                ui.add(
                    egui::Slider::new(&mut self.overlay_mapper.opacity, 0.0..=1.0)
                        .text("Blend Strength"),
                );

                ui.horizontal(|ui| {
                    ui.label("Colors:");
                    egui::ComboBox::from_id_salt("ovl_cmap")
                        .selected_text(self.overlay_mapper.preset.name())
                        .show_ui(ui, |ui| {
                            for preset in ColormapPreset::ALL {
                                if ui
                                    .selectable_value(
                                        &mut self.overlay_mapper.preset,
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
            }
        });
    }

    fn draw_sidebar_interpret(&mut self, ui: &mut egui::Ui) {
        // 1. Horizon Auto-Tracker Card
        section_card(ui, "3D Horizon Auto-Tracker (MPE)", |ui| {
            if let Some(hor) = self.horizons.get_mut(self.active_horizon) {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut hor.visible, RichText::new(&hor.name).strong()).changed() {
                        self.dirty_interp = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{} traces", hor.pick_count()))
                                .small()
                                .color(Color32::from_rgb(255, 205, 95)),
                        );
                    });
                });

                if ui
                    .checkbox(&mut hor.color_by_depth, "Color Surface by Elevation")
                    .changed()
                {
                    self.dirty_interp = true;
                }
            }

            ui.add_space(4.0);
            let picking_hor = self.interaction_mode == InteractionMode::PickHorizonSeed;
            let pick_btn = egui::Button::new(
                RichText::new(if picking_hor {
                    "● Picking Horizon Seeds (Click any 3D slice)"
                } else {
                    "+ Pick Horizon Seed on 3D Slice"
                })
                .color(if picking_hor {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(235, 240, 250)
                }),
            )
            .fill(if picking_hor {
                Color32::from_rgb(44, 120, 210)
            } else {
                Color32::from_rgb(42, 50, 65)
            });
            if ui.add_sized([ui.available_width(), 28.0], pick_btn).clicked() {
                self.interaction_mode = if picking_hor {
                    InteractionMode::Navigate
                } else {
                    InteractionMode::PickHorizonSeed
                };
            }

            ui.add_space(6.0);
            let mut tracker_changed = false;
            ui.horizontal(|ui| {
                ui.label("Snap to:");
                egui::ComboBox::from_id_salt("track_event")
                    .selected_text(self.tracker_cfg.event.name())
                    .show_ui(ui, |ui| {
                        for ev in TrackEvent::ALL {
                            if ui
                                .selectable_value(&mut self.tracker_cfg.event, ev, ev.name())
                                .changed()
                            {
                                tracker_changed = true;
                            }
                        }
                    });
            });

            if ui
                .add(
                    egui::Slider::new(&mut self.tracker_cfg.min_correlation, 0.30..=0.98)
                        .text("Strictness"),
                )
                .on_hover_text("Higher values stop more sharply at faults and noisy zones")
                .changed()
            {
                tracker_changed = true;
            }
            if ui
                .add(
                    egui::Slider::new(&mut self.tracker_cfg.max_dip_samples, 1..=10)
                        .text("Max Dip Jump"),
                )
                .changed()
            {
                tracker_changed = true;
            }
            if tracker_changed {
                self.retrack_active_horizon();
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Re-Track").clicked() {
                    self.retrack_active_horizon();
                }
                if ui.button("Clear Seeds").clicked()
                    && let Some(hor) = self.horizons.get_mut(self.active_horizon)
                {
                    hor.clear();
                    self.dirty_interp = true;
                    self.status_msg = "Cleared horizon seeds".into();
                }
                if ui.button("Export ASCII...").clicked() {
                    self.export_active_horizon_dialog();
                }
            });
        });

        ui.add_space(8.0);

        // 2. Fault Sticks Card
        section_card(ui, "Fault Sticks & Surfaces", |ui| {
            if let Some(flt) = self.faults.first_mut() {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut flt.visible, RichText::new(&flt.name).strong()).changed() {
                        self.dirty_interp = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} sticks ({} pts)",
                                flt.sticks.len(),
                                flt.total_points()
                            ))
                            .small()
                            .weak(),
                        );
                    });
                });

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("+ New Fault Stick")
                        .on_hover_text("Start a new stick, then click points along the fault on a slice")
                        .clicked()
                    {
                        flt.start_new_stick();
                        self.interaction_mode = InteractionMode::PickFaultStick;
                        self.status_msg =
                            "Fault stick mode active — click points along a fault on any 3D slice"
                                .into();
                    }
                    if ui.button("Clear").clicked() {
                        flt.clear();
                        self.dirty_interp = true;
                    }
                });
            }
        });

        ui.add_space(8.0);

        // 3. Wells Card
        section_card(ui, "Wells & Wireline Logs", |ui| {
            for (idx, w) in self.wells.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut w.visible, "").changed() {
                        self.dirty_interp = true;
                    }
                    if ui.selectable_label(self.active_well == idx, &w.name).clicked() {
                        self.active_well = idx;
                    }
                });
            }
            ui.add_space(4.0);
            if ui.button("Import LAS 2.0 Well...").clicked() {
                self.import_las_well_dialog();
            }
        });
    }

    fn draw_sidebar_data(&mut self, ui: &mut egui::Ui) {
        let s = self.volume.survey().clone();

        section_card(ui, "Active Survey", |ui| {
            ui.strong(&s.name);
            ui.add_space(2.0);
            ui.label(
                RichText::new(format!(
                    "Storage: {}\nInline: {} .. {} (n={})\nCrossline: {} .. {} (n={})\nVertical: {:.0} .. {:.0} {} (dt={})",
                    self.storage_label,
                    s.inline.start,
                    s.inline.stop,
                    s.n_il(),
                    s.crossline.start,
                    s.crossline.stop,
                    s.n_xl(),
                    s.z.start,
                    s.z.stop(),
                    s.z_domain.unit_label(),
                    s.z.step
                ))
                .small()
                .weak(),
            );
        });

        ui.add_space(8.0);

        section_card(ui, "Import & Storage", |ui| {
            if ui
                .add_sized([ui.available_width(), 26.0], egui::Button::new("Open SEG-Y Volume..."))
                .clicked()
            {
                self.open_segy_dialog();
            }
            ui.add_space(4.0);
            if ui
                .add_sized(
                    [ui.available_width(), 26.0],
                    egui::Button::new("Open Fast Bricked (.sbrk)..."),
                )
                .clicked()
            {
                self.open_bricked_dialog();
            }
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .button("Convert -> 64³ .sbrk")
                    .on_hover_text("Save as memory-mapped 64^3 bricked cube for instant Z-slicing on huge datasets")
                    .clicked()
                {
                    self.save_bricked_dialog();
                }
                if ui.button("Export SEG-Y...").clicked() {
                    self.export_segy_dialog();
                }
            });
            ui.add_space(4.0);
            if ui.small_button("Reset to Synthetic Basin 3D").clicked() {
                let vol = seis_io::generate_synthetic_volume(&seis_io::SyntheticConfig::default());
                self.load_volume(
                    Box::new(vol),
                    "RAM Cube",
                    crate::app::default_synthetic_notes().to_string(),
                    "Regenerated Synthetic Basin 3D".into(),
                );
            }
        });

        ui.add_space(8.0);

        section_card(ui, "Compute Acceleration", |ui| {
            ui.label(
                RichText::new(format!("Engine: {}", self.engine.backend_name()))
                    .small()
                    .strong(),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Load Mojo .so...").clicked() {
                    self.load_mojo_backend_dialog();
                }
                if ui.button("Rust CPU").clicked() {
                    self.engine.set_backend(Box::new(RustCpuBackend));
                    self.refresh_all_slices();
                    self.status_msg = "Switched to Rust CPU (rayon + rustfft) backend".into();
                }
            });
            ui.label(
                RichText::new("Build mojo/seis_kernels.mojo with ./mojo/build.sh to attach MLIR SIMD/GPU kernels.")
                    .small()
                    .weak(),
            );
        });
    }
}

fn sidebar_tab_btn(ui: &mut egui::Ui, current: &mut SidebarTab, tab: SidebarTab, label: &str) {
    let selected = *current == tab;
    let fill = if selected {
        Color32::from_rgb(44, 110, 195)
    } else {
        Color32::from_rgb(32, 37, 46)
    };
    let text_col = if selected {
        Color32::WHITE
    } else {
        Color32::from_rgb(185, 195, 210)
    };
    let btn = egui::Button::new(RichText::new(label).size(12.0).color(text_col))
        .fill(fill)
        .corner_radius(CornerRadius::same(5));
    if ui.add(btn).clicked() {
        *current = tab;
    }
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    Frame::NONE
        .fill(Color32::from_rgb(24, 29, 38))
        .stroke(Stroke::new(1.0, Color32::from_rgb(48, 58, 74)))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                RichText::new(title)
                    .size(13.0)
                    .strong()
                    .color(Color32::from_rgb(220, 232, 248)),
            );
            ui.add_space(5.0);
            add_contents(ui);
        });
}

fn slice_control_row(
    ui: &mut egui::Ui,
    visible: &mut bool,
    accent: Color32,
    label: &str,
    idx: &mut usize,
    max_idx: usize,
) {
    ui.horizontal(|ui| {
        ui.checkbox(visible, "");
        ui.colored_label(accent, RichText::new(label).strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+").clicked() {
                *idx = (*idx + 1).min(max_idx);
            }
            if ui.small_button("−").clicked() {
                *idx = idx.saturating_sub(1);
            }
        });
    });
    ui.add_sized(
        [ui.available_width(), 18.0],
        egui::Slider::new(idx, 0..=max_idx).show_value(false),
    );
    ui.add_space(3.0);
}

fn crop_pair(ui: &mut egui::Ui, label: &str, range: &mut [f32; 2]) {
    ui.horizontal(|ui| {
        ui.label(format!("{label:<10}"));
        ui.add(
            egui::DragValue::new(&mut range[0])
                .speed(0.01)
                .range(0.0..=0.95)
                .prefix("Min "),
        );
        ui.add(
            egui::DragValue::new(&mut range[1])
                .speed(0.01)
                .range(0.05..=1.0)
                .prefix("Max "),
        );
    });
}

fn attribute_picker_ui(ui: &mut egui::Ui, id_salt: &str, kind: &mut AttributeKind) -> bool {
    let mut changed = false;
    let presets = AttributeKind::presets();
    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(kind.display_name())
        .width(ui.available_width() - 8.0)
        .show_ui(ui, |ui| {
            for p in presets {
                let selected = std::mem::discriminant(kind) == std::mem::discriminant(&p);
                if ui.selectable_label(selected, p.display_name()).clicked() && !selected {
                    *kind = p;
                    changed = true;
                }
            }
        });

    match kind {
        AttributeKind::RmsEnergy { half_window } => {
            if ui
                .add(egui::Slider::new(half_window, 1..=24).text("Window Size"))
                .changed()
            {
                changed = true;
            }
        }
        AttributeKind::Bandpass { low_hz, high_hz } => {
            if ui
                .add(egui::Slider::new(low_hz, 2.0..=80.0).text("Low Cut (Hz)"))
                .changed()
            {
                if *high_hz <= *low_hz + 4.0 {
                    *high_hz = *low_hz + 4.0;
                }
                changed = true;
            }
            if ui
                .add(egui::Slider::new(high_hz, 6.0..=120.0).text("High Cut (Hz)"))
                .changed()
            {
                if *low_hz >= *high_hz - 4.0 {
                    *low_hz = (*high_hz - 4.0).max(2.0);
                }
                changed = true;
            }
        }
        AttributeKind::Similarity {
            il_stepout,
            xl_stepout,
            z_half_window,
        } => {
            if ui
                .add(egui::Slider::new(il_stepout, 1..=3).text("Inline Radius"))
                .changed()
            {
                changed = true;
            }
            if ui
                .add(egui::Slider::new(xl_stepout, 1..=3).text("Crossline Radius"))
                .changed()
            {
                changed = true;
            }
            if ui
                .add(egui::Slider::new(z_half_window, 2..=16).text("Vertical Window"))
                .changed()
            {
                changed = true;
            }
        }
        _ => {}
    }

    changed
}
