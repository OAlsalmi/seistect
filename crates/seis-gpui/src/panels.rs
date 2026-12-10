use gpui::{
    AnyElement, Context, Corners, InteractiveElement, IntoElement, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, canvas, div, px, rgb, rgba,
};
use seis_attrib::{AttributeFamily, AttributeKind, GsdMode};
use seis_core::ColormapPreset;
use seis_interp::TrackEvent;

use crate::attribute_dialog::AttributeDialogOp;
use crate::icons::{Icon, icon};
use crate::state::{DrawerTab, InteractionMode, RibbonTab, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_CROSSLINE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL,
    ACCENT_ZSLICE, BG_ACTIVE_TINT, BG_CONTROL, BG_HEADER, BG_HOVER, BG_SIDEBAR, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};
use crate::widgets::{
    card, icon_action_button, sleek_slider, toggle_switch, vector_line_plot,
};

impl SeisWorkstation {
    /// Pure Left **Input Tree** pane — zero module tabs on the tree!
    /// All modules (`Home`, `Seismic Interpretation`, `Attributes`, `Flattening & RGT`,
    /// `Wells & Logs`, `Mojo & Kernels`, `Agent & Discovery`) live on the Top Ribbon.
    pub fn render_input_tree_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        div()
            .w(px(286.))
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_r_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(30.))
                    .px(px(10.))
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
                            .gap(px(6.))
                            .child(icon(Icon::Tree, 12.5, ACCENT_ZSLICE))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child("INPUT TREE"),
                            ),
                    )
                    .child(
                        div()
                            .id("input-tree-hide")
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.sidebar_open = false;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            .child(
                div()
                    .id("sidebar-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(self.render_tab_object_tree(cx)),
            )
            .into_any_element()
    }

    /// Contextual Right-Docked **Process / Inspector** pane reflecting the active Ribbon Module.
    /// Closed by default for maximum viewport focus; toggled from the ribbon's `Process` or settings buttons.
    pub fn render_inspector_pane(&self, cx: &mut Context<Self>) -> AnyElement {
        let title = self.ribbon_tab.inspector_title();
        let body = match self.ribbon_tab {
            RibbonTab::Home => self.render_tab_data(cx),
            RibbonTab::SeismicInterp | RibbonTab::WellsLogs => self.render_tab_interpret(cx),
            RibbonTab::Attributes => self.render_tab_attributes(cx),
            RibbonTab::Flattening => self.render_flattener_panel(cx),
            RibbonTab::MojoKernels => self.render_tab_mojo(cx),
            RibbonTab::AgentDiscovery => self.render_tab_agent(cx),
        };

        div()
            .w(px(304.))
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_l_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(30.))
                    .px(px(10.))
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
                            .gap(px(6.))
                            .child(icon(Icon::Sliders, 12.0, ACCENT_BLUE))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_SECONDARY))
                                    .child(title),
                            ),
                    )
                    .child(
                        div()
                            .id("inspector-close")
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(10.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.inspector_open = false;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("✕"),
                    ),
            )
            .child(
                div()
                    .id("inspector-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .child(body),
            )
            .into_any_element()
    }

    fn render_tab_attributes(&self, cx: &mut Context<Self>) -> AnyElement {
        let look_tile = |id: &'static str, title: &'static str, sub: &'static str, dot: u32, idx: usize| {
            div()
                .id(id)
                .flex_1()
                .p(px(9.))
                .rounded(px(8.))
                .bg(c(BG_CONTROL))
                .hover(|s| s.bg(c(BG_HOVER)))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .cursor_pointer()
                .flex()
                .flex_col()
                .gap(px(3.))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.apply_quick_look(idx);
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.))
                        .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(dot)))
                        .child(
                            div()
                                .text_size(px(12.))
                                .font_weight(gpui::FontWeight::MEDIUM)
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        ),
                )
                .child(div().text_size(px(10.5)).text_color(c(TEXT_MUTED)).child(sub))
        };

        let looks_card = card("QUICK SEISMIC LOOKS")
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(look_tile("lk-0", "Raw Seismic", "Classic RWB", ACCENT_INLINE, 0))
                    .child(look_tile("lk-1", "Faults", "Coherence blend", ACCENT_FAULT, 1)),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(look_tile("lk-2", "Bright Spots", "Hilbert envelope", ACCENT_HORIZON, 2))
                    .child(look_tile("lk-3", "Phase", "Thin-bed view", ACCENT_ZSLICE, 3)),
            );

        // Primary attribute selector grouped cleanly by the 3 disciplined attribute families.
        // Clicking any attribute opens the Compute Attribute dialog to pick input volume, parameters,
        // and output volume name (creating a real 3D attribute volume in the Input Tree).
        let mut attr_card = card("COMPUTE ATTRIBUTE (3 FAMILIES)");
        let all_presets = AttributeKind::presets();
        for family in [
            AttributeFamily::AmplitudeEnergy,
            AttributeFamily::FrequencyWaveform,
            AttributeFamily::GeometryContinuity,
        ] {
            attr_card = attr_card.child(
                div()
                    .pt(px(4.))
                    .pb(px(1.))
                    .text_size(px(9.5))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(c(TEXT_MUTED))
                    .child(family.label().to_uppercase()),
            );
            for (i, preset) in all_presets.iter().enumerate() {
                if preset.family() != family {
                    continue;
                }
                let preset_c = preset.clone();
                let is_raw = matches!(preset, AttributeKind::RawAmplitude);
                let selected = is_raw && matches!(self.primary_attrib, AttributeKind::RawAmplitude);
                let name = preset.display_name().to_string();
                attr_card = attr_card.child(
                    div()
                        .id(("pattr", i))
                        .px(px(9.))
                        .py(px(4.))
                        .rounded(px(6.))
                        .bg(if selected {
                            c(BG_ACTIVE_TINT)
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(move |s| {
                            if selected {
                                s.bg(c(BG_ACTIVE_TINT))
                            } else {
                                s.bg(c(BG_HOVER))
                            }
                        })
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.5))
                        .text_color(if selected {
                            c(TEXT_PRIMARY)
                        } else {
                            c(TEXT_SECONDARY)
                        })
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if is_raw {
                                    this.primary_attrib = AttributeKind::RawAmplitude;
                                    this.primary_mapper.preset = ColormapPreset::SeismicRwb;
                                    this.refresh_all_slices();
                                    this.auto_clip_primary();
                                    this.dirty_luts = true;
                                } else {
                                    this.open_attribute_dialog_for_kind(&preset_c);
                                }
                                cx.notify();
                            }),
                        )
                        .child(name)
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(if is_raw {
                                    if selected { "●" } else { "" }
                                } else {
                                    "Configure →"
                                }),
                        ),
                );
            }
        }

        let custom_kernels = self.engine.custom_kernels().to_vec();
        for (ki, ck) in custom_kernels.iter().enumerate() {
            let kname = ck.name.clone();
            attr_card = attr_card.child(
                div()
                    .id(("pattr-mojo", ki))
                    .px(px(9.))
                    .py(px(5.))
                    .rounded(px(6.))
                    .bg(rgba(0x00000000))
                    .hover(|s| s.bg(c(BG_HOVER)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .text_size(px(11.5))
                    .text_color(c(ACCENT_HORIZON))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::CustomMojo(ki));
                            cx.notify();
                        }),
                    )
                    .child(kname)
                    .child("MOJO →"),
            );
        }

        // Colormap & Overlay Card
        let mut cmap_card = card("COLORMAP & CO-RENDER BLEND")
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.))
                    .children(ColormapPreset::ALL.into_iter().enumerate().map(|(i, p)| {
                        let active = self.primary_mapper.preset == p;
                        div()
                            .id(("cm", i))
                            .px(px(7.))
                            .py(px(3.))
                            .rounded(px(5.))
                            .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if active {
                                    s.bg(c(ACCENT_BLUE))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(10.5))
                            .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.primary_mapper.preset = p;
                                    this.dirty_luts = true;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child(p.name())
                    })),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .pt(px(4.))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Coherence Fault Overlay"),
                    )
                    .child(toggle_switch(
                        "sw-ovl",
                        self.overlay_enabled,
                        ACCENT_FAULT,
                        cx.listener(|this, _, _, cx| {
                            this.overlay_enabled = !this.overlay_enabled;
                            this.refresh_all_slices();
                            if this.overlay_enabled {
                                this.auto_clip_overlay();
                            }
                            cx.notify();
                        }),
                    )),
            );

        if self.overlay_enabled {
            cmap_card = cmap_card.child(labeled_slider(
                "Overlay Strength",
                format!("{:.0}%", self.overlay_mapper.opacity * 100.0),
                "sl-ovl-op",
                self.overlay_mapper.opacity,
                ACCENT_FAULT,
                cx.listener(|this, t: &f32, _, cx| {
                    this.overlay_mapper.opacity = t.clamp(0.0, 1.0);
                    this.mark_frame_dirty();
                    cx.notify();
                }),
            ));
        }

        let derived_card = card("DERIVED 3D VOLUMES (CONFIGURE)")
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "attr-dip-gst",
                        Icon::Layers,
                        0xa78bfa,
                        "Dip & Coh...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::GstDipSet);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "attr-sweetness",
                        Icon::Bolt,
                        0xfbbf24,
                        "Sweetness...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::Sweetness);
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "attr-dip-filter",
                        Icon::Sliders,
                        0x22d3ee,
                        "Dip Filter...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_attribute_dialog(AttributeDialogOp::DipSteeredMedian);
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "attr-spec-rgb",
                        Icon::Map2D,
                        ACCENT_HORIZON,
                        "GSD RGB Map",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.add_map_tab();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.map_mode = crate::viz_tabs::Map2DMode::SpectralRgb;
                            }
                            this.map_attr_cache_key = None;
                            cx.notify();
                        }),
                    )),
            );

        // Interactive GSD Spectral RGB Mixer card (carrier Hz, cycles, phase, mode, log scale)
        let gm = &self.gsd_mixer;
        let mode_chip = |id: &'static str, lbl: &'static str, active: bool, target: GsdMode| {
            div()
                .id(id)
                .flex_1()
                .py(px(4.))
                .rounded(px(5.))
                .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                .cursor_pointer()
                .text_size(px(10.5))
                .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                .flex()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.gsd_mixer.mode = target;
                        this.spectral_rgb_cache = None;
                        this.map_attr_cache_key = None;
                        cx.notify();
                    }),
                )
                .child(lbl)
        };
        let phase_chip = |id: &'static str, lbl: &'static str, deg: f32, cur: f32| {
            let active = (cur - deg).abs() < 1.0;
            div()
                .id(id)
                .flex_1()
                .py(px(3.5))
                .rounded(px(5.))
                .bg(if active { c(ACCENT_HORIZON) } else { c(BG_CONTROL) })
                .cursor_pointer()
                .text_size(px(10.))
                .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                .flex()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.gsd_mixer.phase_deg = deg;
                        this.spectral_rgb_cache = None;
                        this.map_attr_cache_key = None;
                        cx.notify();
                    }),
                )
                .child(lbl)
        };
        let cyc_chip = |id: &'static str, cyc: f32, cur: f32| {
            let active = (cur - cyc).abs() < 0.25;
            div()
                .id(id)
                .flex_1()
                .py(px(3.5))
                .rounded(px(5.))
                .bg(if active { c(ACCENT_ZSLICE) } else { c(BG_CONTROL) })
                .cursor_pointer()
                .text_size(px(10.))
                .text_color(if active { rgb(0x0b0e14) } else { c(TEXT_SECONDARY) })
                .flex()
                .justify_center()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.gsd_mixer.cycles = cyc;
                        this.spectral_rgb_cache = None;
                        this.map_attr_cache_key = None;
                        cx.notify();
                    }),
                )
                .child(format!("{cyc:.0}c"))
        };
        let freq_stepper = |ch: usize, lbl: &'static str, accent: u32, hz: f32| {
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(4.))
                .child(
                    div()
                        .text_size(px(10.5))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(c(accent))
                        .child(format!("{lbl}: {hz:.0} Hz")),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(3.))
                        .child(
                            div()
                                .id(("gsd-f-dn", ch))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.gsd_mixer.freqs_hz[ch] =
                                            (this.gsd_mixer.freqs_hz[ch] - 2.0).clamp(4.0, 120.0);
                                        this.spectral_rgb_cache = None;
                                        this.map_attr_cache_key = None;
                                        cx.notify();
                                    }),
                                )
                                .child("-2"),
                        )
                        .child(
                            div()
                                .id(("gsd-f-up", ch))
                                .px(px(6.))
                                .py(px(2.))
                                .rounded(px(4.))
                                .bg(c(BG_CONTROL))
                                .hover(|s| s.bg(c(BG_HOVER)))
                                .cursor_pointer()
                                .text_size(px(10.5))
                                .text_color(c(TEXT_PRIMARY))
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        this.gsd_mixer.freqs_hz[ch] =
                                            (this.gsd_mixer.freqs_hz[ch] + 2.0).clamp(4.0, 120.0);
                                        this.spectral_rgb_cache = None;
                                        this.map_attr_cache_key = None;
                                        cx.notify();
                                    }),
                                )
                                .child("+2"),
                        ),
                )
        };

        let spec_note = if let Some(sp) = &gm.last_spectrum {
            format!(
                "Dom {:.1} Hz · BW {:.1}-{:.1} Hz ({:.2} oct) · DC {:.1}%",
                sp.dominant_freq_hz,
                sp.bandwidth_low_hz,
                sp.bandwidth_high_hz,
                sp.octave_bandwidth,
                sp.dc_ratio * 100.0
            )
        } else {
            "Tip: run Auto Spectrum to calibrate non-harmonic RGB bands".to_string()
        };

        let gsd_card = card("GSD SPECTRAL RGB MIXER")
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(mode_chip(
                        "gsd-m-corr",
                        "Correlation (2× Res)",
                        gm.mode == GsdMode::Correlation,
                        GsdMode::Correlation,
                    ))
                    .child(mode_chip(
                        "gsd-m-conv",
                        "Convolution",
                        gm.mode == GsdMode::Convolution,
                        GsdMode::Convolution,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(phase_chip("gsd-p-0", "0°", 0.0, gm.phase_deg))
                    .child(phase_chip("gsd-p-90", "+90° Pk-Tr", 90.0, gm.phase_deg))
                    .child(phase_chip("gsd-p-m90", "-90° Tr-Pk", -90.0, gm.phase_deg)),
            )
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(cyc_chip("gsd-c-2", 2.0, gm.cycles))
                    .child(cyc_chip("gsd-c-3", 3.0, gm.cycles))
                    .child(cyc_chip("gsd-c-5", 5.0, gm.cycles))
                    .child(cyc_chip("gsd-c-8", 8.0, gm.cycles)),
            )
            .child(freq_stepper(0, "R (Low)", 0xf87171, gm.freqs_hz[0]))
            .child(freq_stepper(1, "G (Mid)", 0x4ade80, gm.freqs_hz[1]))
            .child(freq_stepper(2, "B (High)", 0x60a5fa, gm.freqs_hz[2]))
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "gsd-auto-spec",
                        Icon::Bolt,
                        ACCENT_ZSLICE,
                        "Auto Spectrum",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.auto_tune_gsd_from_spectrum();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "gsd-log-scale",
                        Icon::Sliders,
                        ACCENT_HORIZON,
                        if gm.log_scale { "Log: ON" } else { "Log: OFF" },
                        gm.log_scale,
                        cx.listener(|this, _, _, cx| {
                            this.gsd_mixer.log_scale = !this.gsd_mixer.log_scale;
                            this.map_attr_cache_key = None;
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child(spec_note),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "gsd-open-zrgb",
                        Icon::Map2D,
                        ACCENT_HORIZON,
                        "Open GSD RGB",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.add_map_tab();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.map_mode = crate::viz_tabs::Map2DMode::SpectralRgb;
                            }
                            this.map_attr_cache_key = None;
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "gsd-open-probe",
                        Icon::Horizon,
                        ACCENT_WELL,
                        "Stratal Probe RGB",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.add_map_tab();
                            if let Some(tab) = this.active_viz_window_mut() {
                                tab.map_mode = crate::viz_tabs::Map2DMode::HorizonProbeRgb;
                            }
                            this.map_attr_cache_key = None;
                            cx.notify();
                        }),
                    )),
            );

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(looks_card)
            .child(gsd_card)
            .child(attr_card)
            .child(derived_card)
            .child(cmap_card)
            .into_any_element()
    }

    fn render_tab_interpret(&self, cx: &mut Context<Self>) -> AnyElement {
        let hor = self.horizons.get(self.active_horizon);
        let hor_vis = hor.is_some_and(|h| h.visible);
        let hor_picks = hor.map(|h| h.pick_count()).unwrap_or(0);
        let hor_name = hor
            .map(|h| h.name.clone())
            .unwrap_or_else(|| "Horizon-1".into());
        let hor_depth_col = hor.is_some_and(|h| h.color_by_depth);

        let strict_frac = ((self.tracker_cfg.min_correlation - 0.30) / 0.68).clamp(0.0, 1.0);
        let picking_hor = self.interaction_mode == InteractionMode::PickHorizonSeed;

        let hor_card = card("3D HORIZON AUTO-TRACKER (MPE)")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                "sw-hor",
                                hor_vis,
                                ACCENT_HORIZON,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                        h.visible = !h.visible;
                                        this.dirty_interp = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .font_weight(gpui::FontWeight::MEDIUM)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(hor_name),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(ACCENT_HORIZON))
                            .child(format!("{hor_picks} pts")),
                    ),
            )
            .child(icon_action_button(
                "btn-pick-hor",
                Icon::Horizon,
                ACCENT_HORIZON,
                if picking_hor {
                    "Click any 3D/2D slice to drop seed"
                } else {
                    "Pick Horizon Seed on Slice"
                },
                picking_hor,
                cx.listener(|this, _, _, cx| {
                    this.interaction_mode =
                        if this.interaction_mode == InteractionMode::PickHorizonSeed {
                            InteractionMode::Navigate
                        } else {
                            InteractionMode::PickHorizonSeed
                        };
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(4.))
                    .children([TrackEvent::Peak, TrackEvent::Trough].into_iter().enumerate().map(|(ei, ev)| {
                        let active = self.tracker_cfg.event == ev;
                        div()
                            .id(("track-ev", ei))
                            .flex_1()
                            .py(px(4.))
                            .rounded(px(5.))
                            .bg(if active { c(ACCENT_BLUE) } else { c(BG_CONTROL) })
                            .cursor_pointer()
                            .flex()
                            .justify_center()
                            .text_size(px(11.))
                            .text_color(if active { rgb(0xffffff) } else { c(TEXT_SECONDARY) })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    this.tracker_cfg.event = ev;
                                    this.retrack_active_horizon();
                                    cx.notify();
                                }),
                            )
                            .child(ev.name())
                    })),
            )
            .child(labeled_slider(
                "Fault Stop Strictness",
                format!("{:.2}", self.tracker_cfg.min_correlation),
                "sl-corr",
                strict_frac,
                ACCENT_HORIZON,
                cx.listener(|this, t: &f32, _, cx| {
                    this.tracker_cfg.min_correlation = 0.30 + *t * 0.68;
                    this.retrack_active_horizon();
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Dip-Guided MPE (GST)"),
                    )
                    .child(toggle_switch(
                        "sw-dip-mpe",
                        self.dip_guided_tracking,
                        0xa78bfa,
                        cx.listener(|this, _, _, cx| {
                            this.dip_guided_tracking = !this.dip_guided_tracking;
                            this.retrack_active_horizon();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(c(TEXT_PRIMARY))
                            .child("Color by Elevation"),
                    )
                    .child(toggle_switch(
                        "sw-hor-elev",
                        hor_depth_col,
                        ACCENT_HORIZON,
                        cx.listener(|this, _, _, cx| {
                            if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                h.color_by_depth = !h.color_by_depth;
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-clear-hor",
                        Icon::Trash,
                        TEXT_SECONDARY,
                        "Clear",
                        false,
                        cx.listener(|this, _, _, cx| {
                            if let Some(h) = this.horizons.get_mut(this.active_horizon) {
                                h.clear();
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-hor",
                        Icon::Export,
                        ACCENT_HORIZON,
                        "Export ASCII",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_horizon_dialog();
                            cx.notify();
                        }),
                    )),
            );

        // Faults card
        let flt_vis = self.faults.first().is_some_and(|f| f.visible);
        let flt_pts = self.faults.first().map(|f| f.total_points()).unwrap_or(0);
        let fault_card = card("FAULT STICKS")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                "sw-flt",
                                flt_vis,
                                ACCENT_FAULT,
                                cx.listener(|this, _, _, cx| {
                                    if let Some(f) = this.faults.first_mut() {
                                        f.visible = !f.visible;
                                        this.dirty_interp = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child("Fault-1"),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(c(TEXT_MUTED))
                            .child(format!("{flt_pts} pts")),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "btn-new-stick",
                        Icon::Fault,
                        ACCENT_FAULT,
                        "Stick",
                        self.interaction_mode == InteractionMode::PickFaultStick,
                        cx.listener(|this, _, _, cx| {
                            if let Some(f) = this.faults.first_mut() {
                                f.start_new_stick();
                            }
                            this.interaction_mode = InteractionMode::PickFaultStick;
                            this.status_msg = "Click along a fault plane on any 3D/2D slice".into();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-flt",
                        Icon::Export,
                        ACCENT_FAULT,
                        "Export",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_fault_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-clr-flt",
                        Icon::Trash,
                        TEXT_SECONDARY,
                        "Clear",
                        false,
                        cx.listener(|this, _, _, cx| {
                            if let Some(f) = this.faults.first_mut() {
                                f.clear();
                                this.dirty_interp = true;
                                this.mark_frame_dirty();
                                cx.notify();
                            }
                        }),
                    )),
            );

        // Wells card
        let mut well_card = card("WELLS & WIRELINE LOGS");
        for (idx, w) in self.wells.iter().enumerate() {
            let vis = w.visible;
            let name = w.name.clone();
            well_card = well_card.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.))
                            .child(toggle_switch(
                                ("sw-well", idx),
                                vis,
                                ACCENT_WELL,
                                cx.listener(move |this, _, _, cx| {
                                    if let Some(wb) = this.wells.get_mut(idx) {
                                        wb.visible = !wb.visible;
                                        this.dirty_interp = true;
                                        this.mark_frame_dirty();
                                        cx.notify();
                                    }
                                }),
                            ))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(name),
                            ),
                    ),
            );
        }
        well_card = well_card.child(
            div()
                .flex()
                .gap(px(6.))
                .child(icon_action_button(
                    "btn-import-las",
                    Icon::FolderOpen,
                    ACCENT_WELL,
                    "Import LAS",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.import_las_well_dialog();
                        cx.notify();
                    }),
                ))
                .child(icon_action_button(
                    "btn-export-las",
                    Icon::Export,
                    ACCENT_WELL,
                    "Export LAS",
                    false,
                    cx.listener(|this, _, _, cx| {
                        this.export_active_well_las_dialog();
                        cx.notify();
                    }),
                )),
        );

        // Point Sets Card
        let ps_pts = self
            .point_sets
            .get(self.active_pointset)
            .map(|p| p.points.len())
            .unwrap_or(0);
        let point_card = card("POINT SETS & TARGET PICKS")
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-pick-pt",
                        Icon::TargetPin,
                        0x2dd4bf,
                        if self.interaction_mode == InteractionMode::PickPoint {
                            "Picking..."
                        } else {
                            "Pick Point"
                        },
                        self.interaction_mode == InteractionMode::PickPoint,
                        cx.listener(|this, _, _, cx| {
                            this.interaction_mode =
                                if this.interaction_mode == InteractionMode::PickPoint {
                                    InteractionMode::Navigate
                                } else {
                                    InteractionMode::PickPoint
                                };
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-exp-pts",
                        Icon::Export,
                        0x2dd4bf,
                        format!("Export ({ps_pts})"),
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.export_active_pointset_dialog();
                            cx.notify();
                        }),
                    )),
            );

        let qc_geobody_card = card("3D GEOBODIES & ORACLES QC")
            .child(
                div()
                    .flex()
                    .gap(px(5.))
                    .child(icon_action_button(
                        "interp-scan-gb",
                        Icon::Cloud3D,
                        ACCENT_HORIZON,
                        format!("Geobodies ({})", self.geobodies.len()),
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.extract_bright_spot_geobodies();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "interp-run-oracles",
                        Icon::Gauge,
                        0xffffff,
                        "Verify Oracles",
                        true,
                        cx.listener(|this, _, _, cx| {
                            this.run_all_geoscientific_oracles();
                            cx.notify();
                        }),
                    )),
            )
            .child(if let Some(hr) = &self.last_horizon_oracle {
                div()
                    .text_size(px(10.5))
                    .text_color(if hr.passed { c(0x34d399) } else { c(0xfbbf24) })
                    .child(format!(
                        "Horizon '{}': {} ({:.0}% · r={:.2} · cov {:.0}%)",
                        hr.horizon_name,
                        if hr.passed { "PASS" } else { "WARN" },
                        hr.quality_score * 100.0,
                        hr.mean_neighbor_corr,
                        hr.coverage_pct,
                    ))
            } else {
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Run Verify Oracles for horizon correlation, well-marker mistie, and well-tie QC.")
            })
            .child(if let Some(wt) = &self.last_well_tie_oracle {
                div()
                    .text_size(px(10.5))
                    .text_color(if wt.passed { c(0x34d399) } else { c(0xfbbf24) })
                    .child(format!(
                        "Well-Tie '{}': |r|={:.2} (lag {:+} samp)",
                        wt.well_name, wt.best_corr, wt.best_lag_samples
                    ))
            } else {
                div()
            });

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(hor_card)
            .child(qc_geobody_card)
            .child(fault_card)
            .child(point_card)
            .child(well_card)
            .into_any_element()
    }

    /// Dedicated Agent Co-Presence, Autonomous Discovery & Hypothesis Staging Review Tab.
    fn render_tab_agent(&self, cx: &mut Context<Self>) -> AnyElement {
        let listening = self
            .agent_bridge
            .as_ref()
            .is_some_and(|b| b.is_listening());
        let read_only = self.agent_read_only;
        let (st_lbl, st_col) = if !listening {
            ("OFFLINE", 0xf43f5e)
        } else if read_only {
            ("READ-ONLY", 0xf59e0b)
        } else {
            ("LIVE", 0x34d399)
        };

        let bridge_card = card("LIVE MCP CO-PRESENCE")
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(st_col)))
                            .child(
                                div()
                                    .text_size(px(11.))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(format!("{st_lbl} · {} ops", self.agent_ops_count)),
                            ),
                    )
                    .child(
                        div()
                            .id("ag-tab-ro")
                            .px(px(7.))
                            .py(px(2.5))
                            .rounded(px(4.))
                            .bg(if read_only { c(0xf59e0b) } else { c(BG_CONTROL) })
                            .hover(move |s| {
                                if read_only {
                                    s.bg(c(0xf59e0b))
                                } else {
                                    s.bg(c(BG_HOVER))
                                }
                            })
                            .cursor_pointer()
                            .text_size(px(9.5))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(if read_only {
                                rgb(0x0b0e14)
                            } else {
                                c(TEXT_SECONDARY)
                            })
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.agent_read_only = !this.agent_read_only;
                                    cx.notify();
                                }),
                            )
                            .child(if read_only { "Unlock" } else { "Read-Only" }),
                    ),
            )
            .child(
                div()
                    .text_size(px(9.5))
                    .text_color(c(TEXT_MUTED))
                    .child(format!("CLI: ./target/release/seistect-mcp")),
            );

        let mut hyp_card = card("DISCOVERY & HYPOTHESIS REVIEW").child(icon_action_button(
            "ag-run-discover",
            Icon::Bolt,
            0xffffff,
            "Run Autonomous Discovery Scan",
            true,
            cx.listener(|this, _, _, cx| {
                this.run_discovery_scan();
                cx.notify();
            }),
        ));

        if self.hypotheses.is_empty() {
            hyp_card = hyp_card.child(
                div()
                    .text_size(px(10.5))
                    .text_color(c(TEXT_MUTED))
                    .child("Run a scan or connect an MCP agent to stage Proposed geological findings for review."),
            );
        } else {
            for hyp in &self.hypotheses {
                let hid = hyp.id;
                let focus = hyp.focus_grid;
                let status_col = hyp.status.accent_hex();
                let status_lbl = hyp.status.badge();
                let first_ev = hyp
                    .evidence
                    .first()
                    .map(|e| e.summary.clone())
                    .unwrap_or_else(|| hyp.claim.clone());
                hyp_card = hyp_card.child(
                    div()
                        .id(("ag-hyp-row", hid))
                        .p(px(7.))
                        .rounded(px(6.))
                        .bg(c(0x0d121b))
                        .border_1()
                        .border_color(c(BORDER_SUBTLE))
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .cursor_pointer()
                        .flex()
                        .flex_col()
                        .gap(px(3.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.focus_grid_point(focus);
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .px(px(4.))
                                        .py(px(1.))
                                        .rounded(px(3.))
                                        .bg(c(status_col))
                                        .text_size(px(8.5))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(0x0b0e14))
                                        .child(status_lbl),
                                )
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_SECONDARY))
                                        .child(format!("{:.0}% conf", hyp.confidence * 100.0)),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(c(TEXT_PRIMARY))
                                .child(hyp.title.clone()),
                        )
                        .child(
                            div()
                                .text_size(px(9.5))
                                .text_color(c(TEXT_MUTED))
                                .child(first_ev),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(4.))
                                .pt(px(2.))
                                .child(
                                    div()
                                        .id(("ag-hyp-acc", hid))
                                        .px(px(6.))
                                        .py(px(1.5))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|s| s.bg(rgba(0x34d39944)))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(0x34d399))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.set_hypothesis_status(
                                                    hid,
                                                    seis_interp::FindingStatus::Accepted,
                                                );
                                                cx.notify();
                                            }),
                                        )
                                        .child("✓ Accept"),
                                )
                                .child(
                                    div()
                                        .id(("ag-hyp-rej", hid))
                                        .px(px(6.))
                                        .py(px(1.5))
                                        .rounded(px(4.))
                                        .bg(c(BG_CONTROL))
                                        .hover(|s| s.bg(rgba(0xf43f5e44)))
                                        .cursor_pointer()
                                        .text_size(px(9.5))
                                        .text_color(c(0xf43f5e))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.set_hypothesis_status(
                                                    hid,
                                                    seis_interp::FindingStatus::Rejected,
                                                );
                                                cx.notify();
                                            }),
                                        )
                                        .child("✕ Reject"),
                                ),
                        ),
                );
            }
        }

        let mut prov_card = card("LIVE PROVENANCE LOG");
        if self.agent_provenance.is_empty() {
            prov_card = prov_card.child(
                div()
                    .text_size(px(10.))
                    .text_color(c(TEXT_MUTED))
                    .child("Audit trail of live agent commands appears here."),
            );
        } else {
            for e in self.agent_provenance.iter().rev().take(8) {
                prov_card = prov_card.child(
                    div()
                        .text_size(px(9.5))
                        .text_color(c(TEXT_SECONDARY))
                        .child(format!("#{} {} · {} ({:.0}ms)", e.seq, e.command_name, e.summary, e.elapsed_ms)),
                );
            }
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(bridge_card)
            .child(hyp_card)
            .child(prov_card)
            .into_any_element()
    }

    fn render_tab_data(&self, cx: &mut Context<Self>) -> AnyElement {
        let s = self.volume.survey();
        let info_card = card("ACTIVE SURVEY").child(
            div()
                .text_size(px(11.5))
                .text_color(c(TEXT_SECONDARY))
                .child(format!(
                    "{}\nStorage: {}\nInline: {}..{} ({})  ·  XL: {}..{} ({})\nZ: {:.0}..{:.0} {} (dt={})",
                    s.name,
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
                )),
        );

        let io_card = card("PROJECT, STORAGE & EXPORTS")
            .child(icon_action_button(
                "data-export-hub",
                Icon::Export,
                0xffffff,
                "Open Export Center (PNG / SEG-Y / LAS / All)",
                true,
                cx.listener(|this, _, _, cx| {
                    this.export_modal_open = true;
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "data-open-proj",
                        Icon::FolderOpen,
                        ACCENT_WELL,
                        "Open Project",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_project_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "data-save-proj",
                        Icon::Save,
                        ACCENT_WELL,
                        "Save Project",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.save_project_dialog();
                            cx.notify();
                        }),
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "data-open-sgy",
                        Icon::Database,
                        ACCENT_ZSLICE,
                        "Open SEG-Y",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_segy_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "data-open-sbrk",
                        Icon::Cloud3D,
                        ACCENT_INLINE,
                        "Open .sbrk",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.open_bricked_dialog();
                            cx.notify();
                        }),
                    )),
            )
            .child(icon_action_button(
                "data-save-sbrk",
                Icon::Layers,
                ACCENT_CROSSLINE,
                "Convert -> Fast 64³ Bricked (.sbrk)",
                false,
                cx.listener(|this, _, _, cx| {
                    this.save_bricked_dialog();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-exp-sgy",
                Icon::Export,
                ACCENT_HORIZON,
                "Export Active Attribute SEG-Y...",
                false,
                cx.listener(|this, _, _, cx| {
                    this.export_active_attribute_segy_dialog();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-load-f3",
                Icon::Cube3D,
                ACCENT_WELL,
                "Load Netherlands F3 3D (Real + 4 Wells)",
                false,
                cx.listener(|this, _, _, cx| {
                    this.load_f3_real_dataset();
                    cx.notify();
                }),
            ))
            .child(icon_action_button(
                "data-reset-syn",
                Icon::Refresh,
                TEXT_SECONDARY,
                "Switch to Synthetic Basin 3D",
                false,
                cx.listener(|this, _, _, cx| {
                    this.reset_synthetic();
                    cx.notify();
                }),
            ));

        let compute_card = card("COMPUTE ENGINE (RUST / MOJO)")
            .child(
                div()
                    .text_size(px(11.5))
                    .text_color(c(TEXT_PRIMARY))
                    .child(format!("Active: {}", self.engine.backend_name())),
            )
            .child(icon_action_button(
                "btn-open-mojo-studio",
                Icon::Bolt,
                0xffffff,
                "Open Mojo Kernel Studio",
                true,
                cx.listener(|this, _, _, cx| {
                    this.ribbon_tab = RibbonTab::MojoKernels;
                    this.inspector_open = true;
                    cx.notify();
                }),
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(icon_action_button(
                        "btn-load-mojo",
                        Icon::FolderOpen,
                        ACCENT_HORIZON,
                        "Load Mojo .so...",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.load_mojo_backend_dialog();
                            cx.notify();
                        }),
                    ))
                    .child(icon_action_button(
                        "btn-rust-cpu",
                        Icon::Refresh,
                        TEXT_SECONDARY,
                        "Rust CPU",
                        false,
                        cx.listener(|this, _, _, cx| {
                            this.reset_rust_backend();
                            cx.notify();
                        }),
                    )),
            );

        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(info_card)
            .child(io_card)
            .child(compute_card)
            .into_any_element()
    }

    /// Collapsible bottom 2D inspector drawer (Trace & FFT, Random Line 2D, Well Logs, Survey Info).
    pub fn render_bottom_drawer(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.drawer_tab == DrawerTab::RandomLine {
            self.ensure_random_line_image(window, cx);
        }

        let dtab = |id: &'static str, tab: DrawerTab, label: &'static str| {
            let active = self.drawer_tab == tab;
            div()
                .id(id)
                .px(px(10.))
                .py(px(4.))
                .rounded(px(5.))
                .bg(if active { c(BG_ACTIVE_TINT) } else { rgba(0x00000000) })
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .text_size(px(11.5))
                .text_color(if active { c(TEXT_PRIMARY) } else { c(TEXT_SECONDARY) })
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.drawer_tab = tab;
                        cx.notify();
                    }),
                )
                .child(label)
        };

        let content: AnyElement = match self.drawer_tab {
            DrawerTab::TraceFft => {
                let s = self.volume.survey();
                let (trc, spec) = self.compute_active_trace_fft();
                let z_frac = self.z_idx as f32 / s.n_z().saturating_sub(1).max(1) as f32;
                div()
                    .flex()
                    .flex_1()
                    .h_full()
                    .gap(px(10.))
                    .child(vector_line_plot(
                        format!(
                            "Seismic Trace · IL {} / XL {}",
                            s.inline.value_at(self.il_idx),
                            s.crossline.value_at(self.xl_idx)
                        ),
                        trc,
                        ACCENT_ZSLICE,
                        Some(z_frac),
                        s.z_domain.axis_label(),
                    ))
                    .child(vector_line_plot(
                        "FFT Amplitude Spectrum",
                        spec,
                        ACCENT_CROSSLINE,
                        None,
                        "Frequency (Hz)",
                    ))
                    .into_any_element()
            }
            DrawerTab::RandomLine => {
                let img = self.random_image.clone();
                div()
                    .flex()
                    .flex_1()
                    .h_full()
                    .rounded(px(8.))
                    .overflow_hidden()
                    .border_1()
                    .border_color(c(BORDER_SUBTLE))
                    .child(
                        canvas(
                            |_, _, _| {},
                            move |bounds, _, window, _| {
                                if let Some(ri) = img.clone() {
                                    let _ = window.paint_image(
                                        bounds,
                                        Corners::all(px(6.)),
                                        ri,
                                        0,
                                        false,
                                    );
                                }
                            },
                        )
                        .size_full(),
                    )
                    .into_any_element()
            }
            DrawerTab::WellLogs => {
                if let Some(well) = self.wells.get(self.active_well) {
                    let colors = [ACCENT_CROSSLINE, ACCENT_ZSLICE, ACCENT_INLINE];
                    let mut row = div().flex().flex_1().h_full().gap(px(8.));
                    for (i, log) in well.logs.iter().take(3).enumerate() {
                        row = row.child(vector_line_plot(
                            format!("{} · {} ({})", well.name, log.name, log.unit),
                            log.values.clone(),
                            colors[i % colors.len()],
                            None,
                            self.volume.survey().z_domain.axis_label(),
                        ));
                    }
                    row.into_any_element()
                } else {
                    div()
                        .text_size(px(12.))
                        .text_color(c(TEXT_MUTED))
                        .child("No wells loaded.")
                        .into_any_element()
                }
            }
            DrawerTab::SurveyInfo => div()
                .flex_1()
                .h_full()
                .p(px(10.))
                .rounded(px(8.))
                .bg(c(0x0b0e14))
                .border_1()
                .border_color(c(BORDER_SUBTLE))
                .text_size(px(11.5))
                .text_color(c(TEXT_SECONDARY))
                .child(self.header_text.clone())
                .into_any_element(),
        };

        div()
            .w_full()
            .h(px(230.))
            .bg(c(BG_SIDEBAR))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .flex_col()
            .child(
                div()
                    .h(px(32.))
                    .px(px(10.))
                    .border_b_1()
                    .border_color(c(BORDER_SUBTLE))
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .gap(px(4.))
                            .child(dtab("dt-trace", DrawerTab::TraceFft, "Trace & FFT"))
                            .child(dtab("dt-rand", DrawerTab::RandomLine, "Random Line 2D"))
                            .child(dtab("dt-wells", DrawerTab::WellLogs, "Well Logs"))
                            .child(dtab("dt-info", DrawerTab::SurveyInfo, "Survey / Header")),
                    )
                    .child(
                        div()
                            .id("close-drawer")
                            .px(px(8.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .hover(|s| s.bg(c(BG_HOVER)))
                            .cursor_pointer()
                            .text_size(px(11.))
                            .text_color(c(TEXT_MUTED))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.drawer_open = false;
                                    this.mark_frame_dirty();
                                    cx.notify();
                                }),
                            )
                            .child("✕ Close"),
                    ),
            )
            .child(div().flex_1().p(px(10.)).flex().child(content))
            .into_any_element()
    }

    pub fn render_status_bar(&self) -> AnyElement {
        let gpu_tag = if self.last_render_px.0 > 0 {
            format!(
                "GPU {:.1}ms · {}% ({}×{}){}",
                self.last_render_ms,
                self.last_scale_pct,
                self.last_render_px.0,
                self.last_render_px.1,
                if self.last_was_preview { " fast" } else { "" }
            )
        } else {
            "GPU ready".into()
        };

        div()
            .w_full()
            .h(px(24.))
            .px(px(12.))
            .bg(c(BG_HEADER))
            .border_t_1()
            .border_color(c(BORDER_SUBTLE))
            .flex()
            .items_center()
            .justify_between()
            .text_size(px(11.))
            .text_color(c(TEXT_MUTED))
            .child(self.status_msg.clone())
            .child(format!(
                "MCP {} ({} ops)  ·  {gpu_tag}  ·  {}  ·  {}",
                if self.agent_bridge.as_ref().is_some_and(|b| b.is_listening()) {
                    if self.agent_read_only { "RO" } else { "Live" }
                } else {
                    "Off"
                },
                self.agent_ops_count,
                self.storage_label,
                self.engine.backend_name()
            ))
            .into_any_element()
    }
}

fn labeled_slider(
    label: &'static str,
    value_text: String,
    id: &'static str,
    frac: f32,
    accent: u32,
    on_change: impl Fn(&f32, &mut Window, &mut gpui::App) + 'static,
) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .flex()
                .justify_between()
                .text_size(px(11.5))
                .child(div().text_color(c(TEXT_SECONDARY)).child(label))
                .child(div().text_color(c(TEXT_PRIMARY)).child(value_text)),
        )
        .child(sleek_slider(id, frac, accent, on_change))
        .into_any_element()
}
