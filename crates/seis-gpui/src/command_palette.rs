use gpui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px, rgba,
};
use seis_core::SliceAxis;
use seis_render::VolumeOpacityMode;

use crate::icons::{Icon, icon};
use crate::state::{PendingConfirm, SeisWorkstation};
use crate::theme::{
    ACCENT_BLUE, ACCENT_FAULT, ACCENT_HORIZON, ACCENT_INLINE, ACCENT_WELL, ACCENT_ZSLICE,
    BG_ACTIVE_TINT, BG_CARD, BG_CONTROL, BG_HEADER, BG_HOVER, BORDER_STRONG, BORDER_SUBTLE,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, c,
};

#[derive(Clone)]
struct PaletteCommand {
    id: &'static str,
    category: &'static str,
    title: &'static str,
    subtitle: &'static str,
    accent: u32,
    action: PaletteAction,
}

#[derive(Clone)]
enum PaletteAction {
    AgentPrompt(&'static str),
    StreamAttribute(&'static str),
    SpectralRgbAuto,
    QuickLook(usize),
    AddSlice(SliceAxis),
    OpenTab(&'static str),
    Toggle2Up,
    ToggleCloud,
    CycleVolumeOpacityMode,
    ToggleVolumeSolidMode,
    ToggleVolumeTricubic,
    ToggleLabels,
    ToggleContours,
    ToggleSliceIntersections,
    ToggleWellRibbons,
    ToggleGpuCompute,
    ClearSpotlight,
    InterpretFullSurvey,
    MakeHorizonSurface,
    DipHorizonSurface,
    CycleHorizonColorMode,
    FindClosures,
    ExportReport,
    Undo,
    Redo,
    RunOracles,
    NewProject,
    OpenProject,
    SaveProject,
    ImportSegy,
    ImportLas,
    ExportCenter,
    LoadF3,
    LoadSynthetic,
    ToggleInspector,
    ToggleDrawer,
}

fn all_palette_commands() -> Vec<PaletteCommand> {
    vec![
        // 1. Agent-First Seismic Structure Interpretation
        PaletteCommand {
            id: "cmd-auto-full-survey",
            category: "AI INTERPRETATION",
            title: "Run Autonomous Full-Survey Pipeline (Faults, Salt, Gas, Closures)",
            subtitle: "Runs Spectrum QC -> GST Dip/Coherence -> 3D Faults -> Salt -> Gas DHIs -> Closures -> Synthesis",
            accent: 0x34d399,
            action: PaletteAction::InterpretFullSurvey,
        },
        PaletteCommand {
            id: "cmd-make-surface",
            category: "SURFACE & HORIZONS",
            title: "Make Surface (Petrel Biharmonic Hole-Free Gridding)",
            subtitle: "Despikes cycle skips & closes holes via fault-aware Minimum Curvature (∇⁴z = 0)",
            accent: 0x34d399,
            action: PaletteAction::MakeHorizonSurface,
        },
        PaletteCommand {
            id: "cmd-dip-surface",
            category: "SURFACE & HORIZONS",
            title: "Solve Global Dip-Guided Surface (100% Hole-Free)",
            subtitle: "Integrates GST structural dip from horizon seeds across the full 3D cube",
            accent: 0x38bdf8,
            action: PaletteAction::DipHorizonSurface,
        },
        PaletteCommand {
            id: "cmd-horizon-color-mode",
            category: "SURFACE & HORIZONS",
            title: "Cycle Horizon Surface Color Mode (Depth / Amplitude / Dip / Azimuth)",
            subtitle: "Drape live seismic amplitude, structural dip, or azimuth relief onto the 3D horizon",
            accent: ACCENT_HORIZON,
            action: PaletteAction::CycleHorizonColorMode,
        },
        PaletteCommand {
            id: "cmd-find-closures",
            category: "AI INTERPRETATION",
            title: "Find Structural Closures & Spill Points on Horizons",
            subtitle: "Maps 4-way & fault-bounded traps, spill contours, vertical relief & trap GRV",
            accent: 0xfb923c,
            action: PaletteAction::FindClosures,
        },
        PaletteCommand {
            id: "cmd-export-report",
            category: "PROJECT & EXPORT",
            title: "Export Geological Interpretation Report (HTML + Markdown + PNGs)",
            subtitle: "Auto-captures 3D overview, 2D section & per-structure spotlights into a standalone report",
            accent: ACCENT_HORIZON,
            action: PaletteAction::ExportReport,
        },
        PaletteCommand {
            id: "cmd-ai-full-struct",
            category: "AI INTERPRETATION",
            title: "Interpret All Structures on Canvas (Faults, Salt, Gas, Horizons)",
            subtitle: "Agent computes dip/coherence/chaos/sweetness, maps structures, spotlights them & writes synthesis",
            accent: ACCENT_BLUE,
            action: PaletteAction::AgentPrompt(
                "Interpret the key geological structures purely from this seismic volume (horizons, faults, salt diapirs/canopies, gas shows/bright spots, channels, or closures). Compute needed structural & fluid attributes (e.g. gst_dip_set and sweetness), extract 3D bodies with seistect_seismic_structure_scan, register & link every finding with seistect_manage_structures (including seismic evidence & workspace synthesis), and call seistect_highlight_structures so I can inspect them on one canvas.",
            ),
        },
        PaletteCommand {
            id: "cmd-ai-salt",
            category: "AI INTERPRETATION",
            title: "Scan & Highlight Salt Diapirs / Chaotic Bodies",
            subtitle: "Agent uses Coherence / Chaos low-continuity 3D scan & spotlights salt on canvas",
            accent: 0xd946ef,
            action: PaletteAction::AgentPrompt(
                "Identify and delineate any salt diapirs, salt flanks, or chaotic low-coherence bodies in this seismic cube. Compute gst_dip_set if Coherence/Chaos is missing, run seistect_seismic_structure_scan with structure_kind='Salt Diapir' and mode='low_value' on Coherence, verify visually, register via seistect_manage_structures, and highlight them with seistect_highlight_structures.",
            ),
        },
        PaletteCommand {
            id: "cmd-ai-gas",
            category: "AI INTERPRETATION",
            title: "Scan & Highlight Gas Shows / Bright Spots / Chimneys",
            subtitle: "Agent checks amplitude polarity, Sweetness & Envelope anomalies and spotlights DHIs",
            accent: 0xfbbf24,
            action: PaletteAction::AgentPrompt(
                "Identify and evaluate potential gas shows, bright spots, flat spots, or gas chimneys purely from seismic. Compute Sweetness if needed, run seistect_seismic_structure_scan with structure_kind='Gas Show', inspect trace amplitudes/polarity with seistect_query_seismic, register findings via seistect_manage_structures, and spotlight them on the live canvas.",
            ),
        },
        PaletteCommand {
            id: "cmd-ai-faults",
            category: "AI INTERPRETATION",
            title: "Interpret & Highlight Fault Network",
            subtitle: "Agent maps discontinuities using Dip-Guided Variance / Coherence & fault sticks",
            accent: ACCENT_FAULT,
            action: PaletteAction::AgentPrompt(
                "Analyze the fault network in this survey using Coherence / Dip-Guided Variance, pick key fault sticks via seistect_add_fault_stick, link them as Fault structures via seistect_manage_structures, and highlight all Fault structures on the live canvas.",
            ),
        },
        PaletteCommand {
            id: "cmd-ai-synthesis",
            category: "AI INTERPRETATION",
            title: "Reach Geological Conclusion & Update Synthesis",
            subtitle: "Synthesize all interpreted structures, trap mechanisms & uncertainties into the Synthesis card",
            accent: ACCENT_HORIZON,
            action: PaletteAction::AgentPrompt(
                "Review all current interpreted horizons, faults, polygons, geobodies, and structures in the workspace. Reach a concise seismic geological conclusion linking structural style, trap/seal relationships, fluid/DHI evidence, and key uncertainties, update the synthesis via seistect_manage_structures(action='set_synthesis'), and spotlight the most important structures.",
            ),
        },
        // 2. Streaming 3D Attributes (.sbrk off-thread)
        PaletteCommand {
            id: "cmd-attr-gst",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute GST Dip, Coherence & Chaos (5 cubes)",
            subtitle: "Streams DipIL, DipXL, DipMag, Coherence & Chaos to .sbrk off-thread",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::StreamAttribute("gst_dip_set"),
        },
        PaletteCommand {
            id: "cmd-attr-sweet",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Sweetness (Gas & Sand Channels)",
            subtitle: "Envelope / sqrt(|InstFreq|) streamed to .sbrk",
            accent: 0xfbbf24,
            action: PaletteAction::StreamAttribute("sweetness"),
        },
        PaletteCommand {
            id: "cmd-attr-env",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Envelope (Hilbert Energy)",
            subtitle: "Phase-independent bright-spot energy streamed to .sbrk",
            accent: ACCENT_HORIZON,
            action: PaletteAction::StreamAttribute("envelope"),
        },
        PaletteCommand {
            id: "cmd-attr-dipvar",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Dip-Guided Variance (Faults & Edges)",
            subtitle: "Structure-oriented discontinuity volume streamed to .sbrk",
            accent: ACCENT_FAULT,
            action: PaletteAction::StreamAttribute("dip_guided_variance"),
        },
        PaletteCommand {
            id: "cmd-attr-chaos",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Chaos (Salt Diapirs & Gas Chimneys)",
            subtitle: "3D structure-tensor disorder cube streamed to .sbrk",
            accent: 0xd946ef,
            action: PaletteAction::StreamAttribute("chaos"),
        },
        PaletteCommand {
            id: "cmd-attr-sim",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Similarity / Coherence",
            subtitle: "Multi-trace continuity cube streamed to .sbrk",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::StreamAttribute("similarity"),
        },
        PaletteCommand {
            id: "cmd-attr-sobel",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Sobel 3D Edge",
            subtitle: "Fast 3D gradient discontinuity detector streamed to .sbrk",
            accent: ACCENT_FAULT,
            action: PaletteAction::StreamAttribute("sobel"),
        },
        PaletteCommand {
            id: "cmd-attr-curvpos",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Most-Positive Curvature (Anticlines / Domes)",
            subtitle: "Multispectral 3D k+ curvature streamed to .sbrk",
            accent: ACCENT_INLINE,
            action: PaletteAction::StreamAttribute("curv_pos"),
        },
        PaletteCommand {
            id: "cmd-attr-dsm",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Compute Dip-Steered Median Filter (Denoise)",
            subtitle: "Edge-preserving structural conditioning streamed to .sbrk",
            accent: ACCENT_WELL,
            action: PaletteAction::StreamAttribute("dip_steered_median"),
        },
        PaletteCommand {
            id: "cmd-attr-rgb",
            category: "3D ATTRIBUTES (.sbrk)",
            title: "Auto-Spectrum GSD Spectral RGB Blend (2D Map)",
            subtitle: "Auto-measures usable bandwidth and computes balanced R/G/B GSD frequencies",
            accent: ACCENT_BLUE,
            action: PaletteAction::SpectralRgbAuto,
        },
        // 3. Canvas, Slices & Views
        PaletteCommand {
            id: "cmd-slice-il",
            category: "CANVAS & VIEWS",
            title: "Add Georeferenced Inline Slice",
            subtitle: "Adds a draggable 3D inline slice to the scene",
            accent: ACCENT_INLINE,
            action: PaletteAction::AddSlice(SliceAxis::Inline),
        },
        PaletteCommand {
            id: "cmd-slice-xl",
            category: "CANVAS & VIEWS",
            title: "Add Georeferenced Crossline Slice",
            subtitle: "Adds a draggable 3D crossline slice to the scene",
            accent: ACCENT_HORIZON,
            action: PaletteAction::AddSlice(SliceAxis::Crossline),
        },
        PaletteCommand {
            id: "cmd-slice-z",
            category: "CANVAS & VIEWS",
            title: "Add Georeferenced Z-Slice",
            subtitle: "Adds a draggable horizontal time/depth slice to the scene",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::AddSlice(SliceAxis::ZSlice),
        },
        PaletteCommand {
            id: "cmd-view-2up",
            category: "CANVAS & VIEWS",
            title: "Toggle 2-Up Split View (Ctrl+\\)",
            subtitle: "Show 3D + 2D Section or Map side by side",
            accent: ACCENT_BLUE,
            action: PaletteAction::Toggle2Up,
        },
        PaletteCommand {
            id: "cmd-view-3d",
            category: "CANVAS & VIEWS",
            title: "Open New 3D Scene Tab",
            subtitle: "Add an independent 3D interpretation window",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::OpenTab("3d"),
        },
        PaletteCommand {
            id: "cmd-view-2d",
            category: "CANVAS & VIEWS",
            title: "Open 2D Inline Section Tab",
            subtitle: "Crisp 2D manual picking & structure highlight section",
            accent: ACCENT_INLINE,
            action: PaletteAction::OpenTab("2d"),
        },
        PaletteCommand {
            id: "cmd-view-map",
            category: "CANVAS & VIEWS",
            title: "Open 2D Horizon / Attribute Map Tab",
            subtitle: "Plan-view Z-slice, horizon attribute, isopach & spectral RGB",
            accent: ACCENT_HORIZON,
            action: PaletteAction::OpenTab("map"),
        },
        PaletteCommand {
            id: "cmd-view-wheeler",
            category: "CANVAS & VIEWS",
            title: "Open Wheeler / Chronostratigraphic View",
            subtitle: "Inspect stratal terminations & hiatuses",
            accent: ACCENT_WELL,
            action: PaletteAction::OpenTab("wheeler"),
        },
        PaletteCommand {
            id: "cmd-view-logs",
            category: "CANVAS & VIEWS",
            title: "Open Well Logs / Crossplot Tab",
            subtitle: "Petrophysical logs & rock-physics crossplot",
            accent: ACCENT_WELL,
            action: PaletteAction::OpenTab("logs"),
        },
        PaletteCommand {
            id: "cmd-toggle-cloud",
            category: "CANVAS & VIEWS",
            title: "Toggle 3D Volume Cloud Raymarcher (Key 4)",
            subtitle: "HDR pre-integrated 3D seismic volume renderer",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::ToggleCloud,
        },
        PaletteCommand {
            id: "cmd-cycle-vol-opacity",
            category: "CANVAS & VIEWS",
            title: "Cycle 3D Volume Opacity Mode (V-Curve / Peaks / Troughs / Sculpt / Solid)",
            subtitle: "Switch Petrel volumetric transfer function for bright spots, polarity & anomalies",
            accent: ACCENT_HORIZON,
            action: PaletteAction::CycleVolumeOpacityMode,
        },
        PaletteCommand {
            id: "cmd-toggle-vol-solid",
            category: "CANVAS & VIEWS",
            title: "Toggle 3D Volume Solid Chair-Cut Subvolume",
            subtitle: "Opaque lit seismic faces across cropped IL/XL/Z subvolume walls",
            accent: ACCENT_INLINE,
            action: PaletteAction::ToggleVolumeSolidMode,
        },
        PaletteCommand {
            id: "cmd-toggle-vol-tricubic",
            category: "CANVAS & VIEWS",
            title: "Toggle 3D Volume 8-Fetch Tricubic B-Spline Filtering",
            subtitle: "Zero-ringing C² cubic B-spline reconstruction vs fast trilinear",
            accent: ACCENT_BLUE,
            action: PaletteAction::ToggleVolumeTricubic,
        },
        PaletteCommand {
            id: "cmd-toggle-labels",
            category: "CANVAS & VIEWS",
            title: "Toggle On-Canvas Structure Labels",
            subtitle: "Show or hide projected callout badges for geological structures",
            accent: ACCENT_HORIZON,
            action: PaletteAction::ToggleLabels,
        },
        PaletteCommand {
            id: "cmd-toggle-contours",
            category: "CANVAS & VIEWS",
            title: "Toggle Topographic Horizon Contours",
            subtitle: "Anti-aliased elevation contour lines on smooth 3D horizons & domes",
            accent: ACCENT_HORIZON,
            action: PaletteAction::ToggleContours,
        },
        PaletteCommand {
            id: "cmd-toggle-intersections",
            category: "CANVAS & VIEWS",
            title: "Toggle 3D Slice Intersection Curves",
            subtitle: "Glowing curves where horizons & smooth geobodies cut active seismic slices",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::ToggleSliceIntersections,
        },
        PaletteCommand {
            id: "cmd-toggle-well-ribbons",
            category: "CANVAS & VIEWS",
            title: "Toggle 3D Well Log Ribbons",
            subtitle: "Colored Gamma Ray / log ribbons projected along 3D wellbores",
            accent: ACCENT_WELL,
            action: PaletteAction::ToggleWellRibbons,
        },
        PaletteCommand {
            id: "cmd-clear-hl",
            category: "CANVAS & VIEWS",
            title: "Clear Structure Spotlight (Show All)",
            subtitle: "Restore all geological structures to normal brightness",
            accent: ACCENT_BLUE,
            action: PaletteAction::ClearSpotlight,
        },
        // 4. Quick Looks & QC
        PaletteCommand {
            id: "cmd-look-raw",
            category: "DISPLAY & QC",
            title: "Quick Look: Raw Seismic (RWB)",
            subtitle: "Classic zero-phase Red-White-Blue seismic display",
            accent: ACCENT_INLINE,
            action: PaletteAction::QuickLook(0),
        },
        PaletteCommand {
            id: "cmd-look-coh",
            category: "DISPLAY & QC",
            title: "Quick Look: Faults & Channels (Gray + Coherence Overlay)",
            subtitle: "Co-renders real-time Similarity/Coherence over grayscale seismic",
            accent: ACCENT_FAULT,
            action: PaletteAction::QuickLook(1),
        },
        PaletteCommand {
            id: "cmd-look-env",
            category: "DISPLAY & QC",
            title: "Quick Look: Bright Spots (Envelope)",
            subtitle: "Real-time Hilbert amplitude envelope for gas/sand DHIs",
            accent: 0xfbbf24,
            action: PaletteAction::QuickLook(2),
        },
        PaletteCommand {
            id: "cmd-toggle-gpu-compute",
            category: "DISPLAY & QC",
            title: "Toggle GPU Compute Backend (wgpu WGSL / Rust CPU)",
            subtitle: "Hardware-accelerate RMS, Envelope, 3D Similarity & GSD attributes via wgpu compute shaders",
            accent: 0x38bdf8,
            action: PaletteAction::ToggleGpuCompute,
        },
        PaletteCommand {
            id: "cmd-qc-oracles",
            category: "DISPLAY & QC",
            title: "Run Geoscientific Verification Oracles",
            subtitle: "Verify Horizon Integrity, Well-Tie correlation & RGT monotonicity",
            accent: ACCENT_HORIZON,
            action: PaletteAction::RunOracles,
        },
        PaletteCommand {
            id: "cmd-undo",
            category: "DISPLAY & QC",
            title: "Undo Last Manual or Agent Edit (Ctrl+Z)",
            subtitle: "Reverts the previous interpretation / structure transaction",
            accent: ACCENT_BLUE,
            action: PaletteAction::Undo,
        },
        PaletteCommand {
            id: "cmd-redo",
            category: "DISPLAY & QC",
            title: "Redo Undone Edit (Ctrl+Shift+Z)",
            subtitle: "Re-applies the last undone transaction",
            accent: ACCENT_BLUE,
            action: PaletteAction::Redo,
        },
        // 5. Project & Data
        PaletteCommand {
            id: "cmd-proj-save",
            category: "PROJECT & DATA",
            title: "Save Project (Ctrl+S)",
            subtitle: "Persist .sbrk volumes, horizons, structures, synthesis & chat history",
            accent: ACCENT_HORIZON,
            action: PaletteAction::SaveProject,
        },
        PaletteCommand {
            id: "cmd-proj-open",
            category: "PROJECT & DATA",
            title: "Open .seistect Project (Ctrl+O)",
            subtitle: "Open an existing SeisTect project folder",
            accent: ACCENT_BLUE,
            action: PaletteAction::OpenProject,
        },
        PaletteCommand {
            id: "cmd-proj-new",
            category: "PROJECT & DATA",
            title: "New Project Folder (Ctrl+N)",
            subtitle: "Create a fresh .seistect working directory",
            accent: ACCENT_BLUE,
            action: PaletteAction::NewProject,
        },
        PaletteCommand {
            id: "cmd-imp-segy",
            category: "PROJECT & DATA",
            title: "Import 3D SEG-Y Volume (Auto .sbrk)",
            subtitle: "Streams SEG-Y straight into zero-copy mmap .sbrk bricks",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::ImportSegy,
        },
        PaletteCommand {
            id: "cmd-imp-las",
            category: "PROJECT & DATA",
            title: "Import Well LAS 2.0",
            subtitle: "Load optional wireline well logs & formation tops",
            accent: ACCENT_WELL,
            action: PaletteAction::ImportLas,
        },
        PaletteCommand {
            id: "cmd-export",
            category: "PROJECT & DATA",
            title: "Open Export Center",
            subtitle: "Export SEG-Y, horizons, faults, polygons (GeoJSON/ASCII) & PNGs",
            accent: ACCENT_HORIZON,
            action: PaletteAction::ExportCenter,
        },
        PaletteCommand {
            id: "cmd-load-f3",
            category: "PROJECT & DATA",
            title: "Load Real Netherlands F3 3D Dataset",
            subtitle: "Real North Sea 3D survey with Zechstein salt diapir, gas sands & 4 wells",
            accent: ACCENT_ZSLICE,
            action: PaletteAction::LoadF3,
        },
        PaletteCommand {
            id: "cmd-load-synth",
            category: "PROJECT & DATA",
            title: "Load Synthetic Basin 3D Dataset",
            subtitle: "Fast built-in synthetic anticline, fault, channel & bright-spot volume",
            accent: ACCENT_INLINE,
            action: PaletteAction::LoadSynthetic,
        },
        PaletteCommand {
            id: "cmd-toggle-props",
            category: "PROJECT & DATA",
            title: "Toggle Object Properties Inspector (Ctrl+I)",
            subtitle: "Inspect or edit properties for the currently selected object",
            accent: ACCENT_BLUE,
            action: PaletteAction::ToggleInspector,
        },
        PaletteCommand {
            id: "cmd-toggle-drawer",
            category: "PROJECT & DATA",
            title: "Toggle Bottom Trace & FFT Drawer (Ctrl+J)",
            subtitle: "Inspect active seismic trace, amplitude spectrum & random line",
            accent: ACCENT_BLUE,
            action: PaletteAction::ToggleDrawer,
        },
    ]
}

fn filtered_palette_commands(query: &str) -> Vec<PaletteCommand> {
    let q = query.trim().to_ascii_lowercase();
    let all = all_palette_commands();
    if q.is_empty() {
        return all;
    }
    let tokens: Vec<&str> = q.split_whitespace().collect();
    all.into_iter()
        .filter(|cmd| {
            let blob = format!(
                "{} {} {}",
                cmd.category.to_ascii_lowercase(),
                cmd.title.to_ascii_lowercase(),
                cmd.subtitle.to_ascii_lowercase()
            );
            tokens.iter().all(|t| blob.contains(t))
        })
        .collect()
}

impl SeisWorkstation {
    pub fn toggle_command_palette(&mut self) {
        self.cmd_palette_open = !self.cmd_palette_open;
        if self.cmd_palette_open {
            self.cmd_palette_query.clear();
            self.cmd_palette_selected = 0;
            self.project_menu_open = false;
            self.display_menu_open = false;
            self.palette_menu_open = false;
            self.new_window_menu_open = false;
        }
    }

    fn execute_palette_action(
        &mut self,
        action: PaletteAction,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.cmd_palette_open = false;
        self.cmd_palette_query.clear();
        self.cmd_palette_selected = 0;

        match action {
            PaletteAction::AgentPrompt(prompt) => {
                self.agent_chat.open = true;
                self.submit_agent_chat_prompt(prompt.to_string(), window, cx);
            }
            PaletteAction::StreamAttribute(op_key) => {
                self.run_streaming_attribute_op(op_key, true, window, cx);
            }
            PaletteAction::SpectralRgbAuto => {
                self.open_rgb_blend_dialog_async(None, window, cx);
            }
            PaletteAction::QuickLook(idx) => {
                self.apply_quick_look(idx);
            }
            PaletteAction::AddSlice(ax) => {
                self.open_add_slice_dialog(ax, None);
            }
            PaletteAction::OpenTab(kind) => match kind {
                "3d" => self.add_3d_tab(),
                "2d" => self.add_2d_tab(SliceAxis::Inline),
                "map" => self.add_map_tab(),
                "wheeler" => self.add_wheeler_tab(),
                "logs" => self.add_log_tab(),
                _ => self.add_crossplot_tab(),
            },
            PaletteAction::Toggle2Up => {
                if self.viz_tabs.len() >= 2 {
                    self.tile_split_mode = !self.tile_split_mode;
                    if self.tile_split_mode {
                        let (l, r) = self.resolved_split_slots();
                        self.split_left_tab = Some(l);
                        self.split_right_tab = Some(r);
                    }
                    self.mark_frame_dirty();
                }
            }
            PaletteAction::ToggleCloud => {
                self.vol_render.enabled = !self.vol_render.enabled;
                self.sync_runtime_into_active_tab();
                self.mark_frame_dirty();
            }
            PaletteAction::CycleVolumeOpacityMode => {
                self.cycle_volume_opacity_mode();
            }
            PaletteAction::ToggleVolumeSolidMode => {
                let target = if self.vol_render.opacity_mode == VolumeOpacityMode::SolidSubvolume
                {
                    VolumeOpacityMode::BrightSpotsVCurve
                } else {
                    VolumeOpacityMode::SolidSubvolume
                };
                self.set_volume_opacity_mode(target);
            }
            PaletteAction::ToggleVolumeTricubic => {
                self.toggle_volume_tricubic();
            }
            PaletteAction::ToggleLabels => {
                self.highlight.show_labels = !self.highlight.show_labels;
                self.mark_frame_dirty();
            }
            PaletteAction::ToggleContours => {
                self.show_horizon_contours = !self.show_horizon_contours;
                self.mark_frame_dirty();
            }
            PaletteAction::ToggleSliceIntersections => {
                self.show_slice_intersections = !self.show_slice_intersections;
                self.dirty_interp = true;
                self.mark_frame_dirty();
            }
            PaletteAction::ToggleWellRibbons => {
                self.show_well_log_ribbons = !self.show_well_log_ribbons;
                self.dirty_interp = true;
                self.mark_frame_dirty();
            }
            PaletteAction::ToggleGpuCompute => {
                self.toggle_gpu_compute_backend();
            }
            PaletteAction::ClearSpotlight => {
                self.spotlight_category(None);
            }
            PaletteAction::InterpretFullSurvey => {
                self.run_full_survey_interpretation_async(window, cx);
            }
            PaletteAction::MakeHorizonSurface => {
                self.make_active_horizon_surface();
            }
            PaletteAction::DipHorizonSurface => {
                self.solve_active_horizon_dip_surface();
            }
            PaletteAction::CycleHorizonColorMode => {
                self.cycle_horizon_color_mode(self.active_horizon);
            }
            PaletteAction::FindClosures => {
                self.run_horizon_closures_now();
            }
            PaletteAction::ExportReport => {
                self.export_geological_report_dialog();
            }
            PaletteAction::Undo => {
                if !self.undo_workspace_action() {
                    self.undo_last_pick();
                }
            }
            PaletteAction::Redo => {
                if !self.redo_workspace_action() {
                    self.redo_last_pick();
                }
            }
            PaletteAction::RunOracles => {
                self.run_all_geoscientific_oracles();
            }
            PaletteAction::NewProject => {
                self.new_project_dialog();
            }
            PaletteAction::OpenProject => {
                self.request_confirm_or_run(PendingConfirm::OpenProject);
            }
            PaletteAction::SaveProject => {
                self.save_project_dialog();
            }
            PaletteAction::ImportSegy => {
                self.request_confirm_or_run(PendingConfirm::OpenSegy);
            }
            PaletteAction::ImportLas => {
                self.import_las_well_dialog();
            }
            PaletteAction::ExportCenter => {
                self.export_modal_open = true;
            }
            PaletteAction::LoadF3 => {
                self.request_confirm_or_run(PendingConfirm::LoadF3);
            }
            PaletteAction::LoadSynthetic => {
                self.request_confirm_or_run(PendingConfirm::LoadSynthetic);
            }
            PaletteAction::ToggleInspector => {
                self.inspector_open = !self.inspector_open;
                self.mark_frame_dirty();
            }
            PaletteAction::ToggleDrawer => {
                self.drawer_open = !self.drawer_open;
                self.mark_frame_dirty();
            }
        }
    }

    pub fn handle_command_palette_key(
        &mut self,
        ev: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.cmd_palette_open {
            return false;
        }
        let key = ev.keystroke.key.as_str();
        let mods = &ev.keystroke.modifiers;
        let matches = filtered_palette_commands(&self.cmd_palette_query);
        match key {
            "escape" => {
                self.cmd_palette_open = false;
                window.focus(&self.focus_handle);
                true
            }
            "down" => {
                if !matches.is_empty() {
                    self.cmd_palette_selected = (self.cmd_palette_selected + 1) % matches.len();
                }
                true
            }
            "up" => {
                if !matches.is_empty() {
                    self.cmd_palette_selected =
                        (self.cmd_palette_selected + matches.len() - 1) % matches.len();
                }
                true
            }
            "enter" | "return" => {
                if let Some(cmd) = matches
                    .get(self.cmd_palette_selected.min(matches.len().saturating_sub(1)))
                    .cloned()
                {
                    self.execute_palette_action(cmd.action, window, cx);
                } else {
                    self.cmd_palette_open = false;
                }
                true
            }
            "backspace" => {
                self.cmd_palette_query.pop();
                self.cmd_palette_selected = 0;
                true
            }
            _ => {
                if !mods.control && !mods.platform && !mods.alt {
                    if let Some(ch) = ev.keystroke.key_char.as_deref()
                        && !ch.is_empty()
                        && !ch.chars().any(|c| c.is_control())
                    {
                        self.cmd_palette_query.push_str(ch);
                        self.cmd_palette_selected = 0;
                        return true;
                    }
                    if key.len() == 1 {
                        self.cmd_palette_query.push_str(key);
                        self.cmd_palette_selected = 0;
                        return true;
                    }
                }
                true
            }
        }
    }

    pub fn render_command_palette(&self, cx: &mut Context<Self>) -> AnyElement {
        let items = filtered_palette_commands(&self.cmd_palette_query);
        let sel = self
            .cmd_palette_selected
            .min(items.len().saturating_sub(1));

        let mut list = div()
            .id("cmd-palette-scroll")
            .max_h(px(420.))
            .overflow_y_scroll()
            .p(px(6.))
            .flex()
            .flex_col()
            .gap(px(2.));

        if items.is_empty() {
            let ask_text = self.cmd_palette_query.trim().to_string();
            list = list.child(
                div()
                    .id("cmd-palette-ask-fallback")
                    .px(px(10.))
                    .py(px(10.))
                    .rounded(px(6.))
                    .bg(c(BG_ACTIVE_TINT))
                    .border_1()
                    .border_color(c(ACCENT_BLUE))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .justify_between()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, window, cx| {
                            cx.stop_propagation();
                            this.cmd_palette_open = false;
                            this.agent_chat.open = true;
                            this.submit_agent_chat_prompt(ask_text.clone(), window, cx);
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_size(px(11.5))
                            .text_color(c(TEXT_PRIMARY))
                            .child(format!(
                                "Ask Agent Co-Pilot: \"{}\"",
                                self.cmd_palette_query.trim()
                            )),
                    )
                    .child(
                        div()
                            .text_size(px(10.))
                            .text_color(c(ACCENT_BLUE))
                            .child("Send ->"),
                    ),
            );
        } else {
            let mut last_cat = "";
            for (idx, item) in items.into_iter().enumerate() {
                if item.category != last_cat {
                    last_cat = item.category;
                    list = list.child(
                        div()
                            .px(px(8.))
                            .pt(px(6.))
                            .pb(px(2.))
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child(item.category),
                    );
                }
                let is_sel = idx == sel;
                let action = item.action.clone();
                list = list.child(
                    div()
                        .id(item.id)
                        .px(px(10.))
                        .py(px(7.))
                        .rounded(px(6.))
                        .bg(if is_sel {
                            c(BG_ACTIVE_TINT)
                        } else {
                            rgba(0x00000000)
                        })
                        .hover(|s| s.bg(c(BG_HOVER)))
                        .border_1()
                        .border_color(if is_sel {
                            c(ACCENT_BLUE)
                        } else {
                            rgba(0x00000000)
                        })
                        .cursor_pointer()
                        .flex()
                        .items_center()
                        .gap(px(9.))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                cx.stop_propagation();
                                this.execute_palette_action(action.clone(), window, cx);
                                cx.notify();
                            }),
                        )
                        .child(
                            div()
                                .w(px(7.))
                                .h(px(7.))
                                .rounded(px(4.))
                                .flex_shrink_0()
                                .bg(c(item.accent)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .flex()
                                .flex_col()
                                .gap(px(1.))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(gpui::FontWeight::MEDIUM)
                                        .text_color(c(TEXT_PRIMARY))
                                        .child(item.title),
                                )
                                .child(
                                    div()
                                        .text_size(px(9.5))
                                        .text_color(c(TEXT_MUTED))
                                        .child(item.subtitle),
                                ),
                        ),
                );
            }
        }

        let query_display = if self.cmd_palette_query.is_empty() {
            "Type a command, attribute (sweetness, chaos, gst), or structure scan...".to_string()
        } else {
            format!("{}|", self.cmd_palette_query)
        };

        div()
            .id("cmd-palette-backdrop")
            .absolute()
            .inset_0()
            .bg(rgba(0x05080db8))
            .flex()
            .items_start()
            .justify_center()
            .pt(px(68.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    this.cmd_palette_open = false;
                    window.focus(&this.focus_handle);
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("cmd-palette-card")
                    .w(px(600.))
                    .rounded(px(10.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .h(px(42.))
                            .px(px(12.))
                            .bg(c(BG_HEADER))
                            .border_b_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(icon(Icon::Bolt, 14.0, ACCENT_BLUE))
                            .child(
                                div()
                                    .flex_1()
                                    .text_size(px(12.5))
                                    .text_color(if self.cmd_palette_query.is_empty() {
                                        c(TEXT_MUTED)
                                    } else {
                                        c(TEXT_PRIMARY)
                                    })
                                    .child(query_display),
                            )
                            .child(
                                div()
                                    .px(px(6.))
                                    .py(px(2.))
                                    .rounded(px(4.))
                                    .bg(c(BG_CONTROL))
                                    .text_size(px(9.5))
                                    .text_color(c(TEXT_MUTED))
                                    .child("ESC"),
                            ),
                    )
                    .child(list)
                    .child(
                        div()
                            .h(px(26.))
                            .px(px(12.))
                            .bg(c(BG_HEADER))
                            .border_t_1()
                            .border_color(c(BORDER_SUBTLE))
                            .flex()
                            .items_center()
                            .justify_between()
                            .text_size(px(9.5))
                            .text_color(c(TEXT_MUTED))
                            .child("↑/↓ Navigate · Enter Run · Esc Close")
                            .child("Tip: Complex multi-step workflows run best in Agent Co-Pilot (Ctrl+L)"),
                    ),
            )
            .into_any_element()
    }

    /// Compact top-left Project & Data dropdown menu (replaces the bloated Home ribbon tab).
    pub fn render_project_menu_popover(&self, cx: &mut Context<Self>) -> AnyElement {
        let row = |id: &'static str,
                   ic: Icon,
                   col: u32,
                   title: &'static str,
                   kbd: &'static str,
                   cb: Box<dyn Fn(&mut SeisWorkstation, &mut Window, &mut Context<SeisWorkstation>)>| {
            div()
                .id(id)
                .px(px(9.))
                .py(px(6.))
                .rounded(px(5.))
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(10.))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.project_menu_open = false;
                        cb(this, window, cx);
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.))
                        .child(icon(ic, 12.5, col))
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_PRIMARY))
                                .child(title),
                        ),
                )
                .child(div().text_size(px(9.5)).text_color(c(TEXT_MUTED)).child(kbd))
        };

        div()
            .id("proj-menu-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.project_menu_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("proj-menu-card")
                    .absolute()
                    .top(px(40.))
                    .left(px(10.))
                    .w(px(250.))
                    .p(px(5.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(row(
                        "pm-new",
                        Icon::Plus,
                        ACCENT_BLUE,
                        "New Project...",
                        "Ctrl+N",
                        Box::new(|this, _, _| this.new_project_dialog()),
                    ))
                    .child(row(
                        "pm-open",
                        Icon::FolderOpen,
                        ACCENT_BLUE,
                        "Open .seistect Project...",
                        "Ctrl+O",
                        Box::new(|this, _, _| this.request_confirm_or_run(PendingConfirm::OpenProject)),
                    ))
                    .child(row(
                        "pm-save",
                        Icon::Save,
                        ACCENT_HORIZON,
                        "Save Project",
                        "Ctrl+S",
                        Box::new(|this, _, _| this.save_project_dialog()),
                    ))
                    .child(row(
                        "pm-saveas",
                        Icon::Save,
                        TEXT_SECONDARY,
                        "Save Project As...",
                        "Ctrl+Shift+S",
                        Box::new(|this, _, _| this.save_project_as_dialog()),
                    ))
                    .child(div().h(px(1.)).my(px(3.)).bg(c(BORDER_SUBTLE)))
                    .child(row(
                        "pm-segy",
                        Icon::Database,
                        ACCENT_ZSLICE,
                        "Import 3D SEG-Y (Auto .sbrk)",
                        "",
                        Box::new(|this, _, _| {
                            this.request_confirm_or_run(PendingConfirm::OpenSegy)
                        }),
                    ))
                    .child(row(
                        "pm-las",
                        Icon::Well,
                        ACCENT_WELL,
                        "Import Well LAS 2.0",
                        "",
                        Box::new(|this, _, _| this.import_las_well_dialog()),
                    ))
                    .child(row(
                        "pm-export",
                        Icon::Export,
                        ACCENT_HORIZON,
                        "Export Center...",
                        "",
                        Box::new(|this, _, _| this.export_modal_open = true),
                    ))
                    .child(row(
                        "pm-report",
                        Icon::Bundle,
                        0x34d399,
                        "Export Geological Report (HTML+MD)...",
                        "",
                        Box::new(|this, _, _| this.export_geological_report_dialog()),
                    ))
                    .child(div().h(px(1.)).my(px(3.)).bg(c(BORDER_SUBTLE)))
                    .child(row(
                        "pm-f3",
                        Icon::Cube3D,
                        ACCENT_ZSLICE,
                        "Load Real F3 Netherlands 3D",
                        "",
                        Box::new(|this, _, _| this.request_confirm_or_run(PendingConfirm::LoadF3)),
                    ))
                    .child(row(
                        "pm-synth",
                        Icon::Bolt,
                        ACCENT_INLINE,
                        "Load Synthetic Basin 3D",
                        "",
                        Box::new(|this, _, _| {
                            this.request_confirm_or_run(PendingConfirm::LoadSynthetic)
                        }),
                    ))
                    .child(div().h(px(1.)).my(px(3.)).bg(c(BORDER_SUBTLE)))
                    .child(row(
                        "pm-guide",
                        Icon::Help,
                        TEXT_SECONDARY,
                        "Quick-Start Guide",
                        "?",
                        Box::new(|this, _, _| this.guide_modal_open = true),
                    )),
            )
            .into_any_element()
    }

    /// Compact top-right Quick Display popover (Colormap, Quick Looks, Slices, Labels).
    pub fn render_display_menu_popover(&self, cx: &mut Context<Self>) -> AnyElement {
        let item = |id: &'static str,
                    dot: u32,
                    label: &'static str,
                    active: bool,
                    cb: Box<dyn Fn(&mut SeisWorkstation)>| {
            div()
                .id(id)
                .px(px(9.))
                .py(px(6.))
                .rounded(px(5.))
                .bg(if active { c(BG_ACTIVE_TINT) } else { rgba(0x00000000) })
                .hover(|s| s.bg(c(BG_HOVER)))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_between()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        cx.stop_propagation();
                        cb(this);
                        this.display_menu_open = false;
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.))
                        .child(div().w(px(7.)).h(px(7.)).rounded(px(4.)).bg(c(dot)))
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(c(TEXT_PRIMARY))
                                .child(label),
                        ),
                )
                .child(
                    div()
                        .text_size(px(9.5))
                        .text_color(if active { c(ACCENT_BLUE) } else { c(TEXT_MUTED) })
                        .child(if active { "ON" } else { "" }),
                )
        };

        div()
            .id("disp-menu-backdrop")
            .absolute()
            .inset_0()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.display_menu_open = false;
                    cx.notify();
                }),
            )
            .child(
                div()
                    .id("disp-menu-card")
                    .absolute()
                    .top(px(40.))
                    .right(px(150.))
                    .w(px(236.))
                    .p(px(5.))
                    .rounded(px(8.))
                    .bg(c(BG_CARD))
                    .border_1()
                    .border_color(c(BORDER_STRONG))
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .px(px(8.))
                            .py(px(3.))
                            .text_size(px(9.))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(c(TEXT_MUTED))
                            .child("QUICK SEISMIC LOOKS"),
                    )
                    .child(item(
                        "dm-raw",
                        ACCENT_INLINE,
                        "Raw Seismic (RWB)",
                        !self.overlay_enabled
                            && matches!(self.primary_attrib, seis_attrib::AttributeKind::RawAmplitude),
                        Box::new(|t| t.apply_quick_look(0)),
                    ))
                    .child(item(
                        "dm-coh",
                        ACCENT_FAULT,
                        "Faults & Channels (Coherence)",
                        self.overlay_enabled,
                        Box::new(|t| t.apply_quick_look(1)),
                    ))
                    .child(item(
                        "dm-env",
                        0xfbbf24,
                        "Bright Spots (Envelope)",
                        matches!(self.primary_attrib, seis_attrib::AttributeKind::Envelope),
                        Box::new(|t| t.apply_quick_look(2)),
                    ))
                    .child(item(
                        "dm-phase",
                        ACCENT_ZSLICE,
                        "Reflector Phase",
                        matches!(
                            self.primary_attrib,
                            seis_attrib::AttributeKind::InstantaneousPhase
                        ),
                        Box::new(|t| t.apply_quick_look(3)),
                    ))
                    .child(div().h(px(1.)).my(px(3.)).bg(c(BORDER_SUBTLE)))
                    .child(item(
                        "dm-pal",
                        ACCENT_BLUE,
                        "Colormap & Clip Palette...",
                        self.palette_menu_open,
                        Box::new(|t| t.palette_menu_open = true),
                    ))
                    .child(item(
                        "dm-clip",
                        ACCENT_HORIZON,
                        "Auto-Clip Contrast",
                        false,
                        Box::new(|t| {
                            t.auto_clip_primary();
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-labels",
                        0xd946ef,
                        "Structure Callout Labels",
                        self.highlight.show_labels,
                        Box::new(|t| {
                            t.highlight.show_labels = !t.highlight.show_labels;
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-contours",
                        ACCENT_HORIZON,
                        "Horizon Elevation Contours",
                        self.show_horizon_contours,
                        Box::new(|t| {
                            t.show_horizon_contours = !t.show_horizon_contours;
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-isect",
                        0x38bdf8,
                        "3D Slice Intersection Curves",
                        self.show_slice_intersections,
                        Box::new(|t| {
                            t.show_slice_intersections = !t.show_slice_intersections;
                            t.dirty_interp = true;
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-wribbons",
                        ACCENT_WELL,
                        "3D Well Log Ribbons",
                        self.show_well_log_ribbons,
                        Box::new(|t| {
                            t.show_well_log_ribbons = !t.show_well_log_ribbons;
                            t.dirty_interp = true;
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-cloud",
                        ACCENT_ZSLICE,
                        "3D Volume Cloud (Key 4)",
                        self.vol_render.enabled,
                        Box::new(|t| {
                            t.vol_render.enabled = !t.vol_render.enabled;
                            t.sync_runtime_into_active_tab();
                            t.mark_frame_dirty();
                        }),
                    ))
                    .child(item(
                        "dm-vol-mode",
                        ACCENT_HORIZON,
                        "Cycle Volume Opacity Mode",
                        self.vol_render.enabled,
                        Box::new(|t| {
                            t.cycle_volume_opacity_mode();
                        }),
                    )),
            )
            .into_any_element()
    }
}
