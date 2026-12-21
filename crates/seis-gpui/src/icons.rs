use gpui::{AnyElement, IntoElement, ParentElement, PathBuilder, Styled, canvas, div, point, px, rgb};

/// Crisp vector iconography rendered natively via GPUI `PathBuilder` (Lucide/Zed style,
/// DPI-independent, zero font-glyph dependency).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Cube3D,
    SplitView,
    Section2D,
    Map2D,
    LogTracks,
    FolderOpen,
    Save,
    Export,
    Camera,
    Bundle,
    Database,
    Tree,
    Palette,
    Layers,
    Bolt,
    Orbit,
    MoveSlice,
    Horizon,
    Fault,
    TargetPin,
    Well,
    Cloud3D,
    Wiggles,
    Overlay,
    Plus,
    Undo,
    Trash,
    Play,
    Refresh,
    Gauge,
    Help,
    Sidebar,
    Drawer,
    Sliders,
    Pin,
    Polygon,
    GridBox,
    Search,
}

/// Render a vector icon at `size_px` in the given `0xRRGGBB` color.
pub fn icon(kind: Icon, size_px: f32, color: u32) -> AnyElement {
    let col = rgb(color);
    div()
        .w(px(size_px))
        .h(px(size_px))
        .flex_shrink_0()
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let x0 = f32::from(bounds.origin.x);
                    let y0 = f32::from(bounds.origin.y);
                    let w = f32::from(bounds.size.width).max(1.0);
                    let h = f32::from(bounds.size.height).max(1.0);
                    let pt = |nx: f32, ny: f32| point(px(x0 + nx * w), px(y0 + ny * h));
                    let stroke_w = px((size_px * 0.115).clamp(1.2, 2.0));

                    let stroke_poly = |pts: &[(f32, f32)], closed: bool, window: &mut gpui::Window| {
                        if pts.len() < 2 {
                            return;
                        }
                        let mut pb = PathBuilder::stroke(stroke_w);
                        pb.move_to(pt(pts[0].0, pts[0].1));
                        for &(nx, ny) in &pts[1..] {
                            pb.line_to(pt(nx, ny));
                        }
                        if closed {
                            pb.line_to(pt(pts[0].0, pts[0].1));
                        }
                        if let Ok(path) = pb.build() {
                            window.paint_path(path, col);
                        }
                    };

                    match kind {
                        Icon::Cube3D => {
                            // Isometric cube outline + 3 inner ribs
                            stroke_poly(
                                &[
                                    (0.50, 0.10),
                                    (0.88, 0.30),
                                    (0.88, 0.72),
                                    (0.50, 0.92),
                                    (0.12, 0.72),
                                    (0.12, 0.30),
                                ],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.12, 0.30), (0.50, 0.50), (0.88, 0.30)], false, window);
                            stroke_poly(&[(0.50, 0.50), (0.50, 0.92)], false, window);
                        }
                        Icon::SplitView => {
                            stroke_poly(
                                &[(0.12, 0.18), (0.88, 0.18), (0.88, 0.82), (0.12, 0.82)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.18), (0.50, 0.82)], false, window);
                        }
                        Icon::Section2D => {
                            stroke_poly(
                                &[(0.12, 0.16), (0.88, 0.16), (0.88, 0.84), (0.12, 0.84)],
                                true,
                                window,
                            );
                            stroke_poly(
                                &[(0.18, 0.45), (0.38, 0.36), (0.62, 0.54), (0.82, 0.44)],
                                false,
                                window,
                            );
                            stroke_poly(
                                &[(0.18, 0.68), (0.42, 0.62), (0.66, 0.72), (0.82, 0.66)],
                                false,
                                window,
                            );
                        }
                        Icon::LogTracks => {
                            stroke_poly(&[(0.16, 0.14), (0.16, 0.86)], false, window);
                            stroke_poly(&[(0.50, 0.14), (0.50, 0.86)], false, window);
                            stroke_poly(&[(0.84, 0.14), (0.84, 0.86)], false, window);
                            stroke_poly(
                                &[
                                    (0.24, 0.18),
                                    (0.42, 0.32),
                                    (0.26, 0.48),
                                    (0.44, 0.64),
                                    (0.28, 0.82),
                                ],
                                false,
                                window,
                            );
                            stroke_poly(
                                &[
                                    (0.74, 0.18),
                                    (0.58, 0.36),
                                    (0.76, 0.52),
                                    (0.60, 0.70),
                                    (0.72, 0.82),
                                ],
                                false,
                                window,
                            );
                        }
                        Icon::FolderOpen => {
                            stroke_poly(
                                &[
                                    (0.12, 0.24),
                                    (0.40, 0.24),
                                    (0.48, 0.34),
                                    (0.86, 0.34),
                                    (0.86, 0.80),
                                    (0.12, 0.80),
                                ],
                                true,
                                window,
                            );
                        }
                        Icon::Save => {
                            stroke_poly(
                                &[
                                    (0.16, 0.14),
                                    (0.72, 0.14),
                                    (0.86, 0.28),
                                    (0.86, 0.86),
                                    (0.16, 0.86),
                                ],
                                true,
                                window,
                            );
                            stroke_poly(
                                &[(0.30, 0.14), (0.30, 0.40), (0.66, 0.40), (0.66, 0.14)],
                                false,
                                window,
                            );
                            stroke_poly(
                                &[(0.28, 0.86), (0.28, 0.58), (0.72, 0.58), (0.72, 0.86)],
                                false,
                                window,
                            );
                        }
                        Icon::Export => {
                            // Open tray + upward arrow
                            stroke_poly(
                                &[(0.16, 0.56), (0.16, 0.84), (0.84, 0.84), (0.84, 0.56)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.64), (0.50, 0.16)], false, window);
                            stroke_poly(&[(0.30, 0.36), (0.50, 0.16), (0.70, 0.36)], false, window);
                        }
                        Icon::Camera => {
                            stroke_poly(
                                &[
                                    (0.12, 0.32),
                                    (0.32, 0.32),
                                    (0.38, 0.20),
                                    (0.62, 0.20),
                                    (0.68, 0.32),
                                    (0.88, 0.32),
                                    (0.88, 0.82),
                                    (0.12, 0.82),
                                ],
                                true,
                                window,
                            );
                            // Diamond/octagon lens
                            stroke_poly(
                                &[
                                    (0.50, 0.42),
                                    (0.64, 0.56),
                                    (0.50, 0.70),
                                    (0.36, 0.56),
                                ],
                                true,
                                window,
                            );
                        }
                        Icon::Bundle => {
                            stroke_poly(
                                &[
                                    (0.50, 0.10),
                                    (0.86, 0.28),
                                    (0.86, 0.72),
                                    (0.50, 0.90),
                                    (0.14, 0.72),
                                    (0.14, 0.28),
                                ],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.32, 0.19), (0.68, 0.38)], false, window);
                            stroke_poly(&[(0.14, 0.28), (0.50, 0.46), (0.86, 0.28)], false, window);
                            stroke_poly(&[(0.50, 0.46), (0.50, 0.90)], false, window);
                        }
                        Icon::Database => {
                            stroke_poly(
                                &[(0.18, 0.24), (0.50, 0.14), (0.82, 0.24), (0.50, 0.34)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.18, 0.24), (0.18, 0.76), (0.50, 0.86), (0.82, 0.76), (0.82, 0.24)], false, window);
                            stroke_poly(&[(0.18, 0.50), (0.50, 0.60), (0.82, 0.50)], false, window);
                        }
                        Icon::Tree => {
                            stroke_poly(&[(0.22, 0.16), (0.22, 0.82)], false, window);
                            stroke_poly(&[(0.22, 0.30), (0.48, 0.30)], false, window);
                            stroke_poly(&[(0.22, 0.56), (0.48, 0.56)], false, window);
                            stroke_poly(&[(0.22, 0.82), (0.48, 0.82)], false, window);
                            stroke_poly(&[(0.54, 0.30), (0.86, 0.30)], false, window);
                            stroke_poly(&[(0.54, 0.56), (0.86, 0.56)], false, window);
                            stroke_poly(&[(0.54, 0.82), (0.86, 0.82)], false, window);
                        }
                        Icon::Palette => {
                            // Spectrum / gradient bars
                            stroke_poly(
                                &[(0.14, 0.22), (0.86, 0.22), (0.86, 0.78), (0.14, 0.78)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.38, 0.22), (0.38, 0.78)], false, window);
                            stroke_poly(&[(0.62, 0.22), (0.62, 0.78)], false, window);
                        }
                        Icon::Layers => {
                            stroke_poly(
                                &[(0.50, 0.14), (0.88, 0.34), (0.50, 0.54), (0.12, 0.34)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.12, 0.54), (0.50, 0.74), (0.88, 0.54)], false, window);
                            stroke_poly(&[(0.12, 0.72), (0.50, 0.90), (0.88, 0.72)], false, window);
                        }
                        Icon::Bolt => {
                            stroke_poly(
                                &[
                                    (0.58, 0.10),
                                    (0.22, 0.54),
                                    (0.50, 0.54),
                                    (0.42, 0.90),
                                    (0.78, 0.46),
                                    (0.50, 0.46),
                                ],
                                true,
                                window,
                            );
                        }
                        Icon::Orbit => {
                            stroke_poly(
                                &[
                                    (0.50, 0.14),
                                    (0.78, 0.26),
                                    (0.86, 0.50),
                                    (0.76, 0.76),
                                    (0.50, 0.86),
                                    (0.24, 0.76),
                                    (0.14, 0.50),
                                    (0.26, 0.24),
                                ],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.20, 0.50), (0.80, 0.50)], false, window);
                            stroke_poly(&[(0.50, 0.14), (0.50, 0.86)], false, window);
                        }
                        Icon::MoveSlice => {
                            stroke_poly(&[(0.16, 0.50), (0.84, 0.50)], false, window);
                            stroke_poly(&[(0.32, 0.34), (0.16, 0.50), (0.32, 0.66)], false, window);
                            stroke_poly(&[(0.68, 0.34), (0.84, 0.50), (0.68, 0.66)], false, window);
                            stroke_poly(&[(0.50, 0.20), (0.50, 0.80)], false, window);
                        }
                        Icon::Horizon => {
                            stroke_poly(
                                &[
                                    (0.10, 0.66),
                                    (0.30, 0.34),
                                    (0.52, 0.56),
                                    (0.72, 0.30),
                                    (0.90, 0.54),
                                ],
                                false,
                                window,
                            );
                            // Seed diamond on crest
                            stroke_poly(
                                &[(0.30, 0.22), (0.38, 0.34), (0.30, 0.46), (0.22, 0.34)],
                                true,
                                window,
                            );
                        }
                        Icon::Fault => {
                            // Two displaced horizons split by dipping fault line
                            stroke_poly(&[(0.68, 0.12), (0.34, 0.88)], false, window);
                            stroke_poly(&[(0.10, 0.38), (0.48, 0.38)], false, window);
                            stroke_poly(&[(0.52, 0.66), (0.90, 0.66)], false, window);
                        }
                        Icon::TargetPin => {
                            stroke_poly(
                                &[(0.50, 0.24), (0.76, 0.50), (0.50, 0.76), (0.24, 0.50)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.10), (0.50, 0.32)], false, window);
                            stroke_poly(&[(0.50, 0.68), (0.50, 0.90)], false, window);
                            stroke_poly(&[(0.10, 0.50), (0.32, 0.50)], false, window);
                            stroke_poly(&[(0.68, 0.50), (0.90, 0.50)], false, window);
                        }
                        Icon::Well => {
                            // Wellbore trajectory + derrick cap + formation ticks
                            stroke_poly(&[(0.34, 0.16), (0.66, 0.16)], false, window);
                            stroke_poly(&[(0.50, 0.16), (0.50, 0.52), (0.62, 0.88)], false, window);
                            stroke_poly(&[(0.36, 0.40), (0.64, 0.40)], false, window);
                            stroke_poly(&[(0.42, 0.66), (0.70, 0.66)], false, window);
                        }
                        Icon::Cloud3D => {
                            stroke_poly(
                                &[
                                    (0.24, 0.74),
                                    (0.14, 0.62),
                                    (0.22, 0.46),
                                    (0.38, 0.42),
                                    (0.50, 0.26),
                                    (0.70, 0.34),
                                    (0.84, 0.48),
                                    (0.82, 0.68),
                                    (0.70, 0.74),
                                ],
                                true,
                                window,
                            );
                        }
                        Icon::Wiggles => {
                            stroke_poly(
                                &[
                                    (0.32, 0.12),
                                    (0.32, 0.26),
                                    (0.70, 0.36),
                                    (0.18, 0.50),
                                    (0.78, 0.64),
                                    (0.32, 0.76),
                                    (0.32, 0.90),
                                ],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.32, 0.12), (0.32, 0.90)], false, window);
                        }
                        Icon::Overlay => {
                            stroke_poly(
                                &[(0.14, 0.14), (0.64, 0.14), (0.64, 0.64), (0.14, 0.64)],
                                true,
                                window,
                            );
                            stroke_poly(
                                &[(0.36, 0.36), (0.86, 0.36), (0.86, 0.86), (0.36, 0.86)],
                                true,
                                window,
                            );
                        }
                        Icon::Plus => {
                            stroke_poly(&[(0.50, 0.18), (0.50, 0.82)], false, window);
                            stroke_poly(&[(0.18, 0.50), (0.82, 0.50)], false, window);
                        }
                        Icon::Undo => {
                            stroke_poly(
                                &[(0.22, 0.42), (0.62, 0.42), (0.80, 0.54), (0.80, 0.72), (0.62, 0.82), (0.32, 0.82)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.40, 0.24), (0.22, 0.42), (0.40, 0.60)], false, window);
                        }
                        Icon::Trash => {
                            stroke_poly(&[(0.18, 0.26), (0.82, 0.26)], false, window);
                            stroke_poly(&[(0.38, 0.16), (0.62, 0.16)], false, window);
                            stroke_poly(
                                &[(0.26, 0.26), (0.30, 0.86), (0.70, 0.86), (0.74, 0.26)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.42, 0.42), (0.42, 0.72)], false, window);
                            stroke_poly(&[(0.58, 0.42), (0.58, 0.72)], false, window);
                        }
                        Icon::Play => {
                            stroke_poly(
                                &[(0.26, 0.18), (0.82, 0.50), (0.26, 0.82)],
                                true,
                                window,
                            );
                        }
                        Icon::Refresh => {
                            stroke_poly(
                                &[(0.78, 0.34), (0.62, 0.18), (0.34, 0.20), (0.18, 0.42), (0.22, 0.68), (0.44, 0.84), (0.74, 0.78)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.60, 0.34), (0.78, 0.34), (0.78, 0.16)], false, window);
                        }
                        Icon::Gauge => {
                            stroke_poly(
                                &[(0.14, 0.74), (0.18, 0.42), (0.36, 0.22), (0.64, 0.22), (0.82, 0.42), (0.86, 0.74)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.72), (0.72, 0.40)], false, window);
                        }
                        Icon::Help => {
                            stroke_poly(
                                &[
                                    (0.50, 0.12),
                                    (0.76, 0.22),
                                    (0.88, 0.50),
                                    (0.76, 0.78),
                                    (0.50, 0.88),
                                    (0.24, 0.78),
                                    (0.12, 0.50),
                                    (0.24, 0.22),
                                ],
                                true,
                                window,
                            );
                            stroke_poly(
                                &[(0.38, 0.38), (0.48, 0.30), (0.60, 0.36), (0.50, 0.50), (0.50, 0.58)],
                                false,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.70), (0.50, 0.76)], false, window);
                        }
                        Icon::Sidebar => {
                            stroke_poly(
                                &[(0.12, 0.16), (0.88, 0.16), (0.88, 0.84), (0.12, 0.84)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.38, 0.16), (0.38, 0.84)], false, window);
                        }
                        Icon::Drawer => {
                            stroke_poly(
                                &[(0.12, 0.16), (0.88, 0.16), (0.88, 0.84), (0.12, 0.84)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.12, 0.62), (0.88, 0.62)], false, window);
                        }
                        Icon::Sliders => {
                            stroke_poly(&[(0.16, 0.28), (0.84, 0.28)], false, window);
                            stroke_poly(&[(0.36, 0.18), (0.36, 0.38)], false, window);
                            stroke_poly(&[(0.16, 0.52), (0.84, 0.52)], false, window);
                            stroke_poly(&[(0.66, 0.42), (0.66, 0.62)], false, window);
                            stroke_poly(&[(0.16, 0.76), (0.84, 0.76)], false, window);
                            stroke_poly(&[(0.44, 0.66), (0.44, 0.86)], false, window);
                        }
                        Icon::Map2D => {
                            // Folded topographic / plan-view map (3 panels)
                            stroke_poly(
                                &[
                                    (0.10, 0.24),
                                    (0.37, 0.14),
                                    (0.63, 0.24),
                                    (0.90, 0.14),
                                    (0.90, 0.76),
                                    (0.63, 0.86),
                                    (0.37, 0.76),
                                    (0.10, 0.86),
                                ],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.37, 0.14), (0.37, 0.76)], false, window);
                            stroke_poly(&[(0.63, 0.24), (0.63, 0.86)], false, window);
                        }
                        Icon::Pin => {
                            // Classic diagonal pushpin
                            stroke_poly(&[(0.46, 0.14), (0.86, 0.54)], false, window);
                            stroke_poly(
                                &[(0.54, 0.22), (0.34, 0.42), (0.58, 0.66), (0.78, 0.46)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.42, 0.58), (0.14, 0.86)], false, window);
                        }
                        Icon::Polygon => {
                            // Irregular geological delineation polygon
                            stroke_poly(
                                &[
                                    (0.22, 0.18),
                                    (0.76, 0.14),
                                    (0.88, 0.54),
                                    (0.62, 0.86),
                                    (0.16, 0.72),
                                ],
                                true,
                                window,
                            );
                        }
                        Icon::GridBox => {
                            // Sub-grid selection rectangle with 2x2 internal lattice
                            stroke_poly(
                                &[(0.14, 0.14), (0.86, 0.14), (0.86, 0.86), (0.14, 0.86)],
                                true,
                                window,
                            );
                            stroke_poly(&[(0.50, 0.14), (0.50, 0.86)], false, window);
                            stroke_poly(&[(0.14, 0.50), (0.86, 0.50)], false, window);
                        }
                        Icon::Search => {
                            // Magnifying glass lens + diagonal handle
                            let mut ring = [(0.0f32, 0.0f32); 12];
                            let cx = 0.43f32;
                            let cy = 0.43f32;
                            let r = 0.27f32;
                            for (i, slot) in ring.iter_mut().enumerate() {
                                let a = (i as f32) * std::f32::consts::TAU / 12.0;
                                *slot = (cx + r * a.cos(), cy + r * a.sin());
                            }
                            stroke_poly(&ring, true, window);
                            stroke_poly(&[(0.63, 0.63), (0.86, 0.86)], false, window);
                        }
                    }
                },
            )
            .size_full(),
        )
        .into_any_element()
}
