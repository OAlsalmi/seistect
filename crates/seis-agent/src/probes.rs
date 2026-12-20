use std::path::Path;

use image::{Rgba, RgbaImage};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis};
use seis_interp::{
    FaultSurface, Geobody3D, Horizon3D, HorizonAttributeMap, Polygon3D, TerminationKind, WellBore,
};
use seis_io::{VolumeStore, extract_random_line};
use serde::{Deserialize, Serialize};

/// Structured metadata accompanying every deterministic visual probe PNG rendered for an agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualProbeMeta {
    pub path: String,
    pub kind: String,
    pub width_px: u32,
    pub height_px: u32,
    pub clip_min: f32,
    pub clip_max: f32,
    pub colormap: String,
    pub summary: String,
}

fn draw_colorbar_strip(img: &mut RgbaImage, x0: u32, bar_w: u32, mapper: &ColorMapper) {
    let h = img.height().max(1);
    let (lo, hi) = mapper.effective_range();
    for y in 0..h {
        let t = 1.0 - (y as f32 / (h.saturating_sub(1).max(1) as f32));
        let val = lo + t * (hi - lo);
        let col = mapper.map_rgba(val);
        for dx in 0..bar_w {
            let px = x0 + dx;
            if px < img.width() {
                img.put_pixel(px, y, Rgba(col));
            }
        }
    }
    // White border on left of colorbar
    if x0 < img.width() {
        for y in 0..h {
            img.put_pixel(x0, y, Rgba([220, 228, 240, 255]));
        }
    }
}

fn draw_grid_overlay(img: &mut RgbaImage, plot_w: u32, plot_h: u32) {
    let grid_col = Rgba([180, 195, 220, 110]);
    for k in 1..4 {
        let gx = (plot_w * k) / 4;
        let gy = (plot_h * k) / 4;
        for y in (0..plot_h).step_by(4) {
            if gx < img.width() && y < img.height() {
                img.put_pixel(gx, y, grid_col);
            }
        }
        for x in (0..plot_w).step_by(4) {
            if x < img.width() && gy < img.height() {
                img.put_pixel(x, gy, grid_col);
            }
        }
    }
}

fn draw_disc(img: &mut RgbaImage, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r * r {
                let px = cx + dx;
                let py = cy + dy;
                if px >= 0 && px < w && py >= 0 && py < h {
                    img.put_pixel(px as u32, py as u32, Rgba(col));
                }
            }
        }
    }
}

fn blend_pixel(img: &mut RgbaImage, x: i32, y: i32, col: [u8; 4]) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let a = col[3] as f32 / 255.0;
    if a >= 0.99 {
        img.put_pixel(x as u32, y as u32, Rgba(col));
        return;
    }
    let dst = img.get_pixel(x as u32, y as u32).0;
    let inv = 1.0 - a;
    let out = [
        (col[0] as f32 * a + dst[0] as f32 * inv).round() as u8,
        (col[1] as f32 * a + dst[1] as f32 * inv).round() as u8,
        (col[2] as f32 * a + dst[2] as f32 * inv).round() as u8,
        255u8,
    ];
    img.put_pixel(x as u32, y as u32, Rgba(out));
}

fn draw_line_thick(
    img: &mut RgbaImage,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    r: i32,
    col: [u8; 4],
    clip_rect: (i32, i32, i32, i32),
) {
    let steps = (x1 - x0).abs().max((y1 - y0).abs()).ceil().max(1.0) as usize;
    let (rx0, ry0, rx1, ry1) = clip_rect;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let cx = (x0 + (x1 - x0) * t).round() as i32;
        let cy = (y0 + (y1 - y0) * t).round() as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r + 1 {
                    let px = cx + dx;
                    let py = cy + dy;
                    if px >= rx0 && px < rx1 && py >= ry0 && py < ry1 {
                        blend_pixel(img, px, py, col);
                    }
                }
            }
        }
    }
}

fn draw_diamond(img: &mut RgbaImage, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    for dy in -r..=r {
        for dx in -r..=r {
            if dx.abs() + dy.abs() <= r {
                blend_pixel(img, cx + dx, cy + dy, col);
            }
        }
    }
}

fn draw_triangle(img: &mut RgbaImage, cx: i32, cy: i32, r: i32, col: [u8; 4]) {
    for dy in -r..=r {
        let half_w = ((dy + r) * r) / (2 * r).max(1);
        for dx in -half_w..=half_w {
            blend_pixel(img, cx + dx, cy + dy, col);
        }
    }
}

fn draw_rect_fill(img: &mut RgbaImage, x0: i32, y0: i32, w: i32, h: i32, col: [u8; 4]) {
    for y in y0..(y0 + h) {
        for x in x0..(x0 + w) {
            blend_pixel(img, x, y, col);
        }
    }
}

/// Compact 5x7 uppercase/numeric/punctuation bitmap font for self-contained probe labels.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        _ => [0x00; 7],
    }
}

fn draw_text_5x7(img: &mut RgbaImage, x0: i32, y0: i32, text: &str, col: [u8; 4]) {
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    blend_pixel(img, cx + rx, y0 + ry as i32, col);
                }
            }
        }
        cx += 6;
    }
}

fn draw_label_pill(img: &mut RgbaImage, x0: i32, y0: i32, text: &str, fg: [u8; 4]) {
    let w = (text.chars().count() as i32) * 6 + 4;
    draw_rect_fill(img, x0 - 2, y0 - 2, w, 11, [14, 18, 28, 215]);
    draw_text_5x7(img, x0, y0, text, fg);
}

/// Render a coordinate-gridded, colorbar-banded 2D Seismic Section or Z-Slice PNG probe
/// with overlaid interpreted horizons & wellbores.
pub fn render_section_probe_png(
    store: &dyn VolumeStore,
    axis: SliceAxis,
    index: usize,
    horizons: &[Horizon3D],
    wells: &[WellBore],
    colormap: ColormapPreset,
    symmetric: bool,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    render_section_probe_annotated_png(
        store,
        axis,
        index,
        horizons,
        &[],
        &[],
        &[],
        wells,
        colormap,
        symmetric,
        None,
        out_path,
    )
}

/// Publication-grade **Agent-Eyes** 2D Seismic Section / Z-Slice PNG probe with:
/// - Labeled title banner, physical axis ticks & units, and calibrated colorbar min/max labels,
/// - Continuous horizon polylines + classified termination badges (Red diamond = FaultCutoff,
///   Amber triangle = UnconformityTruncation/Onlap, Cyan square = Pinchout),
/// - Exact 3D `FaultGridMesh` plane intersections with dark contrast casing,
/// - Translucent `Geobody3D` slice footprints & `Polygon3D` closure outlines,
/// - Full deviated `WellBore` trajectories + well marker annotations.
#[allow(clippy::too_many_arguments)]
pub fn render_section_probe_annotated_png(
    store: &dyn VolumeStore,
    axis: SliceAxis,
    index: usize,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    geobodies: &[Geobody3D],
    polygons: &[Polygon3D],
    wells: &[WellBore],
    colormap: ColormapPreset,
    symmetric: bool,
    title_override: Option<&str>,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let survey = store.survey();
    let slice = store.read_slice(axis, index);
    let stats = store.stats();
    let clip_b = ColorMapper::recommended_symmetric_clip(stats.rms, stats.p98_abs);
    let mapper = ColorMapper {
        preset: colormap,
        clip_min: if symmetric { -clip_b } else { stats.min },
        clip_max: if symmetric {
            clip_b
        } else {
            stats.max.max(stats.min + 1e-5)
        },
        symmetric,
        reverse: false,
        opacity: 1.0,
        gain_softness: if symmetric { 0.32 } else { 0.0 },
    };

    // Upscale cleanly to >= 400px wide even on small synthetic grids for crisp multimodal inspection
    let scale_x = ((560 / slice.width.max(1)) as u32).clamp(1, 12);
    let scale_y = ((400 / slice.height.max(1)) as u32).clamp(1, 12);
    let plot_w = (slice.width as u32) * scale_x;
    let plot_h = (slice.height as u32) * scale_y;
    let margin_l = 52u32;
    let margin_t = 24u32;
    let margin_b = 22u32;
    let bar_gap = 8u32;
    let bar_w = 16u32;
    let margin_r = 54u32;
    let total_w = margin_l + plot_w + bar_gap + bar_w + margin_r;
    let total_h = margin_t + plot_h + margin_b;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([15, 19, 28, 255]));
    let px0 = margin_l as i32;
    let py0 = margin_t as i32;
    let clip_rect = (px0, py0, px0 + plot_w as i32, py0 + plot_h as i32);

    // 1. Seismic / attribute raster
    for y in 0..plot_h {
        let sy = (y / scale_y) as usize;
        for x in 0..plot_w {
            let sx = (x / scale_x) as usize;
            let v = slice.values[sy * slice.width + sx];
            img.put_pixel(margin_l + x, margin_t + y, Rgba(mapper.map_rgba(v)));
        }
    }

    // 2. Subtle coordinate gridlines inside plot area
    let grid_col = [180, 195, 220, 95];
    for k in 1..4 {
        let gx = px0 + ((plot_w * k) / 4) as i32;
        let gy = py0 + ((plot_h * k) / 4) as i32;
        for y in (py0..(py0 + plot_h as i32)).step_by(4) {
            blend_pixel(&mut img, gx, y, grid_col);
        }
        for x in (px0..(px0 + plot_w as i32)).step_by(4) {
            blend_pixel(&mut img, x, gy, grid_col);
        }
    }

    // 3. Overlay 3D Geobodies intersecting this slice (pitch-aware translucent wash so lifted
    // recon geobodies render as smooth solid bodies instead of picket-fence stripes!)
    for gb in geobodies.iter().filter(|g| g.visible && !g.voxels.is_empty()) {
        // Estimate lattice pitch along each axis from voxel coordinates (handles strided recon bodies)
        let mut pitch = [1usize; 3];
        for axis_k in 0..3 {
            let mut vals: Vec<u32> = gb.voxels.iter().step_by((gb.voxels.len() / 512).max(1)).map(|v| v[axis_k]).collect();
            vals.sort_unstable();
            vals.dedup();
            let mut min_step = usize::MAX;
            for w in vals.windows(2) {
                let d = (w[1] - w[0]) as usize;
                if d > 0 && d < min_step {
                    min_step = d;
                }
            }
            if min_step < usize::MAX && min_step <= 32 {
                pitch[axis_k] = min_step;
            }
        }
        let col = [
            (gb.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (gb.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (gb.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            135u8,
        ];
        let (pw, ph, axis_tol) = match axis {
            SliceAxis::Inline => (pitch[1] as u32, pitch[2] as u32, pitch[0] / 2),
            SliceAxis::Crossline => (pitch[0] as u32, pitch[2] as u32, pitch[1] / 2),
            SliceAxis::ZSlice => (pitch[1] as u32, pitch[0] as u32, pitch[2] / 2),
        };
        for &[vi, vx, vz] in &gb.voxels {
            let hit = match axis {
                SliceAxis::Inline => (vi as usize).abs_diff(index) <= axis_tol,
                SliceAxis::Crossline => (vx as usize).abs_diff(index) <= axis_tol,
                SliceAxis::ZSlice => (vz as usize).abs_diff(index) <= axis_tol,
            };
            if !hit {
                continue;
            }
            let (gx, gy) = match axis {
                SliceAxis::Inline => (vx as u32, vz as u32),
                SliceAxis::Crossline => (vi as u32, vz as u32),
                SliceAxis::ZSlice => (vx as u32, vi as u32),
            };
            let rx = px0 + (gx * scale_x) as i32;
            let ry = py0 + (gy * scale_y) as i32;
            draw_rect_fill(
                &mut img,
                rx,
                ry,
                (pw * scale_x) as i32,
                (ph * scale_y) as i32,
                col,
            );
        }
    }

    // 4. Overlay 3D FaultSurface exact mesh intersections (thick casing + bright core!)
    for flt in faults.iter().filter(|f| f.visible) {
        let col = [
            (flt.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (flt.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (flt.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        let segs = if let Some(mesh) = flt.build_grid_mesh(6, 20) {
            match axis {
                SliceAxis::Inline => mesh.slice_at_inline(index as f32),
                SliceAxis::Crossline => mesh.slice_at_crossline(index as f32),
                SliceAxis::ZSlice => mesh.slice_at_z(index as f32),
            }
        } else {
            Vec::new()
        };
        let mut label_pt: Option<(i32, i32)> = None;
        for (a, b) in segs {
            let (ax, ay, bx, by) = match axis {
                SliceAxis::Inline | SliceAxis::Crossline => (
                    px0 as f32 + a[0] * scale_x as f32,
                    py0 as f32 + a[1] * scale_y as f32,
                    px0 as f32 + b[0] * scale_x as f32,
                    py0 as f32 + b[1] * scale_y as f32,
                ),
                SliceAxis::ZSlice => (
                    px0 as f32 + a[1] * scale_x as f32,
                    py0 as f32 + a[0] * scale_y as f32,
                    px0 as f32 + b[1] * scale_x as f32,
                    py0 as f32 + b[0] * scale_y as f32,
                ),
            };
            draw_line_thick(&mut img, ax, ay, bx, by, 2, [12, 14, 20, 230], clip_rect);
            draw_line_thick(&mut img, ax, ay, bx, by, 1, col, clip_rect);
            if label_pt.is_none() {
                label_pt = Some(((0.5 * (ax + bx)) as i32, (0.5 * (ay + by)) as i32));
            }
        }
        if let Some((lx, ly)) = label_pt {
            let short = flt.name.chars().take(12).collect::<String>();
            draw_label_pill(
                &mut img,
                (lx + 4).clamp(px0 + 2, px0 + plot_w as i32 - 74),
                (ly - 6).clamp(py0 + 4, py0 + plot_h as i32 - 12),
                &short,
                col,
            );
        }
    }

    // 5. Overlay Horizons (connected continuous polylines + classified termination badges!)
    for h in horizons.iter().filter(|h| h.visible) {
        let col = [
            (h.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (h.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (h.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        let has_term = h.termination_grid.len() == h.n_il * h.n_xl;
        match axis {
            SliceAxis::Inline => {
                let il = index.min(h.n_il.saturating_sub(1));
                let mut prev: Option<(f32, f32, f32)> = None;
                for xl in 0..h.n_xl.min(slice.width) {
                    if let Some(zf) = h.get(il, xl) {
                        let fx = px0 as f32 + (xl as f32 + 0.5) * scale_x as f32;
                        let fy = py0 as f32 + zf * scale_y as f32;
                        if let Some((px_p, py_p, pz)) = prev
                            && (zf - pz).abs() <= 3.5
                        {
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, [10, 12, 18, 210], clip_rect);
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 0, col, clip_rect);
                        } else {
                            draw_disc(&mut img, fx.round() as i32, fy.round() as i32, 1, col);
                        }
                        prev = Some((fx, fy, zf));
                    } else {
                        if has_term {
                            let tk = h.termination_grid[il * h.n_xl + xl];
                            if let Some((px_p, py_p, _)) = prev {
                                draw_termination_marker(&mut img, px_p.round() as i32, py_p.round() as i32, tk);
                            }
                        }
                        prev = None;
                    }
                }
            }
            SliceAxis::Crossline => {
                let xl = index.min(h.n_xl.saturating_sub(1));
                let mut prev: Option<(f32, f32, f32)> = None;
                for il in 0..h.n_il.min(slice.width) {
                    if let Some(zf) = h.get(il, xl) {
                        let fx = px0 as f32 + (il as f32 + 0.5) * scale_x as f32;
                        let fy = py0 as f32 + zf * scale_y as f32;
                        if let Some((px_p, py_p, pz)) = prev
                            && (zf - pz).abs() <= 3.5
                        {
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, [10, 12, 18, 210], clip_rect);
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 0, col, clip_rect);
                        } else {
                            draw_disc(&mut img, fx.round() as i32, fy.round() as i32, 1, col);
                        }
                        prev = Some((fx, fy, zf));
                    } else {
                        if has_term {
                            let tk = h.termination_grid[il * h.n_xl + xl];
                            if let Some((px_p, py_p, _)) = prev {
                                draw_termination_marker(&mut img, px_p.round() as i32, py_p.round() as i32, tk);
                            }
                        }
                        prev = None;
                    }
                }
            }
            SliceAxis::ZSlice => {
                // Crisp Marching-Squares iso-intersection curve where this horizon cuts the Z-slice
                let z_target = index as f32;
                let chains = seis_interp::extract_horizon_level_contours(h, z_target, 5.5);
                let mut labeled_level = false;
                let z_phys = survey.z.value_at(index);
                let lvl_txt = format!(
                    "{} {:.0}{}",
                    h.name.chars().take(8).collect::<String>(),
                    z_phys.round(),
                    survey.z_domain.unit_label()
                );
                for ch in &chains {
                    for w in ch.windows(2) {
                        let ax = px0 as f32 + w[0][1] * scale_x as f32;
                        let ay = py0 as f32 + w[0][0] * scale_y as f32;
                        let bx = px0 as f32 + w[1][1] * scale_x as f32;
                        let by = py0 as f32 + w[1][0] * scale_y as f32;
                        draw_line_thick(&mut img, ax, ay, bx, by, 1, [10, 12, 18, 220], clip_rect);
                        draw_line_thick(&mut img, ax, ay, bx, by, 0, col, clip_rect);
                    }
                    if !labeled_level && ch.len() >= 8 {
                        let mid = ch[ch.len() / 2];
                        let lx = px0 + (mid[1] * scale_x as f32).round() as i32;
                        let ly = py0 + (mid[0] * scale_y as f32).round() as i32;
                        draw_label_pill(
                            &mut img,
                            lx.clamp(px0 + 4, px0 + plot_w as i32 - 80),
                            ly.clamp(py0 + 4, py0 + plot_h as i32 - 14),
                            &lvl_txt,
                            col,
                        );
                        labeled_level = true;
                    }
                }
            }
        }
    }

    // 6. Overlay Polygons / Closures on ZSlice
    if axis == SliceAxis::ZSlice {
        for poly in polygons.iter().filter(|p| p.visible && p.vertices.len() >= 2) {
            let col = [
                (poly.color[0].clamp(0.0, 1.0) * 255.0) as u8,
                (poly.color[1].clamp(0.0, 1.0) * 255.0) as u8,
                (poly.color[2].clamp(0.0, 1.0) * 255.0) as u8,
                245u8,
            ];
            let n = poly.vertices.len();
            let seg_cnt = if poly.closed { n } else { n - 1 };
            for i in 0..seg_cnt {
                let a = poly.vertices[i];
                let b = poly.vertices[(i + 1) % n];
                let ax = px0 as f32 + a[1] * scale_x as f32;
                let ay = py0 as f32 + a[0] * scale_y as f32;
                let bx = px0 as f32 + b[1] * scale_x as f32;
                let by = py0 as f32 + b[0] * scale_y as f32;
                draw_line_thick(&mut img, ax, ay, bx, by, 1, col, clip_rect);
            }
        }
    }

    // 7. Overlay full deviated well trajectories + markers within ±3 traces of the slice
    for w in wells {
        if w.trajectory.is_empty() {
            continue;
        }
        let col = [
            (w.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        match axis {
            SliceAxis::Inline => {
                let mut prev: Option<(f32, f32)> = None;
                let mut label_top: Option<(i32, i32)> = None;
                for &pt in &w.trajectory {
                    if (pt[0] - index as f32).abs() <= 3.0 {
                        let fx = px0 as f32 + pt[1] * scale_x as f32;
                        let fy = py0 as f32 + pt[2] * scale_y as f32;
                        if let Some((px_p, py_p)) = prev {
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, col, clip_rect);
                        }
                        if label_top.is_none() {
                            label_top = Some((fx.round() as i32, fy.round() as i32));
                        }
                        prev = Some((fx, fy));
                    } else {
                        prev = None;
                    }
                }
                if let Some((lx, ly)) = label_top {
                    draw_label_pill(
                        &mut img,
                        lx.clamp(px0 + 2, px0 + plot_w as i32 - 56),
                        (ly + 2).clamp(py0 + 4, py0 + plot_h as i32 - 14),
                        &w.name.chars().take(10).collect::<String>(),
                        col,
                    );
                }
            }
            SliceAxis::Crossline => {
                let mut prev: Option<(f32, f32)> = None;
                let mut label_top: Option<(i32, i32)> = None;
                for &pt in &w.trajectory {
                    if (pt[1] - index as f32).abs() <= 3.0 {
                        let fx = px0 as f32 + pt[0] * scale_x as f32;
                        let fy = py0 as f32 + pt[2] * scale_y as f32;
                        if let Some((px_p, py_p)) = prev {
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, col, clip_rect);
                        }
                        if label_top.is_none() {
                            label_top = Some((fx.round() as i32, fy.round() as i32));
                        }
                        prev = Some((fx, fy));
                    } else {
                        prev = None;
                    }
                }
                if let Some((lx, ly)) = label_top {
                    draw_label_pill(
                        &mut img,
                        lx.clamp(px0 + 2, px0 + plot_w as i32 - 56),
                        (ly + 2).clamp(py0 + 4, py0 + plot_h as i32 - 14),
                        &w.name.chars().take(10).collect::<String>(),
                        col,
                    );
                }
            }
            SliceAxis::ZSlice => {
                let z_f = index as f32;
                let best = w
                    .trajectory
                    .iter()
                    .min_by(|a, b| (a[2] - z_f).abs().total_cmp(&(b[2] - z_f).abs()));
                if let Some(&pt) = best {
                    let px = px0 + (pt[1] * scale_x as f32).round() as i32;
                    let py = py0 + (pt[0] * scale_y as f32).round() as i32;
                    draw_disc(&mut img, px, py, 5, [255, 255, 255, 255]);
                    draw_disc(&mut img, px, py, 3, col);
                }
            }
        }
    }

    // 8. Plot border frame, title banner, physical axis ticks & calibrated colorbar labels
    let border_col = [120, 136, 165, 255];
    for x in px0..(px0 + plot_w as i32) {
        blend_pixel(&mut img, x, py0, border_col);
        blend_pixel(&mut img, x, py0 + plot_h as i32 - 1, border_col);
    }
    for y in py0..(py0 + plot_h as i32) {
        blend_pixel(&mut img, px0, y, border_col);
        blend_pixel(&mut img, px0 + plot_w as i32 - 1, y, border_col);
    }

    let unit = survey.z_domain.unit_label();
    let default_title = match axis {
        SliceAxis::Inline => format!(
            "IL {} (IDX {}) | {} FLT | {} HOR | {} BODY",
            survey.inline.value_at(index.min(survey.n_il().saturating_sub(1))),
            index,
            faults.iter().filter(|f| f.visible).count(),
            horizons.iter().filter(|h| h.visible).count(),
            geobodies.iter().filter(|g| g.visible).count()
        ),
        SliceAxis::Crossline => format!(
            "XL {} (IDX {}) | {} FLT | {} HOR | {} BODY",
            survey.crossline.value_at(index.min(survey.n_xl().saturating_sub(1))),
            index,
            faults.iter().filter(|f| f.visible).count(),
            horizons.iter().filter(|h| h.visible).count(),
            geobodies.iter().filter(|g| g.visible).count()
        ),
        SliceAxis::ZSlice => format!(
            "Z {:.0} {} (IDX {}) | {} FLT | {} HOR | {} POLY",
            survey.z.value_at(index.min(survey.n_z().saturating_sub(1))),
            unit,
            index,
            faults.iter().filter(|f| f.visible).count(),
            horizons.iter().filter(|h| h.visible).count(),
            polygons.iter().filter(|p| p.visible).count()
        ),
    };
    draw_text_5x7(
        &mut img,
        px0,
        8,
        title_override.unwrap_or(&default_title),
        [232, 238, 248, 255],
    );

    // Y-axis ticks (Z physical or Inline on ZSlice)
    for k in 0..=4 {
        let frac = k as f32 / 4.0;
        let ty = py0 + (frac * (plot_h.saturating_sub(1)) as f32).round() as i32;
        let lbl = match axis {
            SliceAxis::Inline | SliceAxis::Crossline => {
                let zi = ((frac * (slice.height.saturating_sub(1)) as f32).round() as usize)
                    .min(survey.n_z().saturating_sub(1));
                format!("{:.0}", survey.z.value_at(zi))
            }
            SliceAxis::ZSlice => {
                let ii = ((frac * (slice.height.saturating_sub(1)) as f32).round() as usize)
                    .min(survey.n_il().saturating_sub(1));
                format!("{}", survey.inline.value_at(ii))
            }
        };
        draw_text_5x7(&mut img, 4, (ty - 3).clamp(py0, py0 + plot_h as i32 - 8), &lbl, [196, 208, 228, 255]);
    }
    // X-axis ticks (XL or IL)
    for k in 0..=4 {
        let frac = k as f32 / 4.0;
        let tx = px0 + (frac * (plot_w.saturating_sub(1)) as f32).round() as i32;
        let lbl = match axis {
            SliceAxis::Inline | SliceAxis::ZSlice => {
                let xi = ((frac * (slice.width.saturating_sub(1)) as f32).round() as usize)
                    .min(survey.n_xl().saturating_sub(1));
                format!("XL{}", survey.crossline.value_at(xi))
            }
            SliceAxis::Crossline => {
                let ii = ((frac * (slice.width.saturating_sub(1)) as f32).round() as usize)
                    .min(survey.n_il().saturating_sub(1));
                format!("IL{}", survey.inline.value_at(ii))
            }
        };
        let lx = (tx - (lbl.len() as i32 * 3)).clamp(px0, px0 + plot_w as i32 - (lbl.len() as i32 * 6));
        draw_text_5x7(&mut img, lx, py0 + plot_h as i32 + 7, &lbl, [196, 208, 228, 255]);
    }

    // Calibrated colorbar inside vertical plot span + numeric labels
    let bar_x0 = margin_l + plot_w + bar_gap;
    let (lo, hi) = mapper.effective_range();
    for y in 0..plot_h {
        let t = 1.0 - (y as f32 / (plot_h.saturating_sub(1).max(1) as f32));
        let val = lo + t * (hi - lo);
        let col = mapper.map_rgba(val);
        for dx in 0..bar_w {
            img.put_pixel(bar_x0 + dx, margin_t + y, Rgba(col));
        }
    }
    let cb_lbl_x = (bar_x0 + bar_w + 4) as i32;
    draw_text_5x7(&mut img, cb_lbl_x, py0, &format!("{hi:.2}"), [220, 228, 240, 255]);
    draw_text_5x7(
        &mut img,
        cb_lbl_x,
        py0 + (plot_h / 2) as i32 - 3,
        &format!("{:.2}", 0.5 * (lo + hi)),
        [185, 198, 220, 255],
    );
    draw_text_5x7(
        &mut img,
        cb_lbl_x,
        py0 + plot_h as i32 - 7,
        &format!("{lo:.2}"),
        [220, 228, 240, 255],
    );

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;

    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: format!("{:?}", axis),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: lo,
        clip_max: hi,
        colormap: colormap.name().to_string(),
        summary: format!(
            "{:?} index {} ({}x{} samples) rendered with axes + colorbar + {} faults + {} horizons + {} geobodies + {} polygons + {} wells",
            axis,
            index,
            slice.width,
            slice.height,
            faults.iter().filter(|f| f.visible).count(),
            horizons.iter().filter(|h| h.visible).count(),
            geobodies.iter().filter(|g| g.visible).count(),
            polygons.iter().filter(|p| p.visible).count(),
            wells.len()
        ),
    })
}

fn draw_termination_marker(img: &mut RgbaImage, x: i32, y: i32, kind: TerminationKind) {
    match kind {
        TerminationKind::FaultCutoff => {
            draw_diamond(img, x, y, 4, [255, 68, 92, 255]);
        }
        TerminationKind::UnconformityTruncation | TerminationKind::OnlapDownlap => {
            draw_triangle(img, x, y, 4, [255, 196, 48, 255]);
        }
        TerminationKind::StratigraphicPinchout => {
            draw_rect_fill(img, x - 3, y - 3, 6, 6, [56, 226, 245, 255]);
        }
        TerminationKind::BodyContact => {
            draw_disc(img, x, y, 3, [214, 120, 255, 255]);
        }
        _ => {}
    }
}

/// Render a 2D Horizon Attribute / Isopach / Stratal Map PNG probe.
pub fn render_horizon_map_probe_png(
    map: &HorizonAttributeMap,
    wells: &[WellBore],
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let abs_max = map.min.abs().max(map.max.abs()).max(1e-5);
    let preset = if map.symmetric {
        ColormapPreset::SeismicRwb
    } else {
        ColormapPreset::Turbo
    };
    let mapper = ColorMapper {
        preset,
        clip_min: if map.symmetric { -abs_max } else { map.min },
        clip_max: if map.symmetric {
            abs_max
        } else {
            map.max.max(map.min + 1e-5)
        },
        symmetric: map.symmetric,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.0,
    };

    let scale = ((512 / map.n_xl.max(map.n_il).max(1)) as u32).clamp(1, 4);
    let plot_w = (map.n_xl as u32) * scale;
    let plot_h = (map.n_il as u32) * scale;
    let bar_w = 18u32;
    let mut img = RgbaImage::new(plot_w + bar_w + 4, plot_h);

    for il in 0..map.n_il {
        for xl in 0..map.n_xl {
            let v = map.values[il * map.n_xl + xl];
            let col = if v.is_finite() {
                mapper.map_rgba(v)
            } else {
                [14, 18, 26, 255]
            };
            for dy in 0..scale {
                for dx in 0..scale {
                    img.put_pixel(
                        xl as u32 * scale + dx,
                        il as u32 * scale + dy,
                        Rgba(col),
                    );
                }
            }
        }
    }

    draw_grid_overlay(&mut img, plot_w, plot_h);
    for w in wells {
        if let Some(&top) = w.trajectory.first() {
            let px = (top[1] * scale as f32).round() as i32;
            let py = (top[0] * scale as f32).round() as i32;
            draw_disc(&mut img, px, py, 5, [255, 255, 255, 255]);
            draw_disc(&mut img, px, py, 3, [250, 204, 21, 255]);
        }
    }
    draw_colorbar_strip(&mut img, plot_w + 4, bar_w, &mapper);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    let (lo, hi) = mapper.effective_range();
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "HorizonAttributeMap".into(),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: lo,
        clip_max: hi,
        colormap: preset.name().to_string(),
        summary: format!(
            "{} ({} valid cells, min={:.3}, max={:.3}, mean={:.3})",
            map.name, map.valid_count, map.min, map.max, map.mean
        ),
    })
}

/// Render an arbitrary well-to-well composite seismic traverse PNG probe.
pub fn render_well_composite_probe_png(
    store: &dyn VolumeStore,
    wells: &[WellBore],
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let survey = store.survey();
    let mut waypoints: Vec<[f32; 2]> = wells
        .iter()
        .filter_map(|w| w.trajectory.first().map(|p| [p[0], p[1]]))
        .collect();
    if waypoints.len() < 2 {
        waypoints = vec![
            [0.0, 0.0],
            [
                survey.n_il().saturating_sub(1) as f32,
                survey.n_xl().saturating_sub(1) as f32,
            ],
        ];
    }
    let sec = extract_random_line(store, &waypoints);
    let stats = store.stats();
    let clip_b = ColorMapper::recommended_symmetric_clip(stats.rms, stats.p98_abs);
    let mapper = ColorMapper {
        preset: ColormapPreset::PetrelRwb,
        clip_min: -clip_b,
        clip_max: clip_b,
        symmetric: true,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.32,
    };

    let scale_x = ((512 / sec.slice.width.max(1)) as u32).clamp(1, 3);
    let scale_y = ((384 / sec.slice.height.max(1)) as u32).clamp(1, 3);
    let plot_w = (sec.slice.width as u32) * scale_x;
    let plot_h = (sec.slice.height as u32) * scale_y;
    let bar_w = 18u32;
    let mut img = RgbaImage::new(plot_w + bar_w + 4, plot_h);

    for y in 0..plot_h {
        let sy = (y / scale_y) as usize;
        for x in 0..plot_w {
            let sx = (x / scale_x) as usize;
            let v = sec.slice.values[sy * sec.slice.width + sx];
            img.put_pixel(x, y, Rgba(mapper.map_rgba(v)));
        }
    }
    draw_grid_overlay(&mut img, plot_w, plot_h);
    for w in wells {
        let Some(&top) = w.trajectory.first() else {
            continue;
        };
        let best_x = sec
            .trace_coords
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = (a[0] - top[0]).powi(2) + (a[1] - top[1]).powi(2);
                let db = (b[0] - top[0]).powi(2) + (b[1] - top[1]).powi(2);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let px = (best_x as u32 * scale_x).min(plot_w - 1);
        for y in 0..plot_h {
            img.put_pixel(px, y, Rgba([250, 204, 21, 255]));
        }
    }
    draw_colorbar_strip(&mut img, plot_w + 4, bar_w, &mapper);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "WellCompositeSection".into(),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: -clip_b,
        clip_max: clip_b,
        colormap: ColormapPreset::PetrelRwb.name().to_string(),
        summary: format!(
            "Composite traverse across {} wells ({} traces x {} samples)",
            wells.len(),
            sec.slice.width,
            sec.slice.height
        ),
    })
}

/// Render a 2D Rock-Physics Crossplot PNG probe (`x_curve` vs `y_curve`).
pub fn render_crossplot_probe_png(
    wells: &[WellBore],
    x_curve: &str,
    y_curve: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let mut pts = Vec::new();
    for w in wells {
        let Some(cx) = w.logs.iter().find(|l| l.name.eq_ignore_ascii_case(x_curve)) else {
            continue;
        };
        let Some(cy) = w.logs.iter().find(|l| l.name.eq_ignore_ascii_case(y_curve)) else {
            continue;
        };
        let col = [
            (w.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        for i in 0..cx.values.len().min(cy.values.len()) {
            let x = cx.values[i];
            let y = cy.values[i];
            if x.is_finite() && y.is_finite() {
                pts.push((x, y, col));
            }
        }
    }
    let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(x, y, _) in &pts {
        xmin = xmin.min(x);
        xmax = xmax.max(x);
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    if !xmin.is_finite() {
        xmin = 0.0;
        xmax = 1.0;
        ymin = 0.0;
        ymax = 1.0;
    }
    let (w, h) = (512u32, 384u32);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([12, 17, 26, 255]));
    draw_grid_overlay(&mut img, w, h);
    let xs = (xmax - xmin).max(1e-5);
    let ys = (ymax - ymin).max(1e-5);
    for &(x, y, col) in &pts {
        let px = (16.0 + ((x - xmin) / xs) * (w - 32) as f32).round() as i32;
        let py = (16.0 + (1.0 - (y - ymin) / ys) * (h - 32) as f32).round() as i32;
        draw_disc(&mut img, px, py, 2, col);
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "Crossplot".into(),
        width_px: w,
        height_px: h,
        clip_min: xmin,
        clip_max: xmax,
        colormap: "WellColor".into(),
        summary: format!(
            "Crossplot {x_curve} [{xmin:.2}..{xmax:.2}] vs {y_curve} [{ymin:.2}..{ymax:.2}] ({} pts)",
            pts.len()
        ),
    })
}
