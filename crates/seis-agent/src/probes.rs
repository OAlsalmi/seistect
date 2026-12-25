use std::path::Path;

use image::{Rgba, RgbaImage};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis, SurvInfo};
use seis_interp::{
    FaultSurface, Geobody3D, HillshadeConfig, Horizon3D, HorizonAttributeMap, Polygon3D,
    SurfaceMapRenderOptions, TerminationKind, WellBore, compute_horizon_hillshade,
    detect_horizon_closures_with_faults, extract_horizon_contours, intersect_fault_with_horizon,
    percentile_clip_range, render_surface_map_rgba,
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

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn sample_slice_bicubic(vals: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let fx = fx.clamp(0.0, (w - 1) as f32);
    let fy = fy.clamp(0.0, (h - 1) as f32);
    let ix = fx.floor() as isize;
    let iy = fy.floor() as isize;
    let tx = fx - ix as f32;
    let ty = fy - iy as f32;
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;
    let at = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, wm1) as usize;
        let cy = y.clamp(0, hm1) as usize;
        let v = vals[cy * w + cx];
        if v.is_finite() { v } else { 0.0 }
    };
    let mut rows = [0.0f32; 4];
    for j in 0..4 {
        let y = iy + (j as isize - 1);
        rows[j] = catmull_rom(
            at(ix - 1, y),
            at(ix, y),
            at(ix + 1, y),
            at(ix + 2, y),
            tx,
        );
    }
    catmull_rom(rows[0], rows[1], rows[2], rows[3], ty)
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

/// Mixed-case 5x7 glyph bitmap supporting crisp publication legend labels ("Amplitude", "AI (Soft)", "AI (Hard)").
fn glyph_5x7_cased(ch: char) -> [u8; 7] {
    match ch {
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x13, 0x0D],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x08, 0x1E, 0x08, 0x08, 0x08, 0x08],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        't' => [0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        other => glyph_5x7(other),
    }
}

fn draw_text_5x7_scaled(
    img: &mut RgbaImage,
    x0: i32,
    y0: i32,
    text: &str,
    scale: i32,
    bold: bool,
    col: [u8; 4],
) {
    let sc = scale.max(1);
    let step = 6 * sc;
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_5x7_cased(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    let px = cx + rx * sc;
                    let py = y0 + (ry as i32) * sc;
                    draw_rect_fill(img, px, py, sc + i32::from(bold), sc, col);
                }
            }
        }
        cx += step;
    }
}

fn draw_solid_arrow_vertical(
    img: &mut RgbaImage,
    cx: i32,
    top_y: i32,
    height: i32,
    pointing_down: bool,
    col: [u8; 4],
) {
    let h = height.max(8);
    let shaft_w = (h / 5).clamp(2, 4);
    let head_h = (h * 45 / 100).clamp(4, 9);
    let head_hw = (head_h * 80 / 100).clamp(4, 7);
    let bot_y = top_y + h - 1;
    if pointing_down {
        let shaft_h = (h - head_h + 1).max(2);
        draw_rect_fill(img, cx - shaft_w / 2, top_y, shaft_w, shaft_h, col);
        for row in 0..head_h {
            let y = bot_y - row;
            let hw = (row * head_hw) / head_h.max(1);
            draw_rect_fill(img, cx - hw, y, hw * 2 + 1, 1, col);
        }
    } else {
        let shaft_y = top_y + head_h - 1;
        let shaft_h = (h - head_h + 1).max(2);
        draw_rect_fill(img, cx - shaft_w / 2, shaft_y, shaft_w, shaft_h, col);
        for row in 0..head_h {
            let y = top_y + row;
            let hw = (row * head_hw) / head_h.max(1);
            draw_rect_fill(img, cx - hw, y, hw * 2 + 1, 1, col);
        }
    }
}

/// Draw the exact AR standard seismic amplitude & AI polarity reference legend at the bottom-left
/// corner of an exported seismic section PNG.
pub fn draw_amplitude_polarity_legend(
    img: &mut RgbaImage,
    plot_x: i32,
    plot_y: i32,
    plot_w: u32,
    plot_h: u32,
    section_mapper: &ColorMapper,
) {
    if plot_w < 140 || plot_h < 180 {
        return;
    }
    let card_w = 114i32;
    let card_h = 166i32;
    let x0 = plot_x + 8;
    let y0 = plot_y + plot_h as i32 - card_h - 8;
    let white = [255, 255, 255, 255];
    let black = [0, 0, 0, 255];
    let outline_dark = [38, 38, 38, 255];

    // Pure white rectangular card + crisp 2px black border
    draw_rect_fill(img, x0, y0, card_w, card_h, white);
    draw_rect_fill(img, x0, y0, card_w, 2, black);
    draw_rect_fill(img, x0, y0 + card_h - 2, card_w, 2, black);
    draw_rect_fill(img, x0, y0, 2, card_h, black);
    draw_rect_fill(img, x0 + card_w - 2, y0, 2, card_h, black);

    // Bold centered black title "Amplitude"
    let title = "Amplitude";
    let title_scale = 2;
    let title_w = (title.len() as i32) * 6 * title_scale - title_scale;
    let title_x = x0 + ((card_w - title_w) / 2).max(4);
    let title_y = y0 + 7;
    draw_text_5x7_scaled(img, title_x, title_y, title, title_scale, true, black);

    // Tall narrow vertical color bar on left with 2px black border
    let bar_x = x0 + 9;
    let bar_y = y0 + 27;
    let bar_w = 22i32;
    let bar_h = card_h - 36;
    let inner_x = bar_x + 2;
    let inner_y = bar_y + 2;
    let inner_w = (bar_w - 4).max(2);
    let inner_h = (bar_h - 4).max(8);

    let legend_mapper = section_mapper.legend_mapper();
    let (leg_lo, leg_hi) = legend_mapper.effective_range();
    for dy in 0..inner_h {
        let top_frac = dy as f32 / (inner_h - 1).max(1) as f32;
        let val = leg_hi - top_frac * (leg_hi - leg_lo);
        let col = legend_mapper.map_rgba(val);
        draw_rect_fill(img, inner_x, inner_y + dy, inner_w, 1, col);
    }
    draw_rect_fill(img, bar_x, bar_y, bar_w, 2, black);
    draw_rect_fill(img, bar_x, bar_y + bar_h - 2, bar_w, 2, black);
    draw_rect_fill(img, bar_x, bar_y, 2, bar_h, black);
    draw_rect_fill(img, bar_x + bar_w - 2, bar_y, 2, bar_h, black);

    // Solid white (+) in upper warm region and (−) in lower cool region (with crisp dark outline)
    let bar_cx = bar_x + bar_w / 2;
    let plus_cy = inner_y + (inner_h as f32 * 0.13).round() as i32;
    let minus_cy = inner_y + (inner_h as f32 * 0.87).round() as i32;
    let sym_w = 13i32;
    let arm_t = 3i32;
    // (+)
    draw_rect_fill(img, bar_cx - sym_w / 2 - 1, plus_cy - arm_t / 2 - 1, sym_w + 2, arm_t + 2, outline_dark);
    draw_rect_fill(img, bar_cx - arm_t / 2 - 1, plus_cy - sym_w / 2 - 1, arm_t + 2, sym_w + 2, outline_dark);
    draw_rect_fill(img, bar_cx - sym_w / 2, plus_cy - arm_t / 2, sym_w, arm_t, white);
    draw_rect_fill(img, bar_cx - arm_t / 2, plus_cy - sym_w / 2, arm_t, sym_w, white);
    // (−)
    draw_rect_fill(img, bar_cx - sym_w / 2 - 1, minus_cy - arm_t / 2 - 1, sym_w + 2, arm_t + 2, outline_dark);
    draw_rect_fill(img, bar_cx - sym_w / 2, minus_cy - arm_t / 2, sym_w, arm_t, white);

    // Solid black arrows + single-line regular-weight black AI labels
    let pol = section_mapper.polarity();
    let arrow_cx = bar_x + bar_w + 10;
    let arrow_h = 13i32;
    let lbl_x = arrow_cx + 9;
    draw_solid_arrow_vertical(img, arrow_cx, plus_cy - arrow_h / 2, arrow_h, pol.upper_arrow_down(), black);
    draw_text_5x7_scaled(img, lbl_x, plus_cy - 3, pol.upper_ai_text(), 1, false, black);

    draw_solid_arrow_vertical(img, arrow_cx, minus_cy - arrow_h / 2, arrow_h, pol.lower_arrow_down(), black);
    draw_text_5x7_scaled(img, lbl_x, minus_cy - 3, pol.lower_ai_text(), 1, false, black);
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
    render_section_probe_annotated_png_with_polarity(
        store,
        axis,
        index,
        horizons,
        faults,
        geobodies,
        polygons,
        wells,
        colormap,
        symmetric,
        false,
        title_override,
        out_path,
    )
}

/// Detect whether a 2D slice belongs to a discrete integer 3D seismic facies cluster volume
/// (values strictly integer class IDs in `0..=16` plus optional `-1` dead-mute sentinel).
fn is_discrete_facies_slice(values: &[f32], stats_min: f32, stats_max: f32) -> bool {
    if values.is_empty()
        || !stats_min.is_finite()
        || !stats_max.is_finite()
        || stats_min < -1.5
        || stats_max < 1.0
        || stats_max > 16.5
    {
        return false;
    }
    let mut distinct_nonneg_mask = 0u32;
    let mut live_checked = 0usize;
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        let r = v.round();
        if (v - r).abs() > 1e-3 || r < -1.0 || r > 16.0 {
            return false;
        }
        let ri = r as i32;
        if ri >= 0 {
            distinct_nonneg_mask |= 1u32 << (ri as u32);
            live_checked += 1;
        }
    }
    live_checked > 0 && distinct_nonneg_mask.count_ones() >= 2
}

/// High-contrast categorical RGBA color for discrete 3D seismic facies class IDs (`0..=15`)
/// with dark charcoal for `-1` mute zones.
#[inline]
fn discrete_facies_rgba(val: f32) -> [u8; 4] {
    if !val.is_finite() || val < -0.5 {
        return [18, 22, 30, 255];
    }
    const PALETTE: [[u8; 4]; 10] = [
        [45, 76, 166, 255],  // Class 0: deep cobalt (deepest / oldest)
        [34, 158, 178, 255], // Class 1: marine teal
        [72, 188, 108, 255], // Class 2: emerald green
        [238, 198, 52, 255], // Class 3: warm amber/gold
        [235, 114, 52, 255], // Class 4: bright orange
        [204, 58, 98, 255],  // Class 5: crimson/magenta (shallowest / youngest)
        [152, 92, 212, 255], // Class 6: violet
        [106, 216, 232, 255],// Class 7: cyan
        [224, 152, 196, 255],// Class 8: rose
        [176, 214, 78, 255], // Class 9: chartreuse
    ];
    let idx = (val.round().max(0.0) as usize) % PALETTE.len();
    PALETTE[idx]
}

/// Render an annotated 2D seismic section / Z-slice PNG honoring non-destructive SEG polarity
/// (`reverse_polarity == false` -> SEG Reverse default, `true` -> SEG Normal) and placing the
/// exact reference Amplitude legend at the bottom-left corner of every seismic amplitude section.
#[allow(clippy::too_many_arguments)]
pub fn render_section_probe_annotated_png_with_polarity(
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
    reverse_polarity: bool,
    title_override: Option<&str>,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let survey = store.survey();
    let slice = store.read_slice(axis, index);
    let stats = store.stats();
    let discrete_facies = is_discrete_facies_slice(&slice.values, stats.min, stats.max);
    let effective_cmap = if discrete_facies {
        ColormapPreset::Spectrum
    } else {
        colormap
    };
    let effective_sym = if discrete_facies { false } else { symmetric };
    let clip_b = ColorMapper::recommended_symmetric_clip(stats.rms, stats.p98_abs);
    let mapper = ColorMapper {
        preset: effective_cmap,
        clip_min: if discrete_facies {
            0.0
        } else if effective_sym {
            -clip_b
        } else {
            stats.min
        },
        clip_max: if discrete_facies {
            stats.max.max(1.0)
        } else if effective_sym {
            clip_b
        } else {
            stats.max.max(stats.min + 1e-5)
        },
        symmetric: effective_sym,
        reverse: if discrete_facies {
            false
        } else {
            reverse_polarity
        },
        opacity: 1.0,
        gain_softness: if effective_sym && effective_cmap != ColormapPreset::ArStandard {
            0.32
        } else {
            0.0
        },
    };

    // High-resolution publication-grade plot canvas (~1280x760) with Catmull-Rom bicubic
    // amplitude interpolation (matches SeisTect's live GPUI 2D section renderer — zero pixelation!)
    let target_w = 1280.0f32;
    let target_h = if axis == SliceAxis::ZSlice { 880.0f32 } else { 760.0f32 };
    let scale_x = (target_w / slice.width.max(1) as f32).clamp(1.0, 24.0);
    let scale_y = (target_h / slice.height.max(1) as f32).clamp(1.0, 24.0);
    let plot_w = ((slice.width as f32) * scale_x).round().max(1.0) as u32;
    let plot_h = ((slice.height as f32) * scale_y).round().max(1.0) as u32;
    let margin_l = 64u32;
    let margin_t = 34u32;
    let margin_b = 30u32;
    let bar_gap = if effective_sym { 0u32 } else { 12u32 };
    let bar_w = if effective_sym { 0u32 } else { 22u32 };
    let margin_r = if effective_sym { 16u32 } else { 68u32 };
    let total_w = margin_l + plot_w + bar_gap + bar_w + margin_r;
    let total_h = margin_t + plot_h + margin_b;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([15, 19, 28, 255]));
    let px0 = margin_l as i32;
    let py0 = margin_t as i32;
    let clip_rect = (px0, py0, px0 + plot_w as i32, py0 + plot_h as i32);

    // 1. High-resolution Catmull-Rom bicubic seismic / attribute raster (or crisp nearest-neighbor
    // categorical facies palette for discrete integer 3D facies cluster cubes)
    let (sw, sh) = (slice.width, slice.height);
    let use_bicubic = !discrete_facies && sw >= 4 && sh >= 4;
    for y in 0..plot_h {
        let fy = ((y as f32 + 0.5) / scale_y) - 0.5;
        let sy = (fy.round().clamp(0.0, (sh.saturating_sub(1)) as f32)) as usize;
        for x in 0..plot_w {
            let fx = ((x as f32 + 0.5) / scale_x) - 0.5;
            let rgba = if discrete_facies {
                let sx = (fx.round().clamp(0.0, (sw.saturating_sub(1)) as f32)) as usize;
                discrete_facies_rgba(slice.values[sy * sw + sx])
            } else {
                let v = if use_bicubic {
                    sample_slice_bicubic(&slice.values, sw, sh, fx, fy)
                } else {
                    let sx = (fx.round().clamp(0.0, (sw.saturating_sub(1)) as f32)) as usize;
                    slice.values[sy * sw + sx]
                };
                mapper.map_rgba(v)
            };
            img.put_pixel(margin_l + x, margin_t + y, Rgba(rgba));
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
        for [vi, vx, vz] in &gb.voxels {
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
            let rx = px0 + (gx as f32 * scale_x).round() as i32;
            let ry = py0 + (gy as f32 * scale_y).round() as i32;
            draw_rect_fill(
                &mut img,
                rx,
                ry,
                (pw as f32 * scale_x).ceil().max(1.0) as i32,
                (ph as f32 * scale_y).ceil().max(1.0) as i32,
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
            draw_line_thick(&mut img, ax, ay, bx, by, 3, [12, 14, 20, 235], clip_rect);
            draw_line_thick(&mut img, ax, ay, bx, by, 2, col, clip_rect);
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
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 2, [10, 12, 18, 220], clip_rect);
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, col, clip_rect);
                        } else {
                            draw_disc(&mut img, fx.round() as i32, fy.round() as i32, 2, col);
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
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 2, [10, 12, 18, 220], clip_rect);
                            draw_line_thick(&mut img, px_p, py_p, fx, fy, 1, col, clip_rect);
                        } else {
                            draw_disc(&mut img, fx.round() as i32, fy.round() as i32, 2, col);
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
                        let ax = px0 as f32 + w[0][1] * scale_x;
                        let ay = py0 as f32 + w[0][0] * scale_y;
                        let bx = px0 as f32 + w[1][1] * scale_x;
                        let by = py0 as f32 + w[1][0] * scale_y;
                        draw_line_thick(&mut img, ax, ay, bx, by, 2, [10, 12, 18, 225], clip_rect);
                        draw_line_thick(&mut img, ax, ay, bx, by, 1, col, clip_rect);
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

    // 6. Overlay Polygons / Closures on ZSlice (filtered strictly to polygons intersecting this Z depth)
    if axis == SliceAxis::ZSlice {
        let z_tol = (survey.n_z() as f32 * 0.035).clamp(6.0, 45.0);
        let z_lo = index as f32 - z_tol;
        let z_hi = index as f32 + z_tol;
        for poly in polygons.iter().filter(|p| p.visible && p.vertices.len() >= 2) {
            let mut z_min = f32::INFINITY;
            let mut z_max = f32::NEG_INFINITY;
            for v in &poly.vertices {
                if v[2].is_finite() {
                    z_min = z_min.min(v[2]);
                    z_max = z_max.max(v[2]);
                }
            }
            if !z_min.is_finite() || z_max < z_lo || z_min > z_hi {
                continue;
            }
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
                draw_line_thick(&mut img, ax, ay, bx, by, 3, [10, 12, 18, 220], clip_rect);
                draw_line_thick(&mut img, ax, ay, bx, by, 2, col, clip_rect);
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
    draw_text_5x7_scaled(
        &mut img,
        px0,
        10,
        title_override.unwrap_or(&default_title),
        2,
        false,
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

    // Legend: bottom-left AR standard reference legend for seismic amplitude sections,
    // or calibrated numeric colorbar on the right for non-amplitude attributes.
    let (lo, hi) = mapper.effective_range();
    if effective_sym {
        draw_amplitude_polarity_legend(&mut img, px0, py0, plot_w, plot_h, &mapper);
    } else {
        let bar_x0 = margin_l + plot_w + bar_gap;
        for y in 0..plot_h {
            let t = 1.0 - (y as f32 / (plot_h.saturating_sub(1).max(1) as f32));
            let val = lo + t * (hi - lo);
            let col = if discrete_facies {
                discrete_facies_rgba(val.round())
            } else {
                mapper.map_rgba(val)
            };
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
    }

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
        colormap: if discrete_facies {
            "Discrete Facies".to_string()
        } else {
            effective_cmap.name().to_string()
        },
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

/// Styling options for publication-grade cartographic 2D surface / attribute maps
/// (shared between Agent visual probes and desktop high-DPI PNG map exports).
#[derive(Debug, Clone)]
pub struct CartographicMapStyle {
    pub colormap: ColormapPreset,
    pub reverse_colormap: bool,
    pub shaded_relief: bool,
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub relief_strength: f32,
    pub show_contours: bool,
    pub contour_interval_phys: Option<f32>,
    pub banded_contours: bool,
    pub light_contour_ink: bool,
    pub show_faults: bool,
    pub show_closures: bool,
    pub show_wells: bool,
    pub show_graticule: bool,
    pub max_fault_tear_samples: f32,
    pub max_dim: usize,
    pub title_override: Option<String>,
}

impl Default for CartographicMapStyle {
    fn default() -> Self {
        Self {
            colormap: ColormapPreset::PetrelStructure,
            reverse_colormap: true,
            shaded_relief: true,
            sun_azimuth_deg: 315.0,
            sun_elevation_deg: 42.0,
            relief_strength: 0.78,
            show_contours: true,
            contour_interval_phys: None,
            banded_contours: false,
            light_contour_ink: false,
            show_faults: true,
            show_closures: true,
            show_wells: true,
            show_graticule: true,
            max_fault_tear_samples: 5.0,
            max_dim: 768,
            title_override: None,
        }
    }
}

/// Render a publication-grade cartographic 2D Surface / Attribute Map PNG with:
/// - Fault-tear-guarded bilinear upsampling + P2–P98 auto-clip + directional hillshade
/// - Optional GMT/QGIS hypsometric contour bands & dual-stroke Chaikin-smoothed contours + labels
/// - Fault cutoffs with hanging-wall throw ticks + structural closure spill contours & crests
/// - Wellhead pins + names, 5x5 IL/XL graticule, axis ticks, rotated North arrow, physical scale bar & 5-tick colorbar.
#[allow(clippy::too_many_arguments)]
pub fn render_cartographic_surface_map_png(
    map: &HorizonAttributeMap,
    survey: &SurvInfo,
    horizon: Option<&Horizon3D>,
    faults: &[FaultSurface],
    wells: &[WellBore],
    style: &CartographicMapStyle,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let (clip_min, clip_max) = if map.unit.eq_ignore_ascii_case("deg") && map.name.contains("Azimuth") {
        (0.0f32, 360.0f32)
    } else if map.name.contains("Structure") {
        percentile_clip_range(&map.values, 0.005, 0.995, false)
    } else {
        percentile_clip_range(&map.values, 0.02, 0.98, map.symmetric)
    };
    let mapper = ColorMapper {
        preset: style.colormap,
        clip_min,
        clip_max: clip_max.max(clip_min + 1e-5),
        symmetric: map.symmetric,
        reverse: style.reverse_colormap,
        opacity: 1.0,
        gain_softness: if map.symmetric && !map.name.contains("Curvature") {
            0.22
        } else {
            0.0
        },
    };

    let hillshade = if style.shaded_relief
        && let Some(h) = horizon
        && h.n_il == map.n_il
        && h.n_xl == map.n_xl
    {
        Some(compute_horizon_hillshade(
            h,
            survey,
            HillshadeConfig {
                sun_azimuth_deg: style.sun_azimuth_deg,
                sun_elevation_deg: style.sun_elevation_deg,
                relief_strength: style.relief_strength,
                max_fault_tear_samples: style.max_fault_tear_samples,
            },
        ))
    } else {
        None
    };

    let cset_opt = if style.show_contours
        && let Some(h) = horizon
        && h.pick_count() >= 4
    {
        Some(extract_horizon_contours(
            h,
            survey,
            style.contour_interval_phys,
            style.max_fault_tear_samples,
        ))
    } else {
        None
    };

    let banded_step = if style.banded_contours {
        cset_opt
            .as_ref()
            .map(|c| c.interval_phys)
            .or(style.contour_interval_phys)
            .filter(|v| v.is_finite() && *v > 1e-4)
    } else {
        None
    };
    let tear_lim = if map.name.contains("Structure") {
        (style.max_fault_tear_samples.max(1.0) * survey.z.step.abs()).max(1e-3)
    } else {
        ((clip_max - clip_min).abs() * 0.35).max(1e-3)
    };
    let (plot_w, plot_h, raster_rgba) = render_surface_map_rgba(
        map,
        &mapper,
        hillshade.as_deref(),
        SurfaceMapRenderOptions {
            max_dim: style.max_dim.clamp(256, 1536),
            banded_contour_step: banded_step,
            tear_threshold: tear_lim,
            bg_rgba: [13, 17, 24, 255],
        },
    );

    let pad_l = 58u32;
    let pad_t = 36u32;
    let pad_b = 26u32;
    let bar_gap = 12u32;
    let bar_w = 18u32;
    let pad_r = 62u32;
    let total_w = pad_l + plot_w + bar_gap + bar_w + pad_r;
    let total_h = pad_t + plot_h + pad_b;
    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([10, 14, 21, 255]));

    // Copy upsampled shaded-relief raster into plot frame
    for py in 0..plot_h {
        for px in 0..plot_w {
            let off = ((py * plot_w + px) * 4) as usize;
            img.put_pixel(
                pad_l + px,
                pad_t + py,
                Rgba([
                    raster_rgba[off],
                    raster_rgba[off + 1],
                    raster_rgba[off + 2],
                    255,
                ]),
            );
        }
    }

    let clip_rect = (
        pad_l as i32,
        pad_t as i32,
        (pad_l + plot_w) as i32,
        (pad_t + plot_h) as i32,
    );
    let n_il_m1 = map.n_il.saturating_sub(1).max(1) as f32;
    let n_xl_m1 = map.n_xl.saturating_sub(1).max(1) as f32;
    let to_px = |il_f: f32, xl_f: f32| -> (f32, f32) {
        (
            pad_l as f32 + (xl_f / n_xl_m1).clamp(0.0, 1.0) * (plot_w.saturating_sub(1)) as f32,
            pad_t as f32 + (il_f / n_il_m1).clamp(0.0, 1.0) * (plot_h.saturating_sub(1)) as f32,
        )
    };

    // Plot border + subtle 5x5 coordinate graticule
    for x in pad_l..(pad_l + plot_w) {
        img.put_pixel(x, pad_t, Rgba([75, 90, 115, 255]));
        img.put_pixel(x, pad_t + plot_h.saturating_sub(1), Rgba([75, 90, 115, 255]));
    }
    for y in pad_t..(pad_t + plot_h) {
        img.put_pixel(pad_l, y, Rgba([75, 90, 115, 255]));
        img.put_pixel(pad_l + plot_w.saturating_sub(1), y, Rgba([75, 90, 115, 255]));
    }
    if style.show_graticule {
        for k in 1..4 {
            let gx = pad_l + (plot_w * k) / 4;
            let gy = pad_t + (plot_h * k) / 4;
            for y in (pad_t..(pad_t + plot_h)).step_by(3) {
                blend_pixel(&mut img, gx as i32, y as i32, [255, 255, 255, 42]);
            }
            for x in (pad_l..(pad_l + plot_w)).step_by(3) {
                blend_pixel(&mut img, x as i32, gy as i32, [255, 255, 255, 42]);
            }
        }
    }

    // Dual-stroke high-contrast smoothed elevation contours + decluttered elevation labels
    let mut contour_count = 0usize;
    if let Some(ref cset) = cset_opt {
        let (minor_col, major_col, halo_col) = if style.light_contour_ink {
            ([242, 246, 252, 215], [255, 255, 255, 248], [6, 9, 14, 175])
        } else {
            ([10, 14, 22, 215], [5, 7, 12, 248], [255, 255, 255, 185])
        };
        for pl in &cset.polylines {
            if pl.points.len() < 2 {
                continue;
            }
            contour_count += 1;
            let (hr, cr, cc) = if pl.is_major {
                (2, 1, major_col)
            } else {
                (1, 0, minor_col)
            };
            for pair in pl.points.windows(2) {
                let (x0, y0) = to_px(pair[0][0], pair[0][1]);
                let (x1, y1) = to_px(pair[1][0], pair[1][1]);
                draw_line_thick(&mut img, x0, y0, x1, y1, hr, halo_col, clip_rect);
                draw_line_thick(&mut img, x0, y0, x1, y1, cr, cc, clip_rect);
            }
        }
        let mut placed: Vec<(f32, f32)> = Vec::new();
        for lb in &cset.labels {
            let (lx, ly) = to_px(lb.grid_pos[0], lb.grid_pos[1]);
            if lx < pad_l as f32 + 24.0
                || lx > (pad_l + plot_w) as f32 - 42.0
                || ly < pad_t as f32 + 16.0
                || ly > (pad_t + plot_h) as f32 - 16.0
            {
                continue;
            }
            let min_d = if lb.is_major { 48.0 } else { 38.0 };
            if placed.iter().any(|&(px, py)| (px - lx).hypot(py - ly) < min_d) {
                continue;
            }
            placed.push((lx, ly));
            let txt = if lb.is_major {
                &lb.text_with_unit
            } else {
                &lb.text
            };
            let fg = if lb.is_major {
                [248, 250, 252, 255]
            } else {
                [203, 213, 225, 255]
            };
            draw_label_pill(&mut img, lx as i32 - 12, ly as i32 - 4, txt, fg);
            if placed.len() >= 40 {
                break;
            }
        }
    }

    // Structural closures (bold dashed spill contour + crest diamond + relief badge)
    let mut closure_count = 0usize;
    if style.show_closures
        && let Some(h) = horizon
        && h.pick_count() >= 16
    {
        let min_cells = (h.n_il * h.n_xl / 2500).max(16);
        let closures = detect_horizon_closures_with_faults(h, faults, survey, 1.5, min_cells, 6, 1);
        for (poly, st) in &closures {
            if poly.vertices.len() < 3 {
                continue;
            }
            closure_count += 1;
            let n = poly.vertices.len();
            for i in 0..n {
                if i % 2 == 1 {
                    continue; // crisp dashed spill-point contour
                }
                let a = poly.vertices[i];
                let b = poly.vertices[(i + 1) % n];
                let (x0, y0) = to_px(a[0], a[1]);
                let (x1, y1) = to_px(b[0], b[1]);
                draw_line_thick(&mut img, x0, y0, x1, y1, 2, [6, 9, 14, 210], clip_rect);
                draw_line_thick(&mut img, x0, y0, x1, y1, 1, [56, 226, 245, 250], clip_rect);
            }
            let (cx, cy) = to_px(st.focus_grid[0] as f32, st.focus_grid[1] as f32);
            draw_diamond(&mut img, cx as i32, cy as i32, 6, [6, 9, 14, 235]);
            draw_diamond(&mut img, cx as i32, cy as i32, 4, [56, 226, 245, 255]);
            let label_px_w = (st.name.chars().count() as i32) * 6 + 8;
            let max_lx = ((pad_l + plot_w) as i32 - label_px_w - 6).max(pad_l as i32 + 4);
            let lx = (cx as i32 + 7).clamp(pad_l as i32 + 4, max_lx);
            let max_ly = ((pad_t + plot_h) as i32 - 14).max(pad_t as i32 + 4);
            let ly = (cy as i32 - 5).clamp(pad_t as i32 + 4, max_ly);
            draw_label_pill(&mut img, lx, ly, &st.name, [125, 243, 255, 255]);
        }
    }

    // Fault cutoffs + hanging-wall throw ticks along the horizon surface
    let mut fault_count = 0usize;
    if style.show_faults
        && let Some(h) = horizon
    {
        for flt in faults.iter().filter(|f| f.visible) {
            if let Some(cutoff) = intersect_fault_with_horizon(flt, h, survey)
                && cutoff.trace_points.len() >= 2
            {
                fault_count += 1;
                let fc = [
                    (flt.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (flt.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (flt.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    255,
                ];
                let mut accum = 10.0f32;
                for pair in cutoff.trace_points.windows(2) {
                    let (x0, y0) = to_px(pair[0][0], pair[0][1]);
                    let (x1, y1) = to_px(pair[1][0], pair[1][1]);
                    draw_line_thick(&mut img, x0, y0, x1, y1, 2, [6, 8, 14, 210], clip_rect);
                    draw_line_thick(&mut img, x0, y0, x1, y1, 1, fc, clip_rect);
                    let dx = x1 - x0;
                    let dy = y1 - y0;
                    let len = dx.hypot(dy);
                    if len > 1e-3 {
                        let nx = -dy / len;
                        let ny = dx / len;
                        let mut d = accum;
                        while d < len {
                            let f = d / len;
                            let bx = x0 + dx * f;
                            let by = y0 + dy * f;
                            draw_line_thick(
                                &mut img,
                                bx,
                                by,
                                bx + nx * 6.0,
                                by + ny * 6.0,
                                1,
                                fc,
                                clip_rect,
                            );
                            d += 22.0;
                        }
                        accum = d - len;
                    }
                }
            }
        }
    }

    // Wellhead pins & labels
    if style.show_wells {
        for w in wells.iter().filter(|w| w.visible) {
            if let Some(&top) = w.trajectory.first() {
                let (wx, wy) = to_px(top[0], top[1]);
                draw_disc(&mut img, wx as i32, wy as i32, 5, [10, 14, 22, 240]);
                draw_disc(&mut img, wx as i32, wy as i32, 3, [250, 204, 21, 255]);
                let label_px_w = (w.name.chars().count() as i32) * 6 + 8;
                let max_lx = ((pad_l + plot_w) as i32 - label_px_w - 6).max(pad_l as i32 + 4);
                let lx = (wx as i32 + 7).clamp(pad_l as i32 + 4, max_lx);
                let max_ly = ((pad_t + plot_h) as i32 - 14).max(pad_t as i32 + 4);
                let ly = (wy as i32 - 5).clamp(pad_t as i32 + 4, max_ly);
                draw_label_pill(&mut img, lx, ly, &w.name, [254, 240, 138, 255]);
            }
        }
    }

    // Rotated North Arrow (top-right inside plot frame) + Physical Scale Bar (bottom-left)
    if style.show_graticule {
        let ncx = (pad_l + plot_w).saturating_sub(24) as f32;
        let ncy = (pad_t + 26) as f32;
        draw_rect_fill(&mut img, ncx as i32 - 14, ncy as i32 - 18, 28, 34, [9, 13, 20, 215]);
        draw_text_5x7(&mut img, ncx as i32 - 2, ncy as i32 - 15, "N", [248, 250, 252, 255]);
        let az = (-survey.azimuth_deg).to_radians();
        let rot = |dx: f32, dy: f32| -> (f32, f32) {
            (
                ncx + dx * az.cos() - dy * az.sin(),
                ncy + 3.0 + dx * az.sin() + dy * az.cos(),
            )
        };
        let (tx, ty) = rot(0.0, -9.0);
        let (bx, by) = rot(0.0, 9.0);
        let (lx, ly) = rot(-4.5, 4.0);
        let (rx, ry) = rot(4.5, 4.0);
        draw_line_thick(&mut img, bx, by, tx, ty, 1, [248, 250, 252, 255], clip_rect);
        draw_line_thick(&mut img, tx, ty, lx, ly, 1, [248, 250, 252, 255], clip_rect);
        draw_line_thick(&mut img, tx, ty, rx, ry, 1, [248, 250, 252, 255], clip_rect);

        let total_m = n_xl_m1 * (survey.xl_step_meters() as f32);
        let m_per_px = total_m / (plot_w.max(1) as f32);
        let target_m = m_per_px * 96.0;
        let nice = [25.0f32, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 20000.0];
        let scale_m = nice
            .iter()
            .copied()
            .min_by(|a, b| (a - target_m).abs().total_cmp(&(b - target_m).abs()))
            .unwrap_or(1000.0);
        let bar_px = (scale_m / m_per_px).clamp(48.0, 140.0).round() as i32;
        let sb_x = pad_l as i32 + 10;
        let sb_y = (pad_t + plot_h) as i32 - 24;
        let lbl = if scale_m >= 1000.0 {
            format!("{:.0} KM", scale_m / 1000.0)
        } else {
            format!("{:.0} M", scale_m)
        };
        draw_rect_fill(&mut img, sb_x - 4, sb_y - 10, bar_px + 12, 24, [9, 13, 20, 215]);
        draw_text_5x7(&mut img, sb_x, sb_y - 7, "0", [241, 245, 249, 255]);
        draw_text_5x7(
            &mut img,
            sb_x + bar_px - (lbl.len() as i32 * 6).min(bar_px - 10),
            sb_y - 7,
            &lbl,
            [241, 245, 249, 255],
        );
        let seg_w = (bar_px / 4).max(4);
        for si in 0..4 {
            let sc = if si % 2 == 0 {
                [248, 250, 252, 255]
            } else {
                [20, 28, 42, 255]
            };
            draw_rect_fill(&mut img, sb_x + si * seg_w, sb_y + 3, seg_w, 5, sc);
        }
    }

    // Header title block + Axis ticks (XL along top, IL along left)
    let title = style
        .title_override
        .clone()
        .unwrap_or_else(|| format!("{} [{}]", map.name, map.unit));
    draw_text_5x7(&mut img, pad_l as i32, 8, &title, [238, 244, 252, 255]);
    for i in 0..5 {
        let f = i as f32 / 4.0;
        let xl_val = survey.crossline.start as f32 + f * (survey.crossline.stop - survey.crossline.start) as f32;
        let tx = pad_l as i32 + (f * (plot_w.saturating_sub(28)) as f32).round() as i32;
        let lbl = if i == 0 {
            format!("XL {:.0}", xl_val)
        } else {
            format!("{:.0}", xl_val)
        };
        draw_text_5x7(&mut img, tx, 23, &lbl, [160, 175, 198, 255]);

        let il_val = survey.inline.start as f32 + f * (survey.inline.stop - survey.inline.start) as f32;
        let ty = pad_t as i32 + (f * (plot_h.saturating_sub(8)) as f32).round() as i32;
        draw_text_5x7(&mut img, 6, ty, &format!("{:.0}", il_val), [160, 175, 198, 255]);
    }
    draw_text_5x7(&mut img, 6, 23, "IL", [160, 175, 198, 255]);

    // Right 5-tick colorbar with unit label
    let bar_x0 = pad_l + plot_w + bar_gap;
    let (lo, hi) = mapper.effective_range();
    for py in 0..plot_h {
        let t = 1.0 - (py as f32 / plot_h.saturating_sub(1).max(1) as f32);
        let raw_v = lo + t * (hi - lo);
        let v = if let Some(dz) = banded_step {
            (raw_v / dz).floor() * dz + 0.5 * dz
        } else {
            raw_v
        };
        let col = mapper.map_rgba(v);
        for dx in 0..bar_w {
            img.put_pixel(bar_x0 + dx, pad_t + py, Rgba(col));
        }
    }
    draw_text_5x7(&mut img, bar_x0 as i32, 23, &map.unit, [200, 212, 232, 255]);
    for ti in 0..5 {
        let f = 1.0 - (ti as f32 / 4.0);
        let tv = lo + f * (hi - lo);
        let ty = pad_t as i32 + ((ti as f32 / 4.0) * (plot_h.saturating_sub(8)) as f32).round() as i32;
        let txt = if tv.abs() >= 100.0 {
            format!("{:.0}", tv)
        } else {
            format!("{:.1}", tv)
        };
        draw_text_5x7(&mut img, (bar_x0 + bar_w + 5) as i32, ty, &txt, [215, 224, 238, 255]);
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;

    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "CartographicSurfaceMap".into(),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: lo,
        clip_max: hi,
        colormap: mapper.preset.name().to_string(),
        summary: format!(
            "{} ({} valid cells, [{:.1}..{:.1} {}], shaded={}, {} contours, {} faults, {} closures)",
            map.name,
            map.valid_count,
            map.min,
            map.max,
            map.unit,
            style.shaded_relief,
            contour_count,
            fault_count,
            closure_count
        ),
    })
}

/// Render a 2D Horizon Attribute / Isopach / Stratal Map PNG probe (upgraded with P2–P98 clip & smooth upsampling).
pub fn render_horizon_map_probe_png(
    map: &HorizonAttributeMap,
    wells: &[WellBore],
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let (clip_min, clip_max) = percentile_clip_range(&map.values, 0.02, 0.98, map.symmetric);
    let preset = if map.symmetric {
        ColormapPreset::SeismicRwb
    } else {
        ColormapPreset::Roma
    };
    let mapper = ColorMapper {
        preset,
        clip_min,
        clip_max: clip_max.max(clip_min + 1e-5),
        symmetric: map.symmetric,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.0,
    };

    let (plot_w, plot_h, raster_rgba) = render_surface_map_rgba(
        map,
        &mapper,
        None,
        SurfaceMapRenderOptions {
            max_dim: 640,
            banded_contour_step: None,
            tear_threshold: ((clip_max - clip_min).abs() * 0.35).max(1e-3),
            bg_rgba: [14, 18, 26, 255],
        },
    );
    let bar_w = 18u32;
    let mut img = RgbaImage::new(plot_w + bar_w + 4, plot_h);
    for py in 0..plot_h {
        for px in 0..plot_w {
            let off = ((py * plot_w + px) * 4) as usize;
            img.put_pixel(
                px,
                py,
                Rgba([
                    raster_rgba[off],
                    raster_rgba[off + 1],
                    raster_rgba[off + 2],
                    255,
                ]),
            );
        }
    }

    draw_grid_overlay(&mut img, plot_w, plot_h);
    let sx = (plot_w.saturating_sub(1) as f32) / map.n_xl.saturating_sub(1).max(1) as f32;
    let sy = (plot_h.saturating_sub(1) as f32) / map.n_il.saturating_sub(1).max(1) as f32;
    for w in wells {
        if let Some(&top) = w.trajectory.first() {
            let px = (top[1] * sx).round() as i32;
            let py = (top[0] * sy).round() as i32;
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

/// Render an annotated arbitrary `A — A'` cross-section PNG probe along arbitrary `(il, xl)`
/// waypoints with draped horizons, `A` / `A'` end labels, and colorbar.
#[allow(clippy::too_many_arguments)]
pub fn render_arbitrary_line_probe_png(
    store: &dyn VolumeStore,
    waypoints: &[[f32; 2]],
    horizons: &[Horizon3D],
    colormap: ColormapPreset,
    symmetric: bool,
    label: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    render_arbitrary_line_probe_png_with_polarity(
        store, waypoints, horizons, colormap, symmetric, false, label, out_path,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_arbitrary_line_probe_png_with_polarity(
    store: &dyn VolumeStore,
    waypoints: &[[f32; 2]],
    horizons: &[Horizon3D],
    colormap: ColormapPreset,
    symmetric: bool,
    reverse_polarity: bool,
    label: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    if waypoints.len() < 2 {
        return Err("Arbitrary line requires at least 2 [il, xl] waypoints".into());
    }
    let survey = store.survey();
    let sec = extract_random_line(store, waypoints);
    let w = sec.slice.width.max(1);
    let h = sec.slice.height.max(1);
    let (lo, hi) = percentile_clip_range(&sec.slice.values, 0.02, 0.98, symmetric);
    let mapper = ColorMapper {
        preset: colormap,
        clip_min: lo,
        clip_max: hi.max(lo + 1e-5),
        symmetric,
        reverse: reverse_polarity,
        opacity: 1.0,
        gain_softness: if symmetric && colormap != ColormapPreset::ArStandard {
            0.28
        } else {
            0.0
        },
    };

    let pad_l = 52u32;
    let pad_t = 34u32;
    let pad_b = 20u32;
    let bar_gap = if symmetric { 0u32 } else { 10u32 };
    let bar_w = if symmetric { 0u32 } else { 16u32 };
    let pad_r = if symmetric { 12u32 } else { 54u32 };
    let plot_w = (w as u32).clamp(320, 768);
    let plot_h = (h as u32).clamp(240, 512);
    let mut img = RgbaImage::from_pixel(
        pad_l + plot_w + bar_gap + bar_w + pad_r,
        pad_t + plot_h + pad_b,
        Rgba([10, 14, 21, 255]),
    );
    for py in 0..plot_h {
        let z = ((py as f32 / plot_h.saturating_sub(1).max(1) as f32) * (h - 1) as f32).round()
            as usize;
        for px in 0..plot_w {
            let x = ((px as f32 / plot_w.saturating_sub(1).max(1) as f32) * (w - 1) as f32).round()
                as usize;
            let v = sec.slice.values[z * w + x];
            img.put_pixel(pad_l + px, pad_t + py, Rgba(mapper.map_rgba(v)));
        }
    }

    let clip_rect = (
        pad_l as i32,
        pad_t as i32,
        (pad_l + plot_w) as i32,
        (pad_t + plot_h) as i32,
    );
    let n_z_m1 = (survey.n_z().saturating_sub(1).max(1)) as f32;
    let n_trc_m1 = (sec.trace_coords.len().saturating_sub(1).max(1)) as f32;

    // Drape visible horizons along the exact arbitrary trace path
    for hor in horizons.iter().filter(|h| h.visible) {
        let hcol = [
            (hor.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (hor.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (hor.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ];
        let mut prev: Option<(f32, f32)> = None;
        for (ti, &[il_f, xl_f]) in sec.trace_coords.iter().enumerate() {
            let il = (il_f.round().max(0.0) as usize).min(hor.n_il.saturating_sub(1));
            let xl = (xl_f.round().max(0.0) as usize).min(hor.n_xl.saturating_sub(1));
            if let Some(zf) = hor.get(il, xl) {
                let px = pad_l as f32 + (ti as f32 / n_trc_m1) * (plot_w.saturating_sub(1)) as f32;
                let py = pad_t as f32 + (zf / n_z_m1).clamp(0.0, 1.0) * (plot_h.saturating_sub(1)) as f32;
                if let Some((lx, ly)) = prev
                    && (py - ly).abs() < plot_h as f32 * 0.08
                {
                    draw_line_thick(&mut img, lx, ly, px, py, 2, [6, 9, 14, 210], clip_rect);
                    draw_line_thick(&mut img, lx, ly, px, py, 1, hcol, clip_rect);
                }
                prev = Some((px, py));
            } else {
                prev = None;
            }
        }
    }

    draw_text_5x7(&mut img, pad_l as i32, 8, &format!("ARBITRARY SECTION {label} ({} TRC)", w), [238, 244, 252, 255]);
    draw_label_pill(&mut img, pad_l as i32 + 4, 21, "A", [125, 211, 252, 255]);
    draw_label_pill(&mut img, (pad_l + plot_w) as i32 - 18, 21, "A'", [125, 211, 252, 255]);
    for i in 0..5 {
        let f = i as f32 / 4.0;
        let zv = survey.z.start + f * (survey.z.stop() - survey.z.start);
        let ty = pad_t as i32 + (f * plot_h.saturating_sub(8) as f32).round() as i32;
        draw_text_5x7(&mut img, 4, ty, &format!("{zv:.0}"), [160, 175, 198, 255]);
    }
    if symmetric {
        draw_amplitude_polarity_legend(&mut img, pad_l as i32, pad_t as i32, plot_w, plot_h, &mapper);
    } else {
        let bar_x0 = pad_l + plot_w + bar_gap;
        for py in 0..plot_h {
            let t = 1.0 - (py as f32 / plot_h.saturating_sub(1).max(1) as f32);
            let val = lo + t * (hi - lo);
            let col = mapper.map_rgba(val);
            for dx in 0..bar_w {
                img.put_pixel(bar_x0 + dx, pad_t + py, Rgba(col));
            }
        }
    }
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "ArbitraryLine".into(),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: lo,
        clip_max: hi,
        colormap: colormap.name().to_string(),
        summary: format!(
            "Arbitrary section {label} ({} waypoints, {} traces)",
            waypoints.len(),
            w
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
        preset: ColormapPreset::ArStandard,
        clip_min: -clip_b,
        clip_max: clip_b,
        symmetric: true,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.0,
    };

    let scale_x = ((512 / sec.slice.width.max(1)) as u32).clamp(1, 3);
    let scale_y = ((384 / sec.slice.height.max(1)) as u32).clamp(1, 3);
    let plot_w = (sec.slice.width as u32) * scale_x;
    let plot_h = (sec.slice.height as u32) * scale_y;
    let mut img = RgbaImage::new(plot_w, plot_h);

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
    draw_amplitude_polarity_legend(&mut img, 0, 0, plot_w, plot_h, &mapper);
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
        colormap: ColormapPreset::ArStandard.name().to_string(),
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

/// Render a 3-panel **Before | After | Difference (After - Before)** visual QC comparison PNG
/// for evaluating agent-authored Mojo kernels or fused `OperatorDag` slice previews before baking
/// multi-GB volumes.
#[allow(clippy::too_many_arguments)]
pub fn render_before_after_probe_png(
    before_vals: &[f32],
    after_vals: &[f32],
    src_w: usize,
    src_h: usize,
    after_colormap: ColormapPreset,
    after_symmetric: bool,
    title: &str,
    subtitle: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    if src_w == 0 || src_h == 0 || before_vals.len() != src_w * src_h || after_vals.len() != src_w * src_h {
        return Err("render_before_after_probe_png: slice dimensions mismatch".into());
    }

    let diff_vals: Vec<f32> = before_vals
        .iter()
        .zip(after_vals.iter())
        .map(|(&b, &a)| {
            if b.is_finite() && a.is_finite() {
                a - b
            } else {
                0.0
            }
        })
        .collect();

    let clip_range = |vals: &[f32], sym: bool| -> (f32, f32) {
        let mut finite: Vec<f32> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return (-1.0, 1.0);
        }
        if sym {
            for v in &mut finite {
                *v = v.abs();
            }
            finite.sort_by(|a, b| a.total_cmp(b));
            let hi = finite[((finite.len() as f32 * 0.985) as usize).min(finite.len() - 1)].max(1e-5);
            (-hi, hi)
        } else {
            finite.sort_by(|a, b| a.total_cmp(b));
            let lo = finite[((finite.len() as f32 * 0.015) as usize).min(finite.len() - 1)];
            let hi = finite[((finite.len() as f32 * 0.985) as usize).min(finite.len() - 1)];
            if (hi - lo).abs() < 1e-6 {
                (lo - 0.5, hi + 0.5)
            } else {
                (lo, hi)
            }
        }
    };

    let (b_lo, b_hi) = clip_range(before_vals, true);
    let (a_lo, a_hi) = clip_range(after_vals, after_symmetric);
    let (d_lo, d_hi) = clip_range(&diff_vals, true);

    let b_mapper = ColorMapper {
        preset: ColormapPreset::SeismicRwb,
        clip_min: b_lo,
        clip_max: b_hi,
        symmetric: true,
        ..ColorMapper::default()
    };
    let a_mapper = ColorMapper {
        preset: after_colormap,
        clip_min: a_lo,
        clip_max: a_hi,
        symmetric: after_symmetric,
        ..ColorMapper::default()
    };
    let d_mapper = ColorMapper {
        preset: ColormapPreset::SeismicRwb,
        clip_min: d_lo,
        clip_max: d_hi,
        symmetric: true,
        ..ColorMapper::default()
    };

    let header_h = 46u32;
    let label_h = 22u32;
    let panel_w = 420u32;
    let panel_h = 360u32;
    let gap = 12u32;
    let pad = 14u32;
    let total_w = pad * 2 + panel_w * 3 + gap * 2;
    let total_h = header_h + label_h + panel_h + pad;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([13, 17, 25, 255]));
    draw_text_5x7_scaled(
        &mut img,
        pad as i32,
        8,
        &title.to_ascii_uppercase(),
        2,
        true,
        [235, 242, 255, 255],
    );
    draw_text_5x7(
        &mut img,
        pad as i32,
        28,
        &subtitle.to_ascii_uppercase(),
        [156, 176, 206, 255],
    );

    let panels: [(&str, &[f32], &ColorMapper); 3] = [
        ("BEFORE (INPUT)", before_vals, &b_mapper),
        ("AFTER (KERNEL / DAG OUTPUT)", after_vals, &a_mapper),
        ("DIFFERENCE (AFTER - BEFORE)", &diff_vals, &d_mapper),
    ];

    for (pi, (lbl, vals, mapper)) in panels.iter().enumerate() {
        let x0 = pad + pi as u32 * (panel_w + gap);
        let y0 = header_h + label_h;
        draw_text_5x7(&mut img, x0 as i32 + 2, header_h as i32 + 6, lbl, [198, 214, 238, 255]);

        let plot_w = panel_w - 14;
        for py in 0..panel_h {
            let fy = (py as f32 / (panel_h.saturating_sub(1).max(1) as f32))
                * (src_h.saturating_sub(1) as f32);
            for px in 0..plot_w {
                let fx = (px as f32 / (plot_w.saturating_sub(1).max(1) as f32))
                    * (src_w.saturating_sub(1) as f32);
                let v = sample_slice_bicubic(vals, src_w, src_h, fx, fy);
                let col = mapper.map_rgba(v);
                img.put_pixel(x0 + px, y0 + py, Rgba(col));
            }
        }
        // Per-panel slim colorbar strip on the right edge
        let cb_x = x0 + plot_w + 2;
        let (lo, hi) = mapper.effective_range();
        for py in 0..panel_h {
            let t = 1.0 - (py as f32 / (panel_h.saturating_sub(1).max(1) as f32));
            let col = mapper.map_rgba(lo + t * (hi - lo));
            for dx in 0..10u32 {
                if cb_x + dx < total_w {
                    img.put_pixel(cb_x + dx, y0 + py, Rgba(col));
                }
            }
        }
        // Subtle panel frame border
        let border = Rgba([62, 76, 98, 255]);
        for px in x0..(x0 + plot_w) {
            img.put_pixel(px, y0, border);
            img.put_pixel(px, y0 + panel_h - 1, border);
        }
        for py in y0..(y0 + panel_h) {
            img.put_pixel(x0, py, border);
            img.put_pixel(x0 + plot_w - 1, py, border);
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;

    let rms_of = |s: &[f32]| -> f32 {
        let mut sum = 0.0f64;
        let mut n = 0usize;
        for &v in s {
            if v.is_finite() {
                sum += (v as f64) * (v as f64);
                n += 1;
            }
        }
        if n > 0 { (sum / n as f64).sqrt() as f32 } else { 0.0 }
    };
    let rms_b = rms_of(before_vals);
    let rms_a = rms_of(after_vals);
    let rms_d = rms_of(&diff_vals);
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "BeforeAfterComparison".into(),
        width_px: total_w,
        height_px: total_h,
        clip_min: a_lo,
        clip_max: a_hi,
        colormap: format!("{after_colormap:?}"),
        summary: format!(
            "Before/After Comparison ({src_w}x{src_h}): RMS before={rms_b:.4}, after={rms_a:.4}, diff={rms_d:.4}"
        ),
    })
}

/// Configuration for rendering a hardware-accelerated 3D scene probe PNG (`kind = "3d_scene"`).
#[derive(Debug, Clone, Default)]
pub struct Scene3dProbeOptions {
    /// Curated 3D visibility preset: `"clean"`, `"structural"`, `"stratigraphic"`, `"traps"`, `"all"`.
    pub preset: String,
    /// Camera preset: `"iso"`, `"oblique"`, `"top"`, `"front"`, `"interps_only"`.
    pub view: String,
    pub yaw_deg: Option<f32>,
    pub pitch_deg: Option<f32>,
    pub distance: Option<f32>,
    pub slice_indices: Option<[usize; 3]>,
    pub show_slices: Option<bool>,
    pub horizon_opacity: Option<f32>,
    pub polygon_style: Option<String>,
    pub show_horizon_diff: Option<String>,
    pub agent_scan_roi: Option<([usize; 3], [usize; 3])>,
    pub width: u32,
    pub height: u32,
}

/// Render a hardware-accelerated 4x MSAA HDR 3D workstation scene snapshot PNG directly via
/// `seis_render::HeadlessSeismicRenderer` so autonomous MCP agents get real 3D eyes on their
/// interpretations (including Fresnel glass horizons, sleek 3D perimeter tubes, blueprint draft
/// styling for Proposed structures, and signed ΔZ horizon diff overlays).
#[allow(clippy::too_many_arguments)]
pub fn render_3d_scene_probe_png(
    store: &dyn VolumeStore,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    geobodies: &[Geobody3D],
    polygons: &[Polygon3D],
    wells: &[WellBore],
    structures: &[seis_interp::GeologicalStructure],
    opts: &Scene3dProbeOptions,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    use seis_interp::{
        HighlightState, InterpMeshCache, MeshBuildOptions, PolygonStyle3D, SurfaceKind,
    };
    use seis_render::{
        HeadlessSeismicRenderer, LineVertex, MeshVertex, OrbitCamera, RenderFrameParams,
        VolumeRenderParams,
    };

    let survey = store.survey().clone();
    let [il_idx, xl_idx, z_idx] = opts.slice_indices.unwrap_or([
        survey.n_il() / 2,
        survey.n_xl() / 2,
        survey.n_z() / 2,
    ]);
    let il_idx = il_idx.min(survey.n_il().saturating_sub(1));
    let xl_idx = xl_idx.min(survey.n_xl().saturating_sub(1));
    let z_idx = z_idx.min(survey.n_z().saturating_sub(1));
    let z_exag = 1.0f32;

    let mut renderer = HeadlessSeismicRenderer::new()?;
    let il_slice = store.read_slice(SliceAxis::Inline, il_idx);
    let xl_slice = store.read_slice(SliceAxis::Crossline, xl_idx);
    let z_slice = store.read_slice(SliceAxis::ZSlice, z_idx);

    let stats = store.stats();
    let clip = if stats.p98_abs.is_finite() && stats.p98_abs > 1e-6 {
        stats.p98_abs
    } else {
        1.0
    };
    let primary_mapper = ColorMapper {
        preset: ColormapPreset::SeismicRwb,
        clip_min: -clip,
        clip_max: clip,
        symmetric: true,
        reverse: false,
        opacity: 1.0,
        gain_softness: 0.25,
    };
    let overlay_mapper = ColorMapper {
        preset: ColormapPreset::Turbo,
        clip_min: 0.0,
        clip_max: 1.0,
        symmetric: false,
        reverse: false,
        opacity: 0.55,
        gain_softness: 0.0,
    };
    renderer.update_luts(&primary_mapper, &overlay_mapper);
    renderer.upload_slice(SliceAxis::Inline, &il_slice, None);
    renderer.upload_slice(SliceAxis::Crossline, &xl_slice, None);
    renderer.upload_slice(SliceAxis::ZSlice, &z_slice, None);
    renderer.update_geometry(&survey, il_idx, xl_idx, z_idx, z_exag);

    let preset_lc = if opts.preset.trim().is_empty() {
        "clean".to_string()
    } else {
        opts.preset.trim().to_ascii_lowercase()
    };
    let view_lc = if opts.view.trim().is_empty() {
        "iso".to_string()
    } else {
        opts.view.trim().to_ascii_lowercase()
    };

    // Volume-agnostic curated 3D visibility matching SeisTect's Clean / Struct / Strat / Traps / All presets.
    let mut hor_vis: Vec<Horizon3D> = horizons.to_vec();
    let mut flt_vis: Vec<FaultSurface> = faults.to_vec();
    let mut gb_vis: Vec<Geobody3D> = geobodies.to_vec();
    let mut poly_vis: Vec<Polygon3D> = polygons.to_vec();
    let mut st_vis: Vec<seis_interp::GeologicalStructure> = structures.to_vec();

    let (default_hor_op, default_poly_style, default_show_slices) = match preset_lc.as_str() {
        "structural" | "struct" => {
            let last_h = hor_vis.len().saturating_sub(1);
            for (i, h) in hor_vis.iter_mut().enumerate() {
                let is_unc = matches!(h.surface_kind, SurfaceKind::ErosionalUnconformity | SurfaceKind::OnlapBase);
                h.visible = is_unc || i == 0 || i == last_h;
            }
            for f in &mut flt_vis {
                f.visible = true;
            }
            for g in &mut gb_vis {
                let n = g.name.to_ascii_lowercase();
                g.visible = n.contains("salt") || n.contains("chimney");
            }
            for p in &mut poly_vis {
                p.visible = p.category.to_ascii_lowercase().contains("heave")
                    || p.category.to_ascii_lowercase().contains("fault");
            }
            (0.62f32, PolygonStyle3D::Outline, true)
        }
        "stratigraphic" | "strat" => {
            for h in &mut hor_vis {
                h.visible = true;
            }
            for f in &mut flt_vis {
                f.visible = false;
            }
            for g in &mut gb_vis {
                let n = g.name.to_ascii_lowercase();
                g.visible = n.contains("channel") || n.contains("mound") || n.contains("mtc");
            }
            for p in &mut poly_vis {
                let c = p.category.to_ascii_lowercase();
                p.visible = c.contains("channel") || !p.closed;
            }
            (0.64f32, PolygonStyle3D::SubtleTint, true)
        }
        "traps" | "prospects" => {
            for (i, h) in hor_vis.iter_mut().enumerate() {
                let is_unc = matches!(h.surface_kind, SurfaceKind::ErosionalUnconformity | SurfaceKind::OnlapBase);
                h.visible = is_unc || i == 0;
            }
            for f in &mut flt_vis {
                f.visible = true;
            }
            for g in &mut gb_vis {
                g.visible = true;
            }
            for p in &mut poly_vis {
                p.visible = true;
            }
            (0.48f32, PolygonStyle3D::SubtleTint, false)
        }
        "all" => {
            for h in &mut hor_vis {
                h.visible = true;
            }
            for f in &mut flt_vis {
                f.visible = true;
            }
            for g in &mut gb_vis {
                g.visible = true;
            }
            for p in &mut poly_vis {
                p.visible = true;
            }
            (0.58f32, PolygonStyle3D::SubtleTint, true)
        }
        _ => {
            // "clean": all faults, up to 4 representative horizons (all unconformities + evenly spaced),
            // primary non-MTC geobodies, open thalwegs & manual/custom polygons.
            let mut keep_h = vec![false; hor_vis.len()];
            let mut kept = 0usize;
            for (i, h) in hor_vis.iter().enumerate() {
                if matches!(h.surface_kind, SurfaceKind::ErosionalUnconformity | SurfaceKind::OnlapBase)
                    || opts
                        .show_horizon_diff
                        .as_deref()
                        .is_some_and(|t| t == "*" || t.eq_ignore_ascii_case(&h.name))
                {
                    keep_h[i] = true;
                    kept += 1;
                }
            }
            let target_h = hor_vis.len().min(4);
            if kept < target_h && !hor_vis.is_empty() {
                let need = target_h - kept;
                for k in 0..need {
                    let idx = if need == 1 {
                        hor_vis.len() / 2
                    } else {
                        (k * (hor_vis.len() - 1)) / (need - 1)
                    };
                    if !keep_h[idx] {
                        keep_h[idx] = true;
                    }
                }
            }
            for (i, h) in hor_vis.iter_mut().enumerate() {
                h.visible = keep_h[i];
            }
            for f in &mut flt_vis {
                f.visible = true;
            }
            for g in &mut gb_vis {
                let n = g.name.to_ascii_lowercase();
                g.visible = !n.contains("mtc") && !n.contains("slump");
            }
            for p in &mut poly_vis {
                let c = p.category.to_ascii_lowercase();
                p.visible = !p.closed
                    || (!c.contains("heave") && !c.contains("closure") && !c.contains("mtc"));
            }
            (0.58f32, PolygonStyle3D::SubtleTint, true)
        }
    };
    for st in &mut st_vis {
        st.visible = true;
    }

    let poly_style = match opts
        .polygon_style
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("outline" | "rim") => PolygonStyle3D::Outline,
        Some("filled" | "fill") => PolygonStyle3D::Filled,
        Some("subtle_tint" | "tint") => PolygonStyle3D::SubtleTint,
        _ => default_poly_style,
    };
    let hor_op = opts.horizon_opacity.unwrap_or(default_hor_op).clamp(0.18, 1.0);
    let show_slices = opts
        .show_slices
        .unwrap_or(default_show_slices && view_lc != "interps_only");

    let mut cam = OrbitCamera::default();
    match view_lc.as_str() {
        "oblique" | "closeup" => {
            cam.yaw = 1.15;
            cam.pitch = 0.24;
            cam.distance = 1.78;
        }
        "top" | "map" => {
            cam.yaw = 0.0;
            cam.pitch = 1.48;
            cam.distance = 2.05;
        }
        "front" | "section" => {
            cam.yaw = 0.02;
            cam.pitch = 0.08;
            cam.distance = 1.95;
        }
        "interps_only" => {
            cam.yaw = 0.62;
            cam.pitch = 0.42;
            cam.distance = 2.10;
        }
        _ => {
            cam.reset_isometric();
        }
    }
    if let Some(y) = opts.yaw_deg {
        cam.yaw = y.to_radians();
    }
    if let Some(p) = opts.pitch_deg {
        cam.pitch = p.to_radians().clamp(-1.5, 1.5);
    }
    if let Some(d) = opts.distance {
        cam.distance = d.clamp(0.6, 8.0);
    }

    let mut mesh_cache = InterpMeshCache::default();
    let highlight = HighlightState::default();
    let geom = mesh_cache.build_studio_geometry(
        &survey,
        z_exag,
        &hor_vis,
        5.5,
        &flt_vis,
        wells,
        &[],
        &gb_vis,
        &poly_vis,
        None,
        &st_vis,
        &highlight,
        MeshBuildOptions {
            active_slices: None,
            show_slice_intersections: false,
            show_well_log_ribbons: !wells.is_empty(),
            agent_scan_roi: opts.agent_scan_roi,
            polygon_style_3d: poly_style,
            horizon_opacity: hor_op,
            show_roi_brackets: false,
            show_horizon_diff: opts.show_horizon_diff.clone(),
        },
    );

    let r_mesh: Vec<MeshVertex> = geom
        .mesh_vertices
        .iter()
        .map(|v| MeshVertex {
            pos: v.pos,
            normal: v.normal,
            color: v.color,
        })
        .collect();
    let r_lines: Vec<LineVertex> = geom
        .line_vertices
        .iter()
        .map(|v| LineVertex {
            pos: v.pos,
            color: v.color,
        })
        .collect();
    renderer.upload_interp_geometry(&r_mesh, &geom.mesh_indices, &r_lines);

    if show_slices {
        let slice_geom = mesh_cache.build_slice_intersections(
            &survey,
            z_exag,
            &hor_vis,
            &flt_vis,
            &gb_vis,
            5.5,
            [il_idx, xl_idx, z_idx],
            [true, true, false],
        );
        let slice_mv: Vec<MeshVertex> = slice_geom
            .mesh_vertices
            .iter()
            .map(|v| MeshVertex {
                pos: v.pos,
                normal: v.normal,
                color: v.color,
            })
            .collect();
        let slice_lv: Vec<LineVertex> = slice_geom
            .line_vertices
            .iter()
            .map(|v| LineVertex {
                pos: v.pos,
                color: v.color,
            })
            .collect();
        renderer.upload_slice_interp_geometry(&slice_mv, &slice_geom.mesh_indices, &slice_lv);
    } else {
        renderer.upload_slice_interp_geometry(&[], &[], &[]);
    }

    let h_ext = survey.scene_half_extents(z_exag);
    let z_span = (survey.z.stop() - survey.z.start).abs().max(1e-3);
    let minor_step = (z_span / 25.0).max(1.0);
    let contour_spacing_world_y = (minor_step / z_span) * (2.0 * h_ext.y);
    let contour_origin_world_y = h_ext.y + (survey.z.start / z_span) * (2.0 * h_ext.y);

    let width = if opts.width >= 320 { opts.width } else { 1280 };
    let height = if opts.height >= 240 { opts.height } else { 800 };
    let params = RenderFrameParams {
        camera: cam,
        show_inline: show_slices,
        show_crossline: show_slices,
        show_zslice: false,
        show_bbox: true,
        smooth_interp: true,
        highlighted_slice: None,
        highlighted_extra_slice: None,
        primary_mapper,
        overlay_mapper,
        overlay_enabled: false,
        volume: VolumeRenderParams {
            survey_half: h_ext,
            ..Default::default()
        },
        show_horizon_contours: true,
        contour_opacity: 0.48,
        contour_spacing_world_y,
        contour_origin_world_y,
        background: [0.05, 0.06, 0.09],
    };
    let (rw, rh, mut bgra, _ms) = renderer.render_bgra(width, height, &params);
    for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    let mut img = RgbaImage::from_raw(rw, rh, bgra)
        .ok_or_else(|| "Failed to convert 3D rendered RGBA buffer into image".to_string())?;

    // Stamp clean dark translucent top HUD caption banner.
    for py in 0..34u32.min(height) {
        for px in 0..width {
            blend_pixel(&mut img, px as i32, py as i32, [10, 14, 22, 185]);
        }
    }
    let vis_h = hor_vis.iter().filter(|h| h.visible).count();
    let vis_f = flt_vis.iter().filter(|f| f.visible).count();
    let vis_g = gb_vis.iter().filter(|g| g.visible).count();
    let vis_p = poly_vis.iter().filter(|p| p.visible).count();
    let banner = format!(
        "3D SCENE PROBE | PRESET={} | VIEW={} | {} HOR | {} FLT | {} BODY | {} POLY{}",
        preset_lc.to_ascii_uppercase(),
        view_lc.to_ascii_uppercase(),
        vis_h,
        vis_f,
        vis_g,
        vis_p,
        if opts.show_horizon_diff.is_some() {
            " | DZ DIFF ACTIVE"
        } else {
            ""
        }
    );
    draw_text_5x7(&mut img, 12, 12, &banner, [226, 236, 250, 255]);

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;

    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "3DScene".into(),
        width_px: width,
        height_px: height,
        clip_min: -clip,
        clip_max: clip,
        colormap: format!("3D:{preset_lc}/{view_lc}"),
        summary: format!(
            "3D Scene Probe ({width}x{height}, preset={preset_lc}, view={view_lc}): {vis_h} horizons, {vis_f} faults, {vis_g} geobodies, {vis_p} polygons, slices={show_slices}"
        ),
    })
}

/// Render a 3-panel **Before Horizon | After Horizon | Signed ΔZ Diff (After - Before)** 2D map PNG
/// for visually verifying any horizon edit, Mojo 2D filter, or localized ROI re-tracking!
pub fn render_horizon_diff_probe_png(
    horizon: &Horizon3D,
    survey: &SurvInfo,
    out_path: &Path,
) -> Result<(VisualProbeMeta, seis_interp::HorizonDiffStats), String> {
    let prev = horizon.prev_z_grid.as_ref().ok_or_else(|| {
        format!(
            "Horizon '{}' has no previous snapshot (`prev_z_grid`) for ΔZ diff",
            horizon.name
        )
    })?;
    let stats = horizon
        .diff_stats(survey)
        .ok_or_else(|| format!("Failed to compute ΔZ diff stats for '{}'", horizon.name))?;

    let (n_il, n_xl) = (horizon.n_il, horizon.n_xl);
    if n_il == 0 || n_xl == 0 || prev.len() != n_il * n_xl || horizon.z_grid.len() != n_il * n_xl {
        return Err("Horizon diff grid dimensions mismatch".into());
    }

    let z_phys = |v: f32| -> f32 {
        if v.is_finite() {
            survey.z.start + v * survey.z.step
        } else {
            f32::NAN
        }
    };
    let before_map: Vec<f32> = prev.iter().copied().map(z_phys).collect();
    let after_map: Vec<f32> = horizon.z_grid.iter().copied().map(z_phys).collect();
    let diff_map: Vec<f32> = prev
        .iter()
        .zip(horizon.z_grid.iter())
        .map(|(&o, &n)| {
            if o.is_finite() && n.is_finite() {
                (n - o) * survey.z.step
            } else {
                f32::NAN
            }
        })
        .collect();

    let (mut z_lo, mut z_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in before_map.iter().chain(after_map.iter()) {
        if v.is_finite() {
            z_lo = z_lo.min(v);
            z_hi = z_hi.max(v);
        }
    }
    if !z_lo.is_finite() || (z_hi - z_lo).abs() < 1e-4 {
        z_lo = 0.0;
        z_hi = 1.0;
    }
    let d_clip = stats.max_abs_dz_phys.max(survey.z.step.abs() * 0.5).max(1e-3);

    let z_mapper = ColorMapper {
        preset: ColormapPreset::Turbo,
        clip_min: z_lo,
        clip_max: z_hi,
        symmetric: false,
        ..ColorMapper::default()
    };
    let d_mapper = ColorMapper {
        preset: ColormapPreset::SeismicBwr,
        clip_min: -d_clip,
        clip_max: d_clip,
        symmetric: true,
        ..ColorMapper::default()
    };

    let header_h = 46u32;
    let label_h = 22u32;
    let panel_w = 400u32;
    let panel_h = 340u32;
    let gap = 12u32;
    let pad = 14u32;
    let total_w = pad * 2 + panel_w * 3 + gap * 2;
    let total_h = header_h + label_h + panel_h + pad;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([13, 17, 25, 255]));
    let title = format!("HORIZON DZ DIFF: {}", horizon.name).to_ascii_uppercase();
    let subtitle = format!(
        "CHANGED={} CELLS | ADDED={} | MEAN |DZ|={:.2} {} | MAX |DZ|={:.2} {}",
        stats.changed_cells,
        stats.added_cells,
        stats.mean_abs_dz_phys,
        stats.z_unit,
        stats.max_abs_dz_phys,
        stats.z_unit
    )
    .to_ascii_uppercase();
    draw_text_5x7_scaled(&mut img, pad as i32, 8, &title, 2, true, [235, 242, 255, 255]);
    draw_text_5x7(&mut img, pad as i32, 28, &subtitle, [156, 176, 206, 255]);

    let panels: [(&str, &[f32], &ColorMapper); 3] = [
        ("BEFORE SURFACE", &before_map, &z_mapper),
        ("AFTER SURFACE", &after_map, &z_mapper),
        ("SIGNED DZ (BLUE=UP, RED=DOWN)", &diff_map, &d_mapper),
    ];
    for (pi, (lbl, vals, mapper)) in panels.iter().enumerate() {
        let x0 = pad + pi as u32 * (panel_w + gap);
        let y0 = header_h + label_h;
        draw_text_5x7(&mut img, x0 as i32 + 2, header_h as i32 + 6, lbl, [198, 214, 238, 255]);
        let plot_w = panel_w - 14;
        for py in 0..panel_h {
            let il = ((py as f32 / (panel_h.saturating_sub(1).max(1) as f32))
                * (n_il.saturating_sub(1) as f32))
                .round() as usize;
            for px in 0..plot_w {
                let xl = ((px as f32 / (plot_w.saturating_sub(1).max(1) as f32))
                    * (n_xl.saturating_sub(1) as f32))
                    .round() as usize;
                let v = vals[il.min(n_il - 1) * n_xl + xl.min(n_xl - 1)];
                let col = if v.is_finite() {
                    mapper.map_rgba(v)
                } else {
                    [20, 25, 35, 255]
                };
                img.put_pixel(x0 + px, y0 + py, Rgba(col));
            }
        }
        let cb_x = x0 + plot_w + 2;
        let (lo, hi) = mapper.effective_range();
        for py in 0..panel_h {
            let t = 1.0 - (py as f32 / (panel_h.saturating_sub(1).max(1) as f32));
            let col = mapper.map_rgba(lo + t * (hi - lo));
            for dx in 0..10u32 {
                if cb_x + dx < total_w {
                    img.put_pixel(cb_x + dx, y0 + py, Rgba(col));
                }
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;

    Ok((
        VisualProbeMeta {
            path: out_path.to_string_lossy().to_string(),
            kind: "HorizonDiff".into(),
            width_px: total_w,
            height_px: total_h,
            clip_min: -d_clip,
            clip_max: d_clip,
            colormap: "SeismicBwr".into(),
            summary: format!(
                "Horizon '{}' ΔZ Diff: {} changed cells, mean |ΔZ|={:.2} {}, max |ΔZ|={:.2} {}",
                horizon.name,
                stats.changed_cells,
                stats.mean_abs_dz_phys,
                stats.z_unit,
                stats.max_abs_dz_phys,
                stats.z_unit
            ),
        },
        stats,
    ))
}

/// Stitch two rendered RGBA panels side-by-side (`left` | `right`) with a crisp dark banner header
/// comparing Scenario A vs. Scenario B and save to `out_path`.
fn stitch_scenario_two_up_png(
    left: &RgbaImage,
    right: &RgbaImage,
    title: &str,
    label_a: &str,
    label_b: &str,
    verdict: &str,
    out_path: &Path,
) -> Result<(u32, u32), String> {
    let lw = left.width();
    let lh = left.height();
    let rw = right.width();
    let rh = right.height();
    let panel_h = lh.max(rh);
    let header_h = 54u32;
    let sub_h = 24u32;
    let gap = 10u32;
    let pad = 12u32;
    let total_w = pad * 2 + lw + gap + rw;
    let total_h = header_h + sub_h + panel_h + pad;

    let mut out = RgbaImage::from_pixel(total_w, total_h, Rgba([12, 16, 24, 255]));
    draw_text_5x7_scaled(
        &mut out,
        pad as i32,
        8,
        &title.to_ascii_uppercase(),
        2,
        true,
        [235, 244, 255, 255],
    );
    draw_text_5x7(
        &mut out,
        pad as i32,
        30,
        &verdict.chars().take(150).collect::<String>().to_ascii_uppercase(),
        [152, 210, 255, 255],
    );

    // Panel sub-headers
    draw_text_5x7(
        &mut out,
        pad as i32 + 4,
        header_h as i32 + 7,
        &label_a.to_ascii_uppercase(),
        [135, 232, 255, 255],
    );
    draw_text_5x7(
        &mut out,
        (pad + lw + gap) as i32 + 4,
        header_h as i32 + 7,
        &label_b.to_ascii_uppercase(),
        [255, 214, 128, 255],
    );

    // Divider line
    let div_x = pad + lw + gap / 2;
    for y in (header_h + 2)..(total_h - pad) {
        if div_x < total_w {
            out.put_pixel(div_x, y, Rgba([64, 78, 102, 255]));
        }
    }

    let y0 = header_h + sub_h;
    for y in 0..lh {
        for x in 0..lw {
            out.put_pixel(pad + x, y0 + y, *left.get_pixel(x, y));
        }
    }
    let rx0 = pad + lw + gap;
    for y in 0..rh {
        for x in 0..rw {
            out.put_pixel(rx0 + x, y0 + y, *right.get_pixel(x, y));
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    out.save(out_path).map_err(|e| e.to_string())?;
    Ok((total_w, total_h))
}

/// Render a 2-Up side-by-side 2D seismic section comparison PNG between Scenario A and Scenario B.
#[allow(clippy::too_many_arguments)]
pub fn render_scenario_compare_2d_png(
    store: &dyn VolumeStore,
    axis: SliceAxis,
    slice_idx: usize,
    name_a: &str,
    snap_a: &crate::undo::WorkspaceSnapshot,
    name_b: &str,
    snap_b: &crate::undo::WorkspaceSnapshot,
    wells: &[WellBore],
    cmap: ColormapPreset,
    symmetric: bool,
    verdict: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let pid = std::process::id();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_a = std::env::temp_dir().join(format!("seistect_cmp2d_a_{pid}_{ts}.png"));
    let tmp_b = std::env::temp_dir().join(format!("seistect_cmp2d_b_{pid}_{ts}.png"));
    let meta_a = render_section_probe_annotated_png(
        store,
        axis,
        slice_idx,
        &snap_a.horizons,
        &snap_a.faults,
        &snap_a.geobodies,
        &snap_a.polygons,
        wells,
        cmap,
        symmetric,
        None,
        &tmp_a,
    )?;
    let _meta_b = render_section_probe_annotated_png(
        store,
        axis,
        slice_idx,
        &snap_b.horizons,
        &snap_b.faults,
        &snap_b.geobodies,
        &snap_b.polygons,
        wells,
        cmap,
        symmetric,
        None,
        &tmp_b,
    )?;
    let img_a = image::open(&tmp_a)
        .map_err(|e| format!("Failed reading scenario A panel: {e}"))?
        .to_rgba8();
    let img_b = image::open(&tmp_b)
        .map_err(|e| format!("Failed reading scenario B panel: {e}"))?
        .to_rgba8();
    let _ = std::fs::remove_file(&tmp_a);
    let _ = std::fs::remove_file(&tmp_b);

    let title = format!("SCENARIO 2-UP 2D ({:?} IDX={}): {} VS {}", axis, slice_idx, name_a, name_b);
    let label_a = format!(
        "A: {} ({} hor, {} flt, {} gb)",
        name_a,
        snap_a.horizons.len(),
        snap_a.faults.len(),
        snap_a.geobodies.len()
    );
    let label_b = format!(
        "B: {} ({} hor, {} flt, {} gb)",
        name_b,
        snap_b.horizons.len(),
        snap_b.faults.len(),
        snap_b.geobodies.len()
    );
    let (w, h) = stitch_scenario_two_up_png(&img_a, &img_b, &title, &label_a, &label_b, verdict, out_path)?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "ScenarioCompare2D".into(),
        width_px: w,
        height_px: h,
        clip_min: meta_a.clip_min,
        clip_max: meta_a.clip_max,
        colormap: meta_a.colormap,
        summary: format!("2-Up 2D Scenario Comparison: '{name_a}' vs '{name_b}' ({verdict})"),
    })
}

/// Render a 2-Up side-by-side 4x MSAA 3D scene comparison PNG between Scenario A and Scenario B.
#[allow(clippy::too_many_arguments)]
pub fn render_scenario_compare_3d_png(
    store: &dyn VolumeStore,
    name_a: &str,
    snap_a: &crate::undo::WorkspaceSnapshot,
    name_b: &str,
    snap_b: &crate::undo::WorkspaceSnapshot,
    wells: &[WellBore],
    opts: &Scene3dProbeOptions,
    verdict: &str,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let pid = std::process::id();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_a = std::env::temp_dir().join(format!("seistect_cmp3d_a_{pid}_{ts}.png"));
    let tmp_b = std::env::temp_dir().join(format!("seistect_cmp3d_b_{pid}_{ts}.png"));
    let mut half_opts = opts.clone();
    half_opts.width = opts.width.clamp(512, 860);
    half_opts.height = opts.height.clamp(384, 620);

    render_3d_scene_probe_png(
        store,
        &snap_a.horizons,
        &snap_a.faults,
        &snap_a.geobodies,
        &snap_a.polygons,
        wells,
        &snap_a.structures,
        &half_opts,
        &tmp_a,
    )?;
    render_3d_scene_probe_png(
        store,
        &snap_b.horizons,
        &snap_b.faults,
        &snap_b.geobodies,
        &snap_b.polygons,
        wells,
        &snap_b.structures,
        &half_opts,
        &tmp_b,
    )?;
    let img_a = image::open(&tmp_a)
        .map_err(|e| format!("Failed reading 3D scenario A panel: {e}"))?
        .to_rgba8();
    let img_b = image::open(&tmp_b)
        .map_err(|e| format!("Failed reading 3D scenario B panel: {e}"))?
        .to_rgba8();
    let _ = std::fs::remove_file(&tmp_a);
    let _ = std::fs::remove_file(&tmp_b);

    let title = format!("SCENARIO 2-UP 3D ({} / {}): {} VS {}", opts.preset, opts.view, name_a, name_b);
    let label_a = format!(
        "A: {} ({} hor, {} flt, {} gb)",
        name_a,
        snap_a.horizons.len(),
        snap_a.faults.len(),
        snap_a.geobodies.len()
    );
    let label_b = format!(
        "B: {} ({} hor, {} flt, {} gb)",
        name_b,
        snap_b.horizons.len(),
        snap_b.faults.len(),
        snap_b.geobodies.len()
    );
    let (w, h) = stitch_scenario_two_up_png(&img_a, &img_b, &title, &label_a, &label_b, verdict, out_path)?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "ScenarioCompare3D".into(),
        width_px: w,
        height_px: h,
        clip_min: 0.0,
        clip_max: 1.0,
        colormap: "3D PBR".into(),
        summary: format!("2-Up 3D Scenario Comparison: '{name_a}' vs '{name_b}' ({verdict})"),
    })
}

fn draw_line_rgba(img: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32, col: [u8; 4]) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let (mut x, mut y) = (x0, y0);
    loop {
        if x >= 0 && x < w && y >= 0 && y < h {
            img.put_pixel(x as u32, y as u32, Rgba(col));
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

/// Render a publication-grade 6-track dark-mode **Well-Tie & Synthetic Seismogram Studio** panel PNG:
/// `AI | RC | Init Synth | Real Seismic | Tied Overlay | Shift Δz + Extracted Wavelet + Lag r(Δz)`.
pub fn render_well_tie_studio_png(
    report: &seis_interp::WellTieStudioReport,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let n = report.z_values_valid.len();
    if n < 4 {
        return Err("WellTieStudioReport has too few valid Z samples to render".into());
    }
    let total_w = 1360u32;
    let total_h = 760u32;
    let header_h = 56u32;
    let track_hdr_h = 26u32;
    let pad_l = 76u32;
    let pad_r = 18u32;
    let pad_b = 22u32;
    let plot_y0 = header_h + track_hdr_h;
    let plot_h = total_h - plot_y0 - pad_b;
    let gap = 10u32;

    // 5 equal-width log/seismic tracks + 1 wider diagnostic track on the right
    let diag_w = 340u32;
    let avail_w = total_w - pad_l - pad_r - diag_w - gap * 5;
    let track_w = avail_w / 5;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([12, 16, 24, 255]));

    let title = format!(
        "WELL-TIE STUDIO: {} ({}, {:.1} HZ)",
        report.well_name, report.wavelet_mode, report.wavelet_peak_hz
    )
    .to_ascii_uppercase();
    let subtitle = format!(
        "CORR R: INIT={:+.3} -> BULK+PHASE={:+.3} -> TIED={:+.3} | BULK={:+.1} {} | PHASE={:+.0} DEG | STRETCH<={:.1}% | {}",
        report.initial_corr,
        report.bulk_phase_corr,
        report.tied_corr,
        report.optimal_bulk_shift_z,
        report.z_unit,
        report.optimal_phase_deg,
        report.max_local_stretch_pct,
        if report.passed { "PASSED" } else { "WEAK TIE" }
    )
    .to_ascii_uppercase();
    draw_text_5x7_scaled(&mut img, 16, 8, &title, 2, true, [238, 244, 255, 255]);
    draw_text_5x7(
        &mut img,
        16,
        32,
        &subtitle,
        if report.passed {
            [116, 238, 178, 255]
        } else {
            [255, 194, 102, 255]
        },
    );

    let track_titles = [
        "1. AI (IMPEDANCE)",
        "2. RC (REFL)",
        "3. INIT SYNTH",
        "4. REAL SEISMIC",
        "5. TIED OVERLAY",
    ];
    let z_min = report.z_values_valid[0];
    let z_max = *report.z_values_valid.last().unwrap_or(&z_min);
    let z_span = (z_max - z_min).abs().max(1e-4);

    let z_to_y = |zv: f32| -> i32 {
        let f = ((zv - z_min) / z_span).clamp(0.0, 1.0);
        plot_y0 as i32 + (f * (plot_h.saturating_sub(1)) as f32).round() as i32
    };

    // Draw background frames & Z-axis ticks
    for ti in 0..5 {
        let tx = pad_l + ti as u32 * (track_w + gap);
        draw_text_5x7(
            &mut img,
            tx as i32 + 4,
            header_h as i32 + 8,
            track_titles[ti],
            [188, 206, 232, 255],
        );
        for y in plot_y0..(plot_y0 + plot_h) {
            for x in tx..(tx + track_w) {
                img.put_pixel(x, y, Rgba([18, 23, 34, 255]));
            }
        }
        // Border
        for x in tx..(tx + track_w) {
            img.put_pixel(x, plot_y0, Rgba([52, 66, 88, 255]));
            img.put_pixel(x, plot_y0 + plot_h - 1, Rgba([52, 66, 88, 255]));
        }
        for y in plot_y0..(plot_y0 + plot_h) {
            img.put_pixel(tx, y, Rgba([52, 66, 88, 255]));
            img.put_pixel(tx + track_w - 1, y, Rgba([52, 66, 88, 255]));
        }
    }

    // Horizontal Z gridlines & left depth/time labels
    for k in 0..=6 {
        let frac = k as f32 / 6.0;
        let zv = z_min + frac * (z_max - z_min);
        let gy = z_to_y(zv);
        draw_text_5x7(
            &mut img,
            10,
            gy - 3,
            &format!("{zv:>6.0}"),
            [150, 168, 198, 255],
        );
        for ti in 0..5 {
            let tx = pad_l + ti as u32 * (track_w + gap);
            for x in (tx + 1)..(tx + track_w - 1) {
                if x % 4 == 0 && gy > plot_y0 as i32 && gy < (plot_y0 + plot_h - 1) as i32 {
                    img.put_pixel(x, gy as u32, Rgba([38, 48, 66, 255]));
                }
            }
        }
    }

    // Helper: draw wiggle trace with positive variable-area fill inside a sub-column
    let draw_wiggle = |img: &mut RgbaImage,
                       vals: &[f32],
                       cx: i32,
                       half_amp_px: f32,
                       line_col: [u8; 4],
                       fill_col: Option<[u8; 4]>| {
        let max_a = vals
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let mut prev: Option<(i32, i32)> = None;
        for py in 0..plot_h {
            let fi = (py as f32 / (plot_h.saturating_sub(1).max(1) as f32)) * (n - 1) as f32;
            let i0 = fi.floor() as usize;
            let i1 = (i0 + 1).min(n - 1);
            let f = fi - i0 as f32;
            let v = vals[i0] * (1.0 - f) + vals[i1] * f;
            let norm = (v / max_a).clamp(-1.0, 1.0);
            let px_x = cx + (norm * half_amp_px).round() as i32;
            let px_y = (plot_y0 + py) as i32;
            if let Some(fc) = fill_col
                && px_x > cx
            {
                for fx in cx..=px_x {
                    if fx >= 0 && (fx as u32) < total_w {
                        img.put_pixel(fx as u32, px_y as u32, Rgba(fc));
                    }
                }
            }
            if let Some((lx, ly)) = prev {
                draw_line_rgba(img, lx, ly, px_x, px_y, line_col);
            }
            prev = Some((px_x, px_y));
        }
    };

    // Track 1: AI curve
    {
        let tx = pad_l as i32;
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &report.ai_curve {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if !lo.is_finite() || (hi - lo).abs() < 1e-3 {
            lo = 0.0;
            hi = 1.0;
        }
        let mut prev: Option<(i32, i32)> = None;
        for (i, &v) in report.ai_curve.iter().enumerate() {
            let norm = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
            let px_x = tx + 8 + (norm * (track_w - 16) as f32).round() as i32;
            let px_y = z_to_y(report.z_values_valid[i]);
            if let Some((lx, ly)) = prev {
                draw_line_rgba(&mut img, lx, ly, px_x, px_y, [84, 224, 255, 255]);
            }
            prev = Some((px_x, px_y));
        }
    }

    // Track 2: RC stick log
    {
        let tx = (pad_l + (track_w + gap)) as i32;
        let cx = tx + (track_w / 2) as i32;
        draw_line_rgba(&mut img, cx, plot_y0 as i32, cx, (plot_y0 + plot_h - 1) as i32, [60, 74, 96, 255]);
        let max_rc = report
            .rc_curve
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let half = (track_w as f32 * 0.42).max(12.0);
        for (i, &rc) in report.rc_curve.iter().enumerate() {
            if rc.abs() < max_rc * 0.03 {
                continue;
            }
            let py = z_to_y(report.z_values_valid[i]);
            let px_x = cx + ((rc / max_rc).clamp(-1.0, 1.0) * half).round() as i32;
            let col = if rc >= 0.0 {
                [255, 206, 92, 255]
            } else {
                [122, 196, 255, 255]
            };
            draw_line_rgba(&mut img, cx, py, px_x, py, col);
        }
    }

    // Track 3: Initial Synthetic (2 repeated traces)
    {
        let tx = (pad_l + 2 * (track_w + gap)) as i32;
        for r in 0..2 {
            let cx = tx + ((r as f32 + 0.5) * (track_w as f32 / 2.0)).round() as i32;
            draw_wiggle(
                &mut img,
                &report.initial_synthetic,
                cx,
                track_w as f32 * 0.21,
                [188, 206, 232, 255],
                Some([86, 134, 198, 255]),
            );
        }
    }

    // Track 4: Real Seismic (3 repeated traces)
    {
        let tx = (pad_l + 3 * (track_w + gap)) as i32;
        for r in 0..3 {
            let cx = tx + ((r as f32 + 0.5) * (track_w as f32 / 3.0)).round() as i32;
            draw_wiggle(
                &mut img,
                &report.seismic_trace,
                cx,
                track_w as f32 * 0.14,
                [238, 240, 246, 255],
                Some([216, 118, 66, 255]),
            );
        }
    }

    // Track 5: Tied Overlay (Real Seismic in orange-red + Tied Synthetic in bright cyan)
    {
        let tx = (pad_l + 4 * (track_w + gap)) as i32;
        let cx = tx + (track_w / 2) as i32;
        draw_wiggle(
            &mut img,
            &report.seismic_trace,
            cx,
            track_w as f32 * 0.40,
            [255, 118, 84, 255],
            Some([140, 56, 42, 255]),
        );
        draw_wiggle(
            &mut img,
            &report.tied_synthetic,
            cx,
            track_w as f32 * 0.40,
            [88, 245, 255, 255],
            None,
        );
    }

    // Formation markers across all 5 tracks
    for m in &report.calibrated_markers {
        if m.new_z < z_min || m.new_z > z_max {
            continue;
        }
        let my = z_to_y(m.new_z);
        for ti in 0..5 {
            let tx = pad_l + ti as u32 * (track_w + gap);
            for x in (tx + 2)..(tx + track_w - 2) {
                if (x % 6) < 4 {
                    img.put_pixel(x, my as u32, Rgba([255, 224, 92, 255]));
                }
            }
        }
        draw_text_5x7(
            &mut img,
            pad_l as i32 + 4,
            (my - 9).max(plot_y0 as i32 + 2),
            &m.name.to_ascii_uppercase(),
            [255, 234, 130, 255],
        );
    }

    // Right Diagnostic Column: (A) Shift Δz(z) curve, (B) Extracted Wavelet, (C) Lag Corr r(Δz)
    let dx0 = pad_l + 5 * (track_w + gap);
    let sub_h = (plot_h - 24) / 3;
    let draw_box = |img: &mut RgbaImage, bx: u32, by: u32, bw: u32, bh: u32, label: &str| {
        for y in by..(by + bh) {
            for x in bx..(bx + bw) {
                img.put_pixel(x, y, Rgba([18, 23, 34, 255]));
            }
        }
        for x in bx..(bx + bw) {
            img.put_pixel(x, by, Rgba([58, 72, 96, 255]));
            img.put_pixel(x, by + bh - 1, Rgba([58, 72, 96, 255]));
        }
        for y in by..(by + bh) {
            img.put_pixel(bx, y, Rgba([58, 72, 96, 255]));
            img.put_pixel(bx + bw - 1, y, Rgba([58, 72, 96, 255]));
        }
        draw_text_5x7(img, bx as i32 + 8, by as i32 + 7, label, [196, 214, 240, 255]);
    };

    // Panel A: Extracted Wavelet
    let by0 = plot_y0;
    draw_box(
        &mut img,
        dx0,
        by0,
        diag_w,
        sub_h,
        &format!("WAVELET ({:.1} HZ, {} SAMP)", report.wavelet_peak_hz, report.wavelet_samples.len()),
    );
    if !report.wavelet_samples.is_empty() {
        let wn = report.wavelet_samples.len();
        let wmax = report
            .wavelet_samples
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max)
            .max(1e-6);
        let cy = (by0 + 24 + (sub_h - 32) / 2) as i32;
        draw_line_rgba(&mut img, dx0 as i32 + 10, cy, (dx0 + diag_w - 10) as i32, cy, [56, 70, 92, 255]);
        let mut prev: Option<(i32, i32)> = None;
        for (i, &w) in report.wavelet_samples.iter().enumerate() {
            let px_x = dx0 as i32 + 12 + ((i as f32 / (wn.saturating_sub(1).max(1) as f32)) * (diag_w - 24) as f32).round() as i32;
            let px_y = cy - ((w / wmax).clamp(-1.0, 1.0) * ((sub_h as f32 - 42.0) * 0.45)).round() as i32;
            if let Some((lx, ly)) = prev {
                draw_line_rgba(&mut img, lx, ly, px_x, px_y, [110, 242, 198, 255]);
            }
            prev = Some((px_x, px_y));
        }
    }

    // Panel B: Lag Correlation QC Curve r(Δz)
    let by1 = plot_y0 + sub_h + 12;
    draw_box(&mut img, dx0, by1, diag_w, sub_h, "LAG CORRELATION R(DZ)");
    if !report.lag_corr_curve.is_empty() {
        let ln = report.lag_corr_curve.len();
        let cy = (by1 + 24 + (sub_h - 32) / 2) as i32;
        draw_line_rgba(&mut img, dx0 as i32 + 10, cy, (dx0 + diag_w - 10) as i32, cy, [56, 70, 92, 255]);
        let cx = (dx0 + diag_w / 2) as i32;
        draw_line_rgba(&mut img, cx, by1 as i32 + 22, cx, (by1 + sub_h - 8) as i32, [56, 70, 92, 255]);
        let mut prev: Option<(i32, i32)> = None;
        for (i, &(_, r)) in report.lag_corr_curve.iter().enumerate() {
            let px_x = dx0 as i32 + 12 + ((i as f32 / (ln.saturating_sub(1).max(1) as f32)) * (diag_w - 24) as f32).round() as i32;
            let px_y = cy - (r.clamp(-1.0, 1.0) * ((sub_h as f32 - 42.0) * 0.45)).round() as i32;
            if let Some((lx, ly)) = prev {
                draw_line_rgba(&mut img, lx, ly, px_x, px_y, [255, 198, 86, 255]);
            }
            prev = Some((px_x, px_y));
        }
    }

    // Panel C: Calibrated Time/Depth Shift Δz(z)
    let by2 = plot_y0 + 2 * (sub_h + 12);
    let bh2 = (plot_y0 + plot_h).saturating_sub(by2);
    draw_box(
        &mut img,
        dx0,
        by2,
        diag_w,
        bh2,
        &format!("TOTAL T-D SHIFT DZ ({})", report.z_unit),
    );
    if !report.total_shift_z.is_empty() {
        let max_s = report
            .total_shift_z
            .iter()
            .copied()
            .map(f32::abs)
            .fold(1.0f32, f32::max);
        let cx = (dx0 + diag_w / 2) as i32;
        draw_line_rgba(&mut img, cx, by2 as i32 + 22, cx, (by2 + bh2 - 8) as i32, [56, 70, 92, 255]);
        let mut prev: Option<(i32, i32)> = None;
        let sn = report.total_shift_z.len();
        for (i, &dz) in report.total_shift_z.iter().enumerate() {
            let px_x = cx + ((dz / max_s).clamp(-1.0, 1.0) * ((diag_w as f32 - 28.0) * 0.44)).round() as i32;
            let px_y = by2 as i32 + 24 + ((i as f32 / (sn.saturating_sub(1).max(1) as f32)) * (bh2.saturating_sub(32)) as f32).round() as i32;
            if let Some((lx, ly)) = prev {
                draw_line_rgba(&mut img, lx, ly, px_x, px_y, [132, 196, 255, 255]);
            }
            prev = Some((px_x, px_y));
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "WellTieStudio".into(),
        width_px: total_w,
        height_px: total_h,
        clip_min: -1.0,
        clip_max: 1.0,
        colormap: "Wiggle/VA".into(),
        summary: format!(
            "Well-Tie Studio '{}' ({}): r {:.3} -> {:.3}, bulk {:+.1} {}, phase {:+.0}°",
            report.well_name,
            report.wavelet_mode,
            report.initial_corr,
            report.tied_corr,
            report.optimal_bulk_shift_z,
            report.z_unit,
            report.optimal_phase_deg
        ),
    })
}

/// Render a publication-grade 2-panel **AVO Intercept-vs-Gradient Crossplot & Fluid-Factor Section** PNG.
pub fn render_avo_crossplot_probe_png(
    summary: &seis_attrib::AvoAnalysisSummary,
    fluid_factor_store: &dyn VolumeStore,
    avo_class_store: &dyn VolumeStore,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let total_w = 1320u32;
    let total_h = 650u32;
    let header_h = 56u32;
    let pad = 16u32;
    let gap = 16u32;
    let panel_h = total_h - header_h - pad - 24;
    let panel_w = (total_w - pad * 2 - gap) / 2;
    let y0 = header_h + 24;

    let mut img = RgbaImage::from_pixel(total_w, total_h, Rgba([12, 16, 24, 255]));
    let title = format!(
        "MULTI-ANGLE SHUEY AVO DIAGNOSTIC ({:?} DEG)",
        summary.angles_deg
    )
    .to_ascii_uppercase();
    let subtitle = format!(
        "WET SLOPE K_BG={:.2} | CLASS III(GAS)={} ({:.2}%) | CLASS I(HARD)={} ({:.2}%) | CLASS II={} ({:.2}%) | CLASS IV={}",
        summary.background_trend_slope,
        summary.class_counts[3],
        summary.class_pct[3],
        summary.class_counts[1],
        summary.class_pct[1],
        summary.class_counts[2],
        summary.class_pct[2],
        summary.class_counts[4],
    )
    .to_ascii_uppercase();
    draw_text_5x7_scaled(&mut img, pad as i32, 8, &title, 2, true, [238, 244, 255, 255]);
    draw_text_5x7(&mut img, pad as i32, 32, &subtitle, [142, 214, 255, 255]);

    // Left panel: Intercept (I) vs Gradient (G) Crossplot
    let lx0 = pad;
    draw_text_5x7(
        &mut img,
        lx0 as i32 + 4,
        header_h as i32 + 6,
        "INTERCEPT (I) VS GRADIENT (G) CROSSPLOT",
        [198, 214, 240, 255],
    );
    for y in y0..(y0 + panel_h) {
        for x in lx0..(lx0 + panel_w) {
            img.put_pixel(x, y, Rgba([16, 21, 32, 255]));
        }
    }
    let cx = (lx0 + panel_w / 2) as i32;
    let cy = (y0 + panel_h / 2) as i32;
    draw_line_rgba(&mut img, lx0 as i32, cy, (lx0 + panel_w - 1) as i32, cy, [66, 80, 104, 255]);
    draw_line_rgba(&mut img, cx, y0 as i32, cx, (y0 + panel_h - 1) as i32, [66, 80, 104, 255]);

    let lim_i = (summary.sigma_i * 4.5).max(1e-4);
    let lim_g = (summary.sigma_g * 4.5).max(1e-4);
    let i_to_x = |iv: f32| -> i32 {
        cx + ((iv / lim_i).clamp(-1.0, 1.0) * (panel_w as f32 * 0.46)).round() as i32
    };
    let g_to_y = |gv: f32| -> i32 {
        cy - ((gv / lim_g).clamp(-1.0, 1.0) * (panel_h as f32 * 0.46)).round() as i32
    };

    // Plot background points first, then Class I-IV points on top so anomalies pop crisply
    for pass in 0..2 {
        for &[iv, gv, cls_f] in &summary.scatter_points {
            let cls = cls_f.round() as u8;
            if (pass == 0 && cls != 0) || (pass == 1 && cls == 0) {
                continue;
            }
            let px_x = i_to_x(iv);
            let px_y = g_to_y(gv);
            let col = match cls {
                1 => [72, 168, 255, 255],  // Class I: electric blue
                2 => [255, 214, 72, 255],  // Class II: gold
                3 => [255, 86, 56, 255],   // Class III: bright red-orange gas sand!
                4 => [228, 96, 255, 255],  // Class IV: magenta
                _ => [88, 102, 128, 255],  // Background wet trend
            };
            let rad = if cls == 0 { 0i32 } else { 1i32 };
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let xx = px_x + dx;
                    let yy = px_y + dy;
                    if xx >= lx0 as i32
                        && xx < (lx0 + panel_w) as i32
                        && yy >= y0 as i32
                        && yy < (y0 + panel_h) as i32
                    {
                        img.put_pixel(xx as u32, yy as u32, Rgba(col));
                    }
                }
            }
        }
    }

    // Dashed background wet trend line `G = k_bg * I`
    for step in -100i32..=100 {
        let iv = (step as f32 / 100.0) * lim_i;
        let gv = summary.background_trend_slope * iv;
        if gv.abs() <= lim_g {
            let px_x = i_to_x(iv);
            let px_y = g_to_y(gv);
            if (step.abs() % 4) < 2
                && px_x >= lx0 as i32
                && px_x < (lx0 + panel_w) as i32
                && px_y >= y0 as i32
                && px_y < (y0 + panel_h) as i32
            {
                img.put_pixel(px_x as u32, px_y as u32, Rgba([230, 245, 255, 255]));
            }
        }
    }

    // Quadrant labels
    draw_text_5x7(&mut img, lx0 as i32 + 10, (y0 + panel_h - 18) as i32, "CLASS III (GAS BRIGHT)", [255, 118, 92, 255]);
    draw_text_5x7(&mut img, (lx0 + panel_w - 138) as i32, (y0 + panel_h - 18) as i32, "CLASS I (HARD)", [102, 186, 255, 255]);
    draw_text_5x7(&mut img, lx0 as i32 + 10, y0 as i32 + 10, "CLASS IV", [232, 128, 255, 255]);
    draw_text_5x7(&mut img, cx - 28, (y0 + panel_h - 32) as i32, "CLASS II", [255, 224, 108, 255]);

    // Right panel: Fluid Factor (FF) Inline Section + AVO Class III/I Overlay
    let rx0 = pad + panel_w + gap;
    let survey = fluid_factor_store.survey();
    let focus_il = summary
        .top_class3_focus
        .map(|f| f[0])
        .unwrap_or(survey.n_il() / 2)
        .min(survey.n_il().saturating_sub(1));
    draw_text_5x7(
        &mut img,
        rx0 as i32 + 4,
        header_h as i32 + 6,
        &format!(
            "FLUID FACTOR + AVO CLASS OVERLAY (IL {} IDX={})",
            survey.inline.value_at(focus_il),
            focus_il
        ),
        [198, 214, 240, 255],
    );
    let ff_sl = fluid_factor_store.read_slice(SliceAxis::Inline, focus_il);
    let cls_sl = avo_class_store.read_slice(SliceAxis::Inline, focus_il);
    let ff_clip = (summary.sigma_ff * 3.5).max(1e-4);
    let ff_mapper = ColorMapper {
        preset: ColormapPreset::SeismicBwr,
        clip_min: -ff_clip,
        clip_max: ff_clip,
        symmetric: true,
        ..ColorMapper::default()
    };
    let sw = ff_sl.width.max(1);
    let sh = ff_sl.height.max(1);
    for py in 0..panel_h {
        let fz = (py as f32 / (panel_h.saturating_sub(1).max(1) as f32)) * (sh - 1) as f32;
        let z = fz.round() as usize;
        for px in 0..panel_w {
            let fxl = (px as f32 / (panel_w.saturating_sub(1).max(1) as f32)) * (sw - 1) as f32;
            let xl = fxl.round() as usize;
            let ffv = sample_slice_bicubic(&ff_sl.values, sw, sh, fxl, fz);
            let idx = z.min(sh - 1) * sw + xl.min(sw - 1);
            let clsv = cls_sl.values[idx].round() as u8;
            let mut col = ff_mapper.map_rgba(ffv);
            // Subtle translucent Class III / I / II overlay so underlying waveform relief stays crisp
            let blend = |base: [u8; 4], tint: [u8; 3], a: f32| -> [u8; 4] {
                [
                    (base[0] as f32 * (1.0 - a) + tint[0] as f32 * a).round() as u8,
                    (base[1] as f32 * (1.0 - a) + tint[1] as f32 * a).round() as u8,
                    (base[2] as f32 * (1.0 - a) + tint[2] as f32 * a).round() as u8,
                    255,
                ]
            };
            if clsv == 3 {
                col = blend(col, [255, 86, 44], 0.72);
            } else if clsv == 1 {
                col = blend(col, [58, 178, 255], 0.72);
            } else if clsv == 2 {
                col = blend(col, [255, 218, 68], 0.72);
            }
            img.put_pixel(rx0 + px, y0 + py, Rgba(col));
        }
    }
    if let Some([fi, fx, fz]) = summary.top_class3_focus
        && fi == focus_il
    {
        let gx = rx0 as i32 + ((fx as f32 / (sw.saturating_sub(1).max(1) as f32)) * (panel_w - 1) as f32).round() as i32;
        let gy = y0 as i32 + ((fz as f32 / (sh.saturating_sub(1).max(1) as f32)) * (panel_h - 1) as f32).round() as i32;
        draw_line_rgba(&mut img, gx - 12, gy, gx + 12, gy, [255, 255, 160, 255]);
        draw_line_rgba(&mut img, gx, gy - 12, gx, gy + 12, [255, 255, 160, 255]);
        draw_text_5x7(
            &mut img,
            (gx + 8).min((rx0 + panel_w).saturating_sub(95) as i32),
            (gy - 12).max(y0 as i32 + 4),
            "CLASS III PEAK",
            [255, 255, 160, 255],
        );
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    img.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "AvoCrossplot".into(),
        width_px: total_w,
        height_px: total_h,
        clip_min: -ff_clip,
        clip_max: ff_clip,
        colormap: "SeismicBwr + AVO Class".into(),
        summary: format!(
            "AVO Diagnostic (k_bg={:.2}): Class III={} ({:.2}%), Class I={} ({:.2}%), Class II={} ({:.2}%)",
            summary.background_trend_slope,
            summary.class_counts[3],
            summary.class_pct[3],
            summary.class_counts[1],
            summary.class_pct[1],
            summary.class_counts[2],
            summary.class_pct[2]
        ),
    })
}

/// Render a stacked 2-panel **Structural Seismic + Chronostratigraphic Wheeler & Termination** PNG:
/// - Top Panel: Annotated 2D Inline/Crossline structural section with sequence boundaries & termination highlights
/// - Bottom Panel: Continuous-interpolation Chronostratigraphic Wheeler Diagram (`RGT` vs Space) with hiatus shading.
#[allow(clippy::too_many_arguments)]
pub fn render_wheeler_terminations_probe_png(
    raw_store: &dyn VolumeStore,
    rgt_store: Option<&dyn VolumeStore>,
    axis: SliceAxis,
    slice_idx: usize,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    profiles: &[seis_interp::HorizonTerminationProfile],
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let survey = raw_store.survey();
    let use_axis = match axis {
        SliceAxis::Crossline => SliceAxis::Crossline,
        _ => SliceAxis::Inline,
    };
    let max_idx = match use_axis {
        SliceAxis::Crossline => survey.n_xl().saturating_sub(1),
        _ => survey.n_il().saturating_sub(1),
    };
    let idx = slice_idx.min(max_idx);

    // 1. Render top structural section via existing high-DPI annotated renderer
    let pid = std::process::id();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_top = std::env::temp_dir().join(format!("seistect_wh_top_{pid}_{ts}.png"));
    render_section_probe_annotated_png(
        raw_store,
        use_axis,
        idx,
        horizons,
        faults,
        &[],
        &[],
        &[],
        ColormapPreset::ArStandard,
        true,
        Some(&format!(
            "STRUCTURAL SECTION ({:?} {}) + SEQUENCE BOUNDARIES",
            use_axis,
            match use_axis {
                SliceAxis::Crossline => survey.crossline.value_at(idx),
                _ => survey.inline.value_at(idx),
            }
        )),
        &tmp_top,
    )?;
    let top_img = image::open(&tmp_top)
        .map_err(|e| format!("Failed reading top Wheeler panel: {e}"))?
        .to_rgba8();
    let _ = std::fs::remove_file(&tmp_top);

    // 2. Build 2D Wheeler slice (from paired RGT volume if available, else piecewise horizon-interpolated RGT!)
    let raw_sl = raw_store.read_slice(use_axis, idx);
    let w = raw_sl.width.max(1);
    let h = raw_sl.height.max(1);
    let rgt_vals: Vec<f32> = if let Some(rs) = rgt_store {
        let rsl = rs.read_slice(use_axis, idx);
        if rsl.width == w && rsl.height == h {
            rsl.values
        } else {
            (0..h).flat_map(|z| vec![z as f32; w]).collect()
        }
    } else {
        // Synthesize monotone piecewise-linear RGT directly from interpreted horizons along this slice
        let mut rv = vec![0.0f32; w * h];
        let mut sorted_h: Vec<&Horizon3D> = horizons.iter().collect();
        sorted_h.sort_by(|a, b| {
            let za = a.z_grid.iter().copied().filter(|v| v.is_finite()).sum::<f32>()
                / a.pick_count().max(1) as f32;
            let zb = b.z_grid.iter().copied().filter(|v| v.is_finite()).sum::<f32>()
                / b.pick_count().max(1) as f32;
            za.total_cmp(&zb)
        });
        let n_h = sorted_h.len();
        for x in 0..w {
            let mut knots: Vec<(f32, f32)> = vec![(0.0, 0.0)];
            for (hi, hor) in sorted_h.iter().enumerate() {
                let z_opt = match use_axis {
                    SliceAxis::Crossline => hor.get(x.min(hor.n_il.saturating_sub(1)), idx.min(hor.n_xl.saturating_sub(1))),
                    _ => hor.get(idx.min(hor.n_il.saturating_sub(1)), x.min(hor.n_xl.saturating_sub(1))),
                };
                if let Some(zh) = z_opt {
                    let target_rgt = ((hi + 1) as f32 / (n_h + 1) as f32) * (h.saturating_sub(1) as f32);
                    if zh > knots.last().unwrap().0 + 0.5 {
                        knots.push((zh, target_rgt));
                    }
                }
            }
            knots.push(((h - 1) as f32, (h - 1) as f32));
            let mut k = 0usize;
            for z in 0..h {
                let zf = z as f32;
                while k + 2 < knots.len() && zf > knots[k + 1].0 {
                    k += 1;
                }
                let (z0, r0) = knots[k];
                let (z1, r1) = knots[k + 1];
                let frac = ((zf - z0) / (z1 - z0).max(1e-4)).clamp(0.0, 1.0);
                rv[z * w + x] = r0 + frac * (r1 - r0);
            }
        }
        rv
    };

    let n_gt = h.clamp(64, 240);
    let (mut rmin, mut rmax) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &rgt_vals {
        if v.is_finite() {
            rmin = rmin.min(v);
            rmax = rmax.max(v);
        }
    }
    if !rmin.is_finite() || (rmax - rmin).abs() < 1e-5 {
        rmin = 0.0;
        rmax = 1.0;
    }
    let span = (rmax - rmin).max(1e-5);
    let n_gt_m1 = (n_gt - 1) as f32;
    let bin_step = span / n_gt_m1.max(1.0);
    let hiatus_jump = bin_step * 4.2;

    let mut sums = vec![0.0f32; n_gt * w];
    let mut cnts = vec![0u32; n_gt * w];
    for x in 0..w {
        for z in 0..(h.saturating_sub(1)) {
            let a0 = raw_sl.values[z * w + x];
            let a1 = raw_sl.values[(z + 1) * w + x];
            let r0 = rgt_vals[z * w + x];
            let r1 = rgt_vals[(z + 1) * w + x];
            if !a0.is_finite() || !a1.is_finite() || !r0.is_finite() || !r1.is_finite() {
                continue;
            }
            let dr = r1 - r0;
            let g0 = ((r0 - rmin) / span).clamp(0.0, 1.0) * n_gt_m1;
            let g1 = ((r1 - rmin) / span).clamp(0.0, 1.0) * n_gt_m1;
            if dr > 0.0 && dr <= hiatus_jump {
                let lo = (g0.ceil() as isize).clamp(0, (n_gt - 1) as isize) as usize;
                let hi = (g1.floor() as isize).clamp(0, (n_gt - 1) as isize) as usize;
                let dg = (g1 - g0).max(1e-6);
                if lo <= hi {
                    for gt in lo..=hi {
                        let t = ((gt as f32 - g0) / dg).clamp(0.0, 1.0);
                        sums[gt * w + x] += a0 + t * (a1 - a0);
                        cnts[gt * w + x] += 1;
                    }
                } else {
                    let gt = (0.5 * (g0 + g1)).round().clamp(0.0, n_gt_m1) as usize;
                    sums[gt * w + x] += 0.5 * (a0 + a1);
                    cnts[gt * w + x] += 1;
                }
            }
        }
    }
    let mut wh_vals = vec![f32::NAN; n_gt * w];
    let mut hiatus_cells = 0usize;
    let mut abs_vals = Vec::with_capacity(n_gt * w);
    for i in 0..wh_vals.len() {
        if cnts[i] > 0 {
            let v = sums[i] / cnts[i] as f32;
            wh_vals[i] = v;
            abs_vals.push(v.abs());
        } else {
            hiatus_cells += 1;
        }
    }
    let hiatus_pct = (hiatus_cells as f32 / wh_vals.len().max(1) as f32) * 100.0;
    let p98 = if !abs_vals.is_empty() {
        abs_vals.sort_by(|a, b| a.total_cmp(b));
        abs_vals[((abs_vals.len() as f32 * 0.98) as usize).min(abs_vals.len() - 1)].max(1e-5)
    } else {
        1.0
    };
    let wh_mapper = ColorMapper {
        preset: ColormapPreset::ArStandard,
        clip_min: -p98,
        clip_max: p98,
        symmetric: true,
        ..ColorMapper::default()
    };

    // Stitch Top (Structural) + Bottom (Wheeler Chronostratigraphic + Termination Summary)
    let total_w = top_img.width().max(1080);
    let top_h = top_img.height();
    let hdr_h = 52u32;
    let wh_lbl_h = 26u32;
    let wh_h = 340u32;
    let pad = 12u32;
    let total_h = hdr_h + top_h + wh_lbl_h + wh_h + pad;

    let mut out = RgbaImage::from_pixel(total_w, total_h, Rgba([12, 16, 24, 255]));
    let upgraded_n = profiles.iter().filter(|p| p.upgraded_to_sequence_boundary).count();
    let max_dl = profiles.iter().map(|p| p.downlap_pct).fold(0.0f32, f32::max);
    let max_tr = profiles.iter().map(|p| p.truncation_pct).fold(0.0f32, f32::max);
    let title = format!(
        "WHEELER CHRONOSTRATIGRAPHY & STRATAL TERMINATIONS ({:?} IDX={})",
        use_axis, idx
    )
    .to_ascii_uppercase();
    let sub = format!(
        "HORIZONS={} | PROMOTED SEQ BOUNDARIES={} | MAX DOWNLAP={:.1}% | MAX TRUNC={:.1}% | WHEELER HIATUS={:.1}%",
        horizons.len(),
        upgraded_n,
        max_dl,
        max_tr,
        hiatus_pct
    )
    .to_ascii_uppercase();
    draw_text_5x7_scaled(&mut out, pad as i32, 8, &title, 2, true, [238, 244, 255, 255]);
    draw_text_5x7(&mut out, pad as i32, 30, &sub, [112, 238, 188, 255]);

    // Copy top structural image
    let tx0 = (total_w.saturating_sub(top_img.width())) / 2;
    for y in 0..top_h {
        for x in 0..top_img.width() {
            out.put_pixel(tx0 + x, hdr_h + y, *top_img.get_pixel(x, y));
        }
    }

    // Bottom Wheeler Chronostratigraphic Panel
    let wy0 = hdr_h + top_h + wh_lbl_h;
    let wx0 = 64u32;
    let plot_w = total_w.saturating_sub(wx0 + 24);
    draw_text_5x7(
        &mut out,
        wx0 as i32,
        (hdr_h + top_h + 8) as i32,
        &format!(
            "WHEELER DIAGRAM (GEOLOGIC TIME / RGT VS SPACE) | HATCHED = HIATUS / EROSION GAP ({:.1}%)",
            hiatus_pct
        ),
        [110, 238, 198, 255],
    );
    for py in 0..wh_h {
        let gt = ((py as f32 / (wh_h.saturating_sub(1).max(1) as f32)) * (n_gt - 1) as f32)
            .round() as usize;
        for px in 0..plot_w {
            let x = ((px as f32 / (plot_w.saturating_sub(1).max(1) as f32)) * (w - 1) as f32)
                .round() as usize;
            let v = wh_vals[gt.min(n_gt - 1) * w + x.min(w - 1)];
            let col = if v.is_finite() {
                wh_mapper.map_rgba(v)
            } else if (px + py) % 7 == 0 {
                [46, 56, 74, 255] // crisp diagonal hiatus cross-hatch
            } else {
                [16, 20, 28, 255]
            };
            out.put_pixel(wx0 + px, wy0 + py, Rgba(col));
        }
    }
    // Highlight sequence-boundary horizons as gold/magenta lines on Wheeler panel
    for hor in horizons {
        if !hor.surface_kind.is_unconformity() {
            continue;
        }
        let col = if hor.surface_kind == seis_interp::SurfaceKind::ErosionalUnconformity {
            [255, 92, 188, 255]
        } else {
            [255, 214, 72, 255]
        };
        let mut prev: Option<(i32, i32)> = None;
        for px in (0..plot_w).step_by(3) {
            let x = ((px as f32 / (plot_w.saturating_sub(1).max(1) as f32)) * (w - 1) as f32)
                .round() as usize;
            let z_opt = match use_axis {
                SliceAxis::Crossline => hor.get(x.min(hor.n_il.saturating_sub(1)), idx.min(hor.n_xl.saturating_sub(1))),
                _ => hor.get(idx.min(hor.n_il.saturating_sub(1)), x.min(hor.n_xl.saturating_sub(1))),
            };
            if let Some(zh) = z_opt {
                let zi = (zh.round() as usize).min(h - 1);
                let rv = rgt_vals[zi * w + x.min(w - 1)];
                if rv.is_finite() {
                    let frac = ((rv - rmin) / span).clamp(0.0, 1.0);
                    let py = wy0 as i32 + (frac * (wh_h - 1) as f32).round() as i32;
                    let cur = ((wx0 + px) as i32, py);
                    if let Some((lx, ly)) = prev {
                        draw_line_rgba(&mut out, lx, ly, cur.0, cur.1, col);
                        draw_line_rgba(&mut out, lx, ly + 1, cur.0, cur.1 + 1, col);
                    }
                    prev = Some(cur);
                }
            } else {
                prev = None;
            }
        }
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    out.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "WheelerTerminations".into(),
        width_px: total_w,
        height_px: total_h,
        clip_min: -p98,
        clip_max: p98,
        colormap: "ArStandard + Wheeler Hiatus".into(),
        summary: format!(
            "Wheeler & Terminations ({:?} idx={}): {} promoted seq boundary(ies), hiatus {:.1}%",
            use_axis, idx, upgraded_n, hiatus_pct
        ),
    })
}

/// Render a 2x2 **Visual Critique Dossier Contact Sheet** PNG:
/// - Top-Left: Annotated 2D Inline at primary flaw hotspot (red target crosshair)
/// - Top-Right: Annotated 2D Crossline at primary flaw hotspot (red target crosshair)
/// - Bottom-Left: 4x MSAA 3D Scene (`preset: "clean"`)
/// - Bottom-Right: 4x MSAA 3D Scene (`preset: "structural"`).
#[allow(clippy::too_many_arguments)]
pub fn render_visual_critique_sheet_png(
    store: &dyn VolumeStore,
    horizons: &[Horizon3D],
    faults: &[FaultSurface],
    geobodies: &[Geobody3D],
    polygons: &[Polygon3D],
    wells: &[WellBore],
    structures: &[seis_interp::GeologicalStructure],
    critique: &seis_interp::VisualCritiqueReport,
    out_path: &Path,
) -> Result<VisualProbeMeta, String> {
    let survey = store.survey();
    let [hi, hx, hz] = critique
        .primary_hotspot
        .unwrap_or([survey.n_il() / 2, survey.n_xl() / 2, survey.n_z() / 2]);
    let pid = std::process::id();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let p_il = std::env::temp_dir().join(format!("seistect_vc_il_{pid}_{ts}.png"));
    let p_xl = std::env::temp_dir().join(format!("seistect_vc_xl_{pid}_{ts}.png"));
    let p_3a = std::env::temp_dir().join(format!("seistect_vc_3a_{pid}_{ts}.png"));
    let p_3b = std::env::temp_dir().join(format!("seistect_vc_3b_{pid}_{ts}.png"));

    render_section_probe_annotated_png(
        store,
        SliceAxis::Inline,
        hi.min(survey.n_il().saturating_sub(1)),
        horizons,
        faults,
        geobodies,
        polygons,
        wells,
        ColormapPreset::ArStandard,
        true,
        Some(&format!("HOTSPOT INLINE {} (IDX {})", survey.inline.value_at(hi.min(survey.n_il() - 1)), hi)),
        &p_il,
    )?;
    render_section_probe_annotated_png(
        store,
        SliceAxis::Crossline,
        hx.min(survey.n_xl().saturating_sub(1)),
        horizons,
        faults,
        geobodies,
        polygons,
        wells,
        ColormapPreset::ArStandard,
        true,
        Some(&format!("HOTSPOT CROSSLINE {} (IDX {})", survey.crossline.value_at(hx.min(survey.n_xl() - 1)), hx)),
        &p_xl,
    )?;
    let opts_clean = Scene3dProbeOptions {
        preset: "clean".into(),
        view: "oblique_ne".into(),
        width: 680,
        height: 460,
        ..Scene3dProbeOptions::default()
    };
    let opts_struct = Scene3dProbeOptions {
        preset: "structural".into(),
        view: "oblique_sw".into(),
        width: 680,
        height: 460,
        ..Scene3dProbeOptions::default()
    };
    render_3d_scene_probe_png(store, horizons, faults, geobodies, polygons, wells, structures, &opts_clean, &p_3a)?;
    render_3d_scene_probe_png(store, horizons, faults, geobodies, polygons, wells, structures, &opts_struct, &p_3b)?;

    let mut img_il = image::open(&p_il).map_err(|e| e.to_string())?.to_rgba8();
    let mut img_xl = image::open(&p_xl).map_err(|e| e.to_string())?.to_rgba8();
    let img_3a = image::open(&p_3a).map_err(|e| e.to_string())?.to_rgba8();
    let img_3b = image::open(&p_3b).map_err(|e| e.to_string())?.to_rgba8();
    for p in [&p_il, &p_xl, &p_3a, &p_3b] {
        let _ = std::fs::remove_file(p);
    }

    // Draw bright red hotspot reticle on IL & XL panels when a flaw hotspot exists
    if critique.primary_hotspot.is_some() {
        let draw_reticle = |im: &mut RgbaImage, fx: f32, fz: f32| {
            let px = 64 + (fx * (im.width().saturating_sub(96)) as f32).round() as i32;
            let py = 34 + (fz * (im.height().saturating_sub(64)) as f32).round() as i32;
            let r = 18i32;
            let red = [255, 62, 62, 255];
            draw_line_rgba(im, px - r, py - r, px + r, py - r, red);
            draw_line_rgba(im, px - r, py + r, px + r, py + r, red);
            draw_line_rgba(im, px - r, py - r, px - r, py + r, red);
            draw_line_rgba(im, px + r, py - r, px + r, py + r, red);
            draw_line_rgba(im, px - r - 6, py, px - 4, py, red);
            draw_line_rgba(im, px + 4, py, px + r + 6, py, red);
            draw_line_rgba(im, px, py - r - 6, px, py - 4, red);
            draw_line_rgba(im, px, py + 4, px, py + r + 6, red);
        };
        let fz = hz as f32 / (survey.n_z().saturating_sub(1).max(1) as f32);
        let fxl = hx as f32 / (survey.n_xl().saturating_sub(1).max(1) as f32);
        let fil = hi as f32 / (survey.n_il().saturating_sub(1).max(1) as f32);
        draw_reticle(&mut img_il, fxl, fz);
        draw_reticle(&mut img_xl, fil, fz);
    }

    let cell_w = 680u32;
    let cell_h = 460u32;
    let hdr_h = 54u32;
    let gap = 10u32;
    let pad = 12u32;
    let total_w = pad * 2 + cell_w * 2 + gap;
    let total_h = hdr_h + cell_h * 2 + gap + pad;

    let mut out = RgbaImage::from_pixel(total_w, total_h, Rgba([12, 16, 24, 255]));
    let title = format!(
        "VISUAL CRITIQUE DOSSIER: SCORE {:.1}/100 ({}) | FLAWS={} (HIGH={})",
        critique.visual_quality_score,
        if critique.passed { "PASSED" } else { "ACTION NEEDED" },
        critique.flaw_count,
        critique.high_severity_count
    )
    .to_ascii_uppercase();
    let sub = critique
        .proposals
        .first()
        .map(|p| format!("TOP FIX: {} -> {}", p.flaw_kind, p.recommended_tool))
        .unwrap_or_else(|| "NO GEOMETRIC FLAWS DETECTED — READY FOR SIGN-OFF".into())
        .to_ascii_uppercase();
    draw_text_5x7_scaled(&mut out, pad as i32, 8, &title, 2, true, [238, 244, 255, 255]);
    draw_text_5x7(
        &mut out,
        pad as i32,
        30,
        &sub,
        if critique.high_severity_count > 0 {
            [255, 118, 92, 255]
        } else {
            [116, 238, 178, 255]
        },
    );

    let blit_fit = |dst: &mut RgbaImage, src: &RgbaImage, ox: u32, oy: u32, w: u32, h: u32| {
        let resized = if src.width() == w && src.height() == h {
            None
        } else {
            Some(image::imageops::resize(
                src,
                w,
                h,
                image::imageops::FilterType::Triangle,
            ))
        };
        let s = resized.as_ref().unwrap_or(src);
        for y in 0..h {
            for x in 0..w {
                dst.put_pixel(ox + x, oy + y, *s.get_pixel(x, y));
            }
        }
    };
    blit_fit(&mut out, &img_il, pad, hdr_h, cell_w, cell_h);
    blit_fit(&mut out, &img_xl, pad + cell_w + gap, hdr_h, cell_w, cell_h);
    blit_fit(&mut out, &img_3a, pad, hdr_h + cell_h + gap, cell_w, cell_h);
    blit_fit(&mut out, &img_3b, pad + cell_w + gap, hdr_h + cell_h + gap, cell_w, cell_h);

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    out.save(out_path).map_err(|e| e.to_string())?;
    Ok(VisualProbeMeta {
        path: out_path.to_string_lossy().to_string(),
        kind: "VisualCritiqueSheet".into(),
        width_px: total_w,
        height_px: total_h,
        clip_min: 0.0,
        clip_max: 100.0,
        colormap: "2x2 Diagnostic Dossier".into(),
        summary: format!(
            "Visual Critique Dossier: {:.1}/100 ({} flaw(s), {} high-severity)",
            critique.visual_quality_score, critique.flaw_count, critique.high_severity_count
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};
    use seis_interp::extract_horizon_structure_map;

    #[test]
    fn cartographic_surface_map_probe_renders_shaded_contours_faults_and_closures() {
        let survey = SurvInfo {
            name: "ProbeSurvey".into(),
            inline: RangeStep::new(100, 131, 1),
            crossline: RangeStep::new(200, 231, 1),
            z: ZRange::new(1000.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 18.0,
        };
        let mut hor = Horizon3D::new("TopReservoir", 32, 32, [0.95, 0.72, 0.2, 1.0]);
        for il in 0..32 {
            for xl in 0..32 {
                let di = il as f32 - 16.0;
                let dx = xl as f32 - 16.0;
                // Gentle structural dome -> produces concentric contours + 4-way closure!
                let dome = 28.0 - 10.0 * (-(di * di + dx * dx) / 72.0).exp();
                hor.set(il, xl, dome);
            }
        }
        let map = extract_horizon_structure_map(&hor, &survey);
        let tmp = std::env::temp_dir().join("seistect_test_cartographic_surface_probe.png");
        let meta = render_cartographic_surface_map_png(
            &map,
            &survey,
            Some(&hor),
            &[],
            &[],
            &CartographicMapStyle::default(),
            &tmp,
        )
        .expect("cartographic probe should succeed");
        assert_eq!(meta.kind, "CartographicSurfaceMap");
        assert!(meta.width_px >= 300 && meta.height_px >= 250);
        assert!(meta.summary.contains("shaded=true"));
        assert!(tmp.exists());
        let _ = std::fs::remove_file(tmp);
    }

    #[test]
    fn exported_seismic_section_draws_ar_standard_bottom_left_legend_and_reverses_polarity() {
        let vol = seis_io::generate_synthetic_volume(&seis_io::SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 48,
            ..Default::default()
        });
        let p_rev = std::env::temp_dir().join("seistect_test_ar_sec_rev.png");
        let p_norm = std::env::temp_dir().join("seistect_test_ar_sec_norm.png");
        let meta_rev = render_section_probe_annotated_png_with_polarity(
            &vol,
            SliceAxis::Inline,
            12,
            &[],
            &[],
            &[],
            &[],
            &[],
            ColormapPreset::ArStandard,
            true,
            false,
            None,
            &p_rev,
        )
        .expect("SEG Reverse PNG export");
        let meta_norm = render_section_probe_annotated_png_with_polarity(
            &vol,
            SliceAxis::Inline,
            12,
            &[],
            &[],
            &[],
            &[],
            &[],
            ColormapPreset::ArStandard,
            true,
            true,
            None,
            &p_norm,
        )
        .expect("SEG Normal PNG export");
        assert_eq!(meta_rev.colormap, "AR standard");
        assert_eq!(meta_norm.colormap, "AR standard");
        let img_rev = image::open(&p_rev).expect("open rev").to_rgba8();
        let img_norm = image::open(&p_norm).expect("open norm").to_rgba8();
        // Legend sits inside bottom-left corner of plot (plot_x=64, plot_y=34) with white interior & black border
        let lx = 64 + 8;
        let plot_h = img_rev.height() - 34 - 30;
        let ly = 34 + plot_h - 166 - 8;
        assert_eq!(img_rev.get_pixel(lx, ly).0, [0, 0, 0, 255], "black outer border");
        assert_eq!(img_rev.get_pixel(lx + 4, ly + 4).0, [255, 255, 255, 255], "white background");
        // Legend color bar keeps yellow at top, gray at center, cyan at bottom in BOTH polarities
        let bar_ix = lx + 9 + 4;
        let bar_iy = ly + 27 + 2;
        let bar_ih = 166 - 36 - 4;
        assert_eq!(img_rev.get_pixel(bar_ix, bar_iy).0, [0xF7, 0xCE, 0x00, 255]);
        assert_eq!(img_norm.get_pixel(bar_ix, bar_iy).0, [0xF7, 0xCE, 0x00, 255]);
        assert_eq!(img_rev.get_pixel(bar_ix, bar_iy + bar_ih - 1).0, [0x95, 0xF5, 0xF7, 255]);
        assert_eq!(img_norm.get_pixel(bar_ix, bar_iy + bar_ih - 1).0, [0x95, 0xF5, 0xF7, 255]);
        // Switching polarity flips seismic raster pixels outside the legend without modifying source volume
        let mut diff_px = 0usize;
        for y in 34..(34 + 160) {
            for x in (64 + 180)..(64 + 380) {
                if img_rev.get_pixel(x, y) != img_norm.get_pixel(x, y) {
                    diff_px += 1;
                }
            }
        }
        assert!(diff_px > 500, "polarity reversal must flip displayed seismic section colors");
        let _ = std::fs::remove_file(p_rev);
        let _ = std::fs::remove_file(p_norm);
    }

    #[test]
    fn zslice_polygon_depth_filter_skips_distant_polygons_and_clamps_cartographic_closure_labels() {
        let vol = seis_io::generate_synthetic_volume(&seis_io::SyntheticConfig {
            n_il: 32,
            n_xl: 32,
            n_z: 100,
            ..Default::default()
        });
        let p_far = std::env::temp_dir().join("seistect_test_zslice_poly_far.png");
        let p_near = std::env::temp_dir().join("seistect_test_zslice_poly_near.png");
        let mut far_poly = Polygon3D::new("SeafloorClosure", "Closure", [0.0, 1.0, 0.0, 1.0]);
        far_poly.closed = true;
        far_poly.vertices = vec![
            [6.0, 6.0, 8.0],
            [6.0, 26.0, 8.0],
            [26.0, 26.0, 8.0],
            [26.0, 6.0, 8.0],
        ];
        let mut near_poly = far_poly.clone();
        for v in &mut near_poly.vertices {
            v[2] = 51.0;
        }
        render_section_probe_annotated_png(
            &vol,
            SliceAxis::ZSlice,
            50,
            &[],
            &[],
            &[],
            &[far_poly],
            &[],
            ColormapPreset::ArStandard,
            true,
            None,
            &p_far,
        )
        .expect("far zslice ok");
        render_section_probe_annotated_png(
            &vol,
            SliceAxis::ZSlice,
            50,
            &[],
            &[],
            &[],
            &[near_poly],
            &[],
            ColormapPreset::ArStandard,
            true,
            None,
            &p_near,
        )
        .expect("near zslice ok");

        let count_green = |path: &std::path::Path| -> usize {
            let img = image::open(path).unwrap().to_rgba8();
            img.pixels()
                .filter(|p| p.0[1] > 235 && p.0[0] < 30 && p.0[2] < 30)
                .count()
        };
        assert_eq!(
            count_green(&p_far),
            0,
            "Polygon at z=8 must NOT be drawn on ZSlice z=50"
        );
        assert!(
            count_green(&p_near) > 40,
            "Polygon at z=51 MUST be drawn on ZSlice z=50"
        );
        let _ = std::fs::remove_file(p_far);
        let _ = std::fs::remove_file(p_near);

        // Cartographic closure label clamping: dome near right edge must not bleed into colorbar!
        let survey = vol.survey();
        let mut hor = Horizon3D::new("RightEdgeDome", 32, 32, [0.95, 0.72, 0.2, 1.0]);
        for il in 0..32 {
            for xl in 0..32 {
                let di = il as f32 - 16.0;
                let dx = xl as f32 - 27.0;
                let dome = 40.0 - 12.0 * (-(di * di + dx * dx) / 36.0).exp();
                hor.set(il, xl, dome);
            }
        }
        let map = extract_horizon_structure_map(&hor, survey);
        let p_map = std::env::temp_dir().join("seistect_test_closure_clamp.png");
        let meta = render_cartographic_surface_map_png(
            &map,
            survey,
            Some(&hor),
            &[],
            &[],
            &CartographicMapStyle::default(),
            &p_map,
        )
        .expect("right-edge dome cartographic render ok");
        let img = image::open(&p_map).unwrap().to_rgba8();
        // Right colorbar region starts at pad_l + plot_w = total_w - (bar_gap + bar_w + pad_r) = total_w - 92
        let cb_start_x = meta.width_px.saturating_sub(92);
        let mut cyan_bleed = 0usize;
        for y in 36..(meta.height_px.saturating_sub(26)) {
            for x in cb_start_x..meta.width_px {
                let px = img.get_pixel(x, y).0;
                if px[0] == 125 && px[1] == 243 && px[2] == 255 {
                    cyan_bleed += 1;
                }
            }
        }
        assert_eq!(
            cyan_bleed, 0,
            "Closure label pill must NEVER bleed over the right-hand colorbar"
        );
        let _ = std::fs::remove_file(p_map);
    }

    #[test]
    fn discrete_facies_probe_overrides_seismic_colormap_and_uses_nearest_categorical_palette() {
        let survey = SurvInfo {
            name: "FaciesProbe".into(),
            inline: seis_core::RangeStep::new(100, 115, 1),
            crossline: seis_core::RangeStep::new(200, 215, 1),
            z: seis_core::ZRange::new(0.0, 4.0, 24),
            z_domain: seis_core::ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut brick = seis_core::VolumeBrick::zeros(16, 16, 24);
        for il in 0..16 {
            for xl in 0..16 {
                for z in 0..24 {
                    let v = if z < 4 { -1.0 } else { ((z - 4) / 4).min(5) as f32 };
                    brick.set(il, xl, z, v);
                }
            }
        }
        let store = seis_io::InMemoryVolume::new(survey, brick);
        let p = std::env::temp_dir().join("seistect_test_discrete_facies_probe.png");
        let meta = render_section_probe_annotated_png(
            &store,
            SliceAxis::Inline,
            8,
            &[],
            &[],
            &[],
            &[],
            &[],
            ColormapPreset::ArStandard,
            true, // intentionally passed symmetric ArStandard (as kernel.rs does for names containing "seismic")
            None,
            &p,
        )
        .expect("discrete facies probe renders cleanly");
        assert_eq!(meta.colormap, "Discrete Facies");
        assert!((meta.clip_min - 0.0).abs() < 1e-4);
        assert!((meta.clip_max - 4.0).abs() < 1e-4);
        let img = image::open(&p).expect("open facies png").to_rgba8();
        // Top mute band (z=0..3) must be dark charcoal [18, 22, 30, 255]
        assert_eq!(img.get_pixel(64 + 20, 34 + 5).0, [18, 22, 30, 255]);
        let _ = std::fs::remove_file(p);
    }
}
