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
