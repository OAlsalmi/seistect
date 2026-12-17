use std::path::Path;

use image::{Rgba, RgbaImage};
use seis_core::{ColorMapper, ColormapPreset, SliceAxis};
use seis_interp::{Horizon3D, HorizonAttributeMap, WellBore};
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

    // Upscale cleanly to >= 512px wide for crisp agent vision inspection
    let scale_x = ((512 / slice.width.max(1)) as u32).clamp(1, 4);
    let scale_y = ((384 / slice.height.max(1)) as u32).clamp(1, 4);
    let plot_w = (slice.width as u32) * scale_x;
    let plot_h = (slice.height as u32) * scale_y;
    let bar_w = 18u32;
    let mut img = RgbaImage::new(plot_w + bar_w + 4, plot_h);

    for y in 0..plot_h {
        let sy = (y / scale_y) as usize;
        for x in 0..plot_w {
            let sx = (x / scale_x) as usize;
            let v = slice.values[sy * slice.width + sx];
            img.put_pixel(x, y, Rgba(mapper.map_rgba(v)));
        }
    }

    draw_grid_overlay(&mut img, plot_w, plot_h);

    // Overlay horizons
    for h in horizons {
        let col = [
            (h.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (h.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (h.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        match axis {
            SliceAxis::Inline => {
                let il = index.min(h.n_il.saturating_sub(1));
                for xl in 0..h.n_xl.min(slice.width) {
                    if let Some(zf) = h.get(il, xl) {
                        let px = (xl as u32 * scale_x + scale_x / 2) as i32;
                        let py = (zf * scale_y as f32).round() as i32;
                        draw_disc(&mut img, px, py, 2, col);
                    }
                }
            }
            SliceAxis::Crossline => {
                let xl = index.min(h.n_xl.saturating_sub(1));
                for il in 0..h.n_il.min(slice.width) {
                    if let Some(zf) = h.get(il, xl) {
                        let px = (il as u32 * scale_x + scale_x / 2) as i32;
                        let py = (zf * scale_y as f32).round() as i32;
                        draw_disc(&mut img, px, py, 2, col);
                    }
                }
            }
            SliceAxis::ZSlice => {
                let z_target = index as f32;
                for il in 0..h.n_il.min(slice.height) {
                    for xl in 0..h.n_xl.min(slice.width) {
                        if let Some(zf) = h.get(il, xl)
                            && (zf - z_target).abs() <= 1.25
                        {
                            let px = (xl as u32 * scale_x + scale_x / 2) as i32;
                            let py = (il as u32 * scale_y + scale_y / 2) as i32;
                            draw_disc(&mut img, px, py, 2, col);
                        }
                    }
                }
            }
        }
    }

    // Overlay wells intersecting within +/- 3 traces of the slice
    for w in wells {
        let Some(&top) = w.trajectory.first() else {
            continue;
        };
        let col = [
            (w.color[0].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[1].clamp(0.0, 1.0) * 255.0) as u8,
            (w.color[2].clamp(0.0, 1.0) * 255.0) as u8,
            255u8,
        ];
        match axis {
            SliceAxis::Inline if (top[0] - index as f32).abs() <= 3.0 => {
                let px = (top[1] * scale_x as f32).round().clamp(0.0, (plot_w - 1) as f32) as u32;
                for y in 0..plot_h {
                    img.put_pixel(px, y, Rgba(col));
                }
            }
            SliceAxis::Crossline if (top[1] - index as f32).abs() <= 3.0 => {
                let px = (top[0] * scale_x as f32).round().clamp(0.0, (plot_w - 1) as f32) as u32;
                for y in 0..plot_h {
                    img.put_pixel(px, y, Rgba(col));
                }
            }
            SliceAxis::ZSlice => {
                let px = (top[1] * scale_x as f32).round() as i32;
                let py = (top[0] * scale_y as f32).round() as i32;
                draw_disc(&mut img, px, py, 5, [255, 255, 255, 255]);
                draw_disc(&mut img, px, py, 3, col);
            }
            _ => {}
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
        kind: format!("{:?}", axis),
        width_px: img.width(),
        height_px: img.height(),
        clip_min: lo,
        clip_max: hi,
        colormap: colormap.name().to_string(),
        summary: format!(
            "{:?} index {} ({}x{} samples) rendered with grid + colorbar + {} horizons + {} wells",
            axis,
            index,
            slice.width,
            slice.height,
            horizons.len(),
            wells.len()
        ),
    })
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
