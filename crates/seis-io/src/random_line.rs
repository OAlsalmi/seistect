use std::collections::HashMap;

use rayon::prelude::*;
use seis_core::{SliceAxis, SliceData, TrcKeyZSampling, VolumeBrick};

use crate::bricked::DEFAULT_BRICK_DIM;
use crate::volume::VolumeStore;

/// Extracted 2D arbitrary/random line traverse through a 3D seismic volume.
#[derive(Debug, Clone)]
pub struct RandomLineSection {
    /// Sampled `(il_f, xl_f)` positions along the traverse.
    pub trace_coords: Vec<[f32; 2]>,
    /// 2D seismic section (`width = trace_coords.len()`, `height = n_z`).
    pub slice: SliceData,
}

impl RandomLineSection {
    pub fn empty() -> Self {
        Self {
            trace_coords: Vec::new(),
            slice: SliceData::new(SliceAxis::Inline, 0, 0, 0, Vec::new()),
        }
    }
}

/// Extract a 2D arbitrary traverse section along ordered `(il_f, xl_f)` waypoints
/// using horizontal bilinear trace interpolation.
///
/// Groups unique bilinear stencil traces by `64×64` brick column so out-of-core `SEISBRK2`
/// volumes read each touched brick column once in parallel instead of issuing thousands of
/// redundant sequential `read_trace` calls.
pub fn extract_random_line(
    volume: &dyn VolumeStore,
    waypoints: &[[f32; 2]],
) -> RandomLineSection {
    let survey = volume.survey();
    let max_il = survey.n_il().saturating_sub(1) as f32;
    let max_xl = survey.n_xl().saturating_sub(1) as f32;
    let n_z = survey.n_z();
    if survey.n_il() == 0 || survey.n_xl() == 0 || n_z == 0 {
        return RandomLineSection::empty();
    }

    let mut coords: Vec<[f32; 2]> = Vec::new();
    for seg in waypoints.windows(2) {
        let a = seg[0];
        let b = seg[1];
        if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
            continue;
        }
        let di = b[0] - a[0];
        let dx = b[1] - a[1];
        let dist = (di * di + dx * dx).sqrt();
        let steps = (dist.ceil() as usize).clamp(1, 16_384);
        let start_k = if coords.is_empty() { 0 } else { 1 };
        for k in start_k..=steps {
            let t = k as f32 / steps as f32;
            coords.push([
                (a[0] + di * t).clamp(0.0, max_il),
                (a[1] + dx * t).clamp(0.0, max_xl),
            ]);
        }
    }

    if coords.is_empty() {
        coords.push([max_il * 0.5, max_xl * 0.5]);
    }

    let width = coords.len();
    let max_il_u = survey.n_il().saturating_sub(1);
    let max_xl_u = survey.n_xl().saturating_sub(1);
    let b = DEFAULT_BRICK_DIM;

    // Collect minimal bounding box `[il_min..=il_max, xl_min..=xl_max]` per touched brick column.
    let mut col_boxes: HashMap<(usize, usize), (usize, usize, usize, usize)> = HashMap::new();
    let mut note_pt = |il: usize, xl: usize| {
        let key = (il / b, xl / b);
        col_boxes
            .entry(key)
            .and_modify(|bb| {
                bb.0 = bb.0.min(il);
                bb.1 = bb.1.max(il);
                bb.2 = bb.2.min(xl);
                bb.3 = bb.3.max(xl);
            })
            .or_insert((il, il, xl, xl));
    };

    for &[il_f, xl_f] in &coords {
        let i0 = (il_f.floor().max(0.0) as usize).min(max_il_u);
        let i1 = (i0 + 1).min(max_il_u);
        let x0 = (xl_f.floor().max(0.0) as usize).min(max_xl_u);
        let x1 = (x0 + 1).min(max_xl_u);
        note_pt(i0, x0);
        note_pt(i1, x0);
        note_pt(i0, x1);
        note_pt(i1, x1);
    }

    // Fetch each touched brick column's tight sub-ROI once (parallel across columns).
    let col_list: Vec<((usize, usize), (usize, usize, usize, usize))> =
        col_boxes.into_iter().collect();
    let col_bricks: HashMap<(usize, usize), (usize, usize, VolumeBrick)> = col_list
        .into_par_iter()
        .map(|(key, (i0, i1, x0, x1))| {
            let samp = TrcKeyZSampling {
                il_start: i0,
                il_end: i1 + 1,
                xl_start: x0,
                xl_end: x1 + 1,
                z_start: 0,
                z_end: n_z,
            };
            let brick = volume.read_brick(samp);
            (key, (i0, x0, brick))
        })
        .collect();

    let lookup_trace = |il: usize, xl: usize| -> &[f32] {
        let (i0, x0, brick) = &col_bricks[&(il / b, xl / b)];
        brick.trace(il - *i0, xl - *x0)
    };

    // Assemble rows in parallel (`values[z * width + x_pos]`).
    let mut values = vec![0.0f32; width * n_z];
    let stencil: Vec<(usize, usize, usize, usize, f32, f32)> = coords
        .iter()
        .map(|&[il_f, xl_f]| {
            let i0 = (il_f.floor().max(0.0) as usize).min(max_il_u);
            let i1 = (i0 + 1).min(max_il_u);
            let x0 = (xl_f.floor().max(0.0) as usize).min(max_xl_u);
            let x1 = (x0 + 1).min(max_xl_u);
            let fi = (il_f - i0 as f32).clamp(0.0, 1.0);
            let fx = (xl_f - x0 as f32).clamp(0.0, 1.0);
            (i0, i1, x0, x1, fi, fx)
        })
        .collect();

    values
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(z, row)| {
            for (x_pos, &(i0, i1, x0, x1, fi, fx)) in stencil.iter().enumerate() {
                let v00 = lookup_trace(i0, x0)[z];
                let v10 = lookup_trace(i1, x0)[z];
                let v01 = lookup_trace(i0, x1)[z];
                let v11 = lookup_trace(i1, x1)[z];
                let v0 = v00 * (1.0 - fx) + v01 * fx;
                let v1 = v10 * (1.0 - fx) + v11 * fx;
                row[x_pos] = v0 * (1.0 - fi) + v1 * fi;
            }
        });

    RandomLineSection {
        trace_coords: coords,
        slice: SliceData::new(SliceAxis::Inline, 0, width, n_z, values),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic::{SyntheticConfig, generate_synthetic_volume};

    #[test]
    fn random_line_extracts_diagonal_traverse() {
        let vol = generate_synthetic_volume(&SyntheticConfig {
            n_il: 24,
            n_xl: 24,
            n_z: 64,
            ..Default::default()
        });
        let section = extract_random_line(&vol, &[[2.0, 2.0], [12.0, 18.0], [22.0, 20.0]]);
        assert!(section.trace_coords.len() > 20);
        assert_eq!(section.slice.width, section.trace_coords.len());
        assert_eq!(section.slice.height, 64);
        assert!(section.slice.rms > 0.01);
    }
}
