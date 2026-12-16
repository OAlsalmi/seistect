use seis_core::{SliceAxis, SliceData};

use crate::volume::VolumeStore;

/// Extracted 2D arbitrary/random line traverse through a 3D seismic volume.
#[derive(Debug, Clone)]
pub struct RandomLineSection {
    /// Sampled `(il_f, xl_f)` positions along the traverse.
    pub trace_coords: Vec<[f32; 2]>,
    /// 2D seismic section (`width = trace_coords.len()`, `height = n_z`).
    pub slice: SliceData,
}

/// Extract a 2D arbitrary traverse section along ordered `(il_f, xl_f)` waypoints
/// using horizontal bilinear trace interpolation.
pub fn extract_random_line(
    volume: &dyn VolumeStore,
    waypoints: &[[f32; 2]],
) -> RandomLineSection {
    let survey = volume.survey();
    let max_il = survey.n_il().saturating_sub(1) as f32;
    let max_xl = survey.n_xl().saturating_sub(1) as f32;
    let n_z = survey.n_z();
    if survey.n_il() == 0 || survey.n_xl() == 0 || n_z == 0 {
        return RandomLineSection {
            trace_coords: Vec::new(),
            slice: SliceData::new(SliceAxis::Inline, 0, 0, 0, Vec::new()),
        };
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
    let mut values = vec![0.0f32; width * n_z];

    for (x_pos, &[il_f, xl_f]) in coords.iter().enumerate() {
        let i0 = (il_f.floor().max(0.0) as usize).min(survey.n_il().saturating_sub(1));
        let i1 = (i0 + 1).min(survey.n_il().saturating_sub(1));
        let x0 = (xl_f.floor().max(0.0) as usize).min(survey.n_xl().saturating_sub(1));
        let x1 = (x0 + 1).min(survey.n_xl().saturating_sub(1));
        let fi = (il_f - i0 as f32).clamp(0.0, 1.0);
        let fx = (xl_f - x0 as f32).clamp(0.0, 1.0);

        let t00 = volume.read_trace(i0, x0);
        let t10 = volume.read_trace(i1, x0);
        let t01 = volume.read_trace(i0, x1);
        let t11 = volume.read_trace(i1, x1);

        for z in 0..n_z {
            let v00 = t00.get(z).copied().unwrap_or(0.0);
            let v01 = t01.get(z).copied().unwrap_or(0.0);
            let v10 = t10.get(z).copied().unwrap_or(0.0);
            let v11 = t11.get(z).copied().unwrap_or(0.0);
            let v0 = v00 * (1.0 - fx) + v01 * fx;
            let v1 = v10 * (1.0 - fx) + v11 * fx;
            values[z * width + x_pos] = v0 * (1.0 - fi) + v1 * fi;
        }
    }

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
