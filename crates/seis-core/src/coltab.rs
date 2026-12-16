use serde::{Deserialize, Serialize};

/// Industry-standard seismic & attribute colormaps (`ColTab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColormapPreset {
    /// Classic Red-White-Blue seismic amplitude colormap.
    SeismicRwb,
    /// Blue-White-Red seismic amplitude colormap.
    SeismicBwr,
    /// Black-Gray-White seismic / structural colormap.
    Grayscale,
    /// High-contrast rainbow spectrum (popular for horizon/frequency/energy).
    Spectrum,
    /// Perceptually uniform Viridis (great for energy/envelope).
    Viridis,
    /// Perceptually vivid Turbo.
    Turbo,
    /// Coherence / Similarity highlight (black discontinuities -> white/transparent background).
    Coherence,
}

impl ColormapPreset {
    pub const ALL: [Self; 7] = [
        Self::SeismicRwb,
        Self::SeismicBwr,
        Self::Grayscale,
        Self::Spectrum,
        Self::Viridis,
        Self::Turbo,
        Self::Coherence,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::SeismicRwb => "Seismic (RWB)",
            Self::SeismicBwr => "Seismic (BWR)",
            Self::Grayscale => "Grayscale",
            Self::Spectrum => "Spectrum",
            Self::Viridis => "Viridis",
            Self::Turbo => "Turbo",
            Self::Coherence => "Coherence (Faults)",
        }
    }

    /// Evaluate the colormap at normalized position `t` in `[0.0, 1.0]`.
    pub fn sample_rgba(self, t: f32) -> [u8; 4] {
        let t = t.clamp(0.0, 1.0);
        let stops: &[(f32, [f32; 4])] = match self {
            Self::SeismicRwb => &[
                (0.00, [0.55, 0.00, 0.05, 1.0]),
                (0.25, [0.88, 0.22, 0.16, 1.0]),
                (0.50, [0.97, 0.97, 0.97, 1.0]),
                (0.75, [0.16, 0.45, 0.85, 1.0]),
                (1.00, [0.02, 0.12, 0.45, 1.0]),
            ],
            Self::SeismicBwr => &[
                (0.00, [0.02, 0.12, 0.45, 1.0]),
                (0.25, [0.16, 0.45, 0.85, 1.0]),
                (0.50, [0.97, 0.97, 0.97, 1.0]),
                (0.75, [0.88, 0.22, 0.16, 1.0]),
                (1.00, [0.55, 0.00, 0.05, 1.0]),
            ],
            Self::Grayscale => &[
                (0.00, [0.02, 0.02, 0.02, 1.0]),
                (0.50, [0.50, 0.50, 0.50, 1.0]),
                (1.00, [0.98, 0.98, 0.98, 1.0]),
            ],
            Self::Spectrum => &[
                (0.00, [0.16, 0.04, 0.36, 1.0]),
                (0.22, [0.06, 0.35, 0.85, 1.0]),
                (0.45, [0.05, 0.78, 0.65, 1.0]),
                (0.68, [0.95, 0.86, 0.15, 1.0]),
                (0.86, [0.95, 0.35, 0.08, 1.0]),
                (1.00, [0.65, 0.02, 0.08, 1.0]),
            ],
            Self::Viridis => &[
                (0.00, [0.267, 0.005, 0.329, 1.0]),
                (0.25, [0.230, 0.322, 0.546, 1.0]),
                (0.50, [0.128, 0.567, 0.551, 1.0]),
                (0.75, [0.369, 0.789, 0.383, 1.0]),
                (1.00, [0.993, 0.906, 0.144, 1.0]),
            ],
            Self::Turbo => &[
                (0.00, [0.190, 0.072, 0.232, 1.0]),
                (0.20, [0.244, 0.435, 0.946, 1.0]),
                (0.40, [0.105, 0.808, 0.650, 1.0]),
                (0.60, [0.644, 0.958, 0.246, 1.0]),
                (0.80, [0.984, 0.491, 0.130, 1.0]),
                (1.00, [0.480, 0.016, 0.011, 1.0]),
            ],
            Self::Coherence => &[
                // Low similarity (faults/edges) = opaque dark/crimson; high similarity = subtle transparent white
                (0.00, [0.05, 0.02, 0.05, 1.0]),
                (0.35, [0.35, 0.05, 0.10, 0.92]),
                (0.65, [0.85, 0.65, 0.25, 0.45]),
                (0.82, [0.95, 0.95, 0.95, 0.08]),
                (1.00, [1.00, 1.00, 1.00, 0.00]),
            ],
        };

        let rgba = eval_gradient(stops, t);
        [
            (rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            (rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }
}

fn eval_gradient(stops: &[(f32, [f32; 4])], t: f32) -> [f32; 4] {
    if t <= stops[0].0 {
        return stops[0].1;
    }
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = ((t - t0) / (t1 - t0).max(1e-6)).clamp(0.0, 1.0);
            return [
                c0[0] + (c1[0] - c0[0]) * f,
                c0[1] + (c1[1] - c0[1]) * f,
                c0[2] + (c1[2] - c0[2]) * f,
                c0[3] + (c1[3] - c0[3]) * f,
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// Transfer function parameters mapping scalar seismic/attribute values to RGBA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorMapper {
    pub preset: ColormapPreset,
    pub clip_min: f32,
    pub clip_max: f32,
    pub symmetric: bool,
    pub reverse: bool,
    pub opacity: f32,
}

impl Default for ColorMapper {
    fn default() -> Self {
        Self {
            preset: ColormapPreset::SeismicRwb,
            clip_min: -1.0,
            clip_max: 1.0,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
        }
    }
}

impl ColorMapper {
    pub fn build_lut_256(&self) -> [[u8; 4]; 256] {
        let mut lut = [[0u8; 4]; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let mut t = i as f32 / 255.0;
            if self.reverse {
                t = 1.0 - t;
            }
            *slot = self.preset.sample_rgba(t);
        }
        lut
    }

    pub fn effective_range(&self) -> (f32, f32) {
        if self.symmetric {
            let bound = self.clip_min.abs().max(self.clip_max.abs()).max(1e-6);
            (-bound, bound)
        } else {
            let lo = self.clip_min.min(self.clip_max);
            let hi = self.clip_max.max(lo + 1e-6);
            (lo, hi)
        }
    }

    /// Map a single scalar value directly to an RGBA `[u8; 4]` pixel.
    #[inline]
    pub fn map_rgba(&self, value: f32) -> [u8; 4] {
        if !value.is_finite() {
            return [0, 0, 0, 0];
        }
        let (lo, hi) = self.effective_range();
        let mut t = ((value - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
        if self.reverse {
            t = 1.0 - t;
        }
        let mut rgba = self.preset.sample_rgba(t);
        rgba[3] = ((rgba[3] as f32) * self.opacity.clamp(0.0, 1.0)).round() as u8;
        rgba
    }
}
