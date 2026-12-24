use serde::{Deserialize, Serialize};

/// Zero-phase seismic display polarity convention (non-destructive; never mutates disk data).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SeismicPolarity {
    /// Reverse SEG polarity (default): decrease in AI (Soft) -> positive (+, peak, warm colors);
    /// increase in AI (Hard) -> negative (−, trough, cool colors).
    #[default]
    SegReverse,
    /// Conventional SEG normal polarity: increase in AI (Hard) -> positive (+, peak, warm colors);
    /// decrease in AI (Soft) -> negative (−, trough, cool colors).
    SegNormal,
}

impl SeismicPolarity {
    #[inline]
    pub const fn from_reverse_flag(reverse: bool) -> Self {
        if reverse {
            Self::SegNormal
        } else {
            Self::SegReverse
        }
    }

    #[inline]
    pub const fn is_normal(self) -> bool {
        matches!(self, Self::SegNormal)
    }

    #[inline]
    pub const fn sign_multiplier(self) -> f32 {
        match self {
            Self::SegReverse => 1.0,
            Self::SegNormal => -1.0,
        }
    }

    #[inline]
    pub const fn toggle(self) -> Self {
        match self {
            Self::SegReverse => Self::SegNormal,
            Self::SegNormal => Self::SegReverse,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SegReverse => "SEG Reverse",
            Self::SegNormal => "SEG Normal",
        }
    }

    /// Upper (positive / warm) acoustic impedance label text (arrow drawn separately).
    #[inline]
    pub const fn upper_ai_text(self) -> &'static str {
        match self {
            Self::SegReverse => "AI (Soft)",
            Self::SegNormal => "AI (Hard)",
        }
    }

    /// Lower (negative / cool) acoustic impedance label text (arrow drawn separately).
    #[inline]
    pub const fn lower_ai_text(self) -> &'static str {
        match self {
            Self::SegReverse => "AI (Hard)",
            Self::SegNormal => "AI (Soft)",
        }
    }

    /// True if the upper AI arrow points downward (`↓`), false if upward (`↑`).
    #[inline]
    pub const fn upper_arrow_down(self) -> bool {
        matches!(self, Self::SegReverse)
    }

    /// True if the lower AI arrow points downward (`↓`), false if upward (`↑`).
    #[inline]
    pub const fn lower_arrow_down(self) -> bool {
        matches!(self, Self::SegNormal)
    }
}

const fn hex_rgba(rgb: u32) -> [f32; 4] {
    [
        ((rgb >> 16) & 0xff) as f32 / 255.0,
        ((rgb >> 8) & 0xff) as f32 / 255.0,
        (rgb & 0xff) as f32 / 255.0,
        1.0,
    ]
}

/// Industry-standard seismic & attribute colormaps (`ColTab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColormapPreset {
    /// AR standard zero-phase seismic amplitude colormap (yellow max positive -> neutral gray zero -> light cyan max negative).
    ArStandard,
    /// Petrel-standard Red-White-Black seismic amplitude colormap (crisp black peaks, red troughs).
    PetrelRwb,
    /// Classic Red-White-Blue seismic amplitude colormap (tight neutral band, high reflector contrast).
    SeismicRwb,
    /// Classic Blue-White-Red seismic amplitude colormap.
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
    /// GMT / QGIS-style hypsometric structural terrain ramp (deep basin -> shelf -> warm ridge crest).
    Terrain,
    /// Fabio Crameri's perceptually uniform scientific Roma colormap (zero rainbow artifacts, crisp contours).
    Roma,
    /// Petrel-inspired structural time/depth ramp (rich indigo lows -> royal blue -> cyan -> emerald -> warm gold/crimson highs).
    PetrelStructure,
    /// OpendTect-inspired crisp horizon palette (deep violet-navy lows -> cobalt -> azure -> emerald -> warm yellow/red highs).
    OpendTect,
    /// Fabio Crameri's perceptually uniform Batlow earth/ocean scientific palette (publication-grade, zero banding).
    Batlow,
}

impl ColormapPreset {
    pub const ALL: [Self; 14] = [
        Self::ArStandard,
        Self::PetrelStructure,
        Self::OpendTect,
        Self::Roma,
        Self::Batlow,
        Self::Terrain,
        Self::PetrelRwb,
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
            Self::ArStandard => "AR standard",
            Self::PetrelRwb => "Petrel (Red-White-Black)",
            Self::SeismicRwb => "Seismic (RWB)",
            Self::SeismicBwr => "Seismic (BWR)",
            Self::Grayscale => "Grayscale",
            Self::Spectrum => "Spectrum",
            Self::Viridis => "Viridis",
            Self::Turbo => "Turbo",
            Self::Coherence => "Coherence (Faults)",
            Self::Terrain => "Terrain (Hypsometric)",
            Self::Roma => "Roma (Scientific)",
            Self::PetrelStructure => "Petrel Structure",
            Self::OpendTect => "OpendTect Horizon",
            Self::Batlow => "Batlow (Scientific)",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            Self::ArStandard => "AR Std",
            Self::PetrelRwb => "Petrel",
            Self::SeismicRwb => "RWB",
            Self::SeismicBwr => "BWR",
            Self::Grayscale => "Gray",
            Self::Spectrum => "Spectrum",
            Self::Viridis => "Viridis",
            Self::Turbo => "Turbo",
            Self::Coherence => "Coherence",
            Self::Terrain => "Terrain",
            Self::Roma => "Roma",
            Self::PetrelStructure => "Petrel Str",
            Self::OpendTect => "OpendTect",
            Self::Batlow => "Batlow",
        }
    }

    /// Evaluate the colormap at normalized position `t` in `[0.0, 1.0]`.
    pub fn sample_rgba(self, t: f32) -> [u8; 4] {
        let t = t.clamp(0.0, 1.0);
        let stops: &[(f32, [f32; 4])] = match self {
            Self::ArStandard => &[
                // Exact AR standard seismic amplitude stops (t=0.0 bottom 100% max negative -> t=1.0 top 0% max positive)
                (0.00, hex_rgba(0x95F5F7)), // 100% max negative (light cyan)
                (0.06, hex_rgba(0x89D0F7)), //  94%
                (0.13, hex_rgba(0x61A0E4)), //  87%
                (0.20, hex_rgba(0x466ADB)), //  80%
                (0.27, hex_rgba(0x253DCA)), //  73%
                (0.31, hex_rgba(0x0508B6)), //  69%
                (0.35, hex_rgba(0x1C1F8F)), //  65%
                (0.40, hex_rgba(0x514E71)), //  60%
                (0.45, hex_rgba(0x716F73)), //  55%
                (0.50, hex_rgba(0xCACACA)), //  50% zero amplitude (neutral gray)
                (0.56, hex_rgba(0xA0997D)), //  44%
                (0.61, hex_rgba(0x7B5E36)), //  39%
                (0.65, hex_rgba(0x793406)), //  35%
                (0.73, hex_rgba(0xC00901)), //  27%
                (0.79, hex_rgba(0xD64E01)), //  21%
                (0.86, hex_rgba(0xDF7F01)), //  14%
                (0.94, hex_rgba(0xEEA005)), //   6%
                (1.00, hex_rgba(0xF7CE00)), //   0% max positive (yellow)
            ],
            Self::PetrelRwb => &[
                // Authentic Petrel Seismic Default: deep crimson trough -> tight crisp white zero -> jet charcoal peak
                (0.00, [0.48, 0.00, 0.02, 1.0]),
                (0.18, [0.80, 0.08, 0.08, 1.0]),
                (0.38, [0.95, 0.44, 0.34, 1.0]),
                (0.47, [0.97, 0.96, 0.95, 1.0]),
                (0.53, [0.97, 0.96, 0.95, 1.0]),
                (0.62, [0.58, 0.60, 0.64, 1.0]),
                (0.80, [0.16, 0.18, 0.22, 1.0]),
                (1.00, [0.02, 0.03, 0.05, 1.0]),
            ],
            Self::SeismicRwb => &[
                (0.00, [0.46, 0.00, 0.04, 1.0]),
                (0.20, [0.82, 0.12, 0.10, 1.0]),
                (0.40, [0.95, 0.56, 0.48, 1.0]),
                (0.48, [0.96, 0.96, 0.97, 1.0]),
                (0.52, [0.96, 0.96, 0.97, 1.0]),
                (0.60, [0.45, 0.66, 0.93, 1.0]),
                (0.80, [0.10, 0.34, 0.78, 1.0]),
                (1.00, [0.02, 0.08, 0.36, 1.0]),
            ],
            Self::SeismicBwr => &[
                (0.00, [0.02, 0.08, 0.36, 1.0]),
                (0.20, [0.10, 0.34, 0.78, 1.0]),
                (0.40, [0.45, 0.66, 0.93, 1.0]),
                (0.48, [0.96, 0.96, 0.97, 1.0]),
                (0.52, [0.96, 0.96, 0.97, 1.0]),
                (0.60, [0.95, 0.56, 0.48, 1.0]),
                (0.80, [0.82, 0.12, 0.10, 1.0]),
                (1.00, [0.46, 0.00, 0.04, 1.0]),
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
            Self::Terrain => &[
                // Classic GMT / QGIS structural elevation hypsometric ramp (deep blue lows -> sunlit ivory highs)
                (0.00, [0.10, 0.19, 0.42, 1.0]),
                (0.18, [0.14, 0.40, 0.62, 1.0]),
                (0.36, [0.22, 0.63, 0.59, 1.0]),
                (0.54, [0.56, 0.77, 0.44, 1.0]),
                (0.72, [0.89, 0.79, 0.44, 1.0]),
                (0.88, [0.80, 0.50, 0.30, 1.0]),
                (1.00, [0.95, 0.92, 0.87, 1.0]),
            ],
            Self::Roma => &[
                // Crameri Roma (scientific geoscience standard: deep terracotta -> ochre -> sage -> teal -> cobalt)
                (0.00, [0.49, 0.09, 0.05, 1.0]),
                (0.15, [0.74, 0.29, 0.10, 1.0]),
                (0.32, [0.88, 0.63, 0.26, 1.0]),
                (0.50, [0.83, 0.87, 0.63, 1.0]),
                (0.68, [0.44, 0.77, 0.69, 1.0]),
                (0.84, [0.22, 0.52, 0.74, 1.0]),
                (1.00, [0.10, 0.20, 0.60, 1.0]),
            ],
            Self::PetrelStructure => &[
                // Petrel classic Time/Depth horizon structure palette (t=0 deep basin -> t=1 structural high)
                // Balanced luminance & chroma so engraved contours stay sharp across every depth band.
                (0.00, hex_rgba(0x1E1B5E)), // Deep basin midnight indigo
                (0.14, hex_rgba(0x1D4ED8)), // Rich structural low cobalt
                (0.28, hex_rgba(0x0284C7)), // Deep marine azure
                (0.42, hex_rgba(0x14B8A6)), // Shelf teal-turquoise
                (0.56, hex_rgba(0x4ADE80)), // Clean mid-flank emerald (non-neon)
                (0.70, hex_rgba(0xEAB308)), // Upper flank warm gold
                (0.84, hex_rgba(0xF97316)), // Crest amber-tangerine
                (0.94, hex_rgba(0xDC2626)), // Structural high crimson
                (1.00, hex_rgba(0x991B1B)), // Peak anticline deep ruby
            ],
            Self::OpendTect => &[
                // OpendTect classic horizon palette (t=0 deep violet-blue -> t=1 sunlit yellow/orange/red)
                (0.00, hex_rgba(0x2E1065)), // Deep trough violet
                (0.15, hex_rgba(0x2563EB)), // Cobalt blue
                (0.32, hex_rgba(0x0EA5E9)), // Crisp sky blue
                (0.48, hex_rgba(0x10B981)), // Balanced emerald green
                (0.64, hex_rgba(0xA3E635)), // Olive-lime transition
                (0.78, hex_rgba(0xFACC15)), // Bright structural yellow
                (0.90, hex_rgba(0xEA580C)), // Warm orange crest
                (1.00, hex_rgba(0xB91C1C)), // High structural red
            ],
            Self::Batlow => &[
                // Fabio Crameri's Batlow: perceptually uniform scientific depth/structure palette
                (0.00, hex_rgba(0x011959)),
                (0.17, hex_rgba(0x103F60)),
                (0.34, hex_rgba(0x2E6261)),
                (0.50, hex_rgba(0x5E7A56)),
                (0.67, hex_rgba(0x9B8E4C)),
                (0.84, hex_rgba(0xDC9E6F)),
                (1.00, hex_rgba(0xFACCFA)),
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
    /// Soft-knee `tanh` seismic gain compression `[0.0 = linear, 0.35 = Petrel balanced, 1.0 = strong AGC]`.
    /// Boosts subtle deeper reflectors while preserving bright-spot contrast without hard clipping.
    #[serde(default)]
    pub gain_softness: f32,
}

impl Default for ColorMapper {
    fn default() -> Self {
        Self {
            preset: ColormapPreset::ArStandard,
            clip_min: -1.0,
            clip_max: 1.0,
            symmetric: true,
            reverse: false,
            opacity: 1.0,
            gain_softness: 0.0,
        }
    }
}

impl ColorMapper {
    /// Active seismic display polarity (`reverse == false` -> SEG Reverse default, `true` -> SEG Normal).
    #[inline]
    pub fn polarity(&self) -> SeismicPolarity {
        SeismicPolarity::from_reverse_flag(self.reverse)
    }

    /// Legend color mapper maintaining the identical amplitude color scale (positive top -> negative bottom)
    /// even when polarity is reversed for SEG normal display.
    #[inline]
    pub fn legend_mapper(&self) -> Self {
        let mut m = self.clone();
        m.reverse = false;
        m
    }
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

    /// Petrel-style RMS-balanced symmetric clip bound (`~2.65σ`, safeguarded against sparse/outlier cubes).
    /// Prevents a few isolated bright spots or water-bottom reflections from washing out 80% of the section.
    pub fn recommended_symmetric_clip(rms: f32, p98_abs: f32) -> f32 {
        let p98 = p98_abs.abs().max(1e-5);
        if rms.is_finite() && rms > 1e-6 {
            let rms_bound = rms * 2.65;
            rms_bound.clamp(p98 * 0.42, p98)
        } else {
            p98
        }
    }

    /// Normalize a scalar value to `[0.0, 1.0]` honoring `effective_range()` and optional
    /// symmetric soft-knee `tanh` gain (`gain_softness`), matching GPU `fs_slice` exactly.
    #[inline]
    pub fn normalize_value(&self, value: f32) -> f32 {
        let (lo, hi) = self.effective_range();
        let span = (hi - lo).max(1e-6);
        let soft = self.gain_softness.clamp(0.0, 1.0);
        if self.symmetric && soft > 0.005 {
            let half = span * 0.5;
            let mid = (lo + hi) * 0.5;
            let x = ((value - mid) / half.max(1e-6)).clamp(-3.5, 3.5);
            let k = 1.0 + soft * 2.4;
            let y = (x * k).tanh() / k.tanh();
            (0.5 + 0.5 * y).clamp(0.0, 1.0)
        } else {
            ((value - lo) / span).clamp(0.0, 1.0)
        }
    }

    /// Map a single scalar value directly to an RGBA `[u8; 4]` pixel.
    #[inline]
    pub fn map_rgba(&self, value: f32) -> [u8; 4] {
        if !value.is_finite() {
            return [0, 0, 0, 0];
        }
        let mut t = self.normalize_value(value);
        if self.reverse {
            t = 1.0 - t;
        }
        let mut rgba = self.preset.sample_rgba(t);
        rgba[3] = ((rgba[3] as f32) * self.opacity.clamp(0.0, 1.0)).round() as u8;
        rgba
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_and_roma_colormaps_sample_smoothly_across_unit_range() {
        for preset in [
            ColormapPreset::ArStandard,
            ColormapPreset::PetrelStructure,
            ColormapPreset::OpendTect,
            ColormapPreset::Batlow,
            ColormapPreset::Terrain,
            ColormapPreset::Roma,
        ] {
            let c0 = preset.sample_rgba(0.0);
            let cm = preset.sample_rgba(0.5);
            let c1 = preset.sample_rgba(1.0);
            assert_eq!(c0[3], 255);
            assert_eq!(cm[3], 255);
            assert_eq!(c1[3], 255);
            assert_ne!(c0, c1, "{preset:?} endpoints must be visually distinct");
            assert!(!preset.short_tag().is_empty());
        }
    }

    #[test]
    fn ar_standard_matches_exact_hex_stops_and_polarity_invariants() {
        // Exact top-to-bottom specification (0% = max positive t=1.0, 50% = zero t=0.5, 100% = max negative t=0.0)
        let spec: &[(f32, [u8; 3])] = &[
            (0.00, [0xF7, 0xCE, 0x00]),
            (0.06, [0xEE, 0xA0, 0x05]),
            (0.14, [0xDF, 0x7F, 0x01]),
            (0.21, [0xD6, 0x4E, 0x01]),
            (0.27, [0xC0, 0x09, 0x01]),
            (0.35, [0x79, 0x34, 0x06]),
            (0.39, [0x7B, 0x5E, 0x36]),
            (0.44, [0xA0, 0x99, 0x7D]),
            (0.50, [0xCA, 0xCA, 0xCA]),
            (0.55, [0x71, 0x6F, 0x73]),
            (0.60, [0x51, 0x4E, 0x71]),
            (0.65, [0x1C, 0x1F, 0x8F]),
            (0.69, [0x05, 0x08, 0xB6]),
            (0.73, [0x25, 0x3D, 0xCA]),
            (0.80, [0x46, 0x6A, 0xDB]),
            (0.87, [0x61, 0xA0, 0xE4]),
            (0.94, [0x89, 0xD0, 0xF7]),
            (1.00, [0x95, 0xF5, 0xF7]),
        ];
        for &(top_frac, expected_rgb) in spec {
            let t = 1.0 - top_frac;
            let got = ColormapPreset::ArStandard.sample_rgba(t);
            assert_eq!(
                [got[0], got[1], got[2]],
                expected_rgb,
                "AR standard stop mismatch at top_frac={top_frac:.2} (t={t:.2})"
            );
            assert_eq!(got[3], 255);
        }

        // Default mapper uses AR standard, symmetric limits, SEG Reverse polarity
        let mut mapper = ColorMapper::default();
        assert_eq!(mapper.preset, ColormapPreset::ArStandard);
        assert_eq!(mapper.polarity(), SeismicPolarity::SegReverse);
        assert_eq!(mapper.polarity().upper_ai_text(), "AI (Soft)");
        assert_eq!(mapper.polarity().lower_ai_text(), "AI (Hard)");
        assert!(mapper.polarity().upper_arrow_down());
        assert!(!mapper.polarity().lower_arrow_down());
        assert_eq!(mapper.map_rgba(1.0), [0xF7, 0xCE, 0x00, 255]); // max positive = yellow
        assert_eq!(mapper.map_rgba(0.0), [0xCA, 0xCA, 0xCA, 255]); // zero = neutral gray
        assert_eq!(mapper.map_rgba(-1.0), [0x95, 0xF5, 0xF7, 255]); // max negative = light cyan

        // Switching to SEG normal polarity reverses displayed amplitude signs & interchanges AI labels,
        // while keeping the legend color scale unchanged (+ yellow top, - light cyan bottom)
        mapper.reverse = true;
        assert_eq!(mapper.polarity(), SeismicPolarity::SegNormal);
        assert_eq!(mapper.polarity().upper_ai_text(), "AI (Hard)");
        assert_eq!(mapper.polarity().lower_ai_text(), "AI (Soft)");
        assert!(!mapper.polarity().upper_arrow_down());
        assert!(mapper.polarity().lower_arrow_down());
        assert_eq!(mapper.map_rgba(1.0), [0x95, 0xF5, 0xF7, 255]); // displayed sign reversed
        assert_eq!(mapper.map_rgba(-1.0), [0xF7, 0xCE, 0x00, 255]);
        let leg = mapper.legend_mapper();
        assert_eq!(leg.map_rgba(1.0), [0xF7, 0xCE, 0x00, 255]); // legend stays yellow on top
        assert_eq!(leg.map_rgba(0.0), [0xCA, 0xCA, 0xCA, 255]); // legend zero stays neutral gray
        assert_eq!(leg.map_rgba(-1.0), [0x95, 0xF5, 0xF7, 255]); // legend stays cyan on bottom
    }
}
