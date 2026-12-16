use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Vertical domain of a seismic survey (`ZDomain`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ZDomain {
    TimeMs,
    DepthMeters,
    DepthFeet,
}

impl ZDomain {
    pub fn unit_label(self) -> &'static str {
        match self {
            Self::TimeMs => "ms",
            Self::DepthMeters => "m",
            Self::DepthFeet => "ft",
        }
    }

    pub fn axis_label(self) -> &'static str {
        match self {
            Self::TimeMs => "TWT (ms)",
            Self::DepthMeters => "Depth (m)",
            Self::DepthFeet => "Depth (ft)",
        }
    }
}

/// Discrete stepped integer range (e.g. Inlines 100..=227 step 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeStep {
    pub start: i32,
    pub stop: i32,
    pub step: i32,
}

impl RangeStep {
    pub fn new(start: i32, stop: i32, step: i32) -> Self {
        let step = step.max(1);
        Self {
            start,
            stop: stop.max(start),
            step,
        }
    }

    pub fn len(&self) -> usize {
        let step = self.step.max(1) as i64;
        let span = (self.stop as i64) - (self.start as i64);
        if span < 0 {
            return 0;
        }
        ((span / step) + 1) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn value_at(&self, idx: usize) -> i32 {
        let step = self.step.max(1) as i64;
        let v = (self.start as i64).saturating_add((idx as i64).saturating_mul(step));
        v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }

    pub fn index_of(&self, val: i32) -> Option<usize> {
        if val < self.start || val > self.stop {
            return None;
        }
        let step = self.step.max(1) as i64;
        let delta = (val as i64) - (self.start as i64);
        if delta % step != 0 {
            return None;
        }
        Some((delta / step) as usize)
    }

    pub fn clamp_index(&self, idx: usize) -> usize {
        idx.min(self.len().saturating_sub(1))
    }
}

/// Continuous vertical sampling definition (start, step, sample count).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZRange {
    pub start: f32,
    pub step: f32,
    pub count: usize,
}

impl ZRange {
    pub fn new(start: f32, step: f32, count: usize) -> Self {
        Self {
            start,
            step: step.max(1e-6),
            count: count.max(1),
        }
    }

    pub fn stop(&self) -> f32 {
        self.start + (self.count.saturating_sub(1) as f32) * self.step
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn value_at(&self, idx: usize) -> f32 {
        self.start + (idx as f32) * self.step
    }

    pub fn clamp_index(&self, idx: usize) -> usize {
        idx.min(self.count.saturating_sub(1))
    }
}

/// Global seismic survey definition (`SurvInfo`).
///
/// Maps discrete `(inline_idx, crossline_idx, z_idx)` grid indices to real-world
/// `(X, Y, Z)` coordinates and to float-precision-safe normalized 3D scene space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurvInfo {
    pub name: String,
    pub inline: RangeStep,
    pub crossline: RangeStep,
    pub z: ZRange,
    pub z_domain: ZDomain,
    /// Real-world origin (easting, northing) at `(il_idx = 0, xl_idx = 0)` in meters.
    pub origin_xy: [f64; 2],
    /// Distance between adjacent inline traces (along crossline direction) in meters.
    pub inline_bin_size: f32,
    /// Distance between adjacent crossline traces (along inline direction) in meters.
    pub crossline_bin_size: f32,
    /// Inline axis azimuth in degrees clockwise from East.
    pub azimuth_deg: f32,
}

impl SurvInfo {
    pub fn n_il(&self) -> usize {
        self.inline.len()
    }

    pub fn n_xl(&self) -> usize {
        self.crossline.len()
    }

    pub fn n_z(&self) -> usize {
        self.z.len()
    }

    pub fn total_samples(&self) -> usize {
        self.n_il()
            .saturating_mul(self.n_xl())
            .saturating_mul(self.n_z())
    }

    /// Physical extent along inline, crossline, and vertical axes (arbitrary consistent units).
    pub fn physical_size_xy(&self) -> [f32; 2] {
        let len_il = (self.n_il().saturating_sub(1).max(1) as f32) * self.crossline_bin_size;
        let len_xl = (self.n_xl().saturating_sub(1).max(1) as f32) * self.inline_bin_size;
        [len_il, len_xl]
    }

    /// Returns real-world `(x, y, z)` coordinates for continuous grid indices.
    pub fn grid_to_world(&self, il_idx: f32, xl_idx: f32, z_idx: f32) -> [f64; 3] {
        let rad = (self.azimuth_deg as f64).to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        let d_il = (il_idx as f64) * (self.crossline_bin_size as f64);
        let d_xl = (xl_idx as f64) * (self.inline_bin_size as f64);

        let x = self.origin_xy[0] + d_xl * cos_a - d_il * sin_a;
        let y = self.origin_xy[1] + d_xl * sin_a + d_il * cos_a;
        let z = (self.z.start as f64) + (z_idx as f64) * (self.z.step as f64);
        [x, y, z]
    }

    /// Normalized 3D scene half-extents centered at the origin.
    ///
    /// Convention in 3D scene space (right-handed, Y-up):
    /// - Scene `+X` = Crossline index increasing
    /// - Scene `+Z` = Inline index increasing
    /// - Scene `+Y` = Upward (so deeper seismic Z goes downward `-Y`)
    pub fn scene_half_extents(&self, z_exaggeration: f32) -> Vec3 {
        let [len_il, len_xl] = self.physical_size_xy();
        let max_h = len_il.max(len_xl).max(1.0);
        let hx = (len_xl / max_h) * 0.5;
        let hz = (len_il / max_h) * 0.5;
        // Scale vertical extent pleasantly relative to horizontal footprint
        let hy = 0.35 * z_exaggeration.clamp(0.1, 5.0);
        Vec3::new(hx, hy, hz)
    }

    /// Converts normalized grid fractions `u_il, u_xl, u_z` in `[0, 1]` to 3D scene space.
    pub fn norm_to_scene(&self, u_il: f32, u_xl: f32, u_z: f32, z_exaggeration: f32) -> Vec3 {
        let h = self.scene_half_extents(z_exaggeration);
        let x = (u_xl * 2.0 - 1.0) * h.x;
        let y = (1.0 - u_z * 2.0) * h.y; // u_z = 0 is top (+h.y), u_z = 1 is bottom (-h.y)
        let z = (u_il * 2.0 - 1.0) * h.z;
        Vec3::new(x, y, z)
    }

    pub fn full_sampling(&self) -> TrcKeyZSampling {
        TrcKeyZSampling {
            il_start: 0,
            il_end: self.n_il(),
            xl_start: 0,
            xl_end: self.n_xl(),
            z_start: 0,
            z_end: self.n_z(),
        }
    }
}

/// 3D sub-volume index box (`TrcKeyZSampling`).
/// Ranges are half-open `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrcKeyZSampling {
    pub il_start: usize,
    pub il_end: usize,
    pub xl_start: usize,
    pub xl_end: usize,
    pub z_start: usize,
    pub z_end: usize,
}

impl TrcKeyZSampling {
    pub fn n_il(&self) -> usize {
        self.il_end.saturating_sub(self.il_start)
    }

    pub fn n_xl(&self) -> usize {
        self.xl_end.saturating_sub(self.xl_start)
    }

    pub fn n_z(&self) -> usize {
        self.z_end.saturating_sub(self.z_start)
    }

    /// Full survey bounding box sampling.
    pub fn full(survey: &SurvInfo) -> Self {
        Self {
            il_start: 0,
            il_end: survey.n_il(),
            xl_start: 0,
            xl_end: survey.n_xl(),
            z_start: 0,
            z_end: survey.n_z(),
        }
    }

    /// Expand this request by a spatial/vertical stepout halo clamped to `bounds`.
    pub fn expanded(
        &self,
        il_pad: usize,
        xl_pad: usize,
        z_pad: usize,
        bounds: &SurvInfo,
    ) -> Self {
        Self {
            il_start: self.il_start.saturating_sub(il_pad),
            il_end: (self.il_end + il_pad).min(bounds.n_il()),
            xl_start: self.xl_start.saturating_sub(xl_pad),
            xl_end: (self.xl_end + xl_pad).min(bounds.n_xl()),
            z_start: self.z_start.saturating_sub(z_pad),
            z_end: (self.z_end + z_pad).min(bounds.n_z()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_step_indexing() {
        let r = RangeStep::new(100, 120, 2);
        assert_eq!(r.len(), 11);
        assert_eq!(r.value_at(0), 100);
        assert_eq!(r.value_at(5), 110);
        assert_eq!(r.index_of(110), Some(5));
        assert_eq!(r.index_of(111), None);
        assert_eq!(r.index_of(98), None);
    }

    #[test]
    fn sampling_expansion_clamps_to_survey() {
        let si = SurvInfo {
            name: "Test".into(),
            inline: RangeStep::new(100, 109, 1),
            crossline: RangeStep::new(200, 219, 1),
            z: ZRange::new(0.0, 4.0, 50),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let req = TrcKeyZSampling {
            il_start: 1,
            il_end: 2,
            xl_start: 0,
            xl_end: 20,
            z_start: 0,
            z_end: 50,
        };
        let exp = req.expanded(3, 2, 5, &si);
        assert_eq!(exp.il_start, 0);
        assert_eq!(exp.il_end, 5);
        assert_eq!(exp.xl_start, 0);
        assert_eq!(exp.xl_end, 20);
        assert_eq!(exp.z_start, 0);
        assert_eq!(exp.z_end, 50);
    }
}
