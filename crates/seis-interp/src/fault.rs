use seis_core::SurvInfo;
use serde::{Deserialize, Serialize};

/// A 3D polyline picked along a fault plane on one slice, stored in grid indices `(il, xl, z)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FaultStick {
    pub points: Vec<[f32; 3]>,
}

/// Interpreted 3D fault consisting of ordered fault sticks that triangulate into a ribbon surface.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultSurface {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    pub sticks: Vec<FaultStick>,
}

impl FaultSurface {
    pub fn new(name: impl Into<String>, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            color,
            visible: true,
            sticks: Vec::new(),
        }
    }

    pub fn start_new_stick(&mut self) {
        if self.sticks.last().is_none_or(|s| !s.points.is_empty()) {
            self.sticks.push(FaultStick::default());
        }
    }

    pub fn add_pick(&mut self, il: f32, xl: f32, z: f32) {
        if self.sticks.is_empty() {
            self.sticks.push(FaultStick::default());
        }
        if let Some(stick) = self.sticks.last_mut() {
            stick.points.push([il, xl, z]);
            // Keep stick points ordered top-to-bottom by Z for clean ribbon triangulation.
            stick
                .points
                .sort_by(|a, b| a[2].total_cmp(&b[2]));
        }
    }

    pub fn pop_last_pick(&mut self) -> bool {
        while let Some(last) = self.sticks.last_mut() {
            if last.points.pop().is_some() {
                if last.points.is_empty() {
                    self.sticks.pop();
                }
                return true;
            }
            self.sticks.pop();
        }
        false
    }

    pub fn clear(&mut self) {
        self.sticks.clear();
    }

    pub fn total_points(&self) -> usize {
        self.sticks.iter().map(|s| s.points.len()).sum()
    }

    /// Export fault sticks in OpendTect-compatible ASCII format (`X Y Z Inline Crossline StickID`).
    pub fn export_ascii(&self, survey: &SurvInfo) -> String {
        let mut out = String::new();
        out.push_str(&format!("# SeisTect Fault Sticks Export: {}\n", self.name));
        out.push_str(&format!(
            "# X Y Z({}) Inline Crossline StickID\n",
            survey.z_domain.unit_label()
        ));
        for (stick_id, stick) in self.sticks.iter().enumerate() {
            for &[il_f, xl_f, z_f] in &stick.points {
                let il_num = survey.inline.start as f32 + il_f * survey.inline.step as f32;
                let xl_num = survey.crossline.start as f32 + xl_f * survey.crossline.step as f32;
                let [x, y, z_val] = survey.grid_to_world(il_f, xl_f, z_f);
                out.push_str(&format!(
                    "{x:.2} {y:.2} {z_val:.3} {il_num:.2} {xl_num:.2} {stick_id}\n"
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn fault_surface_exports_opendtect_ascii_and_undoes_picks() {
        let survey = SurvInfo {
            name: "S".into(),
            inline: RangeStep::new(100, 120, 1),
            crossline: RangeStep::new(200, 220, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let mut flt = FaultSurface::new("F1", [1.0, 0.2, 0.5, 1.0]);
        flt.add_pick(5.0, 8.0, 10.0);
        flt.add_pick(5.0, 9.0, 20.0);
        let txt = flt.export_ascii(&survey);
        assert!(txt.contains("SeisTect Fault Sticks Export: F1"));
        assert!(txt.contains("40.000 105.00 208.00 0"));
        assert!(txt.contains("80.000 105.00 209.00 0"));
        assert!(flt.pop_last_pick());
        assert_eq!(flt.total_points(), 1);
    }
}
