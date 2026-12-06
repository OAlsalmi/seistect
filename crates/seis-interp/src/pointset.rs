use seis_core::SurvInfo;
use serde::{Deserialize, Serialize};

/// A single interpreted 3D geological point pick stored in survey grid coordinates `(il, xl, z)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PickPoint3D {
    pub il_f: f32,
    pub xl_f: f32,
    pub z_f: f32,
    pub label: String,
    pub value: f32,
}

/// Named collection of 3D geological points (e.g. DHI bright-spot targets, checkshots, well picks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PointSet3D {
    pub name: String,
    pub color: [f32; 4],
    pub visible: bool,
    pub points: Vec<PickPoint3D>,
}

impl PointSet3D {
    pub fn new(name: impl Into<String>, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            color,
            visible: true,
            points: Vec::new(),
        }
    }

    pub fn add_point(&mut self, il_f: f32, xl_f: f32, z_f: f32, label: String, value: f32) {
        self.points.push(PickPoint3D {
            il_f,
            xl_f,
            z_f,
            label,
            value,
        });
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// Export point set as OpendTect-compatible ASCII columns: `Inline Crossline X Y Z Value Label`.
    pub fn export_ascii(&self, survey: &SurvInfo) -> String {
        let mut out = format!(
            "# SeisTect PointSet Export: {}\n# Inline Crossline X Y {} Value Label\n",
            self.name,
            survey.z_domain.axis_label()
        );
        for pt in &self.points {
            let il_v = survey.inline.start as f32 + pt.il_f * survey.inline.step as f32;
            let xl_v = survey.crossline.start as f32 + pt.xl_f * survey.crossline.step as f32;
            let [x, y, z] = survey.grid_to_world(pt.il_f, pt.xl_f, pt.z_f);
            out.push_str(&format!(
                "{il_v:.1} {xl_v:.1} {x:.2} {y:.2} {z:.2} {:.4} {}\n",
                pt.value, pt.label
            ));
        }
        out
    }
}

/// Generate realistic pre-picked geological prospect points for the Synthetic Basin 3D survey.
pub fn generate_synthetic_pointsets(survey: &SurvInfo) -> Vec<PointSet3D> {
    let n_il = survey.n_il().saturating_sub(1) as f32;
    let n_xl = survey.n_xl().saturating_sub(1) as f32;
    let n_z = survey.n_z().saturating_sub(1) as f32;

    let mut targets = PointSet3D::new("Prospect Targets (DHI)", [0.22, 0.95, 0.88, 1.0]);
    targets.add_point(
        n_il * 0.38,
        n_xl * 0.45,
        n_z * 0.365,
        "Anticline Gas Crest".into(),
        1.42,
    );
    targets.add_point(
        n_il * 0.50,
        n_xl * 0.68,
        n_z * 0.535,
        "Fluvial Channel Bend".into(),
        -0.88,
    );
    targets.add_point(
        n_il * 0.64,
        n_xl * 0.44,
        n_z * 0.48,
        "Fault Closure Trap".into(),
        0.76,
    );

    vec![targets]
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn pointset_generates_and_exports_ascii() {
        let survey = SurvInfo {
            name: "T".into(),
            inline: RangeStep::new(100, 227, 1),
            crossline: RangeStep::new(200, 327, 1),
            z: ZRange::new(0.0, 4.0, 256),
            z_domain: ZDomain::TimeMs,
            origin_xy: [500_000.0, 6_000_000.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        let sets = generate_synthetic_pointsets(&survey);
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].points.len(), 3);
        let txt = sets[0].export_ascii(&survey);
        assert!(txt.contains("Anticline Gas Crest"));
        assert!(txt.contains("Fluvial Channel Bend"));
    }
}
