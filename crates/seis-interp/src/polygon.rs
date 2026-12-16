use glam::Vec3;
use seis_core::{SurvInfo, VolumeBrick};
use serde::{Deserialize, Serialize};

/// General-purpose 3D delineated polygon or polyline stored in exact picked order `(il_f, xl_f, z_f)`.
///
/// Unlike [`crate::FaultStick`] (which auto-sorts vertices vertically by Z for ribbon lofting),
/// `Polygon3D` preserves vertex order so geoscientists and agents can outline anything: salt domes,
/// fluvial channels, bright-spot anomalies, prospects, fault polygons, lease blocks, or interpretation ROIs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Polygon3D {
    pub name: String,
    #[serde(default = "default_category")]
    pub category: String,
    pub color: [f32; 4],
    pub visible: bool,
    #[serde(default = "default_true")]
    pub closed: bool,
    #[serde(default = "default_true")]
    pub filled: bool,
    /// Ordered vertices in survey grid coordinates `[il_f, xl_f, z_f]`.
    pub vertices: Vec<[f32; 3]>,
    #[serde(default)]
    pub notes: String,
}

fn default_category() -> String {
    "General".to_string()
}

fn default_true() -> bool {
    true
}

/// Quantitative geometric summary for a [`Polygon3D`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolygonMetrics {
    pub vertex_count: usize,
    pub closed: bool,
    pub perimeter_m: f32,
    pub area_m2: f64,
    pub area_km2: f64,
    pub centroid_grid: [f32; 3],
    pub il_bounds: [f32; 2],
    pub xl_bounds: [f32; 2],
    pub z_bounds: [f32; 2],
}

/// Amplitude/attribute statistics sampled strictly inside a [`Polygon3D`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolygonRoiStats {
    pub polygon_name: String,
    pub category: String,
    pub area_km2: f64,
    pub perimeter_m: f32,
    pub trace_count: usize,
    pub voxel_count: usize,
    pub z_min: usize,
    pub z_max: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std_dev: f32,
    pub rms: f32,
    pub p05: f32,
    pub p95: f32,
}

impl Polygon3D {
    pub fn new(name: impl Into<String>, category: impl Into<String>, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            category: category.into(),
            color,
            visible: true,
            closed: true,
            filled: true,
            vertices: Vec::new(),
            notes: String::new(),
        }
    }

    pub fn add_vertex(&mut self, il_f: f32, xl_f: f32, z_f: f32) {
        self.vertices.push([il_f, xl_f, z_f]);
    }

    pub fn pop_vertex(&mut self) -> Option<[f32; 3]> {
        self.vertices.pop()
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
    }

    /// Bounding box in `(il, xl, z)` grid coordinates: `Some(([il_min, il_max], [xl_min, xl_max], [z_min, z_max]))`.
    pub fn grid_bounds(&self) -> Option<([f32; 2], [f32; 2], [f32; 2])> {
        if self.vertices.is_empty() {
            return None;
        }
        let mut il_lo = f32::INFINITY;
        let mut il_hi = f32::NEG_INFINITY;
        let mut xl_lo = f32::INFINITY;
        let mut xl_hi = f32::NEG_INFINITY;
        let mut z_lo = f32::INFINITY;
        let mut z_hi = f32::NEG_INFINITY;
        for &[il, xl, z] in &self.vertices {
            il_lo = il_lo.min(il);
            il_hi = il_hi.max(il);
            xl_lo = xl_lo.min(xl);
            xl_hi = xl_hi.max(xl);
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
        }
        Some(([il_lo, il_hi], [xl_lo, xl_hi], [z_lo, z_hi]))
    }

    /// Average centroid in grid coordinates `(il_f, xl_f, z_f)`.
    pub fn centroid(&self) -> Option<[f32; 3]> {
        if self.vertices.is_empty() {
            return None;
        }
        let n = self.vertices.len() as f32;
        let (mut si, mut sx, mut sz) = (0.0f32, 0.0f32, 0.0f32);
        for &[i, x, z] in &self.vertices {
            si += i;
            sx += x;
            sz += z;
        }
        Some([si / n, sx / n, sz / n])
    }

    /// Plan-view 2D point-in-polygon ray-casting test in `(il_f, xl_f)` space.
    /// Returns `false` if fewer than 3 vertices exist.
    pub fn contains_il_xl(&self, il: f32, xl: f32) -> bool {
        let n = self.vertices.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let yi = self.vertices[i][0];
            let xi = self.vertices[i][1];
            let yj = self.vertices[j][0];
            let xj = self.vertices[j][1];
            let intersects = ((yi > il) != (yj > il))
                && (xl < (xj - xi) * (il - yi) / (yj - yi).max(1e-12_f32.copysign(yj - yi)) + xi);
            if (yi > il) != (yj > il) {
                let denom = yj - yi;
                if denom.abs() > 1e-12 && xl < (xj - xi) * (il - yi) / denom + xi {
                    inside = !inside;
                }
            } else {
                let _ = intersects;
            }
            j = i;
        }
        inside
    }

    /// Compute horizontal/3D perimeter (meters) and plan-view area (m² / km²) using survey bin geometry.
    pub fn metrics(&self, survey: &SurvInfo) -> PolygonMetrics {
        let n = self.vertices.len();
        let Some((il_b, xl_b, z_b)) = self.grid_bounds() else {
            return PolygonMetrics {
                vertex_count: 0,
                closed: self.closed,
                perimeter_m: 0.0,
                area_m2: 0.0,
                area_km2: 0.0,
                centroid_grid: [0.0; 3],
                il_bounds: [0.0; 2],
                xl_bounds: [0.0; 2],
                z_bounds: [0.0; 2],
            };
        };

        let world_xy: Vec<[f64; 2]> = self
            .vertices
            .iter()
            .map(|&[il, xl, z]| {
                let w = survey.grid_to_world(il, xl, z);
                [w[0] as f64, w[1] as f64]
            })
            .collect();

        let mut perim = 0.0f64;
        if n >= 2 {
            let segs = if self.closed { n } else { n - 1 };
            for i in 0..segs {
                let a = world_xy[i];
                let b = world_xy[(i + 1) % n];
                perim += ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            }
        }

        // Shoelace plan-view area in world XY (m²)
        let mut area2 = 0.0f64;
        if self.closed && n >= 3 {
            for i in 0..n {
                let a = world_xy[i];
                let b = world_xy[(i + 1) % n];
                area2 += a[0] * b[1] - b[0] * a[1];
            }
        }
        let area_m2 = 0.5 * area2.abs();

        PolygonMetrics {
            vertex_count: n,
            closed: self.closed,
            perimeter_m: perim as f32,
            area_m2,
            area_km2: area_m2 * 1e-6,
            centroid_grid: self.centroid().unwrap_or([0.0; 3]),
            il_bounds: il_b,
            xl_bounds: xl_b,
            z_bounds: z_b,
        }
    }

    /// Export polygon vertices in standard seismic ASCII format (`X Y Z Inline Crossline VertexIdx`).
    pub fn export_ascii(&self, survey: &SurvInfo) -> String {
        let m = self.metrics(survey);
        let mut out = String::new();
        out.push_str(&format!(
            "# SeisTect Polygon Export: {} (category={}, closed={}, area_km2={:.4})\n",
            self.name, self.category, self.closed, m.area_km2
        ));
        if !self.notes.trim().is_empty() {
            out.push_str(&format!("# Notes: {}\n", self.notes.trim()));
        }
        out.push_str(&format!(
            "# X Y Z({}) Inline Crossline VertexIdx\n",
            survey.z_domain.unit_label()
        ));
        for (i, &[il_f, xl_f, z_f]) in self.vertices.iter().enumerate() {
            let il_num = survey.inline.start as f32 + il_f * survey.inline.step as f32;
            let xl_num = survey.crossline.start as f32 + xl_f * survey.crossline.step as f32;
            let [x, y, z_val] = survey.grid_to_world(il_f, xl_f, z_f);
            out.push_str(&format!(
                "{x:.2} {y:.2} {z_val:.3} {il_num:.2} {xl_num:.2} {i}\n"
            ));
        }
        if self.closed && let Some(&[il_f, xl_f, z_f]) = self.vertices.first() {
            let il_num = survey.inline.start as f32 + il_f * survey.inline.step as f32;
            let xl_num = survey.crossline.start as f32 + xl_f * survey.crossline.step as f32;
            let [x, y, z_val] = survey.grid_to_world(il_f, xl_f, z_f);
            out.push_str(&format!(
                "{x:.2} {y:.2} {z_val:.3} {il_num:.2} {xl_num:.2} 0\n"
            ));
        }
        out
    }

    /// Export polygon as RFC 7946 GeoJSON `Feature` (world `[X, Y, Z]` coordinates + survey properties).
    pub fn export_geojson(&self, survey: &SurvInfo) -> String {
        let m = self.metrics(survey);
        let mut coords: Vec<[f64; 3]> = self
            .vertices
            .iter()
            .map(|&[il_f, xl_f, z_f]| {
                let [x, y, z] = survey.grid_to_world(il_f, xl_f, z_f);
                [x as f64, y as f64, z as f64]
            })
            .collect();
        let geom = if self.closed && coords.len() >= 3 {
            if let Some(&first) = coords.first() {
                coords.push(first);
            }
            serde_json::json!({
                "type": "Polygon",
                "coordinates": [coords],
            })
        } else {
            serde_json::json!({
                "type": "LineString",
                "coordinates": coords,
            })
        };
        let feature = serde_json::json!({
            "type": "Feature",
            "properties": {
                "name": self.name,
                "category": self.category,
                "closed": self.closed,
                "filled": self.filled,
                "notes": self.notes,
                "area_km2": m.area_km2,
                "perimeter_m": m.perimeter_m,
                "z_unit": survey.z_domain.unit_label(),
                "vertices_grid": self.vertices,
            },
            "geometry": geom,
        });
        serde_json::to_string_pretty(&feature).unwrap_or_default()
    }
}

/// Concave-safe 2D ear-clipping triangulation of a 3D polygon projected onto its best-fit plane
/// (computed via Newell's method). Returns `(plane_normal, triangle_index_triples)`.
pub fn triangulate_polygon_3d(pts: &[Vec3]) -> (Vec3, Vec<[usize; 3]>) {
    let n = pts.len();
    if n < 3 {
        return (Vec3::Y, Vec::new());
    }

    // Compute Newell plane normal
    let mut normal = Vec3::ZERO;
    let mut centroid = Vec3::ZERO;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        centroid += a;
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    centroid /= n as f32;
    let normal = if normal.length_squared() > 1e-10 {
        normal.normalize()
    } else {
        Vec3::Y
    };

    // Build orthonormal tangent frame `(u, v)` on the best-fit plane
    let ref_axis = if normal.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = normal.cross(ref_axis).normalize_or_zero();
    let v = normal.cross(u).normalize_or_zero();
    if u.length_squared() < 1e-6 || v.length_squared() < 1e-6 {
        return (normal, Vec::new());
    }

    let proj: Vec<[f32; 2]> = pts
        .iter()
        .map(|&p| {
            let d = p - centroid;
            [d.dot(u), d.dot(v)]
        })
        .collect();

    // Ensure counter-clockwise winding in 2D `(u, v)` space for ear-clipping
    let mut signed_area = 0.0f32;
    for i in 0..n {
        let a = proj[i];
        let b = proj[(i + 1) % n];
        signed_area += a[0] * b[1] - b[0] * a[1];
    }
    let mut indices: Vec<usize> = if signed_area >= 0.0 {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };

    let cross2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> f32 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let point_in_tri = |p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]| -> bool {
        let c1 = cross2(a, b, p);
        let c2 = cross2(b, c, p);
        let c3 = cross2(c, a, p);
        c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6
    };

    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = 0usize;
    let max_steps = n * n + 8;
    while indices.len() > 3 && guard < max_steps {
        guard += 1;
        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let ia = indices[(i + m - 1) % m];
            let ib = indices[i];
            let ic = indices[(i + 1) % m];
            let (a, b, c) = (proj[ia], proj[ib], proj[ic]);
            if cross2(a, b, c) <= 1e-8 {
                continue; // reflex or collinear vertex
            }
            let mut contains_other = false;
            for &id in &indices {
                if id == ia || id == ib || id == ic {
                    continue;
                }
                if point_in_tri(proj[id], a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                tris.push([ia, ib, ic]);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/self-intersecting fallback: clip the sharpest remaining ear
            let ia = indices[0];
            let ib = indices[1];
            let ic = indices[2];
            tris.push([ia, ib, ic]);
            indices.remove(1);
        }
    }
    if indices.len() == 3 {
        tris.push([indices[0], indices[1], indices[2]]);
    }

    (normal, tris)
}

/// Compute seismic/attribute amplitude statistics for all voxels inside `polygon`'s `(il, xl)` footprint
/// across `[z_min..=z_max]` (or around an optional horizon z-grid ± `half_window`).
pub fn compute_polygon_roi_stats(
    brick: &VolumeBrick,
    survey: &SurvInfo,
    polygon: &Polygon3D,
    z_range: Option<(usize, usize)>,
    horizon_z_grid: Option<(&[f32], usize)>,
) -> Result<PolygonRoiStats, String> {
    if polygon.vertices.len() < 3 {
        return Err(format!(
            "Polygon '{}' needs at least 3 vertices to compute area/ROI statistics",
            polygon.name
        ));
    }
    let (il_b, xl_b, z_b) = polygon
        .grid_bounds()
        .ok_or_else(|| "Polygon has no vertices".to_string())?;
    let n_il = brick.layout.n_il;
    let n_xl = brick.layout.n_xl;
    let n_z = brick.layout.n_z;

    let il_lo = (il_b[0].floor().max(0.0) as usize).min(n_il.saturating_sub(1));
    let il_hi = (il_b[1].ceil().max(0.0) as usize).min(n_il.saturating_sub(1));
    let xl_lo = (xl_b[0].floor().max(0.0) as usize).min(n_xl.saturating_sub(1));
    let xl_hi = (xl_b[1].ceil().max(0.0) as usize).min(n_xl.saturating_sub(1));

    let (z_min, z_max) = match z_range {
        Some((lo, hi)) => (
            lo.min(n_z.saturating_sub(1)),
            hi.min(n_z.saturating_sub(1)).max(lo.min(n_z.saturating_sub(1))),
        ),
        None => {
            let zlo = (z_b[0].floor().max(0.0) as usize).min(n_z.saturating_sub(1));
            let zhi = (z_b[1].ceil().max(0.0) as usize).min(n_z.saturating_sub(1));
            if zlo == zhi {
                // Flat horizontal polygon: sample a ±4-sample window around its Z level.
                (zlo.saturating_sub(4), (zhi + 4).min(n_z.saturating_sub(1)))
            } else {
                (zlo, zhi)
            }
        }
    };

    let mut samples = Vec::new();
    let mut trace_count = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;

    for il in il_lo..=il_hi {
        for xl in xl_lo..=xl_hi {
            if !polygon.contains_il_xl(il as f32, xl as f32) {
                continue;
            }
            let (tz0, tz1) = if let Some((hgrid, hw)) = horizon_z_grid {
                let hz = hgrid.get(il * n_xl + xl).copied().unwrap_or(f32::NAN);
                if !hz.is_finite() {
                    continue;
                }
                let c = (hz.round().max(0.0) as usize).min(n_z.saturating_sub(1));
                (c.saturating_sub(hw), (c + hw).min(n_z.saturating_sub(1)))
            } else {
                (z_min, z_max)
            };
            trace_count += 1;
            let trc = brick.trace(il, xl);
            for &v in &trc[tz0..=tz1] {
                if v.is_finite() {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                    sum += v as f64;
                    sum_sq += (v as f64) * (v as f64);
                    samples.push(v);
                }
            }
        }
    }

    if samples.is_empty() {
        return Err(format!(
            "No valid traces fell inside polygon '{}' within IL [{il_lo}..{il_hi}], XL [{xl_lo}..{xl_hi}]",
            polygon.name
        ));
    }

    let n = samples.len() as f64;
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let rms = (sum_sq / n).sqrt();
    samples.sort_by(|a, b| a.total_cmp(b));
    let p05 = samples[((samples.len() - 1) as f32 * 0.05).round() as usize];
    let p95 = samples[((samples.len() - 1) as f32 * 0.95).round() as usize];
    let m = polygon.metrics(survey);

    Ok(PolygonRoiStats {
        polygon_name: polygon.name.clone(),
        category: polygon.category.clone(),
        area_km2: m.area_km2,
        perimeter_m: m.perimeter_m,
        trace_count,
        voxel_count: samples.len(),
        z_min,
        z_max,
        min: min_v,
        max: max_v,
        mean: mean as f32,
        std_dev: var.sqrt() as f32,
        rms: rms as f32,
        p05,
        p95,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    fn test_survey() -> SurvInfo {
        SurvInfo {
            name: "PolyTest".into(),
            inline: RangeStep::new(100, 131, 1),
            crossline: RangeStep::new(200, 231, 1),
            z: ZRange::new(0.0, 4.0, 64),
            z_domain: ZDomain::TimeMs,
            origin_xy: [500_000.0, 6_000_000.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        }
    }

    #[test]
    fn concave_polygon_triangulates_and_computes_exact_area_and_pip() {
        let survey = test_survey();
        // Concave L-shaped polygon in (IL, XL): 10x10 square minus 5x5 top-right corner = 75 bins
        // Each bin is 25m x 25m = 625 m² -> exact area = 75 * 625 = 46,875 m² (0.046875 km²)
        let mut poly = Polygon3D::new("Channel Bend", "Channel", [0.2, 0.85, 0.95, 0.9]);
        for [il, xl] in [
            [2.0, 2.0],
            [12.0, 2.0],
            [12.0, 7.0],
            [7.0, 7.0],
            [7.0, 12.0],
            [2.0, 12.0],
        ] {
            poly.add_vertex(il, xl, 20.0);
        }

        let m = poly.metrics(&survey);
        assert_eq!(m.vertex_count, 6);
        assert!((m.area_m2 - 46_875.0).abs() < 1.0, "area_m2={}", m.area_m2);
        assert!(poly.contains_il_xl(4.0, 4.0));
        assert!(poly.contains_il_xl(10.0, 4.0));
        assert!(poly.contains_il_xl(4.0, 10.0));
        // Inside the concave notch -> MUST be outside!
        assert!(!poly.contains_il_xl(10.0, 10.0));
        assert!(!poly.contains_il_xl(0.5, 0.5));

        let pts3d: Vec<Vec3> = poly
            .vertices
            .iter()
            .map(|&[i, x, z]| Vec3::new(x, z, i))
            .collect();
        let (_n, tris) = triangulate_polygon_3d(&pts3d);
        assert_eq!(tris.len(), 4, "6-vertex polygon should produce 4 triangles");

        let ascii = poly.export_ascii(&survey);
        assert!(ascii.contains("SeisTect Polygon Export: Channel Bend"));
        let geojson = poly.export_geojson(&survey);
        assert!(geojson.contains("\"type\": \"Polygon\""));
        assert!(geojson.contains("Channel Bend"));
    }

    #[test]
    fn polygon_roi_stats_samples_only_inside_footprint() {
        let survey = test_survey();
        let mut brick = VolumeBrick::zeros(32, 32, 64);
        for il in 5..=15 {
            for xl in 5..=15 {
                let trc = brick.trace_mut(il, xl);
                for z in 10..=20 {
                    trc[z] = 3.5;
                }
            }
        }
        let mut poly = Polygon3D::new("Bright Spot", "Anomaly", [1.0, 0.6, 0.2, 1.0]);
        for [il, xl] in [[5.5, 5.5], [14.5, 5.5], [14.5, 14.5], [5.5, 14.5]] {
            poly.add_vertex(il, xl, 15.0);
        }
        let stats = compute_polygon_roi_stats(&brick, &survey, &poly, Some((10, 20)), None)
            .expect("roi stats");
        assert_eq!(stats.trace_count, 81); // IL 6..=14 (9) x XL 6..=14 (9)
        assert!((stats.mean - 3.5).abs() < 1e-4);
        assert!((stats.rms - 3.5).abs() < 1e-4);
    }
}
