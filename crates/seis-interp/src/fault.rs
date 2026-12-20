use seis_core::SurvInfo;
use serde::{Deserialize, Serialize};

use crate::horizon::Horizon3D;
use crate::polygon::Polygon3D;

/// A 3D polyline picked along a fault plane on one slice, stored in grid indices `(il, xl, z)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FaultStick {
    pub points: Vec<[f32; 3]>,
}

impl FaultStick {
    /// Returns `true` when this stick was picked primarily along a horizontal Z-slice rather
    /// than a vertical Inline/Crossline/Random section.
    pub fn is_horizontal(&self) -> bool {
        if self.points.len() < 2 {
            return false;
        }
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut il_min = f32::INFINITY;
        let mut il_max = f32::NEG_INFINITY;
        let mut xl_min = f32::INFINITY;
        let mut xl_max = f32::NEG_INFINITY;
        for &[il, xl, z] in &self.points {
            z_min = z_min.min(z);
            z_max = z_max.max(z);
            il_min = il_min.min(il);
            il_max = il_max.max(il);
            xl_min = xl_min.min(xl);
            xl_max = xl_max.max(xl);
        }
        let z_span = z_max - z_min;
        let xy_span = (il_max - il_min).hypot(xl_max - xl_min);
        z_span <= 1.25 && xy_span > 2.0
    }

    /// Mean `[il, xl, z]` centroid of this stick.
    pub fn centroid(&self) -> [f32; 3] {
        if self.points.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let mut s = [0.0f64; 3];
        for p in &self.points {
            s[0] += p[0] as f64;
            s[1] += p[1] as f64;
            s[2] += p[2] as f64;
        }
        let n = self.points.len() as f64;
        [(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32]
    }
}

/// Regular Catmull-Rom lofted 3D fault surface mesh in grid coordinates `(il, xl, z)`.
///
/// Shared by both the 3D GPU renderer and structural fault-horizon intersection / barrier math so
/// visual fault planes and analytical fault barriers are 100% geometrically identical.
#[derive(Debug, Clone)]
pub struct FaultGridMesh {
    /// Number of columns along the strike direction (u).
    pub cols: usize,
    /// Number of rows along the dip / vertical direction (v).
    pub rows: usize,
    /// Row-major `cols * rows` points indexed as `col * rows + row`, each `[il, xl, z]`.
    pub points: Vec<[f32; 3]>,
    /// Strike-ordered smoothed guide sticks (each of length `rows`).
    pub ordered_sticks: Vec<Vec<[f32; 3]>>,
    /// Unit strike vector `[d_il, d_xl]` in grid index space.
    pub strike_dir: [f32; 2],
}

impl FaultGridMesh {
    #[inline]
    pub fn get(&self, col: usize, row: usize) -> [f32; 3] {
        self.points[col * self.rows + row]
    }

    /// Iterate all triangles `[p0, p1, p2]` in grid index coordinates `(il, xl, z)`.
    pub fn triangles(&self) -> impl Iterator<Item = [[f32; 3]; 3]> + '_ {
        let cols_m1 = self.cols.saturating_sub(1);
        let rows_m1 = self.rows.saturating_sub(1);
        (0..cols_m1).flat_map(move |c| {
            (0..rows_m1).flat_map(move |r| {
                let a = self.get(c, r);
                let b = self.get(c + 1, r);
                let c0 = self.get(c, r + 1);
                let d = self.get(c + 1, r + 1);
                [[a, b, d], [a, d, c0]]
            })
        })
    }

    /// Intersect this continuous 3D fault mesh with a horizontal Z plane `z_target`, returning
    /// 2D line segments `([il0, xl0], [il1, xl1])`.
    pub fn slice_at_z(&self, z_target: f32) -> Vec<([f32; 2], [f32; 2])> {
        let mut segs = Vec::new();
        for tri in self.triangles() {
            if let Some(seg) = intersect_triangle_plane_z(&tri, z_target) {
                segs.push(seg);
            }
        }
        segs
    }

    /// Intersect this continuous 3D fault mesh with a vertical Inline plane `il_target`, returning
    /// 2D line segments `([xl0, z0], [xl1, z1])`.
    pub fn slice_at_inline(&self, il_target: f32) -> Vec<([f32; 2], [f32; 2])> {
        let mut segs = Vec::new();
        for tri in self.triangles() {
            if let Some((a, b)) = intersect_triangle_plane_axis(&tri, 0, il_target) {
                segs.push(([a[1], a[2]], [b[1], b[2]]));
            }
        }
        segs
    }

    /// Intersect this continuous 3D fault mesh with a vertical Crossline plane `xl_target`, returning
    /// 2D line segments `([il0, z0], [il1, z1])`.
    pub fn slice_at_crossline(&self, xl_target: f32) -> Vec<([f32; 2], [f32; 2])> {
        let mut segs = Vec::new();
        for tri in self.triangles() {
            if let Some((a, b)) = intersect_triangle_plane_axis(&tri, 1, xl_target) {
                segs.push(([a[0], a[2]], [b[0], b[2]]));
            }
        }
        segs
    }

    /// Intersect this continuous 3D fault mesh with any orthogonal slice plane (`Inline`, `Crossline`,
    /// or `ZSlice`), returning exact 3D grid-space segments `([il0, xl0, z0], [il1, xl1, z1])`.
    pub fn slice_at_plane_3d(
        &self,
        axis: seis_core::SliceAxis,
        target: f32,
    ) -> Vec<([f32; 3], [f32; 3])> {
        let axis_idx = match axis {
            seis_core::SliceAxis::Inline => 0,
            seis_core::SliceAxis::Crossline => 1,
            seis_core::SliceAxis::ZSlice => 2,
        };
        let mut segs = Vec::new();
        for tri in self.triangles() {
            if let Some(seg) = intersect_triangle_plane_axis(&tri, axis_idx, target) {
                segs.push(seg);
            }
        }
        segs
    }
}

/// Chain unordered 2D line segments (e.g. triangle-plane slice segments) into continuous polylines
/// so 2D paths and 3D tubes render smoothly without breaks or miter artifacts.
pub fn chain_2d_segments(segs: &[([f32; 2], [f32; 2])], eps: f32) -> Vec<Vec<[f32; 2]>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let eps2 = eps.max(1e-5) * eps.max(1e-5);
    let mut used = vec![false; segs.len()];
    let mut chains: Vec<Vec<[f32; 2]>> = Vec::new();

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (a, b) = segs[i];
        let mut chain = vec![a, b];

        // Extend forward from chain tail
        loop {
            let tail = *chain.last().unwrap();
            let mut found: Option<(usize, [f32; 2])> = None;
            let mut best_d2 = eps2;
            for (j, &(p, q)) in segs.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let dp = (p[0] - tail[0]).powi(2) + (p[1] - tail[1]).powi(2);
                if dp <= best_d2 {
                    best_d2 = dp;
                    found = Some((j, q));
                }
                let dq = (q[0] - tail[0]).powi(2) + (q[1] - tail[1]).powi(2);
                if dq <= best_d2 {
                    best_d2 = dq;
                    found = Some((j, p));
                }
            }
            if let Some((j, next_pt)) = found {
                used[j] = true;
                chain.push(next_pt);
            } else {
                break;
            }
        }

        // Extend backward from chain head
        chain.reverse();
        loop {
            let tail = *chain.last().unwrap();
            let mut found: Option<(usize, [f32; 2])> = None;
            let mut best_d2 = eps2;
            for (j, &(p, q)) in segs.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let dp = (p[0] - tail[0]).powi(2) + (p[1] - tail[1]).powi(2);
                if dp <= best_d2 {
                    best_d2 = dp;
                    found = Some((j, q));
                }
                let dq = (q[0] - tail[0]).powi(2) + (q[1] - tail[1]).powi(2);
                if dq <= best_d2 {
                    best_d2 = dq;
                    found = Some((j, p));
                }
            }
            if let Some((j, next_pt)) = found {
                used[j] = true;
                chain.push(next_pt);
            } else {
                break;
            }
        }
        chain.reverse();
        chains.push(chain);
    }
    chains
}

/// Chain unordered 3D grid segments into continuous 3D polylines.
pub fn chain_3d_segments(segs: &[([f32; 3], [f32; 3])], eps: f32) -> Vec<Vec<[f32; 3]>> {
    if segs.is_empty() {
        return Vec::new();
    }
    let eps2 = eps.max(1e-5) * eps.max(1e-5);
    let mut used = vec![false; segs.len()];
    let mut chains: Vec<Vec<[f32; 3]>> = Vec::new();
    let dist2 = |u: [f32; 3], v: [f32; 3]| -> f32 {
        (u[0] - v[0]).powi(2) + (u[1] - v[1]).powi(2) + (u[2] - v[2]).powi(2)
    };

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (a, b) = segs[i];
        let mut chain = vec![a, b];

        for _pass in 0..2 {
            loop {
                let tail = *chain.last().unwrap();
                let mut found: Option<(usize, [f32; 3])> = None;
                let mut best_d2 = eps2;
                for (j, &(p, q)) in segs.iter().enumerate() {
                    if used[j] {
                        continue;
                    }
                    let dp = dist2(p, tail);
                    if dp <= best_d2 {
                        best_d2 = dp;
                        found = Some((j, q));
                    }
                    let dq = dist2(q, tail);
                    if dq <= best_d2 {
                        best_d2 = dq;
                        found = Some((j, p));
                    }
                }
                if let Some((j, next_pt)) = found {
                    used[j] = true;
                    chain.push(next_pt);
                } else {
                    break;
                }
            }
            chain.reverse();
        }
        chains.push(chain);
    }
    chains
}

/// Quantitative 3D Fault-Plane × Horizon intersection & heave/throw summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultHorizonCutoff {
    pub fault_name: String,
    pub horizon_name: String,
    /// Ordered 3D fault-horizon trace centerline points `[il, xl, z]`.
    pub trace_points: Vec<[f32; 3]>,
    /// Upthrown / footwall horizon cutoff polyline `[il, xl, z]`.
    pub footwall_cutoff: Vec<[f32; 3]>,
    /// Downthrown / hanging-wall horizon cutoff polyline `[il, xl, z]`.
    pub hangingwall_cutoff: Vec<[f32; 3]>,
    /// Closed 2D fault heave polygon `[il, xl]` suitable for map overlays and gridding barriers.
    pub heave_polygon: Vec<[f32; 2]>,
    /// Strike azimuth in degrees clockwise from Inline axis (`[0, 180)`).
    pub strike_deg: f32,
    /// Apparent dip angle in degrees (in survey metric/time coordinates, or grid-scaled).
    pub dip_deg: f32,
    /// Mean vertical throw across the fault in survey Z units (`ms` or `m`).
    pub mean_throw_z: f32,
    /// Maximum vertical throw across the fault in survey Z units.
    pub max_throw_z: f32,
    /// Mean horizontal heave gap across the fault in meters.
    pub mean_heave_m: f32,
    /// Total length of the fault trace along the horizon in meters.
    pub trace_length_m: f32,
    /// Kinematic classification: `"normal"`, `"reverse"`, or `"steep_or_strike_slip"`.
    pub fault_style: String,
}

impl FaultHorizonCutoff {
    /// Convert this fault heave polygon into a first-class [`Polygon3D`] ready to add to the
    /// workspace Object Tree, 2D Map, and 3D scene.
    pub fn to_polygon_3d(&self, color: [f32; 4]) -> Option<Polygon3D> {
        if self.heave_polygon.len() < 3 {
            return None;
        }
        let mean_z = if self.trace_points.is_empty() {
            0.0
        } else {
            self.trace_points.iter().map(|p| p[2]).sum::<f32>() / self.trace_points.len() as f32
        };
        let mut poly = Polygon3D::new(
            format!("Fault Heave: {} × {}", self.fault_name, self.horizon_name),
            "Fault Polygon",
            color,
        );
        poly.closed = true;
        for &[il, xl] in &self.heave_polygon {
            // Find nearest trace Z for realistic 3D elevation along the fault polygon
            let z = self
                .trace_points
                .iter()
                .min_by(|a, b| {
                    let da = (a[0] - il).hypot(a[1] - xl);
                    let db = (b[0] - il).hypot(b[1] - xl);
                    da.total_cmp(&db)
                })
                .map(|p| p[2])
                .unwrap_or(mean_z);
            poly.vertices.push([il, xl, z]);
        }
        Some(poly)
    }
}

/// Interpreted 3D fault consisting of fault sticks that automatically order along strike and
/// triangulate into a smooth, twist-free 3D fault surface.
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
            // Sort vertical sticks top-to-bottom by Z for clean ribbon triangulation, while
            // preserving picked polyline order on horizontal Z-slice sticks.
            if !stick.is_horizontal() {
                stick.points.sort_by(|a, b| a[2].total_cmp(&b[2]));
            }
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

    /// Compute the principal strike direction `[s_il, s_xl]` (unit vector) in `(IL, XL)` grid space
    /// using 2D PCA over stick centroids (or stick endpoints when there is only 1 stick).
    pub fn principal_strike_dir(&self) -> [f32; 2] {
        let valid: Vec<&FaultStick> = self.sticks.iter().filter(|s| s.points.len() >= 2).collect();
        if valid.is_empty() {
            return [1.0, 0.0];
        }
        let pts: Vec<[f32; 2]> = if valid.len() >= 2 && !valid.iter().all(|s| s.is_horizontal()) {
            valid
                .iter()
                .map(|s| {
                    let c = s.centroid();
                    [c[0], c[1]]
                })
                .collect()
        } else {
            valid
                .iter()
                .flat_map(|s| s.points.iter().map(|p| [p[0], p[1]]))
                .collect()
        };
        pca_direction_2d(&pts)
    }

    /// Return stick polylines consistently ordered along strike (for vertical sticks) or
    /// top-to-bottom by depth (for horizontal Z-slice sticks) so out-of-order picks never twist
    /// the triangulated 3D fault plane.
    pub fn ordered_stick_polylines(&self) -> (Vec<Vec<[f32; 3]>>, [f32; 2]) {
        let valid: Vec<&FaultStick> = self.sticks.iter().filter(|s| s.points.len() >= 2).collect();
        if valid.is_empty() {
            return (Vec::new(), [1.0, 0.0]);
        }
        let strike = self.principal_strike_dir();
        let all_horiz = valid.iter().all(|s| s.is_horizontal());

        if all_horiz {
            // Horizontal Z-slice sticks: sort shallow-to-deep and align each stick along `strike`.
            let mut items: Vec<(f32, Vec<[f32; 3]>)> = valid
                .into_iter()
                .map(|st| {
                    let mut pts = st.points.clone();
                    let first = pts[0];
                    let last = *pts.last().unwrap();
                    let dot = (last[0] - first[0]) * strike[0] + (last[1] - first[1]) * strike[1];
                    if dot < 0.0 {
                        pts.reverse();
                    }
                    (st.centroid()[2], pts)
                })
                .collect();
            items.sort_by(|a, b| a.0.total_cmp(&b.0));
            return (items.into_iter().map(|(_, p)| p).collect(), strike);
        }

        // Vertical sticks (or mixed): sort sticks monotonically along strike projection and
        // orient every stick shallow -> deep (increasing Z index).
        let mut items: Vec<(f32, Vec<[f32; 3]>)> = valid
            .into_iter()
            .map(|st| {
                let mut pts = st.points.clone();
                if pts.first().unwrap()[2] > pts.last().unwrap()[2] {
                    pts.reverse();
                }
                let c = st.centroid();
                let proj = c[0] * strike[0] + c[1] * strike[1];
                (proj, pts)
            })
            .collect();
        items.sort_by(|a, b| a.0.total_cmp(&b.0));
        (items.into_iter().map(|(_, p)| p).collect(), strike)
    }

    /// Build a smooth, twist-free Catmull-Rom lofted 3D fault grid mesh in `(il, xl, z)` space.
    ///
    /// Returns `None` if fewer than 2 valid sticks (`>= 2` picks each) are present.
    pub fn build_grid_mesh(&self, u_subdivs: usize, v_segs: usize) -> Option<FaultGridMesh> {
        let (ordered, strike_dir) = self.ordered_stick_polylines();
        if ordered.is_empty() {
            return None;
        }
        let rows = v_segs.max(4);
        let resampled: Vec<Vec<[f32; 3]>> = ordered
            .iter()
            .map(|pts| {
                (0..rows)
                    .map(|k| {
                        let t = k as f32 / (rows - 1) as f32;
                        sample_catmull_rom_3(pts, t)
                    })
                    .collect()
            })
            .collect();

        if resampled.len() < 2 {
            return Some(FaultGridMesh {
                cols: 1,
                rows,
                points: resampled[0].clone(),
                ordered_sticks: resampled,
                strike_dir,
            });
        }

        let u_sub = u_subdivs.max(1);
        let n_sticks = resampled.len();
        let cols = (n_sticks - 1) * u_sub + 1;
        let mut points = vec![[0.0f32; 3]; cols * rows];
        let mut row_ctrl = vec![[0.0f32; 3]; n_sticks];

        for r in 0..rows {
            for (si, st) in resampled.iter().enumerate() {
                row_ctrl[si] = st[r];
            }
            for c in 0..cols {
                let u = c as f32 / (cols - 1) as f32;
                points[c * rows + r] = sample_catmull_rom_3(&row_ctrl, u);
            }
        }

        Some(FaultGridMesh {
            cols,
            rows,
            points,
            ordered_sticks: resampled,
            strike_dir,
        })
    }

    /// Export fault sticks in standard seismic ASCII format (`X Y Z Inline Crossline StickID`).
    pub fn export_ascii(&self, survey: &SurvInfo) -> String {
        let mut out = String::new();
        out.push_str(&format!("# SeisTect Fault Sticks Export: {}\n", self.name));
        out.push_str(&format!(
            "# X Y Z({}) Inline Crossline StickID\n",
            survey.z_domain.unit_label()
        ));
        let (ordered, _) = self.ordered_stick_polylines();
        for (stick_id, pts) in ordered.iter().enumerate() {
            for &[il_f, xl_f, z_f] in pts {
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

/// 2D fault barrier representation combining a per-cell raster mask and exact 2D fault segments
/// extracted from continuous 3D fault planes at a horizon's elevation.
#[derive(Debug, Clone)]
pub struct FaultBarrierField {
    pub n_il: usize,
    pub n_xl: usize,
    /// Per-cell boolean barrier wall (`n_il * n_xl`).
    pub wall: Vec<bool>,
    /// Continuous 2D fault-plane intersection segments `([il0, xl0], [il1, xl1])` for exact
    /// line-of-sight blocking in Delaunay TIN and Fault-Aware IDW.
    pub segments: Vec<([f32; 2], [f32; 2])>,
    /// Number of faults that contributed active barriers near this horizon.
    pub active_fault_count: usize,
    /// Number of rasterized barrier cells.
    pub barrier_cell_count: usize,
}

impl FaultBarrierField {
    #[inline]
    pub fn is_wall(&self, il: usize, xl: usize) -> bool {
        il < self.n_il && xl < self.n_xl && self.wall[il * self.n_xl + xl]
    }

    /// Returns `true` if the open/closed 2D segment `a -> b` crosses any continuous fault plane
    /// barrier segment.
    pub fn segment_crosses_fault(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        if self.segments.is_empty() {
            return false;
        }
        let min_x = a[0].min(b[0]);
        let max_x = a[0].max(b[0]);
        let min_y = a[1].min(b[1]);
        let max_y = a[1].max(b[1]);
        for &(p, q) in &self.segments {
            if p[0].max(q[0]) < min_x
                || p[0].min(q[0]) > max_x
                || p[1].max(q[1]) < min_y
                || p[1].min(q[1]) > max_y
            {
                continue;
            }
            if segments_intersect_2d(a, b, p, q) {
                return true;
            }
        }
        false
    }

    /// Returns `true` if segment `a -> b` crosses a continuous 2D fault segment OR passes through
    /// any rasterized barrier wall cell (including tear cliffs and endpoint `b`).
    /// Used by 13-point biharmonic gridding and line-of-sight interpolation so stencils cannot
    /// leap across 1-cell-wide fault walls.
    pub fn segment_blocked(&self, a: [f32; 2], b: [f32; 2]) -> bool {
        if self.segment_crosses_fault(a, b) {
            return true;
        }
        let di = b[0] - a[0];
        let dx = b[1] - a[1];
        let steps = (di.abs().max(dx.abs()) * 2.0).ceil().max(1.0) as usize;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let il = (a[0] + di * t).round();
            let xl = (a[1] + dx * t).round();
            if il >= 0.0 && xl >= 0.0 && self.is_wall(il as usize, xl as usize) {
                return true;
            }
        }
        false
    }
}

/// 3D triangle belonging to an interpreted [`FaultSurface`] in grid space `(il, xl, z)`.
#[derive(Debug, Clone, Copy)]
struct FaultTri3D {
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    z_min: f32,
    z_max: f32,
    fault_idx: usize,
}

/// Dynamic 3D spatial-grid fault barrier that tests horizon tracking steps `(il0, xl0, z0) ->
/// (il1, xl1, z1)` against exact 3D lofted [`FaultGridMesh`] triangles at the live tracked Z.
///
/// Unlike static 2D barriers sliced at a single seed elevation, dipping faults shift laterally
/// with Z; this structure blocks crossings accurately at every depth and identifies the exact
/// fault index that terminated a horizon pick (`TerminationKind::FaultCutoff`).
#[derive(Debug, Clone)]
pub struct DynamicFaultBarrier3D {
    pub n_il: usize,
    pub n_xl: usize,
    pub fault_names: Vec<String>,
    tris: Vec<FaultTri3D>,
    /// Per-cell triangle index lists (`n_il * n_xl`) for $O(1)$ local queries.
    cell_tris: Vec<Vec<u32>>,
}

impl DynamicFaultBarrier3D {
    pub fn from_faults(n_il: usize, n_xl: usize, faults: &[FaultSurface]) -> Self {
        let mut tris: Vec<FaultTri3D> = Vec::new();
        let mut cell_tris: Vec<Vec<u32>> = vec![Vec::new(); n_il.saturating_mul(n_xl)];
        let fault_names: Vec<String> = faults.iter().map(|f| f.name.clone()).collect();
        if n_il == 0 || n_xl == 0 || faults.is_empty() {
            return Self {
                n_il,
                n_xl,
                fault_names,
                tris,
                cell_tris,
            };
        }

        let mut push_tri = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], fault_idx: usize| {
            let z_min = p0[2].min(p1[2]).min(p2[2]);
            let z_max = p0[2].max(p1[2]).max(p2[2]);
            let il_min = (p0[0].min(p1[0]).min(p2[0]).floor() as isize - 1).clamp(0, n_il as isize - 1) as usize;
            let il_max = (p0[0].max(p1[0]).max(p2[0]).ceil() as isize + 1).clamp(0, n_il as isize - 1) as usize;
            let xl_min = (p0[1].min(p1[1]).min(p2[1]).floor() as isize - 1).clamp(0, n_xl as isize - 1) as usize;
            let xl_max = (p0[1].max(p1[1]).max(p2[1]).ceil() as isize + 1).clamp(0, n_xl as isize - 1) as usize;
            let tid = tris.len() as u32;
            tris.push(FaultTri3D {
                p0,
                p1,
                p2,
                z_min,
                z_max,
                fault_idx,
            });
            for il in il_min..=il_max {
                for xl in xl_min..=xl_max {
                    cell_tris[il * n_xl + xl].push(tid);
                }
            }
        };

        for (fi, flt) in faults.iter().enumerate() {
            if !flt.visible {
                continue;
            }
            if let Some(mesh) = flt.build_grid_mesh(6, 20) {
                if mesh.cols >= 2 {
                    for tri in mesh.triangles() {
                        push_tri(tri[0], tri[1], tri[2], fi);
                    }
                } else {
                    // Single-stick fault: extrude a thin 0.5-cell ribbon perpendicular to stick XY
                    // so 3D ray intersection reliably detects crossings along the picked stick.
                    for stick in &flt.sticks {
                        for w in stick.points.windows(2) {
                            let d_il = w[1][0] - w[0][0];
                            let d_xl = w[1][1] - w[0][1];
                            let len = d_il.hypot(d_xl);
                            let (off_i, off_x) = if len > 1e-3 {
                                (-d_xl / len * 0.45, d_il / len * 0.45)
                            } else {
                                (0.45, 0.0)
                            };
                            let a0 = [w[0][0] - off_i, w[0][1] - off_x, w[0][2]];
                            let a1 = [w[0][0] + off_i, w[0][1] + off_x, w[0][2]];
                            let b0 = [w[1][0] - off_i, w[1][1] - off_x, w[1][2]];
                            let b1 = [w[1][0] + off_i, w[1][1] + off_x, w[1][2]];
                            push_tri(a0, a1, b1, fi);
                            push_tri(a0, b1, b0, fi);
                        }
                    }
                }
            }
        }

        Self {
            n_il,
            n_xl,
            fault_names,
            tris,
            cell_tris,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    #[inline]
    pub fn fault_name(&self, fault_idx: usize) -> &str {
        self.fault_names
            .get(fault_idx)
            .map(String::as_str)
            .unwrap_or("Fault")
    }

    /// Test whether a 3D tracking step `a -> b` crosses or lands inside a 3D fault surface.
    /// Returns `Some(fault_idx)` for the first intersected fault.
    pub fn segment_crosses_fault_3d(&self, a: [f32; 3], b: [f32; 3]) -> Option<usize> {
        if self.tris.is_empty() {
            return None;
        }
        let z_lo = a[2].min(b[2]) - 0.75;
        let z_hi = a[2].max(b[2]) + 0.75;
        let z_mid = 0.5 * (a[2] + b[2]);
        let il_a = (a[0].round() as isize).clamp(0, self.n_il as isize - 1) as usize;
        let xl_a = (a[1].round() as isize).clamp(0, self.n_xl as isize - 1) as usize;
        let il_b = (b[0].round() as isize).clamp(0, self.n_il as isize - 1) as usize;
        let xl_b = (b[1].round() as isize).clamp(0, self.n_xl as isize - 1) as usize;

        let cells = [
            il_a * self.n_xl + xl_a,
            il_b * self.n_xl + xl_b,
        ];
        for (ci, &cell) in cells.iter().enumerate() {
            if ci == 1 && cell == cells[0] {
                continue;
            }
            for &tid in &self.cell_tris[cell] {
                let tri = &self.tris[tid as usize];
                if tri.z_max < z_lo || tri.z_min > z_hi {
                    continue;
                }
                // 1. Exact 3D Möller–Trumbore segment-triangle intersection
                if segment_intersects_triangle_3d(a, b, tri.p0, tri.p1, tri.p2) {
                    return Some(tri.fault_idx);
                }
                // 2. Horizontal slice intersection at z_mid / b[2] to catch near-grazing steps
                for &z_eval in &[z_mid, b[2]] {
                    if let Some((p, q)) = intersect_triangle_plane_z(&[tri.p0, tri.p1, tri.p2], z_eval) {
                        if segments_intersect_2d([a[0], a[1]], [b[0], b[1]], p, q) {
                            return Some(tri.fault_idx);
                        }
                        if point_to_segment_dist_2d([b[0], b[1]], p, q) <= 0.35 {
                            return Some(tri.fault_idx);
                        }
                    }
                }
            }
        }
        None
    }

    /// Find the nearest 3D fault surface within `max_dist_cells` horizontally at `(il, xl, z)`.
    pub fn nearest_fault_at(
        &self,
        il: f32,
        xl: f32,
        z: f32,
        max_dist_cells: f32,
    ) -> Option<(usize, f32)> {
        if self.tris.is_empty() {
            return None;
        }
        let rad = max_dist_cells.ceil().max(1.0) as isize;
        let ci = il.round() as isize;
        let cx = xl.round() as isize;
        let mut best: Option<(usize, f32)> = None;
        for di in -rad..=rad {
            let qi = ci + di;
            if qi < 0 || qi >= self.n_il as isize {
                continue;
            }
            for dx in -rad..=rad {
                let qx = cx + dx;
                if qx < 0 || qx >= self.n_xl as isize {
                    continue;
                }
                for &tid in &self.cell_tris[qi as usize * self.n_xl + qx as usize] {
                    let tri = &self.tris[tid as usize];
                    if z < tri.z_min - 1.5 || z > tri.z_max + 1.5 {
                        continue;
                    }
                    let z_clamped = z.clamp(tri.z_min, tri.z_max);
                    if let Some((p, q)) =
                        intersect_triangle_plane_z(&[tri.p0, tri.p1, tri.p2], z_clamped)
                    {
                        let d = point_to_segment_dist_2d([il, xl], p, q);
                        if d <= max_dist_cells && best.is_none_or(|(_, bd)| d < bd) {
                            best = Some((tri.fault_idx, d));
                        }
                    }
                }
            }
        }
        best
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Exact Möller–Trumbore 3D line-segment vs triangle intersection (`t in [0, 1]`).
fn segment_intersects_triangle_3d(
    a: [f32; 3],
    b: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> bool {
    let dir = sub3(b, a);
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1e-7 {
        return false;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(a, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(-1e-4..=1.0 + 1e-4).contains(&u) {
        return false;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < -1e-4 || u + v > 1.0 + 1e-4 {
        return false;
    }
    let t = dot3(e2, qvec) * inv_det;
    (-1e-4..=1.0 + 1e-4).contains(&t)
}

#[inline]
fn point_to_segment_dist_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-8 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let proj_x = a[0] + t * vx;
    let proj_y = a[1] + t * vy;
    (p[0] - proj_x).hypot(p[1] - proj_y)
}

/// Rasterize continuous 3D triangulated `FaultSurface` meshes (plus optional sharp horizon tear
/// cliffs `> max_tear`) into a gap-free [`FaultBarrierField`] at the horizon's local elevation.
///
/// Unlike stick-only barriers, slicing the continuous lofted fault mesh seals the entire fault
/// plane between widely spaced picks so neither auto-tracking nor gridding can bleed through gaps.
pub fn build_continuous_fault_barriers(
    n_il: usize,
    n_xl: usize,
    z_grid: &[f32],
    faults: &[FaultSurface],
    max_tear: f32,
    include_tear_cliffs: bool,
) -> FaultBarrierField {
    let mut wall = vec![false; n_il * n_xl];
    let mut segments: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut active_fault_count = 0usize;

    if n_il == 0 || n_xl == 0 {
        return FaultBarrierField {
            n_il,
            n_xl,
            wall,
            segments,
            active_fault_count,
            barrier_cell_count: 0,
        };
    }

    let mut z_sum = 0.0f64;
    let mut z_cnt = 0usize;
    let mut z_lo = f32::INFINITY;
    let mut z_hi = f32::NEG_INFINITY;
    for &v in z_grid {
        if v.is_finite() {
            z_sum += v as f64;
            z_cnt += 1;
            z_lo = z_lo.min(v);
            z_hi = z_hi.max(v);
        }
    }
    let has_z = z_cnt > 0;
    let z_mean = if has_z { (z_sum / z_cnt as f64) as f32 } else { 0.0 };

    let rasterize_seg = |a: [f32; 2], b: [f32; 2], wall: &mut [bool]| {
        let steps = ((a[0] - b[0]).abs().max((a[1] - b[1]).abs()).ceil() as usize).max(1);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let il = (a[0] + (b[0] - a[0]) * t).round();
            let xl = (a[1] + (b[1] - a[1]) * t).round();
            if il >= 0.0 && xl >= 0.0 && (il as usize) < n_il && (xl as usize) < n_xl {
                wall[il as usize * n_xl + xl as usize] = true;
            }
        }
    };

    for flt in faults {
        if !flt.visible {
            continue;
        }
        let seg_start = segments.len();
        if let Some(mesh) = flt.build_grid_mesh(6, 20) {
            if mesh.cols >= 2 {
                // Evaluate every fault triangle against local horizon Z (or fallback to mean Z).
                for tri in mesh.triangles() {
                    let tri_z_lo = tri[0][2].min(tri[1][2]).min(tri[2][2]);
                    let tri_z_hi = tri[0][2].max(tri[1][2]).max(tri[2][2]);
                    if has_z && (tri_z_hi < z_lo - 12.0 || tri_z_lo > z_hi + 12.0) {
                        continue;
                    }
                    let z_ref = if has_z {
                        local_horizon_z_near(
                            z_grid,
                            n_il,
                            n_xl,
                            (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
                            (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
                            10,
                        )
                        .unwrap_or(z_mean)
                    } else {
                        0.5 * (tri_z_lo + tri_z_hi)
                    };
                    if let Some((p, q)) = intersect_triangle_plane_z(&tri, z_ref) {
                        rasterize_seg(p, q, &mut wall);
                        segments.push((p, q));
                    }
                }
            } else {
                // Single-stick fault: intersect each stick segment with local horizon Z.
                for stick in &flt.sticks {
                    for w in stick.points.windows(2) {
                        let z_ref = if has_z {
                            local_horizon_z_near(
                                z_grid,
                                n_il,
                                n_xl,
                                0.5 * (w[0][0] + w[1][0]),
                                0.5 * (w[0][1] + w[1][1]),
                                10,
                            )
                            .unwrap_or(z_mean)
                        } else {
                            0.5 * (w[0][2] + w[1][2])
                        };
                        let z0 = w[0][2].min(w[1][2]);
                        let z1 = w[0][2].max(w[1][2]);
                        if z_ref >= z0 - 4.0 && z_ref <= z1 + 4.0 {
                            let a = [w[0][0], w[0][1]];
                            let b = [w[1][0], w[1][1]];
                            rasterize_seg(a, b, &mut wall);
                            segments.push((a, b));
                        }
                    }
                }
            }
        }
        if segments.len() > seg_start {
            active_fault_count += 1;
        }
    }

    if include_tear_cliffs && has_z {
        let tear_lim = max_tear.max(1.5);
        for il in 0..n_il {
            for xl in 0..n_xl {
                let idx = il * n_xl + xl;
                if z_grid[idx].is_finite() {
                    continue;
                }
                let mut min_nb = f32::INFINITY;
                let mut max_nb = f32::NEG_INFINITY;
                let mut adj_steps = [0.0f32; 40];
                let mut step_cnt = 0usize;
                for di in -2isize..=2 {
                    let ni = il as isize + di;
                    if ni < 0 || ni >= n_il as isize {
                        continue;
                    }
                    for dx in -2isize..=2 {
                        let nx = xl as isize + dx;
                        if nx < 0 || nx >= n_xl as isize {
                            continue;
                        }
                        let niu = ni as usize;
                        let nxu = nx as usize;
                        let v = z_grid[niu * n_xl + nxu];
                        if v.is_finite() {
                            min_nb = min_nb.min(v);
                            max_nb = max_nb.max(v);
                            // Measure smooth local bed slope from adjacent picked pairs so steep
                            // continuous dipping beds are NOT misclassified as fault tear cliffs.
                            if niu + 1 < n_il && di < 2 && step_cnt < adj_steps.len() {
                                let v_next = z_grid[(niu + 1) * n_xl + nxu];
                                if v_next.is_finite() {
                                    adj_steps[step_cnt] = (v_next - v).abs();
                                    step_cnt += 1;
                                }
                            }
                            if nxu + 1 < n_xl && dx < 2 && step_cnt < adj_steps.len() {
                                let v_next = z_grid[niu * n_xl + (nxu + 1)];
                                if v_next.is_finite() {
                                    adj_steps[step_cnt] = (v_next - v).abs();
                                    step_cnt += 1;
                                }
                            }
                        }
                    }
                }
                if min_nb.is_finite() && max_nb.is_finite() {
                    let med_step = if step_cnt > 0 {
                        adj_steps[..step_cnt].sort_by(|a, b| a.total_cmp(b));
                        adj_steps[step_cnt / 2]
                    } else {
                        0.0
                    };
                    // Subtract expected smooth elevation change across a 4-cell window at local dip.
                    let expected_smooth_span = 4.0 * med_step;
                    let excess_jump = (max_nb - min_nb) - expected_smooth_span;
                    if excess_jump > tear_lim {
                        wall[idx] = true;
                    }
                }
            }
        }
    }

    let barrier_cell_count = wall.iter().filter(|&&b| b).count();
    FaultBarrierField {
        n_il,
        n_xl,
        wall,
        segments,
        active_fault_count,
        barrier_cell_count,
    }
}

/// Compute the exact 3D intersection of a continuous triangulated [`FaultSurface`] with a
/// [`Horizon3D`], extracting the ordered fault trace, footwall/hanging-wall cutoffs, closed heave
/// polygon, and throw/heave/dip/strike structural metrics.
pub fn intersect_fault_with_horizon(
    fault: &FaultSurface,
    horizon: &Horizon3D,
    survey: &SurvInfo,
) -> Option<FaultHorizonCutoff> {
    let mesh = fault.build_grid_mesh(6, 24)?;
    if mesh.cols < 2 || horizon.n_il == 0 || horizon.n_xl == 0 {
        return None;
    }

    let mut z_sum = 0.0f64;
    let mut z_cnt = 0usize;
    for &v in &horizon.z_grid {
        if v.is_finite() {
            z_sum += v as f64;
            z_cnt += 1;
        }
    }
    if z_cnt == 0 {
        return None;
    }
    let z_mean = (z_sum / z_cnt as f64) as f32;

    // For each strike column `c` of the lofted fault surface, find the exact Z crossing where the
    // fault column pierces the horizon surface (using local horizon interpolation near the column).
    let strike = mesh.strike_dir;
    let normal = [-strike[1], strike[0]]; // unit normal perpendicular to fault strike in (IL, XL)

    let mut trace_points: Vec<[f32; 3]> = Vec::new();
    let mut footwall_cutoff: Vec<[f32; 3]> = Vec::new();
    let mut hangingwall_cutoff: Vec<[f32; 3]> = Vec::new();
    let mut throws_z: Vec<f32> = Vec::new();
    let mut heaves_m: Vec<f32> = Vec::new();
    let mut dip_angles: Vec<f32> = Vec::new();
    let mut normal_vote = 0isize;

    for c in 0..mesh.cols {
        // Scan vertical segments down column `c` for horizon intersection
        let mut best_hit: Option<([f32; 3], [f32; 3])> = None; // (hit_pt, dip_tangent)
        let mut best_abs_dz = f32::INFINITY;

        for r in 0..(mesh.rows - 1) {
            let p0 = mesh.get(c, r);
            let p1 = mesh.get(c, r + 1);
            let mid_il = 0.5 * (p0[0] + p1[0]);
            let mid_xl = 0.5 * (p0[1] + p1[1]);
            let Some(hz) =
                local_horizon_z_near(&horizon.z_grid, horizon.n_il, horizon.n_xl, mid_il, mid_xl, 12)
            else {
                continue;
            };
            let d0 = p0[2] - hz;
            let d1 = p1[2] - hz;
            if (d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0) {
                let denom = (d1 - d0).abs().max(1e-6);
                let t = (d0.abs() / denom).clamp(0.0, 1.0);
                let hit = [
                    p0[0] + (p1[0] - p0[0]) * t,
                    p0[1] + (p1[1] - p0[1]) * t,
                    p0[2] + (p1[2] - p0[2]) * t,
                ];
                let tang = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                best_hit = Some((hit, tang));
                break;
            } else {
                let dz = d0.abs().min(d1.abs());
                if dz < best_abs_dz && dz <= 2.5 {
                    best_abs_dz = dz;
                    let pick = if d0.abs() <= d1.abs() { p0 } else { p1 };
                    best_hit = Some((pick, [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]));
                }
            }
        }

        // Fallback if horizon has a wide heave gap right at this column: use `z_mean`
        if best_hit.is_none() {
            for r in 0..(mesh.rows - 1) {
                let p0 = mesh.get(c, r);
                let p1 = mesh.get(c, r + 1);
                let d0 = p0[2] - z_mean;
                let d1 = p1[2] - z_mean;
                if (d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0) {
                    let t = (d0.abs() / (d1 - d0).abs().max(1e-6)).clamp(0.0, 1.0);
                    let hit = [
                        p0[0] + (p1[0] - p0[0]) * t,
                        p0[1] + (p1[1] - p0[1]) * t,
                        p0[2] + (p1[2] - p0[2]) * t,
                    ];
                    let tang = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    best_hit = Some((hit, tang));
                    break;
                }
            }
        }

        let Some((hit, tang)) = best_hit else {
            continue;
        };
        trace_points.push(hit);

        // Compute apparent dip angle from downward fault tangent `tang`
        let horiz_m = (tang[0] * survey.inline_bin_size)
            .hypot(tang[1] * survey.crossline_bin_size);
        let vert_units = tang[2].abs() * survey.z.step;
        // Convert time (ms) with nominal 2000 m/s half-velocity (1 m per ms) for intuitive dip angle
        let vert_m = match survey.z_domain {
            seis_core::ZDomain::TimeMs => vert_units * 1.0,
            seis_core::ZDomain::DepthMeters => vert_units,
            seis_core::ZDomain::DepthFeet => vert_units * 0.3048,
        };
        if vert_m > 1e-4 || horiz_m > 1e-4 {
            dip_angles.push(vert_m.atan2(horiz_m).to_degrees());
        }

        // Probe both sides perpendicular to strike (`+normal` and `-normal`) to find exact
        // footwall & hanging-wall horizon cutoffs + throw & heave!
        let probe_side = |sign: f32| -> Option<([f32; 3], f32)> {
            for step in 1..=14 {
                let d = step as f32 * sign;
                let qi = (hit[0] + normal[0] * d).round();
                let qx = (hit[1] + normal[1] * d).round();
                if qi < 0.0
                    || qx < 0.0
                    || (qi as usize) >= horizon.n_il
                    || (qx as usize) >= horizon.n_xl
                {
                    break;
                }
                if let Some(hz) = horizon.get(qi as usize, qx as usize) {
                    return Some(([qi, qx, hz], step as f32));
                }
            }
            None
        };

        let side_pos = probe_side(1.0);
        let side_neg = probe_side(-1.0);
        if let (Some((p_pos, d_pos)), Some((p_neg, d_neg))) = (side_pos, side_neg) {
            let dz_samples = (p_pos[2] - p_neg[2]).abs();
            let throw_z = dz_samples * survey.z.step;
            throws_z.push(throw_z);

            let (fw, hw) = if p_pos[2] <= p_neg[2] {
                (p_pos, p_neg)
            } else {
                (p_neg, p_pos)
            };
            footwall_cutoff.push(fw);
            hangingwall_cutoff.push(hw);

            // Heave distance between footwall & hanging-wall cutoffs in meters
            let dil_m = (hw[0] - fw[0]) * survey.inline_bin_size;
            let dxl_m = (hw[1] - fw[1]) * survey.crossline_bin_size;
            let gap_bins = (d_pos + d_neg - 1.0).max(0.5);
            let heave_m = dil_m.hypot(dxl_m).max(
                gap_bins
                    * (normal[0] * survey.inline_bin_size)
                        .hypot(normal[1] * survey.crossline_bin_size),
            );
            heaves_m.push(heave_m);

            // Check normal vs reverse kinematics: if fault dips toward the deeper (hanging-wall) side => normal fault!
            let dip_side_dot = tang[0] * normal[0] + tang[1] * normal[1];
            let hw_side_dot = (hw[0] - fw[0]) * normal[0] + (hw[1] - fw[1]) * normal[1];
            if dz_samples > 0.75 && dip_side_dot.abs() > 0.05 {
                if dip_side_dot * hw_side_dot > 0.0 {
                    normal_vote += 1;
                } else {
                    normal_vote -= 1;
                }
            }
        } else {
            // Single-sided or unpicked: synthesize narrow +/-0.75 cell heave envelope around trace
            footwall_cutoff.push([
                hit[0] - normal[0] * 0.75,
                hit[1] - normal[1] * 0.75,
                hit[2],
            ]);
            hangingwall_cutoff.push([
                hit[0] + normal[0] * 0.75,
                hit[1] + normal[1] * 0.75,
                hit[2],
            ]);
        }
    }

    if trace_points.len() < 2 {
        return None;
    }

    // Assemble closed heave polygon: forward along footwall cutoff, backward along hanging-wall cutoff
    let mut heave_polygon = Vec::with_capacity(footwall_cutoff.len() + hangingwall_cutoff.len());
    for p in &footwall_cutoff {
        heave_polygon.push([p[0], p[1]]);
    }
    for p in hangingwall_cutoff.iter().rev() {
        heave_polygon.push([p[0], p[1]]);
    }

    // Total trace length in meters
    let mut trace_length_m = 0.0f32;
    for w in trace_points.windows(2) {
        let di = (w[1][0] - w[0][0]) * survey.inline_bin_size;
        let dx = (w[1][1] - w[0][1]) * survey.crossline_bin_size;
        trace_length_m += di.hypot(dx);
    }

    let mean_throw_z = if throws_z.is_empty() {
        0.0
    } else {
        throws_z.iter().sum::<f32>() / throws_z.len() as f32
    };
    let max_throw_z = throws_z.iter().copied().fold(0.0f32, f32::max);
    let mean_heave_m = if heaves_m.is_empty() {
        0.0
    } else {
        heaves_m.iter().sum::<f32>() / heaves_m.len() as f32
    };
    let dip_deg = if dip_angles.is_empty() {
        90.0
    } else {
        dip_angles.iter().sum::<f32>() / dip_angles.len() as f32
    };
    let strike_deg = strike[1].atan2(strike[0]).to_degrees().rem_euclid(180.0);
    let fault_style = if dip_deg >= 84.0 || normal_vote == 0 {
        "steep_or_strike_slip".to_string()
    } else if normal_vote > 0 {
        "normal".to_string()
    } else {
        "reverse".to_string()
    };

    Some(FaultHorizonCutoff {
        fault_name: fault.name.clone(),
        horizon_name: horizon.name.clone(),
        trace_points,
        footwall_cutoff,
        hangingwall_cutoff,
        heave_polygon,
        strike_deg,
        dip_deg,
        mean_throw_z,
        max_throw_z,
        mean_heave_m,
        trace_length_m,
        fault_style,
    })
}

fn local_horizon_z_near(
    z_grid: &[f32],
    n_il: usize,
    n_xl: usize,
    il_f: f32,
    xl_f: f32,
    max_radius: usize,
) -> Option<f32> {
    let ci = il_f.round().clamp(0.0, (n_il - 1) as f32) as usize;
    let cx = xl_f.round().clamp(0.0, (n_xl - 1) as f32) as usize;
    let direct = z_grid[ci * n_xl + cx];
    if direct.is_finite() {
        return Some(direct);
    }
    for r in 1..=max_radius {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        let ri = r as isize;
        for di in -ri..=ri {
            let ni = ci as isize + di;
            if ni < 0 || ni >= n_il as isize {
                continue;
            }
            for dx in -ri..=ri {
                if di.abs() != ri && dx.abs() != ri {
                    continue;
                }
                let nx = cx as isize + dx;
                if nx < 0 || nx >= n_xl as isize {
                    continue;
                }
                let v = z_grid[ni as usize * n_xl + nx as usize];
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            return Some(sum / cnt as f32);
        }
    }
    None
}

fn intersect_triangle_plane_axis(
    tri: &[[f32; 3]; 3],
    axis: usize,
    val: f32,
) -> Option<([f32; 3], [f32; 3])> {
    let mut hits = [[0.0f32; 3]; 3];
    let mut cnt = 0usize;
    for &(i, j) in &[(0, 1), (1, 2), (2, 0)] {
        let a = tri[i];
        let b = tri[j];
        let da = a[axis] - val;
        let db = b[axis] - val;
        if (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0) {
            let denom = (db - da).abs();
            if denom < 1e-6 {
                continue;
            }
            let t = (da.abs() / denom).clamp(0.0, 1.0);
            let pt = [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ];
            let dup = (0..cnt).any(|k| {
                let dx = hits[k][0] - pt[0];
                let dy = hits[k][1] - pt[1];
                let dz = hits[k][2] - pt[2];
                dx * dx + dy * dy + dz * dz < 1e-8
            });
            if !dup && cnt < 3 {
                hits[cnt] = pt;
                cnt += 1;
            }
        }
    }
    if cnt >= 2 {
        Some((hits[0], hits[1]))
    } else {
        None
    }
}

fn intersect_triangle_plane_z(tri: &[[f32; 3]; 3], z: f32) -> Option<([f32; 2], [f32; 2])> {
    let (a, b) = intersect_triangle_plane_axis(tri, 2, z)?;
    Some(([a[0], a[1]], [b[0], b[1]]))
}

/// 2D closed segment intersection test (proper or touching).
#[inline]
pub fn segments_intersect_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> bool {
    let cross = |o: [f32; 2], p: [f32; 2], q: [f32; 2]| -> f32 {
        (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    };
    let on_seg = |o: [f32; 2], p: [f32; 2], q: [f32; 2]| -> bool {
        q[0] >= o[0].min(p[0]) - 1e-5
            && q[0] <= o[0].max(p[0]) + 1e-5
            && q[1] >= o[1].min(p[1]) - 1e-5
            && q[1] <= o[1].max(p[1]) + 1e-5
    };
    let d1 = cross(c, d, a);
    let d2 = cross(c, d, b);
    let d3 = cross(a, b, c);
    let d4 = cross(a, b, d);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    if d1.abs() < 1e-5 && on_seg(c, d, a) {
        return true;
    }
    if d2.abs() < 1e-5 && on_seg(c, d, b) {
        return true;
    }
    if d3.abs() < 1e-5 && on_seg(a, b, c) {
        return true;
    }
    if d4.abs() < 1e-5 && on_seg(a, b, d) {
        return true;
    }
    false
}

fn pca_direction_2d(pts: &[[f32; 2]]) -> [f32; 2] {
    if pts.len() < 2 {
        return [1.0, 0.0];
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p[0] as f64).sum::<f64>() / n;
    let my = pts.iter().map(|p| p[1] as f64).sum::<f64>() / n;
    let mut cxx = 0.0f64;
    let mut cxy = 0.0f64;
    let mut cyy = 0.0f64;
    for p in pts {
        let dx = p[0] as f64 - mx;
        let dy = p[1] as f64 - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    // Principal eigenvector of symmetric 2x2 covariance matrix
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let mut vx = theta.cos() as f32;
    let mut vy = theta.sin() as f32;
    let len = vx.hypot(vy);
    if len < 1e-6 {
        return [1.0, 0.0];
    }
    vx /= len;
    vy /= len;
    // Canonical sign: prefer positive IL, or positive XL if purely along XL
    if vx < -1e-4 || (vx.abs() <= 1e-4 && vy < 0.0) {
        vx = -vx;
        vy = -vy;
    }
    [vx, vy]
}

/// Smooth uniform Catmull-Rom spline sampler in `[f32; 3]` grid space.
fn sample_catmull_rom_3(pts: &[[f32; 3]], t: f32) -> [f32; 3] {
    let n = pts.len();
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 {
        return pts[0];
    }
    let f = t.clamp(0.0, 1.0) * (n - 1) as f32;
    let seg = (f.floor() as usize).min(n - 2);
    let u = f - seg as f32;

    let p1 = pts[seg];
    let p2 = pts[seg + 1];
    let p0 = if seg > 0 {
        pts[seg - 1]
    } else {
        [2.0 * p1[0] - p2[0], 2.0 * p1[1] - p2[1], 2.0 * p1[2] - p2[2]]
    };
    let p3 = if seg + 2 < n {
        pts[seg + 2]
    } else {
        [2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1], 2.0 * p2[2] - p1[2]]
    };

    let u2 = u * u;
    let u3 = u2 * u;
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        out[k] = 0.5
            * ((2.0 * p1[k])
                + (-p0[k] + p2[k]) * u
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * u2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * u3);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use seis_core::{RangeStep, ZDomain, ZRange};

    #[test]
    fn fault_surface_exports_ascii_and_undoes_picks() {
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

    #[test]
    fn strike_ordering_prevents_twisting_and_seals_continuous_fault_barrier() {
        let survey = SurvInfo {
            name: "FaultCoupling".into(),
            inline: RangeStep::new(100, 139, 1),
            crossline: RangeStep::new(200, 239, 1),
            z: ZRange::new(0.0, 4.0, 80),
            z_domain: ZDomain::TimeMs,
            origin_xy: [0.0, 0.0],
            inline_bin_size: 25.0,
            crossline_bin_size: 25.0,
            azimuth_deg: 0.0,
        };
        // Pick 3 sticks intentionally OUT OF ORDER: IL=2, IL=36, IL=18 (dipping normal fault!)
        let mut flt = FaultSurface::new("MainNormal", [1.0, 0.2, 0.3, 1.0]);
        for &il in &[2.0f32, 36.0, 18.0] {
            flt.start_new_stick();
            flt.add_pick(il, 16.0, 10.0);
            flt.add_pick(il, 20.0, 30.0);
            flt.add_pick(il, 24.0, 50.0);
        }
        let (ordered, strike) = flt.ordered_stick_polylines();
        assert_eq!(ordered.len(), 3);
        assert!(strike[0].abs() > 0.95, "strike should align with IL axis: {strike:?}");
        assert!(ordered[0][0][0] < ordered[1][0][0] && ordered[1][0][0] < ordered[2][0][0]);

        // Build a faulted horizon: footwall (xl < 19) at z=24, hanging wall (xl > 21) at z=34
        let mut h = Horizon3D::new("TopRes", 40, 40, [0.2, 0.9, 0.5, 1.0]);
        for il in 0..40 {
            for xl in 0..40 {
                if xl <= 18 {
                    h.set(il, xl, 24.0);
                } else if xl >= 22 {
                    h.set(il, xl, 34.0);
                }
            }
        }

        // Continuous fault barrier must block a segment crossing at IL=10 (between sticks 2 and 18!)
        let barrier = build_continuous_fault_barriers(40, 40, &h.z_grid, &[flt.clone()], 5.5, false);
        assert_eq!(barrier.active_fault_count, 1);
        assert!(
            barrier.segment_crosses_fault([10.0, 15.0], [10.0, 26.0]),
            "continuous fault plane must block line-of-sight between sparse sticks"
        );
        assert!(
            !barrier.segment_crosses_fault([10.0, 10.0], [10.0, 16.0]),
            "same-side segment must not be blocked"
        );

        // Fault-horizon cutoff must recover normal-fault kinematics and ~40 ms throw (10 samples * 4 ms)
        let cutoff = intersect_fault_with_horizon(&flt, &h, &survey).expect("cutoff");
        assert_eq!(cutoff.fault_style, "normal");
        assert!(
            (cutoff.mean_throw_z - 40.0).abs() < 4.0,
            "expected ~40 ms throw, got {}",
            cutoff.mean_throw_z
        );
        assert!(cutoff.heave_polygon.len() >= 6);
        assert!(cutoff.to_polygon_3d(flt.color).is_some());
    }
}
